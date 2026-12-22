//! FrameSlot: every writable per-frame GPU resource, the walk of the compiled
//! frame graph for one sample, the shutter sample loop, collection and timing.
use super::*;
use crate::view::ViewState;
use vork_time::{Request, exact::Germ};

impl InstalledScene {
    pub(crate) fn shutter_diagnostic_requests(&self, request: &Request, shutter: &vork_scene::MotionBlur)
        -> Result<[Request; 5]>
    {
        let span = shutter.shutter / self.render.fps.as_f32();
        let clock = ShutterClock::new(self, request, request.numeric()?, Some(shutter),
            self.exposure_has_cut(request)?, span)?;
        Ok([clock.request_at(0, 4)?, clock.request_at(1, 4)?, clock.request_at(2, 4)?,
            clock.request_at(3, 4)?, clock.request_at(4, 4)?])
    }

    pub(crate) fn validate_medium_time(&self, time: f32) -> Result<()> {
        if let Some([start, end]) = self.medium_certified_times
            && (!(start..=end).contains(&time))
        {
            let start = start + 0.; // Print zero without a negative sign.
            return Err(anyhow::anyhow!(
                "medium time {time} s is outside the certified shader interval [{start}, {end}] s. Extend render.duration or adjust render.motion_blur, then reopen the scene for a kept session."
            ).context(crate::failure::FailureKind::Usage));
        }
        Ok(())
    }

    pub(crate) fn exposure_has_cut(&self, request: &Request) -> Result<bool> {
        if !self.animation.plays_camera_cuts() && !self.animation.has_clocks() {
            return Ok(false);
        }
        let nominal = request.exact()?;
        let previous = request.previous(self.render.fps)?.exact()?;
        if self.animation.clamp_camera_request(&nominal, &previous, self.camera)? != previous {
            return Ok(true);
        }
        Ok(self.animation.has_clocks() && !self.exposure_cameras_present(&previous, request)?)
    }

    fn exposure_cameras_present(&self, instant: &Germ, nominal: &Request) -> Result<bool> {
        let camera = self.animation.camera_at_request(nominal, self.camera)?;
        self.animation.camera_presence_at(instant, std::iter::once(camera)
            .chain(self.graph.views.image_renders().map(|image| image.camera)))
    }

    pub(crate) fn shutter_request(&self, nominal: &Germ, target: Germ, cut: bool) -> Result<Request> {
        let zero = Default::default();
        let target = if target.compare_point(&zero).is_lt() { Germ::point(zero) } else { target };
        let target = self.animation.clamp_camera_request(nominal, &target, self.camera)?;
        // A camera can also enter through a node's active window. Hold the
        // nominal pose for cut samples where an exposure camera is absent.
        if cut && self.animation.has_clocks() && target != *nominal
            && !self.exposure_cameras_present(&target, &Request::Exact(nominal.clone()))?
        {
            return Ok(Request::Exact(nominal.clone()));
        }
        Ok(Request::Exact(target))
    }
}

/// Sample order and times for both frame recording and admission.
struct ExposureSamples<'a> {
    first: usize,
    count: usize,
    sequence_count: usize,
    clock: ShutterClock<'a>,
    nominal_controls: bool,
    compositor_controls: bool,
    vector_endpoints: Vec<Request>,
    requests: Vec<Request>,
    times: Vec<f32>,
}

impl<'a> ExposureSamples<'a> {
    fn new(scene: &'a InstalledScene, request: &Request, time: f32, shutter: Option<&vork_scene::MotionBlur>,
        exposure_cut: bool, sequence_count: usize, per_sample_exposure: bool, window: Option<crate::shot::SampleWindow>,
        outputs: ReadbackOutputs) -> Result<Self> {
        let (first, count) = if let Some(window) = window {
            if !(per_sample_exposure && window.budget == sequence_count && window.first < window.end && window.end <= sequence_count) {
                return Err(anyhow::anyhow!(
                    "requested sample range requires a per-sample exposure with the declared budget"
                ).context(crate::failure::FailureKind::Usage));
            }
            (window.first, window.end)
        } else { (0, sequence_count) };
        let span = shutter.map_or(0., |value| value.shutter / scene.render.fps.as_f32());
        // Geometric controls use one unjittered native-resolution pass at nominal time.
        let compositor_controls = !scene.render.compositor.is_empty()
            && crate::compositor::dependencies(&scene.compositor, &scene.render.compositor).0.controls();
        let vector = outputs.path_passes.vector && !shutter.is_some_and(|value| value.shutter > 0.);
        let nominal_controls = vector || crate::plan::nominal_control_pass(count as u32, scene.plan.effects.path,
            shutter.is_some_and(|value| value.shutter > 0.))
            && (outputs.has_controls() || compositor_controls);
        let clock = ShutterClock::new(scene, request, time, shutter, exposure_cut, span)?;
        let mut vector_endpoints = Vec::new();
        if vector {
            vector_endpoints.extend(scene.vector_endpoints(request)?);
        }
        let requests: Vec<_> = (0..count)
            .map(|index| clock.request_at(2 * crate::sampling::shutter_index(index, sequence_count) as u64 + 1, 2 * sequence_count as u64))
            .chain((0..vector_endpoints.len()).map(|_| Ok(request.clone())))
            .chain(nominal_controls.then(|| Ok(request.clone()))).collect::<Result<_>>()?;
        let times = requests.iter().map(Request::numeric).collect::<Result<_>>()?;
        Ok(Self { first, count, sequence_count, clock, nominal_controls, compositor_controls, vector_endpoints, requests, times })
    }

    fn validate_medium(&self, scene: &InstalledScene) -> Result<()> {
        if scene.medium_certified_times.is_some() {
            for &time in &self.times[self.first..] {
                scene.validate_medium_time(time)?;
            }
        }
        Ok(())
    }
}

struct ShutterClock<'a> {
    scene: &'a InstalledScene,
    time: f32,
    span: f32,
    offset: f32,
    exposure_cut: bool,
    exact: Option<(Germ, vork_time::exact::Rational)>,
}

impl<'a> ShutterClock<'a> {
    fn new(scene: &'a InstalledScene, request: &Request, time: f32, shutter: Option<&vork_scene::MotionBlur>,
        exposure_cut: bool, span: f32) -> Result<Self> {
        let offset = shutter.map_or(0., |value| value.position.offset());
        let exact = !scene.footage.is_empty() || scene.compute.is_some() || scene.animation.has_camera_tracks()
            || scene.environment.has_media() || scene.animation.has_discrete_tracks() || scene.animation.has_clocks();
        let exact = exact.then(|| -> Result<_> {
            let span = vork_time::exact::ieee(shutter.map_or(0., |value| value.shutter))? / scene.render.fps.exact();
            Ok((request.exact()?, span))
        }).transpose()?;
        Ok(Self { scene, time, span, offset, exposure_cut, exact })
    }

    fn request_at(&self, numerator: u64, denominator: u64) -> Result<Request> {
        let Some((nominal, span)) = &self.exact else {
            let position = numerator as f32 / denominator as f32 - 0.5 + self.offset;
            return Ok(Request::Numeric((self.time + position * self.span).max(0.)));
        };
        let position = vork_time::exact::Rational::new(numerator.into(), denominator.into())
            - vork_time::exact::decimal("1/2")? + vork_time::exact::ieee(self.offset)?;
        let target = nominal.add(&Germ::point(position * span));
        self.scene.shutter_request(nominal, target, self.exposure_cut)
    }
}

impl InstalledScene {
    fn vector_endpoints(&self, request: &Request) -> Result<[Request; 2]> {
        Ok([request.previous(self.render.fps)?,
            Request::Exact(request.exact()?.add(&Germ::point(self.render.fps.exact().recip())))])
    }

    fn validate_vector(&self, nominal: &Request, endpoints: &[Request]) -> Result<()> {
        if self.scene.propagation.is_some() {
            return Err(anyhow::anyhow!("Vector requires straight propagation; remove authored propagation or omit the Vector pass")
                .context(crate::failure::FailureKind::Usage));
        }
        if let Some(compute) = self.compute.as_ref().filter(|compute| compute.has_simulation()) {
            for endpoint in endpoints {
                compute.validate_request(endpoint)?;
            }
        }
        // Camera optics and focus can change at each endpoint.
        // Validate the three requests before entering the frame recording transaction.
        let [w, h] = self.render.resolution;
        let aspect = w as f32 / h as f32;
        let mut scratch = None;
        for request in std::iter::once(nominal).chain(endpoints) {
            let index = self.animation.camera_at_request(request, self.camera)?;
            if self.animation.has_clocks() && !self.animation.camera_presence_at(&request.exact()?, std::iter::once(index))? {
                return Err(anyhow::anyhow!("Vector endpoint camera {:?} is absent at {} s; select a camera present at each adjacent frame or omit Vector",
                    self.nodes[index].node.name, request.numeric()?).context(crate::failure::FailureKind::Usage));
            }
            let state = if self.nodes[index].dynamic {
                let (samples, nodes, worlds) = scratch.get_or_insert_with(|| (
                    self.animation.samples(), crate::values::sample_storage(&self.nodes), self.nodes.iter().map(|node| node.world).collect::<Vec<_>>()));
                crate::values::sample_vector_pose(self, request, index, samples, nodes, worlds)?;
                nodes[index].as_ref().unwrap_or(&self.nodes[index])
            } else {
                &self.nodes[index]
            };
            if crate::values::try_camera_projection(state, aspect)?.is_none() {
                return Err(anyhow::anyhow!("Vector requires a calibrated camera projection at both frame endpoints; camera {:?} has none at {} s",
                    state.node.name, request.numeric()?).context(crate::failure::FailureKind::Usage));
            }
        }
        Ok(())
    }

    pub(crate) fn validate_output_exposures(&self, requests: impl Iterator<Item = (Request, ReadbackOutputs)>,
        budget: u32, window: Option<crate::shot::SampleWindow>) -> Result<()> {
        if self.medium_certified_times.is_none() && !self.readback.path_passes.vector { return Ok(()); }
        let animated = !self.render.settings.pinhole_instant && self.animation.has_shutter_animation();
        let mut samples = animated.then(|| self.animation.samples());
        for (request, outputs) in requests {
            let time = request.numeric()?;
            let render = if let Some(samples) = &mut samples {
                self.animation.sample_shutter(time, samples, &self.render);
                samples.render.as_ref().unwrap()
            } else { &self.render };
            let shutter = crate::plan::effective_shutter(render);
            if shutter.is_none_or(|value| value.shutter == 0.) {
                if outputs.path_passes.vector {
                    self.validate_vector(&request, &self.vector_endpoints(&request)?)?;
                }
                self.validate_medium_time(time)?;
                continue;
            }
            ensure!(shutter.is_some_and(|value| value.shutter.is_finite() && value.shutter >= 0.),
                "animated shutter must be nonnegative and finite");
            if self.medium_certified_times.is_none() { continue; }
            let exposure = ExposureSamples::new(self, &request, time, shutter,
                self.exposure_has_cut(&request)?, budget as usize,
                crate::plan::has_per_sample_exposure(render, true), window, outputs)?;
            exposure.validate_medium(self)?;
        }
        Ok(())
    }
}

/// The exposure completed, but its displacement cannot be represented in the output.
#[derive(Debug)]
pub(crate) struct VectorReadbackError;
impl std::fmt::Display for VectorReadbackError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Vector has no finite pixel displacement for a visible surface at an adjacent camera projection; adjust the camera or omit Vector")
    }
}
impl std::error::Error for VectorReadbackError {}

/// Sticky per-view pixel flags share the existing packed output buffer.
pub(crate) fn invalid_pixel_bitmap_bytes(pixels: u64) -> u64 {
    pixels.div_ceil(u64::from(u32::BITS)) * 4
}

/// Bounded witnesses for diagnostics; the compact bitmap owns complete delivery marks.
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct InvalidPixels {
    pub count: u64,
    pub coordinates: Vec<[u32; 2]>,
    #[serde(skip)]
    bitmap: Vec<u8>,
    #[serde(skip)]
    extent: [u32; 2],
}
const INVALID_PIXEL_WITNESSES: usize = 32;

fn invalid_pixel_coordinates(bitmap: &[u8], [width, height]: [u32; 2]) -> impl Iterator<Item = [u32; 2]> + '_ {
    let count = u64::from(width) * u64::from(height);
    bitmap.chunks_exact(4).enumerate().flat_map(|(word, bytes)| {
        let mut bits = u32::from_le_bytes(bytes.try_into().unwrap());
        std::iter::from_fn(move || {
            if bits == 0 { return None; }
            let pixel = word as u64 * u64::from(u32::BITS) + u64::from(bits.trailing_zeros());
            bits &= bits - 1;
            Some(pixel)
        })
    }).filter(move |&pixel| pixel < count)
        .map(move |pixel| [(pixel % u64::from(width)) as u32, (pixel / u64::from(width)) as u32])
}
impl InvalidPixels {
    fn merge(&mut self, bitmap: &[u8], extent: [u32; 2]) {
        self.extent = extent;
        self.bitmap.resize(bitmap.len(), 0);
        for (stored, new) in self.bitmap.iter_mut().zip(bitmap) { *stored |= new; }
        self.count = invalid_pixel_coordinates(&self.bitmap, extent).count() as u64;
        self.coordinates = invalid_pixel_coordinates(&self.bitmap, extent).take(INVALID_PIXEL_WITNESSES).collect();
    }
}

#[cfg(test)]
mod invalid_pixel_bitmap_tests {
    use super::*;

    #[test]
    fn coordinates_cross_word_and_image_boundaries_without_counting_padding() {
        let bitmap = [0x80000001u32.to_le_bytes(), u32::MAX.to_le_bytes()].concat();
        assert_eq!(invalid_pixel_bitmap_bytes(33), 8);
        assert_eq!(invalid_pixel_coordinates(&bitmap, [11, 3]).collect::<Vec<_>>(), vec![[0, 0], [9, 2], [10, 2]]);
        assert!(invalid_pixel_coordinates(&[0; 8], [11, 3]).next().is_none());
        let mut marked = InvalidPixels::default();
        marked.merge(&[255; 512], [64, 64]);
        assert_eq!(marked.count, 4096);
        assert_eq!(marked.coordinates.len(), INVALID_PIXEL_WITNESSES);
        assert_eq!(invalid_pixel_coordinates(&marked.bitmap, marked.extent).count(), 4096);
        let json = serde_json::to_string(&marked).unwrap();
        assert!(json.len() < 1024 && !json.contains("bitmap"));
        marked.merge(&[255; 512], [64, 64]);
        assert_eq!(marked.count, 4096, "repeated capture witnesses are a union");
    }
}

/// Storage an installation reserves that collection can outgrow (`FrameRedo`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Reservations {
    /// Device storage collection has demanded for dielectric interiors beyond
    /// the inline list. Frame slots hold at least the live views' estimate
    /// (`InstalledScene::spill_reservation`).
    pub dielectric_spill: u64,
    /// The narrowest staged path interior row (InstalledScene::staged_interior_row).
    pub path_interior_row: u32,
    pub sparse_volume_bytes: u64,
    /// Measured visibility overflow demand; speculative capacity is device-budget limited.
    pub visibility_pool: u32,
    /// Per-view sparse IDs beyond the four inline coverage ranks.
    pub coverage_nodes: u32,
    /// Submission-ordered shadow demand generation.
    /// Submission-ordered sparse probe support generation.
    pub probe_pages: u32,
    pub fragment_regions: [u32; crate::passes::decoupled::FRAGMENT_NODES],
    /// Initial whole-view transparent fragment records per merge batch, partitioned into regions as needed.
    pub transparent_fragments: u32,
    /// Retained camera material evaluations of the whole frame, shared by all
    /// material bins and split across shading bands (passes/decoupled.rs). Also
    /// covers deferred connection launch demand, in the same evaluation units.
    pub shading_evaluations: u64,
    /// Per-submission ray-query candidate watchdog budget grown across
    /// submissions for finite advancing traversals (0 uses the default floor).
    pub ray_query_candidates: u32,
}
impl Default for Reservations {
    fn default() -> Self {
        Self { fragment_regions: [0; crate::passes::decoupled::FRAGMENT_NODES], dielectric_spill: 0, path_interior_row: 0, sparse_volume_bytes: 0, probe_pages: 0, visibility_pool: 0, coverage_nodes: 0, transparent_fragments: 0, shading_evaluations: 0, ray_query_candidates: 0 }
    }
}
impl Reservations {
    /// Each reservation's larger value.
    pub fn max(self, other: Self) -> Self {
        Self {
            fragment_regions: std::array::from_fn(|i| self.fragment_regions[i].max(other.fragment_regions[i])),
            dielectric_spill: self.dielectric_spill.max(other.dielectric_spill),
            path_interior_row: self.path_interior_row.max(other.path_interior_row),
            sparse_volume_bytes:self.sparse_volume_bytes.max(other.sparse_volume_bytes),
            visibility_pool: self.visibility_pool.max(other.visibility_pool),
            coverage_nodes:self.coverage_nodes.max(other.coverage_nodes),
            probe_pages: self.probe_pages.max(other.probe_pages),
            transparent_fragments: self.transparent_fragments.max(other.transparent_fragments),
            shading_evaluations: self.shading_evaluations.max(other.shading_evaluations),
            ray_query_candidates: self.ray_query_candidates.max(other.ray_query_candidates),
        }
    }
}
/// This exposure must be redone with the reported storage demand. No output
/// from this exposure may be delivered. Independently accepted successors can
/// survive recovery in their output ring entries.
#[derive(Debug)]
pub struct FrameRedo(pub Reservations);
impl std::fmt::Display for FrameRedo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "redo frame with at least {:?}", self.0)
    }
}
impl std::error::Error for FrameRedo {}
/// A queued successor refused while an earlier exposure was draining for a redo.
#[derive(Debug)]
pub(crate) struct RefusedDuringRedo {
    pub frame: u32,
    pub demand: Reservations,
}
impl std::fmt::Display for RefusedDuringRedo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "frame {} refused while draining queued work", self.frame)
    }
}
/// The shader rejected this exposure's values (non-finite radiance, say). No
/// output from it may be delivered; later exposures do not depend on it, so a
/// frame sequence can skip it and report it.
#[derive(Debug)]
pub struct FrameRefused(pub String);
impl std::fmt::Display for FrameRefused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for FrameRefused {}

#[derive(Debug)]
pub(crate) struct LoopExhaustion(u32);
impl LoopExhaustion {
    fn refusal(site: u32) -> anyhow::Error {
        let message = vork_slang::registry::loop_exhausted_message(site);
        crate::failure::scene(anyhow::Error::new(Self(site)).context(FrameRefused(message)))
    }
}
impl std::fmt::Display for LoopExhaustion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&vork_slang::registry::loop_exhausted_message(self.0))
    }
}
impl std::error::Error for LoopExhaustion {}

#[derive(Debug)]
pub(crate) struct RayQueryBudgetExhaustion { site: u32, allowance: u32, low_diversity: bool }
impl RayQueryBudgetExhaustion {
    fn refusal(site: u32, allowance: u32, low_diversity: bool) -> anyhow::Error {
        let message = vork_slang::registry::ray_query_budget_exhausted_message(site, allowance, low_diversity);
        crate::failure::scene(anyhow::Error::new(Self { site, allowance, low_diversity }).context(FrameRefused(message)))
    }
}
impl std::fmt::Display for RayQueryBudgetExhaustion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&vork_slang::registry::ray_query_budget_exhausted_message(self.site, self.allowance, self.low_diversity))
    }
}
impl std::error::Error for RayQueryBudgetExhaustion {}

pub(crate) fn is_loop_exhaustion(error: &anyhow::Error) -> bool {
    crate::failure::cause::<LoopExhaustion>(error).is_some()
        || crate::failure::cause::<RayQueryBudgetExhaustion>(error).is_some()
}
fn sample_group_offsets(first: usize, last: usize) -> (u64, u64) {
    let begin = timing::resolve_offset(first, timing::sample_query());
    let end = if first == last { begin + 8 }
        else { timing::group_end_offset(last) };
    (begin, end)
}

fn sample_group_times(mapped: &[u8], first: usize, last: usize, period: f32) -> Result<(u64, u64, f64)> {
    let (begin_offset, end_offset) = sample_group_offsets(first, last);
    let (begin_offset, end_offset) = (begin_offset as usize, end_offset as usize);
    let begin = u64::from_le_bytes(mapped[begin_offset..begin_offset + 8].try_into().unwrap());
    let end = u64::from_le_bytes(mapped[end_offset..end_offset + 8].try_into().unwrap());
    let ms = timing::elapsed_ms(begin, end, period)
        .with_context(|| format!("invalid GPU sample group {first}..={last}: begin={begin}, end={end}"))?;
    Ok((begin, end, ms))
}

#[derive(Clone, Debug)]
struct FailedFrame(String);
impl std::fmt::Display for FailedFrame {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for FailedFrame {}

fn attach_frame_failure(error: anyhow::Error, context: impl FnOnce() -> FailedFrame) -> anyhow::Error {
    if error.is::<FailedFrame>() { return error; }
    if error.is::<crate::failure::GpuLost>()
        || error.is::<wgpu::PollError>()
        || error.is::<wgpu::BufferAsyncError>()
    {
        crate::failure::device(error).context(context())
    } else {
        error
    }
}

/// One frame's result from its publication receipts (`checked`) and its own collection.
/// Detailed renderer diagnostics are kept unless the producer supplied its own actionable
/// scene error before the downstream failure. A device failure is not such a diagnostic:
/// it outranks what a receipt read from the failed device says about the scene.
fn collected<T>(checked: Result<()>, result: Result<T>) -> Result<T> {
    let device = |error: &anyhow::Error| matches!(crate::failure::kind(error), Some(crate::failure::FailureKind::Device));
    match (checked, result) {
        (Err(_), Err(error)) if device(&error) => Err(error),
        (Err(error), _) if crate::failure::kind(&error).is_some() => Err(error),
        (Err(checked), Err(own)) if checked.is::<FrameRedo>() && own.is::<FrameRedo>() => {
            Err(FrameRedo(checked.downcast::<FrameRedo>().unwrap().0.max(own.downcast::<FrameRedo>().unwrap().0)).into())
        }
        (Err(receipt), Err(own)) if own.is::<ProvisionalColour>() => Err(receipt),
        (Err(receipt), Err(own)) if own.is::<FrameRedo>() => Err(receipt),
        (checked, result) => result.and_then(|output| checked.map(|()| output)),
    }
}

// Incomplete storage can poison provisional colour. Replay that exposure before
// judging colour, but preserve immediate refusal for independent shader failures.
/// Each replay of an exhausted dielectric spill arena grows it this many times.
/// The arena starts small and a frame that needs it is replayed in full for
/// every step, so the step is larger than a doubling. For a frame whose need
/// does not change between replays the reservation ends at most this factor
/// above that need, after half the replays doubling takes, rounded up.
const SPILL_GROWTH: u64 = 4;
/// The size an exhausted dielectric spill arena of `bytes` grows to, or None
/// once it is as large as the device can bind. The growth is blind: nothing
/// measured in the exhausted frame sizes it.
fn spill_growth(bytes: u64, maximum: u64) -> Option<u64> {
    (bytes<maximum).then(||bytes.saturating_mul(SPILL_GROWTH).min(maximum))
}
/// The row a filled `row_full`-descriptor interior row asks for next:
/// fourfold wider, up to `ceiling`. None once it is at the ceiling.
fn interior_widening(row_full: u32, ceiling: u32) -> Option<u32> {
    (row_full < ceiling).then(|| row_full.saturating_mul(4).min(ceiling))
}
fn raster_slot_demand(words: &[u32]) -> Reservations {
    let mut demand = Reservations::default();
    for view in words.chunks_exact(1 + crate::passes::decoupled::FRAGMENT_NODES) {
        demand.visibility_pool = demand.visibility_pool.max(view[0]);
        for (region, &count) in demand.fragment_regions.iter_mut().zip(&view[1..]) {
            *region = (*region).max(count);
        }
    }
    demand
}

/// Static ray geometry has a history independent of camera working storage.
/// Keep its TLAS topology, placement buffers and object deltas together.
/// Evaluated geometry and compute publications still belong to their full slot.
pub(crate) struct RayHistory {
    objects: wgpu::Buffer,
    object_values: std::sync::Arc<Vec<Object>>,
    pub(crate) rays: crate::rt::FrameRays,
    changes: values::ChangeTracker,
}

impl RayHistory {
    pub(crate) fn supports(s: &InstalledScene) -> bool {
        s.compute.is_none()
            && s.draws.iter().all(|draw| !draw.evaluated() && draw.implicit.is_none())
            && s.rays.as_ref().is_some_and(|rays| !rays.has_point_shapes())
    }

    /// Allocate persistent geometry before measuring reclaimable camera storage.
    /// Static draws have no frame-local evaluated buffers to bind here.
    pub(crate) fn new(s: &InstalledScene, r: &Renderer) -> Result<Self> {
        assert!(Self::supports(s));
        r.errors.check()?;
        let packed = gpu_objects(&s.objects);
        let objects = init(&r.device, "frame objects", bytemuck::cast_slice(&packed),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST);
        let deforms = (0..s.draws.len()).map(|_| None).collect::<Vec<_>>();
        let rays = crate::rt::FrameRays::new(s, r, &objects, &deforms)?
            .expect("supported static ray scene");
        r.errors.check()?;
        Ok(Self { objects, object_values: s.objects.clone(), rays,
            changes: values::ChangeTracker::default() })
    }
}

pub(crate) struct AuthoredNormalMaterial {
    pub(crate) name: String,
    pub(crate) program: String,
}

pub(crate) struct AuthoredNormalRow {
    pub(crate) row: u32,
    pub(crate) node: usize,
    pub(crate) material: std::sync::Arc<AuthoredNormalMaterial>,
}

#[derive(Default)]
pub(crate) struct AuthoredNodeLabels {
    names: std::collections::HashMap<usize, String>,
    // Only unnamed warning sources and their ancestors need sibling indices.
    paths: std::collections::HashMap<usize, (Option<usize>, usize)>,
}

impl AuthoredNodeLabels {
    pub(crate) fn new<'a>(
        sources: impl Iterator<Item = usize>,
        node: impl Fn(usize) -> (Option<usize>, &'a str),
    ) -> Self {
        let mut labels = Self::default();
        for source in sources {
            labels.names.entry(source).or_insert_with(|| node(source).1.to_owned());
        }
        for (&source, name) in &labels.names {
            if !name.is_empty() { continue; }
            let mut ancestor = Some(source);
            while let Some(index) = ancestor {
                let std::collections::hash_map::Entry::Vacant(entry) = labels.paths.entry(index) else { break; };
                ancestor = node(index).0;
                entry.insert((ancestor, 0));
            }
        }
        if let Some(&last) = labels.paths.keys().max() {
            let mut siblings = std::collections::HashMap::new();
            for index in 0..=last {
                let next = siblings.entry(node(index).0).or_insert(0);
                if let Some((_, sibling)) = labels.paths.get_mut(&index) { *sibling = *next; }
                *next += 1;
            }
        }
        labels
    }

    fn label(&self, index: usize) -> std::borrow::Cow<'_, str> {
        let name = &self.names[&index];
        if !name.is_empty() { return name.as_str().into(); }
        let mut indices = Vec::new();
        let mut ancestor = Some(index);
        while let Some(index) = ancestor {
            let (parent, sibling) = self.paths[&index];
            indices.push(sibling);
            ancestor = parent;
        }
        let mut path = String::new();
        for sibling in indices.into_iter().rev() {
            crate::raster_admission::append_node_address(&mut path, sibling);
        }
        path.into()
    }
}

/// The rows are in final GPU order.
pub(crate) struct AuthoredNormalWarnings {
    pub(crate) rows: Vec<AuthoredNormalRow>,
    pub(crate) labels: std::sync::Arc<AuthoredNodeLabels>,
}

impl AuthoredNormalWarnings {
    fn report(&self, words: &[u32]) {
        for (index, &word) in words.iter().enumerate() {
            let mut marked = word;
            while marked != 0 {
                let row = index as u32 * 32 + marked.trailing_zeros();
                marked &= marked - 1;
                let Ok(index) = self.rows.binary_search_by_key(&row, |source| source.row) else { continue; };
                let source = &self.rows[index];
                let object = self.labels.label(source.node);
                let AuthoredNormalMaterial { name: material, program } = source.material.as_ref();
                crate::warnings::dropped(
                    "authored_normal_nonfinite",
                    serde_json::json!({"object": object, "material": material, "program": program}),
                    format!("material {material:?}, program {program:?}, object {object:?} returned a non-finite normal or tangent; used the unperturbed one"),
                );
            }
        }
    }
}

pub struct FrameSlot {
    pub(crate) reservations: Reservations,
    boundary_names: Vec<String>,
    /// InstalledScene::path_interior_bound: rows never need to grow past it.
    path_interior_bound: u32,
    transmission_nodes: std::sync::Arc<TransmissionNodes>,
    authored_normal_warnings: std::sync::Arc<AuthoredNormalWarnings>,
    medium_ceilings: std::collections::BTreeMap<u32, (String, f32)>,
    pub(crate) nominal_frame: u32,
    pub(crate) nominal_request: vork_time::Request,
    pub(crate) sample_request: vork_time::Request,
    pub(crate) vector_endpoint_flags: u32,
    pub(crate) previous_request: vork_time::Request,
    pub(crate) exposure_cut: bool,
    propagation_motion: bool,
    warned_propagation_motion: bool,
    _retained_transients: std::sync::Arc<std::sync::Mutex<crate::graph::State>>,
    probe_collection: Option<std::sync::Arc<std::sync::Mutex<crate::graph::ProbeCollection>>>,
    probe_submission: Option<u64>,
    publication_error: std::sync::Arc<std::sync::OnceLock<crate::graph::PublicationFailure>>,
    publication_checks: Option<crate::graph::PublicationChecks>,
    publication_sequence: Option<u64>,
    canvas_paints: Vec<crate::canvas::FramePaintErrors>,
    solver_receipts: Vec<(crate::graph::PublicationDiagnostic, wgpu::Buffer)>,
    _retained_shadows: std::sync::Arc<crate::shadows::Persistent>,
    /// The frame's decoupled overflow pool and transparent fragment demands,
    /// nonzero once either was full (passes/decoupled.rs).
    slot_overflow: Option<wgpu::Buffer>,
    pub(crate) compute: Option<compute::Slot>,
    pub(crate) simulation_checkpoint: Option<compute::Checkpoint>,
    /// True when a later exposure on this installation may revisit this frame's
    /// shutter-open solver state (multi-frame clip, still pass, or kept session).
    pub(crate) retain_simulation_checkpoint: bool,
    pub(crate) compute_commands: Option<wgpu::Buffer>,
    pub(crate) geometry: crate::pipelines::GeometrySnapshot,
    pub(crate) view: ViewState,
    /// Native-resolution view for control outputs under temporal upsampling,
    /// created on first use; it shares the main view's packed planes (same transient).
    controls: Option<ViewState>,
    /// The other spatial/temporal recording for an animated shutter. Both share
    /// the output texture; only the selected recording supplies this exposure.
    shutter_view: Option<ViewState>,
    capture_images: bool,
    seed_views: Vec<crate::render_images::CaptureView>,
    seed_queries: Option<wgpu::QuerySet>,
    pub(crate) image_views: Vec<crate::render_images::CaptureView>,
    pub(crate) evaluated_lights: Vec<Light>,
    /// Frame-private material records for inputs published during a sample.
    pub(crate) materials: Option<materials::FrameMaterials>,
    pub(crate) changes: values::ChangeTracker,
    /// Consecutive colour samples share time-dependent scene work within one exposure.
    pub(crate) reuse_values: bool,
    pub(crate) volume_endpoints: bool,
    published_volume: Option<compute::SimulationShutterSample>,
    /// Simulated volume generations this exposure has published.
    pub(crate) volume_generations: crate::dense::Generations,
    /// Decoded sparse generations carried across an immediate sparse-storage
    /// `FrameRedo` for the same nominal exposure request.
    pub(crate) redo_sparse_cache: Option<(vork_time::Request, crate::dense::Generations)>,
    published_instance_shutter: Option<compute::SimulationShutterSample>,
    published_instance_velocity: Vec<(u64, [u32; 2])>,
    /// Shutter sampled at nominal frame time, shared by all step intervals.
    pub(crate) exposure_shutter: Option<vork_scene::MotionBlur>,
    pub(crate) main_lighting: crate::values::ViewLightUniform,
    pub(crate) deforms: Vec<Option<EvaluatedGeometry>>,
    pub(crate) geometry_chain: crate::geometry_chain::Frame,
    pub(crate) geometry_bounds: Vec<Option<(Vec3,Vec3)>>,
    /// Frame-private TLAS and deformed BLAS of scenes with a ray technique.
    pub(crate) rays: Option<crate::rt::FrameRays>,
    pub(crate) camera_data: CameraRecord,
    pub(crate) objects: wgpu::Buffer,
    pub(crate) worlds: Vec<Mat4>,
    pub(crate) previous_worlds: Vec<Mat4>,
    pub(crate) animation_values: animation::Samples,
    pub(crate) previous_animation_values: animation::Samples,
    pub(crate) offset_values: values::OffsetValues,
    pub(crate) sampled_nodes: Vec<Option<install::EvalNode>>,
    pub(crate) previous_nodes: Vec<Option<install::EvalNode>>,
    pub(crate) object_values: std::sync::Arc<Vec<Object>>,
    pub(crate) instance_poses: Option<crate::instance_poses::Slot>,
    pub(crate) sample_upload: wgpu::Buffer,
    pub(crate) exposure_upload: Vec<(wgpu::Buffer, Vec<u8>)>,
    batch_uploads: bool,
    #[cfg(test)]
    pub(crate) largest_sample_upload: u64,
    #[cfg(test)]
    spill_page_snapshots: Option<(wgpu::Buffer, u64)>,
    pub(crate) shadow_bind: wgpu::BindGroup,
    probe_feedback: Option<(crate::probes::Feedback, wgpu::Buffer)>,
    probe_demand: Option<std::sync::Arc<std::sync::Mutex<crate::probes::Demand>>>,

    pub(crate) ring: crate::ring::Entry,
    pub(crate) spare_ring: std::collections::VecDeque<crate::ring::Entry>,
    pub(crate) queries: wgpu::QuerySet,
    sample_queries: Vec<wgpu::QuerySet>,
    pub(crate) query_resolve: wgpu::Buffer,
    pub(crate) query_readback: wgpu::Buffer,
    shader_error_readback: Option<wgpu::Buffer>,
    computed_bounds: computed_geometry::BoundsPublication,
    pub(crate) photon_bounds: Option<crate::photon_bounds::Frame>,
    pub(crate) point_publication: point_publication::Frame,
    environment_diagnostics:Option<crate::environment::Validation>,
    nonfinite_readback: Option<wgpu::Buffer>,
    /// Display exposure report of the final colour sample.
    exposure_report: crate::display_stats::Stats,
    pub(crate) pending: bool,
    flight_ownership: crate::command_finish::FlightOwnership,
    pub(crate) completed: Option<CompletedFrame>,
    pub(crate) submission: Option<wgpu::SubmissionIndex>,
    /// Scene time of the submitted frame and the work it runs, named when the GPU fails it.
    submitted_time: f32,
    /// What drew the submitted frame's path transport (FrameTiming::path_kernel).
    path_kernel: Option<&'static str>,
    work: std::sync::Arc<str>,
    /// Collect optional named GPU timings and nonfinite diagnostics.
    pub profile: bool,
    /// Sample cost estimates rescaled from the last collected group envelopes.
    sample_gpu_ms: Vec<f64>,
    span_gpu_ms: Vec<Option<f64>>,
    group_ends: Vec<bool>,
    /// CPU-bound flights submit ready validation prefixes; cold flights defer.
    /// Capture per-frame OIDN beauty and guides for cross-frame sequence denoising.
    pub(crate) sequence_capture: bool,
    pub(crate) captured_denoised: Option<crate::denoise::DenoisedCapture>,
    pub(crate) captured_uniform: Option<crate::Uniform>,
    pub(crate) nominal_uniform: Option<crate::Uniform>,
    nominal_compositor: bool,
    defer_noisy_saved: bool,
    pub(crate) captured_compositor: Option<crate::compositor::SequenceSnapshot>,
    compositor_snapshot_pool: Vec<crate::compositor::SequenceSnapshot>,
    pub(crate) stream_samples: bool,
    pub(crate) sample_window: Option<crate::shot::SampleWindow>,
    pub(crate) stop_still: Option<std::sync::Arc<dyn crate::shot::StopSignal>>,
    pub(crate) aborted_by_stop: bool,
    pub(crate) realtime: crate::realtime::RealtimeOverrides,
    pub(crate) read_pixels: bool,
    pub(crate) cpu_ms: f64,
    denoise_ms: denoise::Timing,
    pub(crate) display_exposure_gain: f32,
    pub(crate) prep_ms: f64,
    pub(crate) finish_ms: f64,
    /// This slot's probe volume update bindings (its TLAS, hits and globals).
    probes: Option<crate::probes::Slot>,
    pub(crate) fibre: Option<crate::fibre_transport::Slot>,
    sample_spans: Vec<u128>,
    sample_segments: crate::command_finish::Segments,
}
/// An accepted queued exposure, held in its existing output entry while another
/// slot grows. It owns the mapped-pixel lease and the original completion fence.
pub(crate) struct CompletedFrame {
    nominal_frame: u32,
    nominal_request: vork_time::Request,
    time: f32,
    outputs: ReadbackOutputs,
    profile: bool,
    write_color: bool,
    submission: wgpu::SubmissionIndex,
    readback: FrameReadback,
}
impl std::ops::Deref for FrameSlot {
    type Target = ViewState;
    fn deref(&self) -> &ViewState {
        &self.view
    }
}
impl std::ops::DerefMut for FrameSlot {
    fn deref_mut(&mut self) -> &mut ViewState {
        &mut self.view
    }
}
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub struct NonfiniteCounts {
    pub shade: u64,
    pub resolve: u64,
}
#[derive(Debug, Clone)]
pub struct FrameTiming {
    pub cpu_prepare_ms: f64,
    pub cpu_submit_ms: f64,
    pub cpu_finish_ms: f64,
    /// Host wall time submitting and waiting for OIDN inputs; includes preceding render work.
    pub denoise_wait_ms: f64,
    /// Host wall time unpacking and preparing CPU OIDN inputs; zero for GPU interop.
    pub denoise_pack_ms: f64,
    /// OIDN buffer transfers, filter commit and execution wall time (CPU or GPU backend).
    pub denoise_filter_ms: f64,
    /// Host wall time repacking and queuing CPU denoised output; zero for GPU interop.
    pub denoise_upload_ms: f64,
    /// Summed work, or elapsed GPU time when a top-level span is unavailable.
    pub gpu_ms: f64,
    /// Source of gpu_ms: named GPU timestamps or the enclosing elapsed interval.
    pub timing_source: &'static str,
    /// Bad RGBA evaluations summed across views and exposure samples, diagnostics only.
    pub nonfinite: Option<NonfiniteCounts>,
    /// Non-finite light contributions dropped, collected even without diagnostics.
    pub dropped_light_samples: u64,
    /// Camera path samples zeroed before accumulation for non-finite transport.
    pub dropped_path_samples: u64,
    /// Exact counts and bounded witnesses for the camera and named sampled-image views.
    pub invalid_pixels: std::collections::BTreeMap<String, InvalidPixels>,
    pub terminated_medium_paths: u64,
    pub subsurface_walks: u64,
    pub capped_subsurface_walks: u64,
    /// Absolute luminance sum of evaluated path radiance discarded by fog caps.
    /// Includes catcher auxiliary paths; excludes the unknown untraced tail.
    pub discarded_medium_radiance: f64,
    /// First-to-last written GPU timestamp, including intervals between named spans.
    pub gpu_elapsed_ms: f64,
    /// Named GPU spans in milliseconds, summed over shutter samples. Incomplete spans are omitted.
    pub gpu_spans_ms: Vec<(&'static str, f64)>,
    /// Camera sample slots accumulated through this frame, including any retained prefix.
    pub sample_count: usize,
    /// This frame drew at least one superset fallback: a background variant of its
    /// scene had not landed when the exposure was submitted.
    pub variants_pending: bool,
    /// The kernel that drew this frame's path transport, snapshotted when the
    /// exposure was submitted. None without path transport.
    pub path_kernel: Option<&'static str>,
}
impl FrameTiming {
    pub(crate) fn gpu_work_ms(&self) -> Option<f64> {
        (self.timing_source == "gpu_timestamp").then_some(self.gpu_ms)
    }

    pub(crate) fn gpu_pass_complete(&self) -> bool {
        timing::spans_complete(&self.gpu_spans_ms)
    }
}
/// Storage precision is chosen once when a frame slot is installed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ReadbackPrecision {
    #[default]
    Packed,
    Float,
}
#[derive(Clone, Copy, Debug, Default)]
pub struct FloatOutputs {
    pub color: bool,
    pub noisy_image: bool,
    pub depth: bool,
    pub normals: bool,
    pub motion: bool,
}
impl FloatOutputs {
    pub const NONE: Self = Self {
        color: false,
        noisy_image: false,
        depth: false,
        normals: false,
        motion: false,
    };
    pub const ALL: Self = Self {
        color: true,
        noisy_image: false,
        depth: true,
        normals: true,
        motion: true,
    };
    pub fn any(self) -> bool {
        self.color || self.noisy_image || self.depth || self.normals || self.motion
    }
}
/// Optional `std/path` EXR pass families (zero GPU cost when all false).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PathPassOutputs {
    /// Colored lighting layers (diffuse, glossy, transmission, volume, emission, environment; direct/indirect).
    pub lighting: bool,
    /// Per-pixel online Welford RGB variance of the sample mean (`M2 / (N * (N - 1))`).
    pub variance: bool,
    /// Exported OIDN/denoiser guides (`denoising_albedo`, `denoising_normal`).
    pub denoise_guides: bool,
    /// Exposure-averaged first-surface normal in world space.
    pub world_normal: bool,
    /// World position of the first exposure sample at the visible surface.
    pub position: bool,
    pub vector: bool,
    pub uv: bool,
    pub ao: bool,
    pub material_index: bool,
    pub sample_count: bool,
    pub mist: bool,
    pub lobe_colors: bool,
    /// Extra denoiser guides (`roughness`, `specular_hit_distance`, `bounce_albedo`, `bounce_normal`).
    pub extra_guides: bool,
}
impl PathPassOutputs {
    pub const NONE: Self = Self {
        lighting: false,
        variance: false,
        denoise_guides: false,
        world_normal: false,
        position: false,
        vector: false,
        uv: false,
        ao: false,
        material_index: false,
        sample_count: false,
        mist: false,
        lobe_colors: false,
        extra_guides: false,
    };
    pub fn any(self) -> bool {
        self.lighting || self.variance || self.denoise_guides || self.world_normal || self.position || self.vector || self.uv || self.ao || self.material_index || self.mist || self.sample_count || self.lobe_colors || self.extra_guides
    }
    pub fn contains(self, other: Self) -> bool {
        (self.lighting || !other.lighting)
            && (self.variance || !other.variance)
            && (self.denoise_guides || !other.denoise_guides)
            && (self.world_normal || !other.world_normal)
            && (self.position || !other.position)
            && (self.vector || !other.vector)
            && (self.uv || !other.uv)
            && (self.ao || !other.ao)
            && (self.material_index || !other.material_index)
            && (self.sample_count || !other.sample_count)
            && (self.mist || !other.mist)
            && (self.lobe_colors || !other.lobe_colors)
            && (self.extra_guides || !other.extra_guides)
    }
}
/// Unpacked colored `std/path` lighting layers (`direct + indirect = total`).
#[derive(Clone)]
pub struct LightingLayers {
    pub diffuse_direct: Vec<[f32; 3]>,
    pub diffuse_indirect: Vec<[f32; 3]>,
    pub glossy_direct: Vec<[f32; 3]>,
    pub glossy_indirect: Vec<[f32; 3]>,
    pub transmission_direct: Vec<[f32; 3]>,
    pub transmission_indirect: Vec<[f32; 3]>,
    pub volume_direct: Vec<[f32; 3]>,
    pub volume_indirect: Vec<[f32; 3]>,
    pub emission: Vec<[f32; 3]>,
    pub environment: Vec<[f32; 3]>,
}
/// Packed GPU planes to transfer for CPU outputs. Depth and IDs share a plane.
#[derive(Clone, Copy, Debug, Default)]
pub struct ReadbackOutputs {
    pub color: bool,
    /// Display-referred RGBA16 colour, packed by the display stage into its staging planes.
    pub color16: bool,
    pub depth_ids: bool,
    pub normals: bool,
    pub motion: bool,
    pub float: FloatOutputs,
    pub aovs: bool,
    pub light_groups: bool,
    pub cryptomatte: bool,
    pub path_passes: PathPassOutputs,
}
impl ReadbackOutputs {
    pub const ALL: Self = Self {
        color: true,
        color16: false,
        depth_ids: true,
        normals: true,
        motion: true,
        float: FloatOutputs::NONE,
        aovs: true,
        light_groups: false,
        cryptomatte: false,
        path_passes: PathPassOutputs::NONE,
    };
    pub fn any(self) -> bool {
        self.color || self.color16 || self.depth_ids || self.normals || self.motion || self.aovs || self.light_groups || self.cryptomatte || self.path_passes.any() || self.float.any()
    }
    pub(crate) fn has_controls(self) -> bool {
        self.depth_ids || self.normals || self.motion || self.path_passes.material_index
            || self.float.depth || self.float.normals || self.float.motion
    }
    /// Every plane `other` requests is one of these.
    pub fn contains(self, other: Self) -> bool {
        let (a, b) = (self, other);
        (a.aovs || !b.aovs)
            && (a.light_groups || !b.light_groups)
            && (a.cryptomatte || !b.cryptomatte)
            && a.path_passes.contains(b.path_passes)
            && (a.color || !b.color)
            && (a.color16 || !b.color16)
            && (a.depth_ids || !b.depth_ids)
            && (a.normals || !b.normals)
            && (a.motion || !b.motion)
            && (a.float.color || !b.float.color)
            && (a.float.noisy_image || !b.float.noisy_image)
            && (a.float.depth || !b.float.depth)
            && (a.float.normals || !b.float.normals)
            && (a.float.motion || !b.float.motion)
    }
}
#[derive(Clone)]
pub struct AovPixels {
    pub kind: vork_scene::v2::AovType,
    pub pixels: Vec<[f32;4]>,
}
#[derive(Clone)]
pub struct FrameOutput {
    /// Named scene-linear program AOVs, associated with surface coverage.
    pub aovs: std::collections::BTreeMap<String,AovPixels>,
    /// Named scene-linear source light groups (raw RGB before denoising or compositor).
    pub light_groups: std::collections::BTreeMap<String, Vec<[f32; 3]>>,
    /// Ranked Cryptomatte 1.2.0 float32 RGBA layers (`levels / 2` layers per active type).
    pub cryptomatte: std::collections::BTreeMap<crate::CryptoType, Vec<Vec<[f32; 4]>>>,
    /// Per-frame Cryptomatte pool and rank-truncation statistics.
    pub crypto_stats: Option<crate::CryptoFrameStats>,
    /// Colored `std/path` lighting layers (`direct + indirect = total`).
    pub lighting_layers: Option<LightingLayers>,
    /// Per-pixel online Welford RGB variance of the sample mean (`M2 / (N * (N - 1))`).
    pub variance: Option<Vec<[f32; 3]>>,
    /// Resolved denoising albedo guide (same coverage normalization as OIDN).
    pub denoising_albedo: Option<Vec<[f32; 3]>>,
    /// Resolved world-space denoising shading normal guide (unrenormalized multi-sample average).
    pub denoising_normal: Option<Vec<[f32; 3]>>,
    /// Multi-sample averaged primary surface effective roughness in `[0, 1]`.
    pub roughness: Option<Vec<f32>>,
    /// Multi-sample averaged specular/transmission first-bounce hit distance in metres.
    pub specular_hit_distance: Option<Vec<f32>>,
    /// Exposure-averaged first-surface normal in world space.
    pub world_normal: Option<Vec<[f32; 3]>>,
    /// World position of the first exposure sample at the visible surface.
    pub position: Option<Vec<[f32; 3]>>,
    /// First-rough-bounce albedo guide through smooth mirrors/glass.
    pub bounce_albedo: Option<Vec<[f32; 3]>>,
    /// First-rough-bounce world-space shading normal guide.
    pub bounce_normal: Option<Vec<[f32; 3]>>,
    /// Mean path bounce count across exposure samples.
    pub bounce_count: Option<Vec<f32>>,
    /// Fraction of exposure samples with a caustic contribution or caustic path.
    pub mask_caustic: Option<Vec<f32>>,
    /// Fraction of exposure samples interacting with participating media.
    pub mask_volume: Option<Vec<f32>>,
    /// Fraction of exposure samples hitting hair/curve strands.
    pub mask_hair: Option<Vec<f32>>,
    pub rgba: Vec<u8>,
    /// Display-referred RGBA, 16 bits per component; filled for `ReadbackOutputs::color16`.
    pub rgba16: Vec<[u16; 4]>,
    pub depth_u16: Vec<u16>,
    /// Multiply each packed depth count by this frame’s scale to obtain metres.
    pub depth_unit_m: f32,
    pub ids: Vec<u16>,
    pub normals: Vec<u8>,
    pub motion: Vec<[u16; 2]>,
    /// Premultiplied scene-linear radiance before exposure and display conversion.
    pub linear_rgba: Option<Vec<[f32; 4]>>,
    /// Raw combined premultiplied scene-linear radiance before denoising and compositor.
    pub noisy_rgba: Option<Vec<[f32; 4]>>,
    /// View-axis metres; Blender Z background sentinel 1e10.
    pub depth_f32: Option<Vec<f32>>,
    /// Signed normalized view-space normals; zero for background.
    pub normals_f32: Option<Vec<[f32; 3]>>,
    /// Current minus previous pixel position; +x right, +y down.
    pub lobe_colors: Option<[Vec<[f32; 3]>; 3]>,
    pub material_index: Option<Vec<f32>>,
    pub sample_count: Option<Vec<f32>>,
    pub mist: Option<Vec<f32>>,
    pub ao: Option<Vec<[f32; 3]>>,
    pub uv: Option<Vec<[f32; 3]>>,
    pub vector: Option<Vec<[f32; 4]>>,
    pub motion_f32: Option<Vec<[f32; 2]>>,
    pub camera: serde_json::Value,
    pub exposure: Option<crate::Exposure>,
    pub timing: FrameTiming,
}
/// Frame metadata and a mapped pixel lease; cloning shares both without copies.
#[derive(Clone)]
pub struct FrameReadback {
    pub camera: CameraRecord,
    /// Display exposure report; None when the frame wrote no colour.
    pub exposure: Option<crate::Exposure>,
    pub(crate) uncovered_pixels: u64,
    pub crypto_stats: Option<crate::CryptoFrameStats>,
    pub timing: FrameTiming,
    readback: Option<std::sync::Arc<ReadbackLease>>,
    pub(crate) credit: Option<std::sync::Arc<crate::ring::Lease>>,
}
struct ReadbackLease {
    neutral_motion: bool,
    shutter_vector_zero: bool,
    // Multiple output destinations may read this mapped staging buffer concurrently
    // on the shared output Rayon pool (`ExrDirect` runs parallel scanline compression
    // while another writer unpacks the same frame). `wgpu::Buffer::get_mapped_range`
    // permits concurrent immutable views without an external lock; serializing with a
    // mutex across Rayon work-stealing self-deadlocks the pool.
    buffer: wgpu::Buffer,
    pixel_count: usize,
    outputs: ReadbackOutputs,
    aovs: Vec<vork_scene::v2::Aov>,
    aov_base: usize,
    noisy_base: Option<usize>,
    light_groups: Vec<String>,
    light_group_base: Option<usize>,
    crypto_types: Vec<crate::CryptoType>,
    crypto_levels: u32,
    crypto_base: Option<usize>,
    lighting_base: Option<usize>,
    variance_base: Option<usize>,
    denoise_guides_base: Option<usize>,
    world_normal_base: Option<usize>,
    uv_base: Option<usize>,
    ao_base: Option<usize>,
    material_index_base: Option<usize>,
    sample_count_base: Option<usize>,
    mist_base: Option<usize>,
    lobe_colors_base: Option<usize>,
    position_base: Option<usize>,
    extra_guides_base: Option<usize>,
    /// First display staging plane; it holds RGBA16 after the display stage.
    display_base: Option<usize>,
    has_catchers: bool,
}
impl Drop for ReadbackLease {
    fn drop(&mut self) {
        self.buffer.unmap();
    }
}
fn read_plane_f32(mapped: &[u8], plane: usize, count: usize) -> Vec<f32> {
    let start = plane * count * 4;
    let slice = &mapped[start..start + count * 4];
    let mut out = Vec::with_capacity(count);
    #[cfg(target_endian = "little")]
    if let Ok(floats) = bytemuck::try_cast_slice::<u8, f32>(slice) {
        out.extend_from_slice(floats);
        return out;
    }
    out.extend(slice.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)));
    out
}

/// Unpack `N` consecutive planar float buffers in L1-friendly strips so GPU
/// readback staging memory is read in contiguous bursts rather than striding
/// across full planes per pixel.
fn read_planes_array<const N: usize>(mapped: &[u8], base_plane: usize, count: usize) -> Vec<[f32; N]> {
    const STRIP: usize = 1024;
    let mut out = Vec::with_capacity(count);
    let mut strip = [[0f32; STRIP]; N];
    let mut offset = 0;
    while offset < count {
        let len = (count - offset).min(STRIP);
        for c in 0..N {
            let byte_start = ((base_plane + c) * count + offset) * 4;
            let bytes = &mapped[byte_start..byte_start + len * 4];
            #[cfg(target_endian = "little")]
            if let Ok(floats) = bytemuck::try_cast_slice::<u8, f32>(bytes) {
                strip[c][..len].copy_from_slice(floats);
                continue;
            }
            for (dst, src) in strip[c][..len].iter_mut().zip(bytes.as_chunks::<4>().0) {
                *dst = f32::from_le_bytes(*src);
            }
        }
        for i in 0..len {
            out.push(std::array::from_fn(|c| strip[c][i]));
        }
        offset += len;
    }
    out
}

impl FrameReadback {
    /// Whether this readback can feed a beauty-only EXR encoder directly from
    /// its mapped planar float buffers without unpacking into an intermediate
    /// interleaved `Vec<[f32; 4]>`.
    pub(crate) fn can_encode_beauty_exr_direct(&self, width: u32, height: u32) -> bool {
        !self.timing.invalid_pixels.contains_key("camera")
            && self.readback.as_ref().is_some_and(|raw| {
                raw.outputs.float.color
                    && raw.pixel_count == (width as usize).saturating_mul(height as usize)
            })
    }

    /// Borrow the mapped planar float RGBA buffers (R, G, B, A planes starting
    /// at `FLOAT_COLOR_PLANE`).
    pub(crate) fn with_float_color_planes<R>(
        &self,
        width: u32,
        height: u32,
        f: impl FnOnce(&[u8], usize) -> R,
    ) -> Option<R> {
        if !self.can_encode_beauty_exr_direct(width, height) {
            return None;
        }
        let raw = self.readback.as_ref()?;
        let mapped = raw.buffer.get_mapped_range(..);
        Some(f(&mapped, raw.pixel_count))
    }

    #[cfg(test)]
    pub(crate) fn test_mapped_color_readback(
        buffer: wgpu::Buffer,
        pixel_count: usize,
        outputs: ReadbackOutputs,
        credit: Option<std::sync::Arc<crate::ring::Lease>>,
    ) -> Self {
        Self {
            camera: CameraRecord::new(glam::Mat4::IDENTITY, glam::Mat4::IDENTITY, [1, 1], None, 100.),
            exposure: None,
            uncovered_pixels: 0,
            crypto_stats: None,
            timing: FrameTiming {
                cpu_prepare_ms: 0.,
                cpu_submit_ms: 0.,
                cpu_finish_ms: 0.,
                denoise_wait_ms: 0.,
                denoise_pack_ms: 0.,
                denoise_filter_ms: 0.,
                denoise_upload_ms: 0.,
                gpu_ms: 0.,
                nonfinite: None,
                dropped_light_samples: 0,
                dropped_path_samples: 0,
                invalid_pixels: Default::default(),
                terminated_medium_paths: 0,
                capped_subsurface_walks: 0,
                subsurface_walks: 0,
                discarded_medium_radiance: 0.,
                gpu_elapsed_ms: 0.,
                timing_source: "unmeasured",
                gpu_spans_ms: vec![],
                sample_count: 1,
                variants_pending: false,
                path_kernel: None,
            },
            readback: Some(std::sync::Arc::new(ReadbackLease {
                neutral_motion: false,
                shutter_vector_zero: false,
                buffer,
                pixel_count,
                outputs,
                aovs: Vec::new(),
                aov_base: constants::FLOAT_OUTPUT_PLANES as usize,
                noisy_base: None,
                light_groups: Vec::new(),
                light_group_base: None,
                crypto_types: Vec::new(),
                crypto_levels: 0,
                crypto_base: None,
                lighting_base: None,
                variance_base: None,
                denoise_guides_base: None,
                world_normal_base: None,
                uv_base: None,
                ao_base: None,
                material_index_base: None,
                sample_count_base: None,
                mist_base: None,
                lobe_colors_base: None,
                position_base: None,
                extra_guides_base: None,
                display_base: None,
                has_catchers: false,
            })),
            credit,
        }
    }

    /// Unpack on the caller's thread; the CLI calls this only on PNG workers.
    pub fn unpack(self) -> Result<FrameOutput> {
        let mut output = FrameOutput {
            aovs: Default::default(),
            light_groups: Default::default(),
            cryptomatte: Default::default(),
            crypto_stats: self.crypto_stats,
            lighting_layers: None,
            variance: None,
            denoising_albedo: None,
            denoising_normal: None,
            roughness: None,
            specular_hit_distance: None,
            world_normal: None,
            position: None,
            bounce_albedo: None,
            bounce_normal: None,
            bounce_count: None,
            mask_caustic: None,
            mask_volume: None,
            mask_hair: None,
            rgba: Vec::new(),
            rgba16: Vec::new(),
            depth_u16: Vec::new(),
            depth_unit_m: self.camera.depth_unit_m,
            ids: Vec::new(),
            normals: Vec::new(),
            motion: Vec::new(),
            linear_rgba: None,
            noisy_rgba: None,
            depth_f32: None,
            normals_f32: None,
            lobe_colors: None,
            material_index: None,
            sample_count: None,
            mist: None,
            ao: None,
            uv: None,
            vector: None,
            motion_f32: None,
            camera: self.camera.into_value(),
            exposure: self.exposure,
            timing: self.timing,
        };
        if let Some(raw) = self.readback {
            let mapped = raw.buffer.get_mapped_range(..);
            let count = raw.pixel_count;
            let rgba = if raw.outputs.color {
                mapped[..count * 4].to_vec()
            } else {
                Vec::new()
            };
            let mut depth = Vec::with_capacity(if raw.outputs.depth_ids { count } else { 0 });
            let mut ids = Vec::with_capacity(if raw.outputs.depth_ids { count } else { 0 });
            if raw.outputs.depth_ids {
                for b in mapped[count * 4..count * 8].chunks_exact(4) {
                    let v = u32::from_le_bytes(b.try_into().unwrap());
                    depth.push(v as u16);
                    ids.push((v >> 16) as u16);
                }
            }
            let normals = if raw.outputs.normals {
                mapped[count * 8..count * 12]
                    .chunks_exact(4)
                    .flat_map(|v| v[..3].iter().copied())
                    .collect()
            } else {
                Vec::new()
            };
            let motion = if raw.outputs.motion {
                mapped[count * 12..count * 16]
                    .chunks_exact(4)
                    .map(|b| {
                        let v = u32::from_le_bytes(b.try_into().unwrap());
                        [v as u16, (v >> 16) as u16]
                    })
                    .collect()
            } else {
                Vec::new()
            };
            if raw.outputs.color16 {
                // pack2x16unorm: the first component in the low half of each word.
                let base = raw.display_base.context("16-bit colour readback requires a display stage")?;
                const STRIP: usize = 1024;
                let mut rgba16 = Vec::with_capacity(count);
                let mut rg_strip = [0u32; STRIP];
                let mut ba_strip = [0u32; STRIP];
                let mut offset = 0;
                while offset < count {
                    let len = (count - offset).min(STRIP);
                    for (plane, strip) in [(base, &mut rg_strip), (base + 1, &mut ba_strip)] {
                        let byte_start = (plane * count + offset) * 4;
                        let bytes = &mapped[byte_start..byte_start + len * 4];
                        #[cfg(target_endian = "little")]
                        if let Ok(words) = bytemuck::try_cast_slice::<u8, u32>(bytes) {
                            strip[..len].copy_from_slice(words);
                            continue;
                        }
                        for (dst, src) in strip[..len].iter_mut().zip(bytes.as_chunks::<4>().0) {
                            *dst = u32::from_le_bytes(*src);
                        }
                    }
                    for i in 0..len {
                        let (rg, ba) = (rg_strip[i], ba_strip[i]);
                        rgba16.push([rg as u16, (rg >> 16) as u16, ba as u16, (ba >> 16) as u16]);
                    }
                    offset += len;
                }
                output.rgba16 = rgba16;
            }
            if raw.outputs.aovs && !raw.has_catchers {
                output.aovs.insert("shadow_catcher".into(),AovPixels {kind:vork_scene::v2::AovType::Color,pixels:vec![[1.,1.,1.,1.];count]});
            }
            if raw.outputs.float.color {
                output.linear_rgba = Some(read_planes_array::<4>(&mapped, constants::FLOAT_COLOR_PLANE, count));
            }
            if raw.outputs.float.noisy_image {
                let base = raw.noisy_base.context("noisy_image readback plane missing")?;
                output.noisy_rgba = Some(read_planes_array::<4>(&mapped, base, count));
            }
            if raw.outputs.float.depth {
                output.depth_f32 = Some(read_plane_f32(&mapped, constants::FLOAT_DEPTH_PLANE, count));
            }
            if raw.outputs.float.normals {
                output.normals_f32 = Some(read_planes_array::<3>(&mapped, constants::FLOAT_NORMAL_PLANE, count));
            }
            if raw.outputs.float.motion {
                output.motion_f32 = Some(read_planes_array::<2>(&mapped, constants::FLOAT_MOTION_PLANE, count));
            }
            if raw.outputs.path_passes.vector {
                output.vector = Some(if raw.neutral_motion || raw.shutter_vector_zero {
                    vec![[0.; 4]; count]
                } else {
                    let vectors = read_planes_array::<4>(&mapped, constants::FLOAT_OUTPUT_PLANES as usize, count);
                    if vectors.iter().flatten().any(|value| !value.is_finite()) {
                        return Err(anyhow::Error::new(VectorReadbackError).context(crate::failure::FailureKind::Usage));
                    }
                    vectors
                });
            }
            if raw.outputs.aovs {
                for (i,aov) in raw.aovs.iter().enumerate() {
                    if aov.name=="shadow_catcher" && !raw.has_catchers {continue;}
                    output.aovs.insert(aov.name.clone(),AovPixels{kind:aov.kind,pixels:read_planes_array::<4>(&mapped, raw.aov_base + i * 4, count)});
                }
            }
            if raw.outputs.light_groups {
                if let Some(base) = raw.light_group_base {
                    for (i, name) in raw.light_groups.iter().enumerate() {
                        output.light_groups.insert(
                            name.clone(),
                            read_planes_array::<3>(&mapped, base + i * 3, count),
                        );
                    }
                }
            }
            if raw.outputs.cryptomatte {
                if let Some(base) = raw.crypto_base {
                    let levels = raw.crypto_levels as usize;
                    let layers_per_type = levels / 2;
                    for (t, &kind) in raw.crypto_types.iter().enumerate() {
                        let type_base = base + t * (levels * 2);
                        let mut layers = Vec::with_capacity(layers_per_type);
                        for layer in 0..layers_per_type {
                            layers.push(read_planes_array::<4>(&mapped, type_base + layer * 4, count));
                        }
                        output.cryptomatte.insert(kind, layers);
                    }
                }
            }
            if raw.outputs.path_passes.lighting {
                if let Some(base) = raw.lighting_base {
                    let read_rgb = |slot: usize| -> Vec<[f32; 3]> {
                        read_planes_array::<3>(&mapped, base + slot * 3, count)
                    };
                    output.lighting_layers = Some(LightingLayers {
                        diffuse_direct: read_rgb(0),
                        diffuse_indirect: read_rgb(1),
                        glossy_direct: read_rgb(2),
                        glossy_indirect: read_rgb(3),
                        transmission_direct: read_rgb(4),
                        transmission_indirect: read_rgb(5),
                        volume_direct: read_rgb(6),
                        volume_indirect: read_rgb(7),
                        emission: read_rgb(8),
                        environment: read_rgb(9),
                    });
                }
            }
            if raw.outputs.path_passes.variance {
                if let Some(base) = raw.variance_base {
                    output.variance = Some(read_planes_array::<3>(&mapped, base, count));
                }
            }
            if raw.outputs.path_passes.denoise_guides {
                if let Some(base) = raw.denoise_guides_base {
                    output.denoising_albedo = Some(read_planes_array::<3>(&mapped, base, count));
                    output.denoising_normal = Some(read_planes_array::<3>(&mapped, base + 3, count));
                }
            }
            if raw.outputs.path_passes.lobe_colors {
                let base = raw.lobe_colors_base.context("lobe colour planes missing")?;
                output.lobe_colors = Some(std::array::from_fn(|lobe| read_planes_array::<3>(&mapped, base + lobe*3, count)));
            }
            if raw.outputs.path_passes.mist {
                let base = raw.mist_base.context("mist plane missing")?;
                output.mist = Some(read_plane_f32(&mapped, base, count));
            }
            if raw.outputs.path_passes.sample_count {
                let base = raw.sample_count_base.context("sample count plane missing")?;
                output.sample_count = Some(read_plane_f32(&mapped, base, count));
            }
            if raw.outputs.path_passes.material_index {
                let base = raw.material_index_base.context("material index plane missing")?;
                output.material_index = Some(read_plane_f32(&mapped, base, count));
            }
            if raw.outputs.path_passes.ao {
                let base = raw.ao_base.context("AO plane missing")?;
                output.ao = Some(read_planes_array::<3>(&mapped, base, count));
            }
            if raw.outputs.path_passes.uv {
                let base = raw.uv_base.context("UV readback plane missing")?;
                let mut uv = read_planes_array::<3>(&mapped, base, count);
                for (pixel, [u, v, coverage]) in uv.iter_mut().enumerate() {
                    ensure!(u.is_finite() && v.is_finite() && coverage.is_finite(),
                        "UV pass overflow at pixel {pixel}; reduce texture coordinate magnitude");
                    // A finite importance-weighted estimate can exceed full coverage.
                    // Preserve the unassociated texture coordinate at that boundary.
                    if *coverage > 1. {
                        *u /= *coverage;
                        *v /= *coverage;
                        *coverage = 1.;
                    }
                }
                output.uv = Some(uv);
            }
            if raw.outputs.path_passes.world_normal {
                if let Some(base) = raw.world_normal_base {
                    output.world_normal = Some(read_planes_array::<3>(&mapped, base, count));
                }
            }
            if raw.outputs.path_passes.position {
                if let Some(base) = raw.position_base {
                    output.position = Some(read_planes_array::<3>(&mapped, base, count));
                }
            }
            if raw.outputs.path_passes.extra_guides {
                if let Some(base) = raw.extra_guides_base {
                    output.roughness = Some(read_plane_f32(&mapped, base, count));
                    output.specular_hit_distance = Some(read_plane_f32(&mapped, base + 1, count));
                    output.bounce_albedo = Some(read_planes_array::<3>(&mapped, base + 2, count));
                    output.bounce_normal = Some(read_planes_array::<3>(&mapped, base + 5, count));
                    output.bounce_count = Some(read_plane_f32(&mapped, base + 8, count));
                    output.mask_caustic = Some(read_plane_f32(&mapped, base + 9, count));
                    output.mask_volume = Some(read_plane_f32(&mapped, base + 10, count));
                    output.mask_hair = Some(read_plane_f32(&mapped, base + 11, count));
                }
            }
            drop(mapped);

            output.rgba = rgba;
            output.depth_u16 = depth;
            output.ids = ids;
            output.normals = normals;
            output.motion = motion;
            if raw.neutral_motion {
                output.motion.fill([32768,32768]);
                if let Some(motion)=&mut output.motion_f32 {motion.fill([0.,0.]);}
            }
            output.mark_invalid_pixels();
        }
        Ok(output)
    }
}
impl FrameOutput {
    // Delivery is after denoising, reconstruction, compositing and display.
    // The marker is opaque even when the failed sample had transparent coverage.
    fn mark_invalid_pixels(&mut self) {
        let Some(pixels) = self.timing.invalid_pixels.get("camera") else { return; };
        let rgba = vork_slang::registry::DIAGNOSTIC_MAGENTA_RGBA.to_le_bytes();
        let rgba16 = rgba.map(|c| u16::from(c) * 257);
        let linear = rgba.map(|c| f32::from(c) / 255.);
        for [x, y] in invalid_pixel_coordinates(&pixels.bitmap, pixels.extent) {
            let pixel = y as usize * pixels.extent[0] as usize + x as usize;
            if !self.rgba.is_empty() { self.rgba[pixel * 4..pixel * 4 + 4].copy_from_slice(&rgba); }
            if !self.rgba16.is_empty() { self.rgba16[pixel] = rgba16; }
            if let Some(output) = &mut self.linear_rgba { output[pixel] = linear; }
        }
    }
}
impl FrameSlot {
    fn views(&self) -> impl Iterator<Item = &ViewState> {
        std::iter::once(&self.view).chain(self.image_views.iter().chain(&self.seed_views).map(|capture| &capture.view))
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn view_light_group_allocations(&self) -> Vec<(String, Vec<String>, u32, u64)> {
        self.views()
            .map(|view| {
                (
                    view.diagnostic_name.clone(),
                    view.light_groups.clone(),
                    view.post.planes.light_group_count,
                    view.catcher_scratch_bytes,
                )
            })
            .collect()
    }

    pub(crate) fn new(
        s: &InstalledScene,
        r: &Renderer,
        precision: ReadbackPrecision,
    ) -> Result<Self> {
        Self::new_recording(s, r, precision, None, Self::static_volume_endpoints(s))
    }

    pub(crate) fn resume_ray_history(s: &InstalledScene, r: &Renderer,
        precision: ReadbackPrecision, history: Option<RayHistory>) -> Result<Self> {
        r.errors.check()?;
        let slot = Self::new_recording(s, r, precision, history, Self::static_volume_endpoints(s));
        r.errors.check()?;
        slot
    }

    pub(crate) fn into_ray_history(mut self) -> Option<RayHistory> {
        if self.pending || !self.changes.has_ray_structures() { return None; }
        let rays = self.rays.take()?;
        self.changes.retain_ray_history(&self.objects);
        Some(RayHistory { objects: self.objects, object_values: self.object_values,
            rays, changes: self.changes })
    }

    pub(crate) fn can_reuse_across_shots(&self, s: &InstalledScene) -> bool {
        !self.pending
            && self.compute.is_none()
            && s.compute.is_none()
            && self.sample_window.is_none()
            && self.ring.encoder_surfaces.is_empty()
            && self.spare_ring.is_empty()
            && self.ring.output.is_none()
    }

    pub(crate) fn matches_shot(&self, s: &InstalledScene, precision: ReadbackPrecision) -> bool {
        let gi_ready = s.gi_ready();
        let reflections_ready = s.reflections_ready();
        self.can_reuse_across_shots(s)
            && self.reservations == s.reservations
            && [self.view.width, self.view.height] == s.render.resolution
            && self.view.float_output == (precision == ReadbackPrecision::Float)
            && self.view.gi_ready == gi_ready
            && self.view.reflections_ready == reflections_ready
            && !self.geometry.stale(&s.geometry_pipelines)
            && self.volume_endpoints == Self::static_volume_endpoints(s)
    }

    pub(crate) fn prepare_for_shot_reuse(&mut self) {
        self.completed = None;
        self.ring.frame = None;
        self.sample_window = None;
        self.stop_still = None;
        self.aborted_by_stop = false;
        self.realtime = Default::default();
        self.view.stop_still = None;
        self.view.realtime = Default::default();
        self.stream_samples = false;
        self.warned_propagation_motion = false;
        self.sequence_capture = false;
        self.captured_denoised = None;
        self.captured_uniform = None;
        self.nominal_uniform = None;
        self.nominal_compositor = false;
        self.defer_noisy_saved = false;
        self.clear_sequence_snapshots();
    }

    pub(crate) fn recycle_compositor_snapshot(&mut self, snapshot: crate::compositor::SequenceSnapshot) {
        self.compositor_snapshot_pool.push(snapshot);
    }

    pub(crate) fn clear_sequence_snapshots(&mut self) {
        self.captured_compositor = None;
        self.compositor_snapshot_pool.clear();
    }

    fn static_volume_endpoints(s: &InstalledScene) -> bool {
        s.dense.as_ref().is_some_and(crate::dense::Dense::has_motion)
            && !s.animation.has_shutter_animation()
            && crate::plan::effective_shutter(&s.render).is_some_and(|m| m.shutter > 0.)
    }

    pub(crate) fn new_recording(s: &InstalledScene, r: &Renderer, precision: ReadbackPrecision,
        history: Option<RayHistory>, volume_endpoints: bool) -> Result<Self> {
        let retained_transients = s.transients.retain();
        let retained_shadows = s.retain_shadows()?;
        let d = &r.device;
        // Storage bindings need one complete record even when there are no draws.
        let (objects, object_values, retained_rays, changes) = match history {
            Some(history) => (history.objects, history.object_values, Some(history.rays), history.changes),
            None => {
                let values = gpu_objects(&s.objects);
                let objects = init(d, "frame objects", bytemuck::cast_slice(&values),
                    wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST);
                (objects, s.objects.clone(), None, values::ChangeTracker::default())
            }
        };
        let geometry_chain = crate::geometry_chain::Frame::new(r, s)?;
        let deforms = geometry_chain.outputs();
        let point_publication=point_publication::Frame::new(r,s,&deforms,&objects)?;
        let point_buffer=point_publication.buffer.clone();
        let no_clusters = init(
            d,
            "unclustered config",
            &[0; 32],
            wgpu::BufferUsages::UNIFORM,
        );
        let empty_mask = init(d, "unclustered mask", &[0; 4], wgpu::BufferUsages::STORAGE);
        let make_global = |uniform: &wgpu::Buffer,
                           lights: &wgpu::Buffer,
                           config: &wgpu::Buffer,
                           mask: &wgpu::Buffer,
                           objects: &wgpu::Buffer| {
            crate::view::global(s, d, uniform, lights, config, mask, objects, &point_buffer, None)
        };
        let dummy_lights = init(
            d,
            "empty light",
            bytemuck::bytes_of(&Light::zeroed()),
            wgpu::BufferUsages::STORAGE,
        );

        let mut rays = match retained_rays {
            Some(rays) => Some(rays),
            None => crate::rt::FrameRays::new(s, r, &objects, &deforms)?,
        };
        if let Some(rays) = rays.as_mut() { rays.resolve_hit_buffers(s, &deforms); }
        let shadow_bind = s.shadows().bind(s, d, rays.as_ref());
        r.errors.check()?;
        let image_targets: Vec<_> = s.graph.views.image_renders().map(|image| image.output.clone()).collect();
        let authored_normal_bytes = if s.authored_normal_warnings.rows.is_empty() { 0 } else {
            // One bit per GPU object row, rounded to the readback's word-pair stride.
            (s.objects.len() as u64).div_ceil(64) * 8
        };
        let frame_materials = (s.compute.as_ref().is_some_and(|c|c.has_material_attributes() || !c.material_buffer_copies.is_empty()) || s.dense.is_some() || s.draws.iter().any(|d|d.computed) || s.displacement.is_some() || s.animation.has_material_bindings()
            || (s.pipelines.denoise && !s.medium_vacuum.is_empty())
            || s.material_table.has_render_images() || s.checked_shader_capacity
            || (s.rays.is_some() && s.draws.iter().any(|draw|draw.evaluated())))
        .then(|| s.material_table.frame_with_images(r, &image_targets, s.spill_reservation(r),
            s.uses_device_path_pool(), s.dense.as_ref().filter(|_| volume_endpoints),
            s.reservations.sparse_volume_bytes, authored_normal_bytes)).transpose()?;
        let computed_bounds=computed_geometry::BoundsPublication::new(r,s,&deforms,frame_materials.as_ref());
        let compute_commands = s
            .compute
            .as_ref()
            .filter(|c| c.has_instances())
            .map(|_| compute::Compute::commands(r, &s.draws));
        let queries = d.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("GPU frame passes"),
            ty: wgpu::QueryType::Timestamp,
            count: timing::count(),
        });
        let geometry = crate::pipelines::GeometrySnapshot::capture(&s.geometry_pipelines);
        let view = ViewState::new(
            s,
            r,
            &geometry,
            &s.render,
            precision,
            &s.graph.views.entries[s.graph.views.camera],
            &queries,
            crate::view::SharedBindings {
                points: &point_buffer,
                point_commands: point_publication.commands.as_ref(),
                rays: rays.as_ref(),
                compute: compute_commands.as_ref(),
                objects: &objects,
                deforms: &deforms,
                materials: &frame_materials,
                shadow_bind: &shadow_bind,
                output: None,
            },
            s.main_subset.as_ref(),
        )?;
        let photon_bounds = crate::photon_bounds::Frame::new(
            r,
            s,
            &objects,
            frame_materials.as_ref().map_or_else(|| s.material_table.records(), |m| &m.records),
            view.lighting.active.then_some(&view.lighting.lights),
        );
        if let (Some(installed),Some(frame_rays))=(&s.rays,rays.as_mut()) {
            if let Some(plan)=&installed.emitter_weights {
                let hits=frame_rays.hits_bind(d);
                if let Some(slot)=&mut frame_rays.emitter_weights {slot.prepare(plan,s,d,&view.lighting,&objects,frame_materials.as_ref().unwrap_or_else(||s.material_table.shared_frame()),hits);}
            }
        }
        let probes = match (&s.probes, rays.as_ref()) {
            (Some(volume), Some(frame_rays)) => Some(volume.slot(s, d, &view, &objects, frame_rays,
                frame_materials.as_ref().map_or_else(|| s.material_table.bind(), |m| &m.bind))?),
            _ => None,
        };
        // Shadow bundles see the complete scene, independent of the visible subtree.
        let recorder = crate::bundles::Recorder {
            geometry: &geometry,
            shadow_bind: &shadow_bind,
            graph: &s.graph,
            transparent_instances: None,
            camera_instances: None,
            compute: compute_commands.as_ref(),
            point_commands: point_publication.commands.as_ref(),
            included: None,
            included_objects: None,
            fibre_capture: None,
            visibility: None,
            fragments: None,
            fragments_geometry: None,
            material_bind: frame_materials
                .as_ref()
                .map_or_else(|| s.material_table.bind(), |m| &m.bind),
            s,
            deforms: &deforms,
            r,
        };
        let fibre=s.fibre.as_ref().map(|p|crate::fibre_transport::Slot::new(&p.storage(),&recorder,|u|make_global(u,&dummy_lights,&no_clusters,&empty_mask,&objects))).transpose()?;
        let compute = s
            .compute
            .as_ref()
            .filter(|c| c.has_instances())
            .map(|c| {
                c.slot(
                    r,
                    s,
                    &objects,
                    compute_commands.as_ref().unwrap().clone(),
                )
            })
            .transpose()?;
        let buffer = |label, size, usage| {
            crate::gpu_memory::buffer(&d, &wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let query_resolve = buffer(
            "timestamps resolve",
            timing::resolve_stride() * s.plan.samples,
            wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
        );
        let query_readback = buffer(
            "timestamps readback",
            timing::resolve_stride() * s.plan.samples,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        );
        // Dirty uploads are known only after sample evaluation. Reserve no scene-
        // sized regions here: each recorded sample retains exactly its packed bytes.
        let batch_uploads = true;
        let sample_upload = buffer(
            "sample values", 4,
            wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        );
        let ring = crate::ring::Entry::new(
            d,
            &view.post.pixels,
            u64::from(view.width) * u64::from(view.height) * 4,
            view.float_output,
            s.readback,
            view.aovs.len(),
            view.post.planes,
        );
        let solids=crate::passes::path::solids(&s.draws,&s.roots,&s.materials)?;
        let mut boundary_names=vec![String::new();solids.count as usize];
        for (row,&solid) in solids.owners.iter().enumerate() {
            if solid==u32::MAX {continue;}
            let root=&s.roots[row];let name=&s.nodes[root.node].node.name;
            let name=if name.is_empty() {format!("node {}",root.node)} else {name.clone()};
            boundary_names[solid as usize]=root.placement_index().map_or_else(||name.clone(),|instance|format!("{name}[{instance}]"));
        }
        let mut offset_values = values::offset_storage(s);
        let instance_poses = offset_values.place_instances(s, r, &objects, compute.as_ref());
        let mut slot = Self {
            reservations: s.reservations,
            boundary_names,
            path_interior_bound: s.path_interior_bound,
            transmission_nodes: s.transmission_nodes.clone(),
            authored_normal_warnings: s.authored_normal_warnings.clone(),
            medium_ceilings: s.scene.materials.iter().enumerate().filter_map(|(i,(name,material))|
                Some((i as u32 + 1,(name.clone(),material.extinction_majorant?)))).collect(),
            computed_bounds,
            photon_bounds,
            point_publication,
            propagation_motion: s.scene.propagation.is_some(),
            warned_propagation_motion: false,
            _retained_shadows: retained_shadows,
            _retained_transients: retained_transients,
            probe_collection: s.probes.as_ref().map(|_| s.transients.probe_collection.clone()),
            probe_submission: None,
            publication_error: s.transients.recording_error.clone(),
            canvas_paints: Vec::new(),
            solver_receipts: Vec::new(),
            publication_sequence: None,
            publication_checks: (s.has_media || s.compute.is_some() || s.displacement.is_some() || s.implicit_fields.iter().any(|f|!f.statuses.is_empty()) || !image_targets.is_empty()).then(||s.transients.publication_checks.clone()),
            simulation_checkpoint: None,
            retain_simulation_checkpoint: true,
            slot_overflow: s.plan.decoupled.then(|| buffer(
                "visibility slot overflow readback", (4 + 4 * crate::passes::decoupled::FRAGMENT_NODES as u64) * (1 + s.graph.views.images.len() * if s.plan.effects.image_feedback {2} else {1}) as u64,
                wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            )),
            view,
            geometry,
            controls: None,
            shutter_view: None,
            capture_images: false,
            seed_views: Vec::new(),
            seed_queries: s.plan.effects.image_feedback.then(|| d.create_query_set(&wgpu::QuerySetDescriptor {label: Some("seed capture timestamps"), ty: wgpu::QueryType::Timestamp, count: timing::count()})),
            image_views: Vec::new(),
            evaluated_lights: Vec::new(),
            materials: frame_materials,
            compute,
            compute_commands,
            changes,
            reuse_values: false,
            volume_endpoints,
            published_volume: None,
            volume_generations: Default::default(),
            redo_sparse_cache: None,
            published_instance_shutter: None,
            published_instance_velocity: Vec::new(),
            nominal_frame: 0,
            nominal_request: vork_time::Request::Numeric(0.),
            sample_request: vork_time::Request::Numeric(0.),
            vector_endpoint_flags: 0,
            previous_request: vork_time::Request::Numeric(0.),
            exposure_cut: false,
            exposure_shutter: s.render.motion_blur.clone(),
            main_lighting: Default::default(),
            sample_upload,
            exposure_upload: Vec::new(),
            batch_uploads,
            #[cfg(test)]
            largest_sample_upload: 0,
            #[cfg(test)]
            spill_page_snapshots: None,
            deforms,
            geometry_chain,
            geometry_bounds: vec![None;s.draws.len()],
            rays,
            camera_data: CameraRecord::default(),
            objects,
            worlds: s.nodes.iter().map(|n| n.world).collect(),
            previous_worlds: s.nodes.iter().map(|n| n.world).collect(),
            animation_values: s.animation.samples(),
            previous_animation_values: s.animation.samples(),
            offset_values,
            instance_poses,
            sampled_nodes: values::sample_storage(&s.nodes),
            previous_nodes: values::sample_storage(&s.nodes),
            object_values,
            shadow_bind,
            probe_feedback: s.probes.as_ref().and_then(|p|p.feedback()).map(|source|
                (source,buffer("probe request status",4,wgpu::BufferUsages::MAP_READ|wgpu::BufferUsages::COPY_DST))),
            probe_demand: s.probes.as_ref().map(|p|p.demand.clone()),
            ring,
            spare_ring: std::collections::VecDeque::with_capacity(constants::OUTPUT_RING_DEPTH - 1),
            sample_queries: vec![queries.clone()],
            queries,
            query_resolve,
            nonfinite_readback: None,
            exposure_report: crate::display_stats::Stats::new(d),
            shader_error_readback: s.checked_shader_capacity.then(|| buffer("shader diagnostics readback", crate::materials::SHADER_DIAGNOSTICS_BYTES, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST)),
            environment_diagnostics:s.environment.diagnostics(r),
            query_readback,
            pending: false,
            flight_ownership: Default::default(),
            completed: None,
            submission: None,
            submitted_time: 0.,
            path_kernel: None,
            work: s.gpu_work().into(),
            profile: false,
            sample_gpu_ms: Vec::new(),
            span_gpu_ms: vec![None; constants::GPU_SPANS.len()],
            group_ends: Vec::new(),
            sequence_capture: false,
            captured_denoised: None,
            captured_uniform: None,
            nominal_uniform: None,
            nominal_compositor: false,
            defer_noisy_saved: false,
            captured_compositor: None,
            compositor_snapshot_pool: Vec::new(),
            stream_samples: false,
            stop_still: None,
            aborted_by_stop: false,
            realtime: Default::default(),
            sample_window: None,
            read_pixels: true,
            cpu_ms: 0.,
            denoise_ms: denoise::Timing::default(),
            prep_ms: 0.,
            finish_ms: 0.,
            probes,
            fibre,
            sample_spans: Vec::new(),
            sample_segments: Default::default(),
            display_exposure_gain: 1.,
        };
        for (index, image) in s.graph.views.image_renders().enumerate() {
            let desc = &s.graph.views.entries[s.graph.views.images.start + index];
            let view = crate::render_images::CaptureView::new(s, r, &mut slot, desc, image)?;
            slot.image_views.push(view);
            if s.plan.effects.image_feedback {
                let seed = crate::render_images::CaptureView::new(s, r, &mut slot, desc, image)?;
                slot.seed_views.push(seed);
            }
        }
        if slot.shader_error_readback.is_some() {
            let bytes = crate::materials::SHADER_DIAGNOSTICS_BYTES + authored_normal_bytes + slot.views()
                .map(|view| view.post.invalid_bitmap.end - view.post.invalid_bitmap.start).sum::<u64>();
            slot.shader_error_readback = Some(buffer("shader diagnostics readback", bytes,
                wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST));
        }
        Ok(slot)
    }
    pub(crate) fn advance_ring(&mut self) {
        self.completed = None;
        if let Some(next) = self.spare_ring.pop_front() {
            let previous = std::mem::replace(&mut self.ring, next);
            self.spare_ring.push_back(previous);
            if let Some((texture, bind)) = &self.ring.output {
                self.view.output = texture.clone();
                self.view.output_bind = bind.clone();
            }
        }
    }
    /// Set an acquired output surface before submitting this slot.
    pub fn set_output(
        &mut self,
        _s: &InstalledScene,
        r: &Renderer,
        output: wgpu::Texture,
    ) -> Result<()> {
        ensure!(
            !self.pending,
            "collect this frame slot before replacing its output"
        );
        ensure!(
            output.width() == self.view.width
                && output.height() == self.view.height
                && output.format() == r.output_format(),
            "output surface mismatch"
        );
        self.completed = None;
        // The exposure report reads the finished display image as a texture.
        ensure!(
            output.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING),
            "output surface needs TEXTURE_BINDING usage"
        );
        self.view.output_bind = r.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("encoder surface"),
            layout: &self.view.post.output_layout,
            entries: &[entry(
                0,
                wgpu::BindingResource::TextureView(&output.create_view(&Default::default())),
            )],
        });
        self.view.output = output;
        r.errors.check()?;
        Ok(())
    }
    /// Queues a frame. Receiver storage is sized once at its first capture;
    /// retained samples do not wait or map. Compute advances in queue order.
    pub fn submit(&mut self, s: &InstalledScene, r: &Renderer, time: f32) -> Result<()> {
        self.submit_outputs(s, r, time, self.all_outputs())
    }
    pub(crate) fn all_outputs(&self) -> ReadbackOutputs {
        ReadbackOutputs {
            float: if self.view.float_output { FloatOutputs::ALL } else { FloatOutputs::NONE },
            ..ReadbackOutputs::ALL
        }
    }
    /// Leaves colour on the GPU and collects only timestamp data. Encoder handoff
    /// can use `output`; collection returns empty pixel vectors in this mode.
    pub fn submit_gpu(&mut self, s: &InstalledScene, r: &Renderer, time: f32) -> Result<()> {
        self.submit_outputs(s, r, time, ReadbackOutputs::default())
    }
    /// Transfer only the packed planes required by the selected CPU outputs.
    /// An error after exposure recording starts invalidates the installation.
    /// Reinstall the scene before submitting through any of its frame slots;
    /// already submitted frames may still be collected.
    pub fn submit_outputs(
        &mut self,
        s: &InstalledScene,
        r: &Renderer,
        time: impl Into<vork_time::Request>,
        outputs: ReadbackOutputs,
    ) -> Result<()> {
        let request=time.into();
        let index = request.nearest_frame(s.render.fps)?;
        self.submit_indexed_outputs(s,r,index,request,outputs)
    }
    pub(crate) fn submit_indexed_outputs(&mut self, s: &InstalledScene, r: &Renderer, index: u32, request: vork_time::Request, outputs: ReadbackOutputs) -> Result<()> {
        // A lost GPU reports itself, not the installation it invalidated.
        self.gpu_check(r)?;
        s.transients.check_recording()?;
        ensure!(!self.pending, "collect this frame slot before resubmitting");
        let time=request.numeric()?;
        self.nominal_request=request;
        self.nominal_frame = index;
        if self.propagation_motion && (outputs.motion || outputs.float.motion) && !self.warned_propagation_motion {
            crate::warnings::dropped("propagation_motion", serde_json::json!({"channel":"motion","propagation":"curved"}), format!("warning: ignored image motion under authored curved propagation; motion output is zero, sampled shutter blur is retained"));
            self.warned_propagation_motion=true;
        }
        // Direct slot resubmission can bypass matches_shot. Invalidate the
        // cached output and every dependent bundle together before reuse.
        if self.geometry.stale(&s.geometry_pipelines) {
            s.refresh_frame_slot(r, self)?;
        }
        if !self.sequence_capture && let Some(done) = &self.completed {
            if done.nominal_frame == index && done.nominal_request == self.nominal_request && done.time == time && done.outputs.contains(outputs) && outputs.contains(done.outputs)
                && done.profile == self.profile && done.write_color == self.write_color
            {
                // This ring entry already contains validated output. No scene work,
                // GPU submission, mapping or credit wait is needed a second time.
                self.publication_sequence = Some(s.transients.publication_checks.lock().unwrap().next_sequence());
                self.submission = Some(done.submission.clone());
                self.submitted_time = time;
        self.volume_generations = Default::default();
                self.view.readback_outputs = outputs;
                self.pending = true;
                return Ok(());
            }
        }
        self.completed = None;
        ensure!(self.reservations == s.reservations, "frame slot has stale storage reservations; include every slot in redo_frame");
        #[cfg(test)]
        if r.test_compute_fault_frames.lock().unwrap().contains(&index) {
            s.compute.as_ref().expect("compute fault fixture").inject_geometric_exhaustion(r);
        }
        self.submit_exposure(s, r, time, outputs).map_err(|error| {
            if crate::failure::cause::<crate::take_playback::InvalidTake>(&error).is_some() {
                crate::failure::scene(anyhow::anyhow!("frame {index} at t={time}s: {error:#}"))
            } else {
                self.with_frame_failure(error)
            }
        })
    }
    /// The submitted exposure already knows that collection will ask for a
    /// redo: frame storage it reserved cannot hold a sparse volume generation
    /// it encoded. Holding successors prevents advancing shared simulation
    /// state past this exposure before the redo runs.
    pub(crate) fn redo_known(&self) -> bool {
        self.volume_generations.needs_sparse_redo()
    }
    fn controls_view(&self, s: &InstalledScene, r: &Renderer) -> Result<ViewState> {
        self.camera_view(s, r, &s.render)
    }
    fn camera_view(&self, s: &InstalledScene, r: &Renderer, render: &vork_scene::Render) -> Result<ViewState> {
        ViewState::new(
            s,
            r,
            &self.geometry,
            render,
            if self.view.float_output {
                ReadbackPrecision::Float
            } else {
                ReadbackPrecision::Packed
            },
            &s.graph.views.entries[s.graph.views.camera],
            &self.queries,
            crate::view::SharedBindings {
                points: &self.point_publication.buffer,
                point_commands: self.point_publication.commands.as_ref(),
                compute: self.compute_commands.as_ref(),
                objects: &self.objects,
                deforms: &self.deforms,
                materials: &self.materials,
                shadow_bind: &self.shadow_bind,
                output: Some(&self.view.output),
                rays: self.rays.as_ref(),
            },
            s.main_subset.as_ref(),
        )
    }
    fn can_batch_samples(&self, s: &InstalledScene) -> bool {
        self.batch_uploads && Self::batch_plan(s, &self.view)
    }
    fn batch_plan(s: &InstalledScene, view: &ViewState) -> bool {
        s.dense.is_none() && s.displacement.is_none() && !s.draws.iter().any(|d|d.computed) && !s.environment.animated()
            // The tile executor requires real queue boundaries for its timestamp ring.
            && !s.compute.as_ref().is_some_and(|compute| compute.streams_dispatches())

            && !view.recording().steps.iter().any(|step| step.needs_interop() || match step.pass {
                // This external-resource producer remains in plans without captures.
                crate::graph::Pass::Images => s.graph.views.image_renders().next().is_some(),
                crate::graph::Pass::Shade => view.decoupled.as_ref().is_some_and(passes::decoupled::reads_live_counts),
                crate::graph::Pass::Denoise => view.post.denoiser.is_some(),
                _ => false,
            })
    }
    fn submit_exposure(
        &mut self,
        s: &InstalledScene,
        r: &Renderer,
        time: f32,
        outputs: ReadbackOutputs,
    ) -> Result<()> {
        #[cfg(feature = "frame-profile")]
        let _profile_event = crate::frame_profile::event("submit", self.nominal_frame, time);
        self.gpu_check(r)?;
        ensure!(!self.pending, "collect this frame slot before resubmitting");
        ensure!(time.is_finite() && time >= 0., "time must be nonnegative and finite");
        // Resolve once at the nominal exposure time, before selecting recorded
        // spatial work. Sample-time render evaluation must not change this plan.
        s.animation.sample_into(time, &mut self.animation_values);
        s.animation.apply_render(&mut self.animation_values, &s.render);
        let exposure_render = self.animation_values.render.as_ref().unwrap().clone();
        ensure!(exposure_render.motion_blur.as_ref().is_none_or(|m| m.shutter.is_finite() && m.shutter >= 0.),
            "animated shutter must be nonnegative and finite");
        let shutter = crate::plan::effective_shutter(&exposure_render).cloned();
        let needs_endpoints = shutter.as_ref().is_some_and(|m| m.shutter > 0.)
            && s.dense.as_ref().is_some_and(crate::dense::Dense::has_motion);
        if needs_endpoints != self.volume_endpoints {
            s.refresh_volume_slot(r, self, needs_endpoints)?;
        }
        self.exposure_shutter = shutter;
        self.sample_segments.raster_feedback = None;
        if let Some(rays) = &mut self.rays { rays.begin_exposure(); }
        let (exposure_samples, visibility_samples) = crate::plan::sampling_counts(&exposure_render, true);
        let visibility_samples=s.main_outputs.visibility_samples(&exposure_render.settings,visibility_samples);
        if self.view.visibility_samples != visibility_samples {
            if self.shutter_view.is_none() {
                self.shutter_view = Some(self.camera_view(s, r, &exposure_render)?);
            }
            let other = self.shutter_view.as_mut().unwrap();
            std::mem::swap(&mut other.write_color, &mut self.view.write_color);
            std::mem::swap(&mut self.view, other);
            ensure!(self.view.visibility_samples == visibility_samples, "shutter recording has wrong visibility budget");
            // These secondary producers bind the selected view's lighting globals.
            if let (Some(volume), Some(rays)) = (&s.probes, self.rays.as_ref()) {
                self.probes = Some(volume.slot(s, &r.device, &self.view, &self.objects, rays,
                    self.materials.as_ref().map_or_else(||s.material_table.bind(), |m| &m.bind))?);
            }
            if let (Some(installed), Some(rays)) = (&s.rays, self.rays.as_mut()) {
                if let Some(plan) = &installed.emitter_weights {
                    let hits = rays.hits_bind(&r.device);
                    if let Some(slot) = &mut rays.emitter_weights {
                        slot.prepare(plan, s, &r.device, &self.view.lighting, &self.objects,
                            self.materials.as_ref().unwrap_or_else(||s.material_table.shared_frame()), hits);
                    }
                }
            }
        }
        self.simulation_checkpoint = None;
        self.canvas_paints.clear();
        self.submitted_time = time;
        for view in std::iter::once(&mut self.view)
            .chain(self.image_views.iter_mut().chain(&mut self.seed_views).map(|capture| &mut capture.view)) {
            view.refresh_variants(s, r, &self.geometry)?;
        }
        // The encoders below choose each drawn pipeline by this same pending state.
        self.path_kernel = s.path.as_ref().map(|_| "staged path engine");
        ensure!(
            !(outputs.float.any() || outputs.path_passes.vector) || self.view.float_output,
            "float channels require a Float precision frame slot"
        );
        ensure!(
            s.readback.contains(outputs),
            "readback {outputs:?} is outside the install's readback {:?}",
            s.readback
        );
        let color_enabled = self.view.write_color || self.sequence_capture || outputs.color || outputs.color16 || outputs.float.color || outputs.float.noisy_image || (outputs.aovs && !self.view.aovs.is_empty()) || (outputs.light_groups && !self.view.light_groups.is_empty()) || (outputs.cryptomatte && !self.view.crypto_types.is_empty()) || outputs.path_passes.any();
        // Cuts reset previous-frame motion. Beauty still evaluates its own shutter.
        let exposure_cut = s.exposure_has_cut(&self.nominal_request)?;
        self.exposure_cut = exposure_cut;
        let frame_motion_blur = self.exposure_shutter.clone();
        let shutter = frame_motion_blur.as_ref();
        let per_sample_exposure = color_enabled && crate::plan::has_per_sample_exposure(&exposure_render, true);
        let exposure = ExposureSamples::new(s, &self.nominal_request, time, shutter, exposure_cut,
            if color_enabled { exposure_samples as usize } else { 1 }, per_sample_exposure, self.sample_window, outputs)?;
        if !exposure.vector_endpoints.is_empty() {
            s.validate_vector(&self.nominal_request, &exposure.vector_endpoints)?;
        }
        exposure.validate_medium(s)?;
        if let Some(takes) = s.compute.as_ref().and_then(|compute| compute.takes.as_ref()) {
            takes.warn_unfaithful_holds(&exposure.requests[exposure.first..])?;
        }
        let ExposureSamples { first, count, sequence_count, clock, nominal_controls, compositor_controls, vector_endpoints,
            requests: sample_requests, times: sample_times } = exposure;
        let span = clock.span;
        let request_at = |numerator, denominator| clock.request_at(numerator, denominator);
        let _path_pool = s.uses_device_path_pool().then(|| r.path_pool.submit.lock().unwrap());
        if let Some(validation)=&self.environment_diagnostics {validation.clear(&r.queue);}
        if self.shader_error_readback.is_some() {
            let materials = self.materials.as_ref().expect("installed material diagnostics");
            let mut words = crate::materials::SHADER_DIAGNOSTICS_INIT;
            let bitmap = &materials.authored_normal_bitmap;
            if !bitmap.is_empty() {
                words[vork_slang::registry::AUTHORED_NORMAL_BITMAP_WORD as usize] = (bitmap.start / 4) as u32;
                let zeroes = vec![0; (bitmap.end - bitmap.start) as usize];
                r.queue.write_buffer(&materials.shader_errors, bitmap.start, &zeroes);
            }
            r.queue.write_buffer(&materials.shader_errors, 0, bytemuck::cast_slice(&words));
        }
        self.ring.credit.wait();
        // These caches are useful even when this exposure reuses their values.
        drop(s.transients.retain());
        if let Some(probes) = &s.probes {drop(probes.storage());}
        if let Some(fibre) = &s.fibre {drop(fibre.storage());}
        // One submitter keeps shared frame/sample resources in queue order.
        let mut image_changes = s.transients.submit.lock().unwrap();
        s.transients.record(&r.errors.health().session, || {
        // Missing pages make this layout provisional. Keep its bitmap until
        // a drained retry invalidates captures: later slots can reuse captures made
        // before collection discovers the miss, without issuing new shadow reads.
        // Views share this exposure-wide transient; queue order keeps a later
        // slot's reset after this exposure's final diagnostic copy.
        let mut counters=[0u32;vork_slang::registry::NONFINITE_WORDS];
        counters[0]=u32::from(self.profile);
        if self.profile {r.queue.write_buffer(&self.view.post.nonfinite,0,bytemuck::cast_slice(&counters));}
        if self.profile && self.nonfinite_readback.is_none() {
            self.nonfinite_readback=Some(crate::gpu_memory::buffer(&r.device,&wgpu::BufferDescriptor {label:Some("nonfinite readback"),size:((vork_slang::registry::NONFINITE_WORDS-vork_slang::registry::NONFINITE_SHADE)*4) as u64,usage:wgpu::BufferUsages::COPY_DST|wgpu::BufferUsages::MAP_READ,mapped_at_creation:false}));
        }
        self.view.readback_outputs = outputs;
        self.view.color_enabled = color_enabled;
        self.capture_images = self.view.color_enabled || s.capture_controls;
        let read_pixels = outputs.any();
        // Keep tile history and all shutter samples in queue submission order.
        // Upload buffers and caster bundles remain private to this slot.
        let retained_shadows = s.shadows();
        let mut shadow_changes = retained_shadows
            .changes
            .lock()
            .expect("shadow submission poisoned");
        self.view.sequence_budget = Some(sequence_count);
        self.view.nominal_sample = false;
        self.view.sample_count = count;
        self.captured_denoised = None;
        self.captured_uniform = None;
        self.nominal_uniform = None;
        self.nominal_compositor = color_enabled && nominal_controls && compositor_controls;
        self.defer_noisy_saved = false;
        if let Some(unused) = self.captured_compositor.take() {
            self.compositor_snapshot_pool.push(unused);
        }
        self.denoise_ms = denoise::Timing::default();
        self.sample_spans.clear();
        self.sample_spans.resize(first, 0);
        let mut cpu = 0.;
        let mut prep = 0.;
        let mut finish = 0.;
        // Pure GPU plans validate recording chunks concurrently and submit
        // their ordered buffers together (or stream ready CPU prefixes).
        // Other plans start GPU work while later samples are prepared.
        self.exposure_upload.clear();
        #[cfg(test)]
        { self.largest_sample_upload = 0; }
        // Native Metal validation can split each pass into command buffers.
        // Bound deferred exposures below the queue's unsubmitted-buffer budget;
        // larger exposures use the existing submission-ordered streaming path.
        let samples = count + usize::from(nominal_controls) + vector_endpoints.len();
        ensure!(samples as u64 <= s.plan.samples,
            "frame records {samples} sample passes but install reserved upload and timestamp regions for {}", s.plan.samples);
        let direct_batch = if color_enabled { self.view.direct_accumulate_batch() } else { None };
        let step_count = if let Some(b) = direct_batch {
            first + count.div_ceil(b) - first / b + usize::from(nominal_controls) + vector_endpoints.len()
        } else {
            samples
        };
        let mut group_ends = if direct_batch.is_some() {
            vec![true; step_count]
        } else {
            sample_group_ends(&self.sample_gpu_ms, samples)
        };
        if first > 0 { group_ends[first - 1] = true; }
        self.group_ends.clone_from(&group_ends);
        // CPU validation remains parallel inside a measured GPU submission.
        let validation_group_size = if r.adapter_info.backend == wgpu::Backend::Metal { step_count }
            else { step_count.div_ceil(constants::COMMAND_FINISH_THREADS).max(1) };
        // Metal's counter-buffer limit is device-wide. Use only the slot's
        // existing set: independent groups stream rather than allocating sets.
        let batch = count > 1 && self.can_batch_samples(s)
            && (r.adapter_info.backend != wgpu::Backend::Metal
                || (count <= constants::METAL_BATCH_SAMPLES
                    && self.view.visibility_samples <= vork_slang::registry::MERGE_BATCH
                    && group_ends[..step_count - 1].iter().all(|end| !end)
                    && !self.view.recording().steps.iter().any(crate::graph::Step::separates)));
        let mut finish_workers = batch.then(|| r.command_finish
            .get_or_init(crate::command_finish::CommandFinish::new).batch(crate::command_finish::batch_window(r)));
        let mut recording = None;
        // Vulkan groups own per-sample counters until the exposure resolves.
        // Metal's single group resolves each sample before reusing its set.
        let deferred_queries = r.adapter_info.backend != wgpu::Backend::Metal;
        if batch && deferred_queries {
            while self.sample_queries.len() < samples {
                self.sample_queries.push(r.device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some("GPU exposure sample"),
                    ty: wgpu::QueryType::Timestamp,
                    count: timing::count(),
                }));
            }
        }
        if self.view.color_enabled && let Some(shutter) = shutter.filter(|m| m.shutter > 0.) {
            let reason = if exposure_cut && sample_requests[..count].iter().all(|sample| sample == &sample_requests[0]) {
                Some("the shutter samples collapse to one instant at the camera cut")
            } else if shutter.position.offset() < 0.5
                && sample_times[..count].iter().all(|&sample| sample == 0.)
            {
                Some("the shutter samples all fall at the start of the scene")
            } else {
                None
            };
            if let Some(reason) = reason {
                let frame = self.nominal_frame;
                let advice = if count == 1 {
                    "Use multiple samples at a later time or across a frame range."
                } else {
                    "Render at a later time or render a frame range to include later frames."
                };
                crate::warnings::dropped_once("motion_blur_unavailable",
                    serde_json::json!({"frame": frame, "time": time}),
                    format!("Frame {frame} has no motion blur because {reason}. {advice}"));
            }
        }
        let volume_samples = if span > 0. && s.dense.as_ref().is_some_and(crate::dense::Dense::has_motion)
            && request_at(0, 1)? != request_at(1, 1)? {
            let compute = s.compute.as_ref().context("volume shutter requires simulation")?;
            sample_requests[..count].iter().map(|time| compute.volume_shutter_sample(time))
                .collect::<Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        let instance_shutter = span > 0. && self.compute.is_some()
            && request_at(0, 1)? != request_at(1, 1)?;
        let instance_take_shutter = instance_shutter && s.compute.as_ref().is_some_and(|c| c.has_instance_take_shutter());
        let instance_samples = if instance_shutter {
            let compute = s.compute.as_ref().context("instanced shutter requires compute")?;
            sample_requests[..count].iter().map(|time| compute.instance_shutter_sample(time))
                .collect::<Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        let upper_requests = volume_samples.iter().chain(&instance_samples).flatten()
            .map(|sample| sample.next.clone()).collect::<Vec<_>>();
        let producer_requests = (!upper_requests.is_empty()).then(|| {
            sample_requests.iter().chain(&upper_requests).cloned().collect::<Vec<_>>()
        });
        let producer_requests = producer_requests.as_deref().unwrap_or(&sample_requests);
        self.volume_generations = self.redo_sparse_cache
            .take()
            .filter(|(request, _)| request == &self.nominal_request)
            .map(|(_, generations)| generations)
            .unwrap_or_default();
        let mut producer_exposure = s.compute.as_ref().map(|compute| crate::compute::ExposureGuard::new(compute, &r.queue));
        if let Some(compute) = &s.compute {
            let previous = sample_requests.iter().enumerate().map(|(i, request)| {
                if let Some(endpoint) = i.checked_sub(count).and_then(|j| vector_endpoints.get(j)) { return Ok(endpoint.clone()); }
                if self.exposure_cut { Ok(request.clone()) } else { request.previous(s.render.fps) }
            }).collect::<Result<Vec<_>>>()?;
            let mut wanted = self.sparse_exposure_requests(s, &sample_requests, first, &volume_samples)?;
            let mut pending = None;
            let generations = &mut self.volume_generations;
            let frames = self.geometry_chain.computed_frames();
            // Sparse-only work needs chronological visits only for uncached live generations.
            let retained = span > 0. && (count > 1 || !upper_requests.is_empty())
                && (compute.has_exposure_outputs() || !wanted.is_empty())
                && crate::computed_geometry::prepare_exposure(
                r, s, frames, compute, producer_requests, &previous, request_at(0, 1)?, self.compute.is_some(),
                self.retain_simulation_checkpoint, &mut self.simulation_checkpoint,
                |encoder, cursor, key| {
                    let Some(missing) = wanted.remove(key) else { return Ok(()); };
                    let captured = crate::sparse_volume::stage_generation(
                        r, compute, cursor, &s.scene, &missing, encoder,
                    )?;
                    if let Some(older) = pending.replace((key.clone(), captured)) {
                        crate::sparse_volume::finish_generation(r, &s.scene, generations, older)?;
                    }
                    Ok(())
                },
            )?;
            if let Some(last) = pending {
                crate::sparse_volume::finish_generation(r, &s.scene, generations, last)?;
            }
            if !retained {
                {
                    let mut cursor = compute.cursor.lock().expect("compute cursor poisoned");
                    if self.compute.is_some() {
                        compute.plan_placement_requests(&mut cursor, &sample_requests, &upper_requests, self.exposure_cut)?;
                        compute.prepare_placement_history(r, &mut cursor, &sample_requests,
                            self.exposure_cut, &mut self.simulation_checkpoint)?;
                    } else {
                        compute.plan_requests(&mut cursor, producer_requests.iter().cloned())?;
                    }
                }
                crate::computed_geometry::prepare_history(r, s, frames, &previous, &mut self.simulation_checkpoint)?;
            }
        }
        vork_slang::progress::sample_pass(0, count);
        self.aborted_by_stop = false;
        self.view.stop_still = self.stop_still.clone();
        self.view.realtime = self.realtime;
        self.sample_segments.begin_frame();
        self.sample_segments.set_stop(self.stop_still.clone());
        let mut i = first;
        let mut query_slot = first;
        while i < count {
            // Finish the current sample as a complete exposure so that the
            // final fence, validation receipts and readbacks retire normally.
            // The caller discards this image. Its sample positions still use
            // the original shutter budget. When a non-shutter exposure already
            // overflowed sparse storage, later samples add no new generations.
            let stopping = !nominal_controls && (self.stop_still.as_ref()
                .is_some_and(|flag| flag.requested())
                || (self.volume_generations.needs_sparse_redo() && volume_samples.is_empty() && span == 0.));
            let batch_count = if stopping {
                1
            } else if let Some(b) = direct_batch {
                crate::graph::delivery_count(i, count, b)
            } else {
                1
            };
            let batch_end = i + batch_count;
            if stopping {
                self.view.sample_count = batch_end;
                self.group_ends.truncate(query_slot + 1);
                self.group_ends[query_slot] = true;
            }
            let last = batch_end == self.view.sample_count && !nominal_controls;
            let volume_sample = volume_samples.get(i).and_then(Option::as_ref);
            let instance_sample = instance_samples.get(i).and_then(Option::as_ref);
            if volume_sample.is_none() && instance_sample.is_none() && let Some(compute) = &s.compute {
                let mut cursor = compute.cursor.lock().expect("compute cursor poisoned");
                for req in &sample_requests[i..batch_end] {
                    compute.consume_request(&mut cursor, req.clone())?;
                }
            }
            if i > first && s.path.is_some() && self.view.variants_pending() {
                self.view.refresh_variants(s, r, &self.geometry)?;
            }
            self.view.sample_index = i;
            self.view.sample_batch_count = batch_count;
            if batch && deferred_queries {
                self.queries = self.sample_queries[query_slot].clone();
            }
            let sample_time = sample_times[i];
            self.sample_request=sample_requests[i].clone();
            let stratum=crate::sampling::shutter_index(i,sequence_count) as u64;
            // Record the scheduler's actual domain, including animated shutter
            // values and independently clamped endpoints at scene zero/cuts.
            self.view.composite_shutter = [
                request_at(0,1)?.numeric()?,
                request_at(1,1)?.numeric()?,
                request_at(stratum,sequence_count as u64)?.numeric()?,
                request_at(stratum+1,sequence_count as u64)?.numeric()?,
            ];
            self.view.composite_steps = if span > 0. { sequence_count as u32 } else { 1 };
            let encoder = self.encode_sample(
                s,
                r,
                query_slot,
                sample_time,
                time,
                volume_sample,
                instance_sample,
                instance_take_shutter,
                read_pixels && last,
                &mut shadow_changes,
                &mut image_changes,
                batch,
                last,
                recording.take(),
            )?;
            if volume_sample.is_some() || instance_sample.is_some() {
                let compute = s.compute.as_ref().unwrap();
                let mut cursor = compute.cursor.lock().expect("compute cursor poisoned");
                compute.consume_request(&mut cursor, sample_requests[i].clone())?;
                for upper in [volume_sample, instance_sample].into_iter().flatten() {
                    compute.consume_request(&mut cursor, upper.next.clone())?;
                }
            }
            self.gpu_check(r)?;
            recording = self.finish_sample(r, encoder, finish_workers.as_mut(), self.group_ends[query_slot] || self.aborted_by_stop, validation_group_size);
            if !batch && let Some(path) = &s.path {
                path.submitted();
            }
            vork_slang::progress::sample_pass(batch_end, count);
            cpu += self.cpu_ms;
            prep += self.prep_ms;
            finish += self.finish_ms;
            // Streaming plans start GPU work while the next sample is prepared.
            // Batched command buffers preserve the same sample order at submission.
            self.pending = false;
            i = batch_end;
            query_slot += 1;
            if stopping || self.aborted_by_stop { break; }
        }
        self.view.sample_batch_count = 1;
        // Upsampled colour has no native targets; swap in the native controls view,
        // whose packed planes share this view's transient and output ring readback.
        let native = nominal_controls && !self.aborted_by_stop && self.view.internal != [self.view.width, self.view.height];
        if native {
            if self.controls.is_none() {
                self.controls = Some(self.controls_view(s, r)?);
            }
            let controls = self.controls.as_mut().unwrap();
            std::mem::swap(&mut self.view, controls);
            self.view.readback_outputs = outputs;
            self.view.sequence_budget = Some(sequence_count);
            self.view.sample_count = count;
        }
        if nominal_controls && !self.aborted_by_stop {
            let color_enabled = self.view.color_enabled;
            self.view.nominal_sample = true;
            self.view.color_enabled = false;
            self.sample_segments.set_stop(None);
            let viewer_cut = self.exposure_cut;
            let deferred = self.nominal_compositor;
            for i in 0..=vector_endpoints.len() {
                let endpoint = vector_endpoints.get(i);
                let ordinary = endpoint.is_none();
                self.vector_endpoint_flags = match (ordinary, i) {
                    (true, _) => 0,
                    (false, 0) => vork_slang::registry::OUTPUT_VECTOR_PREVIOUS,
                    _ => vork_slang::registry::OUTPUT_VECTOR_NEXT,
                };
                if let Some(endpoint) = endpoint { self.previous_request = endpoint.clone(); }
                self.exposure_cut = ordinary && viewer_cut;
                self.nominal_compositor = ordinary && deferred;
                self.view.sample_index = count + i;
                self.view.sample_batch_count = 1;
                if batch && deferred_queries {
                    self.queries = self.sample_queries[query_slot].clone();
                }
                self.sample_request = self.nominal_request.clone();
                if let Some(compute) = &s.compute {
                    compute.consume_request(&mut compute.cursor.lock().expect("compute cursor poisoned"),self.nominal_request.clone())?;
                }
                let encoder = self.encode_sample(s, r, query_slot, time, time, None, None, false, ordinary && read_pixels, &mut shadow_changes, &mut image_changes, batch, ordinary, recording.take())?;
                self.gpu_check(r)?;
                recording = self.finish_sample(r, encoder, finish_workers.as_mut(), group_ends[query_slot], validation_group_size);
                cpu += self.cpu_ms;
                prep += self.prep_ms;
                finish += self.finish_ms;
                if !ordinary { self.pending = false; }
                query_slot += 1;
            }
            self.view.nominal_sample = false;
            self.view.color_enabled = color_enabled;
        }
        if native {
            let controls = self.controls.as_mut().unwrap();
            std::mem::swap(&mut self.view, controls);
        }
        if batch {
            let start = Instant::now();
            debug_assert!(recording.is_none());
            {
                profile_span!(_profile, "queue_upload");
                for (buffer, bytes) in &self.exposure_upload {
                    r.uploads.write_buffer(buffer, 0, bytes);
                }
            }
            let (submission, finish_ms, publish_aborted) = crate::command_finish::Segments::publish_cancellable(
                r, finish_workers.take().unwrap(), &self.sample_upload,
                &[], self.stream_samples, self.stop_still.as_deref())
                .map_err(|error| self.frame_device_error(error))?;
            self.submission = submission;
            if publish_aborted {
                self.aborted_by_stop = true;
            }
            finish += finish_ms;
            cpu += start.elapsed().as_secs_f64() * 1000.;
        }
        if self.aborted_by_stop {
            self.publication_sequence = None;
            self.invalidate_aborted_state(&mut shadow_changes, &mut image_changes);
        } else {
            if let Some(checks) = &self.publication_checks {
                let mut buffers = std::mem::take(&mut self.solver_receipts);
                if let Some(buffer) = &self.slot_overflow {
                    buffers.push((crate::graph::PublicationDiagnostic::RasterSlots, buffer.clone()));
                }
                if let Some((_, status)) = &self.probe_feedback {
                    buffers.push((crate::graph::PublicationDiagnostic::ProbeStatus, status.clone()));
                }
                if let Some(buffer) = &self.shader_error_readback {
                    let (height, band_rows) = self.shading_band_share();
                    buffers.push((crate::graph::PublicationDiagnostic::Shader { height, band_rows }, buffer.clone()));
                }
                if let Some(env)=&self.environment_diagnostics {buffers.push((crate::graph::PublicationDiagnostic::Environment,env.readback.clone()));}
                if let Some(compute)=&self.compute {buffers.push((crate::graph::PublicationDiagnostic::Placement,compute.error_readback.clone()));}
                buffers.push((crate::graph::PublicationDiagnostic::Timestamps {
                    first: self.sample_window.map_or(0, |w| w.first), group_ends: self.group_ends.clone(),
                }, self.query_readback.clone()));
                if let Some(buffer) = self.exposure_report.pending() {
                    buffers.push((crate::graph::PublicationDiagnostic::Exposure(u64::from(self.view.width) * u64::from(self.view.height)), buffer.clone()));
                }
                self.publication_sequence = Some(checks.lock().unwrap().push((self.submission.clone().context("publication has no fence")?,buffers)));
            } else {
                self.publication_sequence = Some(s.transients.publication_checks.lock().unwrap().next_sequence());
            }
            if let Some(order) = &self.probe_collection {
                let mut order = order.lock().unwrap();
                self.probe_submission = Some(order.submitted);
                order.submitted += 1;
            }
        }
        self.flight_ownership.submit();
        self.pending = true;
        self.read_pixels = read_pixels;
        self.cpu_ms = cpu;
        self.prep_ms = prep;
        self.finish_ms = finish;
        self.gpu_check(r)?;
        // The generic exposure is already queued. Even a worker that takes all
        // available compiler memory cannot delay creation of its pipelines.
        if let Some(path) = &s.path { path.submitted(); }
        if !self.aborted_by_stop {
            if let Some(exposure) = &mut producer_exposure { exposure.submitted(); }
        }
        Ok(())
        })
    }
    /// Unsubmitted or truncated command buffers leave speculative CPU upload
    /// and publication trackers ahead of the GPU queue. Reset per-slot and
    /// shared trackers whose recorded GPU work may have been dropped so a
    /// subsequent exposure on the same installation re-uploads changed buffers,
    /// rebuilds acceleration structures, and re-runs shared producers.
    fn invalidate_aborted_state(
        &mut self,
        shadow_changes: &mut values::LightingTracker,
        image_changes: &mut values::ChangeTracker,
    ) {
        self.changes.invalidate_all();
        self.offset_values.mark_all_objects_dirty();
        if let Some(rays) = &mut self.rays {
            rays.invalidate_aborted();
        }
        self.published_volume = None;
        self.published_instance_shutter = None;
        self.published_instance_velocity.clear();
        if let Some(photon_bounds) = &mut self.photon_bounds {
            photon_bounds.populated = false;
        }
        self.solver_receipts.clear();
        self.exposure_upload.clear();
        self.canvas_paints.clear();
        self.exposure_report.written = false;
        shadow_changes.invalidate_probes();
        shadow_changes.invalidate_fibre();
        image_changes.invalidate_all();
        image_changes.image_revision += 1;
    }
    /// Select live fields to capture as the producers visit each shutter tick.
    fn sparse_exposure_requests(&mut self, s: &InstalledScene, requests: &[Request],
        first: usize, volume_samples: &[Option<compute::SimulationShutterSample>])
        -> Result<std::collections::BTreeMap<compute::ComputeTimeKey, std::collections::BTreeSet<String>>> {
        let (Some(compute), Some(dense)) = (&s.compute, &s.dense) else { return Ok(Default::default()); };
        if dense.live_sparse.is_empty() { return Ok(Default::default()); }
        let mut wanted = std::collections::BTreeMap::<compute::ComputeTimeKey, (Request, std::collections::BTreeSet<String>)>::new();
        for (index, request) in requests.iter().enumerate().skip(first) {
            let upper = volume_samples.get(index).and_then(Option::as_ref);
            wanted.entry(compute.request_key(request)?).or_insert_with(|| (request.clone(), Default::default()))
                .1.extend(dense.sparse_lower(upper.is_some()).cloned());
            if let Some(sample) = upper {
                wanted.entry(compute.request_key(&sample.next)?).or_insert_with(|| (sample.next.clone(), Default::default()))
                    .1.extend(dense.sparse_next.keys().cloned());
            }
        }
        if let Some(takes) = &compute.takes {
            for (key, (request, _)) in &wanted {
                self.volume_generations.read_recorded(takes, dense, Some(key), request)?;
            }
        }
        Ok(wanted.into_iter().filter_map(|(key, (_, names))| {
            let missing = self.volume_generations.missing_sparse(&dense.live_sparse, Some(&key), &names);
            (!missing.is_empty()).then_some((key, missing))
        }).collect())
    }

    fn encode_sample(
        &mut self,
        s: &InstalledScene,
        r: &Renderer,
        query_slot: usize,
        time: f32,
        frame_time: f32,
        volume_sample: Option<&compute::SimulationShutterSample>,
        instance_sample: Option<&compute::SimulationShutterSample>,
        instance_take_shutter: bool,
        read_pixels: bool,
        shadow_changes: &mut values::LightingTracker,
        image_changes: &mut values::ChangeTracker,
        batch: bool,
        last_sample: bool,
        recording: Option<wgpu::CommandEncoder>,
    ) -> Result<wgpu::CommandEncoder> {
        let finish_before = self.denoise_ms.finish_ms;
        self.sample_segments.begin(!batch);
        self.gpu_check(r)?;
        ensure!(!self.pending, "collect this frame slot before resubmitting");
        ensure!(
            time.is_finite() && time >= 0.,
            "time must be nonnegative and finite"
        );
        self.read_pixels = read_pixels;
        profile_span!(_profile, "encode_sample_inclusive");
        let start = Instant::now();
        self.view.queries = self.queries.clone();
        // Rule 7: the environment's movies show its node's local time while its scene-owned tracks
        // and `time` stay in scene seconds. Rule 1: an absent environment light is not evaluated
        // (its visibility already darkens it).
        let media = if s.environment.animated() {s.environment.media_request(&s.animation,&self.sample_request)?} else {None};
        if let Some(media)=media {
            if shadow_changes.changed(values::LightingKey::EnvironmentInputs, &s.environment.sample_key(&self.sample_request,&media)?) {
                if let Err(error) = s.environment.update(r,&self.sample_request,&media,shadow_changes) {
                    shadow_changes.changed(values::LightingKey::EnvironmentInputs, &[]);
                    shadow_changes.changed(values::LightingKey::EnvironmentRadiance, &[]);
                    return Err(error);
                }
            }
        }
        if s.plan.effects.image_feedback && self.capture_images && self.view.sample_index == 0 {
            // Implicit ray hits, shadow opacity and displacement can sample images
            // outside the direct capture DAG. Give those inputs this frame's empty
            // initial publication rather than any speculative preceding frame.
            let mut initial = r.device.create_command_encoder(&Default::default());
            for image in s.graph.views.image_renders() { image.clear(&mut initial); }
            crate::command_finish::Segments::submit(&r.queue, initial);

        }
        let (mut upload_bytes, mut uploads, _view, uniform) =
            self.prepare_values(s, r, self.sample_request.clone(), frame_time, shadow_changes)?;
        let mut media_updates=Vec::new();
        for image in s.footage.values().filter(|image|image.per_sample) {
            let request=self.sample_request.exact()?;
            // Canvas absence publishes an empty picture: independent surfaces may still read it.
            let clock=if image.canvas.is_some() {
                image.canvas_instant(s,&self.animation_values,&request)?
            } else {
                let Some(time) = s.animation.footage_time(&self.animation_values, &request, &image.name, image.time.as_ref())? else { continue };
                Some(time)
            };
            let key=image.sample_key(clock.as_ref(),s.render.fps)?;
            if image_changes.changed(values::ChangeKey::ImageClock(image.name.clone()),&key) {
                image_changes.image_revision+=1;
                media_updates.push((image,clock));
            }
        }
        // Only dynamic host rows can change within the installed volume's history.
        // GPU-authored placements already contribute through the sample time.
        let probe_objects = || s.dynamic_objects.iter().map(|&i| &self.object_values[i]);
        let probe_strata = crate::probes::dynamic_exposure_strata(&uniform);
        let probe_geometry=s.probes.as_ref().is_some_and(|volume| {
            let mut key=crate::probes::geometry_key(probe_objects(),volume.geometry_timed.then_some(time));
            if volume.grid.visibility_policy[0] == 0 {
                key.extend_from_slice(bytemuck::cast_slice(&[probe_strata,uniform.temporal[0].to_bits()]));
            }
            // Angular subsets differ even when replay clamps adjacent shutter
            // times to the same pose. Moments and lighting share this phase.
            if volume.grid.visibility_policy[0]>1 {key.extend_from_slice(&uniform.temporal[0].to_bits().to_le_bytes());}
            crate::probes::program_key(&mut key,&uniform,volume.dependencies,image_changes.image_revision+u64::from(s.plan.effects.image_feedback && self.view.sample_index==0));
            shadow_changes.changed(values::LightingKey::ProbeGeometry,&key)
        });
        let mut probes = s.probes.as_ref().is_some_and(|volume| {
            let mut key = crate::probes::key(probe_objects(), &self.evaluated_lights, &uniform, volume.timed.then_some(time));
            if volume.grid.visibility_policy[0] == 0 {
                key.extend_from_slice(bytemuck::cast_slice(&[probe_strata,uniform.temporal[0].to_bits()]));
            }
            if volume.grid.visibility_policy[0]>1 {key.extend_from_slice(&uniform.temporal[0].to_bits().to_le_bytes());}
            // Angular radiance can change without changing the mean. Consume
            // the retained producer revision, rather than its animation clock.
            key.extend_from_slice(&shadow_changes.revision(values::LightingKey::EnvironmentRadiance).to_le_bytes());
            crate::probes::program_key(&mut key, &uniform, volume.dependencies, image_changes.image_revision + u64::from(s.plan.effects.image_feedback && self.view.sample_index == 0));
            shadow_changes.changed(values::LightingKey::Probes, &key)
        });
        // CaptureView owns the complete dependency comparison. Equal numeric
        // poses can still select different exact footage/environment frames.
        // Zero-shutter Vector controls select the nominal sample's surface.
        // Its capture textures already exist from the ordinary sample above.
        let mut capture = self.vector_endpoint_flags == 0 && self.capture_images && !self.image_views.is_empty();
        let seed = capture && s.plan.effects.image_feedback;
        if seed { probes = s.probes.is_some(); }
        let mut seed_views = std::mem::take(&mut self.seed_views);
        let mut image_views = std::mem::take(&mut self.image_views);
        let mut image_dirty = if capture { vec![false; image_views.len()] } else { Vec::new() };
        if capture {
            // Slots share capture textures and their input history. Compare
            // the recording that will draw, even if a worker has since published
            // or another slot performed the refresh.
            if image_changes.capture_geometry != self.geometry {
                image_changes.invalidate_captures();
                image_changes.capture_geometry.clone_from(&self.geometry);
            }
            let lighting_revisions = [
                shadow_changes.revision(values::LightingKey::Probes),
                shadow_changes.revision(values::LightingKey::Fibre),
            ];
            let prepared = image_views.iter_mut().zip(s.graph.views.image_renders())
                .enumerate().try_for_each(|(index, (view, image))| -> Result<()> {
                    let id = s.graph.views.images.start + index;
                    let dependency_changed = s.graph.views.entries[id].reads.iter()
                        .any(|read| image_dirty[read.0 - s.graph.views.images.start]);
                    image_dirty[index] = view.prepare(s, self, image, uniform,
                        image_changes, id, dependency_changed || seed, lighting_revisions)?;
                    Ok(())
                });
            if let Err(error) = prepared {
                self.image_views = image_views;
                self.seed_views = seed_views;
                return Err(error);
            }
            capture = image_dirty.iter().any(|dirty| *dirty);
            if seed {
                let mut seed_changes = values::ChangeTracker::default();
                for (index, (view, image)) in seed_views.iter_mut().zip(s.graph.views.image_renders()).enumerate() {
                    if let Err(error) = view.prepare(s, self, image, uniform, &mut seed_changes, index, true, [0,0]) {
                        self.image_views = image_views;
                        self.seed_views = seed_views;
                        return Err(error);
                    }
                }
            }
            let base = upload_bytes.len() as u64;
            upload_bytes.append(&mut self.changes.bytes);
            uploads.extend(
                self.changes
                    .uploads
                    .drain(..)
                    .map(|(dst, offset, source, size)| (dst, offset, base + source, size)),
            );
        }
        self.prep_ms = start.elapsed().as_secs_f64() * 1000.;
        profile_span!(_profile_recording, "record_commands_inclusive");
        let mut encoder = recording.unwrap_or_else(|| self.sample_segments.encoder(r, Some("installed sample group")));
        let mut compute_cursor = s
            .compute
            .as_ref()
            .map(|c| c.cursor.lock().expect("compute cursor poisoned"));
        let sample = self.view.sample_index;
        if query_slot == 0 || self.group_ends[query_slot - 1] {
            timing::boundary(r, &mut encoder, &self.queries, timing::sample_query());
        }
        for (image,clock) in media_updates {
            let receipt = image.encode(r,&mut encoder,clock.as_ref(),s.render.fps,self.shader_error_readback.as_ref().and(self.materials.as_ref()).map(|m|&m.shader_errors)).inspect_err(|_| {
                image_changes.changed(values::ChangeKey::ImageClock(image.name.clone()), &[]);
            })?;
            self.canvas_paints.extend(receipt);
        }
        self.copy_values(r, &mut encoder, &upload_bytes, &uploads, batch);
        if let Some(slot) = &self.instance_poses {
            if self.changes.buffer_dirty(&slot.buffer) {
                s.instance_poses.get().unwrap().as_ref().unwrap().encode(slot, &mut encoder);
            }
        }
        // Host uploads carry sampled camera/tint fields. Publish GPU-produced
        // environment moments and scale afterward, before every consumer.
        for view in std::iter::once(&*self.view).chain(image_views.iter().chain(&seed_views).map(|v|&*v.view)) {
            s.environment.publish_metadata(&mut encoder,&view.uniform);
            s.environment.publish_metadata(&mut encoder,&view.lighting.uniform);
        }
        if let Some(validation)=&self.environment_diagnostics {validation.encode(&mut encoder);}

        if sample == 0 {
            for view in std::iter::once(&*self.view).chain(image_views.iter().chain(&seed_views).map(|v|&*v.view)) {
                let bitmap = &view.post.invalid_bitmap;
                encoder.clear_buffer(&view.post.pixels, bitmap.start, Some(bitmap.end - bitmap.start));
            }
        }
        if sample==0 { if let Some(compute)=&self.compute {encoder.clear_buffer(&compute.errors,0,None);} }
        let instance_velocity = if let Some(compute) = s.compute.as_ref().filter(|_| self.compute.is_some()) {
            compute.instance_velocity_shutter(&self.sample_request, &self.previous_request)?
        } else {
            Vec::new()
        };
        let instance_velocity_bits: Vec<_> = instance_velocity
            .iter()
            .map(|&(offset, [c, p])| (offset, [c.to_bits(), p.to_bits()]))
            .collect();
        let instance_pose_changed =
            !compute::SimulationShutterSample::can_reuse(self.published_instance_shutter.as_ref(), instance_sample)
            || self.published_instance_velocity != instance_velocity_bits;
        self.reuse_values &= !instance_take_shutter && !instance_pose_changed
            && compute::SimulationShutterSample::can_reuse(self.published_volume.as_ref(), volume_sample);
        let mut upper_sparse = None;
        // A simulated volume publishes generations, not sample times: the lower
        // generation is the state at the sample, the upper one the next tick.
        let (lower_key, upper_key) = match (&s.compute, &s.dense) {
            (Some(compute), Some(_)) if !self.reuse_values => (Some(compute.request_key(&self.sample_request)?),
                volume_sample.map(|sample| compute.request_key(&sample.next)).transpose()?),
            _ => (None, None),
        };
        let takes = s.compute.as_ref().and_then(|c| c.takes.as_ref());
        if let (Some(takes), Some(dense)) = (takes, &s.dense)
            && !dense.sparse_targets.is_empty() {
            self.volume_generations.read_recorded(takes, dense, lower_key.as_ref(), &self.sample_request)?;
            if let Some(sample) = volume_sample {
                self.volume_generations.read_recorded(takes, dense, upper_key.as_ref(), &sample.next)?;
            }
        }
        // Pages hold the upper generation only while this exposure still copies
        // dense cells or captures its sparse channels.
        let upper_sparse_missing = match (&s.dense, volume_sample) {
            (Some(dense), Some(_)) => self.volume_generations.missing_sparse(&dense.live_sparse, upper_key.as_ref(), dense.sparse_next.keys()),
            _ => Default::default(),
        };
        let upper_pages = !upper_sparse_missing.is_empty() || volume_sample.is_some()
            && s.dense.as_ref().is_some_and(crate::dense::Dense::has_dense_next);
        if !self.reuse_values {
        if let (Some(compute), Some(cursor)) = (&s.compute, compute_cursor.as_mut()) {
            if cursor.exposure.is_some() {
                if self.compute.is_some() && !self.exposure_cut {
                    compute.select_exposure_previous(&mut encoder, cursor, &self.previous_request)?;
                }
                if let Some(volume_sample) = volume_sample.filter(|_| upper_pages) {
                    compute.select_exposure_sample(&mut encoder, cursor, &volume_sample.next, crate::compute::ExposureRead::Frame)?;
                    let dense = s.dense.as_ref().unwrap();
                    dense.capture_next(&mut encoder,&self.materials.as_ref().expect("dense frame table").records,
                        &self.volume_generations, lower_key.as_ref(), upper_key.as_ref());
                    anyhow::ensure!(upper_sparse_missing.is_empty(), "missing staged upper sparse generation");
                }
                if let Some(instance_sample) = instance_sample {
                    compute.select_exposure_sample(&mut encoder, cursor, &instance_sample.next, crate::compute::ExposureRead::Frame)?;
                    compute.capture_instance_shutter(&mut encoder, self.compute.as_ref().unwrap());
                }
                compute.select_exposure_sample(&mut encoder, cursor, &self.sample_request, crate::compute::ExposureRead::Frame)?;
                if self.compute.is_some() && self.exposure_cut {
                    compute.snapshot_placement_previous(&mut encoder);
                }
            } else {
                if self.compute.is_some() {
                    compute.consume_request(cursor,self.previous_request.clone())?;
                    if !self.exposure_cut && !compute.restore_placement_history(&mut encoder,cursor,&self.previous_request)? {
                        if let Some(checkpoint) = compute.advance_with(&mut encoder, cursor, &self.previous_request, |encoder| {
                            self.sample_segments.cut(r, encoder);
                        })? {
                            if self.simulation_checkpoint.is_none() { self.simulation_checkpoint = Some(checkpoint); }
                        }
                        compute.snapshot_placement_previous(&mut encoder);
                    }
                }
                if let Some(volume_sample) = volume_sample.filter(|_| upper_pages) {
                    if let Some(checkpoint) = compute.advance_with(&mut encoder, cursor, &volume_sample.next, |encoder| {
                        self.sample_segments.cut(r, encoder);
                    })? && self.simulation_checkpoint.is_none() {
                        self.simulation_checkpoint = Some(checkpoint);
                    }
                    let dense = s.dense.as_ref().unwrap();
                    dense.capture_next(&mut encoder,&self.materials.as_ref().expect("dense frame table").records,
                        &self.volume_generations, lower_key.as_ref(), upper_key.as_ref());
                    if !upper_sparse_missing.is_empty() {
                        upper_sparse = Some(crate::sparse_volume::capture_selected(r,compute,cursor,&s.scene,
                            |name|upper_sparse_missing.contains(name),&mut encoder,&mut self.sample_segments)?);
                    }
                }
                if let Some(instance_sample) = instance_sample {
                    if let Some(checkpoint) = compute.advance_with(&mut encoder, cursor, &instance_sample.next, |encoder| {
                        self.sample_segments.cut(r, encoder);
                    })? && self.simulation_checkpoint.is_none() {
                        self.simulation_checkpoint = Some(checkpoint);
                    }
                    compute.capture_instance_shutter(&mut encoder, self.compute.as_ref().unwrap());
                }
                if let Some(checkpoint) = compute.advance_with(&mut encoder, cursor, &self.sample_request, |encoder| {
                    self.sample_segments.cut(r, encoder);
                })? {
                    // At most one bounded host snapshot per exposure, including shutter strata.
                    if self.simulation_checkpoint.is_none() { self.simulation_checkpoint = Some(checkpoint); }
                }
                if self.compute.is_some() {
                    compute.retain_placement_history(&mut encoder,cursor,&self.sample_request)?;
                    if self.exposure_cut {compute.snapshot_placement_previous(&mut encoder);}
                }
            }
        }
        if let (Some(compute), Some(cursor)) = (&s.compute, compute_cursor.as_mut()) {
            if let Some(slot) = &self.compute {
                compute.stage_instance_take_shutter(&mut encoder, cursor, slot, &self.sample_request, instance_take_shutter)?;
            }
            for (index, copy) in compute.material_buffer_copies.iter().enumerate() {
                let revision = cursor.publications.get(&copy.name).copied().unwrap_or(0);
                if self.changes.changed(values::ChangeKey::MaterialBuffer(index), &revision.to_le_bytes()) {
                    encoder.copy_buffer_to_buffer(&copy.source, copy.source_bytes,
                        &self.materials.as_ref().expect("computed surface buffer table").records,
                        copy.destination_bytes, copy.size_bytes);
                    self.changes.publish(values::ChangeKey::MaterialAttributes);
                }
            }
            // Changing the interpolated pose can keep the same committed
            // tick, including when the sample returns to the held pose.
            if instance_pose_changed {
                cursor.publish_placement();
            }
            self.changes.placement_revision = cursor.placement_revision;
            if let Some(compute) = s.compute.as_ref().filter(|c|c.has_material_attributes()) {
                compute.publish_material_attributes(&mut encoder, cursor, &mut self.changes,
                    &self.materials.as_ref().expect("computed material rows").records);
            }
        }
        if let Some(compute) = &self.compute {
            let weight = instance_sample.map_or(0., |sample| (sample.elapsed / sample.duration).min(1.));
            compute.set_instance_shutter_weight(&r.device, &mut encoder, weight);
            compute.set_instance_velocity_shutter(&r.device, &mut encoder, &instance_velocity);
            compute.encode(&mut encoder);
        }
        // The placement this sample published, with or without a dense volume.
        self.published_instance_shutter = instance_sample.cloned();
        self.published_instance_velocity = instance_velocity_bits;

        if let Some(dense)=&s.dense {
            let mut sparse_ranges=std::collections::BTreeMap::new();
            if !dense.sparse_targets.is_empty() {
                let table=&self.materials.as_ref().context("sparse frame table")?.records;
                let start=table.size()-s.reservations.sparse_volume_bytes;
                let generations=&mut self.volume_generations;
                // Each simulated generation is read back, encoded and uploaded
                // once per exposure; later samples only point at it.
                if let Some(channels)=upper_sparse.take() {
                    generations.insert_sparse(upper_key.clone(),channels);
                }
                let missing=generations.missing_sparse(&dense.live_sparse, lower_key.as_ref(), dense.sparse_lower(upper_key.is_some()));
                if let (Some(compute),Some(cursor)) = (&s.compute,compute_cursor.as_ref()) && !missing.is_empty() {
                    anyhow::ensure!(cursor.exposure.is_none(), "missing staged lower sparse generation");
                    let channels=crate::sparse_volume::capture_selected(r,compute,cursor,&s.scene,
                        |name| missing.contains(name),&mut encoder,&mut self.sample_segments)?;
                    generations.insert_sparse(lower_key.clone(),channels);
                }
                sparse_ranges=generations.select_sparse(r,table,start,dense,lower_key.as_ref(),upper_key.as_ref(),self.volume_endpoints)?;
            }
            dense.publish(r, &mut encoder, &mut self.sample_segments,
                &self.materials.as_ref().expect("dense frame table").records,
                volume_sample.map(|sample| [sample.elapsed, sample.duration]), &sparse_ranges,
                &mut self.volume_generations, lower_key.as_ref(), upper_key.as_ref())?;
            self.published_volume = volume_sample.cloned();
        }
        }
        if self.reuse_values && !s.implicit_fields.is_empty() {
            if let (Some(compute), Some(cursor)) = (&s.compute, compute_cursor.as_mut()) {
                if cursor.exposure.is_some() {
                    compute.select_exposure_sample(&mut encoder, cursor, &self.sample_request, crate::compute::ExposureRead::Frame)?;
                }
            }
        }
        // Postprocessing can need a new workspace before the exposure guard
        // drops. Release spent shutter snapshots before entering the graph.
        if let (Some(compute), Some(cursor)) = (&s.compute, compute_cursor.as_mut())
            && cursor.exposure.is_some() {
            if last_sample {
                cursor.release_exposure_inputs(&[]);
            } else if self.view.sample_index + self.view.sample_batch_count == self.view.sample_count {
                // Only nominal controls follow final color. Previous placement
                // can share a full snapshot with an earlier beauty sample.
                let mut pending = vec![compute.request_key(&self.nominal_request)?];
                if self.compute.is_some() && !self.exposure_cut {
                    pending.push(compute.request_key(&self.nominal_request.previous(s.render.fps)?)?);
                }
                cursor.release_exposure_inputs(&pending);
            }
        }
        if let Some(compute)=&s.compute {compute.publish_queries(r,&mut encoder,&self.materials.as_ref().expect("compute query diagnostics").shader_errors);}
        for field in &s.implicit_fields {
            for (message,buffer,offset) in &field.statuses {
                let receipt=r.device.create_buffer(&wgpu::BufferDescriptor {label:Some("implicit solver status"),size:4,usage:wgpu::BufferUsages::MAP_READ|wgpu::BufferUsages::COPY_DST,mapped_at_creation:false});
                encoder.copy_buffer_to_buffer(buffer,*offset,&receipt,0,4);
                self.solver_receipts.push((crate::graph::PublicationDiagnostic::SolverStatus(message.clone()),receipt));
            }
            let revision=compute_cursor.as_ref().and_then(|c|c.publications.get(&field.source)).copied().unwrap_or(0);
            let published=field.acceleration.publish(&mut encoder,image_changes,revision);
            if published || sample==0 {
                field.acceleration.publish_diagnostics(r,&mut encoder,&self.materials.as_ref().expect("installed material diagnostics").shader_errors);
            }
        }
        let lod_view = {
            let [w, h] = self.view.internal.map(|v| v as f32);
            let proj_y = uniform.projection[0].abs();
            let proj_x = uniform.projection[1].abs();
            let inv_view = uniform.view.inverse();
            let proj = if inv_view.is_finite() { uniform.vp * inv_view } else { Mat4::IDENTITY };
            let is_ortho = proj.w_axis.w.abs() > 0.5;
            let near = if !is_ortho && proj.z_axis.z.abs() > 1e-12 {
                (proj.w_axis.z / proj.z_axis.z).abs().max(1e-4)
            } else {
                0.001
            };
            let ppu = (proj_x * 0.5 * w).max(proj_y * 0.5 * h);
            point_publication::LodView {
                vp: uniform.vp,
                view: uniform.view,
                pixels_per_unit: if ppu.is_finite() && ppu > 0. { ppu } else { w.hypot(h) },
                near,
                is_ortho,
            }
        };
        self.point_publication.encode(r, &mut encoder, lod_view);
        self.computed_bounds.encode(&mut encoder);
        if let Some(photon_bounds) = &mut self.photon_bounds {
            if !self.reuse_values || !photon_bounds.populated || capture {
                let extra_lights: Vec<_> = image_views.iter().chain(&seed_views)
                    .filter(|v| v.view.lighting.active)
                    .map(|v| &v.view.lighting.lights)
                    .collect();
                photon_bounds.update(r, &mut encoder, &extra_lights);
            }
            photon_bounds.publish_uniform(&mut encoder, &self.view.lighting.uniform);
        }
        self.changes.bytes = upload_bytes;
        self.changes.uploads = uploads;

        // GPU material rows can publish a different generation at the same
        // clock. Shared lighting captures consume that publication too.
        let material_attributes_changed = self.changes.dirty(values::ChangeKey::MaterialAttributes);
        let probe_geometry = probe_geometry || material_attributes_changed;
        let mut saved_sum = None;
        let mut noisy_saved = false;
        let bits = crate::graph::RunBits {
            color: self.view.color_enabled,
            final_sample: self.view.sample_index + self.view.sample_batch_count >= self.view.sample_count,
            probes: probes || (material_attributes_changed && s.probes.is_some()),
            fibre:seed || shadow_changes.dirty(values::LightingKey::Fibre)
                || (material_attributes_changed && s.fibre.is_some()),
            images: capture,
            pixels: read_pixels || self.vector_endpoint_flags != 0,
        };
        use crate::graph::Pass;
        let recording = self.view.recording();
        let seed_views_len = seed_views.len();
        let mut spans = 0;
        let mut path_interval = false;
        // A missing sparse generation already requires a new recording. Continue
        // capturing the exposure to size its replacement and validate the solver,
        // skipping Path and downstream picture/output passes for the discarded frame.
        let needs_sparse_redo = self.volume_generations.needs_sparse_redo();
        // Sequence denoising needs the same nominal inputs, but resolves colour separately.
        let defer_compositor = self.nominal_compositor && !self.sequence_capture;
        let capture_at_nominal = s.plan.effects.path || self.nominal_compositor;
        for step in &recording.steps {
            if !self.view.nominal_sample && (self.sample_segments.stop_aborted() || self.stop_still.as_ref().is_some_and(|flag| flag.requested())) {
                self.aborted_by_stop = true;
                break;
            }
            if needs_sparse_redo && matches!(step.pass,
                Pass::Path | Pass::PostSource | Pass::Denoise | Pass::Compositor
                | Pass::Resolve | Pass::AovResolve | Pass::Readback) {
                continue;
            }
            let run_deferred_compositor = defer_compositor && self.view.nominal_sample && step.pass == Pass::Compositor;
            if self.vector_endpoint_flags != 0 && matches!(step.pass, Pass::Compositor | Pass::Denoise | Pass::Readback) { continue; }
            if step.is_position_transport() && !self.view.readback_outputs.path_passes.position { continue; }
            if !(bits.runs(step.run) || run_deferred_compositor) || !step.has_path_work(sample, self.view.nominal_sample) {
                continue;
            }
            if !self.view.nominal_sample
                && step.pass == Pass::Path
                && (!self.view.color_enabled
                    || s.plan.effects.outputs.is_some_and(|o| {
                        !(o.beauty || o.aovs || o.catcher || o.light_groups || o.noisy_image || o.crypto || o.path_passes())
                    }))
            {
                continue;
            }
            if defer_compositor
                && !self.view.nominal_sample
                && bits.final_sample
                && matches!(step.pass, Pass::Compositor | Pass::Resolve)
            {
                if noisy_saved {
                    self.defer_noisy_saved = true;
                }
                continue;
            }
            if !self.view.nominal_sample {
                let rt = self.view.realtime;
                let skip_post = rt.skip_denoise
                    && !s.plan.effects.path
                    && s.render.compositor.is_empty()
                    && !s.has_catchers
                    && self.view.sample_budget() <= 1;
                let skip = match step.pass {
                    Pass::Ao => rt.skip_indirect || !self.view.gi_ready,
                    Pass::Reflections => rt.skip_reflections || !self.view.reflections_ready,
                    Pass::SubsurfaceDiffuse | Pass::SubsurfaceCompose => rt.skip_subsurface,
                    Pass::PostSource => skip_post,
                    Pass::Denoise => skip_post,
                    _ => false,
                };
                if skip {
                    continue;
                }
            }
            // Only an installed deformation stage writes this counter pair.
            // Computed-only geometry has no deformation pass; resolving its
            // unwritten timestamps would make Vulkan wait for unavailable queries.
            // Displacement is evaluated before recording this graph.
            if step.pass == Pass::Deform && (self.reuse_values || s.displacement.is_some()
                || self.geometry_chain.skin().is_empty()) {
                continue;
            }
            // Sequence denoising runs the compositor after temporal filtering;
            // snapshot its per-frame GPU targets here (before later frames or a
            // nominal control pass overwrite them) and skip the compositor step
            // before recording timestamp spans so Vulkan never waits on
            // unwritten compositor queries.
            if self.sequence_capture && step.pass == Pass::Compositor {
                if !capture_at_nominal {
                    if let Some(targets) = &self.view.sequence_compositor {
                        let snapshot = crate::compositor::SequenceSnapshot::capture(
                            r,
                            &mut encoder,
                            targets,
                            &mut self.compositor_snapshot_pool,
                        );
                        if let Some(previous) = self.captured_compositor.replace(snapshot) {
                            self.compositor_snapshot_pool.push(previous);
                        }
                    }
                }
                continue;
            }
            // Every render resolves its pass spans: the stage breakdown in each
            // render report needs them. Non-finite counting remains diagnostics.
            let step_spans = if run_deferred_compositor {
                let prev_color = self.view.color_enabled;
                self.view.color_enabled = true;
                let mask = step.timestamp_mask(&self.view);
                self.view.color_enabled = prev_color;
                mask
            } else {
                step.timestamp_mask(&self.view)
            };
            if step.pass != Pass::Path {
                // Consecutive nodes sharing a query pair own one interval.
                let mut starts = step_spans & !spans;
                let mut ms = 0.;
                while starts != 0 {
                    let index = starts.trailing_zeros() as usize;
                    let observed = self.span_gpu_ms[index];
                    ms += observed.unwrap_or(crate::raster_budget::TARGET_MS);
                    starts &= starts - 1;
                }
                self.sample_segments.admit_step(r, &mut encoder, ms);
            } else { self.sample_segments.settle(); }
            if !path_interval && step.has_nested_path_spans() && r.adapter_info.backend != wgpu::Backend::Metal {
                timing::boundary(r, &mut encoder, &self.queries, timing::query("path"));
                spans |= timing::mask("path");
                path_interval = true;
            } else if step.pass != Pass::Path && path_interval {
                timing::boundary(r, &mut encoder, &self.queries, timing::query("path") + 1);
                path_interval = false;
            }
            spans |= step_spans;
            if step.pass==Pass::Compositor && s.footage.values().any(|i|i.final_compositor) {
                let mut nominal=s.animation.samples();s.animation.sample_request_into(frame_time,&self.nominal_request,&mut nominal)?;
                for image in s.footage.values().filter(|i|i.final_compositor) {
                    let request=self.nominal_request.exact()?;
                    let clock=if image.canvas.is_some() {
                        image.canvas_instant(s,&nominal,&request)?
                    } else {
                        let base=image.time.as_ref().map(|t|vork_time::exact::Germ::point(t.exact())).unwrap_or_else(||request.clone());
                        Some(s.animation.image_time_exact(&nominal,&request,&image.name,base)?)
                    };
                    let key=image.sample_key(clock.as_ref(),s.render.fps)?;
                    if image_changes.changed(values::ChangeKey::ImageClock(image.name.clone()),&key) {
                        image_changes.image_revision+=1;
                        let receipt = image.encode(r, &mut encoder, clock.as_ref(), s.render.fps,
                            self.shader_error_readback.as_ref().and(self.materials.as_ref()).map(|m| &m.shader_errors)).inspect_err(|_| {
                                image_changes.changed(values::ChangeKey::ImageClock(image.name.clone()), &[]);
                            })?;
                        self.canvas_paints.extend(receipt);
                    }
                }
            }
            match step.pass {
                Pass::ImageInputs => {
                    r.timestamp_marker.get_or_init(|| timing::Marker::new(r))
                        .encode(&mut encoder, &self.queries, timing::query("image inputs"));
                    if let Some(volume) = &s.probes { volume.clear(&mut encoder); }
                    if let Some(fibre) = &s.fibre { fibre.clear(&mut encoder); }
                    for (i, (view, image)) in seed_views.iter_mut().zip(s.graph.views.image_renders()).enumerate() {
                        view.encode(&mut encoder, r, &s.environment, self.photon_bounds.as_ref(), self.seed_queries.as_ref().expect("seed capture timestamps installed"), image, i + 1 == seed_views_len, &mut self.denoise_ms, &mut self.sample_segments, &mut self.changes)?;
                    }
                    r.timestamp_marker.get().expect("seed timing marker initialized")
                        .encode(&mut encoder, &self.queries, timing::query("image inputs") + 1);
                }
                Pass::Deform => self.geometry_chain.encode(&mut encoder, s, &self.queries, &self.changes),
                Pass::Rays => {
                    profile_span!(_profile, "as_recording");
                    timing::boundary(r, &mut encoder, &self.queries, timing::query("acceleration structures"));
                    crate::rt::encode(&mut encoder, s, self);
                    timing::boundary(r, &mut encoder, &self.queries, timing::query("acceleration structures") + 1);
                },
                Pass::Fibre => {if let (Some(p),Some(slot))=(&s.fibre,&self.fibre) {slot.encode(&p.storage(),&mut encoder,&self.queries);}},
                Pass::Probes => {
                    if let (Some(volume), Some(slot)) = (&s.probes, &self.probes) {
                        volume.encode(&mut encoder, slot, &self.queries, probe_geometry, probe_strata);
                    }
                }
                Pass::Images => {
                    timing::boundary(r, &mut encoder, &self.queries, timing::query("images"));
                    let last = image_dirty.iter().rposition(|dirty| *dirty).expect("capture has dirty images");
                    for (i, (view, image)) in image_views
                        .iter_mut()
                        .zip(s.graph.views.image_renders())
                        .enumerate()
                    {
                        if image_dirty[i] {
                            view.encode(&mut encoder, r, &s.environment, self.photon_bounds.as_ref(), &self.queries, image, i == last, &mut self.denoise_ms, &mut self.sample_segments, &mut self.changes)?;
                        }
                    }
                }
                Pass::Denoise => {
                    if let Some(raw) = &self.view.post.noisy_accumulation {
                        encoder.copy_buffer_to_buffer(&self.view.post.accumulation, 0, raw, 0, raw.size());
                        noisy_saved = true;
                    }
                    let filter = if self.view.realtime.skip_denoise {
                        Some(false)
                    } else {
                        self.sample_window.and_then(|w| w.denoise)
                    };
                    if self.sequence_capture && filter != Some(false)
                        && let Some(stage) = &self.view.post.denoiser
                    {
                        stage.run(r, &mut encoder, self.view.sample_count, self.display_exposure_gain, &mut self.denoise_ms, &mut self.sample_segments)?;
                        self.captured_denoised = stage.capture_denoised(
                            r,
                            &mut encoder,
                            self.view.sample_count,
                            &mut self.denoise_ms,
                            &mut self.sample_segments,
                        )?;
                    } else if filter != Some(false) && let Some(stage) = &self.view.post.denoiser {
                        if self.sample_window.is_some_and(|w| w.end < w.budget) {
                            saved_sum = Some(stage.save_sum(r, &mut encoder));
                        }
                        stage.run(r, &mut encoder, self.view.sample_count, self.display_exposure_gain, &mut self.denoise_ms, &mut self.sample_segments)?;
                    } else if let Some(stage) = self.view.post.reconstruction.as_ref().or_else(|| {
                        self.view.post.denoiser.as_ref()
                            .filter(|_| s.render.compositor.is_empty() && !s.has_catchers)
                            .map(|denoiser| denoiser.raw_reconstruction(r, self.view.sample_count as u32))
                    }) {
                        if self.sample_window.is_some() {
                            stage.normalize_prefix(&r.queue, self.view.sample_count as u32);
                        }
                        stage.encode(&mut encoder,Some(&self.queries));
                        spans |= timing::mask("reconstruction");
                    }
                }
                Pass::Compositor if run_deferred_compositor => {
                    if let Some(captured) = self.captured_uniform {
                        let staging = crate::gpu_memory::buffer_init(
                            &r.device,
                            "deferred compositor uniform",
                            bytemuck::bytes_of(&captured),
                            wgpu::BufferUsages::COPY_SRC,
                        );
                        encoder.copy_buffer_to_buffer(&staging, 0, &self.view.uniform, 0, staging.size());
                    }
                    let prev_color = self.view.color_enabled;
                    self.view.color_enabled = true;
                    let result = crate::graph::encode_view(&mut encoder, &self.view, step, r, &mut self.sample_segments);
                    self.view.color_enabled = prev_color;
                    result?;
                }
                Pass::Resolve => {
                    if self.vector_endpoint_flags == 0 && self.sequence_capture && self.view.nominal_sample
                        && capture_at_nominal
                        && let Some(targets) = &self.view.sequence_compositor
                    {
                        let snapshot = crate::compositor::SequenceSnapshot::capture(
                            r,
                            &mut encoder,
                            targets,
                            &mut self.compositor_snapshot_pool,
                        );
                        if let Some(previous) = self.captured_compositor.replace(snapshot) {
                            self.compositor_snapshot_pool.push(previous);
                        }
                    }
                    if defer_compositor && self.view.nominal_sample
                        && let (Some(captured), Some(mut nominal)) = (self.captured_uniform, self.nominal_uniform)
                    {
                        let color_mask = constants::OUTPUT_GPU_COLOR
                            | constants::OUTPUT_COLOR_PLANE
                            | vork_slang::registry::OUTPUT_COLOR_PLANE16
                            | constants::OUTPUT_FLOAT_COLOR
                            | constants::OUTPUT_FLOAT_NOISY;
                        let flags = (nominal.projection[3] as u32)
                            | ((captured.projection[3] as u32) & color_mask);
                        nominal.projection[3] = flags as f32;
                        let staging = crate::gpu_memory::buffer_init(
                            &r.device,
                            "deferred resolve uniform",
                            bytemuck::bytes_of(&nominal),
                            wgpu::BufferUsages::COPY_SRC,
                        );
                        encoder.copy_buffer_to_buffer(&staging, 0, &self.view.uniform, 0, staging.size());
                    }
                    if (noisy_saved || (defer_compositor && self.view.nominal_sample && self.defer_noisy_saved))
                        && let Some(raw) = &self.view.post.noisy_accumulation
                    {
                        encoder.copy_buffer_to_buffer(raw, 0, &self.view.post.accumulation, 0, raw.size());
                    }
                    // A deferred resolve delivers the composited colour as well as nominal controls.
                    // Its display dispatch is colour-only, unlike the packed control resolve.
                    let color_enabled = self.view.color_enabled;
                    self.view.color_enabled |= defer_compositor && self.view.nominal_sample;
                    let result = crate::graph::encode_view(&mut encoder, &self.view, step, r, &mut self.sample_segments);
                    self.view.color_enabled = color_enabled;
                    result?;
                }
                Pass::Readback => self.ring.encode(&mut encoder, self.view.readback_outputs),
                _ => {
                    if step.pass == Pass::Path && let Some(path) = &s.path {
                        if let Some(trigger) = path.submit_trigger() {
                            self.sample_segments.set_on_submit(Some(trigger));
                        }
                    }
                    crate::graph::encode_view(&mut encoder, &self.view, step, r, &mut self.sample_segments)?;
                }
            }
        }
        if let Some((saved, accumulation)) = saved_sum {
            encoder.copy_buffer_to_buffer(&saved, 0, &accumulation, 0, saved.size());
        }
        if path_interval {
            timing::boundary(r, &mut encoder, &self.queries, timing::query("path") + 1);
        }
        self.image_views = image_views;
        self.seed_views = seed_views;
        // Surface recording failures before native encoder interop needs a valid HAL encoder.
        self.gpu_check(r)?;
        if self.sample_segments.stop_aborted() {
            self.aborted_by_stop = true;
        }
        if self.aborted_by_stop {
            self.sample_spans.push(spans);
            return Ok(encoder);
        }
        let finish_display = if defer_compositor {
            self.view.nominal_sample
        } else {
            self.view.color_enabled
                && !self.view.nominal_sample
                && !self.sequence_capture
                && self.view.sample_index + self.view.sample_batch_count >= self.view.sample_count
        };
        if !needs_sparse_redo && finish_display {
            self.ring.encode_video(&mut encoder, &self.view.output);
            let pixels = u64::from(self.view.width) * u64::from(self.view.height);
            let display = if self.view.write_color {
                Some(crate::display_stats::Display::Texture(&self.view.output))
            } else if self.view.readback_outputs.color || self.view.readback_outputs.color16 {
                Some(crate::display_stats::Display::Packed(&self.view.post.pixels, pixels))
            } else {
                None // float colour only: no display image is made
            };
            if let Some(display) = display {
                // Like pass descriptors, the endpoints are always written and resolved.
                self.exposure_report.encode(r, &mut encoder, display, Some(&self.queries));
                spans |= timing::mask("exposure");
            }
        }
        if self.group_ends[query_slot] {
            timing::boundary(r, &mut encoder, &self.queries, timing::sample_query() + 1);
        }
        let deferred_queries = batch && r.adapter_info.backend != wgpu::Backend::Metal;
        if !deferred_queries {
            self.resolve_timestamps(&mut encoder, &self.queries, query_slot, spans);
        }
        if last_sample {if let Some(validation)=&self.environment_diagnostics {validation.copy(&mut encoder);}}
        #[cfg(test)]
        if let Some((snapshots, stride)) = &self.spill_page_snapshots && !self.view.nominal_sample {
            let arena = &self.materials.as_ref().unwrap().shader_errors;
            for pass in self.view.sample_index..self.view.sample_index + self.view.sample_batch_count {
                encoder.copy_buffer_to_buffer(
                    arena, crate::materials::SHADER_DIAGNOSTICS_BYTES, snapshots,
                    pass as u64 * stride, *stride,
                );
            }
        }
        // Shader diagnostics accumulate over the exposure; collection needs one final copy.
        if let Some(readback) = self.shader_error_readback.as_ref().filter(|_| last_sample) {
            let materials = self.materials.as_ref().expect("installed material diagnostics");
            encoder.copy_buffer_to_buffer(&materials.shader_errors, 0, readback, 0, crate::materials::SHADER_DIAGNOSTICS_BYTES);
            let mut offset = crate::materials::SHADER_DIAGNOSTICS_BYTES;
            for view in self.views() {
                let bitmap = &view.post.invalid_bitmap;
                let bytes = bitmap.end - bitmap.start;
                encoder.copy_buffer_to_buffer(&view.post.pixels, bitmap.start, readback, offset, bytes);
                offset += bytes;
            }
            let bitmap = &materials.authored_normal_bitmap;
            if !bitmap.is_empty() {
                encoder.copy_buffer_to_buffer(&materials.shader_errors, bitmap.start, readback, offset, bitmap.end - bitmap.start);
            }
        }
        self.sample_spans.push(spans);
        if self.profile && last_sample {
            encoder.copy_buffer_to_buffer(&self.view.post.nonfinite,(vork_slang::registry::NONFINITE_SHADE*4) as u64,self.nonfinite_readback.as_ref().unwrap(),0,((vork_slang::registry::NONFINITE_WORDS-vork_slang::registry::NONFINITE_SHADE)*4) as u64);
            encoder.clear_buffer(&self.view.post.nonfinite,0,None);
        }
        if last_sample {
            // Distinct sample query sets retain counters until all sample work is
            // recorded. Resolve at the exposure boundary, avoiding query waits
            // and readback copies between samples.
            if deferred_queries {
                for (sample, &mask) in self.sample_spans.iter().enumerate().skip(self.sample_window.map_or(0, |w| w.first)) {
                    self.resolve_timestamps(&mut encoder, &self.sample_queries[sample], sample, mask);
                }
            }
            encoder.copy_buffer_to_buffer(&self.query_resolve, 0, &self.query_readback, 0,
                timing::resolve_stride() * self.sample_spans.len() as u64);
            // Include every receiver/capture in this exposure, using the same
            // final submission and lifetime fence as its other readbacks.
            if let Some((source,feedback)) = &self.probe_feedback {
                encoder.copy_buffer_to_buffer(&source.source,source.status_offset,feedback,0,feedback.size());
            }

        }
        // The exposure owns one diagnostic result. Copy after its final colour
        // sample; nominal controls do not write transport diagnostics. Copying
        // after every accumulation sample would add needless storage barriers.
        if bits.final_sample {
            if let Some(compute)=&self.compute {encoder.copy_buffer_to_buffer(&compute.errors,0,&compute.error_readback,0,8);}
            if let Some(destination) = &self.slot_overflow {
                for (index, view) in self.views().enumerate() {
                    if let Some(view) = &view.decoupled {
                        let count_bytes = 4 * crate::passes::decoupled::FRAGMENT_NODES as u64;
                        let offset = (4 + count_bytes) * index as u64;
                        encoder.copy_buffer_to_buffer(&view.overflow, 4, destination, offset, 4);
                        encoder.copy_buffer_to_buffer(&view.fragments.buffer, crate::passes::decoupled::FRAGMENT_COUNTS_OFFSET, destination, offset + 4, count_bytes);
                    }
                }
            }
        }
        self.finish_ms = self.denoise_ms.finish_ms - finish_before;
        if capture { image_changes.image_revision += 1; }
        self.cpu_ms = start.elapsed().as_secs_f64() * 1000.;
        if let (Some(compute), Some(cursor)) = (&s.compute, compute_cursor.as_mut()) {
            compute.restore_exposure_canonical(&mut encoder, cursor);
        }
        Ok(encoder)
    }
    fn finish_sample(
        &mut self,
        r: &Renderer,
        encoder: wgpu::CommandEncoder,
        batch: Option<&mut crate::command_finish::Batch<'_>>,
        submission_end: bool,
        validation_group_size: usize,
    ) -> Option<wgpu::CommandEncoder> {
        let start = Instant::now();
        let end = self.view.sample_index + self.view.sample_batch_count;
        let streaming = batch.is_none();
        if submission_end {
            if let Some(done) = vork_slang::progress::sample_counter() {
                encoder.on_submitted_work_done(move || { done.fetch_max(end, std::sync::atomic::Ordering::Relaxed); });
            }
        }
        let (recording, submission, finish_ms) = self.sample_segments.finish_sample(
            r, encoder, batch, submission_end,
            end != self.group_ends.len() && end % validation_group_size != 0);
        if streaming {
            if self.sample_segments.stop_aborted() {
                self.aborted_by_stop = true;
            }
            self.submission = submission;
            self.finish_ms += finish_ms;
            self.cpu_ms += start.elapsed().as_secs_f64() * 1000.;
        }
        recording
    }

    fn resolve_timestamps(&self, encoder: &mut wgpu::CommandEncoder, queries: &wgpu::QuerySet, sample: usize, spans: u128) {
        for start in timing::spans(spans).map(timing::query) {
            encoder.resolve_query_set(queries, start..start + 2, &self.query_resolve,
                timing::resolve_offset(sample, start));
        }
        let begin = sample == 0 || self.group_ends[sample - 1];
        let end = self.group_ends[sample];
        let query = timing::sample_query();
        if begin && end {
            encoder.resolve_query_set(queries, query..query + 2, &self.query_resolve,
                timing::resolve_offset(sample, query));
        } else if begin {
            encoder.resolve_query_set(queries, query..query + 1, &self.query_resolve,
                timing::resolve_offset(sample, query));
        } else if end {
            encoder.resolve_query_set(queries, query + 1..query + 2, &self.query_resolve,
                timing::group_end_offset(sample));
        }
    }

    pub(crate) fn publication_sequence(&self) -> Option<u64> {
        self.publication_sequence
    }

    /// Drain a queued successor without throwing away accepted independent output.
    pub(crate) fn collect_for_redo(&mut self, r: &Renderer, independent: bool) -> Result<()> {
        let submission = self.submission.clone().context("submitted successor has no fence")?;
        let readback = self.collect_checked(r, CollectionPurpose::DrainForReplay { independent })?;
        if independent {
            self.completed = Some(CompletedFrame {
                nominal_frame: self.nominal_frame,
                nominal_request: self.nominal_request.clone(),
                time: self.submitted_time,
                outputs: self.view.readback_outputs,
                profile: self.profile,
                write_color: self.write_color,
                submission,
                readback,
            });
        }
        Ok(())
    }

    /// Waits for this slot’s submission. Probe scenes require submission-order collection.
    pub fn collect(&mut self, r: &Renderer) -> Result<FrameOutput> {
        self.collect_readback(r)?.unpack()
    }
    /// Transfer this entry to its consumers; resubmission waits for the last lease.
    /// Device errors, naming the most recent frame and the work frames run.
    fn gpu_check(&self, r: &Renderer) -> Result<()> {
        r.errors.check().with_context(|| self.failed_frame())
    }
    /// Whether this frame completed on the device, from its decoded evidence (`completion`:
    /// timestamps and exposure count) and what the device recorded. Some drivers report a reset
    /// only on the next submission, after the old fence/map succeeded: probe without draining
    /// later frame slots. Native queue submission already performs nonblocking maintenance and
    /// delivers its errors synchronously; another poll repeats that work.
    fn complete(&self, r: &Renderer, completion: Result<()>) -> Result<()> {
        r.errors.frame_complete(completion).with_context(|| self.failed_frame())?;
        crate::command_finish::Segments::flush(&r.queue);
        self.gpu_check(r)
    }
    /// A refusal the authored scene or one of its programs caused, as this frame's diagnostics
    /// report it. The diagnostics were read from the device, so the frame's completion is
    /// established first, exactly as for a frame that is delivered: a frame that did not
    /// complete is the device's failure, whatever its diagnostics say about the scene.
    fn authored(&self, r: &Renderer, completion: Result<()>, refusal: anyhow::Error) -> anyhow::Error {
        match self.complete(r, completion) {
            Err(error) => error,
            Ok(()) => crate::failure::scene(refusal),
        }
    }
    fn failed_frame(&self) -> FailedFrame {
        FailedFrame(format!("GPU failed at or before the frame at {}s; frames run {}; frame discarded", self.submitted_time, self.work))
    }
    fn frame_device_error(&self, error: anyhow::Error) -> anyhow::Error {
        if error.is::<FailedFrame>() { return error; }
        crate::failure::device(error).context(self.failed_frame())
    }
    fn with_frame_failure(&self, error: anyhow::Error) -> anyhow::Error {
        attach_frame_failure(error, || self.failed_frame())
    }
    /// Probe scenes share captures across slots. Collect their frames in submission
    /// order. An out-of-order collection leaves the slot pending for a later call.
    pub fn collect_readback(&mut self, r: &Renderer) -> Result<FrameReadback> {
        if let (Some(order), Some(sequence)) = (&self.probe_collection, self.probe_submission) {
            ensure!(order.lock().unwrap().accepted == sequence,
                "collect earlier probe frames in submission order and replay any rejected producer before collecting this frame");
        }
        let output = self.collect_checked(r, CollectionPurpose::Deliver)?;
        if let (Some(order), Some(_)) = (&self.probe_collection, self.probe_submission.take()) {
            order.lock().unwrap().accepted += 1;
        }
        Ok(output)
    }
    fn collect_checked(&mut self, r: &Renderer, purpose: CollectionPurpose) -> Result<FrameReadback> {
        // Validate every queued producer before returning any dependent image,
        // even when the caller collects successors out of submission order.
        // Receipts use the existing slot readbacks; no extra GPU pass is needed.
        let checked = self.check_publication_maps(r, purpose, MappedReceipt::request);
        let result = self.collect_readback_inner(r);
        let result = collected(checked, result);
        let raster_feedback = self.sample_segments.raster_feedback.take();
        // Captures and retained publications may already have been consumed by
        // queued successors. An asynchronous failure invalidates the install,
        // not just this slot. Reservation retries have their own drained replay.
        if let Err(error) = &result {
            let exposure_only = self.publication_checks.is_none() && self.probe_collection.is_none()
                && is_loop_exhaustion(error);
            if !error.is::<FrameRedo>() && !exposure_only {
                self.invalidate_publication(error);
            }
        }
        if (result.is_ok() || result.as_ref().is_err_and(|error| error.is::<FrameRedo>()))
            && let Some(error) = self.publication_error.get() {
            return Err(error.invalidated("frame publication invalidated; reinstall the scene"));
        }
        if result.is_ok() && !matches!(purpose, CollectionPurpose::DrainForReplay { independent: false }) && let Some(feedback) = raster_feedback { feedback.accept(); }
        result
    }
    fn invalidate_publication(&self, error: &anyhow::Error) {
        self.publication_error.get_or_init(|| crate::graph::PublicationFailure::from(error));
    }
    fn check_publication_maps(&self, r: &Renderer, purpose: CollectionPurpose,
        mut map: impl FnMut(wgpu::Buffer) -> ReceiptMap) -> Result<()> {
        use crate::graph::PublicationOutcome;
        let Some(checks) = &self.publication_checks else {return Ok(());};
        // A retained readback was validated before the generation changed. Its
        // delivery checks device and install health but has no new producers.
        // A stopped submission is drained without delivering an image. It
        // queued no publication receipts, even if this slot previously did.
        if self.completed.is_some() || self.aborted_by_stop { return Ok(()); }
        let sequence = self.publication_sequence.context("submitted frame has no publication sequence")?;
        let mut checks = checks.lock().unwrap();
        match self.validate_publications(r, &mut checks, sequence, purpose, &mut map) {
            Err(error) => {
                self.invalidate_publication(&error);
                checks.outcome = PublicationOutcome::Failed;
                return Err(error);
            }
            Ok(demands) if !demands.is_empty() => match &mut checks.outcome {
                PublicationOutcome::Valid => checks.outcome = PublicationOutcome::MustRedo(demands),
                PublicationOutcome::MustRedo(previous) => previous.extend(demands),
                PublicationOutcome::Failed => {}
            },
            Ok(_) => {}
        }
        match &checks.outcome {
            PublicationOutcome::Valid => Ok(()),
            PublicationOutcome::Failed => Err(self.publication_error.get().expect("published failure").invalidated("frame publication invalidated; reinstall the scene")),
            PublicationOutcome::MustRedo(demands) => {
                let applicable = demands.iter().filter(|(producer, demand)| purpose.depends_on(sequence, *producer, demand));
                match applicable.map(|(_, demand)| *demand).reduce(Reservations::max) {
                    Some(demand) => Err(FrameRedo(demand).into()),
                    None => Ok(()),
                }
            }
        }
    }
    fn validate_publications(&self, r: &Renderer, checks: &mut crate::graph::PublicationQueue, sequence: u64, purpose: CollectionPurpose,
        map: &mut impl FnMut(wgpu::Buffer) -> ReceiptMap) -> Result<Vec<(u64, Reservations)>> {
        // Register every map before waiting. Concurrent submitters can append
        // receipts out of queue order, so the last receipt is not a covering fence.
        let mut pending = Vec::new();
        let mut submissions = Vec::new();
        for (sequence, (submission, buffers)) in checks.drain_through(sequence) {
            submissions.push(submission);
            for (kind, buffer) in buffers {
                // The collector's own frame is also a producer. Validate its
                // completion evidence before releasing the publication queue.
                pending.push((sequence, kind, map(buffer)));
            }
        }
        wait_publication_submissions(submissions, |submission| r.wait(Some(submission)))
            .map_err(|error| self.frame_device_error(error))?;
        // Decode and unmap every receipt before reporting an invalid publication.
        let mut failure = None;
        let mut demands = Vec::new();
        let mut colours = Vec::new();
        let mut completion = Ok(());
        for (sequence, kind, rx) in pending {
            let receipt = rx.recv()??;
            let mapped = receipt.0.get_mapped_range(..);
            use crate::graph::PublicationDiagnostic as Diagnostic;
            let words: &[u32] = bytemuck::cast_slice(&mapped);
            let code = words.first().copied().unwrap_or(0);
            let invalidated = |reason: String| anyhow::anyhow!("frame publication invalidated by {reason}; reinstall the scene");
            match kind {
                Diagnostic::Timestamps { mut first, group_ends } => {
                    let mut result = Err(anyhow::anyhow!("producer has no completed GPU sample group"));
                    for (last, &ends) in group_ends.iter().enumerate().skip(first) {
                        if ends {
                            result = sample_group_times(&mapped, first, last, r.queue.get_timestamp_period()).map(|_| ());
                            if result.is_err() { break; }
                            first = last + 1;
                        }
                    }
                    completion = completion.and(result);
                }
                Diagnostic::Exposure(pixels) => completion = completion.and(crate::display_stats::decode(words, pixels).map(|_| ())),
                Diagnostic::RasterSlots => {
                    let demand = raster_slot_demand(words);
                    if demand != Reservations::default() { demands.push((sequence, demand)); }
                }
                Diagnostic::ProbeStatus => {
                    if code == 0 { continue; }
                    let probe_pages = self.reservations.probe_pages.checked_add(1).context("probe generation exhausted")?;
                    demands.push((sequence, Reservations { probe_pages, ..Default::default() }));
                }
                Diagnostic::Shader { height, band_rows } => {
                    let shading_evaluations = (u64::from(words.get(3).copied().unwrap_or(0)) * height).div_ceil(band_rows);
                    if shading_evaluations != 0 {
                        demands.push((sequence, Reservations { shading_evaluations, ..Default::default() }));
                    }
                    match self.shader_diagnostic(r, words) {
                        ShaderVerdict::Clean => {}
                        ShaderVerdict::Loop(site) => { failure.get_or_insert_with(|| LoopExhaustion::refusal(site)); }
                        ShaderVerdict::Failure(error) => { failure.get_or_insert(error); }
                        ShaderVerdict::Grow(growth) => demands.push((sequence, growth)),
                        ShaderVerdict::Colour(colour) => colours.push((sequence, colour)),
                    }
                }
                _ if code == 0 => {}
                Diagnostic::Environment => { failure.get_or_insert_with(environment_refusal); }
                Diagnostic::SolverStatus(message) => { failure.get_or_insert_with(|| crate::failure::scene(invalidated(format!("{message} (reported value: {code})")))); }
                Diagnostic::Placement => { failure.get_or_insert_with(|| placement_refusal(code)); }
                Diagnostic::ComputedGeometry => { failure.get_or_insert_with(|| invalidated(computed_geometry::Bounds::validation_message(code).to_owned())); }
                Diagnostic::TriangleDisplacement(draw) => {
                    failure.get_or_insert_with(|| anyhow::anyhow!("material displacement produced nonfinite geometry for draw {draw}")
                        .context(crate::graph::Transients::RECORDING_ABORTED));
                }
                Diagnostic::PointDisplacement => { failure.get_or_insert_with(|| invalidated(format!("point displacement diagnostic {code}"))); }
            }
        }
        // What the device recorded outranks what its receipts say about the scene.
        if let Err(error) = completion { r.errors.frame_complete(Err::<(), _>(error))?; }
        // Resolve provisional colour after all reservation evidence, including
        // demands retained by earlier collectors, regardless of buffer order.
        let previous = match &checks.outcome {
            crate::graph::PublicationOutcome::MustRedo(previous) => previous.as_slice(),
            _ => &[],
        };
        if failure.is_none() {
            failure = colours.into_iter().find_map(|(frame, colour)| {
                let redoing = previous.iter().chain(&demands).any(|(producer, demand)| purpose.depends_on(frame, *producer, demand));
                (!redoing).then(|| colour.refusal())
            });
        }
        if let Some(failure) = failure {
            r.errors.check()?;
            return Err(failure);
        }
        Ok(demands)
    }
    fn shading_band_share(&self) -> (u64, u64) {
        self.views().filter_map(|view|view.decoupled.as_ref()).map(|v|(u64::from(v.extent[1]),u64::from(v.band_rows)))
            .max_by(|a,b|(a.0*b.1).cmp(&(b.0*a.1))).unwrap_or((1,1))
    }
    /// What a dielectric interior overflow asks of the next exposure. A staged
    /// row that filled below its ceiling widens fourfold toward it; the arena
    /// grows fourfold too until the binding limit, after which the wider rows
    /// admit fewer simultaneous paths. A row at its ceiling refuses, as does a
    /// full raster arena at the limit. Raster lists grow the shared arena.
    fn interior_growth(&self, r: &Renderer, row_full: u32) -> Option<Reservations> {
        let dielectric_spill = self.spill_growth(r);
        if row_full == 0 {
            return dielectric_spill.map(|dielectric_spill| Reservations { dielectric_spill, ..Default::default() });
        }
        interior_widening(row_full, self.interior_ceiling(r)?).map(|path_interior_row| Reservations {
            path_interior_row,
            dielectric_spill: dielectric_spill.unwrap_or(0),
            ..Default::default()
        })
    }
    /// The widest row worth requesting: the proven bound
    /// (passes::path::Occupancy), or the most one path can hold in the largest
    /// arena the device binds, whichever is narrower. Copies are those the
    /// slot's recordings admitted with (a parked coverage walk only where a
    /// recording writes first outputs), so the ceiling matches admission.
    fn interior_ceiling(&self, r: &Renderer) -> Option<u32> {
        let materials = self.materials.as_ref()?;
        let tail = materials.authored_normal_bitmap.end - materials.authored_normal_bitmap.start;
        Some(self.path_interior_bound.min(crate::materials::boundary_arena::widest_row(r, tail, materials.interior_copies())))
    }
    fn spill_growth(&self, r: &Renderer) -> Option<u64> {
        let materials = self.materials.as_ref()?;
        let bitmap_bytes = materials.authored_normal_bitmap.end - materials.authored_normal_bitmap.start;
        spill_growth(materials.spill_bytes(), crate::materials::boundary_arena::limit(r).saturating_sub(bitmap_bytes))
    }
    fn shader_diagnostic(&self, r: &Renderer, words: &[u32]) -> ShaderVerdict<anyhow::Error> {
        use vork_slang::registry::*;
        let word = |i: u32| words.get(i as usize).copied().unwrap_or(0);
        let code = word(0);
        let detail = word(1);
        let loop_site = word(LOOP_SITE_WORD);
        let budget_site = word(RAY_QUERY_BUDGET_SITE_WORD);
        let low_diversity = budget_site != 0 && word(RAY_QUERY_LOW_DIVERSITY_SITE_WORD) == budget_site;
        #[cfg(test)]
        let (initial_candidates, ceiling_candidates) = (r.test_initial_candidate_allowance, r.test_candidate_allowance);
        #[cfg(not(test))]
        let (initial_candidates, ceiling_candidates) = (None, None);
        let current_candidates = crate::rt::candidate_allowance(self.reservations.ray_query_candidates, initial_candidates, ceiling_candidates);
        let budget_growth = (budget_site != 0).then(|| {
            crate::rt::next_candidate_allowance(current_candidates, ceiling_candidates)
                .map(|ray_query_candidates| Reservations { ray_query_candidates, ..Default::default() })
        });
        let coverage_growth = (code == COVERAGE_ID_POOL_EXHAUSTED).then(|| {
            let nodes = self.views().filter_map(|v| v.decoupled.as_ref()?.coverage.as_ref())
                .map(|c| c.overflow_nodes).max().unwrap_or(0);
            nodes.checked_mul(2).filter(|n| *n > 0)
                .map(|coverage_nodes| Reservations { coverage_nodes, ..Default::default() })
        }).flatten();
        let interior_growth = (code == PATH_BOUNDARY_OVERFLOW)
            .then(|| self.interior_growth(r, word(PATH_INTERIOR_ROW_FULL_WORD)))
            .flatten();
        shader_verdict(
            code,
            loop_site,
            budget_site,
            interior_growth,
            coverage_growth,
            budget_growth,
            || RayQueryBudgetExhaustion::refusal(budget_site, current_candidates, low_diversity),
            |code| {
            let scene = crate::failure::scene;
            match code {
                PATH_BOUNDARY_OVERFLOW => {
                    let failed_insertions = word(19);
                    let mut ids = vec![detail];
                    ids.extend(words.get(16..).unwrap_or_default().iter().take(3));
                    ids.sort_unstable();
                    ids.dedup();
                    let names = ids.iter().filter_map(|&id| self.boundary_names.get(id as usize)).cloned().collect::<Vec<_>>().join(", ");
                    let bytes = self.materials.as_ref().map_or(0, |m| m.spill_bytes());
                    let limits = r.device.limits();
                    let row = word(PATH_INTERIOR_ROW_FULL_WORD);
                    if row != 0 && row < self.path_interior_bound {
                        return crate::gpu_memory::device_limit(format_args!("one path's dielectric interiors; active glass examples: {names}"),
                            format_args!("more than {row} descriptors of {} bytes (proven bound {})", crate::materials::boundary_arena::NODE_BYTES, self.path_interior_bound),
                            format_args!("the largest interior arena ({} bytes, max_storage_buffer_binding_size={} bytes, max_buffer_size={} bytes)",
                                crate::materials::boundary_arena::limit(r), limits.max_storage_buffer_binding_size, limits.max_buffer_size),
                            "reduce overlapping glass geometry").into();
                    }
                    if row != 0 {
                        return anyhow::anyhow!("a staged path filled its {row}-descriptor dielectric interior row, which is proven to hold every solid it can be inside (bound {}); active glass examples: {names}", self.path_interior_bound);
                    }
                    crate::gpu_memory::device_limit(format_args!("dielectric interior spill arena; active glass examples: {names}"), format_args!("more than the allocated {bytes} bytes ({failed_insertions} failed interior insertions)"), format_args!("device memory={} bytes, max_storage_buffer_binding_size={} bytes, max_buffer_size={} bytes",r.device_memory,limits.max_storage_buffer_binding_size,limits.max_buffer_size), "reduce overlapping glass geometry or resolution").into()
                }
                COVERAGE_ID_POOL_EXHAUSTED => anyhow::anyhow!("ranked object coverage overflowed its distinct-ID pool; request a declared selection mask or reduce camera samples"),
                CAMERA_COVERAGE_INVALID => anyhow::anyhow!("cached opaque slot coverage exceeds the camera sample budget; frame refused"),
                GEOMETRY_NONFINITE => scene(anyhow::anyhow!("geometry prefix on object {detail} produced nonfinite geometry; make displacement positions and shading frames finite")),
                IMPLICIT_INVALID => scene(anyhow::anyhow!("implicit grid has a nonfinite sample, constant-zero cell or singular zero gradient (object {detail})")),
                constants::PATH_BOUNDARY_AMBIGUOUS => scene(anyhow::anyhow!("path solid boundary requires the same IOR and absorption descriptor in every surface lobe (object {detail})")),
                PATH_MEDIUM_DISTANCE => scene(anyhow::anyhow!("world fog optical depth cannot be certified over this ray distance; use a finite fog carrier or rescale scene distances and coefficients; frame refused")),
                PATH_MEDIUM_INVALID => scene(anyhow::anyhow!("medium program {detail} returned invalid physical coefficients: absorption, scattering and emission must be finite and nonnegative with anisotropy strictly between -1 and 1 and diameter either zero or strictly between 5 and 50 micrometres; frame refused")),
                PATH_MEDIUM_WORK if detail >> 24 == 255 => scene(anyhow::anyhow!("stage 1 fog does not support custom light callbacks; use std/openpbr surfaces or render the fog externally; frame refused without an image")),
                PATH_MEDIUM_WORK => scene(anyhow::anyhow!("fog path exceeded the work limit during medium tracking; reduce extinction, tighten the extinction bound, or shorten the carrier; frame refused")),
                ENVIRONMENT_INVALID => environment_refusal(),
                VIEW_DESTINATION => scene(anyhow::anyhow!(crate::display_program::OTHER_DISPLAY)),
                CAMERA_RAY_INVALID => scene(anyhow::anyhow!("camera program returned a non-finite ray, zero direction or invalid t_min/t_max interval")),
                PATH_LAYOUT_INVALID => anyhow::anyhow!("staged path shader addresses disagree with host state layout"),
                PATH_PROPAGATION_ERROR => scene(anyhow::anyhow!("authored propagation failed: invalid segment (code {detail})")),
                PATH_MEDIUM_DIVERGENT => scene(anyhow::anyhow!(crate::medium::DIVERGENT_WORLD_EMISSION)),
                PATH_MEDIUM_MAJORANT => {
                    if let Some(&[binding, observed]) = words.get(MEDIUM_VIOLATION_WORD as usize..).and_then(|w| w.first_chunk::<2>())
                        && let Some((name, declared)) = self.medium_ceilings.get(&binding) {
                        let observed = f32::from_bits(observed);
                        scene(FrameRefused(format!("medium {name:?} observed extinction {observed} exceeds declared extinction_majorant {declared} per world metre; raise material.extinction_majorant to at least the largest extinction the shader returns, for example \"extinction_majorant\": {}; frame refused", observed * 2.)).into())
                    } else if !f32::from_bits(detail).is_finite() {
                        scene(FrameRefused("medium tracking rate exceeds finite numeric range; rescale scene distances and coefficients; frame refused".into()).into())
                    } else {
                        let observed = f32::from_bits(detail);
                        FrameRefused(format!("certified medium extinction bound violated (observed {observed}): shader produced coefficients outside its compiler certificate; declare material.extinction_majorant on the medium's material to replace the certificate, at least the largest extinction its shader returns, for example \"extinction_majorant\": {}; frame refused", observed * 2.)).into()
                    }
                }
                _ => {
                    // An unknown code can be a buffer read back from a reset GPU (Windows TDR maps it without error).
                    // Submit and wait once more so a lost device reports itself (and VK_EXT_device_fault with VORK_DEVICE_FAULT=1).
                    let poll = r.errors.probe(|| { r.queue.submit([]); }, || {
                        r.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: Some(std::time::Duration::from_secs(5)) })
                    });
                    let poll = match poll { Ok(poll) => poll, Err(error) => return error };
                    anyhow::anyhow!("unrecognized shader diagnostic code {code} (detail {detail}); device after a further submit: {poll:?}")
                }
            }
        })
    }
    fn rendered_sample_count(&self) -> usize {
        // Each recorded exposure stratum integrates the selected visibility budget.
        // The nominal control pass leaves the view's accumulation count unchanged.
        let visibility_samples = if self.view.color_enabled {
            self.view.visibility_samples as usize
        } else {
            1
        };
        self.view.sample_count * visibility_samples
    }

    fn collect_readback_inner(&mut self, r: &Renderer) -> Result<FrameReadback> {
        #[cfg(feature = "frame-profile")]
        let _profile_event = crate::frame_profile::event("collect", self.nominal_frame, self.submitted_time);
        self.gpu_check(r)?;
        ensure!(self.pending, "frame slot has no submitted frame");
        if let Some(done) = self.completed.take() {
            self.submission = None;
            self.pending = false;
            return Ok(done.readback);
        }
        // Small diagnostic words, read and unmapped before any error is reported.
        let diagnostics = [
            self.nonfinite_readback.as_ref().filter(|_| self.profile),
            self.slot_overflow.as_ref(),
            self.shader_error_readback.as_ref(),
            self.environment_diagnostics.as_ref().map(|v|&v.readback),
            self.exposure_report.pending(),
            self.compute.as_ref().map(|c|&c.error_readback),
            self.probe_feedback.as_ref().map(|(_,buffer)|buffer),
            self.view.crypto.as_ref().map(|c| &c.stats_readback),
        ];
        if self.aborted_by_stop {
            r.wait(self.submission.take())
                .map_err(crate::failure::device)
                .with_context(|| self.failed_frame())?;
            self.flight_ownership.complete();
            self.flight_ownership.retire();
            self.pending = false;
            self.aborted_by_stop = false;
            self.canvas_paints.clear();
            self.simulation_checkpoint = None;
            return Ok(FrameReadback {
                credit: None,
                readback: None,
                exposure: None,
                uncovered_pixels: 0,
                camera: self.camera_data.clone(),
                crypto_stats: None,
                timing: FrameTiming {
                    cpu_prepare_ms: self.prep_ms,
                    cpu_submit_ms: self.cpu_ms,
                    cpu_finish_ms: self.finish_ms,
                    denoise_wait_ms: self.denoise_ms.wait_ms,
                    denoise_pack_ms: self.denoise_ms.pack_ms,
                    denoise_filter_ms: self.denoise_ms.filter_ms,
                    denoise_upload_ms: self.denoise_ms.upload_ms,
                    timing_source: "aborted",
                    gpu_ms: 0.,
                    gpu_elapsed_ms: 0.,
                    gpu_spans_ms: Default::default(),
                    nonfinite: None,
                    terminated_medium_paths: 0,
                    subsurface_walks: 0,
                    capped_subsurface_walks: 0,
                    discarded_medium_radiance: 0.,
                    dropped_path_samples: 0,
                    invalid_pixels: Default::default(),
                    dropped_light_samples: 0,
                    sample_count: self.rendered_sample_count(),
                    variants_pending: self.view.variants_pending(),
                    path_kernel: self.path_kernel,
                },
            });
        }
        let (tx, rx) = mpsc::channel();
        for buffer in diagnostics.iter().flatten().copied()
            .chain(self.canvas_paints.iter().map(|receipt| &receipt.readback))
            .chain(self.read_pixels.then_some(&self.ring.readback))
            .chain(std::iter::once(&self.query_readback))
            .chain(self.simulation_checkpoint.iter().flat_map(|c| c.buffers.iter()))
        {
            let tx = tx.clone();
            buffer.map_async(wgpu::MapMode::Read, .., move |result| { let _ = tx.send(result); });
        }
        drop(tx);
        // Recycle only this slot; later submissions remain in flight.
        r.wait(self.submission.take())
            .and_then(|_| rx.into_iter().try_for_each(|mapped| mapped.map_err(anyhow::Error::from)))
            .map_err(crate::failure::device)
            .with_context(|| self.failed_frame())?;
        self.flight_ownership.complete();
        let mut paint_error = None;
        for receipt in self.canvas_paints.drain(..) {
            if let Err(error) = receipt.collect() { paint_error.get_or_insert(error); }
        }
        let read = |buffer: &wgpu::Buffer| {
            let mapped = buffer.get_mapped_range(..);
            let pairs: Vec<[u32; 2]> = mapped.chunks(8).map(|pair| std::array::from_fn(|i|
                pair.get(4 * i..4 * i + 4).map_or(0, |word| u32::from_le_bytes(word.try_into().unwrap()))
            )).collect();
            drop(mapped);
            buffer.unmap();
            pairs
        };
        let nonfinite=self.nonfinite_readback.as_ref().filter(|_|self.profile).map(|buffer| {
            let pairs=read(buffer);
            let wide=|pair:[u32;2]|u64::from(pair[0])|(u64::from(pair[1])<<32);
            let counts=NonfiniteCounts {shade:wide(pairs[0]),resolve:wide(pairs[1])};
            if counts.shade!=0 || counts.resolve!=0 {
                crate::warnings::scoped_diagnostic("nonfinite_output", serde_json::json!({"shade":counts.shade,"resolve":counts.resolve}), format!("warning: non-finite scene-linear output evaluations: shade={}, resolve={}",counts.shade,counts.resolve));
            }
            counts
        });
        let (exposure, exposure_validity) = match self.exposure_report.read(u64::from(self.view.width) * u64::from(self.view.height)) {
            Ok(exposure) => (exposure, Ok(())),
            Err(error) => (None, Err(error)),
        };
        let environment_invalid=self.environment_diagnostics.as_ref().is_some_and(|v|read(&v.readback)[0][0]!=0);
        let placement_errors=self.compute.as_ref().map(|c|read(&c.error_readback)).and_then(|p|p.first().copied()).map_or(0,|p|p[0]);
        let probe_pages=if let Some((source,status))=&self.probe_feedback {
            debug_assert_eq!(status.size(),4,"accepted exposures transfer only probe status");
            let missing=bytemuck::from_bytes::<u32>(&status.get_mapped_range(..))!=&0;
            status.unmap();
            if missing {
                // Only rejected exposures transfer the dictionary. The retained
                // source belongs to this generation; requests are append-only.
                // Queue order drains all already submitted writers before copying,
                // including successor/capture requests needed by the replay union.
                let buffer=crate::gpu_memory::buffer(&r.device,&wgpu::BufferDescriptor {
                    label:Some("rejected probe requests"),size:source.size,
                    usage:wgpu::BufferUsages::COPY_DST|wgpu::BufferUsages::MAP_READ,mapped_at_creation:false,
                });
                let mut encoder=r.device.create_command_encoder(&Default::default());
                encoder.copy_buffer_to_buffer(&source.source,source.offset,&buffer,0,source.size);
                let submission=crate::command_finish::Segments::submit(&r.queue,encoder);
                let (tx,rx)=mpsc::channel();
                buffer.map_async(wgpu::MapMode::Read,..,move |result| {let _=tx.send(result);});
                r.wait(Some(submission)).map_err(|error| self.frame_device_error(error))?;
                rx.recv().map_err(|error| self.frame_device_error(error.into()))?
                    .map_err(|error| self.frame_device_error(error.into()))?;
                let mapped=buffer.get_mapped_range(..);
                crate::probes::Volume::collect_demand(self.probe_demand.as_ref().unwrap(),&mapped);
                drop(mapped);buffer.unmap();
                self.reservations.probe_pages.checked_add(1).context("probe generation exhausted")?
            } else {0}
        } else {0};
        let slots = self.slot_overflow.as_ref().map(read);
        let crypto_stats = self.view.crypto.as_ref().map(|crypto| {
            let mapped = crypto.stats_readback.get_mapped_range(..);
            let stats = crypto.parse_stats(&mapped);
            drop(mapped);
            crypto.stats_readback.unmap();
            stats
        });
        let shader_diagnostics = self.shader_error_readback.as_ref().map(read);
        if vork_slang::registry::LOOP_CENSUS_ENABLED != 0 {
            if let Some(words) = &shader_diagnostics {
                for site in vork_slang::registry::LOOP_SITES {
                    let pair = words[(vork_slang::registry::LOOP_CENSUS_BASE / 2 + site.site) as usize];
                    if pair[0] != 0 {
                        let _ = writeln!(std::io::stderr(), "loop-census\t{}\t{}\t{}\t{}\t{}", site.site, pair[0], i64::from(u32::MAX - 1) - i64::from(pair[1]), site.limit, site.name);
                    }
                }
            }
        }
        let exhausted = shader_diagnostics.as_ref().and_then(|pairs| pairs.get(1)).map_or(0, |pair| pair[0]);
        let Reservations { fragment_regions, visibility_pool, .. } =
            raster_slot_demand(slots.as_deref().unwrap_or_default().as_flattened());
        // The frame's completion evidence, decoded before any diagnostic is read as the scene's:
        // its GPU timestamps and its exposure count. A reservation replay does not consult it.
        let mapped = self.query_readback.get_mapped_range(..);
        let mut spans = timing::ExposureSpans::default();
        let mut gpu_begin = u64::MAX;
        let mut gpu_end = 0;
        let mut gpu_elapsed_ms = 0.;
        let period = r.queue.get_timestamp_period();
        let mut sample_gpu_ms = vec![0.; self.sample_spans.len()];
        let measured_spans = self.sample_segments.raster_feedback.as_mut()
            .map(|feedback| feedback.measured_spans(&self.queries)).unwrap_or_default();
        let timings = (|| -> Result<()> {
            for (sample, &mask) in self.sample_spans.iter().enumerate() {
                for name in timing::spans(mask) {
                    let offset = timing::resolve_offset(sample, timing::query(name)) as usize;
                    let mut begin = u64::from_le_bytes(mapped[offset..offset + 8].try_into().unwrap());
                    let mut end = u64::from_le_bytes(mapped[offset + 8..offset + 16].try_into().unwrap());
                    match measured_spans.get(&(sample, name)).copied() {
                        Some(None) => {
                            spans.record(name, mask, None);
                            continue;
                        }
                        Some(Some((Some(measured_begin), measured_end))) => {
                            begin = measured_begin;
                            end = measured_end;
                        }
                        Some(Some((None, measured_end))) if end != u64::MAX => end = end.max(measured_end),
                        _ => {}
                    }
                    spans.record(name, mask, timing::elapsed_ms(begin, end, period));
                }
            }
            let mut first = self.sample_window.map_or(0, |w| w.first);
            for (last, &ends) in self.group_ends.iter().enumerate().skip(first) {
                if !ends { continue; }
                let (begin, end, ms) = sample_group_times(&mapped, first, last, period)?;
                gpu_begin = gpu_begin.min(begin);
                gpu_end = gpu_end.max(end);
                let previous: f64 = self.sample_gpu_ms.get(first..=last).unwrap_or(&[]).iter().sum();
                for (index, cost) in sample_gpu_ms.iter_mut().enumerate().take(last + 1).skip(first) {
                    *cost = if previous.is_finite() && previous > 0. { ms * self.sample_gpu_ms[index] / previous }
                        else { ms / (last - first + 1) as f64 };
                }
                first = last + 1;
            }
            gpu_elapsed_ms = timing::elapsed_ms(gpu_begin, gpu_end, period)
                .context("invalid GPU exposure interval")?;
            Ok(())
        })();
        drop(mapped);
        let completion = timings.and(exposure_validity);
        // On error, release the frame's large readbacks too.
        let fail = |slot: &mut Self| {
            if slot.read_pixels { slot.ring.readback.unmap(); }
            slot.query_readback.unmap();
            slot.flight_ownership.retire();
            slot.pending = false;
            if let Some(checkpoint)=slot.simulation_checkpoint.take() {for buffer in checkpoint.buffers {buffer.unmap();}}
        };
        // A bounded kernel loop that reached its limit names itself in its own word,
        // whichever code won the shared one; it outranks capacity retries.
        let verdict = self.shader_diagnostic(r, shader_diagnostics.as_deref().unwrap_or_default().as_flattened());
        if let ShaderVerdict::Loop(site) = verdict {
            fail(self);
            self.complete(r, completion)?;
            return Err(LoopExhaustion::refusal(site));
        }
        let diagnostic_count = |word: u32| shader_diagnostics.as_ref().map_or(0, |words| {
            let [low, high] = words[(word / 2) as usize];
            u64::from(low) | (u64::from(high) << 32)
        });
        if vork_slang::registry::SURFACE_CENSUS_ENABLED != 0 && shader_diagnostics.is_some() {
            use vork_slang::registry::*;
            let row = serde_json::json!({
                "accepted": diagnostic_count(SURFACE_ACCEPTED_WORD),
                "prepared": diagnostic_count(SURFACE_PREPARED_WORD),
                "cutout": diagnostic_count(SURFACE_CUTOUT_WORD),
                "lit_resume": diagnostic_count(SURFACE_LIT_RESUME_WORD),
                "walk_exit": diagnostic_count(SURFACE_WALK_EXIT_WORD),
                "opaque_endpoint": diagnostic_count(SURFACE_ENDPOINT_WORD),
                "surface_queue_peak": diagnostic_count(SURFACE_QUEUE_PEAK_WORD),
            });
            let _ = writeln!(std::io::stderr(), "surface-census {row}");
        }
        let dropped_path_samples = shader_diagnostics.as_ref().map_or(0, |words| {
            let pair=words[(vork_slang::registry::DROPPED_PATH_SAMPLES_WORD/2) as usize];
            u64::from(pair[0]) | (u64::from(pair[1])<<32)
        });
        let mut invalid_pixels = std::collections::BTreeMap::<String, InvalidPixels>::new();
        let mut authored_normal_words = &[][..];
        if let Some(words) = &shader_diagnostics {
            let bytes: &[u8] = bytemuck::cast_slice(words);
            let mut offset = crate::materials::SHADER_DIAGNOSTICS_BYTES as usize;
            for view in self.views() {
                let size = (view.post.invalid_bitmap.end - view.post.invalid_bitmap.start) as usize;
                let bitmap = &bytes[offset..offset + size];
                if bitmap.iter().any(|&byte| byte != 0) {
                    invalid_pixels.entry(view.diagnostic_name.clone()).or_default().merge(bitmap, [view.width, view.height]);
                }
                offset += size;
            }
            authored_normal_words = &words.as_flattened()[offset / 4..bytes.len() / 4];
        }
        if let Some(error) = paint_error {
            fail(self);
            return Err(self.authored(r, completion, FrameRefused(error.to_string()).into()));
        }
        if environment_invalid {
            fail(self);
            self.complete(r, completion)?;
            return Err(environment_refusal());
        }
        if placement_errors!=0 {
            fail(self);
            return Err(self.authored(r, completion, placement_refusal(placement_errors)));
        }
        if let Some(stats) = crypto_stats {
            if stats.pool_exhausted {
                fail(self);
                self.complete(r, completion)?;
                return Err(FrameRefused(format!(
                    "cryptomatte unique-ID pool exhausted ({} nodes capacity) on frame {}; reduce scene overlapping complexity or resolution",
                    stats.pool_capacity, self.nominal_frame
                )).into());
            }
            if stats.truncated_pixels > 0 {
                let levels = self.view.crypto_levels;
                crate::warnings::dropped(
                    "cryptomatte_rank_truncation",
                    serde_json::json!({
                        "frame": self.nominal_frame,
                        "levels": levels,
                        "affected_pixels": stats.truncated_pixels,
                        "max_discarded_coverage": stats.max_discarded_coverage,
                    }),
                    format!(
                        "warning: cryptomatte rank truncation on frame {}: {} pixels exceeded render.cryptomatte_levels={} (max discarded coverage {:.4}); raise render.cryptomatte_levels (even integer up to 16)",
                        self.nominal_frame, stats.truncated_pixels, levels, stats.max_discarded_coverage
                    ),
                );
            }
        }
        // The shader reports its largest band's evaluations; the frame estimate
        // gives every full band of the most finely banded view that many.
        let (height, rows) = self.shading_band_share();
        let shading_evaluations = shader_diagnostics.as_ref().and_then(|p| p.get(1))
            .map_or(0, |pair| (u64::from(pair[1]) * height).div_ceil(rows));
        let growth = if let ShaderVerdict::Grow(growth) = verdict { growth } else { Reservations::default() };
        let demand = Reservations { sparse_volume_bytes:self.volume_generations.sparse_demand(), probe_pages, visibility_pool, fragment_regions, shading_evaluations, ..growth };
        if verdict.permits_replay() && demand != Reservations::default() {

            if self.profile {
                let _ = writeln!(std::io::stderr(), "frame reservation retry: visibility={visibility_pool}, fragment regions={fragment_regions:?}, evaluations={shading_evaluations}");
            }
            // Only frame storage was short: the simulation state is complete and
            // mapped. The redo finds the simulation at its target and stages no
            // checkpoint of its own, so publish this one now.
            let checkpoint = self.simulation_checkpoint.take();
            fail(self);
            // complete() checked the device; a later error surfaces at the next check.
            self.complete(r, completion)?;
            if let Some(checkpoint) = checkpoint {
                checkpoint.publish();
            }
            return Err(FrameRedo(demand).into());
        }
        let crossing_word = vork_slang::registry::TRANSPARENT_CROSSING_OBJECT_WORD as usize;
        if let Some(object) = shader_diagnostics.as_ref().and_then(|words|
            words.as_flattened()[crossing_word].checked_sub(1)) {
            self.transmission_nodes.report_crossing(object, self.nominal_frame);
        }
        let refl_continue_word = vork_slang::registry::REFLECTION_CONTINUATION_OBJECT_WORD as usize;
        if let Some(object) = shader_diagnostics.as_ref().and_then(|words|
            words.as_flattened()[refl_continue_word].checked_sub(1)) {
            self.transmission_nodes.report_reflection_continuation(object, self.nominal_frame);
        }
        if exhausted != 0 {
            self.transmission_nodes.report(exhausted - 1, self.nominal_frame);
        }
        if self.profile {
            let queries=diagnostic_count(vork_slang::registry::TRACE_RAYS_WORD);
            if queries!=0 {let _ = writeln!(std::io::stderr(), "trace rays: {queries}");}
        }
        let refusal = match verdict {
            ShaderVerdict::Failure(error) => Some(error),
            ShaderVerdict::Colour(colour) => Some(colour.refusal()),
            _ => None,
        };
        if let Some(error) = refusal {
            fail(self);
            self.complete(r, completion)?;
            return Err(error);
        }
        if let Err(error) = self.complete(r, completion) {
            fail(self);
            return Err(error);
        }
        self.authored_normal_warnings.report(authored_normal_words);
        self.query_readback.unmap();
        self.flight_ownership.retire();
        self.pending = false;
        self.sample_gpu_ms = sample_gpu_ms;
        let (history, gpu_spans_ms) = spans.finish();
        self.span_gpu_ms = history;
        let measured_ms = timing::top_level_ms(&gpu_spans_ms);
        let timing_source = if measured_ms.is_some() { "gpu_timestamp" } else { "gpu_elapsed" };
        let readback = if self.read_pixels {
            Some(std::sync::Arc::new(ReadbackLease {
                neutral_motion: self.propagation_motion,
                shutter_vector_zero: self.exposure_shutter.as_ref().is_some_and(|blur| blur.shutter > 0.),
                buffer: self.ring.readback.clone(),
                pixel_count: self.view.width as usize * self.view.height as usize,
                outputs: self.view.readback_outputs,
                has_catchers: self.view.has_catchers,
                aovs: self.view.aovs.clone(),
                aov_base: if self.view.float_output {self.view.post.planes.aov_base as usize} else {constants::PACKED_OUTPUT_PLANES as usize},
                noisy_base: self.view.post.planes.noisy_base.map(|b| b as usize),
                light_groups: self.view.light_groups.clone(),
                light_group_base: self.view.post.planes.light_group_base.map(|b| b as usize),
                crypto_types: self.view.crypto_types.clone(),
                crypto_levels: self.view.crypto_levels,
                crypto_base: self.view.post.planes.crypto_base.map(|b| b as usize),
                lighting_base: self.view.post.planes.lighting_base.map(|b| b as usize),
                variance_base: self.view.post.planes.variance_base.map(|b| b as usize),
                denoise_guides_base: self.view.post.planes.denoise_guides_base.map(|b| b as usize),
                lobe_colors_base: self.view.post.planes.lobe_colors_base.map(|b| b as usize),
                material_index_base: self.view.post.planes.material_index_base.map(|b| b as usize),
                sample_count_base: self.view.post.planes.sample_count_base.map(|b| b as usize),
                mist_base: self.view.post.planes.mist_base.map(|b| b as usize),
                ao_base: self.view.post.planes.ao_base.map(|b| b as usize),
                uv_base: self.view.post.planes.uv_base.map(|b| b as usize),
                world_normal_base: self.view.post.planes.world_normal_base.map(|b| b as usize),
                position_base: self.view.post.planes.position_base.map(|b| b as usize),
                extra_guides_base: self.view.post.planes.extra_guides_base.map(|b| b as usize),
                display_base: self.view.post.display_base.map(|b| b as usize),
            }))
        } else {
            None
        };
        self.gpu_check(r)?;
        // A rejected exposure must not persist partially evaluated compute state.
        if let Some(checkpoint) = self.simulation_checkpoint.take() { checkpoint.publish(); }
        #[cfg(feature = "frame-profile")]
        crate::frame_profile::detail("gpu", serde_json::json!({
            "passes_ms": gpu_spans_ms, "variants_pending": self.view.variants_pending(),
            "elapsed_ms": timing::elapsed_ms(gpu_begin, gpu_end, r.queue.get_timestamp_period())
        }));
        Ok(FrameReadback {
            credit: self
                .read_pixels
                .then(|| std::sync::Arc::new(self.ring.credit.acquire())),
            readback,
            exposure: exposure.map(|reduction| reduction.exposure),
            uncovered_pixels: exposure.map_or(0, |reduction| reduction.uncovered_pixels),
            crypto_stats,
            camera: self.camera_data.clone(),
            timing: FrameTiming {
                cpu_prepare_ms: self.prep_ms,
                cpu_submit_ms: self.cpu_ms,
                cpu_finish_ms: self.finish_ms,
                denoise_wait_ms: self.denoise_ms.wait_ms,
                denoise_pack_ms: self.denoise_ms.pack_ms,
                denoise_filter_ms: self.denoise_ms.filter_ms,
                denoise_upload_ms: self.denoise_ms.upload_ms,
                timing_source,
                gpu_ms: measured_ms.unwrap_or(gpu_elapsed_ms),
                gpu_elapsed_ms,
                gpu_spans_ms,
                nonfinite,
                terminated_medium_paths: shader_diagnostics.as_ref().map_or(0, |words| {
                    let pair=words[(vork_slang::registry::TERMINATED_MEDIUM_PATHS_WORD/2) as usize];
                    u64::from(pair[0]) | (u64::from(pair[1])<<32)
                }),
                subsurface_walks: diagnostic_count(vork_slang::registry::SUBSURFACE_WALKS_WORD),
                capped_subsurface_walks: diagnostic_count(vork_slang::registry::SUBSURFACE_CAPPED_WORD),
                discarded_medium_radiance: shader_diagnostics.as_ref().map_or(0., |words| {
                    let word=vork_slang::registry::DISCARDED_MEDIUM_RADIANCE_WORD as usize;
                    f64::from(f32::from_bits(words[word/2][word%2]))
                }),
                dropped_path_samples,
                invalid_pixels,
                dropped_light_samples: shader_diagnostics.as_ref().map_or(0, |words| {
                    let pair = words[(vork_slang::registry::DROPPED_LIGHT_SAMPLES_WORD / 2) as usize];
                    u64::from(pair[0]) | (u64::from(pair[1]) << 32)
                }),
                sample_count: self.rendered_sample_count(),
                // Only a submission promotes variants, so this is what the frame drew.
                variants_pending: self.view.variants_pending(),
                path_kernel: self.path_kernel,
            },
        })
    }

    /// Upload temporally filtered scene-linear HDR beauty and run compositor,
    /// resolve/display, exposure stats, video texture copy, and colour readback
    /// for a single sequence-denoised frame.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn deliver_sequence_frame(
        &mut self,
        s: &InstalledScene,
        r: &Renderer,
        frame_time: f32,
        frame_request: &vork_time::Request,
        mut uniform: crate::Uniform,
        accumulated_color: &[[f32; 4]],
        sample_count: usize,
        compositor_snapshot: Option<&crate::compositor::SequenceSnapshot>,
        write_color: bool,
        color_readback: ReadbackOutputs,
    ) -> Result<SequenceDelivery> {
        let mut denoise_ms = denoise::Timing::default();
        let mut segments = crate::command_finish::Segments::default();

        let color_flags = (u32::from(write_color) * constants::OUTPUT_GPU_COLOR)
            | (u32::from(color_readback.color || color_readback.color16) * constants::OUTPUT_COLOR_PLANE)
            | (u32::from(color_readback.color16) * vork_slang::registry::OUTPUT_COLOR_PLANE16)
            | (u32::from(color_readback.float.color) * constants::OUTPUT_FLOAT_COLOR)
            | (u32::from(s.render.compositor.is_empty() && !s.nested_world)
                * vork_slang::registry::OUTPUT_CLAMP_SPECTRAL_BEAUTY)
            | crate::compositor::channel_flags(s, &s.render.compositor);
        uniform.projection[3] = color_flags as f32;
        uniform.temporal[0] = sample_count.saturating_sub(1) as f32;
        uniform.temporal[1] = sample_count as f32;
        uniform.temporal[2] = sample_count as f32;

        // Refresh frame-time display and compositor inputs through ChangeTracker so
        // later render frames stay synchronized with GPU buffer contents.
        self.changes.sample += 1;
        let _ = s.display_program.prepare_frame_inputs(
            self.view.post.display_inputs.as_ref(),
            frame_time,
            &mut self.changes,
        );
        self.view.post.compositor_inputs.upload(s, frame_time, &mut self.changes)?;
        self.changes.upload(&self.view.uniform, 0, bytemuck::bytes_of(&uniform));
        for (dst, dst_offset, src_offset, size) in self.changes.uploads.drain(..) {
            let start = src_offset as usize;
            let end = start + size as usize;
            r.uploads.write_buffer(&dst, dst_offset, &self.changes.bytes[start..end]);
        }
        self.changes.bytes.clear();

        let mut encoder = r.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("sequence denoise post-pass"),
        });

        if s.footage.values().any(|i| i.final_compositor) {
            let mut nominal = s.animation.samples();
            s.animation.sample_request_into(frame_time, frame_request, &mut nominal)?;
            let mut image_changes = s.transients.submit.lock().unwrap();
            for image in s.footage.values().filter(|i| i.final_compositor) {
                let request = frame_request.exact()?;
                let clock = if image.canvas.is_some() {
                    image.canvas_instant(s, &nominal, &request)?
                } else {
                    let base = image.time.as_ref()
                        .map(|t| vork_time::exact::Germ::point(t.exact()))
                        .unwrap_or_else(|| request.clone());
                    Some(s.animation.image_time_exact(&nominal, &request, &image.name, base)?)
                };
                let key = image.sample_key(clock.as_ref(), s.render.fps)?;
                if image_changes.changed(values::ChangeKey::ImageClock(image.name.clone()), &key) {
                    image_changes.image_revision += 1;
                    let _ = image.encode(r, &mut encoder, clock.as_ref(), s.render.fps, None)?;
                }
            }
        }

        if let Some(stage) = &self.view.post.denoiser {
            stage.upload_denoised_output(r, accumulated_color, sample_count, &mut denoise_ms);
        }

        if let Some(targets) = &self.view.sequence_compositor {
            let snapshot = compositor_snapshot.context("sequence denoise compositor snapshot missing")?;
            snapshot.restore(&mut encoder, targets, s)?;
        }

        use crate::graph::Pass;
        let prev_color_enabled = self.view.color_enabled;
        self.view.color_enabled = true;
        let recording = self.view.recording();
        for step in &recording.steps {
            if matches!(step.pass, Pass::Compositor | Pass::Resolve) {
                crate::graph::encode_view(&mut encoder, &self.view, step, r, &mut segments)?;
            }
        }
        self.view.color_enabled = prev_color_enabled;

        if write_color {
            self.ring.encode_video(&mut encoder, &self.view.output);
        }
        let pixels = u64::from(self.view.width) * u64::from(self.view.height);
        let display = if write_color {
            Some(crate::display_stats::Display::Texture(&self.view.output))
        } else if color_readback.color || color_readback.color16 {
            Some(crate::display_stats::Display::Packed(&self.view.post.pixels, pixels))
        } else {
            None
        };
        if let Some(display) = display {
            self.exposure_report.encode(r, &mut encoder, display, None);
        }
        if color_readback.any() {
            self.ring.encode(&mut encoder, color_readback);
        }

        let submission = r.queue.submit([encoder.finish()]);
        let (tx, rx) = mpsc::channel();
        let mut mapped_count = 0usize;
        if let Some(buf) = self.exposure_report.pending() {
            let tx = tx.clone();
            buf.map_async(wgpu::MapMode::Read, .., move |res| { let _ = tx.send(res); });
            mapped_count += 1;
        }
        if color_readback.any() {
            let tx = tx.clone();
            self.ring.readback.map_async(wgpu::MapMode::Read, .., move |res| { let _ = tx.send(res); });
            mapped_count += 1;
        }
        drop(tx);
        if mapped_count > 0 {
            r.wait(Some(submission.clone()))?;
            for res in rx {
                res?;
            }
        } else {
            r.wait(Some(submission.clone()))?;
        }
        let reduction = self.exposure_report.read(pixels)?;
        let (mut rgba, mut rgba16, mut linear_rgba) = (Vec::new(), Vec::new(), None);
        if color_readback.any() {
            let mapped = self.ring.readback.get_mapped_range(..);
            let count = pixels as usize;
            if color_readback.color {
                rgba = mapped[..count * 4].to_vec();
            }
            if color_readback.color16 {
                let base = self.view.post.display_base.context("16-bit colour readback requires a display stage")? as usize;
                let word = |plane: usize, pixel: usize| {
                    let offset = (plane * count + pixel) * 4;
                    u32::from_le_bytes(mapped[offset..offset + 4].try_into().unwrap())
                };
                rgba16 = (0..count)
                    .map(|i| {
                        let (rg, ba) = (word(base, i), word(base + 1, i));
                        [rg as u16, (rg >> 16) as u16, ba as u16, (ba >> 16) as u16]
                    })
                    .collect();
            }
            if color_readback.float.color {
                let value = |plane: usize, pixel: usize| {
                    let offset = (plane * count + pixel) * 4;
                    f32::from_le_bytes(mapped[offset..offset + 4].try_into().unwrap())
                };
                linear_rgba = Some(
                    (0..count)
                        .map(|i| std::array::from_fn(|c| value(constants::FLOAT_COLOR_PLANE + c, i)))
                        .collect(),
                );
            }
            drop(mapped);
            self.ring.readback.unmap();
        }
        self.gpu_check(r)?;
        Ok(SequenceDelivery {
            submission,
            exposure: reduction.map(|red| red.exposure),
            uncovered_pixels: reduction.map_or(0, |red| red.uncovered_pixels),
            rgba,
            rgba16,
            linear_rgba,
            denoise_ms,
        })
    }
}

/// Colour and encoder outputs delivered by `FrameSlot::deliver_sequence_frame`.
pub(crate) struct SequenceDelivery {
    pub(crate) submission: wgpu::SubmissionIndex,
    pub(crate) exposure: Option<crate::Exposure>,
    pub(crate) uncovered_pixels: u64,
    pub(crate) rgba: Vec<u8>,
    pub(crate) rgba16: Vec<[u16; 4]>,
    pub(crate) linear_rgba: Option<Vec<[f32; 4]>>,
    pub(crate) denoise_ms: denoise::Timing,
}

/// Unknown samples stay alone; known adjacent costs share the GPU budget.
fn sample_group_ends(costs: &[f64], samples: usize) -> Vec<bool> {
    let mut ends = vec![false; samples];
    let mut total = 0.;
    for sample in 0..samples {
        let cost = costs.get(sample).copied().unwrap_or(0.);
        if !cost.is_finite() || cost <= 0. {
            if sample > 0 { ends[sample - 1] = true; }
            ends[sample] = true;
            total = 0.;
        } else {
            if total > 0. && total + cost > constants::SAMPLE_GROUP_GPU_MS {
                ends[sample - 1] = true;
                total = 0.;
            }
            total += cost;
        }
    }
    if let Some(last) = ends.last_mut() { *last = true; }
    ends
}

#[cfg(test)]
mod profiling_tests {
    use super::*;

    /// A frame with device evidence and a scene diagnostic is the device's; a scene
    /// diagnostic alone stays the scene's, ahead of an uncategorised downstream error.
    #[test]
    fn device_evidence_outranks_a_scene_diagnostic() {
        use crate::failure::{FailureKind, exit_code};
        let solver = || -> Result<()> { Err(crate::failure::scene(anyhow::anyhow!("frame publication invalidated by solver diverged"))) };
        let scene = || -> Result<u8> { Err(crate::failure::scene(anyhow::anyhow!("camera program returned a non-finite ray"))) };
        // A receipt the device would not map is device evidence too, whatever collection says.
        let receipt = || -> Result<()> { Err(wgpu::BufferAsyncError.into()) };
        assert_eq!(exit_code(&collected(receipt(), scene()).unwrap_err()), 4);
        assert_eq!(exit_code(&collected::<u8>(receipt(), Err(anyhow::anyhow!("downstream"))).unwrap_err()), 4);
        assert!(collected(receipt(), Ok(1)).unwrap_err().is::<wgpu::BufferAsyncError>());
        let lost = || -> Result<u8> { Err(anyhow::anyhow!("GPU device lost").context(FailureKind::Device)) };
        let unmapped = || -> Result<u8> { Err(anyhow::Error::from(wgpu::BufferAsyncError).context("frame 3")) };
        assert_eq!(exit_code(&collected(solver(), lost()).unwrap_err()), 4);
        assert_eq!(exit_code(&collected(solver(), unmapped()).unwrap_err()), 4);
        assert_eq!(exit_code(&collected(solver(), Ok(1)).unwrap_err()), 3);
        assert_eq!(exit_code(&collected::<u8>(solver(), Err(anyhow::anyhow!("downstream"))).unwrap_err()), 3);
        assert_eq!(exit_code(&collected(Ok(()), lost()).unwrap_err()), 4);
        assert_eq!(exit_code(&collected(Err(anyhow::anyhow!("receipt")), Ok(1)).unwrap_err()), 4);
        assert_eq!(collected(Ok(()), Ok(1)).unwrap(), 1);
    }
    #[test]
    fn reservation_replay_allows_only_provisional_colour_errors() {
        use vork_slang::registry::*;
        for code in [0, RADIANCE_NONFINITE, DISPLAY_NONFINITE] {
            assert!(shader_verdict(code, 0, 0, None, None, None, || 99, |code| code).permits_replay());
        }
        for code in [PATH_MEDIUM_WORK, PATH_MEDIUM_MAJORANT, PATH_MEDIUM_INVALID,
            PATH_MEDIUM_DISTANCE, PATH_MEDIUM_DIVERGENT, PATH_BOUNDARY_OVERFLOW,
            PATH_BOUNDARY_AMBIGUOUS, CAMERA_RAY_INVALID,
            PATH_PROPAGATION_ERROR, CAMERA_COVERAGE_INVALID, IMPLICIT_INVALID,
            GEOMETRY_NONFINITE, ENVIRONMENT_INVALID, 1] {
            assert!(!shader_verdict(code, 0, 0, None, None, None, || 99, |code| code).permits_replay(), "code {code}");
        }
    }


    #[test]
    fn gpu_budget_sizes_groups_from_sample_time() {
        assert_eq!(sample_group_ends(&[], 256), vec![true;256]);
        let unit = constants::SAMPLE_GROUP_GPU_MS / 5.;
        let uniform = sample_group_ends(&[unit;16],16);
        assert_eq!(uniform.iter().enumerate().filter_map(|(i,&end)|end.then_some(i)).collect::<Vec<_>>(),[4,9,14,15]);
        let mut costs = vec![unit / 10.;21];costs[0]=unit * 4.;
        let varied = sample_group_ends(&costs,21);
        assert_eq!(varied.iter().enumerate().filter_map(|(i,&end)|end.then_some(i)).collect::<Vec<_>>(),[10,20],
            "one expensive first sample must not size every later group");
        assert_eq!(sample_group_ends(&[constants::SAMPLE_GROUP_GPU_MS * 2.;3],3),[true;3]);
        assert_eq!(sample_group_ends(&[10.,0.,10.,10.],4),[true,true,false,true],
            "unknown samples cannot share a submission with measured work");
    }

    #[test]
    fn sample_group_times_validates_singleton_and_merged_group_endpoints() {
        let mut mapped = vec![0u8; (timing::resolve_stride() * 2) as usize];
        let write = |buf: &mut [u8], offset: u64, value: u64| {
            let start = offset as usize;
            buf[start..start + 8].copy_from_slice(&value.to_le_bytes());
        };
        for (first, last) in [(0, 0), (0, 1)] {
            mapped.fill(0);
            let (begin_offset, end_offset) = sample_group_offsets(first, last);
            if first == last {
                assert_eq!(end_offset, begin_offset + 8);
            } else {
                assert_eq!(end_offset, timing::group_end_offset(last));
            }
            write(&mut mapped, begin_offset, 100);
            write(&mut mapped, end_offset, 1_100);
            let (begin, end, ms) = sample_group_times(&mapped, first, last, 1.).unwrap();
            assert_eq!((begin, end), (100, 1_100));
            assert!((ms - 0.001).abs() < 1e-9);
            // Missing end endpoint must fail for both singleton and merged groups.
            write(&mut mapped, end_offset, 0);
            assert!(sample_group_times(&mapped, first, last, 1.).is_err(), "group {first}..={last} accepted missing end");
            // Missing begin endpoint must fail too.
            write(&mut mapped, begin_offset, 0);
            write(&mut mapped, end_offset, 1_100);
            assert!(sample_group_times(&mapped, first, last, 1.).is_err(), "group {first}..={last} accepted missing begin");
        }
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn nonfinite_atomic_counts_carry_past_u32() -> Result<()> {
        let renderer = crate::test_renderer()?;
        let code=r#"import output_diagnostics; import vork_constants;
            [[vk::binding(0,0)]] RWStructuredBuffer<uint> counters;
            [shader("compute")][numthreads(1,1,1)] void numerical_test() {
                check_nonfinite(counters,REG_NONFINITE_SHADE,float4(asfloat(0x7f800000u)));
                check_nonfinite(counters,REG_NONFINITE_RESOLVE,float4(asfloat(0x7fc00000u)));
            }"#;
        let pipeline=crate::medium::test_pipeline(&renderer,code,&Default::default(),&[
            crate::pipelines::buffer_entry(0,wgpu::ShaderStages::COMPUTE,wgpu::BufferBindingType::Storage {read_only:false}),
        ],(1,1,1))?;
        let counters=init(&renderer.device,"carry counters",bytemuck::cast_slice(&[1u32,u32::MAX,7,u32::MAX,11]),wgpu::BufferUsages::STORAGE|wgpu::BufferUsages::COPY_SRC);
        let bind=renderer.device.create_bind_group(&wgpu::BindGroupDescriptor {label:None,layout:&pipeline.get_bind_group_layout(0),entries:&[entry(0,counters.as_entire_binding())]});
        let readback=crate::gpu_memory::buffer(&renderer.device,&wgpu::BufferDescriptor {label:None,size:20,usage:wgpu::BufferUsages::COPY_DST|wgpu::BufferUsages::MAP_READ,mapped_at_creation:false});
        let mut encoder=renderer.device.create_command_encoder(&Default::default());
        {let mut pass=encoder.begin_compute_pass(&Default::default());pass.set_pipeline(&pipeline);pass.set_bind_group(0,&bind,&[]);pass.dispatch_workgroups(1,1,1);}
        encoder.copy_buffer_to_buffer(&counters,0,&readback,0,20);
        let submission=renderer.queue.submit([encoder.finish()]);
        let (tx,rx)=mpsc::channel();readback.map_async(wgpu::MapMode::Read,..,move|result|{let _=tx.send(result);});
        renderer.device.poll(wgpu::PollType::Wait {submission_index:Some(submission),timeout:None})?;rx.recv()??;
        let data=readback.get_mapped_range(..);
        assert_eq!(bytemuck::cast_slice::<u8,u32>(&data),[1,0,8,0,12],"Inf and NaN counts carry into the high word");
        drop(data);readback.unmap();Ok(())
    }

    #[test]
    fn interior_rows_widen_to_the_narrower_of_bound_and_arena() {
        // A filled 512-descriptor row, bound 2,000, and a largest arena that
        // holds 1,000 descriptors for one path: ask for what fits, not 2,000.
        assert_eq!(interior_widening(512, 2000.min(1000)), Some(1000));
        assert_eq!(interior_widening(4, 33), Some(16));
        assert_eq!(interior_widening(16, 33), Some(33));
        // At the ceiling a full row refuses.
        assert_eq!(interior_widening(1000, 1000), None);
        assert_eq!(interior_widening(33, 33), None);
        assert_eq!(interior_widening(u32::MAX - 1, u32::MAX), Some(u32::MAX));
    }
    #[test]
    fn spill_growth_quadruples_up_to_the_device_limit() {
        let (mib, limit) = (1u64 << 20, 1u64 << 30);
        assert_eq!(spill_growth(mib, limit), Some(4 * mib));
        assert_eq!(spill_growth(4 * mib, limit), Some(16 * mib));
        // The last step stops at the limit, and then growth ends.
        assert_eq!(spill_growth(limit / 2, limit), Some(limit));
        assert_eq!(spill_growth(limit - 4, limit), Some(limit));
        assert_eq!(spill_growth(limit, limit), None);
        assert_eq!(spill_growth(limit + 4, limit), None);
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn reclaimed_camera_recording_keeps_static_ray_history_and_pixels() -> Result<()> {
        let renderer = crate::test_renderer()?;
        let mut value = serde_json::json!({
            "version":2,
            "render":{"resolution":[32,32],"settings":{"integrator":"raster",
                "samples":1,"seed":11,"denoiser":null,"fast_gi":null,"shadow_method":"ray"}},
            "buffers":{"p":{"type":"vec3","data":[[-1,-1,-3],[1,-1,-3],[0,1,-3]]}},
            "geometry":{"triangle":{"attributes":{"POSITION":"p"}}},
            "nodes":[{"type":"camera"},{"type":"mesh","name":"moving","geometry":"triangle"},
                {"type":"light","shape":"sun","energy":3.141593}],
            "animation":[{"tracks":[{"path":["nodes","moving","translation"],
                "keys":[[0,[0,0,0]],[1,[0.1,0,0]],[2,[0,0,0]]]}]}]
        });
        // One moving object among many static objects leaves motion below the
        // rebuild threshold, exercising real native refits as well as rebuilds.
        for index in 0..12 {
            value["nodes"].as_array_mut().unwrap().push(serde_json::json!({
                "type":"mesh","name":format!("static-{index}"),"geometry":"triangle",
                "translation":[(index % 4) as f32 * 0.4 - 0.6,(index / 4) as f32 * 0.3 - 0.3,-0.5]
            }));
        }
        let scene = vork_scene::v2::from_test_value(value)?;
        let installed = renderer.install(scene, Path::new("."))?;
        assert!(installed.compute.is_none());
        assert!(installed.draws.iter().all(|draw| !draw.evaluated() && draw.implicit.is_none()));
        assert!(!installed.rays.as_ref().expect("ray scene").has_point_shapes());
        let mut resident = installed.create_frame_slot(&renderer, crate::ReadbackPrecision::Float)?;
        let mut reclaimed = FrameSlot::resume_ray_history(&installed, &renderer,
            crate::ReadbackPrecision::Float, Some(RayHistory::new(&installed, &renderer)?))?;
        for time in [0., 0.25, 0.25, 0.75, 1., 1.5, 2., 0.] {
            resident.submit(&installed, &renderer, time)?;
            let expected = resident.collect(&renderer)?.linear_rgba.expect("linear reference");
            reclaimed.submit(&installed, &renderer, time)?;
            let actual = reclaimed.collect(&renderer)?.linear_rgba.expect("linear candidate");
            assert_eq!(actual.iter().flatten().map(|v|v.to_bits()).collect::<Vec<_>>(),
                expected.iter().flatten().map(|v|v.to_bits()).collect::<Vec<_>>(), "time {time}");
            let counts = |rays: &crate::rt::FrameRays| (rays.builds, rays.rebuilds, rays.refits);
            let updates = counts(reclaimed.rays.as_ref().unwrap());
            assert_eq!(updates, counts(resident.rays.as_ref().unwrap()), "same rebuild/refit trajectory");
            let history = reclaimed.into_ray_history().expect("completed static ray history");
            reclaimed = FrameSlot::resume_ray_history(&installed, &renderer,
                crate::ReadbackPrecision::Float, Some(history))?;
            assert_eq!(counts(reclaimed.rays.as_ref().unwrap()), updates, "camera replacement reset ray state");
        }
        let rays = resident.rays.as_ref().unwrap();
        assert!(rays.rebuilds > 0 && rays.refits > 0, "must exercise native rebuilds and refits");
        renderer.errors.check()?;
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn instance_presence_changes_rebuild_the_tlas() -> Result<()> {
        // #6714: a shot cut flips one mesh among many static ones. Its few
        // changed object bytes stay under the motion budget, and an animated
        // instanced mover has already spent the exposure's full build on an
        // earlier shutter sample, so without a required build the cut sample
        // refits a tree built around the hidden placeholder point. Plain meshes
        // publish flags through host rows, instanced ones through shared poses.
        let renderer = crate::test_renderer()?;
        for instanced in [false, true] {
            let mut shot = serde_json::json!({"type":"mesh","name":"shot","geometry":"triangle","active":[1,2]});
            if instanced {
                shot["instances"] = serde_json::json!({"attributes":{"TRANSLATION":"offsets"}});
            }
            let mut value = serde_json::json!({
                "version":2,
                "render":{"resolution":[16,16],"fps":4,"duration":3,"motion_blur":{"shutter":0.8},
                    "settings":{"integrator":"raster","samples":4,"seed":11,"denoiser":null,"fast_gi":null,"shadow_method":"ray"}},
                "buffers":{"p":{"type":"vec3","data":[[-1,-1,-3],[1,-1,-3],[0,1,-3]]},
                    "offsets":{"type":"vec3","data":[[-0.5,0,0],[0,0,0],[0.5,0,0]]}},
                "geometry":{"triangle":{"attributes":{"POSITION":"p"}}},
                "nodes":[{"type":"camera"},shot,{"type":"light","shape":"sun","energy":3.141593},
                    {"type":"mesh","name":"mover","geometry":"triangle",
                     "instances":{"attributes":{"TRANSLATION":"offsets"}},
                     "animation":[{"tracks":[{"path":["translation"],"keys":[[0,[0,0,-1]],[3,[0.3,0,-1]]]}]}]}]
            });
            for index in 0..12 {
                value["nodes"].as_array_mut().unwrap().push(serde_json::json!({
                    "type":"mesh","name":format!("static-{index}"),"geometry":"triangle",
                    "translation":[(index % 4) as f32 * 0.4 - 0.6,(index / 4) as f32 * 0.3 - 0.3,-0.5]
                }));
            }
            let installed = renderer.install(vork_scene::v2::from_test_value(value)?, Path::new("."))?;
            let mut slot = installed.create_frame_slot(&renderer, crate::ReadbackPrecision::Float)?;
            assert!(slot.instance_poses.is_some(), "the mover publishes through shared poses");
            let mut rebuilds = Vec::new();
            // Exposures at 0.5 and 1.5 keep visibility; those at 1 and 2 cross the
            // window's edges between their shutter samples.
            for time in [0.5, 1., 1.5, 2.] {
                slot.submit(&installed, &renderer, time)?;
                slot.collect(&renderer)?;
                rebuilds.push(slot.rays.as_ref().unwrap().rebuilds);
            }
            let builds = |i: usize| rebuilds[i] - rebuilds[i - 1];
            assert_eq!(builds(2), 1, "a steady exposure builds once (instanced={instanced}): {rebuilds:?}");
            assert!(builds(1) > builds(2), "appearance must rebuild (instanced={instanced}): {rebuilds:?}");
            assert!(builds(3) > builds(2), "disappearance must rebuild (instanced={instanced}): {rebuilds:?}");
        }
        renderer.errors.check()?;
        Ok(())
    }

    fn check_authored_shader(code: u32, expected: &str, dependent: bool) -> Result<()> {
        let (r, installed) = publication_fixture()?;
        let mut producer = installed.create_frame_slot(&r, Default::default())?;
        let mut successor = installed.create_frame_slot(&r, Default::default())?;
        if dependent {
            for slot in [&mut producer, &mut successor] {
                slot.publication_checks = Some(installed.transients.publication_checks.clone());
            }
        }
        producer.submit(&installed, &r, 0.)?;
        write_shader_diagnostics(&r, &producer, &[code, 17])?;
        let error = if dependent {
            successor.submit(&installed, &r, 1.)?;
            successor.collect(&r)
        } else {
            producer.collect(&r)
        }.err().context("shader failure accepted")?;
        assert_eq!(crate::failure::kind(&error), Some(crate::failure::FailureKind::Scene), "{error:#}");
        assert_eq!(error.to_string(), expected);
        let poisoned = installed.transients.check_recording().unwrap_err();
        assert_eq!(crate::failure::kind(&poisoned), Some(crate::failure::FailureKind::Scene), "{poisoned:#}");
        let message = poisoned.to_string();
        assert!(message.contains("reinstall the scene") && message.contains(expected), "{poisoned:#}");
        Ok(())
    }

    const BAD_RAY: &str = "camera program returned a non-finite ray, zero direction or invalid t_min/t_max interval";

    #[test]
    #[ignore = "requires supported GPU and pinned Slang"]
    fn authored_shader_direct() -> Result<()> {
        check_authored_shader(vork_slang::registry::CAMERA_RAY_INVALID, BAD_RAY, false)
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang"]
    fn authored_shader_dependent() -> Result<()> {
        check_authored_shader(vork_slang::registry::CAMERA_RAY_INVALID, BAD_RAY, true)
    }

    const BAD_MEDIUM: &str = "medium program 17 returned invalid physical coefficients: absorption, scattering and emission must be finite and nonnegative with anisotropy strictly between -1 and 1 and diameter either zero or strictly between 5 and 50 micrometres; frame refused";

    #[test]
    #[ignore = "requires supported GPU and pinned Slang"]
    fn authored_shader_medium_direct() -> Result<()> {
        check_authored_shader(vork_slang::registry::PATH_MEDIUM_INVALID, BAD_MEDIUM, false)
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang"]
    fn authored_shader_medium_dependent() -> Result<()> {
        check_authored_shader(vork_slang::registry::PATH_MEDIUM_INVALID, BAD_MEDIUM, true)
    }

    fn check_duplicate_placement(successor_first: bool) -> Result<()> {
        let r = crate::test_renderer()?;
        let scene = vork_scene::v2::from_test_str(include_str!(
            "fixtures/duplicate-instance-placement.json"
        ))?;
        let installed = r.install(scene, Path::new("."))?;
        let mut producer = installed.create_frame_slot(&r, Default::default())?;
        producer.submit(&installed, &r, 0.)?;
        let require_placement = |error: anyhow::Error| {
            assert_eq!(crate::failure::exit_code(&error), 3, "{error:#}");
            assert!(error.to_string().contains("duplicate instance identities in the live prefix"), "{error:#}");
        };
        if successor_first {
            let mut successor = installed.create_frame_slot(&r, Default::default())?;
            successor.submit(&installed, &r, 1.)?;
            require_placement(successor.collect(&r).err().context("successor published after duplicate instances")?);
        }
        require_placement(producer.collect(&r).err().context("producer published duplicate instances")?);
        require_placement(producer.submit(&installed, &r, 1.).err().context("poisoned install accepted a submission")?);
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang"]
    fn duplicate_placement_producer_and_retry_are_scene_failures() -> Result<()> {
        check_duplicate_placement(false)
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang"]
    fn duplicate_placement_successor_first_is_a_scene_failure() -> Result<()> {
        check_duplicate_placement(true)
    }

    /// A frame's shader diagnostics are also a publication receipt in scenes
    /// with media, compute, displacement or captures. A spill arena overflow
    /// there must ask for the redo that grows the arena; it used to invalidate
    /// the install before collection could. Every other code still invalidates.
    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn spill_overflow_receipts_redo_instead_of_invalidating() -> Result<()> {
        let renderer = crate::test_renderer()?;
        let scene = vork_scene::v2::from_test_value(serde_json::json!({
            "version": 2, "render": {"resolution": [16, 16],
                "background": [0.2, 0.3, 0.4],
                "settings": {"integrator": "path", "samples": 1, "denoiser": null}},
            "nodes": [{"type": "camera"}]
        }))?;
        let installed = renderer.install(scene, Path::new("."))?;
        let mut frame = installed.create_frame_slot(&renderer, crate::ReadbackPrecision::Float)?;
        let collect_with = |frame: &mut FrameSlot, code: u32| -> Result<anyhow::Error> {
            frame.submit(&installed, &renderer, 0.)?;
            let buffer = renderer.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("shader diagnostic receipt"), size: 4,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            renderer.queue.write_buffer(&buffer, 0, &code.to_le_bytes());
            let submission = crate::command_finish::Segments::flush(&renderer.queue);
            let checks: crate::graph::PublicationChecks = Default::default();
            frame.publication_sequence = Some(checks.lock().unwrap().push((submission, vec![(crate::graph::PublicationDiagnostic::Shader { height: 1, band_rows: 1 }, buffer)])));
            frame.publication_checks = Some(checks);
            frame.collect(&renderer).err().context("a nonzero shader receipt was accepted")
        };
        // Deliver probe page demand with the slot's own spill receipt.
        let mut mixed = installed.create_frame_slot(&renderer, crate::ReadbackPrecision::Float)?;
        mixed.submit(&installed, &renderer, 0.)?;
        let readback = |size| renderer.device.create_buffer(&wgpu::BufferDescriptor {
            label: None, size, usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let diagnostic = readback(mixed.shader_error_readback.as_ref().context("fixture needs slot diagnostics")?.size());
        renderer.queue.write_buffer(&diagnostic, 0, &constants::PATH_BOUNDARY_OVERFLOW.to_le_bytes());
        mixed.shader_error_readback = Some(diagnostic);
        let status = readback(4);
        renderer.queue.write_buffer(&status, 0, &1u32.to_le_bytes());
        let size = std::mem::size_of::<crate::probes::Grid>() as u64;
        let source = renderer.device.create_buffer(&wgpu::BufferDescriptor {
            label: None, size, usage: wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false,
        });
        mixed.probe_feedback = Some((crate::probes::Feedback {source, offset:0, size, status_offset:0}, status));
        mixed.probe_demand = Some(Default::default());
        mixed.submission = Some(crate::command_finish::Segments::flush(&renderer.queue));
        let error = mixed.collect(&renderer).err().context("combined receipt was accepted")?;
        let redo = error.downcast::<FrameRedo>()?.0;
        assert!(redo.dielectric_spill > 0);
        assert_eq!(redo.probe_pages, mixed.reservations.probe_pages + 1);
        drop(mixed);
        let error = collect_with(&mut frame, constants::PATH_BOUNDARY_OVERFLOW)?;
        let redo = error.downcast_ref::<FrameRedo>().with_context(|| format!("overflow receipt must redo: {error:#}"))?;
        assert!(redo.0.dielectric_spill > 0);
        assert!(frame.publication_error.get().is_none(), "a reservation retry invalidated the install");
        let error = collect_with(&mut frame, vork_slang::registry::CAMERA_RAY_INVALID)?;
        assert!(!error.is::<FrameRedo>(), "{error:#}");
        assert!(frame.publication_error.get().is_some());
        Ok(())
    }

    #[test]
    #[ignore = "requires Metal and pinned Slang"]
    fn metal_single_band_shade_uses_both_evaluation_timestamps() -> Result<()> {
        let renderer = crate::test_renderer()?;
        assert_eq!(renderer.adapter_info.backend, wgpu::Backend::Metal);
        let mut doc: serde_json::Value = serde_json::from_str(include_str!(
            "../tests/fixtures/closed-glass-slab.json"
        ))?;
        doc["render"]["resolution"] = serde_json::json!([32, 32]);
        doc["render"]["settings"] = serde_json::json!({"integrator":"raster","samples":1,"fast_gi":null});
        doc["materials"]["glass"]["inputs"]["transmission_weight"] = 0.into();
        doc["render"]["aovs"] = serde_json::json!([{"name":"unwritten","type":"value"}]);
        let root = Path::new(".");
        let installed = renderer.install(crate::test_scene(doc, root)?, root)?;
        let mut frame = installed.create_frame_slot(&renderer, crate::ReadbackPrecision::Float)?;
        frame.profile = true;
        frame.submit(&installed, &renderer, 0.)?;
        renderer.wait(frame.submission.clone())?;
        let spans = frame.sample_segments.raster_feedback.as_mut().context("missing camera timings")?
            .measured_spans(&frame.queries);
        assert!(matches!(spans.get(&(0, "shade")), Some(Some((Some(begin), end))) if end > begin),
            "single-band shade needs the first and last material dispatch timestamps");
        frame.collect(&renderer)?;
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn collection_submits_only_the_post_map_loss_probe() -> Result<()> {
        let renderer = crate::test_renderer()?;
        let scene = vork_scene::v2::from_test_value(serde_json::json!({
            "version": 2, "render": {"resolution": [16, 16],
                "background": [0.2, 0.3, 0.4],
                "settings": {"integrator": "path", "samples": 1, "denoiser": null}},
            "nodes": [{"type": "camera"}]
        }))?;
        let installed = renderer.install(scene, Path::new("."))?;
        let mut frame = installed.create_frame_slot(&renderer, crate::ReadbackPrecision::Float)?;
        // Multiple producers and receipts exercise the publication path as well
        // as ordinary collection, with and without CPU pixel readback.
        for receipts in [0, 1, 4] {
            if receipts == 4 { frame.submit_gpu(&installed, &renderer, 0.)?; }
            else { frame.submit(&installed, &renderer, 0.)?; }
            let original_request = frame.nominal_request.clone();
            let error = frame.submit_gpu(&installed, &renderer, 1.).unwrap_err();
            assert!(error.to_string().contains("collect this frame slot"));
            assert_eq!(frame.nominal_request, original_request);
            assert_eq!(frame.nominal_frame, 0);
            let checks: crate::graph::PublicationChecks = Default::default();
            for _ in 0..receipts {
                let mut buffers = Vec::new();
                for _ in 0..3 {
                    let buffer = renderer.device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("publication count receipt"), size: 4,
                        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                        mapped_at_creation: false,
                    });
                    renderer.queue.write_buffer(&buffer, 0, &0u32.to_le_bytes());
                    buffers.push((crate::graph::PublicationDiagnostic::Placement, buffer));
                }
                let submission = crate::command_finish::Segments::flush(&renderer.queue);
                frame.publication_sequence = Some(checks.lock().unwrap().push((submission, buffers)));
            }
            frame.publication_checks = Some(checks);
            let before = crate::command_finish::submission_count();
            let heartbeats = crate::gpu_memory::wait_heartbeat_count();
            frame.collect(&renderer)?;
            // A wait that outlasts a loss-probe window submits one empty
            // heartbeat per window; their number follows host and GPU latency.
            // Everything else collection submits is the single post-map probe.
            let heartbeats = crate::gpu_memory::wait_heartbeat_count() - heartbeats;
            assert_eq!(crate::command_finish::submission_count() - before - heartbeats, 1,
                "collection must submit one loss probe regardless of receipt count ({heartbeats} wait heartbeats excluded)");
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang"]
    fn dependent_collector_observes_receipt_map_failure_before_first_readback() -> Result<()> {
        let renderer = crate::test_renderer()?;
        let scene = vork_scene::v2::from_test_value(serde_json::json!({
            "version": 2, "render": {"resolution": [16, 16], "settings": {"samples": 1}},
            "nodes": [{"type":"camera"}]
        }))?;
        let installed = renderer.install(scene, Path::new("."))?;
        let checks = installed.transients.publication_checks.clone();
        let mut first = installed.create_frame_slot(&renderer, Default::default())?;
        let mut second = installed.create_frame_slot(&renderer, Default::default())?;
        first.submit(&installed, &renderer, 0.)?;
        second.submit(&installed, &renderer, 1. / 24.)?;
        first.publication_checks = Some(checks.clone());
        second.publication_checks = Some(checks.clone());
        let buffer = || renderer.device.create_buffer(&wgpu::BufferDescriptor {
            label: None, size: 4, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let failed = buffer();
        let sibling = buffer();
        let submission = crate::command_finish::Segments::flush(&renderer.queue);
        first.publication_sequence = Some(checks.lock().unwrap().push((submission, vec![
            (crate::graph::PublicationDiagnostic::Shader { height: 1, band_rows: 1 }, failed.clone()),
            (crate::graph::PublicationDiagnostic::Shader { height: 1, band_rows: 1 }, sibling.clone()),
        ])));
        let error = first.check_publication_maps(&renderer, CollectionPurpose::Deliver, |buffer| {
            if buffer != failed { return MappedReceipt::request(buffer); }
            let (tx, rx) = mpsc::channel();
            tx.send(Err(wgpu::BufferAsyncError)).unwrap();
            rx
        }).unwrap_err();
        assert!(error.is::<wgpu::BufferAsyncError>());
        // Hold the first slot here, before its own readback can publish the error.
        let dependent = second.collect(&renderer).err().context("dependent frame was delivered")?;
        assert!(format!("{dependent:#}").contains(&error.to_string()), "{dependent:#}");
        let remapped = MappedReceipt::request(sibling);
        renderer.wait(None)?;
        drop(remapped.recv()??);
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang"]
    fn geometry_receipt_after_frame_fence_is_left_for_its_successor() -> Result<()> {
        let renderer = crate::test_renderer()?;
        let scene = vork_scene::v2::from_test_value(serde_json::json!({
            "version": 2, "render": {"resolution": [16, 16], "settings": {"samples": 1}},
            "nodes": [{"type":"camera"}]
        }))?;
        let installed = renderer.install(scene, Path::new("."))?;
        let checks = installed.transients.publication_checks.clone();
        let mut first = installed.create_frame_slot(&renderer, Default::default())?;
        let mut second = installed.create_frame_slot(&renderer, Default::default())?;
        first.publication_checks = Some(checks.clone());
        second.publication_checks = Some(checks.clone());
        first.submit(&installed, &renderer, 0.)?;
        let buffer = renderer.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("invalid geometry receipt"), size: 4,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        renderer.queue.write_buffer(&buffer, 0, &1u32.to_le_bytes());
        let submission = crate::command_finish::Segments::flush(&renderer.queue);
        checks.lock().unwrap().push((submission, vec![(crate::graph::PublicationDiagnostic::ComputedGeometry, buffer)]));
        second.submit(&installed, &renderer, 1. / 24.)?;
        first.collect(&renderer)?;
        // The successor's own slot requests a larger spill reservation at
        // the same time as its queued geometry receipt reports a fatal code.
        let diagnostic = renderer.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("own spill reservation"),
            size: second.shader_error_readback.as_ref().context("fixture needs slot diagnostics")?.size(),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        renderer.queue.write_buffer(&diagnostic, 0, &constants::PATH_BOUNDARY_OVERFLOW.to_le_bytes());
        second.submission = Some(crate::command_finish::Segments::flush(&renderer.queue));
        second.shader_error_readback = Some(diagnostic);
        assert!(second.spill_growth(&renderer).is_some(), "fixture needs a growable spill reservation");
        let failure = second.collect(&renderer).err().context("invalid successor accepted")?;
        assert!(!failure.is::<FrameRedo>());
        assert!(format!("{failure:#}").contains(computed_geometry::Bounds::validation_message(computed_geometry::Bounds::OVER_CAPACITY)));
        assert!(installed.transients.check_recording().is_err(), "draining a fatal receipt must invalidate the install");
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang"]
    fn dependent_collector_observes_drained_producer_redo() -> Result<()> {
        let renderer = crate::test_renderer()?;
        let scene = vork_scene::v2::from_test_value(serde_json::json!({
            "version": 2, "render": {"resolution": [16, 16], "settings": {"integrator": "path", "samples": 1, "denoiser": null}},
            "nodes": [{"type":"camera"}]
        }))?;
        let installed = renderer.install(scene, Path::new("."))?;
        let checks = installed.transients.publication_checks.clone();
        let mut producer = installed.create_frame_slot(&renderer, Default::default())?;
        let mut dependent = installed.create_frame_slot(&renderer, Default::default())?;
        producer.publication_checks = Some(checks.clone());
        dependent.publication_checks = Some(checks.clone());
        let receipt = |words: &[u32]| {
            let bytes = bytemuck::cast_slice(words);
            let buffer = renderer.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("producer reservation receipt"), size: bytes.len() as u64,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            renderer.queue.write_buffer(&buffer, 0, bytes);
            buffer
        };
        let mut slots = [0; 1 + crate::passes::decoupled::FRAGMENT_NODES];
        slots[..2].copy_from_slice(&[41, 17]);
        let raster = receipt(&slots);
        let shader = receipt(&[constants::PATH_BOUNDARY_OVERFLOW, 0, 0, 19]);
        let submission = crate::command_finish::Segments::flush(&renderer.queue);
        use crate::graph::PublicationDiagnostic as Diagnostic;
        checks.lock().unwrap().push((submission, vec![
            (Diagnostic::RasterSlots, raster), (Diagnostic::Shader { height: 3, band_rows: 2 }, shader),
        ]));
        producer.submit(&installed, &renderer, 0.)?;
        dependent.submit(&installed, &renderer, 1. / 24.)?;
        let redo = producer.collect(&renderer).err().context("producer image was delivered")?.downcast::<FrameRedo>()?;
        let blocked = dependent.collect(&renderer).err().context("dependent image was delivered")?.downcast::<FrameRedo>()?;
        assert!(redo.0.dielectric_spill > 0);
        assert_eq!(redo.0.visibility_pool, 41);
        assert_eq!(redo.0.fragment_regions[0], 17);
        assert_eq!(redo.0.shading_evaluations, 29);
        assert_eq!(blocked.0, redo.0);
        Ok(())
    }

    fn publication_fixture() -> Result<(Renderer, crate::InstalledScene)> {
        let renderer = crate::test_renderer()?;
        let scene = vork_scene::v2::from_test_value(serde_json::json!({
            "version": 2, "render": {"resolution": [16, 16], "settings": {"integrator": "path", "samples": 1, "denoiser": null}},
            "nodes": [{"type":"camera"}]
        }))?;
        let installed = renderer.install(scene, Path::new("."))?;
        Ok((renderer, installed))
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang"]
    fn stopped_frame_without_publication_keeps_install_usable() -> Result<()> {
        let (r, installed) = publication_fixture()?;
        let mut slot = installed.create_frame_slot(&r, Default::default())?;
        slot.publication_checks = Some(installed.transients.publication_checks.clone());
        for time in [0., 1.] {
            slot.stop_still = Some(std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true)));
            slot.submit(&installed, &r, time)?;
            assert!(slot.aborted_by_stop);
            assert!(slot.publication_sequence().is_none());
            assert!(slot.collect_readback(&r)?.readback.is_none());

            slot.stop_still = None;
            slot.submit(&installed, &r, time)?;
            assert!(slot.publication_sequence().is_some());
            assert!(slot.collect_readback(&r)?.readback.is_some());
        }
        Ok(())
    }

    fn write_shader_diagnostics(r: &Renderer, slot: &FrameSlot, words: &[u32]) -> Result<()> {
        r.queue.write_buffer(slot.shader_error_readback.as_ref().unwrap(), 0, bytemuck::cast_slice(words));
        // The frame and publication fences predate these test writes. Complete
        // the injection before collection maps any of the diagnostic buffers.
        r.wait(Some(crate::command_finish::Segments::flush(&r.queue)))
    }

    #[test]
    #[ignore = "requires Vulkan"]
    fn publication213_dependent_colour_inherits_redo() -> Result<()> {
        let (r, installed) = publication_fixture()?;
        let mut a = installed.create_frame_slot(&r, Default::default())?;
        let mut b = installed.create_frame_slot(&r, Default::default())?;
        for slot in [&mut a, &mut b] {
            slot.publication_checks = Some(installed.transients.publication_checks.clone());
        }
        a.submit(&installed, &r, 0.)?;
        write_shader_diagnostics(&r, &a, &[constants::PATH_BOUNDARY_OVERFLOW])?;
        a.collect(&r).err().context("producer accepted")?.downcast::<FrameRedo>()?;
        b.submit(&installed, &r, 1.)?;
        write_shader_diagnostics(&r, &b, &[vork_slang::registry::DISPLAY_NONFINITE])?;
        b.collect(&r).err().context("dependent accepted")?.downcast::<FrameRedo>()?;
        installed.transients.check_recording()
    }

    #[test]
    #[ignore = "requires Vulkan"]
    fn publication213_cached_delivery_leaves_later_redo() -> Result<()> {
        let (r, installed) = publication_fixture()?;
        let mut prior = installed.create_frame_slot(&r, Default::default())?;
        prior.submit(&installed, &r, 0.)?;
        prior.collect_for_redo(&r, true)?;
        let mut cache = installed.create_frame_slot(&r, Default::default())?;
        cache.completed = prior.completed.take();
        let mut later = installed.create_frame_slot(&r, Default::default())?;
        for slot in [&mut cache, &mut later] {
            slot.publication_checks = Some(installed.transients.publication_checks.clone());
        }
        cache.submit(&installed, &r, 0.)?;
        later.submit(&installed, &r, 1.)?;
        write_shader_diagnostics(&r, &later, &[constants::PATH_BOUNDARY_OVERFLOW])?;
        cache.collect(&r)?;
        later.collect(&r).err().context("later frame accepted")?.downcast::<FrameRedo>()?;
        Ok(())
    }

    #[test]
    #[ignore = "requires Vulkan"]
    fn publication213_probe_only_redo() -> Result<()> {
        let (r, installed) = publication_fixture()?;
        let mut slot = installed.create_frame_slot(&r, Default::default())?;
        let size = std::mem::size_of::<crate::probes::Grid>() as u64;
        let buffer = |size, usage| r.device.create_buffer(&wgpu::BufferDescriptor {
            label: None, size, usage, mapped_at_creation: false,
        });
        let source = buffer(size, wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST);
        let status = buffer(4, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
        slot.probe_feedback = Some((crate::probes::Feedback { source, offset: 0, size, status_offset: 0 }, status.clone()));
        slot.probe_demand = Some(Default::default());
        slot.publication_checks = Some(installed.transients.publication_checks.clone());
        slot.submit(&installed, &r, 0.)?;
        r.queue.write_buffer(&status, 0, &1u32.to_le_bytes());
        write_shader_diagnostics(&r, &slot, &[vork_slang::registry::RADIANCE_NONFINITE])?;
        let redo = slot.collect(&r).err().context("probe miss accepted")?.downcast::<FrameRedo>()?;
        assert_eq!(redo.0.probe_pages, slot.reservations.probe_pages + 1);
        installed.transients.check_recording()
    }

    #[test]
    #[ignore = "requires Vulkan"]
    fn publication213_priority() -> Result<()> {
        let (r, installed) = publication_fixture()?;
        for (code, retry) in [(vork_slang::registry::CAMERA_RAY_INVALID, false), (vork_slang::registry::DISPLAY_NONFINITE, true)] {
            let mut slot = installed.create_frame_slot(&r, Default::default())?;
            slot.submit(&installed, &r, 0.)?;
            write_shader_diagnostics(&r, &slot, &[code])?;
            let own = slot.collect_readback_inner(&r);
            assert!(own.is_err());
            let verdict = collected(Err(FrameRedo(Reservations::default()).into()), own);
            assert_eq!(verdict.err().unwrap().is::<FrameRedo>(), retry);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang"]
    fn successor_validates_refused_producer_timestamps() -> Result<()> {
        let renderer = crate::test_renderer()?;
        let scene = vork_scene::v2::from_test_value(serde_json::json!({
            "version": 2, "render": {"resolution": [16, 16], "settings": {"samples": 1}},
            "nodes": [{"type":"camera"}]
        }))?;
        let installed = renderer.install(scene, Path::new("."))?;
        let checks = installed.transients.publication_checks.clone();
        let mut producer = installed.create_frame_slot(&renderer, Default::default())?;
        let mut successor = installed.create_frame_slot(&renderer, Default::default())?;
        producer.publication_checks = Some(checks.clone());
        successor.publication_checks = Some(checks.clone());
        let diagnostic = renderer.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("producer loop refusal"), size: crate::materials::SHADER_DIAGNOSTICS_BYTES,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false,
        });
        renderer.queue.write_buffer(&diagnostic, u64::from(vork_slang::registry::LOOP_SITE_WORD) * 4,
            &vork_slang::registry::LOOP_SITE_GI_CANDIDATES.to_le_bytes());
        let submission = crate::command_finish::Segments::flush(&renderer.queue);
        checks.lock().unwrap().push((submission, vec![(crate::graph::PublicationDiagnostic::Shader { height: 1, band_rows: 1 }, diagnostic)]));
        producer.submit(&installed, &renderer, 0.)?;
        let mut encoder = renderer.device.create_command_encoder(&Default::default());
        encoder.clear_buffer(&producer.query_readback, 0, None);
        crate::command_finish::Segments::submit(&renderer.queue, encoder);
        successor.submit(&installed, &renderer, 1. / 24.)?;
        let error = successor.collect(&renderer).err().context("incomplete producer was accepted")?;
        assert_eq!(crate::failure::exit_code(&error), 4, "{error:#}");
        assert!(format!("{error:#}").contains("GPU sample group"), "{error:#}");
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang"]
    fn dependent_collector_waits_for_producer_timestamp_validation() -> Result<()> {
        let renderer = crate::test_renderer()?;
        let scene = vork_scene::v2::from_test_value(serde_json::json!({
            "version": 2, "render": {"resolution": [16, 16], "settings": {"samples": 1}},
            "nodes": [{"type":"camera"}]
        }))?;
        let installed = renderer.install(scene, Path::new("."))?;
        let checks = installed.transients.publication_checks.clone();
        let mut producer = installed.create_frame_slot(&renderer, Default::default())?;
        let mut dependent = installed.create_frame_slot(&renderer, Default::default())?;
        producer.publication_checks = Some(checks.clone());
        dependent.publication_checks = Some(checks.clone());
        producer.submit(&installed, &renderer, 0.)?;
        let mut encoder = renderer.device.create_command_encoder(&Default::default());
        encoder.clear_buffer(&producer.query_readback, 0, None);
        crate::command_finish::Segments::submit(&renderer.queue, encoder);
        dependent.submit(&installed, &renderer, 1. / 24.)?;

        std::thread::scope(|scope| -> Result<()> {
            let (drained, wait_drained) = mpsc::channel();
            let (resume, wait_resume) = mpsc::channel();
            let timestamps = producer.query_readback.clone();
            let renderer = &renderer;
            let validation = scope.spawn(move || producer.check_publication_maps(renderer, CollectionPurpose::Deliver, |buffer| {
                if buffer == timestamps {
                    drained.send(()).unwrap();
                    wait_resume.recv().unwrap();
                }
                MappedReceipt::request(buffer)
            }));
            wait_drained.recv()?;
            // At this exact point the producer's receipt has been removed and
            // its timestamp map has not started. The dependent uses this lock.
            assert!(matches!(checks.try_lock(), Err(std::sync::TryLockError::WouldBlock)));
            let (collecting, started) = mpsc::channel();
            let collection = scope.spawn(move || {
                collecting.send(()).unwrap();
                dependent.collect(renderer).err()
            });
            started.recv()?;
            resume.send(())?;
            let error = validation.join().unwrap().unwrap_err();
            assert!(format!("{error:#}").contains("GPU sample group"), "{error:#}");
            let error = collection.join().unwrap().context("dependent image was delivered")?;
            assert!(format!("{error:#}").contains("GPU sample group"), "{error:#}");
            Ok(())
        })
    }

    /// wgpu panicked ("Error in Device::poll: Parent device is lost") when a GPU
    /// timeout or fault lost the device mid-frame (Metal watchdog, NVIDIA Xid 109).
    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn lost_device_fails_the_frame_with_its_work_instead_of_panicking() -> Result<()> {
        let renderer = crate::test_renderer()?;
        let mut input: serde_json::Value = vork_scene::v2::with_test_settings(include_str!("../tests/fixtures/analytic.json"), include_str!("../tests/presets/analytic-7fefd52a.json"))?;
        input["programs"] = serde_json::json!({"grey":{"source":"struct Inputs {}; Closure surface(ShadingContext ctx,Inputs inputs) { Closure c={}; return c; }"}});
        input["materials"] = serde_json::json!({"grey":{"program":"grey"}});
        input["nodes"][1]["materials"] = serde_json::json!(["grey"]);
        let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
        let installed = renderer.install(vork_scene::v2::from_test_value(input)?, &base)?;
        let mut frame = installed.create_frame_slot(&renderer, crate::ReadbackPrecision::Float)?;
        frame.submit(&installed, &renderer, 0.25)?;
        renderer.device.destroy();
        let error = format!("{:#}", frame.collect(&renderer).err().context("a lost device completed the frame")?);
        assert!(error.contains("GPU failed at or before the frame at 0.25s") && error.contains("passes ") && error.contains("scene programs grey")
            && error.contains("lost"), "{error}");
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn validation_failure_names_frame_without_shader_fault_hint() -> Result<()> {
        let renderer = crate::test_renderer()?;
        let input = vork_scene::v2::with_test_settings(include_str!("../tests/fixtures/analytic.json"), include_str!("../tests/presets/analytic-7fefd52a.json"))?;
        let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
        let installed = renderer.install(vork_scene::v2::from_test_value(input)?, &base)?;
        let frame = installed.create_frame_slot(&renderer, crate::ReadbackPrecision::Float)?;
        // An invalid host-side clear is rejected before any shader executes.
        let buffer = init(&renderer.device, "validation test source", &[0; 4], wgpu::BufferUsages::COPY_SRC);
        let mut encoder = renderer.device.create_command_encoder(&Default::default());
        encoder.clear_buffer(&buffer, 0, None); // requires COPY_DST
        let _ = encoder.finish();
        let error = format!("{:#}", frame.gpu_check(&renderer).err().context("invalid buffer usage was accepted")?);
        assert!(error.contains("validation error") && error.contains("passes "), "{error}");
        assert!(!error.contains("loops for seconds") && !error.contains("driver reset"), "{error}");
        Ok(())
    }

    /// A device loss or poll/map failure surfacing during submit_exposure or
    /// publication wait must name the frame's work without double-wrapping or
    /// mislabeling unrelated device-limit / scene errors.
    #[test]
    fn frame_failure_context_wraps_device_loss_once_and_preserves_other_errors() {
        let context = FailedFrame("GPU failed at or before the frame at 0s; frames run passes [forward]; scene programs spin; frame discarded".into());
        let lost = crate::failure::device(anyhow::anyhow!("GPU device lost: Metal timeout").context(crate::failure::GpuLost));
        let wrapped = attach_frame_failure(lost, || context.clone());
        let text = format!("{wrapped:#}");
        assert!(wrapped.is::<crate::failure::GpuLost>(), "{text}");
        assert_eq!(crate::failure::kind(&wrapped), Some(crate::failure::FailureKind::Device));
        assert!(text.contains("GPU failed at or before the frame at 0s") && text.contains("scene programs spin") && text.contains("device lost"), "{text}");

        let wrapped_again = attach_frame_failure(wrapped, || context.clone());
        assert_eq!(format!("{wrapped_again:#}").matches("GPU failed at or before the frame").count(), 1);

        let limit = anyhow::Error::new(vork_encode::DeviceLimit("exceeds limit".into()));
        let untouched = attach_frame_failure(limit, || context.clone());
        assert!(!format!("{untouched:#}").contains("GPU failed at or before"), "{untouched:#}");
    }

    /// A program that never finishes: NVIDIA times the dispatch out (Xid 109) and
    /// Metal's watchdog aborts it. vork hung for 20 minutes (L4) or panicked
    /// (Metal); now the frame fails with device loss and names the program.
    #[test]
    #[ignore = "needs a GPU whose driver times out hung dispatches (NVIDIA, Metal); llvmpipe has no watchdog"]
    fn endless_program_fails_the_frame_with_device_loss() -> Result<()> {
        let renderer = crate::test_renderer()?;
        let mut input: serde_json::Value = vork_scene::v2::with_test_settings(include_str!("../tests/fixtures/analytic.json"), include_str!("../tests/presets/analytic-7fefd52a.json"))?;
        input["animation"] = serde_json::json!([]);
        input["programs"] = serde_json::json!({"spin":{"source":"struct Inputs { float loops = 4000000000.; }; Closure surface(ShadingContext ctx, Inputs inputs) { Closure c = {}; float acc = ctx.POSITION.x; for (uint i = 0; i < uint(inputs.loops); i++) { acc = frac(sin(acc * 12.9898 + float(i)) * 43758.5453); } c.base_color = float3(acc); return c; }"}});
        input["materials"] = serde_json::json!({"spin":{"program":"spin"}});
        input["nodes"][1]["materials"] = serde_json::json!(["spin"]);
        let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
        let installed = renderer.install(vork_scene::v2::from_test_value(input)?, &base)?;
        let mut frame = installed.create_frame_slot(&renderer, crate::ReadbackPrecision::Float)?;
        let error = frame.submit(&installed, &renderer, 0.).and_then(|_| frame.collect(&renderer).map(|_| ()))
            .err().context("an endless program completed")?;
        let error = format!("{error:#}");
        assert!(error.contains("device lost") && error.contains("scene programs spin"), "{error}");
        Ok(())
    }

    /// An exhausted candidate walk (a stack deeper than the forced allowance) is
    /// the scene's named refusal once the frame completed, and the device's
    /// failure when the completion evidence is missing.
    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn loop_exhaustion_is_refused_by_name_after_completion() -> Result<()> {
        let mut renderer = crate::test_renderer()?;
        if !renderer.device.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY) {return Ok(())}
        // 200 layers meet at least 200 candidates per ray; a limit of 100 exhausts.
        renderer.test_candidate_allowance = Some(100);
        let (json, base) = crate::rt::rejected_cutout_stack(200)?;
        for lost in [false, true] {
            let installed = renderer.install(crate::rt::stack_scene(&json)?, &base)?;
            let mut frame = installed.create_frame_slot(&renderer, crate::ReadbackPrecision::Float)?;
            frame.submit(&installed, &renderer, 0.)?;
            if lost {
                // Successful fence and map, unwritten timestamps (as after a TDR).
                let mut encoder = renderer.device.create_command_encoder(&Default::default());
                encoder.clear_buffer(&frame.query_readback, 0, None);
                frame.submission = Some(renderer.queue.submit([encoder.finish()]));
            }
            let error = frame.collect(&renderer).err().context("an exhausted walk was published")?;
            let message = format!("{error:#}");
            if lost {
                assert_eq!(crate::failure::exit_code(&error), 4, "{message}");
                assert!(message.contains("GPU device lost") && !message.contains("candidate walk"), "{message}");
            } else {
                assert_eq!(crate::failure::exit_code(&error), 3, "{message}");
                assert!(message.contains("candidate walk") && message.contains("frame refused"), "{message}");
            }
            assert!(!frame.pending);
        }
        Ok(())
    }

    /// Runs on lavapipe too: no watchdog/reset or physical GPU is required.
    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn missing_timestamps_discard_frame() -> Result<()> {
        for fault in [0, 1, 2, 3] {
            let renderer = crate::test_renderer()?;
            let mut input = vork_scene::v2::with_test_settings(
                include_str!("../tests/fixtures/analytic.json"),
                include_str!("../tests/presets/analytic-7fefd52a.json"))?;
            input["render"]["resolution"] = serde_json::json!([32,24]);
            input["render"]["settings"]["samples"] = 1.into();
            vork_scene::v2::replace_integrator(&mut input, serde_json::json!({"integrator":"path","denoiser":null}));
            // Self-contained fixture retained from fix/wintdr-readback so this
            // regression also runs as a standalone GPU test executable.
            let base = std::env::temp_dir().join(format!("vork-timestamp-readback-{}-{fault}", std::process::id()));
            std::fs::create_dir_all(&base)?;
            std::fs::write(base.join("geometry.bin"), include_bytes!("../tests/fixtures/geometry.bin"))?;
            let installed = renderer.install(vork_scene::v2::from_test_value(input)?, &base)?;
            let mut frame = installed.create_frame_slot(&renderer, crate::ReadbackPrecision::Float)?;
            frame.profile = true;
            frame.submit(&installed, &renderer, 0.)?;
            let valid = frame.collect(&renderer)?;
            assert!(valid.linear_rgba.as_ref().unwrap().iter().any(|pixel| pixel[3] > 0.));
            assert!(valid.exposure.is_some_and(|exposure| exposure.coverage > 0.));
            if let Ok(out) = std::env::var("VORK_TEST_FRAME_OUT") {
                std::fs::create_dir_all(&out)?;
                image::save_buffer(Path::new(&out).join(format!("valid-before-fault-{fault}.png")), &valid.rgba, 32, 24, image::ColorType::Rgba8)?;
            }
            frame.submit(&installed, &renderer, 0.)?;
            // Simulate successful map/fence but unwritten queries and zero image,
            // as observed after Windows TDR. No loss callback is injected.
            let mut encoder = renderer.device.create_command_encoder(&Default::default());
            let first = frame.sample_window.map_or(0, |w| w.first);
            let last = frame.group_ends.iter().enumerate().skip(first)
                .find_map(|(index, &ends)| ends.then_some(index))
                .context("submitted frame has no sample group")?;
            let (begin_offset, end_offset) = sample_group_offsets(first, last);
            if fault == 3 {
                encoder.clear_buffer(&frame.query_readback, 0, None);
            } else if fault == 0 {
                encoder.clear_buffer(&frame.query_readback, begin_offset, Some(8));
                encoder.clear_buffer(&frame.query_readback, end_offset, Some(8));
            } else if fault == 1 {
                encoder.clear_buffer(&frame.query_readback, end_offset, Some(8));
            }
            encoder.clear_buffer(&frame.ring.readback, 0, None);
            if fault >= 2 {
                encoder.clear_buffer(frame.exposure_report.pending().unwrap(), 0, None);
            }
            frame.submission = Some(renderer.queue.submit([encoder.finish()]));
            let error = frame.collect(&renderer).err().context("corrupt frame was published")?;
            assert_eq!(crate::failure::exit_code(&error), 4);
            let message = format!("{error:#}");
            assert!(message.contains("GPU device lost") && message.contains("frame discarded"), "{message}");
            assert!(message.contains(if fault == 2 { "incomplete GPU exposure readback" } else { "invalid GPU" }), "{message}");
            assert!(!frame.pending);
            assert!(frame.publication_error.get().is_some());
            assert!(frame.submit(&installed, &renderer, 0.).is_err(), "suspect device accepted a successor");
            std::fs::remove_dir_all(base)?;
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires real GPU and pinned Slang"]
    fn actual_sample_uploads_preserve_animated_exposure() -> Result<()> {
        let renderer = crate::test_renderer()?;
        let mut input = vork_scene::v2::with_test_settings(
            include_str!("../tests/fixtures/analytic.json"),
            include_str!("../tests/presets/analytic-7fefd52a.json"))?;
        input["render"]["resolution"] = serde_json::json!([32,24]);
        input["render"]["settings"]["samples"] = 8.into();
        input["render"]["motion_blur"] = serde_json::json!({"shutter":1});
        vork_scene::v2::replace_integrator(&mut input, serde_json::json!({"integrator":"path","denoiser":null}));
        // The upper-left ray sees the constant-colour sky in every sample.
        // Each centred shutter spans one triangle in the energy curve. Its
        // eight midpoint strata average 2 and 3, while the nominal times are
        // at the peaks. This also checks streaming against an independent
        // expectation when the route cannot defer any of the sample uploads.
        input["nodes"].as_array_mut().unwrap().push(serde_json::json!({
            "type":"light","shape":"environment","name":"sky","color":[1,0,0]
        }));
        input["animation"][0]["tracks"].as_array_mut().unwrap().push(serde_json::json!({
            "path":["nodes","sky","energy"],"interpolation":"LINEAR",
            "keys":[[0.375,1],[0.5,3],[0.625,1],[0.75,5],[0.875,1]]
        }));
        let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
        let installed = renderer.install(vork_scene::v2::from_test_value(input)?, &base)?;
        let mut frame = installed.create_frame_slot(&renderer, crate::ReadbackPrecision::Float)?;
        let batches = frame.can_batch_samples(&installed);
        assert_eq!(frame.sample_upload.size(), 4, "install reserved speculative sample storage");
        let mut streamed = installed.create_frame_slot(&renderer, crate::ReadbackPrecision::Float)?;
        streamed.batch_uploads = false;
        assert!(!streamed.can_batch_samples(&installed));
        let mut peak_stream_bytes = 4;
        for (time, sky_energy) in [(0.5, 2.), (0.75, 3.)] {
            frame.submit(&installed, &renderer, time)?;
            let result = frame.collect(&renderer)?;
            assert_eq!(result.timing.path_kernel, Some("staged path engine"));
            let expected = result.linear_rgba.unwrap();
            assert!((expected[0][0] - sky_energy).abs() < 1e-5,
                "at {time}: shutter strata should give sky energy {sky_energy}, got {:?}", expected[0]);
            if !batches {
                assert!(frame.exposure_upload.is_empty(), "streaming retained deferred sources");
            } else {
                assert!(frame.exposure_upload.len() > 1, "no distinct sample uploads were batched");
                for (buffer, bytes) in &frame.exposure_upload {
                    assert_eq!(buffer.size(), bytes.len() as u64,
                        "staging must scale with actual dirty bytes, not destination capacity or sample budget");
                }
            }

            // Reusing the slots must discard the preceding exposure's sources
            // without aliasing any source still consumed by another sample.
            streamed.submit(&installed, &renderer, time)?;
            crate::test_linear::assert_linear_eq(&expected, &streamed.collect(&renderer)?.linear_rgba.unwrap());
            assert!(streamed.largest_sample_upload > 4, "the exposure must exercise actual sample uploads");
            peak_stream_bytes = peak_stream_bytes.max(streamed.largest_sample_upload);
            assert!(streamed.exposure_upload.is_empty());
            assert_eq!(streamed.sample_upload.size(), peak_stream_bytes);
            if !batches {
                assert_eq!(frame.sample_upload.size(), peak_stream_bytes);
            }
        }
        renderer.errors.check()?;
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    #[cfg(vork_private_tests)] // Uses the private multi-capture monitor scene.
    fn shutter_zero_crossings_match_fixed_exposures_with_captures() -> Result<()> {
        let r = crate::test_renderer()?;
        let mut input: serde_json::Value = vork_scene::v2::from_test_str(include_str!(
            "../../../scenes/render-image-monitor.json"))?; // export-fixture-private: cfg(vork_private_tests)
        input["render"]["resolution"] = serde_json::json!([32,32]);
        input["render"]["settings"] = serde_json::json!({"integrator":"raster","samples":4,
            "seed":11,"denoiser":null,"fast_gi":null,"reflections":"environment"});
        input["render"]["motion_blur"] = serde_json::json!({"shutter":0});
        input["render"]["fps"] = 1.into();
        input["render"]["duration"] = 3.into();
        for image in input["images"].as_object_mut().unwrap().values_mut() {
            image["render"]["resolution"] = serde_json::json!([16,16]);
        }
        let track = serde_json::json!({"tracks":[{"path":["render","motion_blur","shutter"],
            "keys":[[0,0],[1,1],[2,0]]}]});
        input["animation"].as_array_mut().unwrap().push(track);
        let installed = r.install(crate::test_scene(input.clone(), Path::new("."))?, Path::new("."))?;
        assert_eq!((installed.plan.exposure_samples,installed.plan.visibility_samples),(4,4));
        let mut slot = installed.create_frame_slot(&r, crate::ReadbackPrecision::Float)?;
        for (time,width) in [(0.,0.),(0.5,0.5),(1.,1.),(2.,0.),(1.,1.),(0.,0.)] {
            slot.submit(&installed,&r,time)?;
            let actual = slot.collect(&r)?;
            assert_eq!(slot.view.sample_count,if width>0. {4} else {1});
            assert_eq!(slot.view.visibility_samples,if width>0. {1} else {4});
            let mut fixed = input.clone();
            fixed["animation"].as_array_mut().unwrap().pop();
            fixed["render"]["motion_blur"] = if width>0. {serde_json::json!({"shutter":width})} else {serde_json::Value::Null};
            let reference = r.install(crate::test_scene(fixed, Path::new("."))?, Path::new("."))?;
            let mut reference_slot = reference.create_frame_slot(&r,crate::ReadbackPrecision::Float)?;
            reference_slot.submit(&reference,&r,time)?;
            crate::test_linear::assert_linear_eq((actual).linear_rgba.as_ref().expect("linear readback"), (reference_slot.collect(&r)?).linear_rgba.as_ref().expect("linear readback"));
        }
        r.errors.check()?;
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn single_sample_motion_blur_reserves_its_nominal_control_pass() -> Result<()> {
        // One shutter sample with depth/id/normal/motion outputs records a nominal
        // control pass after it; install must reserve storage for both.
        let renderer = crate::test_renderer()?;
        for integrator in ["raster", "path"] {
            let input = vork_scene::v2::from_test_value(serde_json::json!({
                "version":2,
                "render":{"resolution":[16,16],"motion_blur":{},"settings":{"integrator":integrator,"denoiser":null,"samples":1}},
                "nodes":[{"type":"camera"}]
            }))?;
            let installed = renderer.install(input,Path::new("."))?;
            assert_eq!(installed.plan.samples, 2, "{integrator}: one shutter sample plus the nominal control pass");
            let mut frame = installed.create_frame_slot(&renderer,crate::ReadbackPrecision::Float)?;
            for time in [0., 0.5] {
                frame.submit(&installed,&renderer,time)?;
                frame.collect(&renderer)?;
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn spatial_visibility_is_segmented_before_exposure_submission() -> Result<()> {
        let r = crate::test_renderer()?;
        let input = vork_scene::v2::from_test_value(serde_json::json!({
            "version":2,
            "render":{"resolution":[8,8],"settings":{"integrator":"raster","samples":1024}},
            "buffers":{"p":{"type":"vec3","data":[[-1,-1,-3],[1,-1,-3],[0,1,-3]]}},
            "geometry":{"triangle":{"attributes":{"POSITION":"p"}}},
            "nodes":[{"type":"camera"},{"type":"mesh","geometry":"triangle"}]
        }))?;
        let installed = r.install(input, Path::new("."))?;
        assert_eq!(installed.plan.exposure_samples, 1);
        assert_eq!(installed.plan.visibility_samples, 1024);
        let mut frame = installed.create_frame_slot(&r, crate::ReadbackPrecision::Float)?;
        frame.submit(&installed, &r, 0.)?;
        assert!(frame.sample_segments.segmented(), "spatial samples must publish their merge groups before the entire exposure ends");
        frame.collect(&r)?;
        r.errors.check()?;
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn sample_grouping_preserves_pixels_timing_and_deformation_queries() -> Result<()> {
        let renderer = crate::test_renderer()?;
        let input = vork_scene::v2::from_test_value(serde_json::json!({
            "version":2,
            "render":{"resolution":[16,16],"settings":{"integrator":"raster","samples":64}},
            "buffers":{
                "p":{"type":"vec3","data":[[-1,-1,-3],[1,-1,-3],[0,1,-3]]},
                "delta":{"type":"vec3","data":[[0,0,0],[0,0,0],[0,0,0]]}},
            "geometry":{"triangle":{"attributes":{"POSITION":"p"},"morphs":{"pose":{"POSITION":"delta"}}}},
            "nodes":[{"type":"camera"},{"type":"mesh","geometry":"triangle","morph_weights":{"pose":0}}]
        }))?;
        let installed = renderer.install(input,Path::new("."))?;
        let mut frame = installed.create_frame_slot(&renderer,crate::ReadbackPrecision::Float)?;
        let mut previous:Option<Vec<[f32;4]>> = None;
        for (estimate, diagnostics) in [(0., false), (10., true), (0.01, false)] {
            frame.sample_gpu_ms = vec![estimate; installed.plan.samples as usize];
            frame.profile = diagnostics;
            frame.submit(&installed, &renderer, 0.)?;
            let pixels = frame.collect(&renderer)?;
            assert!(frame.sample_gpu_ms.iter().sum::<f64>() <= pixels.timing.gpu_elapsed_ms + 1e-6,
                "measured group envelopes must fit within the complete exposure");
            if let Some(previous) = &previous { crate::test_linear::assert_linear_eq(pixels.linear_rgba.as_ref().unwrap(),previous); }
            previous = pixels.linear_rgba;
            assert!(frame.sample_gpu_ms.iter().any(|&ms| ms > 0.), "scheduling feedback also runs without diagnostics");
            // Every render resolves its pass spans (the stage breakdown needs
            // them); only non-finite counting stays behind diagnostics.
            for (sample, &mask) in frame.sample_spans.iter().enumerate() {
                assert_eq!(mask & timing::mask("deform") != 0, sample == 0 || sample == 64,
                    "the deform span is resolved exactly where deformation is recorded, with or without diagnostics");
            }
            assert_eq!(pixels.timing.nonfinite.is_some(), diagnostics, "non-finite counters stay optional");
            if renderer.adapter_info.backend == wgpu::Backend::Metal {
                assert_eq!(frame.sample_queries.len(), 1);
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn subsurface_queries_follow_installed_colour_passes() -> Result<()> {
        let renderer = crate::test_renderer()?;
        for enabled in [false, true] {
            let input = vork_scene::v2::from_test_value(serde_json::json!({
                "version": 2,
                "render": {"camera":"camera", "resolution":[16,16], "settings":{"integrator":"raster","samples":64}},
                "materials": {"skin":{"inputs":{"subsurface_weight":u8::from(enabled)}}},
                "buffers":{"p":{"type":"vec3","data":[[-1,-1,-3],[1,-1,-3],[0,1,-3]]}},
                "geometry":{"triangle":{"attributes":{"POSITION":"p"}}},
                "nodes":[{"type":"camera","name":"camera"},
                    {"type":"mesh","geometry":"triangle","materials":["skin"]}]
            }))?;
            let installed = renderer.install(input, std::path::Path::new("."))?;
            assert_eq!((installed.plan.exposure_samples, installed.plan.visibility_samples), (1, 64));
            let mut frame = installed.create_frame_slot(&renderer, crate::ReadbackPrecision::Float)?;
            frame.profile = true;
            assert!(frame.can_batch_samples(&installed), "opaque exposure must batch despite the empty image step");
            frame.submit(&installed, &renderer, 0.)?;
            let output = frame.collect(&renderer)?;
            assert!(output.timing.gpu_elapsed_ms.is_finite() && output.timing.gpu_elapsed_ms > 0.);
            assert_eq!(output.timing.sample_count, 64);
            assert_eq!(frame.sample_spans.len(), frame.view.sample_count);
            for &mask in &frame.sample_spans {
                assert_eq!(timing::spans(mask).filter(|name| name.starts_with("subsurface_")).count(),
                    if enabled { 2 } else { 0 });
            }
            // Reusing a slot for controls alone switches from a deferred batch to
            // streaming counters; the view and frame passes must agree on its set.
            frame.view.write_color = false;
            frame.submit_outputs(&installed, &renderer, 0., ReadbackOutputs {
                depth_ids: true, ..Default::default()
            })?;
            let controls = frame.collect(&renderer)?;
            assert_eq!(controls.timing.sample_count, 1);
            assert_eq!(frame.sample_spans.len(), 1);
            assert_eq!(timing::spans(frame.sample_spans[0]).filter(|name| name.starts_with("subsurface_")).count(),0);
        }
        Ok(())
    }    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn nonfinite_radiance_refuses_exposure_with_or_without_diagnostics() -> Result<()> {
        let renderer = crate::test_renderer()?;
        for (colour, poisoned) in [(".25", false), ("asfloat(0x7f800000u)", true)] {
            let source = format!("import vork; struct Inputs {{}}; Closure surface(ShadingContext ctx,Inputs inputs) {{ return unlit(float3(ctx.TEXCOORD_0.x>.5 ? {colour} : .25)); }}");
            let input: Scene = vork_scene::v2::from_test_value(serde_json::json!({
                "version":2,
                "render":{"resolution":[16,16],"settings":{"integrator":"raster","samples":2}},
                "buffers":{
                    "p":{"type":"vec3","data":[[-2,-2,0],[2,-2,0],[2,2,0],[-2,2,0]]},
                    "uv":{"type":"vec2","data":[[0,0],[1,0],[1,1],[0,1]]},
                    "idx":{"type":"u32","data":[0,1,2,0,2,3]}},
                "geometry":{"tile":{"attributes":{"POSITION":"p","TEXCOORD_0":"uv"},"indices":"idx"}},
                "programs":{"poison":{"source":source}},
                "materials":{"poison":{"program":"poison"}},
                "nodes":[{"type":"camera","translation":[0,0,10],"material":{"program":"std/camera","inputs":{"projection":"ortho","ortho_scale":2.0}}},
                    {"type":"mesh","geometry":"tile","materials":["poison"]}]
            }))?;
            let mut installed = renderer.install(input.clone(), Path::new("."))?;
            let mut frame = installed.create_frame_slot(&renderer, Default::default())?;
            let mut previous=None;
            for (case, diagnostics) in [false,true,true,false].into_iter().enumerate() {
                // Refusal invalidates every publication in the installation.
                // Keep valid exposures on one slot to test counter reset, but
                // give each invalid exposure its own installed scene.
                if poisoned && case > 0 {
                    installed = renderer.install(input.clone(), Path::new("."))?;
                    frame = installed.create_frame_slot(&renderer, Default::default())?;
                }
                frame.profile=diagnostics;
                frame.submit(&installed,&renderer,0.)?;
                let collected=frame.collect(&renderer);
                if poisoned {
                    let error=format!("{:#}",collected.err().context("invalid radiance was published")?);
                    assert!(error.contains("non-finite scene-linear radiance"),"{error}");
                    continue;
                }
                let counts=collected?.timing.nonfinite;
                assert_eq!(counts.is_some(),diagnostics);
                if let Some(counts)=counts {
                    assert_eq!(counts.shade>0,poisoned,"{counts:?}");
                    assert_eq!(counts.resolve>0,poisoned,"{counts:?}");
                    if let Some(previous)=previous {assert_eq!(counts,previous,"counts reset between exposures");}
                    previous=Some(counts);
                }
            }
        }
        Ok(())
    }

}

#[cfg(test)]
mod path_sample_drop_tests {
    use super::*;
    #[test]
    #[ignore="requires a GPU and pinned Slang; invokes isolated shader variants"]
    fn nonfinite_paths_mark_once_per_pixel_across_budgets_and_reset() -> Result<()> {
        let mode=std::env::var("VORK_TEST_POISON_PATH_SAMPLE").ok();
        if mode.is_none() {
            for mode in ["one", "all"] {
                let status = std::process::Command::new(std::env::current_exe()?)
                    .args(["--exact","frame::path_sample_drop_tests::nonfinite_paths_mark_once_per_pixel_across_budgets_and_reset","--ignored","--nocapture"])
                    .env("VORK_TEST_POISON_PATH_SAMPLE", mode)
                    .env("VORK_GPU_TESTS", "1")
                    .status()?;
                ensure!(status.success(), "poison test failed for mode={mode}");
            }
            return Ok(());
        }
        let r = crate::test_renderer()?;
        for size in [16u32,64] { for samples in [1u32,4] {
            let scene=vork_scene::v2::from_test_value(serde_json::json!({
                "version":2,"render":{"resolution":[size,size],"background":[0.18,0.18,0.18],
                    "settings":{"integrator":"path","samples":samples,"denoiser":null}},"nodes":[{"type":"camera"}]
            }))?;
            let mut installed=r.install(scene,Path::new("."))?;
            let mut slot=installed.create_frame_slot(&r,ReadbackPrecision::Float)?;
            for time in [0.,0.25] {
                let result=installed.render_frame(&r,&mut slot,time)?;
                assert_eq!(result.timing.path_kernel, Some("staged path engine"));
                let count=if mode.as_deref()==Some("all") {size*size} else {1};
                assert_eq!(result.timing.dropped_path_samples, if count==1 {1} else {u64::from(count*samples)});
                assert_eq!(result.timing.invalid_pixels["camera"].count,u64::from(count));
                let pixels=result.linear_rgba.context("missing linear image")?;
                assert_eq!(pixels[0],[1.,0.,1.,1.]);
                if count==1 {ensure!((pixels[1][0]-0.18).abs()<1e-5,"valid neighbour changed: {:?}",pixels[1]);}
                else {assert!(pixels.iter().all(|p|*p==[1.,0.,1.,1.]));}
                assert_eq!(&result.rgba[..4],&[255,0,255,255]);
            }
        }}
        Ok(())
    }

}

#[cfg(test)]
mod path_chunk_plane_tests {
    use super::*;

    /// A zero-refill batch (`total_work <= capacity`) uses the dense camera
    /// queue without refill markers, while a capped slot pool refills across
    /// waves. Both must publish only initialized camera slots and produce
    /// identical linear pixels.
    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn zero_refill_dense_queue_matches_refill_wavefront() -> Result<()> {
        let render = |max_rays: u32, medium: bool| -> Result<(Vec<[f32; 4]>, crate::graph::TestPathLaunches)> {
            let mut r = crate::test_renderer()?;
            // Fixed samples: adaptive admission does not use the dense camera queue.
            r.reference_transport_bounces = Some(8);
            r.test_path_launches = Some(std::sync::Mutex::new(crate::graph::TestPathLaunches { max_rays, ..Default::default() }));
            let mut input = serde_json::json!({
                "version":2,
                "render":{"resolution":[64,64],"background":[0.3,0.4,0.5],
                    "settings":{"integrator":"path","samples":16,"denoiser":null}},
                "buffers":{"p":{"type":"vec3","data":[[-1,-1,-3],[1,-1,-3],[0,1,-3]]}},
                "geometry":{"triangle":{"attributes":{"POSITION":"p"}}},
                "nodes":[{"type":"camera"},{"type":"mesh","geometry":"triangle"},
                    {"type":"light","shape":"environment","color":[0.3,0.4,0.5],"energy":1}]
            });
            if medium {
                input["materials"] = serde_json::json!({"fog":{"program":"std/height_fog",
                    "inputs":{"density":0.1,"color":[0.4,0.3,0.2]}}});
                input["nodes"][2]["medium"] = serde_json::json!("fog");
            }
            let scene = vork_scene::v2::from_test_value(input)?;
            let mut installed = r.install(scene, Path::new("."))?;
            let mut slot = installed.create_frame_slot(&r, ReadbackPrecision::Float)?;
            let result = installed.render_frame(&r, &mut slot, 0.)?;
            let launches = r.test_path_launches.take().unwrap().into_inner().unwrap();
            Ok((result.linear_rgba.context("missing linear image")?, launches))
        };
        let (whole, open) = render(u32::MAX, false)?;
        let (split, capped) = render(4096, false)?;
        eprintln!("zero-refill launches {:?} published {:?}, refill launches {:?} published {:?}", open.rays, open.published, capped.rays, capped.published);
        assert!(!open.refilled && open.dense_camera, "unbounded 64x64x16 must take zero-refill dense camera queue");
        assert!(capped.refilled && !capped.dense_camera, "4096-slot cap must take streaming refill mode");
        assert_eq!(open.published, open.rays, "zero-refill launch must publish exact initialized slots");
        assert_eq!(capped.published, capped.rays, "refill launch must publish exact initial slot capacity");
        assert_eq!(open.rays, [64 * 64 * 16]);
        assert_eq!(capped.rays, [4096]);
        crate::test_linear::assert_linear_eq(&split, &whole);
        // Cut through a scanline and a sample plane. The refill order changes
        // but each path must retain its original pixel and sample identity.
        let (whole, open) = render(u32::MAX, true)?;
        let (split, capped) = render(4093, true)?;
        assert!(!open.refilled && capped.refilled);
        crate::test_linear::assert_linear_eq(&split, &whole);
        Ok(())
    }

    /// Path admission must not shrink with the number of transmitting
    /// instances in the scene: a path holds only the solids it is inside.
    /// Neon Street's 127,500 water instances once cut each launch to about a
    /// hundred paths, a minute per sample pass on an L4 (#4370).
    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn many_glass_instances_keep_cold_path_launches() -> Result<()> {
        const SIDE: usize = 256;
        const RESOLUTION: u32 = 128;
        const SAMPLES: u32 = 2;
        // The same 65,536 instanced boxes, transmitting or opaque. Each
        // render has a hard deadline, so a collapsed admission fails instead
        // of hanging the suite.
        let launches = |transmission: f32| -> Result<Vec<u32>> {
            let (done, finished) = std::sync::mpsc::channel();
            std::thread::spawn(move || done.send((|| -> Result<Vec<u32>> {
                let mut r = crate::test_renderer()?;
                r.test_path_launches = Some(std::sync::Mutex::new(crate::graph::TestPathLaunches { max_rays: u32::MAX, ..Default::default() }));
                let mut input = vork_scene::v2::with_test_settings(include_str!("../tests/fixtures/analytic.json"), include_str!("../tests/presets/analytic-7fefd52a.json"))?;
                input["buffers"].as_object_mut().unwrap().retain(|name, _| name.starts_with("shape_box_"));
                input["geometry"].as_object_mut().unwrap().retain(|name, _| name == "shape_box");
                input["animation"] = serde_json::json!([]);
                let translation: Vec<[f32; 3]> = (0..SIDE * SIDE)
                    .map(|i| [((i % SIDE) as f32 - 127.5) * 0.016, ((i / SIDE) as f32 - 127.5) * 0.016, -4.])
                    .collect();
                input["buffers"]["drops.T"] = serde_json::json!({"type": "vec3", "data": translation});
                input["buffers"]["drops.S"] = serde_json::json!({"type": "vec3", "data": vec![[0.012f32; 3]; SIDE * SIDE]});
                input["render"] = serde_json::json!({"resolution": [RESOLUTION, RESOLUTION], "background": [0.4, 0.6, 0.8],
                    "settings": {"integrator": "path", "samples": SAMPLES, "denoiser": null}});
                input["materials"] = serde_json::json!({"drop": {"inputs": {"transmission_weight": transmission, "specular_ior": 1.33, "specular_roughness": 0}}});
                input["nodes"] = serde_json::json!([
                    {"type": "camera"},
                    {"type": "light", "shape": "environment", "color": [0.4, 0.6, 0.8], "energy": 1},
                    {"type": "mesh", "name": "drops", "geometry": "shape_box", "materials": ["drop"],
                        "instances": {"attributes": {"TRANSLATION": "drops.T", "SCALE": "drops.S"}}}
                ]);
                let mut installed = r.install(vork_scene::v2::from_test_value(input)?, Path::new("."))?;
                let solids = crate::passes::path::solids(&installed.draws, &installed.roots, &installed.materials)?.count;
                assert_eq!(solids, if transmission > 0. { (SIDE * SIDE) as u32 } else { 0 }, "each glass instance is its own solid");
                let mut slot = installed.create_frame_slot(&r, ReadbackPrecision::Float)?;
                let pixels = installed.render_frame(&r, &mut slot, 0.)?.linear_rgba.context("missing linear image")?;
                ensure!(pixels.iter().all(|p| p.iter().all(|c| c.is_finite())), "non-finite pixel");
                Ok(r.test_path_launches.take().unwrap().into_inner().unwrap().rays)
            })()));
            finished.recv_timeout(std::time::Duration::from_secs(600))
                .context("2 samples of 128x128 over 65,536 instances did not finish in 600 s")?
        };
        let opaque = launches(0.)?;
        let glass = launches(1.)?;
        eprintln!("opaque launches {opaque:?}");
        eprintln!("glass: {} launches, first {:?}", glass.len(), &glass[..glass.len().min(8)]);
        // A new view's first launch is the cold leaf, set by the image and a
        // fixed per-ray charge, never by timing. Later launches only grow.
        let leaf = *opaque.first().context("no opaque path launch")?;
        ensure!(glass.first() == Some(&leaf), "glass admission shrank the cold leaf from {leaf} to {:?}", glass.first());
        let ceiling = SAMPLES as usize * (RESOLUTION * RESOLUTION).div_ceil(leaf) as usize;
        ensure!(glass.len() <= ceiling, "{} glass launches for {SAMPLES} samples of {leaf}-ray leaves", glass.len());
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn filtered_beauty_and_centre_position_at_an_emissive_edge() -> Result<()> {
        let renderer = crate::test_renderer()?;
        let mut scene = vork_scene::Scene::from_json(include_bytes!("../tests/fixtures/filtered-edge.json"))?;
        let overrides = serde_json::from_value(serde_json::json!({
            "samples": 1, "seed": 19, "denoise": false
        }))?;
        scene.apply_settings(vork_scene::v2::Profile::load("std/path")?.resolve(&overrides)?)?;
        let beauty = ReadbackOutputs {
            float: FloatOutputs { color: true, ..FloatOutputs::NONE }, ..Default::default()
        };
        let with_position = ReadbackOutputs {
            path_passes: crate::PathPassOutputs { position: true, ..crate::PathPassOutputs::NONE },
            ..beauty
        };
        let mut installed = renderer.install_with_options(scene, Path::new("."), InstallOptions {
            readback: with_position, ..Default::default()
        })?;
        let mut slot = installed.create_frame_slot(&renderer, ReadbackPrecision::Float)?;
        let pixels = installed.render_frame_readback(&renderer, &mut slot, 0., beauty)?.unpack()?
            .linear_rgba.context("missing beauty")?;
        let output = installed.render_frame_readback(&renderer, &mut slot, 0., with_position)?.unpack()?;
        crate::test_linear::assert_linear_eq(&pixels, output.linear_rgba.as_ref().context("missing beauty with Position")?);
        let positions = output.position.context("missing Position")?;
        let mut illuminated = 0;
        for row in 4..60 {
            let edge = row * 64 + 32;
            illuminated += usize::from(pixels[edge][0] > 0.5);
            assert_eq!(positions[edge], [0.; 3]);
            assert!((positions[edge + 1][0] - 0.1875).abs() < 1e-5);
        }
        assert!(illuminated > 0 && illuminated < 56, "the filter footprint crosses the edge");
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn position_stops_at_subsurface_entry() -> Result<()> {
        let renderer = crate::test_renderer()?;
        let scene = crate::test_scene(serde_json::json!({
            "version": 2,
            "render": {"resolution": [8,8], "background": "environment", "settings": {
                "integrator": "path", "samples": 1, "denoiser": null, "subsurface_method": "random_walk"
            }},
            "materials": {"wax": {"inputs": {
                "base_color": [1,1,1], "subsurface_weight": 1, "subsurface_color": [1,1,1],
                "subsurface_radius": 0.5, "specular_weight": 0, "specular_ior": 1
            }}},
            "nodes": [
                {"name": "cam", "type": "camera", "translation": [0,0,5], "material": {
                    "program": "std/camera", "inputs": {"projection": "ortho", "ortho_scale": 0.1}
                }},
                {"type": "mesh", "name": "slab", "geometry": {"std": "box", "size": [2,2,0.25]}, "materials": ["wax"]},
                {"type": "light", "name": "world", "shape": "environment", "color": [1,1,1]}
            ]
        }), Path::new("."))?;
        let beauty = ReadbackOutputs {
            float: FloatOutputs { color: true, ..FloatOutputs::NONE }, ..Default::default()
        };
        let with_position = ReadbackOutputs {
            path_passes: crate::PathPassOutputs { position: true, ..crate::PathPassOutputs::NONE }, ..beauty
        };
        let mut installed = renderer.install_with_options(scene, Path::new("."), InstallOptions {
            readback: with_position, ..Default::default()
        })?;
        let mut slot = installed.create_frame_slot(&renderer, ReadbackPrecision::Float)?;
        let first = installed.render_frame_readback(&renderer, &mut slot, 0., beauty)?.unpack()?;
        let second = installed.render_frame_readback(&renderer, &mut slot, 0., with_position)?.unpack()?;
        assert!(first.timing.subsurface_walks > 0);
        assert_eq!(first.timing.subsurface_walks, second.timing.subsurface_walks);
        for point in second.position.context("missing slab Position")? {
            assert!((point[2] - 0.125).abs() < 1e-5);
        }
        Ok(())
    }

    /// On a small-capacity streaming photon-caustic view, when the first two
    /// photon batches drain early (e.g. a shutter blocks the glass at t=0) and
    /// the third batch outlives them (the shutter opens at t=1 so photons pass
    /// through stacked glass onto a matte floor), the current batch's photon
    /// queue must drain before eye shading consumes the photon map.
    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn stream_photon_wavefront_drains_long_third_batch_before_eye_shading() -> Result<()> {
        let make_scene = |samples: u32, static_open: bool, aov: bool| -> Result<vork_scene::v2::Scene> {
            let mut doc = serde_json::json!({
                "version": 2,
                "render": {
                    "resolution": [64, 48],
                    "fps": 24,
                    "duration": 1.0,
                    "background": [0.01, 0.01, 0.02]
                },
                "materials": {
                    "matte": {"inputs": {"base_color": [0.5, 0.5, 0.5], "specular_weight": 0.0}},
                    "glass": {"inputs": {
                        "base_color": [1.0, 1.0, 1.0],
                        "transmission_weight": 1.0,
                        "specular_ior": 1.5,
                        "specular_roughness": 0.01
                    }}
                },
                "nodes": [
                    {
                        "type": "camera",
                        "name": "cam",
                        "translation": [0.0, 2.8, 4.4],
                        "rotation": [-0.2756374, 0.0, 0.0, 0.9612617]
                    },
                    {
                        "type": "light",
                        "name": "sun",
                        "shape": "sun",
                        "energy": 4.0,
                        "angle": 0.01,
                        "rotation": [-0.9063078, 0.0, 0.0, 0.4226183]
                    },
                    {
                        "type": "mesh",
                        "name": "floor",
                        "geometry": {"std": "box", "size": [14.0, 0.1, 14.0]},
                        "translation": [0.0, -0.05, 0.0],
                        "materials": ["matte"]
                    },
                    {
                        "type": "mesh",
                        "name": "glass_sphere",
                        "geometry": {"std": "sphere", "radius": 0.5, "rings": 20, "segments": 36},
                        "translation": [0.0, 0.52, -0.4],
                        "materials": ["glass"]
                    },
                    {
                        "type": "mesh",
                        "name": "glass_slab",
                        "geometry": {"std": "box", "size": [2.0, 0.14, 2.0]},
                        "translation": [0.0, 1.36, -1.11],
                        "materials": ["glass"]
                    },
                    {
                        "type": "mesh",
                        "name": "shutter",
                        "geometry": {"std": "box", "size": [8.0, 0.1, 8.0]},
                        "translation": [0.0, 2.5, -2.06],
                        "materials": ["matte"]
                    }
                ],
                "animation": [{
                    "tracks": [{
                        "path": ["nodes", "shutter", "translation"],
                        "keys": [[0.0, [0.0, 2.5, -2.06]], [1.0, [20.0, 2.5, -2.06]]]
                    }]
                }]
            });
            if aov {
                doc["render"]["aovs"] = serde_json::json!([{"name":"floor","type":"value"}]);
                doc["programs"] = serde_json::json!({"floor":{"source":
                    "import vork; struct Inputs { Aov mask; }; Closure surface(ShadingContext ctx, Inputs i) { Closure c={}; c.base_color=float3(.5); c.base_weight=1.; return c; } void aov(ShadingContext ctx, Inputs i, inout AovOutputs o) { write_aov(o,i.mask,1.); }"}});
                doc["materials"]["matte"] = serde_json::json!({"program":"floor","inputs":{"mask":{"aov":"floor"}}});
            }
            if static_open {
                doc.as_object_mut().unwrap().remove("animation");
                doc["nodes"].as_array_mut().unwrap().retain(|node| node["name"] != "shutter");
            }
            vork_std::expand_scene(&mut doc, Path::new("."))?;
            let mut scene = vork_scene::Scene::from_json(&serde_json::to_vec(&doc)?)?;
            let overrides = serde_json::from_value(serde_json::json!({
                "samples": samples, "seed": 17, "denoise": false
            }))?;
            scene.apply_settings(vork_scene::v2::Profile::load("std/path")?.resolve(&overrides)?)?;
            Ok(scene)
        };
        let shadow_stats = |pixels: &[[f32; 4]]| -> (f64, f32) {
            let mut sum = 0.0f64;
            let mut peak = 0.0f32;
            for y in 20..44 {
                for x in 12..52 {
                    let p = pixels[y * 64 + x];
                    for c in 0..3 {
                        assert!(p[c].is_finite(), "non-finite caustic pixel at ({x},{y}): {p:?}");
                    }
                    let luma = (p[0] + p[1] + p[2]) / 3.0;
                    sum += f64::from(luma);
                    peak = peak.max(luma);
                }
            }
            (sum, peak)
        };

        // Test both a pure third batch (samples=1: two t=0 frames then one t=1 frame)
        // and multi-sample streaming refill (samples=4, stream_batch=2: two batches at t=0,
        // then batches 3 & 4 at t=1).
        for (samples, warm_t0_frames, device_mem) in [(1u32, 2usize, 40u64 << 20), (4u32, 1usize, 48u64 << 20)] {
            let mut r = crate::test_renderer()?;
            r.device_memory = device_mem;

            let mut warmed = r.install(make_scene(samples, false, false)?, Path::new("."))?;
            ensure!(warmed.photon_caustics, "samples={samples}: expected photon_caustics=true");
            let mut warm_slot = warmed.create_frame_slot(&r, ReadbackPrecision::Float)?;
            for _ in 0..warm_t0_frames {
                let closed = warmed.render_frame(&r, &mut warm_slot, 0.0)?;
                assert_eq!(closed.timing.sample_count, samples as usize);
            }
            let (t0_photon_iters, t0_stream) = warmed.graph.views.entries[warmed.graph.views.camera]
                .path_probe
                .stream_snapshot();
            ensure!(
                t0_stream.is_some() && t0_photon_iters == Some(1),
                "samples={samples}: expected streaming photon wavefront to drain at round 1 at t=0, \
                 got photon={t0_photon_iters:?}, stream={t0_stream:?}"
            );
            let warm_out = warmed.render_frame(&r, &mut warm_slot, 1.0)?;
            assert_eq!(warm_out.timing.sample_count, samples as usize);
            let (t1_photon_iters, _) = warmed.graph.views.entries[warmed.graph.views.camera]
                .path_probe
                .stream_snapshot();
            ensure!(
                t1_photon_iters.is_some_and(|iters| iters >= 4),
                "samples={samples}: expected third batch at t=1 to outlive t=0 (iters >= 4), got {t1_photon_iters:?}"
            );
            let warm_pixels = warm_out.linear_rgba.context("missing warmed linear pixels")?;

            let mut cold = r.install(make_scene(samples, false, false)?, Path::new("."))?;
            ensure!(cold.photon_caustics, "samples={samples}: expected photon_caustics=true");
            let mut cold_slot = cold.create_frame_slot(&r, ReadbackPrecision::Float)?;
            let cold_out = cold.render_frame(&r, &mut cold_slot, 1.0)?;
            assert_eq!(cold_out.timing.sample_count, samples as usize);
            let cold_pixels = cold_out.linear_rgba.context("missing cold linear pixels")?;

            let (warm_sum, warm_peak) = shadow_stats(&warm_pixels);
            let (cold_sum, cold_peak) = shadow_stats(&cold_pixels);
            eprintln!(
                "samples={samples}: warm_sum={warm_sum:.4} warm_peak={warm_peak:.4} cold_sum={cold_sum:.4} cold_peak={cold_peak:.4}"
            );
            ensure!(
                cold_peak > 0.5 && cold_sum > 10.0,
                "samples={samples}: cold reference lacks focused caustic (cold_sum={cold_sum:.4}, cold_peak={cold_peak:.4})"
            );
            let rel_energy_diff = (warm_sum - cold_sum).abs() / cold_sum.max(1e-6);
            ensure!(
                rel_energy_diff <= 1e-3,
                "samples={samples}: third photon batch dropped caustic energy before eye shading \
                 (warm_sum={warm_sum:.4}, cold_sum={cold_sum:.4}, rel_diff={rel_energy_diff:.4}, \
                 warm_peak={warm_peak:.4}, cold_peak={cold_peak:.4})"
            );
            crate::test_linear::assert_linear_eq(&warm_pixels, &cold_pixels);
            if samples == 4 {
                // Deliver the first photon batch in two pieces. The restarted
                // light pass must use the same photon paths as the full pass.
                let mut scene = make_scene(8, true, false)?;
                let profile = vork_scene::Profile::parse("fixed",
                    br#"{"version":5,"base":"std/path","sampling":{"samples":8,"noise_target":null}}"#)?;
                scene.apply_settings(profile.resolve(&Default::default())?)?;
                let outputs = ReadbackOutputs {
                    float: FloatOutputs { color: true, ..FloatOutputs::NONE },
                    ..Default::default()
                };
                let mut installed = r.install_with_options(scene, Path::new("."), InstallOptions {
                    readback: outputs, ..Default::default()
                })?;
                ensure!(installed.photon_caustics, "expected photon caustics");
                let mut slot = installed.create_frame_slot(&r, ReadbackPrecision::Float)?;
                ensure!(slot.view.direct_accumulate_batch().is_some_and(|batch| batch > 1),
                    "expected batched direct color accumulation");
                let mut full = Vec::new();
                for (first, end) in [(0, 8), (0, 1), (1, 8)] {
                    slot.sample_window = Some(crate::shot::SampleWindow { first, end, budget: 8, denoise: Some(false) });
                    let pixels = installed.render_frame_readback(&r, &mut slot, 1., outputs)?.unpack()?
                        .linear_rgba.context("missing split exposure beauty")?;
                    if first != 0 { crate::test_linear::assert_linear_eq(&full, &pixels); }
                    else if end == 8 { full = pixels; }
                }

                // Keep the emitted paths fixed and halve only the resident film.
                // Check descending links in each map and compare membership and flux by slot.
                r.device_memory = 512 << 20;
                for deferred in [false, true] {
                    let mut reference = None;
                    for split_film in [false, true] {
                        use vork_slang::registry::*;
                        let mut scene = make_scene(18, true, false)?;
                        let profile = vork_scene::Profile::parse("fixed",
                            br#"{"version":5,"base":"std/path","sampling":{"samples":18,"noise_target":null}}"#)?;
                        scene.apply_settings(profile.resolve(&Default::default())?)?;
                        let mut requested = outputs;
                        requested.path_passes.denoise_guides = deferred;
                        r.test_path_launches = Some(std::sync::Mutex::new(crate::graph::TestPathLaunches {
                            max_rays: 8192, capture_map: true, split_film, ..Default::default()
                        }));
                        let mut installed = r.install_with_options(scene, Path::new("."), InstallOptions {
                            readback: requested, ..Default::default()
                        })?;
                        let mut slot = installed.create_frame_slot(&r, ReadbackPrecision::Float)?;
                        assert_eq!(slot.view.direct_accumulate_batch(), (!deferred).then_some(4));
                        slot.sample_window = Some(crate::shot::SampleWindow { first: 0, end: 4, budget: 18, denoise: Some(false) });
                        installed.render_frame_readback(&r, &mut slot, 1., requested)?.unpack()?;
                        let observed = r.test_path_launches.take().unwrap().into_inner().unwrap();
                        assert_eq!(observed.emitted, [8192]);
                        assert_eq!(observed.maps.len(), if split_film { 3 } else { 2 });
                        let mut initial = Vec::<u32>::new();
                        for (i, (finalized, copy)) in observed.maps.into_iter().enumerate() {
                            assert_eq!(finalized, i == 0);
                            let (tx, rx) = std::sync::mpsc::channel();
                            copy.map_async(wgpu::MapMode::Read, .., move |status| { let _ = tx.send(status); });
                            r.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None })?;
                            rx.recv()??;
                            let bytes = copy.get_mapped_range(..);
                            let words: &[u32] = bytemuck::cast_slice(&bytes);
                            if finalized { initial.extend_from_slice(words); }
                            else { ensure!(words == initial, "camera reset changed the photon map"); }
                        }
                        let records = initial.len() - observed.emitted[0] as usize * PHOTON_RECORD_WORDS as usize;
                        let base = records - 2 * PHOTON_BUCKETS as usize;
                        let mut deposits = std::collections::BTreeMap::new();
                        let mut collision = false;
                        // Zero and deposit tags 1..=PHOTON_BUCKETS terminate a chain.
                        let link_base = PHOTON_BUCKETS + 1;
                        for bucket in 0..PHOTON_BUCKETS as usize {
                            let mut link = initial[base + bucket];
                            let mut upper = observed.emitted[0];
                            while let Some(slot) = link.checked_sub(link_base) {
                                assert!(slot < upper, "bucket {bucket}: expected slot below {upper}, got {slot}");
                                upper = slot;
                                let at = records + slot as usize * PHOTON_RECORD_WORDS as usize;
                                let flux = at + PHOTON_FLUX as usize;
                                assert!(deposits.insert(slot, (bucket, initial[flux..flux+3].to_vec())).is_none());
                                link = initial[at + PHOTON_NEXT as usize];
                                collision |= link >= link_base;
                            }
                        }
                        assert!(collision, "need multiple surviving deposits in one bucket");
                        let fb = (1 + PHOTON_MAX_CASTERS * PHOTON_CASTER_STRIDE) as usize;
                        let pilot = &initial[fb + 16..fb + 25];
                        assert!(pilot[0] > 0);
                        eprintln!("map deferred={deferred} split={split_film} survivors={} visible={}", deposits.len(), pilot[0]);
                        let signature = (deposits, pilot.to_vec());
                        if let Some(single) = &reference { ensure!(&signature == single, "split changed photon deposits or feedback"); }
                        else { reference = Some(signature); }
                    }
                }

                // A four-plane RGBA AOV fits the 48 MiB device's output
                // allowance. Four additional guide planes would displace
                // emitted photons. Exercise both sides of a split delivery.
                for (mib, deferred, aov) in [(64, false, false), (64, true, false),
                                             (48, false, false), (48, true, true)] {
                    r.device_memory = mib << 20;
                    let mut scene = make_scene(18, true, aov)?;
                    let profile = vork_scene::Profile::parse("fixed",
                        br#"{"version":5,"base":"std/path","sampling":{"samples":18,"noise_target":null}}"#)?;
                    scene.apply_settings(profile.resolve(&Default::default())?)?;
                    scene.render.resolution = [128, mib as u32];
                    let mut requested = outputs;
                    requested.path_passes.denoise_guides = deferred;
                    requested.aovs = aov;
                    let mut installed = r.install_with_options(scene, Path::new("."), InstallOptions {
                        readback: requested, ..Default::default()
                    })?;
                    let mut slot = installed.create_frame_slot(&r, ReadbackPrecision::Float)?;
                    assert_eq!(slot.view.direct_accumulate_batch(), (!deferred).then_some(4));
                    let probe = installed.graph.views.entries[installed.graph.views.camera].path_probe.clone();
                    // Observe the GPU closest queue after installation so
                    // the test observer cannot influence admission.
                    r.test_path_launches = Some(std::sync::Mutex::new(crate::graph::TestPathLaunches {
                        max_rays: u32::MAX, ..Default::default()
                    }));
                    let mut reference = None;
                    for (first, end) in [(0, 18), (0, 6), (6, 18)] {
                        slot.sample_window = Some(crate::shot::SampleWindow { first, end, budget: 18, denoise: Some(false) });
                        let frame = installed.render_frame_readback(&r, &mut slot, 1., requested)?.unpack()?;
                        let emitted = std::mem::take(&mut r.test_path_launches.as_ref().unwrap().lock().unwrap().emitted);
                        eprintln!("photons {mib} {deferred} {first} {end} {emitted:?}");
                        assert!(emitted.first().is_some_and(|&n| n > 0 && emitted.iter().all(|&m| n == m)));
                        if first == 0 && end == 18 {
                            reference = Some((frame, emitted[0]));
                            probe.take_photon_launches();
                            continue;
                        }
                        let (full, count) = reference.as_ref().unwrap();
                        assert_eq!(*count, emitted[0]);
                        if first != 0 {
                            use crate::test_linear::assert_linear_eq;
                            assert_linear_eq(full.linear_rgba.as_ref().unwrap(), frame.linear_rgba.as_ref().unwrap());
                            if deferred {
                                assert_linear_eq(full.denoising_albedo.as_ref().unwrap(), frame.denoising_albedo.as_ref().unwrap());
                                assert_linear_eq(full.denoising_normal.as_ref().unwrap(), frame.denoising_normal.as_ref().unwrap());
                            }
                            if aov {
                                assert!(frame.aovs["floor"].pixels.iter().any(|p| p[0] > 0.));
                                assert_linear_eq(&full.aovs["floor"].pixels, &frame.aovs["floor"].pixels);
                            }
                        }
                        let actual = probe.take_photon_launches();
                        assert_eq!(emitted.len(), actual.len());
                        match (first, deferred) {
                            (0, false) => assert_eq!(actual, [(0, 4), (4, 2)]),
                            (0, true) => assert_eq!(actual, [(0, 4), (4, 4)]),
                            (_, false) => assert_eq!(actual, [(6, 2), (8, 4), (12, 4), (16, 2)]),
                            (_, true) => assert_eq!(actual, [(8, 4), (12, 4), (16, 2)]),
                        }
                    }
                    r.test_path_launches = None;
                }
            }
        }
        Ok(())
    }

    /// Sub-megapixel photon-caustic previews allocate 131,072 records (ordinary)
    /// or 262,144 records (dispersive/spectral), never the full 524,288 HD map.
    /// Both capacity searches must charge the same resolution target so a
    /// constrained GPU does not tile or force streaming refill for records the
    /// renderer never allocates (#6264).
    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn preview_photon_admission_matches_allocated_records_without_tiling() -> Result<()> {
        let make_scene = |resolution: [u32; 2], samples: u32, dispersive: bool| -> Result<vork_scene::v2::Scene> {
            let mut glass_inputs = serde_json::json!({
                "base_color": [1.0, 1.0, 1.0],
                "transmission_weight": 1.0,
                "specular_roughness": 0.0,
                "specular_ior": 1.5
            });
            if dispersive {
                glass_inputs["transmission_dispersion_scale"] = serde_json::json!(1.0);
                glass_inputs["transmission_dispersion_abbe_number"] = serde_json::json!(40.0);
            }
            let mut doc = serde_json::json!({
                "version": 2,
                "render": {
                    "resolution": resolution,
                    "background": [0.02, 0.02, 0.03]
                },
                "materials": {
                    "matte": {"inputs": {"base_color": [0.6, 0.6, 0.6], "specular_roughness": 0.9}},
                    "glass": {"inputs": glass_inputs}
                },
                "nodes": [
                    {"type": "camera", "translation": [0.0, 1.5, 3.0], "target": [0.0, 0.0, 0.0]},
                    {"type": "light", "shape": "point", "translation": [0.0, 2.5, 0.2], "radius": 0.03, "energy": 60.0},
                    {"type": "mesh", "name": "floor", "geometry": {"std": "box", "size": [12.0, 0.1, 12.0]}, "translation": [0.0, -0.05, 0.0], "materials": ["matte"]},
                    {"type": "mesh", "name": "glass_sphere", "geometry": {"std": "sphere", "radius": 0.5, "rings": 20, "segments": 36}, "translation": [0.0, 0.6, 0.0], "materials": ["glass"]}
                ]
            });
            vork_std::expand_scene(&mut doc, Path::new("."))?;
            let mut scene = vork_scene::Scene::from_json(&serde_json::to_vec(&doc)?)?;
            let overrides = serde_json::from_value(serde_json::json!({
                "samples": samples, "seed": 11, "denoise": false
            }))?;
            scene.apply_settings(vork_scene::v2::Profile::load("std/path")?.resolve(&overrides)?)?;
            Ok(scene)
        };

        let preview = [960u32, 600u32];
        let pixels = u64::from(preview[0]) * u64::from(preview[1]); // 576,000 (< 1M, > PHOTON_IDS)
        let mut preview_blockers = [0u64; 2];

        for (idx, (label, dispersive)) in [("ordinary", false), ("dispersive", true)].into_iter().enumerate() {
            let mut r = crate::test_renderer()?;
            let native_memory = r.device_memory;
            let mut installed = r.install(make_scene(preview, 1, dispersive)?, Path::new("."))?;
            ensure!(installed.photon_caustics, "{label}: expected photon_caustics=true");
            ensure!(installed.dispersion_only == dispersive, "{label}: expected dispersion_only={dispersive}");

            // Unconstrained single-tile reference and exact allocated pool footprint.
            r.path_pool.clear();
            r.test_path_launches = Some(std::sync::Mutex::new(crate::graph::TestPathLaunches {
                max_rays: u32::MAX, ..Default::default()
            }));
            let mut ref_slot = installed.create_frame_slot(&r, ReadbackPrecision::Float)?;
            let state_bytes = r.path_pool.allocated_bytes("queued path fields");
            let blocker_bytes = r.path_pool.allocated_bytes("queued shadow blocker nodes");
            let transfer_bytes = r.path_pool.allocated_bytes("path surface transfer");
            preview_blockers[idx] = blocker_bytes;
            let ref_out = installed.render_frame(&r, &mut ref_slot, 0.0)?;
            let ref_launches = r.test_path_launches.take().unwrap().into_inner().unwrap();
            let working_set_bytes = state_bytes + blocker_bytes + transfer_bytes + pixels * 4 * 4;
            eprintln!(
                "{label}: ref_launches={:?} state={} MiB blockers={} MiB transfer={} MiB working_set={} MiB (native_mem={} MiB)",
                ref_launches.rays, state_bytes >> 20, blocker_bytes >> 20, transfer_bytes >> 20,
                working_set_bytes >> 20, native_memory >> 20
            );
            ensure!(
                ref_launches.rays == vec![pixels as u32],
                "{label}: unconstrained preview should admit one tile of {pixels} rays, got {:?}",
                ref_launches.rays
            );
            let ref_pixels = ref_out.linear_rgba.context("missing unconstrained pixels")?;

            // Constrained non-streaming admission: 4 MiB above actual working set
            // (17 MiB ordinary / 10 MiB dispersive below the 524K overcharge).
            r.device_memory = (working_set_bytes + (4 << 20)) * 16;
            r.path_pool.clear();
            r.test_path_launches = Some(std::sync::Mutex::new(crate::graph::TestPathLaunches {
                max_rays: u32::MAX, ..Default::default()
            }));
            let mut tiled_slot = installed.create_frame_slot(&r, ReadbackPrecision::Float)?;
            let tiled_out = installed.render_frame(&r, &mut tiled_slot, 0.0)?;
            let tiled_launches = r.test_path_launches.take().unwrap().into_inner().unwrap();
            ensure!(
                tiled_launches.rays == vec![pixels as u32],
                "{label}: constrained non-streaming preview overcharged photon records and split into tiles {:?}",
                tiled_launches.rays
            );
            let tiled_pixels = tiled_out.linear_rgba.context("missing constrained pixels")?;
            crate::test_linear::assert_linear_eq(&tiled_pixels, &ref_pixels);

            // Constrained streaming admission: +8 MiB covers stream's 2 extra planes
            // (~4.4 MiB) with ~3.6 MiB to spare, still well below the 524K overcharge.
            r.device_memory = (working_set_bytes + (8 << 20)) * 16;
            r.path_pool.clear();
            let mut stream_slot = installed.create_frame_slot(&r, ReadbackPrecision::Float)?;
            let stream_admission = stream_slot
                .view
                .steps
                .iter()
                .find_map(crate::graph::Step::path_stream_admission);
            ensure!(
                stream_admission == Some((pixels as u32, false)),
                "{label}: constrained streaming preview overcharged photon records and forced stream refill ({stream_admission:?})"
            );
            let stream_out = installed.render_frame(&r, &mut stream_slot, 0.0)?;
            let stream_pixels = stream_out.linear_rgba.context("missing streaming-check pixels")?;
            crate::test_linear::assert_linear_eq(&stream_pixels, &ref_pixels);
            r.device_memory = native_memory;
        }

        // Dispersive preview allocates 262,144 vs ordinary 131,072 photon records (+7 MiB).
        let expected_delta = u64::from(262_144u32 - 131_072u32)
            * u64::from(vork_slang::registry::PHOTON_RECORD_WORDS)
            * 4;
        ensure!(
            preview_blockers[1].saturating_sub(preview_blockers[0]) == expected_delta,
            "expected dispersive preview blocker buffer to exceed ordinary by {expected_delta} bytes, \
             got ordinary={} dispersive={}",
            preview_blockers[0], preview_blockers[1]
        );

        // HD quality (>= 2M pixels and >= 32 samples) reserves the full PHOTON_IDS map and renders cleanly.
        let r = crate::test_renderer()?;
        let mut hd = r.install(make_scene([1920, 1080], 32, false)?, Path::new("."))?;
        ensure!(hd.photon_caustics, "hd: expected photon_caustics=true");
        let mut hd_slot = hd.create_frame_slot(&r, ReadbackPrecision::Float)?;
        let hd_map_bytes = hd_slot
            .view
            .steps
            .iter()
            .find_map(crate::graph::Step::path_photon_map_bytes)
            .context("hd: frame slot is missing the photon map")?;
        let metadata_bytes = crate::passes::path::photon_map_words(hd.light_plan.capacity(), 0, 0) * 4;
        let record_bytes = hd_map_bytes
            .checked_sub(metadata_bytes)
            .context("hd: photon map is smaller than its metadata")?;
        let expected_record_bytes = u64::from(vork_slang::registry::PHOTON_IDS)
            * u64::from(vork_slang::registry::PHOTON_RECORD_WORDS)
            * 4;
        ensure!(
            record_bytes == expected_record_bytes,
            "hd: photon record storage ({record_bytes} B) differs from PHOTON_IDS records ({expected_record_bytes} B)"
        );
        let hd_out = hd.render_frame(&r, &mut hd_slot, 0.0)?;
        let hd_pixels = hd_out.linear_rgba.context("missing hd pixels")?;
        ensure!(hd_pixels.iter().all(|p| p.iter().all(|c| c.is_finite())), "hd: non-finite pixel");
        Ok(())
    }
}

#[cfg(test)]
fn nested_glass_test_scene() -> Result<vork_scene::v2::Scene> {
    nested_glass_scene(serde_json::json!({"integrator":"path","samples":1,"denoiser":null}))
}

#[cfg(test)]
fn nested_glass_scene(settings: serde_json::Value) -> Result<vork_scene::v2::Scene> {
    let mut input=vork_scene::v2::with_test_settings(include_str!("../tests/fixtures/analytic.json"),include_str!("../tests/presets/analytic-7fefd52a.json"))?;
    input["buffers"].as_object_mut().unwrap().retain(|name,_|name.starts_with("shape_box_"));
    input["geometry"].as_object_mut().unwrap().retain(|name,_|name=="shape_box");
    input["animation"]=serde_json::json!([]);
    input["render"]=serde_json::json!({"resolution":[8,8],"background":[0.4,0.6,0.8],"settings":settings});
    input["materials"]=serde_json::json!({"glass":{"inputs":{"transmission_weight":1,"specular_ior":1,"specular_roughness":0}}});
    input["nodes"]=serde_json::json!([
        {"type":"camera","material":{"program":"std/camera","inputs":{"projection":"ortho","ortho_scale":0.001}}},
        {"type":"light","shape":"environment","color":[0.4,0.6,0.8],"energy":1}
    ]);
    for i in 0..33 {
        let size=2.+i as f32*0.04;
        input["nodes"].as_array_mut().unwrap().push(serde_json::json!({"type":"mesh","name":format!("interior{i}"),"geometry":"shape_box","materials":["glass"],"scale":[size,size,size]}));
    }
    Ok(vork_scene::v2::from_test_value(input)?)
}

#[cfg(test)]
#[test]
#[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
fn animated_ancestor_glass_overlap_follows_instance_time() -> Result<()> {
    use serde_json::json;
    let renderer = crate::test_renderer()?;
    let base = std::path::Path::new(".");
    let mut input = json!({
        "version":2,
        "render":{"resolution":[8,8],"duration":2,"settings":{"integrator":"path","samples":1}},
        "buffers":{
            "origin":{"type":"vec3","data":[[0,0,0]]},
            "positions":{"type":"vec3","data":[[0,0,0],[-4,0,0],[8,0,0]]},
            "phases":{"type":"f32","data":[0,1,-0.0]}
        },
        "materials":{"glass":{"inputs":{"transmission_weight":1}}},
        "nodes":[{"type":"camera","translation":[0,0,8]},
            {"type":"node","name":"rig","children":[
                {"type":"mesh","geometry":{"std":"box"},"materials":["glass"],
                 "instances":{"attributes":{"TRANSLATION":"positions","time_offset":"phases"}}}]}],
        "animation":[{"tracks":[{"path":["nodes","rig","translation"],
            "keys":[[0,[0,0,0]],[1,[4,0,0]]]}]}]
    });
    for subtree in [false, true] {
        if subtree {
            input["nodes"][1]["instances"] = json!({"attributes":{"TRANSLATION":"origin"}});
        }
        let scene = renderer.install(crate::test_scene(input.clone(), base)?, base)?;
        // At time zero the shifted rig cancels the second box's placement.
        // The third stays eight units from the first throughout their shared motion.
        assert_eq!((scene.path_interior_row, scene.path_interior_bound), (2, 2), "subtree={subtree}");
    }
    Ok(())
}

/// The camera inside `shells` nested glass boxes at `resolution`, one sample.
#[cfg(test)]
fn glass_shells_test_scene(shells: usize, resolution: u32) -> Result<vork_scene::v2::Scene> {
    let mut input=vork_scene::v2::with_test_settings(include_str!("../tests/fixtures/analytic.json"),include_str!("../tests/presets/analytic-7fefd52a.json"))?;
    input["buffers"].as_object_mut().unwrap().retain(|name,_|name.starts_with("shape_box_"));
    input["geometry"].as_object_mut().unwrap().retain(|name,_|name=="shape_box");
    input["animation"]=serde_json::json!([]);
    input["render"]=serde_json::json!({"resolution":[resolution,resolution],"background":[0.4,0.6,0.8],"settings":{"integrator":"path","samples":1,"denoiser":null}});
    input["materials"]=serde_json::json!({"glass":{"inputs":{"transmission_weight":1,"specular_ior":1.5,"specular_roughness":0}}});
    input["nodes"]=serde_json::json!([{"type":"camera"},{"type":"light","shape":"environment","color":[0.4,0.6,0.8],"energy":1}]);
    for shell in 0..shells {
        let size=4.+shell as f32;
        input["nodes"].as_array_mut().unwrap().push(serde_json::json!({"type":"mesh","name":format!("shell{shell}"),"geometry":"shape_box","materials":["glass"],"scale":[size,size,size]}));
    }
    Ok(vork_scene::v2::from_test_value(input)?)
}

/// The interior arena reserves one row of the proven overlap per live path,
/// one node per interior. At 1024x1024 and one sample the pool admits 2^20
/// live paths; one shell needs 2^20 nodes (32,768 groups of 1796 bytes), two
/// shells twice that. #4884 reserved a four-node page per path, 131,072
/// groups (235 MB) whatever the overlap: +252 MiB on every glass scene.
#[cfg(test)]
#[test]
#[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
fn interior_arena_reserves_the_proven_overlap_per_live_path() -> Result<()> {
    let r = crate::test_renderer()?;
    let header = 4 * u64::from(vork_slang::registry::SHADER_DIAGNOSTICS_WORDS) + 8;
    for (shells, groups) in [(1, 32_768u64), (2, 65_536)] {
        let scene = r.install(glass_shells_test_scene(shells, 1024)?, std::path::Path::new("."))?;
        let slot = scene.create_frame_slot(&r, ReadbackPrecision::Float)?;
        assert_eq!(slot.materials.as_ref().unwrap().shader_errors.size(), header + groups * 1796,
            "{shells} nested shells around every live path");
    }
    Ok(())
}

#[cfg(test)]
#[test]
#[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
fn tiny_dielectric_arena_tiles_nested_glass_without_replay() -> Result<()> {
    let mut r = crate::test_renderer()?;
    r.reference_transport_bounces = Some(64);
    r.reference_transparent_bounces = Some(64);
    let scene = r.install(nested_glass_test_scene()?, std::path::Path::new("."))?;
    let copies = crate::passes::path::interior_copies(&scene).context("staged glass needs interior rows")?;
    assert_eq!(scene.staged_interior_row(), 33);
    // Two bitmap groups hold 64 descriptors per copy, enough for just one of
    // the 64 paths inside the 33 shells. The cap bounds the final allocation
    // whatever the views reserve; a fresh pool keeps a larger arena out.
    let small_bytes = crate::materials::boundary_arena::bytes(64 * copies);
    r.dielectric_arena_cap = Some(small_bytes);
    r.path_pool.clear();
    let mut small = scene.create_frame_slot(&r, ReadbackPrecision::Float)?;
    assert_eq!(small.materials.as_ref().unwrap().shader_errors.size(), small_bytes);
    // One submit and one collect. Collection returns an error on any redo.
    small.submit(&scene, &r, 0.)?;
    let split = small.collect(&r)?.linear_rgba.unwrap();
    r.dielectric_arena_cap = None;
    r.path_pool.clear();
    let mut large = scene.create_frame_slot(&r, ReadbackPrecision::Float)?;
    assert!(large.materials.as_ref().unwrap().shader_errors.size() > small_bytes, "the uncapped arena must hold more paths");
    large.submit(&scene, &r, 0.)?;
    let whole = large.collect(&r)?.linear_rgba.unwrap();
    crate::test_linear::assert_linear_eq(&split, &whole);
    for pixel in split {
        for (value, expected) in pixel.iter().zip([0.4, 0.6, 0.8]) {
            assert!((value - expected).abs() < 0.004, "nested glass transport: {pixel:?}");
        }
    }
    Ok(())
}

/// A staged row narrower than its proven bound fills inside the 33 shells.
/// Collection widens it fourfold toward the bound, growing the arena while it
/// can; at the binding limit only the row widens, so fewer paths run at once.
/// No path is cut short: the picture matches a render whose rows were proven
/// from the start, in every RGBA channel. A row wider than the whole arena
/// refuses before any work, and widening stops at the widest row the largest
/// arena holds, refusing only when that row fills.
#[cfg(test)]
#[test]
#[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
fn narrow_interior_rows_widen_to_their_bound() -> Result<()> {
    let mut r = crate::test_renderer()?;
    r.reference_transport_bounces = Some(64);
    r.reference_transparent_bounces = Some(64);
    let mut scene = r.install(nested_glass_test_scene()?, std::path::Path::new("."))?;
    assert_eq!((scene.path_interior_row, scene.path_interior_bound), (33, 33));
    let copies = crate::passes::path::interior_copies(&scene).context("staged glass needs interior rows")?;
    let arena = crate::materials::boundary_arena::bytes;
    // Each capped case caps the final allocation and starts from a fresh pool,
    // whose buffers are otherwise reused at their own (larger) size.
    let capped_slot = |r: &mut Renderer, scene: &InstalledScene, cap: u64| -> Result<FrameSlot> {
        r.dielectric_arena_cap = Some(cap);
        r.path_pool.clear();
        let slot = scene.create_frame_slot(r, ReadbackPrecision::Float)?;
        assert_eq!(slot.materials.as_ref().context("staged glass needs the arena")?.shader_errors.size(), cap);
        Ok(slot)
    };
    let refusal = |result: Result<crate::FrameOutput>, what: &str| -> Result<String> {
        Ok(format!("{:#}", result.err().with_context(|| format!("{what} was admitted"))?))
    };
    // One 33-descriptor row cannot fit in 32 per copy: recording (when the
    // slot is created or submitted) refuses before tracing.
    let traced = capped_slot(&mut r, &scene, arena(32 * copies)).and_then(|mut tiny| {
        tiny.submit(&scene, &r, 0.)?;
        tiny.collect(&r)
    });
    let receipt = refusal(traced, "a 33-descriptor row in a 32-descriptor arena")?;
    assert!(receipt.contains("one path's dielectric interiors exceeds"), "{receipt}");
    r.dielectric_arena_cap = None;
    r.path_pool.clear();
    let reference = {
        let mut slot = scene.create_frame_slot(&r, ReadbackPrecision::Float)?;
        scene.render_frame(&r, &mut slot, 0.)?.linear_rgba.context("missing image")?
    };
    // As if the shells were open: the row starts below the bound. With the
    // arena at its cap, collection widens only the row.
    scene.path_interior_row = 4;
    // The row-4 request itself, not a larger pooled arena from the reference.
    r.path_pool.clear();
    let full = {
        let slot = scene.create_frame_slot(&r, ReadbackPrecision::Float)?;
        slot.materials.as_ref().context("staged glass needs the arena")?.shader_errors.size()
    };
    let mut capped = capped_slot(&mut r, &scene, full)?;
    capped.submit(&scene, &r, 0.)?;
    // The ceiling counts the copies the recording admitted with.
    assert_eq!(capped.materials.as_ref().context("staged glass needs the arena")?.interior_copies(), copies);
    let redo = capped.collect(&r).err().context("a full interior row was accepted")?.downcast::<FrameRedo>()?.0;
    assert_eq!((redo.path_interior_row, redo.dielectric_spill), (16, 0), "{redo:?}");
    drop(capped);
    // The retry under a cap of two groups per copy: the 33-descriptor row
    // fits one path at a time, so the rows widen to the bound and the frame
    // completes by tiling down, matching the reference in every channel.
    let mut slot = capped_slot(&mut r, &scene, arena(64 * copies))?;
    let image = scene.render_frame(&r, &mut slot, 0.)?.linear_rgba.context("missing image")?;
    assert_eq!(scene.staged_interior_row(), 33);
    crate::test_linear::assert_linear_eq(&image, &reference);
    drop(slot);
    // One group per copy holds 32 descriptors: widening stops at 32 instead
    // of asking for the 33 the arena cannot bind, and that full row refuses.
    scene.path_interior_row = 4;
    scene.reservations.path_interior_row = 0;
    let mut slot = capped_slot(&mut r, &scene, arena(32 * copies))?;
    let receipt = refusal(scene.render_frame(&r, &mut slot, 0.), "a 33-solid path in a 32-descriptor arena")?;
    assert!(receipt.contains("more than 32 descriptors"), "{receipt}");
    assert_eq!(scene.staged_interior_row(), 32);
    r.dielectric_arena_cap = None;
    Ok(())
}

/// The nested shells in raster with ray refraction. Raster interior lists
/// still claim individual descriptors from the shared bitmap heap.
#[cfg(test)]
fn nested_glass_raster_scene() -> Result<vork_scene::v2::Scene> {
    nested_glass_scene(serde_json::json!({"integrator":"raster","refraction":"ray","samples":1,"denoiser":null}))
}

/// An empty raster heap fails every spilled interior. Collection grows the
/// reservation and replays the exposure, and a slot created before the
/// growth recovers on its own next frame. Both match a render whose initial
/// heap was large enough. (Raster ends these 33-shell camera paths before
/// they leave the shells, so the picture is not the analytic background.)
#[cfg(test)]
#[test]
#[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
fn raster_dielectric_arena_exhaustion_grows_and_recovers_an_existing_slot() -> Result<()> {
    let r = crate::test_renderer()?;
    if !r.device.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY) {return Ok(());}
    let reference = {
        let mut scene = r.install(nested_glass_raster_scene()?, std::path::Path::new("."))?;
        let mut slot = scene.create_frame_slot(&r, ReadbackPrecision::Float)?;
        let initial = scene.reservations.dielectric_spill;
        let image = scene.render_frame(&r, &mut slot, 0.)?.linear_rgba.context("missing image")?;
        assert_eq!(scene.reservations.dielectric_spill, initial, "the reference must not need growth");
        image
    };
    let mut scene = r.install(nested_glass_raster_scene()?, std::path::Path::new("."))?;
    let mut frame = scene.create_frame_slot(&r, ReadbackPrecision::Float)?;
    let mut older_slot = scene.create_frame_slot(&r, ReadbackPrecision::Float)?;
    // Publish an empty arena directory without lying about device limits.
    for slot in [&frame, &older_slot] {
        let heap = &slot.materials.as_ref().context("raster nested glass needs the spill arena")?.shader_errors;
        r.queue.write_buffer(heap, crate::materials::SHADER_DIAGNOSTICS_BYTES, &0u32.to_le_bytes());
    }
    let initial_bytes = frame.materials.as_ref().unwrap().shader_errors.size();
    let result = scene.render_frame(&r, &mut frame, 0.)?;
    assert!(scene.reservations.dielectric_spill > initial_bytes, "exhausted storage was silently accepted");
    let later = scene.render_frame(&r, &mut older_slot, 0.)?;
    for image in [result.linear_rgba.context("missing image")?, later.linear_rgba.context("missing image")?] {
        crate::test_linear::assert_linear_eq(&image, &reference);
    }
    Ok(())
}

/// One bitmap group with growth disallowed: real contention exhausts it, and
/// collection reports the capacity receipt with its failed insertions.
#[cfg(test)]
#[test]
#[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
fn raster_dielectric_capped_arena_reports_failed_allocations() -> Result<()> {
    let mut r = crate::test_renderer()?;
    if !r.device.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY) {return Ok(());}
    let mut scene = r.install(nested_glass_raster_scene()?, std::path::Path::new("."))?;
    let mut capped = scene.create_frame_slot(&r, ReadbackPrecision::Float)?;
    let heap = &capped.materials.as_ref().context("raster nested glass needs the spill arena")?.shader_errors;
    r.dielectric_arena_cap = Some(heap.size());
    r.queue.write_buffer(heap, crate::materials::SHADER_DIAGNOSTICS_BYTES, &1u32.to_le_bytes());
    let error = scene.render_frame(&r, &mut capped, 0.).err().context("a full one-group arena must refuse the frame")?;
    let receipt = format!("{error:#}");
    assert!(receipt.contains("dielectric interior spill arena"), "{receipt}");
    let prefix = receipt.split_once(" failed interior insertions)").context(receipt.clone())?.0;
    let failures: u32 = prefix.rsplit_once('(').context(receipt.clone())?.1.parse()?;
    assert!(failures > 0, "{receipt}");
    let _ = writeln!(std::io::stderr(), "{receipt}");
    Ok(())
}

/// What a frame's shader diagnostics ask of collection, read from word 0 and
/// LOOP_SITE_WORD. An exhausted bounded loop names itself in its own word,
/// whichever code won the shared maximum (a concurrent spill overflow
/// outranks LOOP_EXHAUSTED there), and outranks a spill retry: growing the
/// arena cannot finish the walk, so a replay would only repeat it.
#[derive(Debug, PartialEq)]
enum ShaderVerdict<E> { Clean, Colour(ProvisionalColour), Loop(u32), Grow(Reservations), Failure(E) }
impl<E> ShaderVerdict<E> {
    fn permits_replay(&self) -> bool {
        matches!(self, Self::Clean | Self::Colour(_) | Self::Grow(_))
    }
}

#[derive(Debug, Copy, Clone, PartialEq)]
enum ProvisionalColour {
    Radiance,
    Display,
}
impl std::fmt::Display for ProvisionalColour {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Radiance => "non-finite scene-linear radiance; frame refused",
            Self::Display => crate::display_program::NONFINITE,
        })
    }
}
impl std::error::Error for ProvisionalColour {}
impl ProvisionalColour {
    fn refusal(self) -> anyhow::Error {
        anyhow::Error::new(self).context(FrameRefused(self.to_string()))
    }
}
fn environment_refusal() -> anyhow::Error {
    crate::failure::scene(FrameRefused("environment radiance must be finite and nonnegative; fix the environment program; frame refused; see vork help upgrade".into()).into())
}

fn placement_refusal(code: u32) -> anyhow::Error {
    crate::failure::scene(anyhow::anyhow!("computed placement rejected: {}{}{}",
        if code&1!=0 {"live count exceeds installed capacity; "} else {""},
        if code&4!=0 {"duplicate instance identities in the live prefix; "} else {""},
        if code&2!=0 {"nonfinite translation/scale or invalid unit rotation"} else {""}))
}

#[allow(clippy::too_many_arguments)]
fn shader_verdict<E>(
    code: u32,
    loop_site: u32,
    budget_site: u32,
    interior_growth: Option<Reservations>,
    coverage_growth: Option<Reservations>,
    budget_growth: Option<Option<Reservations>>,
    budget_failure: impl FnOnce() -> E,
    failure: impl FnOnce(u32) -> E,
) -> ShaderVerdict<E> {
    if loop_site != 0 { return ShaderVerdict::Loop(loop_site); }
    let primary_growth = match code {
        constants::PATH_BOUNDARY_OVERFLOW => match interior_growth {
            Some(growth) => Some(growth),
            None => return ShaderVerdict::Failure(failure(code)),
        },
        vork_slang::registry::COVERAGE_ID_POOL_EXHAUSTED => match coverage_growth {
            Some(growth) => Some(growth),
            None => return ShaderVerdict::Failure(failure(code)),
        },
        0
        | vork_slang::registry::RAY_QUERY_BUDGET_EXHAUSTED
        | vork_slang::registry::RADIANCE_NONFINITE
        | vork_slang::registry::DISPLAY_NONFINITE => None,
        code => return ShaderVerdict::Failure(failure(code)),
    };
    let ray_growth = if budget_site != 0 {
        match budget_growth.unwrap_or(None) {
            Some(growth) => Some(growth),
            None => return ShaderVerdict::Failure(budget_failure()),
        }
    } else {
        None
    };
    if let Some(growth) = match (primary_growth, ray_growth) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (Some(a), None) | (None, Some(a)) => Some(a),
        (None, None) => None,
    } {
        return ShaderVerdict::Grow(growth);
    }
    match code {
        0 => ShaderVerdict::Clean,
        vork_slang::registry::RADIANCE_NONFINITE => ShaderVerdict::Colour(ProvisionalColour::Radiance),
        vork_slang::registry::DISPLAY_NONFINITE => ShaderVerdict::Colour(ProvisionalColour::Display),
        vork_slang::registry::RAY_QUERY_BUDGET_EXHAUSTED => ShaderVerdict::Failure(budget_failure()),
        code => ShaderVerdict::Failure(failure(code)),
    }
}

/// Immutable object-row ownership, shared by all in-flight slots. Build an
/// authored address only when the GPU reports an exhausted continuation.
#[derive(Default)]
pub(crate) struct TransmissionNodes {
    pub(crate) owners: std::collections::HashMap<u32, usize>,
    pub(crate) labels: std::sync::Arc<AuthoredNodeLabels>,
    /// Active `(transparent/submerged, solid)` Path crossing limits.
    pub(crate) crossing_limits: Option<(u32, u32)>,
}

impl TransmissionNodes {
    fn report_crossing(&self, object: u32, frame: u32) {
        let (requested, example) = self.witness(object, frame);
        let dropped = match self.crossing_limits {
            Some((transparent, solid)) => format!(
                "warning: Path reached a crossing limit on frame {frame} at {example} \
                 (internal {transparent}-crossing per-path limit for cutouts, thin transparent sheets, and submerged lower-priority overlapping dielectric boundaries; \
                 {solid}-crossing solid limit from min(secondary.bounces, secondary.transmission.bounces) for straight/matched solid dielectric crossings); \
                 light beyond the limit was omitted; reduce overlapping transparent/submerged layers or grazing crossings, or raise secondary.bounces and secondary.transmission.bounces for stacked solid glass"
            ),
            None => format!(
                "warning: Path reached its transparent crossing limit on frame {frame} at {example}; \
                 light beyond the limit was omitted; reduce overlapping transparent layers"
            ),
        };
        crate::warnings::dropped("transparent_crossing_limit", requested, dropped);
    }

    fn witness(&self, object: u32, frame: u32) -> (serde_json::Value, String) {
        let node = self.owners.get(&object).map(|&index| self.labels.label(index));
        match node {
            Some(node) => (serde_json::json!({"node": node, "frame": frame}), format!("node {node:?}")),
            None => (serde_json::json!({"node": null, "frame": frame, "object_row": object}), format!("unresolved object row {object}")),
        }
    }

    fn report_reflection_continuation(&self, object: u32, frame: u32) {
        let (requested, example) = self.witness(object, frame);
        let limit = vork_slang::registry::REFLECTION_WAVEFRONT_CONTINUE_ROUNDS;
        crate::warnings::dropped(
            "reflection_continuation_limit",
            requested,
            format!(
                "warning: secondary reflections exhausted the {limit}-round straight-transmitting continuation limit on frame {frame} at {example}; \
                 light beyond the limit was omitted; reduce stacked transparent surfaces seen in reflections or render with std/path"
            ),
        );
    }

    fn report(&self, object: u32, frame: u32) {
        let (requested, example) = self.witness(object, frame);
        crate::warnings::dropped("transmission_continuation_budget", requested,
            format!("warning: solid transmission exhausted the internal continuation budget on frame {frame}; one affected instance belongs to {example}; simplify glass geometry"));
    }
}

#[cfg(test)]
mod shader_verdict_tests {
    use super::{ShaderVerdict, shader_verdict};
    use vork_slang::registry::{LOOP_EXHAUSTED, LOOP_SITE_GI_CANDIDATES, PATH_BOUNDARY_OVERFLOW};
    #[test]
    fn warning_labels_resolve_wide_unnamed_sibling_groups() {
        let siblings = 1024;
        let labels = super::AuthoredNodeLabels::new(2..siblings + 2, |i| {
            ((i >= 2).then_some(1), "")
        });
        for i in 0..siblings {
            assert_eq!(labels.label(i + 2), format!("nodes[1].children[{i}]"));
        }
    }

    #[test]
    fn warning_labels_count_unreported_siblings_at_each_depth() {
        let tree = [(None, ""), (None, "assembly"), (Some(1), ""), (Some(1), "part"),
            (Some(3), "prior"), (Some(3), ""), (None, "")];
        let labels = super::AuthoredNodeLabels::new([3, 5, 6, 5].into_iter(), |i| tree[i]);
        assert_eq!(labels.label(3), "part");
        assert_eq!(labels.label(5), "nodes[1].children[1].children[1]");
        assert_eq!(labels.label(6), "nodes[2]");
    }

    #[test]
    fn both_gpu_warnings_identify_the_same_unnamed_node() {
        let tree = [(None, "parent"), (Some(0), "other"), (Some(0), "")];
        let labels = std::sync::Arc::new(super::AuthoredNodeLabels::new([2].into_iter(), |i| tree[i]));
        let transmission = super::TransmissionNodes { owners: [(19, 2)].into(), labels: labels.clone(), crossing_limits: None };
        let normals = super::AuthoredNormalWarnings {
            rows: vec![super::AuthoredNormalRow {
                row: 36, node: 2,
                material: super::AuthoredNormalMaterial { name: "wood".into(), program: "grain".into() }.into(),
            }],
            labels,
        };
        let collector = crate::warnings::Collector::quiet();
        let _scope = collector.enter();
        transmission.report(19, 0);
        normals.report(&[0, 1 << 4]);
        let warnings = collector.snapshot();
        assert_eq!(warnings[0].requested["node"], "nodes[0].children[1]");
        assert_eq!(warnings[1].requested["object"], warnings[0].requested["node"]);
    }

    #[test]
    fn transmission_exhaustion_records_the_authored_node() {
        let collector = crate::warnings::Collector::quiet();
        let _scope = collector.enter();
        let owners = [(55,0), (56,0), (60,1), (61,3), (62,3)];
        let tree = [(None, "Cabinet glass"), (None, "Watch crystal"), (Some(0), ""), (Some(0), "")];
        let labels = super::AuthoredNodeLabels::new(owners.iter().map(|&(_, node)| node), |i| tree[i]);
        let nodes = super::TransmissionNodes { owners: owners.into_iter().collect(), labels: labels.into(), crossing_limits: None };
        for object in [55, 56, 60] { nodes.report(object, 3); }
        nodes.report(55, 4);
        nodes.report(61, 4);
        nodes.report(80, 4);
        let warnings = collector.snapshot();
        assert_eq!(warnings.len(), 5);
        assert_eq!(warnings[0].requested, serde_json::json!({"node":"Cabinet glass", "frame":3}));
        assert!(warnings[0].dropped.contains("Cabinet glass"));
        assert_eq!(warnings[1].requested["node"], "Watch crystal");
        assert_eq!(warnings[2].requested, serde_json::json!({"node":"Cabinet glass", "frame":4}));
        assert_eq!(warnings[3].requested["node"], "nodes[0].children[1]");
        assert_eq!(warnings[4].requested, serde_json::json!({"node":null, "frame":4, "object_row":80}));
    }

    #[test]
    fn crossing_limit_warning_clarifies_transparent_submerged_and_solid_limits() {
        let collector = crate::warnings::Collector::quiet();
        let _scope = collector.enter();
        let labels = super::AuthoredNodeLabels::new([0].into_iter(), |_| (None, "wine_liquid"));
        let transparent = vork_scene::v2::PathBounces::TRANSPARENT_CROSSING_LIMIT;
        let nodes = super::TransmissionNodes {
            owners: [(7, 0)].into(),
            labels: labels.into(),
            crossing_limits: Some((transparent, 12)),
        };
        nodes.report_crossing(7, 3);
        let warnings = collector.snapshot();
        assert_eq!(warnings.len(), 1);
        assert_eq!(warnings[0].code, "transparent_crossing_limit");
        assert_eq!(warnings[0].requested, serde_json::json!({"node": "wine_liquid", "frame": 3}));
        assert!(warnings[0].dropped.contains(&format!("{transparent}-crossing")), "{}", warnings[0].dropped);
        assert!(warnings[0].dropped.contains("submerged lower-priority overlapping dielectric boundaries"), "{}", warnings[0].dropped);
        assert!(warnings[0].dropped.contains("12-crossing solid limit from min(secondary.bounces, secondary.transmission.bounces)"), "{}", warnings[0].dropped);
    }

    #[test]
    fn reflection_continuation_limit_warning_names_limit_and_node() {
        let collector = crate::warnings::Collector::quiet();
        let _scope = collector.enter();
        let labels = super::AuthoredNodeLabels::new([0].into_iter(), |_| (None, "pane_8"));
        let nodes = super::TransmissionNodes {
            owners: [(11, 0)].into(),
            labels: labels.into(),
            crossing_limits: None,
        };
        nodes.report_reflection_continuation(11, 2);
        let warnings = collector.snapshot();
        assert_eq!(warnings.len(), 1);
        assert_eq!(warnings[0].code, "reflection_continuation_limit");
        assert_eq!(warnings[0].requested, serde_json::json!({"node": "pane_8", "frame": 2}));
        let limit = vork_slang::registry::REFLECTION_WAVEFRONT_CONTINUE_ROUNDS;
        assert!(warnings[0].dropped.contains(&format!("{limit}-round")), "{}", warnings[0].dropped);
        assert!(warnings[0].dropped.contains("pane_8"), "{}", warnings[0].dropped);
    }
    #[test]
    fn loop_site_outranks_a_concurrent_spill_and_names_the_loop() {
        use vork_slang::registry::{COVERAGE_ID_POOL_EXHAUSTED, IMPLICIT_INVALID, RADIANCE_NONFINITE, RAY_QUERY_BUDGET_EXHAUSTED};
        let spill = super::Reservations { dielectric_spill: 1 << 20, ..Default::default() };
        let ray_budget = super::Reservations { ray_query_candidates: 262_144, ..Default::default() };
        let coverage = super::Reservations { coverage_nodes: 1024, ..Default::default() };
        // Overflow won word 0, but a structural loop also exhausted: refuse by name, no replay.
        assert_eq!(shader_verdict(PATH_BOUNDARY_OVERFLOW, LOOP_SITE_GI_CANDIDATES, 0, Some(spill), None, None, || 99, |code| code),
            ShaderVerdict::Loop(LOOP_SITE_GI_CANDIDATES));
        assert_eq!(shader_verdict(LOOP_EXHAUSTED, LOOP_SITE_GI_CANDIDATES, LOOP_SITE_GI_CANDIDATES, None, None, Some(Some(ray_budget)), || 99, |code| code),
            ShaderVerdict::Loop(LOOP_SITE_GI_CANDIDATES));
        // Ray-query budget exhaustion grows and replays, outranking provisional radiance errors
        // and merging with concurrent spill or coverage growth.
        assert_eq!(shader_verdict(RAY_QUERY_BUDGET_EXHAUSTED, 0, LOOP_SITE_GI_CANDIDATES, None, None, Some(Some(ray_budget)), || 99, |code| code),
            ShaderVerdict::Grow(ray_budget));
        assert_eq!(shader_verdict(RADIANCE_NONFINITE, 0, LOOP_SITE_GI_CANDIDATES, None, None, Some(Some(ray_budget)), || 99, |code| code),
            ShaderVerdict::Grow(ray_budget));
        assert_eq!(shader_verdict(PATH_BOUNDARY_OVERFLOW, 0, LOOP_SITE_GI_CANDIDATES, Some(spill), None, Some(Some(ray_budget)), || 99, |code| code),
            ShaderVerdict::Grow(spill.max(ray_budget)));
        assert_eq!(shader_verdict(COVERAGE_ID_POOL_EXHAUSTED, 0, LOOP_SITE_GI_CANDIDATES, None, Some(coverage), Some(Some(ray_budget)), || 99, |code| code),
            ShaderVerdict::Grow(coverage.max(ray_budget)));
        // Independent failure still outranks ray-query budget exhaustion.
        assert_eq!(shader_verdict(IMPLICIT_INVALID, 0, LOOP_SITE_GI_CANDIDATES, None, None, Some(Some(ray_budget)), || 99, |code| code),
            ShaderVerdict::Failure(IMPLICIT_INVALID));
        // Ray-query budget exhaustion at its explicit replay ceiling refuses with work-budget refusal.
        assert_eq!(shader_verdict(RAY_QUERY_BUDGET_EXHAUSTED, 0, LOOP_SITE_GI_CANDIDATES, None, None, Some(None), || 99, |code| code),
            ShaderVerdict::Failure(99));
        assert_eq!(shader_verdict(PATH_BOUNDARY_OVERFLOW, 0, 0, Some(spill), None, None, || 99, |code| code), ShaderVerdict::Grow(spill));
        assert_eq!(shader_verdict(PATH_BOUNDARY_OVERFLOW, 0, 0, None, None, None, || 99, |code| code), ShaderVerdict::Failure(PATH_BOUNDARY_OVERFLOW));
        assert_eq!(shader_verdict(0, 0, 0, None, None, None, || 99, |code| code), ShaderVerdict::Clean);
    }

    #[test]
    fn ray_query_budget_refusal_reports_low_diversity_only_as_diagnostic_evidence() {
        let high = super::RayQueryBudgetExhaustion::refusal(LOOP_SITE_GI_CANDIDATES, 65_536, false);
        assert!(super::is_loop_exhaustion(&high));
        assert_eq!(crate::failure::exit_code(&high), 3);
        let high_msg = format!("{high:#}");
        assert!(high_msg.contains("work budget") && high_msg.contains("65536 candidates") && !high_msg.contains("low candidate diversity"), "{high_msg}");

        let low = super::RayQueryBudgetExhaustion::refusal(LOOP_SITE_GI_CANDIDATES, 65_536, true);
        assert!(super::is_loop_exhaustion(&low));
        assert_eq!(crate::failure::exit_code(&low), 3);
        let low_msg = format!("{low:#}");
        assert!(low_msg.contains("work budget") && low_msg.contains("65536 candidates") && low_msg.contains("low candidate diversity"), "{low_msg}");

        let structural = super::LoopExhaustion::refusal(LOOP_SITE_GI_CANDIDATES);
        assert!(super::is_loop_exhaustion(&structural));
    }
}

// The callback transfers ownership of a successful map. If validation exits early,
// dropping the receiver releases maps already delivered and any that complete later.
struct MappedReceipt(wgpu::Buffer);

#[derive(Clone, Copy)]
enum CollectionPurpose {
    Deliver,
    DrainForReplay { independent: bool },
}
impl CollectionPurpose {
    fn depends_on(self, frame: u64, producer: u64, demand: &Reservations) -> bool {
        match self {
            // Growing the shared probe dictionary invalidates even a slot
            // whose render images are otherwise independent (redo_frame).
            Self::DrainForReplay { independent: true } => producer == frame || (producer < frame && demand.probe_pages != 0),
            Self::Deliver | Self::DrainForReplay { independent: false } => producer <= frame,
        }
    }
}
type ReceiptMap = mpsc::Receiver<std::result::Result<MappedReceipt, wgpu::BufferAsyncError>>;

impl MappedReceipt {
    fn request(buffer: wgpu::Buffer) -> ReceiptMap {
        let (tx, rx) = mpsc::channel();
        let mapped = buffer.clone();
        buffer.map_async(wgpu::MapMode::Read, .., move |result| {
            let _ = tx.send(result.map(|()| Self(mapped)));
        });
        rx
    }
}

impl Drop for MappedReceipt {
    fn drop(&mut self) { self.0.unmap(); }
}

// Receipt append order need not match queue order across frame slots.
fn wait_publication_submissions<T>(submissions: Vec<T>, mut wait: impl FnMut(T) -> Result<()>) -> Result<()> {
    for submission in submissions { wait(submission)?; }
    Ok(())
}

#[cfg(test)]
mod publication_wait_tests {
    use super::wait_publication_submissions;
    #[test]
    fn concurrent_submitters_publish_receipts_in_reverse_queue_order() {
        let receipts = std::sync::Mutex::new(Vec::new());
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            let receipts = &receipts;
            scope.spawn(move || {
                // Submission 1 pauses before publishing its receipt.
                rx.recv().unwrap();
                receipts.lock().unwrap().push(1);
            });
            scope.spawn(|| {
                receipts.lock().unwrap().push(2);
                tx.send(()).unwrap();
            });
        });
        let receipts = receipts.into_inner().unwrap();
        assert_eq!(receipts, [2, 1]);
        let mut completed = 0;
        wait_publication_submissions(receipts, |index| {
            completed = completed.max(index);
            Ok(())
        }).unwrap();
        assert_eq!(completed, 2, "all mapped receipts must be covered before receiving callbacks");
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires supported staged GPU and pinned Slang; set VORK_GPU_TESTS=1"]
fn medium_paths_return_dielectric_pages_after_sampling() -> Result<()> {
    let r = crate::test_renderer()?;
    let mut input: serde_json::Value = serde_json::from_str(include_str!("../tests/fixtures/analytic.json"))?;
    input["buffers"].as_object_mut().unwrap().retain(|name, _| name.starts_with("shape_box_"));
    input["geometry"].as_object_mut().unwrap().retain(|name, _| name == "shape_box");
    input["animation"] = serde_json::json!([]);
    input["render"] = serde_json::json!({"resolution":[8,8],"settings":{"integrator":"path","samples":8,"denoiser":null}});
    input["programs"] = serde_json::json!({"fog":{"source":
        "import vork; struct Inputs {}; MediumCoefficients medium(MediumContext ctx, Inputs inputs) {MediumCoefficients m={}; m.scattering=float3(4.); m.absorption=float3(4.); return m;}"
    }});
    input["materials"] = serde_json::json!({
        "glass":{"inputs":{"transmission_weight":1,"specular_roughness":0}},
        "fog":{"program":"fog"}
    });
    input["nodes"] = serde_json::json!([
        {"type":"camera","material":{"program":"std/camera","inputs":{"projection":"ortho","ortho_scale":0.1}}},
        {"type":"mesh","geometry":"shape_box","materials":["glass"],"scale":[20,20,20]},
        {"type":"mesh","geometry":"shape_box","materials":["fog"],"scale":[19,19,19]}
    ]);
    let mut scene = r.install(vork_scene::v2::from_test_value(input)?, std::path::Path::new("."))?;
    assert_dielectric_pages_returned(&r, &mut scene, 8, &[0.])
}

#[cfg(test)]
#[test]
#[ignore = "requires supported staged GPU and pinned Slang; set VORK_GPU_TESTS=1"]
fn nested_glass_returns_dielectric_pages_across_frames() -> Result<()> {
    let mut r = crate::test_renderer()?;
    // End the path while the camera is still inside the nested shells.
    r.reference_transport_bounces = Some(1);
    let mut scene = r.install(nested_glass_test_scene()?, std::path::Path::new("."))?;
    assert_dielectric_pages_returned(&r, &mut scene, 1, &[0., 1. / 24.])
}

#[cfg(test)]
fn assert_dielectric_pages_returned(r: &Renderer, scene: &mut InstalledScene, samples: usize, times: &[f32]) -> Result<()> {
    let mut frame = scene.create_frame_slot(r, ReadbackPrecision::Float)?;
    let heap = &frame.materials.as_ref().unwrap().shader_errors;
    let groups = crate::materials::boundary_arena::groups(heap.size());
    // The header and bitmap, copied from just after the shader diagnostics.
    let stride = crate::materials::boundary_arena::bitmap(heap.size()).end - crate::materials::SHADER_DIAGNOSTICS_BYTES;
    let snapshots = crate::gpu_memory::buffer(&r.device, &wgpu::BufferDescriptor {
        label: Some("dielectric allocation cursor and bitmap after each sample pass"),
        size: stride * scene.plan.samples,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    frame.spill_page_snapshots = Some((snapshots.clone(), stride));
    let mut cursor = 0;
    for &time in times {
        let frame_start = cursor;
        let output = scene.render_frame(r, &mut frame, time)?;
        assert_eq!(output.timing.path_kernel, Some("staged path engine"));
        assert_eq!(frame.view.sample_count, samples);

        let (tx, rx) = std::sync::mpsc::channel();
        snapshots.map_async(wgpu::MapMode::Read, .., move |result| { let _ = tx.send(result); });
        r.wait(None)?;
        rx.recv()??;
        let mapped = snapshots.get_mapped_range(..);
        for (pass, snapshot) in mapped.chunks_exact(stride as usize).take(frame.view.sample_count).enumerate() {
            let words: &[u32] = bytemuck::cast_slice(snapshot);
            assert_eq!(u64::from(words[0]), groups, "missing allocator snapshot for pass {pass}");
            let allocated = words[1] - cursor;
            let live_entries: u32 = words[2..].iter().map(|bits| bits.count_ones()).sum();
            assert_eq!(live_entries, 0, "pass {pass} retained dielectric entries after film");
            // All reservations in this small scene succeed. An empty bitmap at
            // consecutive pass ends means every allocation in between was released.
            eprintln!("pass {pass}: allocated={allocated} released={allocated} live=0");
            cursor = words[1];
        }
        assert_eq!(cursor, frame_start, "staged transport used the shared bitmap allocator");
        drop(mapped);
        snapshots.unmap();
    }
    Ok(())
}

/// Fault injection for the bounded-loop reporter (loop_bound.slang): a walk of
/// exactly `limit` elements finishes without a diagnostic; one element more
/// stops after `limit` bodies and records the loop code and the site, which the
/// host names.
#[cfg(test)]
#[test]
#[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
fn loop_bound_reports_exhaustion_by_site() -> Result<()> {
    use vork_slang::registry::{LOOP_EXHAUSTED, LOOP_SITES, LOOP_SITE_WORD, SHADER_DIAGNOSTICS_WORDS};
    let r = crate::test_renderer()?;
    let d = &r.device;
    // The kernel's own diagnostics replace the material binding group.
    let bindings = "import vork_constants;\n[[vk::binding(1,0)]] public RWStructuredBuffer<uint> shader_errors : register(u1);\n";
    let source = r#"
import vork_constants;
import loop_bound;
import mesh_exit;
import implicit_cell;
import light_tree;
import environment_proposal;
[[vk::binding(2,0)]] StructuredBuffer<LightTreeNode> tree_nodes : register(t2);
[[vk::binding(3,0)]] StructuredBuffer<uint> cdf : register(t3);
[[vk::binding(0,0)]] RWStructuredBuffer<uint> walk : register(u0);
// A ray misses this internal node. Its packed escape link can name the
// end or point back to itself, using the production stackless traversal.
struct EscapeLink : IExitGeometry {
    uint escape;
    uint4 word(uint node,uint field) {return field==0u ? uint4(0u,0u,0u,escape) : uint4(0u,0u,0u,0xffffffffu);}
    float3 vertex(uint triangle,uint corner) {return float3(0.);}
    bool bounded() {return true;}
}
[shader("compute")][numthreads(1,1,1)] void numerical_test() {
    let length=walk[0];let limit=walk[1];let site=walk[4];
    if(length==0xffffffffu) {
        EscapeLink tree={};tree.escape=limit;
        let hit=mesh_exit<EscapeLink>(tree,1u,float3(1.),float3(0.,0.,1.),10.,0.);
        walk[2]=uint(hit.found);return;
    }
    if(length==0xfffffffeu) {
        ImplicitCell cell={};
        for(uint i=0u;i<8u;i++) cell.values[i]=1.;
        ImplicitCellRoots roots={};roots.vlow=1.;roots.count=limit;roots.stationary[0]=.5;
        float fraction;
        walk[2]=uint(implicit_cell_next(cell,float3(0.),float3(1.),roots,fraction));return;
    }
    if(length==0xfffffffdu) {
        let result=light_tree_pick(tree_nodes,1u,float3(0.),float2(0.));
        walk[2]=result.leaf;return;
    }
    if(length==0xfffffffcu) {
        walk[2]=asuint(light_tree_probability(tree_nodes,0u,float3(0.)));return;
    }
    if(length==0xfffffffbu) {
        walk[2]=environment_cdf_search(cdf,0u,1u,limit,0.,0.);return;
    }
    if(length==0xfffffffau) {
        // The second interface follows ten skipped hits. Its local index is
        // one, while it attempts the twelfth iteration of the shared walk.
        walk[2]=uint(loop_exhausted(1u,limit-10u,site,10u));return;
    }
    uint cursor=0u;uint bodies=0u;uint failed=0u;
    for(uint trips=0u;;trips++) {
        if(cursor>=length) break;
        if(loop_exhausted(trips,limit,site)) {failed=1u;break;}
        cursor++;bodies++;
    }
    walk[2]=bodies;walk[3]=failed;
}"#;
    let mut owned = crate::programs::abi().native_modules();
    owned[0].1 = crate::programs::abi().module();
    let mut modules: Vec<(&str, &str)> = crate::native::SOURCES.iter().copied().filter(|(name, _)| *name != "material_bindings").collect();
    // The cell fixture uses a legal stationary point with a one-interval
    // test budget. This changes only the test's in-memory module.
    let cell = modules.iter_mut().find(|(name, _)| *name == "implicit_cell").unwrap();
    let limited_cell = cell.1.replace("REG_IMPLICIT_CELL_INTERVALS", "1u");
    cell.1 = &limited_cell;
    modules.extend(owned.iter().map(|(n, s)| (n.as_str(), s.as_str())));
    modules.push(("material_bindings", bindings));
    modules.push(("loop_bound_test", source));
    let metal = r.adapter_info.backend == wgpu::Backend::Metal;
    let (_, target, flags) = if metal {crate::forward_variant::METAL_TARGET} else {crate::forward_variant::SPIRV_TARGET};
    let mut args = vec!["-target", target];
    args.extend_from_slice(crate::forward_variant::SLANG_FLAGS);
    args.extend_from_slice(flags);
    let code = vork_slang::Compiler::discover().compile_modules(&modules, "loop_bound_test", &[("numerical_test", "compute")], &args)?;
    let msl = metal.then(|| std::str::from_utf8(&code)).transpose()?;
    let math_mode = wgpu::ShaderMathMode::from_safe(vork_slang::metal_source::requests_safe_math(&args));
    let shader = crate::native::module(d, "loop bound test", (!metal).then_some(code.as_slice()), msl, (1, 1, 1), math_mode);
    let storage = |binding| crate::pipelines::buffer_entry(binding, wgpu::ShaderStages::COMPUTE, wgpu::BufferBindingType::Storage {read_only: false});
    let read_only = |binding| crate::pipelines::buffer_entry(binding, wgpu::ShaderStages::COMPUTE, wgpu::BufferBindingType::Storage {read_only: true});
    let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {label: None, entries: &[storage(0), storage(1), read_only(2), read_only(3)]});
    let pipeline_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {label: None, bind_group_layouts: &[Some(&layout)], immediate_size: 0});
    let pipeline = r.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {label: None, layout: Some(&pipeline_layout), module: &shader,
        entry_point: Some("numerical_test"), compilation_options: Default::default(), cache: None});
    r.errors.check()?;
    let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
    let walk = d.create_buffer(&wgpu::BufferDescriptor {label: None, size: 20, usage, mapped_at_creation: false});
    let errors_bytes = 4 * u64::from(SHADER_DIAGNOSTICS_WORDS);
    let errors = d.create_buffer(&wgpu::BufferDescriptor {label: None, size: errors_bytes, usage, mapped_at_creation: false});
    let readback = d.create_buffer(&wgpu::BufferDescriptor {label: None, size: 16 + errors_bytes, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false});
    let tree = d.create_buffer(&wgpu::BufferDescriptor {label: None, size: 64, usage, mapped_at_creation: false});
    let cdf = crate::init(d, "four CDF entries", bytemuck::cast_slice(&[0f32.to_bits(), 0f32.to_bits(), 0.5f32.to_bits(), 1.0f32.to_bits()]), wgpu::BufferUsages::STORAGE);
    let bind = d.create_bind_group(&wgpu::BindGroupDescriptor {label: None, layout: &layout, entries: &[crate::entry(0, walk.as_entire_binding()), crate::entry(1, errors.as_entire_binding()), crate::entry(2, tree.as_entire_binding()), crate::entry(3, cdf.as_entire_binding())]});
    let run = |length: u32, limit: u32, site: u32| -> Result<([u32; 2], Vec<u32>)> {
        let mut node = [0u32; 16];
        node[3] = 1.0f32.to_bits();
        node[8..11].fill(if limit == 0 { 0 } else { u32::MAX });
        node[11] = 1;
        r.queue.write_buffer(&tree, 0, bytemuck::cast_slice(&node));
        r.queue.write_buffer(&walk, 0, bytemuck::cast_slice(&[length, limit, u32::MAX, 0, site]));
        r.queue.write_buffer(&errors, 0, bytemuck::cast_slice(&crate::materials::SHADER_DIAGNOSTICS_INIT));
        let mut encoder = d.create_command_encoder(&Default::default());
        {let mut pass = encoder.begin_compute_pass(&Default::default()); pass.set_pipeline(&pipeline); pass.set_bind_group(0, &bind, &[]); pass.dispatch_workgroups(1, 1, 1);}
        encoder.copy_buffer_to_buffer(&walk, 0, &readback, 0, 16);
        encoder.copy_buffer_to_buffer(&errors, 0, &readback, 16, errors_bytes);
        crate::command_finish::Segments::submit(&r.queue, encoder);
        let (tx, rx) = std::sync::mpsc::channel();
        readback.map_async(wgpu::MapMode::Read, .., move |v| {let _ = tx.send(v);});
        r.wait(None)?; rx.recv()??;
        let words: Vec<u32> = bytemuck::cast_slice(&readback.get_mapped_range(..)).to_vec();
        readback.unmap();
        Ok(([words[2], words[3]], words[4..].to_vec()))
    };
    if vork_slang::registry::LOOP_CENSUS_ENABLED != 0 {
        for site in LOOP_SITES {
            let base = (vork_slang::registry::LOOP_CENSUS_BASE + 2 * site.site) as usize;
            for (length, expected, remaining) in [(0, [0, 0], 0), (3, [3, 0], 1), (4, [4, 0], 0), (5, [4, 1], -1)] {
                let (walked, errors) = run(length, 4, site.site)?;
                assert_eq!(walked, expected);
                let mut wanted = crate::materials::SHADER_DIAGNOSTICS_INIT;
                if length != 0 {
                    wanted[base] = length;
                    wanted[base + 1] = (i64::from(u32::MAX - 1) - remaining) as u32;
                }
                if remaining < 0 {
                    wanted[0] = LOOP_EXHAUSTED;
                    wanted[LOOP_SITE_WORD as usize] = site.site;
                }
                assert_eq!(errors, wanted, "census for {} at length {length}", site.name);
            }
        }
        let site = vork_slang::registry::LOOP_SITE_REFRACTION_WALK;
        let word = (vork_slang::registry::LOOP_CENSUS_BASE + 2 * site) as usize;
        for (limit, failed, headroom) in [(4096, 0, 4084), (12, 0, 0), (11, 1, -1)] {
            let (walked, errors) = run(0xffff_fffa, limit, site)?;
            assert_eq!(walked[0], failed);
            assert_eq!(errors[word], 12);
            assert_eq!(i64::from(u32::MAX - 1) - i64::from(errors[word + 1]), headroom);
            assert_eq!(errors[LOOP_SITE_WORD as usize], if failed == 1 { site } else { 0 });
        }
        return Ok(());
    }
    for site in LOOP_SITES {
        // A list of exactly `limit` elements is legal and leaves no diagnostic.
        let (walked, errors) = run(4, 4, site.site)?;
        assert_eq!(walked, [4, 0], "a walk of exactly its limit must complete");
        assert_eq!(&errors[..], &crate::materials::SHADER_DIAGNOSTICS_INIT[..], "normal exit must not write diagnostics");
        // One element more stops after `limit` bodies and names the site.
        let (walked, errors) = run(5, 4, site.site)?;
        assert_eq!(walked, [4, 1], "an exhausted walk takes its failure path after its limit");
        assert_eq!(errors[0], LOOP_EXHAUSTED);
        assert_eq!(errors[LOOP_SITE_WORD as usize], site.site);
        let message = vork_slang::registry::loop_exhausted_message(errors[LOOP_SITE_WORD as usize]);
        assert!(message.contains(site.name), "{message}");
    }
    let (cdf_result, errors) = run(u32::MAX - 4, 4, 0)?;
    assert_eq!(cdf_result[0], 2, "the inverse CDF must skip both zero-mass entries");
    assert_eq!(&errors[..], &crate::materials::SHADER_DIAGNOSTICS_INIT[..]);
    for (kind, legal, exhausted, expected) in [
        (u32::MAX, 1, 0, vork_slang::registry::LOOP_SITE_MESH_EXIT),
        (u32::MAX - 1, 0, 1, vork_slang::registry::LOOP_SITE_CELL_INTERVAL),
        (u32::MAX - 2, 1, 0, vork_slang::registry::LOOP_SITE_LIGHT_CHILDREN),
        (u32::MAX - 3, 1, 0, vork_slang::registry::LOOP_SITE_LIGHT_PARENTS),
    ] {
        let (_, normal) = run(kind, legal, 0)?;
        assert_eq!(&normal[..], &crate::materials::SHADER_DIAGNOSTICS_INIT[..]);
        let (_, errors) = run(kind, exhausted, 0)?;
        assert_eq!(errors[0], LOOP_EXHAUSTED);
        assert_eq!(errors[LOOP_SITE_WORD as usize], expected);
    }
    Ok(())
}

/// Fault injection for `ray_query_exhausted` (loop_bound.slang) and the bounded
/// replay policy: verifies that the final-64-candidate progress mask is
/// diagnostic evidence only and never fatally short-circuits bounded replay.
///
/// Exercises:
/// 1. Normal completion touching no diagnostic word.
/// 2. Finite advancing traversal exceeding the initial budget replays and finishes.
/// 3. Finite traversal whose final 64 candidates repeat a single primitive
///    (1 occupied bucket) records low-diversity diagnostic evidence, still takes
///    bounded replay instead of LOOP_EXHAUSTED, and finishes cleanly.
/// 4. Finite traversal whose final 64 candidates cycle four distinct primitives
///    that collide into a single hash bucket also replays and finishes cleanly.
/// 5. Repeating cycles (1-prim, 2-cycle, and 4-prim occupying 4 distinct buckets)
///    all grow through the bounded replay ladder and refuse at the explicit
///    ceiling with exhausted work budget (plus low-diversity evidence only when
///    the suffix had low bucket diversity).
/// 6. Non-AS phase exhaustion records structural LOOP_EXHAUSTED without replay.
/// 7. SPIR-V loop-bound verification accepts `ray_query_exhausted`.
#[cfg(test)]
#[test]
#[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
fn ray_query_watchdog_replays_repeated_suffix_and_bounds_cycles() -> Result<()> {
    use vork_slang::registry::{
        LOOP_EXHAUSTED, LOOP_SITE_GI_CANDIDATES, LOOP_SITE_STAGED_CLOSEST, LOOP_SITE_WORD,
        RAY_QUERY_BUDGET_EXHAUSTED, RAY_QUERY_BUDGET_SITE_WORD, RAY_QUERY_LOW_DIVERSITY_SITE_WORD,
        SHADER_DIAGNOSTICS_WORDS,
    };
    let r = crate::test_renderer()?;
    let source = r#"
import vork_constants;
import loop_bound;
[[vk::binding(0,0)]] RWStructuredBuffer<uint> params;
[shader("compute")][numthreads(1,1,1)] void numerical_test() {
    uint length = params[0];
    uint limit = params[1];
    uint site = params[2];
    // 0: advancing, 1: 1-prim cycle, 2: 2-prim cycle, 3: non-AS phase,
    // 4: finite sequence whose last 64 deliveries before initial_limit repeat one primitive,
    // 5: 4-prim cycle occupying 4 distinct hash buckets,
    // 6: finite sequence whose last 64 deliveries use 4 distinct prims colliding into 1 bucket.
    uint mode = params[3];
    uint watch_start = params[4];
    var progress = ray_query_progress(limit);
    uint done = 0u, failed = 0u;
    bool as_phase = mode != 3u;
    const uint colliding[4] = { 4u, 29u, 34u, 42u };
    for (uint trips = 0u; trips < length; trips++) {
        if (ray_query_exhausted(trips, limit, site, progress, as_phase)) { failed = 1u; break; }
        uint prim = trips;
        if (mode == 1u) prim = 7u;
        else if (mode == 2u) prim = trips & 1u;
        else if (mode == 4u) prim = trips >= watch_start && trips < watch_start + 64u ? 7u : trips;
        else if (mode == 5u) prim = trips & 3u;
        else if (mode == 6u) prim = trips >= watch_start && trips < watch_start + 64u ? colliding[trips & 3u] : trips;
        ray_query_observe(progress, trips, 0u, prim);
        done++;
    }
    params[5] = done;
    params[6] = failed;
}
"#;
    let mut modules: Vec<(&str, &str)> = crate::native::SOURCES.iter()
        .filter(|(name, _)| matches!(*name, "vork_constants" | "loop_bound"))
        .copied().collect();
    modules.push(("ray_query_progress_test", source));
    let args = ["-target", "spirv", "-O2", "-emit-spirv-directly", "-fvk-use-entrypoint-name",
        "-DVORK_LOOP_ERROR_BINDING=1", "-DVORK_LOOP_ERROR_REGISTER=u1"];
    let code = vork_slang::Compiler::discover().compile_modules(&modules, "ray_query_progress_test", &[("numerical_test", "compute")], &args)?;
    assert!(vork_slang::spirv::check_engine_loop_bounds(&code)? >= 1, "SPIR-V loop-bound proof must accept ray_query_exhausted");
    let module = crate::native::module(&r.device, "ray_query_progress_test", Some(&code), None, (1, 1, 1), wgpu::ShaderMathMode::Fast);
    let layout = r.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("ray_query_progress_test"),
        entries: &[
            crate::pipelines::buffer_entry(0, wgpu::ShaderStages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: false }),
            crate::pipelines::buffer_entry(1, wgpu::ShaderStages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: false }),
        ],
    });
    let pipeline_layout = r.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("ray_query_progress_test"), bind_group_layouts: &[Some(&layout)], immediate_size: 0,
    });
    let pipeline = r.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("ray_query_progress_test"), layout: Some(&pipeline_layout), module: &module,
        entry_point: Some("numerical_test"), compilation_options: Default::default(), cache: r.compiler.cache(),
    });
    let params_bytes = 28u64;
    let errors_bytes = 4 * u64::from(SHADER_DIAGNOSTICS_WORDS);
    let params = r.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: params_bytes, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
    let errors = r.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: errors_bytes, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
    let readback = r.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: params_bytes + errors_bytes, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let bind = r.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None, layout: &layout, entries: &[crate::entry(0, params.as_entire_binding()), crate::entry(1, errors.as_entire_binding())],
    });
    let run = |length: u32, limit: u32, site: u32, mode: u32, watch_start: u32| -> Result<([u32; 2], Vec<u32>)> {
        r.queue.write_buffer(&params, 0, bytemuck::cast_slice(&[length, limit, site, mode, watch_start, 0, 0]));
        r.queue.write_buffer(&errors, 0, bytemuck::cast_slice(&crate::materials::SHADER_DIAGNOSTICS_INIT));
        let mut encoder = r.device.create_command_encoder(&Default::default());
        { let mut pass = encoder.begin_compute_pass(&Default::default()); pass.set_pipeline(&pipeline); pass.set_bind_group(0, &bind, &[]); pass.dispatch_workgroups(1, 1, 1); }
        encoder.copy_buffer_to_buffer(&params, 0, &readback, 0, params_bytes);
        encoder.copy_buffer_to_buffer(&errors, 0, &readback, params_bytes, errors_bytes);
        crate::command_finish::Segments::submit(&r.queue, encoder);
        let (tx, rx) = std::sync::mpsc::channel();
        readback.map_async(wgpu::MapMode::Read, .., move |v| { let _ = tx.send(v); });
        r.wait(None)?; rx.recv()??;
        let words: Vec<u32> = bytemuck::cast_slice(&readback.get_mapped_range(..)).to_vec();
        readback.unmap();
        Ok(([words[5], words[6]], words[7..].to_vec()))
    };
    let evaluate_policy = |diag: &[u32], current: u32, ceiling: u32| -> ShaderVerdict<anyhow::Error> {
        let code = diag[0];
        let loop_site = diag[LOOP_SITE_WORD as usize];
        let budget_site = diag[RAY_QUERY_BUDGET_SITE_WORD as usize];
        let low_diversity = budget_site != 0 && diag[RAY_QUERY_LOW_DIVERSITY_SITE_WORD as usize] == budget_site;
        let budget_growth = (budget_site != 0).then(|| {
            crate::rt::next_candidate_allowance(current, Some(ceiling))
                .map(|ray_query_candidates| Reservations { ray_query_candidates, ..Default::default() })
        });
        shader_verdict(
            code,
            loop_site,
            budget_site,
            None,
            None,
            budget_growth,
            || RayQueryBudgetExhaustion::refusal(budget_site, current, low_diversity),
            |code| anyhow::anyhow!("unexpected code {code}"),
        )
    };
    let run_replay = |length: u32, initial: u32, ceiling: u32, site: u32, mode: u32, watch_start: u32|
        -> Result<(Vec<u32>, Vec<Vec<u32>>, Result<u32, anyhow::Error>)>
    {
        let mut reserved = 0u32;
        let mut limits = Vec::new();
        let mut diags = Vec::new();
        loop {
            let current = crate::rt::candidate_allowance(reserved, Some(initial), Some(ceiling));
            limits.push(current);
            let (done, diag) = run(length, current, site, mode, watch_start)?;
            diags.push(diag.clone());
            match evaluate_policy(&diag, current, ceiling) {
                ShaderVerdict::Clean => {
                    assert_eq!(done, [length, 0]);
                    return Ok((limits, diags, Ok(done[0])));
                }
                ShaderVerdict::Grow(next) => {
                    assert_eq!(done, [current, 1]);
                    assert!(next.ray_query_candidates > current);
                    reserved = next.ray_query_candidates;
                }
                ShaderVerdict::Loop(site) => {
                    assert_eq!(done, [current, 1]);
                    return Ok((limits, diags, Err(LoopExhaustion::refusal(site))));
                }
                ShaderVerdict::Failure(err) => {
                    assert_eq!(done, [current, 1]);
                    return Ok((limits, diags, Err(err)));
                }
                ShaderVerdict::Colour(colour) => unreachable!("unexpected colour {colour:?}"),
            }
        }
    };

    // 1. Normal completion touches no diagnostic word.
    let (done, diag) = run(100, 100, LOOP_SITE_GI_CANDIDATES, 0, 0)?;
    assert_eq!(done, [100, 0]);
    assert_eq!(&diag[..], &crate::materials::SHADER_DIAGNOSTICS_INIT[..]);

    // 2. Advancing traversal hitting initial limit replays with a larger budget and completes.
    let (limits, diags, outcome) = run_replay(101, 100, 1600, LOOP_SITE_GI_CANDIDATES, 0, 0)?;
    assert_eq!(limits, [100, 400]);
    assert_eq!(outcome?, 101);
    assert_eq!(diags[0][0], RAY_QUERY_BUDGET_EXHAUSTED);
    assert_eq!(diags[0][RAY_QUERY_BUDGET_SITE_WORD as usize], LOOP_SITE_GI_CANDIDATES);
    assert_eq!(diags[0][LOOP_SITE_WORD as usize], 0);
    assert_eq!(diags[0][RAY_QUERY_LOW_DIVERSITY_SITE_WORD as usize], 0);
    assert_eq!(&diags[1][..], &crate::materials::SHADER_DIAGNOSTICS_INIT[..]);

    // 3 & 4. Finite traversals whose final 64 deliveries before limit=100 have low
    // bucket diversity (mode 4: one repeated primitive; mode 6: four distinct
    // primitives colliding into one hash bucket) still follow bounded replay and
    // finish cleanly instead of being fatally classified as LOOP_EXHAUSTED.
    for mode in [4u32, 6u32] {
        let (limits, diags, outcome) = run_replay(101, 100, 1600, LOOP_SITE_GI_CANDIDATES, mode, 36)?;
        assert_eq!(limits, [100, 400], "mode {mode} must replay rather than fail on submission 1");
        assert_eq!(outcome?, 101, "mode {mode} finite sequence must complete after replay");
        assert_eq!(diags[0][0], RAY_QUERY_BUDGET_EXHAUSTED, "mode {mode}");
        assert_eq!(diags[0][RAY_QUERY_BUDGET_SITE_WORD as usize], LOOP_SITE_GI_CANDIDATES, "mode {mode}");
        assert_eq!(diags[0][LOOP_SITE_WORD as usize], 0, "mode {mode} must not record LOOP_EXHAUSTED");
        assert_eq!(diags[0][RAY_QUERY_LOW_DIVERSITY_SITE_WORD as usize], LOOP_SITE_GI_CANDIDATES,
            "mode {mode} should still record low-diversity diagnostic evidence");
        assert_eq!(&diags[1][..], &crate::materials::SHADER_DIAGNOSTICS_INIT[..]);
    }

    // 5. Repeating cycles (mode 1: 1-prim, mode 2: 2-cycle, mode 5: 4-prim occupying
    // 4 distinct buckets) all follow the bounded replay ladder and refuse at the
    // explicit ceiling with exhausted work budget.
    for (mode, expect_low_diversity) in [(1u32, true), (2u32, true), (5u32, false)] {
        let (limits, diags, outcome) = run_replay(1601, 100, 1600, LOOP_SITE_GI_CANDIDATES, mode, 0)?;
        assert_eq!(limits, [100, 400, 1600], "mode {mode} must follow the explicit replay ceiling");
        for (round, diag) in diags.iter().enumerate() {
            assert_eq!(diag[0], RAY_QUERY_BUDGET_EXHAUSTED, "mode {mode} round {round}");
            assert_eq!(diag[RAY_QUERY_BUDGET_SITE_WORD as usize], LOOP_SITE_GI_CANDIDATES, "mode {mode} round {round}");
            assert_eq!(diag[LOOP_SITE_WORD as usize], 0, "mode {mode} round {round}");
            assert_eq!(
                diag[RAY_QUERY_LOW_DIVERSITY_SITE_WORD as usize],
                if expect_low_diversity { LOOP_SITE_GI_CANDIDATES } else { 0 },
                "mode {mode} round {round}"
            );
        }
        let err = outcome.expect_err("cycle exceeding replay ceiling must be refused");
        assert!(crate::failure::cause::<RayQueryBudgetExhaustion>(&err).is_some(), "{err:#}");
        let msg = format!("{err:#}");
        assert!(msg.contains("work budget") && msg.contains("1600 candidates") && msg.contains("frame refused"), "{msg}");
        assert_eq!(msg.contains("low candidate diversity"), expect_low_diversity, "{msg}");
        assert!(!msg.contains("still advancing"), "{msg}");
    }

    // 6. Non-AS phase exhaustion reports structural LOOP_EXHAUSTED immediately without replay.
    let (limits, diags, outcome) = run_replay(101, 100, 1600, LOOP_SITE_STAGED_CLOSEST, 3, 0)?;
    assert_eq!(limits, [100]);
    assert_eq!(diags[0][0], LOOP_EXHAUSTED);
    assert_eq!(diags[0][LOOP_SITE_WORD as usize], LOOP_SITE_STAGED_CLOSEST);
    assert_eq!(diags[0][RAY_QUERY_LOW_DIVERSITY_SITE_WORD as usize], 0);
    assert_eq!(diags[0][RAY_QUERY_BUDGET_SITE_WORD as usize], 0);
    let err = outcome.expect_err("non-AS structural loop exhaustion must refuse immediately");
    assert!(crate::failure::cause::<LoopExhaustion>(&err).is_some(), "{err:#}");
    Ok(())
}

/// A finite advancing scene whose candidate walk exceeds its initial
/// per-submission watchdog automatically grows Reservations::ray_query_candidates
/// across submissions and renders cleanly; pinning the ceiling refuses with a
/// work-budget diagnostic instead of claiming invalid geometry.
#[cfg(test)]
#[test]
#[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
fn advancing_ray_query_grows_candidate_budget_across_submissions() -> Result<()> {
    let mut renderer = crate::test_renderer()?;
    if !renderer.device.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY) { return Ok(()); }
    let (mut json, base) = crate::rt::rejected_cutout_stack(200)?;
    json["render"]["resolution"] = serde_json::json!([4, 4]);
    // Force an initial budget of 64 (< 200 stacked planes) so Submission 1 hits
    // the watchdog while advancing and replays via FrameRedo with 256 -> 1024.
    renderer.test_initial_candidate_allowance = Some(64);
    let mut installed = renderer.install(crate::rt::stack_scene(&json)?, &base)?;
    let mut frame = installed.create_frame_slot(&renderer, ReadbackPrecision::Float)?;
    let pixels = installed.render_frame(&renderer, &mut frame, 0.)?.linear_rgba.expect("linear readback");
    assert!(installed.reservations.ray_query_candidates > 64,
        "advancing cutout stack must grow ray_query_candidates across submissions, got {}",
        installed.reservations.ray_query_candidates);
    assert!(pixels.iter().all(|p| p.iter().all(|c| c.is_finite())) && pixels.iter().any(|p| p[0] > 0.),
        "rendered pixels must remain lit and finite after budget growth");
    // Pinning the hard ceiling at 64 prevents growth and refuses distinctly as work-budget exhaustion.
    renderer.test_candidate_allowance = Some(64);
    let mut capped = renderer.install(crate::rt::stack_scene(&json)?, &base)?;
    let mut capped_slot = capped.create_frame_slot(&renderer, ReadbackPrecision::Float)?;
    let error = capped.render_frame(&renderer, &mut capped_slot, 0.).err().context("capped stack must refuse")?;
    let message = format!("{error:#}");
    assert_eq!(crate::failure::exit_code(&error), 3, "{message}");
    assert!(message.contains("work budget") && message.contains("frame refused"), "{message}");
    Ok(())
}

#[cfg(test)]
#[test]
fn strip_tiled_plane_readers_handle_multiple_strips_and_unaligned_slices() {
    let count = 2055usize;
    let base_plane = 2usize;
    let total_planes = 6usize;
    let mut backing = vec![0u8; total_planes * count * 4 + 3];
    for align_offset in [0usize, 1usize] {
        let mapped = &mut backing[align_offset..align_offset + total_planes * count * 4];
        for plane in 0..total_planes {
            for pixel in 0..count {
                let v = (plane * 10_000 + pixel) as f32 * 0.25;
                let off = (plane * count + pixel) * 4;
                mapped[off..off + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        let single = read_plane_f32(mapped, base_plane, count);
        assert_eq!(single.len(), count);
        for (i, &v) in single.iter().enumerate() {
            assert_eq!(v, (base_plane * 10_000 + i) as f32 * 0.25);
        }
        let rgba = read_planes_array::<4>(mapped, base_plane, count);
        assert_eq!(rgba.len(), count);
        for (i, px) in rgba.iter().enumerate() {
            for c in 0..4 {
                assert_eq!(px[c], ((base_plane + c) * 10_000 + i) as f32 * 0.25);
            }
        }
    }
}
