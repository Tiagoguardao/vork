//! What each path stage is: one row per stage number. Every per-stage fact
//! the host reads (setup catalogue, install, dispatch and the stage build)
//! comes from this table. The numbers are the shader's stage markers and the
//! cache identities of the fixed engines, so they never change meaning.

use super::layout::{
    MARKER_ADMIT_CAMERA, MARKER_ADMIT_CATCHER, MARKER_CAMERA_BOUNDARY, MARKER_RECORD_LIT,
    MARKER_FINALIZE_PHOTONS, MARKER_REFILL_CAMERA, MARKER_RESET_ROUND, MARKER_RESUME_LIT, MARKER_WALK_EXIT,
    MARKER_WALK_EXIT_AUTHORED, MARKER_WALK_EXIT_OPTICS, MARKER_WALK_EXIT_PHOTON_GATHER, MARKER_WALK_EXIT_SOURCES, QUEUE_ATTENUATE, QUEUE_AUTHORED_SURFACE, QUEUE_BOUNDARY,
    QUEUE_CAMERA_BOUNDARY, QUEUE_CLOSEST, QUEUE_COMMIT, QUEUE_CONNECTION, QUEUE_FIBRE,
    QUEUE_FINISH, QUEUE_FIRST_OUTPUT, QUEUE_LIT_RECEIVER, QUEUE_MEDIUM_RESOLVE,
    QUEUE_MEDIUM_SOURCE, QUEUE_MISS, QUEUE_OPAQUE_ENDPOINT, QUEUE_REGION_PREFIX,
    QUEUE_SAMPLED_SOURCE, QUEUE_SHADOW_SHADE, QUEUE_SURFACE, QUEUE_WALK, QUEUE_WALK_EXIT,
    QUEUE_WALK_EXIT_AUTHORED,
};
use crate::slang_forward::{AUTHORED_SURFACE_STAGE, BOUNDARY_CONTACT_STAGE, CLOSEST_STAGE, MEDIUM_CONNECTION_STAGE, MEDIUM_INTEGRATION_STAGE, MEDIUM_LIGHT_SOURCES_STAGE, PHOTON_GATHER_STAGE, PHOTON_SURFACE_STAGE, SHADOW_SHADING_STAGE, SURFACE_STAGE};

/// The stage that writes first-hit outputs. A medium installs one of its
/// variants (`MediumFirstOutputs`) in its place.
pub(crate) const FIRST_OUTPUTS_STAGE: u32 = 30;

/// How a stage's dispatch is sized.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Launch {
    /// Clears the round headers and region counters with a strided loop.
    Reset,
    /// Camera admission over the tile's pixels and sample planes.
    Camera,
    /// Catcher reference admission, sized by the published reference count.
    CatcherCamera,
    /// Sample publication over the whole image.
    Image,
    /// Indirect, from the round header word that counts this queue's entries.
    Queue(u32),
    /// Indirect, from the fixed-header streaming refill dispatch dimensions.
    StreamRefill,
}

/// Which implementations a stage has: straight rays, propagated flight, or
/// both. Stages 46–54 implement flight directly. Camera admission, light
/// proposals, escape, arrival weighting and film publication have both.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Flight { Straight, Both, Only }

impl Flight {
    pub(crate) fn uses(self, propagation: bool) -> bool {
        self == Self::Only || self == Self::Both && propagation
    }

    /// The setup library builds each implementation once.
    pub(crate) fn implementations(self) -> &'static [bool] {
        match self { Self::Straight => &[false], Self::Both => &[false, true], Self::Only => &[true] }
    }
}

/// How an authored sensor reaches the stage.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Sensor {
    None,
    /// Camera callables are appended; the raygen is unchanged.
    Callables,
    /// The medium stage reads the sensor base from the medium table and has camera callables.
    Medium,
    /// Flight stages call sensor units after the propagation unit.
    Flight,
}

impl Sensor {
    pub(crate) fn appends_camera_units(self) -> bool {
        matches!(self, Self::Callables | Self::Medium)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Kind {
    /// A program of its own, built by setup.
    Engine,
    /// Dispatched with another stage's program, which branches on this marker.
    Alias(u32),
    /// A shader installed in place of another stage.
    Variant(u32),
}

/// Whether a stage's compiled Metal raygen emits callable-table invocations
/// (`vork_table_args` / `vork_metal_call`), before compile-time pruning such as
/// empty traversal or direct dispatch.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum MetalCallables {
    None,
    Always,
    FlightOnly,
    /// Inline propagation leaves only the candidate coverage call.
    FlightTraversal,
}

impl MetalCallables {
    pub(crate) const fn active(self, flight: bool, full_flight_coverage: bool) -> bool {
        match self {
            Self::None => false,
            Self::Always => true,
            Self::FlightOnly => flight,
            Self::FlightTraversal => !full_flight_coverage,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct PathStage {
    pub(crate) mode: u32,
    /// The Slang call the stage's raygen makes; it also names the stage.
    pub(crate) entry: &'static str,
    pub(crate) kind: Kind,
    pub(crate) launch: Launch,
    pub(crate) flight: Flight,
    pub(crate) sensor: Sensor,
    /// The material units follow the raygen in Programs order.
    pub(crate) material_table: bool,
    /// Whether the Metal raygen emits callable-table invocations.
    pub(crate) metal_callables: MetalCallables,
    /// Installation reuses the Surface stage's callable bank.
    pub(crate) surface_bank: bool,
    /// Has a second raygen without film response.
    pub(crate) film: bool,
    /// Can link its callables directly during background specialization.
    pub(crate) direct: bool,
    /// Installed only with a scene medium.
    pub(crate) requires_medium: bool,
    /// Links the medium density callables.
    pub(crate) medium_calls: bool,
    /// On ray-tracing pipelines, calls its per-chord medium leg as an engine
    /// callable after the propagation and sensor units. A resume shader per
    /// call site holds the rest of the chord loop; outside the loop the leg's
    /// own call sites no longer multiply that loop.
    pub(crate) medium_leg_unit: bool,
    /// A straight-ray medium segment stage: it can name the density body when
    /// one bounded carrier program is installed, and reuse a repeated
    /// homogeneous coefficient evaluation.
    pub(crate) straight_medium: bool,
    pub(crate) hair: bool,
    pub(crate) photon: bool,
    /// Installed and warmed only when photon caustics are active.
    pub(crate) photon_only: bool,
    /// Builds the flight transport inline when the scene has propagation.
    pub(crate) inline_flight: bool,
    /// Always built with staged flight.
    pub(crate) staged_flight: bool,
    /// Appends volume-source density callables to the surface bank.
    pub(crate) volume_sources: bool,
    /// Shares lamp hits between closest-hit traversal and Surface shading
    /// when the scene's lamps allow it (`VORK_SHARED_LAMP_HITS`).
    pub(crate) lamp_hits: bool,
    /// Reads the lit closure's light direction when a program provides one
    /// (`VORK_PATH_LIT_DIRECTION`).
    pub(crate) lit_direction: bool,
    /// Walks subsurface segments and may trace the local walk TLAS.
    pub(crate) walk: bool,
    /// Runs only for eye paths, never in a photon light pass.
    pub(crate) eye_only: bool,
    /// Writes the control targets.
    pub(crate) controls: bool,
    /// `path_settings.propagation.z` in the first phase.
    pub(crate) marker: u32,
    /// Runs in the reflecting-lit second phase with this marker.
    pub(crate) lit_marker: Option<u32>,
    /// Setup order: longest compiler and driver work first.
    pub(crate) warm: u8,
    /// Vulkan common setup checkpoints after each group.
    pub(crate) group: u8,
}

const fn stage(mode: u32, entry: &'static str, launch: Launch) -> PathStage {
    PathStage {
        mode, entry, launch, kind: Kind::Engine, flight: Flight::Straight, sensor: Sensor::None,
        material_table: false, metal_callables: MetalCallables::None, surface_bank: false, film: false, direct: false, requires_medium: false,
        medium_calls: false, medium_leg_unit: false, straight_medium: false, hair: false, photon: false, photon_only: false, inline_flight: false,
        staged_flight: false, volume_sources: false, lamp_hits: false, lit_direction: false, walk: false,
        eye_only: false, controls: true, marker: mode, lit_marker: None, warm: 3, group: 6,
    }
}

const fn alias(mode: u32, program: u32, word: u32) -> PathStage {
    PathStage { kind: Kind::Alias(program), ..stage(mode, "", Launch::Queue(word)) }
}

macro_rules! flags {
    ($($flag:ident),*) => { impl PathStage { $(const fn $flag(mut self) -> Self { self.$flag = true; self })* } };
}
flags!(surface_bank, film, direct, requires_medium, medium_calls, medium_leg_unit, straight_medium, hair, photon, photon_only,
    inline_flight, staged_flight, volume_sources, lamp_hits, lit_direction, walk, eye_only);

impl PathStage {
    const fn material_table(mut self) -> Self {
        self.material_table = true;
        self.metal_callables = MetalCallables::Always;
        self
    }
    const fn metal_callables(mut self, metal_callables: MetalCallables) -> Self {
        self.metal_callables = metal_callables;
        self
    }
    const fn flight(mut self, flight: Flight) -> Self {
        self.flight = flight;
        if matches!(flight, Flight::Only) {
            self.metal_callables = MetalCallables::Always;
        }
        self
    }
    const fn sensor(mut self, sensor: Sensor) -> Self {
        self.sensor = sensor;
        if !matches!(sensor, Sensor::None) {
            self.metal_callables = MetalCallables::Always;
        }
        self
    }
    const fn no_controls(mut self) -> Self { self.controls = false; self }
    const fn marker(mut self, marker: u32) -> Self { self.marker = marker; self }
    const fn lit(mut self) -> Self { self.lit_marker = Some(self.marker); self }
    const fn lit_as(mut self, marker: u32) -> Self { self.lit_marker = Some(marker); self }
    const fn warm(mut self, warm: u8) -> Self { self.warm = warm; self }
    const fn group(mut self, group: u8) -> Self { self.group = group; self }
    const fn variant(self, mode: u32, entry: &'static str) -> Self {
        PathStage { kind: Kind::Variant(self.mode), ..stage(mode, entry, self.launch) }
    }
}

use Flight::{Both, Only};
use Launch::{Camera, CatcherCamera, Image, Queue, Reset};

const FIRST_OUTPUTS: PathStage = stage(FIRST_OUTPUTS_STAGE, "first_hit_outputs<Programs,Programs,false>(DispatchRaysIndex())", Queue(QUEUE_FIRST_OUTPUT))
    .material_table().surface_bank().hair().eye_only().group(0);
const MEDIUM_FIRST_OUTPUTS: &str = "first_hit_outputs<Programs,Programs,true>(DispatchRaysIndex())";

/// Engines first, in setup order (stable within a warm priority); the
/// thin authored surface caller owns the shared surface callable bank.
pub(crate) const STAGES: [PathStage; 60] = [
    stage(SURFACE_STAGE, "shade_opaque<Programs>(DispatchRaysIndex())", Queue(QUEUE_SURFACE)).flight(Both)
        .film().hair().lamp_hits().lit_as(MARKER_RESUME_LIT).warm(1).group(2),
    stage(AUTHORED_SURFACE_STAGE, "prepare_authored_surface<Programs>(DispatchRaysIndex())", Queue(QUEUE_AUTHORED_SURFACE))
        .material_table().direct().warm(2).group(2),
    stage(PHOTON_SURFACE_STAGE, "shade_photon_surface<Programs>(DispatchRaysIndex())", Queue(QUEUE_SURFACE))
        .film().photon().photon_only().lit().warm(2).group(2),
    stage(PHOTON_GATHER_STAGE, "shade_photon_gather<Programs>(DispatchRaysIndex())", Queue(QUEUE_SURFACE))
        .film().photon().photon_only().eye_only().warm(2).group(2),
    stage(MARKER_ADMIT_CAMERA, "admit_camera(DispatchRaysIndex())", Camera).flight(Both).metal_callables(MetalCallables::Always).photon().group(0),
    stage(CLOSEST_STAGE, "closest_hit<Programs,false>(DispatchRaysIndex())", Queue(QUEUE_CLOSEST)).material_table().surface_bank().direct()
        .lamp_hits().group(0),
    stage(3, "shadow_trace<Programs>(DispatchRaysIndex())", Queue(QUEUE_CONNECTION)).material_table().surface_bank().direct().lit().group(0),
    stage(4, "shade_miss(DispatchRaysIndex())", Queue(QUEUE_MISS)).flight(Both).metal_callables(MetalCallables::FlightOnly).group(0),
    stage(5, "finish_opaque(DispatchRaysIndex())", Queue(QUEUE_FINISH)).flight(Both).lit().group(0),
    stage(6, "reset_all(DispatchRaysIndex(), DispatchRaysDimensions().x)", Reset).flight(Both).photon().lit_direction().group(0),
    stage(9, "resolve_vertex(DispatchRaysIndex())", Queue(QUEUE_SURFACE)).lit().group(0),
    stage(10, "prefix_regions(DispatchRaysIndex())", Queue(QUEUE_REGION_PREFIX)).group(0),
    stage(11, "scatter_material_ids(DispatchRaysIndex())", Queue(QUEUE_SURFACE)).group(0),
    stage(SHADOW_SHADING_STAGE, "shade_shadow<Programs>(DispatchRaysIndex())", Queue(QUEUE_SHADOW_SHADE))
        .material_table().surface_bank().direct().film().lit().warm(1).group(1),
    stage(MARKER_CAMERA_BOUNDARY, "camera_boundary<Programs>(DispatchRaysIndex())", Queue(QUEUE_CAMERA_BOUNDARY)).material_table().surface_bank().group(2),
    stage(14, "prepare_boundary<Programs>(DispatchRaysIndex())", Queue(QUEUE_BOUNDARY)).material_table().surface_bank().warm(2).group(2),
    stage(BOUNDARY_CONTACT_STAGE, "prepare_boundary_contact<NoPrograms>(DispatchRaysIndex())", Queue(QUEUE_OPAQUE_ENDPOINT)).warm(2).group(2),
    stage(15, "commit_boundary(DispatchRaysIndex())", Queue(QUEUE_COMMIT)).lit().group(2),
    stage(16, "attenuate_connection(DispatchRaysIndex())", Queue(QUEUE_ATTENUATE)).lit().group(2),
    stage(17, "walk_subsurface<SubsurfaceSegments>(DispatchRaysIndex())", Queue(QUEUE_WALK)).walk().lit(),
    stage(22, "shade_sampled_source<Programs>(DispatchRaysIndex())", Queue(QUEUE_SAMPLED_SOURCE)).material_table().surface_bank().lit().group(3),
    stage(25, "hair_response(DispatchRaysIndex())", Queue(QUEUE_FIBRE)).flight(Both).hair(),
    stage(26, "resolve_lit<Programs>(DispatchRaysIndex())", Queue(QUEUE_LIT_RECEIVER)).flight(Both).material_table().surface_bank()
        .lit_direction().group(4),
    stage(27, "shade_opaque_endpoint<Programs>(DispatchRaysIndex())", Queue(QUEUE_OPAQUE_ENDPOINT)).flight(Both).material_table().surface_bank().group(4),
    FIRST_OUTPUTS,
    stage(MARKER_ADMIT_CATCHER, "admit_catcher_reference(DispatchRaysIndex())", CatcherCamera).flight(Both).metal_callables(MetalCallables::Always).no_controls().group(0),
    stage(18, "resolve_catcher_film(DispatchRaysIndex())", Queue(QUEUE_FINISH)).flight(Both).no_controls().lit().group(0),
    stage(7, "publish_sample(DispatchRaysIndex())", Image).flight(Both).no_controls().group(0),
    // Lit receivers produce their lighting here; stage 26 resolves the hook.
    stage(MARKER_RECORD_LIT, "record_lit<Programs>(DispatchRaysIndex())", Queue(QUEUE_LIT_RECEIVER)).flight(Both).material_table().surface_bank()
        .lit_direction().warm(2).group(4),
    stage(MEDIUM_INTEGRATION_STAGE, "integrate_medium<Programs>(DispatchRaysIndex())", Queue(QUEUE_CLOSEST)).material_table().direct().requires_medium()
        .medium_calls().straight_medium().sensor(Sensor::Medium).warm(2),
    stage(MEDIUM_CONNECTION_STAGE, "medium_connection(DispatchRaysIndex())", Queue(QUEUE_CONNECTION)).material_table().direct().requires_medium().medium_calls()
        .straight_medium().lit(),
    stage(MEDIUM_LIGHT_SOURCES_STAGE, "medium_light_sources<Programs>(DispatchRaysIndex())", Queue(QUEUE_MEDIUM_SOURCE)).flight(Both).material_table().direct()
        .requires_medium().medium_calls().warm(1),
    stage(36, "resolve_segment_light(DispatchRaysIndex())", Queue(QUEUE_MEDIUM_RESOLVE)).requires_medium().sensor(Sensor::Callables),
    stage(37, "merge_field_crossings<Programs>(DispatchRaysIndex())", Queue(QUEUE_CLOSEST)).material_table().surface_bank(),
    stage(38, "sample_field_source<Programs>(DispatchRaysIndex())", Queue(QUEUE_SURFACE)).material_table().surface_bank().volume_sources(),
    stage(39, "trace_field_blockers<Programs>(DispatchRaysIndex())", Queue(QUEUE_CONNECTION)).material_table().surface_bank().lit(),
    stage(41, "measure_slab(DispatchRaysIndex())", Queue(QUEUE_SURFACE)),
    stage(42, "weight_vertex_arrivals(DispatchRaysIndex())", Queue(QUEUE_SURFACE)).flight(Both).sensor(Sensor::Callables).lit(),
    stage(43, "weight_miss_arrivals(DispatchRaysIndex())", Queue(QUEUE_MISS)).sensor(Sensor::Callables),
    stage(44, "measure_surface_optics(DispatchRaysIndex())", Queue(QUEUE_SURFACE)).lit(),
    stage(46, "closest_hit<Programs,true>(DispatchRaysIndex())", Queue(QUEUE_CLOSEST)).flight(Only).material_table().inline_flight()
        .metal_callables(MetalCallables::FlightTraversal).warm(2),
    stage(47, "propagated_shadow<Programs>(DispatchRaysIndex())", Queue(QUEUE_CONNECTION)).flight(Only).material_table().lit().warm(5),
    // Both subsurface walkers publish to the exit-surface list.
    stage(48, "walk_subsurface<StagedSubsurfaceSegments>(DispatchRaysIndex())", Queue(QUEUE_WALK)).flight(Only).walk().marker(17)
        .lit().warm(5),
    stage(49, "closest_hit<Programs,true>(DispatchRaysIndex())", Queue(QUEUE_CLOSEST)).flight(Only).material_table().medium_calls()
        .medium_leg_unit().sensor(Sensor::Flight).warm(5),
    stage(50, "propagated_shadow<Programs>(DispatchRaysIndex())", Queue(QUEUE_CONNECTION)).flight(Only).material_table().medium_calls()
        .lit().warm(5),
    stage(51, "propagated_light<Programs,true>(DispatchRaysIndex())", Queue(QUEUE_CONNECTION)).flight(Only).material_table()
        .staged_flight().sensor(Sensor::Flight).lit().warm(5),
    stage(52, "propagated_light<Programs,false>(DispatchRaysIndex())", Queue(QUEUE_CONNECTION)).flight(Only).material_table()
        .inline_flight().staged_flight().sensor(Sensor::Flight).lit().warm(5),
    stage(53, "propagated_light<Programs,true>(DispatchRaysIndex())", Queue(QUEUE_CONNECTION)).flight(Only).material_table()
        .medium_calls().staged_flight().sensor(Sensor::Flight).lit().warm(4),
    stage(54, "propagated_light<Programs,false>(DispatchRaysIndex())", Queue(QUEUE_CONNECTION)).flight(Only).material_table()
        .medium_calls().staged_flight().sensor(Sensor::Flight).lit().warm(4),
    // Shadow shading's second queue, and the second lit volume-source and
    // optics queues: their program reads the marker to pick the queue.
    alias(MARKER_WALK_EXIT, SURFACE_STAGE, QUEUE_WALK_EXIT).lit(),
    alias(MARKER_WALK_EXIT_AUTHORED, AUTHORED_SURFACE_STAGE, QUEUE_WALK_EXIT_AUTHORED).lit(),
    alias(MARKER_WALK_EXIT_PHOTON_GATHER, PHOTON_GATHER_STAGE, QUEUE_WALK_EXIT).eye_only(),
    alias(MARKER_WALK_EXIT_SOURCES, 38, QUEUE_WALK_EXIT).lit(),
    alias(MARKER_WALK_EXIT_OPTICS, 44, QUEUE_WALK_EXIT).lit(),
    // Streaming wavefront aliases reuse camera admission and reset engines.
    PathStage { kind: Kind::Alias(MARKER_ADMIT_CAMERA), ..stage(MARKER_REFILL_CAMERA, "", Launch::StreamRefill) },
    PathStage { kind: Kind::Alias(6), ..stage(MARKER_RESET_ROUND, "", Reset) },
    PathStage { kind: Kind::Alias(6), ..stage(MARKER_FINALIZE_PHOTONS, "", Reset) },
    // Medium coverage and triangle guides keep the material table; the opaque
    // variant does not. Common setup starts the table variants with the opaque stages.
    FIRST_OUTPUTS.variant(55, MEDIUM_FIRST_OUTPUTS).material_table().warm(1).group(0),
    FIRST_OUTPUTS.variant(56, MEDIUM_FIRST_OUTPUTS).metal_callables(MetalCallables::Always),
    FIRST_OUTPUTS.variant(57, "first_hit_outputs<Programs,NoPrograms,true>(DispatchRaysIndex())").material_table().group(0),
];

/// Each round's dispatch order. The reflecting-lit phase runs the stages
/// with a lit marker, in the same order.
pub(crate) const ROUND: [u32; 47] = [
    CLOSEST_STAGE, 46, 49, 37, 32, 35, 27, 14, BOUNDARY_CONTACT_STAGE, 10, 11, 44, 41, 38, AUTHORED_SURFACE_STAGE, PHOTON_GATHER_STAGE, SURFACE_STAGE, FIRST_OUTPUTS_STAGE, 25, 17, 48, 40, 45, MARKER_WALK_EXIT_AUTHORED, MARKER_WALK_EXIT_PHOTON_GATHER, 19, 22, 8,
    // Both surface passes publish fresh connections to their own phase header.
    // Straight connections can test transmittance on the resolved, visible
    // contribution. Authored propagation owns a sequence of ray legs.
    16, 39, 3, 47, 50, 51, 52, 53, 54, SHADOW_SHADING_STAGE, MEDIUM_CONNECTION_STAGE,
    36, 42, 9, 26, 43, 4, 15, 5,
];

const INDEX: [u8; 64] = {
    let mut index = [u8::MAX; 64];
    let mut row = 0;
    while row < STAGES.len() {
        let mode = STAGES[row].mode as usize;
        assert!(index[mode] == u8::MAX, "two rows for one path stage");
        index[mode] = row as u8;
        row += 1;
    }
    index
};

impl PathStage {
    pub(crate) fn of(mode: u32) -> &'static Self {
        INDEX.get(mode as usize).and_then(|&row| STAGES.get(row as usize))
            .unwrap_or_else(|| panic!("unknown path stage {mode}"))
    }

    pub(crate) fn flight_connection(&self) -> bool {
        self.flight == Flight::Only && self.launch == Launch::Queue(QUEUE_CONNECTION)
    }

    pub(crate) fn thin_sheet_connection(&self) -> bool {
        matches!(self.mode, crate::slang_forward::SURFACE_STAGE | 9)
    }

    /// Setup library engines in setup order.
    pub(crate) fn engines() -> impl Iterator<Item = &'static Self> {
        STAGES.iter().filter(|stage| stage.kind == Kind::Engine)
    }

    /// The stage whose program dispatches this one.
    pub(crate) fn program(&self) -> u32 {
        match self.kind { Kind::Alias(program) => program, _ => self.mode }
    }

    /// The stage this one's shader is installed for.
    pub(crate) fn installs_for(&self) -> u32 {
        match self.kind { Kind::Variant(stage) => stage, _ => self.mode }
    }

    /// The stage dispatched with this one's program and a different queue.
    pub(crate) fn alias(&self) -> Option<&'static Self> {
        STAGES.iter().find(|stage| stage.kind == Kind::Alias(self.mode))
    }

    pub(crate) fn queue_word(&self) -> Option<u32> {
        match self.launch { Launch::Queue(word) => Some(word), _ => None }
    }
}

/// Whether a path stage can ever execute non-empty work during a photon light pass.
/// Photons traverse participating media for transmittance attenuation via
/// `MEDIUM_INTEGRATION_STAGE`, and never scatter in media or evaluate misses,
/// environment, shadow connections, NEE sampled sources, hair, subsurface walks,
/// implicit fields, lit-receiver phases, or catchers.
const fn photon_pass_stage(mode: u32) -> bool {
    matches!(
        mode,
        6 | MARKER_ADMIT_CAMERA | MARKER_CAMERA_BOUNDARY
            | CLOSEST_STAGE | MEDIUM_INTEGRATION_STAGE | 14 | BOUNDARY_CONTACT_STAGE | 10 | 11 | 44
            | AUTHORED_SURFACE_STAGE | PHOTON_SURFACE_STAGE
            | 15 | 5
    )
}

/// Ping-pong photon light-pass schedule for streaming wavefronts:
/// init (`reset_all`, `admit_camera`, `camera_boundary`), followed by even
/// (round 0) and odd (round 1) photon-reachable transport rounds each ending
/// with `MARKER_RESET_ROUND`. Returns `(stages, (even_start, odd_start, odd_end))`.
pub(crate) fn stream_light_pass(eye_round: &[u32]) -> (Vec<(usize, u32)>, (usize, usize, usize)) {
    let mut light = vec![(0, 6), (0, MARKER_ADMIT_CAMERA), (0, MARKER_CAMERA_BOUNDARY)];
    let even_start = light.len();
    let mut odd_start = even_start;
    for round in 0..2 {
        for &mode in eye_round {
            if mode < 64 && mode != PHOTON_SURFACE_STAGE {
                let mapped = if mode == SURFACE_STAGE { PHOTON_SURFACE_STAGE } else { mode };
                if photon_pass_stage(mapped) { light.push((round, mapped)); }
            }
        }
        light.push((round, MARKER_RESET_ROUND));
        if round == 0 { odd_start = light.len(); }
    }
    let odd_end = light.len();
    (light, (even_start, odd_start, odd_end))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stream_light_pass_builds_ping_pong_photon_rounds_without_refill() {
        let (light, (even_start, odd_start, odd_end)) = stream_light_pass(&ROUND);
        assert_eq!(odd_end, light.len());
        assert_eq!(&light[..even_start], &[(0, 6), (0, MARKER_ADMIT_CAMERA), (0, MARKER_CAMERA_BOUNDARY)]);
        let even = &light[even_start..odd_start];
        let odd = &light[odd_start..odd_end];
        assert_eq!(even.len(), odd.len());
        assert_eq!(even.last(), Some(&(0, MARKER_RESET_ROUND)));
        assert_eq!(odd.last(), Some(&(1, MARKER_RESET_ROUND)));
        assert!(even.iter().any(|&(_, mode)| mode == PHOTON_SURFACE_STAGE));
        assert!(odd.iter().any(|&(_, mode)| mode == PHOTON_SURFACE_STAGE));
        for &(round, mode) in even.iter().chain(odd.iter()) {
            assert!(round < 2);
            assert_ne!(mode, SURFACE_STAGE);
            assert_ne!(mode, MARKER_REFILL_CAMERA);
            assert_ne!(mode, MARKER_CAMERA_BOUNDARY);
            assert!(mode == MARKER_RESET_ROUND || photon_pass_stage(mode), "unexpected mode {mode}");
        }
    }

    #[test]
    fn stage_table_is_consistent() {
        assert_eq!(STAGES[0].mode, SURFACE_STAGE, "Surface stage leads the stage table");
        assert_eq!(STAGES[1].mode, AUTHORED_SURFACE_STAGE, "authored surface caller follows Surface");
        for stage in &STAGES {
            assert_eq!(PathStage::of(stage.mode).mode, stage.mode);
            match stage.kind {
                // An alias's program branches on its marker to read the alias queue.
                Kind::Alias(program) => {
                    let program = PathStage::of(program);
                    assert_eq!(program.kind, Kind::Engine, "stage {}", stage.mode);
                    if matches!(stage.mode, MARKER_FINALIZE_PHOTONS | MARKER_REFILL_CAMERA | MARKER_RESET_ROUND) {
                        continue;
                    }
                    assert!(stage.queue_word().is_some() && program.queue_word().is_some(), "stage {}", stage.mode);
                    assert_eq!(program.alias().map(|alias| alias.mode), Some(stage.mode));
                    assert!(ROUND.contains(&stage.mode), "alias {} is never dispatched", stage.mode);
                }
                Kind::Variant(base) => assert_eq!(PathStage::of(base).kind, Kind::Engine),
                Kind::Engine => {}
            }
        }
        for (index, &mode) in ROUND.iter().enumerate() {
            let stage = PathStage::of(mode);
            assert!(!ROUND[..index].contains(&mode), "stage {mode} twice in a round");
            assert!(stage.queue_word().is_some(), "round stage {mode} needs a queue");
            assert_eq!(stage.installs_for(), mode, "round stage {mode} is a variant");
        }
    }
}
