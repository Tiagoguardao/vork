//! Unstable, internal: all Rust APIs in this crate are free to change.
//!
//! Retained, headless wgpu renderer. FrameSlot owns frame-private resources;
//! InstalledScene retains ordered compute state. Submit several slots before collecting.
//! install.rs builds the InstalledScene (materials.rs, pipelines.rs); graph.rs
//! compiles the pass order; frame.rs owns FrameSlot and walks it; values.rs
//! prepares per-frame values;
//! passes/ encodes each GPU pass.
// Diagnostics are best effort when a pipe consumer has disconnected.
#![cfg_attr(not(test), deny(clippy::print_stderr))]
macro_rules! diagnostic {
    ($($arg:tt)*) => {{
        use std::io::Write as _;
        let _ = writeln!(std::io::stderr().lock(), $($arg)*);
    }};
}

use std::io::Write as _;
// Expand to a binding in the caller's scope: an extra block would end the span early.
macro_rules! profile_span {
    ($guard:ident, $name:expr) => {
        #[cfg(feature = "frame-profile")]
        let $guard = crate::frame_profile::span($name);
    };
}

#[cfg(all(test, feature = "macci-capture"))]
mod macci_capture;
mod tool_report;
mod device_open;
#[cfg(any(target_os = "linux", target_os = "windows"))]
mod vulkan_runtime;
#[cfg(target_os = "linux")]
pub use vulkan_runtime::{explicit_driver_selection, legacy_vulkan_failure};
#[doc(hidden)]
pub fn vulkan_surface_stage_pipeline_label() -> String {
    slang_forward::vulkan_surface_stage_pipeline_label()
}
#[cfg(any(target_os = "linux", target_os = "windows"))]
mod path_trace;
mod warnings;
pub use warnings::{session_warnings, RenderWarning, warning_in_summary, warning_receipt_line, warning_summary_line};
#[cfg(feature = "test-support")]
pub use warnings::capture_render_warnings;
mod polygon;
mod subdivision;
mod modelling;
pub use modelling::{fracture, scatter_volume};
mod displacement;
use geometry::EvaluatedGeometry;
mod animation;
pub mod ask;
mod deformation;
mod attributes;
mod splats;
mod procedural_points;
mod buffers;
mod buffers_storage_planner;
mod vdb;
#[doc(hidden)]
pub use import::usd::{usd_component, validate_reader as validate_usd_reader};
pub use vdb::{VdbSetupState, vdb_helper_path, vdb_managed_helper, vdb_setup_platform, vdb_setup_state_path};
mod dense;
mod sparse_volume;
mod volume_emission;
mod bundles;
mod camera;
mod mesh_obstruction;
pub use camera::{CameraRecord, Orthographic};
mod compressed_textures;
mod gpu_bc7;
#[allow(dead_code)]
mod object_abi;
mod compute;
#[path = "compute/compute_trace.rs"]
mod compute_trace;
mod implicit_acceleration;
mod computed_geometry;
#[path = "compute/row_identity.rs"]
mod row_identity;
mod curves;
mod points;
mod point_publication;
pub(crate) mod constants;
pub mod failure;
#[doc(hidden)]
pub mod disk_cache;
mod ffmpeg_cache;
mod display_stats;
pub use display_stats::Exposure;
mod exr_codec;
pub use exr_codec::ExrCodec;
pub use png_output::PngDepth;
#[doc(hidden)]
pub mod fuzz;
mod gpu_memory;
mod residency;
pub mod realtime;
mod frame;
mod command_finish;
mod denoise;
mod geometry;
#[cfg(any(test, feature = "internal-meshcheck"))]
#[doc(hidden)]
pub mod meshcheck;
mod geometry_chain;
#[path = "compute/geometry_sampling.rs"]
mod geometry_sampling;
#[path = "compute/geometry_reference.rs"]
mod geometry_reference;
mod geometry_stage_source;
mod geometry_topology;
mod graph;
mod import;
/// The renderer's glTF reader, for callers that inspect an asset before rendering it.
pub use gltf;
pub fn open_gltf(path: &Path) -> Result<gltf::Gltf> { import::open(path) }
mod identity;
mod install;
mod take_capture;
mod take_playback;
pub use take_capture::PendingField;
mod std_warm;
mod terrain_erosion;
#[doc(hidden)]
pub use terrain_erosion::bake_terrain;
mod setup_audit;
mod materials;
mod proofs;
#[allow(dead_code)]
mod binding_abi;
mod forward_variant;
mod surface_native;
mod native;
mod photon_bounds;
#[cfg(target_os = "macos")]
mod metal_libraries;
mod resolve_native;
mod slang_forward;
mod passes;
mod pipelines;
pub use pipelines::{
    Admission as PipelineCacheAdmission, CacheSource as PipelineCacheSource,
    UnsupportedReason as PipelineCacheUnsupportedReason,
};
#[cfg(all(target_os = "linux", target_env = "gnu"))]
mod compile_idle;
#[cfg(all(target_os = "linux", target_env = "gnu"))]
pub use compile_idle::after_compile_reply;
mod plan;
mod probes;
mod output_run;
pub use output_run::incomplete_frames;
pub use output_run::publish_immutable;
mod asset_revision;
mod audio;
mod audio_output;
pub mod jpeg;
mod png_output;
mod programs;
#[cfg(test)]
mod hair;
mod fibre_transport;
mod compositor;
mod display_program;
pub(crate) mod output_device;
mod upload;
#[cfg(test)]
mod display_program_tests;
mod render_images;
mod ring;
mod raster_budget;
mod rt;
mod gpu_tlas;
mod instance_poses;
mod sampling;
mod shutter_warning;
mod shadow_envelope;
mod shadow_containment;
mod shadows;
pub mod shot;
mod texture_source;
#[doc(hidden)]
pub mod footage;
mod footage_canvas;
#[cfg(any(vork_nvdecode, vork_vtdecode))]
mod footage_device;
#[cfg(vork_vtdecode)]
mod footage_metal;
#[cfg(vork_nvdecode)]
mod footage_nvidia;
mod catcher;
mod raster_admission;
mod timing;
mod json_eq;
#[cfg(feature = "frame-profile")]
mod frame_profile;
mod mesh_exit;
mod transmission;
mod values;
mod view;
mod views;
pub mod measure;
use animation::{Asset, Deform, FrameDeform, Influence};
use anyhow::{Context, Result, bail, ensure};
use bytemuck::{Pod, Zeroable};
pub use frame::{
    AovPixels, FloatOutputs, FrameOutput, FrameReadback, FrameSlot, FrameTiming, LightingLayers,
    NonfiniteCounts, PathPassOutputs, ReadbackOutputs,
    ReadbackPrecision,
};
use glam::{Mat4, Vec3};
use install::EvalNode;
pub use install::{InstallOptions, InstalledScene};
pub use frame::{Reservations, FrameRedo, FrameRefused};
use materials::{Material, TextureInstaller};
use pipelines::CachedPipelines;
use plan::EffectPlan;
use std::{
    path::{Path, PathBuf},
    sync::{Arc, Mutex, OnceLock, mpsc},
    time::{Duration, Instant},
};
use vork_scene::{Node, NodeKind, Scene};

mod emitters;
mod emitter_weights;
mod environment;
mod ies;
mod environment_node;
mod environment_program;
mod camera_program;
mod camera_dispatch_native;
mod propagation;
mod aov;
pub mod cryptomatte;
pub use cryptomatte::{CryptoFrameStats, CryptoType};
mod medium;
mod lights;
mod light_temperature;
mod targets;
mod canvas;
mod canvas_host_memory;
mod canvas_parallel;
mod canvas_timing;
mod canvas_draw;
mod canvas_program;
mod canvas_images;
mod canvas_world;

use lights::{LightPlan, Light};

pub use constants::FRAMES_IN_FLIGHT;
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, serde::Serialize, serde::Deserialize)]
#[allow(non_snake_case)]
struct Vertex {
    POSITION: [f32; 3],
    NORMAL: [f32; 3],
    /// TEXCOORD_0 and TEXCOORD_1; material taps transform them per texture.
    TEXCOORD_0: [f32; 2],
    TEXCOORD_1: [f32; 2],
    /// Vec4 alignment; lane zero marks split generated face normals in deformation sources.
    pad: [f32; 2],
    COLOR_0: [f32; 4],
    TANGENT: [f32; 4],
}
impl Vertex {
    fn texcoord(&self, set: usize) -> [f32; 2] {
        match set {
            0 => self.TEXCOORD_0,
            1 => self.TEXCOORD_1,
            _ => unreachable!("unsupported TEXCOORD set"),
        }
    }
}
/// Only these channels change during skinning/morphing.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
#[allow(non_snake_case)]
struct DeformedVertex {
    POSITION: [f32; 3],
    NORMAL: [f32; 3],
    TANGENT: [f32; 4],
}
impl DeformedVertex {
    const BYTES: u64 = std::mem::size_of::<Self>() as u64;
    const WORDS: usize = std::mem::size_of::<Self>() / std::mem::size_of::<u32>();
    const NORMAL_WORD: usize = std::mem::offset_of!(Self, NORMAL) / std::mem::size_of::<u32>();
    const TANGENT_WORD: usize = std::mem::offset_of!(Self, TANGENT) / std::mem::size_of::<u32>();
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Object {
    model: Mat4,
    previous_model: Mat4,
    next_model: Mat4,
    opacity: [f32; 4],
    material_index: [u32; 4],
    /// x: named groups; y: ray visibility; z/w reserved.
    metadata: [u32; 4],
}
impl Object {
    fn new(model: Mat4) -> Self {
        Self {
            model,
            previous_model: model,
            next_model: model,
            opacity: [1., 0., 0., 0.],
            material_index: [0; 4],
            metadata: [0, constants::RAY_VISIBILITY_ALL, 0, 0],
        }
    }
}
// GPU residency stores affine rows, two poses and the attributes shading reads.
// Normal matrices are derived at the vertex, never retained per instance.
include!(concat!(env!("OUT_DIR"), "/gpu_object.rs"));
impl Object {
    fn gpu(&self) -> GpuObject {
        let rows = |m: Mat4| {
            let rows = m.transpose().to_cols_array_2d();
            [rows[0], rows[1], rows[2]]
        };
        GpuObject {
            model: rows(self.model),
            previous_model: rows(self.previous_model),
            next_model: rows(self.next_model),
            opacity: [self.opacity[0], self.opacity[1]],
            material_index: self.material_index[0],
            reserved: self.metadata[2],
            metadata: [self.metadata[0], if collapsed(self.model) { 0 } else { self.metadata[1] }],
            padding: [self.material_index[1], self.metadata[3]],
        }
    }
}
/// Singular placements are absent, including rank collapse through a parent.
fn collapsed(model: Mat4) -> bool {
    model.determinant() == 0.
}
/// Hidden mesh-local frames still run deformation/displacement preparation.
/// Supply a finite frame there; their placement/mask prevents any contribution.
fn inverse_or_identity(model: Mat4) -> Mat4 {
    if collapsed(model) { return Mat4::IDENTITY; }
    let inverse = model.inverse();
    if inverse.is_finite() {inverse} else {Mat4::IDENTITY}
}
fn gpu_objects(objects: &[Object]) -> Vec<GpuObject> {
    if objects.is_empty() {
        vec![GpuObject::zeroed()]
    } else {
        objects.iter().map(Object::gpu).collect()
    }
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniform {
    vp: Mat4,
    light_vp: Mat4,
    eye: [f32; 4],
    background: [f32; 3],
    light_count: f32,
    radiance: [f32; 4],
    params: [f32; 3],
    photon_launch_distance: f32,
    flags: [f32; 4],
    previous_vp: Mat4,
    next_vp: Mat4,
    inverse_vp: Mat4,
    view: Mat4,
    /// Radius, strength, exact-f32 packed Fast GI ray/step counts, resolution divisor.
    ao: [f32; 4],
    projection: [f32; 4],
    /// x: sampled thin-lens aperture radius in metres (0: pinhole or unsampled);
    /// y: focus distance; zw: one internal pixel in clip units for ray-hit footprints.
    lens: [f32; 4],
    aperture: [f32; 4],
    /// xy: current pass iteration and count; z: exposure count, including nominal
    /// control passes; w: accumulated denoising-guide flags.
    temporal: [f32; 4],
    environment: [f32; 4],
    environment_rotation: Mat4,
    environment_color: [f32; 4],
    environment_mean: [f32; 4],
    /// x: scene time in seconds of this sample (material programs' ctx.time).
    /// y: nominal u32 frame index, stored as bits so consecutive indices stay distinct.
    scene: [f32; 4],
    /// Shadowed-by selection: x group mask, y explicit wildcard.
    /// For surface lighting, z enables per-light receiver masks; w enables finite camera emitters.
    shadow_links: [u32; 4],
    /// x: sampled shadow bit plus sequence row offset; y: per-submission ray-query candidate budget (rt::candidate_allowance),
    /// z: full camera budget, w: subsurface flags.
    integrator: [u32; 4],
    /// Installed sequence offsets: x camera budget, y shutter sample budget; z screen trace limit (0 complete).
    /// w: visibility samples each exposure sample integrates in decoupled colour (the shade
    /// then writes the ambient controls), 0 otherwise.
    sampling: [u32; 4],
    /// x: ray mask plus LIGHT_LINK_ALL, y: LIGHT_LINK_WORD selection, z: raster transmission boundary limit, w: environment-only refraction.
    environment_links: [u32; 4],
    /// x: medium input word base in the common material buffer; y: ray emitter count;
    /// z: environment program input word base; w: environment visible to volume rays.
    medium: [u32; 4],
    /// x: render seed bits (f32 bitcast); yz: final output extent in pixels;
    /// w: display-program material word base.
    display: [f32; 4],
    /// x: compositor/denoiser source; y: nominal output time in seconds (view programs' ctx.time);
    /// z: nonzero when any live mesh emitter satisfies photon caustic compactness;
    /// w sampled-aperture CoC gain in internal pixels.
    post: [f32; 4],
    composite_projection: Mat4,
    /// Aperture radius metres, direct-accumulated path sample batch count (0 or 1 = single sample), focus depth metres, projective certificate.
    composite_optics: [f32; 4],
    /// NDC screen scale (xy), sampled aperture flag, lens sample count.
    composite_sensor: [f32; 4],
    /// Exposure open/close and current step open/close, absolute scene seconds.
    composite_shutter: [f32; 4],
    /// Step index/count, convergence sample count, spatial iterations per step.
    composite_step: [f32; 4],
    /// The camera sample this exposure sample's projection carries for every pixel:
    /// xy clip-space pixel jitter, zw camera-space lens offset in metres. The path
    /// integrator removes it and draws its own per pixel (path_sampler.slang).
    camera_sample: [f32; 4],
    camera_program: [u32; 4],
    /// Exact-field ray directory (offset/count), raster field presence, masks equivalent to GI for full-coverage triangles.
    field_geometry: [u32; 4],
    clay_key: [f32; 4],
    clay_fill: [f32; 4],
    clay_surface: [f32; 4],
    /// Live per-sample bounding sphere (center.xyz, radius) enclosing active caustic casters.
    photon_aperture: [f32; 4],
    preview_film: [f32; 4],
}
pub struct Renderer {
    recipe_capture: Option<Arc<disk_cache::setup_recipes::Recorder>>,
    probe_placement: Mutex<probes::placement::PlacementCache>,
    path_unavailable: Option<String>,
    setup_backend: SetupBackend,
    canvas_sample_counts: moda_engine::device::SampleCounts,
    unorm16_mips: materials::Unorm16MipSupport,
    canvas_pipelines: Option<moda_text_draw::device::PipelineDevice>,
    denoiser: Mutex<Option<denoise::Engine>>,
    failed_gpu_denoiser: std::sync::OnceLock<String>,
    command_finish: OnceLock<command_finish::CommandFinish>,
    raster_query_pool: std::sync::Arc<std::sync::Mutex<raster_budget::QueryPool>>,
    timestamp_marker: OnceLock<timing::Marker>,
    /// Numerical volume references can vary the internal integration grid.
    /// Equal high-bounce, nonadaptive transport for numerical cross-provider tests.
    #[cfg(any(test, feature = "test-support"))]
    #[doc(hidden)]
    pub reference_transport_bounces: Option<u32>,
    #[cfg(any(test, feature = "test-support"))]
    #[doc(hidden)]
    pub reference_transparent_bounces: Option<u32>,
    /// A smaller largest dielectric interior arena (materials::boundary_arena::limit).
    #[cfg(test)]
    pub(crate) dielectric_arena_cap: Option<u64>,
    #[cfg(test)]
    pub(crate) test_compute_fault_frames: Mutex<Vec<u32>>,
    /// Grouped submission timestamps, never a renderer setting.
    #[cfg(test)]
    pub(crate) test_gpu_segment_times: Option<std::sync::Arc<command_finish::SubmissionProbe>>,
    /// Replaces the scene-sized ray-query candidate allowance (the shader keeps its floor).
    #[cfg(test)]
    pub(crate) test_candidate_allowance: Option<u32>,
    #[cfg(test)]
    pub(crate) test_initial_candidate_allowance: Option<u32>,
    /// Test only: refuse larger path launches and record what each published.
    #[cfg(test)]
    pub(crate) test_path_launches: Option<Mutex<crate::graph::TestPathLaunches>>,
    /// Replaces a view's per-sample camera evaluation estimate (passes/decoupled.rs).
    #[cfg(test)]
    pub(crate) evaluation_estimate: Option<u64>,
    /// Test only: constrain evaluation storage without falsifying backend residency.
    #[cfg(test)]
    pub(crate) evaluation_memory: Option<u64>,
    pub(crate) max_texture_allocation: u64,
    /// The largest device-local memory heap (Vulkan) or the recommended
    /// working set (Metal); u64::MAX where the backend reports neither.
    pub(crate) device_memory: u64,
    /// Initial native headroom, bounded by device memory. Camera scheduling uses
    /// a stable quota; querying driver residency per view adds frame latency.
    pub(crate) camera_memory: u64,
    /// Usage sampled with camera_memory; downstream storage charges only growth.
    pub(crate) camera_memory_usage_at_creation: u64,
    /// Whether qualification lowered the native startup headroom.
    pub(crate) camera_memory_override_lowered: bool,
    pub(crate) errors: gpu_memory::Errors,
    pub(crate) residency: std::sync::Arc<residency::Ledger>,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    uploads: std::sync::Arc<upload::Uploads>,
    #[cfg_attr(not(any(target_os = "linux", test)), allow(dead_code))]
    adapter: wgpu::Adapter,
    pub adapter_info: wgpu::AdapterInfo,
    mode: DeviceMode,
    /// What this device was opened to provide (`Renderer::providing`).
    needs: DeviceNeeds,
    pub startup: Duration,
    pub startup_stages_ms: [(&'static str, f64); 4],
    disk_cache: disk_cache::Store,
    /// Owned pipeline-creation handle shared with background variant workers. It also saves the
    /// driver's pipeline cache and known-key ledger to the disk store.
    pub(crate) compiler: pipelines::Compiler,
    #[cfg(target_os = "macos")]
    metal_path: OnceLock<pipelines::CacheLoad<Option<pipelines::Compiler>>>,
    pipelines: pipelines::Registry,
    #[cfg(any(target_os="linux",target_os="windows"))]
    path_libraries: std::sync::Arc<path_trace::LibraryCache>,
    path_pool: passes::path::Pool,
    program_pipelines:
        Mutex<std::collections::HashMap<blake3::Hash, std::sync::Arc<CachedPipelines>>>,
    brdf: Mutex<Option<wgpu::TextureView>>,
    scattering_fits: OnceLock<wgpu::TextureView>,
    coated_scattering_fits: OnceLock<wgpu::TextureView>,
}
#[doc(hidden)]
pub enum SetupActivity { Reopen, Archive, PathArchive, Checkpoint, Warmup }

#[derive(Clone, Copy)]
enum DeviceMode {
    Hardware,
    Setup(Option<fn(&str, &Path)>, fn(SetupActivity) -> Result<()>),
    Noop(NoopWork),
}

#[derive(Clone, Copy)]
enum NoopWork {
    #[cfg(test)]
    Compile,
    ReleaseUnits,
    Recipes,
    Check { shaders: bool },
}

impl DeviceMode {
    fn noop(self) -> bool {
        matches!(self, Self::Noop(_))
    }
}

#[derive(Clone, Copy)]
enum DevicePurpose {
    Render,
    #[cfg(target_os = "linux")]
    ProbeExistingSeed,
    #[cfg(target_os = "linux")]
    ProbeDownloadableSeed,
}

struct OpenedDevice {
    adapter: wgpu::Adapter,
    info: wgpu::AdapterInfo,
    device: wgpu::Device,
    queue: wgpu::Queue,
    errors: gpu_memory::Errors,
    path_unavailable: Option<String>,
    max_texture_allocation: u64,
    device_memory: u64,
    instance_ms: f64,
    adapter_ms: f64,
    device_start: Instant,
}

/// What work needs from the device beyond what every device vork opens has. Opening a device with a need costs
/// whether or not the work uses it (a ray-capable Vulkan device starts the driver's ray runtime), so a device is
/// opened for the scene it will draw (`rt::device_needs`), and a process that keeps its device replaces it with
/// one that provides more when a later scene needs more (`Renderer::providing`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct DeviceNeeds {
    /// Hardware ray queries: acceleration structures and the techniques that trace them.
    pub(crate) ray_queries: bool,
    /// Prefer array attachments when opening a device. Existing devices can draw the scalar path.
    pub(crate) prefer_layered_captures: bool,
}
impl DeviceNeeds {
    /// Everything vork can use: a renderer opened before its scenes are known.
    pub(crate) const ALL: Self = Self { ray_queries: true, prefer_layered_captures: true };
    /// Both needs together.
    pub(crate) fn with(self, other: Self) -> Self {
        Self { ray_queries: self.ray_queries || other.ray_queries, prefer_layered_captures: self.prefer_layered_captures || other.prefer_layered_captures }
    }
    /// Whether a device opened for `self` provides all of `needs`.
    fn covers(self, needs: Self) -> bool {
        !needs.ray_queries || self.ray_queries
    }
}

impl Drop for Renderer {
    fn drop(&mut self) {
        // The CLI exits after delivering its terminal reply. Keep native owners alive
        // until then: their last drops drain the queue and join pipeline workers.
        if self.errors.health().session.is_lost() {
            if !self.noop() { std::mem::forget(self.queue.clone()); }
            drop(self.canvas_pipelines.take());
            crate::timing::forget(&self.device);
            return;
        }
        // Canvas workers can request a save as they finish compiling.
        drop(self.canvas_pipelines.take());
        let _ = self.compiler.settle();
        #[cfg(target_os = "macos")]
        if let Some(path) = self.opened_metal_path_archive() {
            let _ = path.settle();
        }
        if self.errors.health().session.is_lost() {
            if !self.noop() { std::mem::forget(self.queue.clone()); }
        } else {
            let _ = self.compiler.save();
            self.compiler.close_saves();
            #[cfg(target_os = "macos")]
            if let Some(path) = self.opened_metal_path_archive() {
                path.finish_save();
                path.close_saves();
            }
            #[cfg(any(target_os="linux",target_os="windows"))]
            if let Some(path) = self.path_libraries.opened_cache() {
                path.finish_save();
                path.close_saves();
            }
        }
        crate::timing::forget(&self.device);
    }
}
#[cfg(target_os = "linux")]
#[derive(Debug)]
struct NoPackagedPipelineSeed(String, String);

#[cfg(target_os = "linux")]
impl std::fmt::Display for NoPackagedPipelineSeed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} (driver {}): no matching NVIDIA pipeline seed", self.0, self.1)
    }
}

#[cfg(target_os = "linux")]
impl std::error::Error for NoPackagedPipelineSeed {}

/// Set the render worker memory allowance before opening its device.
pub fn set_gpu_memory_budget(mib: std::num::NonZeroU32) {
    wgpu::hal::worker_memory::set_limit(mib);
}

/// The GPU a process renders on: `vork render --gpu N` / `vork setup --gpu N` (through `select_gpu`) or
/// `VORK_GPU=N`, the Nth hardware GPU in PCI bus order (nvidia-smi's index). Unset, wgpu's high-performance
/// choice. One process per GPU is how a multi-GPU machine splits a frame range; the cache is shared, since its
/// device key ignores where a card sits. `cpu` explicitly selects a software adapter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuSelection { Hardware(usize), Cpu }
impl std::str::FromStr for GpuSelection {
    type Err = anyhow::Error;
    fn from_str(value: &str) -> Result<Self> {
        if value == "cpu" { return Ok(Self::Cpu); }
        value.parse().map(Self::Hardware).map_err(|_| anyhow::anyhow!("invalid GPU selection {value:?}; use a hardware GPU index (0, 1, ...) or cpu"))
    }
}
impl std::fmt::Display for GpuSelection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self { Self::Hardware(index) => write!(f, "{index}"), Self::Cpu => f.write_str("cpu") }
    }
}
static GPU_INDEX: OnceLock<GpuSelection> = OnceLock::new();
pub fn select_gpu(index: GpuSelection) {
    let _ = GPU_INDEX.set(index);
}
pub fn selected_gpu() -> Result<Option<GpuSelection>> {
    gpu_index_with_override(std::env::var("VORK_GPU").ok().as_deref(), GPU_INDEX.get().copied())
}
fn gpu_index_with_override(env: Option<&str>, explicit: Option<GpuSelection>) -> Result<Option<GpuSelection>> {
    if let Some(selection) = explicit { return Ok(Some(selection)); }
    gpu_index(env)
}
fn gpu_index(env: Option<&str>) -> Result<Option<GpuSelection>> {
    match env.map(str::trim) {
        None | Some("") => Ok(None),
        Some(value) => value.parse().map(Some),
    }
}
/// Discovery found no adapter or the adapter lacks a required capability.
/// Optional GPU work can use its host implementation on this outcome.
#[derive(Debug)]
pub(crate) struct NoEligibleAdapter(pub String);

impl std::fmt::Display for NoEligibleAdapter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for NoEligibleAdapter {}

/// Hardware adapters in PCI bus order (software adapters such as lavapipe excluded); a stable sort, so
/// adapters that report no bus address keep the driver's order.
fn gpu_order(adapters: &[wgpu::AdapterInfo]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..adapters.len()).filter(|&i| adapters[i].device_type != wgpu::DeviceType::Cpu).collect();
    order.sort_by(|&a, &b| adapters[a].device_pci_bus_id.cmp(&adapters[b].device_pci_bus_id));
    order
}

fn hardware_adapter_index(adapters: &[wgpu::AdapterInfo], index: usize) -> Result<usize> {
    let order = gpu_order(adapters);
    if order.is_empty() {
        return Err(anyhow::anyhow!(
            "GPU {index} was requested (--gpu or VORK_GPU), but no hardware GPU adapters were found."
        ).context(rt::NoSupportedGpu));
    }
    order.get(index).copied().with_context(|| format!(
        "GPU {index} was requested (--gpu or VORK_GPU), but this machine has {} GPU(s); use 0 to {}",
        order.len(), order.len() - 1,
    ))
}

fn material_table_features() -> wgpu::Features {
    // The scene material table indexes texture and sampler arrays per fragment.
    wgpu::Features::TEXTURE_BINDING_ARRAY
        | wgpu::Features::SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING
        | wgpu::Features::PARTIALLY_BOUND_BINDING_ARRAY
}

#[derive(Clone, Copy)]
struct AdapterRequirements {
    required: wgpu::Features,
    requested_rays: wgpu::Features,
    allow_cpu: bool,
}

impl AdapterRequirements {
    fn new(requested_rays: wgpu::Features, selected: Option<GpuSelection>) -> Self {
        Self {
            required: rt::HIT_BUFFER_FEATURES | wgpu::Features::EXPERIMENTAL_RAY_QUERY,
            requested_rays,
            allow_cpu: cfg!(any(test, feature = "test-support")) || selected == Some(GpuSelection::Cpu),
        }
    }

    fn enabled_rays(self, features: wgpu::Features) -> wgpu::Features {
        self.requested_rays & features
    }

    fn check_driver<D: Default>(
        self, info: &wgpu::AdapterInfo, features: wgpu::Features, integer_msaa: bool,
        nvidia_ray_driver: impl FnOnce() -> Result<D>,
    ) -> Result<D> {
        rt::check_adapter_requirements(info, features, self.required, self.allow_cpu)?;
        check_render_features(&info.name, features, integer_msaa)?;
        if cfg!(target_os = "linux")
            && !self.enabled_rays(features).is_empty()
            && info.backend == wgpu::Backend::Vulkan
            && info.vendor == constants::NVIDIA_VENDOR_ID
        {
            return nvidia_ray_driver();
        }
        Ok(D::default())
    }
}

fn check_adapter(
    adapter: &wgpu::Adapter, requirements: AdapterRequirements, _loss: &failure::SessionLoss,
) -> Result<Option<libloading::Library>> {
    let integer_msaa = adapter.get_texture_format_features(wgpu::TextureFormat::Rgba32Uint)
        .flags.contains(wgpu::TextureFormatFeatureFlags::MULTISAMPLE_X4);
    let info = adapter.get_info();
    requirements.check_driver(&info, adapter.features(), integer_msaa, || {
        #[cfg(target_os = "linux")]
        {
            let hal = unsafe { adapter.as_hal::<wgpu::hal::api::Vulkan>() }.context("Vulkan adapter unavailable")?;
            vulkan_runtime::nvidia_ray_driver(&hal, &info.name, _loss)
        }
        #[cfg(not(target_os = "linux"))]
        Ok(None)
    })
}

fn check_render_features(name: &str, features: wgpu::Features, integer_msaa: bool) -> Result<()> {
    ensure!(
        features.contains(wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES)
            && integer_msaa,
        NoEligibleAdapter("4x integer object ID target unsupported".into())
    );
    ensure!(
        features.contains(wgpu::Features::PASSTHROUGH_SHADERS),
        NoEligibleAdapter(format!(
            "the renderer's Slang shaders need passthrough shader modules; adapter {} lacks them",
            name
        ))
    );
    ensure!(
        features.contains(wgpu::Features::TIMESTAMP_QUERY),
        NoEligibleAdapter("GPU timestamp queries are required".into())
    );
    ensure!(
        features.contains(material_table_features()),
        NoEligibleAdapter(format!(
            "the material table needs {:?}; adapter {} lacks it",
            material_table_features() - features,
            name
        ))
    );
    Ok(())
}

// Enumerate only after the normal high-performance request returned an ineligible device.
async fn eligible_adapter<T, D>(
    preferred: T,
    alternatives: impl Future<Output = Vec<T>>,
    inspect: impl Fn(&T) -> (String, Result<D>),
    rank: impl Fn(&T) -> (u8, u64, String),
) -> Result<(T, D)> {
    let (name, rejection) = inspect(&preferred);
    let error = match rejection {
        Ok(driver) => return Ok((preferred, driver)),
        Err(error) if error.is::<failure::GpuLost>() => return Err(error),
        Err(error) => error,
    };
    let mut capability_only = true;
    let mut reasons = Vec::new();
    let mut record = |name: String, error: anyhow::Error| {
        let reason = if let Some(refusal) = error.downcast_ref::<NoEligibleAdapter>() {
            format!("{name}: {refusal}")
        } else {
            capability_only = false;
            format!("{name}: {error:#}")
        };
        if !reasons.contains(&reason) {
            let _ = writeln!(std::io::stderr(), "Skipping GPU {reason}");
            reasons.push(reason);
        }
    };
    record(name, error);
    let mut best = None;
    for adapter in alternatives.await {
        let (name, result) = inspect(&adapter);
        match result {
            Ok(driver) => {
                let score = rank(&adapter);
                if best.as_ref().is_none_or(|(previous, _)| score > *previous) {
                    best = Some((score, (adapter, driver)));
                }
            }
            Err(error) if error.is::<failure::GpuLost>() => return Err(error),
            Err(error) => record(name, error),
        }
    }
    if let Some((_, adapter)) = best { return Ok(adapter); }
    let reasons = reasons.join("; ");
    if capability_only {
        return Err(anyhow::Error::new(NoEligibleAdapter(format!("No eligible adapter: {reasons}"))).context(rt::NoSupportedGpu));
    }
    anyhow::bail!("GPU selection failed: {reasons}")
}

fn fallback_rank(kind: wgpu::DeviceType, memory: u64, identity: String) -> (u8, u64, String) {
    let priority = match kind {
        wgpu::DeviceType::DiscreteGpu => 2,
        wgpu::DeviceType::IntegratedGpu => 1,
        _ => 0,
    };
    (priority, memory, identity)
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn vulkan_memory_properties(hal: &wgpu::hal::vulkan::Adapter) -> ash::vk::PhysicalDeviceMemoryProperties {
    unsafe { hal.shared_instance().raw_instance().get_physical_device_memory_properties(hal.raw_physical_device()) }
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn device_local_heaps(memory: &ash::vk::PhysicalDeviceMemoryProperties) -> impl Iterator<Item = u64> {
    memory.memory_heaps_as_slice().iter()
        .filter(|heap| heap.flags.contains(ash::vk::MemoryHeapFlags::DEVICE_LOCAL))
        .map(|heap| heap.size)
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn fallback_memory(memory: &ash::vk::PhysicalDeviceMemoryProperties) -> u64 {
    device_local_heaps(memory).sum()
}

#[cfg(all(test, any(target_os = "linux", target_os = "windows")))]
#[test]
fn fallback_memory_counts_all_device_local_heaps_but_excludes_host_memory() {
    use ash::vk::{MemoryHeap, MemoryHeapFlags, PhysicalDeviceMemoryProperties};
    let local = MemoryHeapFlags::DEVICE_LOCAL;
    let mut memory = PhysicalDeviceMemoryProperties { memory_heap_count: 3, ..Default::default() };
    memory.memory_heaps[..3].copy_from_slice(&[
        MemoryHeap::default().size(8 << 30).flags(local),
        MemoryHeap::default().size(64 << 30),
        MemoryHeap::default().size(4 << 30).flags(local),
    ]);
    assert_eq!(fallback_memory(&memory), 12 << 30);
}

async fn default_render_adapter(
    instance: &wgpu::Instance, backends: wgpu::Backends, preferred: wgpu::Adapter, requirements: AdapterRequirements, loss: &failure::SessionLoss,
) -> Result<(wgpu::Adapter, Option<libloading::Library>)> {
    eligible_adapter(preferred, async { instance.enumerate_adapters(backends).await }, |adapter| {
        (adapter.get_info().name, check_adapter(adapter, requirements, loss))
    }, |adapter| {
        let info = adapter.get_info();
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        let memory = unsafe { adapter.as_hal::<wgpu::hal::api::Vulkan>() }
            .map(|hal| fallback_memory(&vulkan_memory_properties(&hal))).unwrap_or_default();
        #[cfg(not(any(target_os = "linux", target_os = "windows")))]
        let memory = 0;
        fallback_rank(info.device_type, memory, format!("{} {}", info.device_pci_bus_id, info.name))
    }).await
}

async fn select_opened_adapter<T, D, FSel, FPref, FFall>(
    noop: bool,
    selected: Option<GpuSelection>,
    purpose: DevicePurpose,
    choose_selected: impl FnOnce(GpuSelection) -> FSel,
    request_preferred: impl FnOnce() -> FPref,
    default_adapter: impl FnOnce(T) -> FFall,
    info_of: impl Fn(&T) -> wgpu::AdapterInfo,
    has_seed_candidate: impl Fn(&T, bool) -> bool,
    check_selected: impl FnOnce(&T) -> Result<Option<D>>,
) -> Result<(T, wgpu::AdapterInfo, Option<D>)>
where
    FSel: Future<Output = Result<T>>,
    FPref: Future<Output = Result<T>>,
    FFall: Future<Output = Result<(T, Option<D>)>>,
{
    let (adapter, mut driver) = if let Some(selection) = selected {
        (choose_selected(selection).await?, None)
    } else {
        let preferred = request_preferred().await?;
        if noop { (preferred, None) } else { default_adapter(preferred).await? }
    };
    let info = info_of(&adapter);
    #[cfg(target_os = "linux")]
    if !matches!(purpose, DevicePurpose::Render)
        && (info.vendor != constants::NVIDIA_VENDOR_ID
            || !has_seed_candidate(&adapter, matches!(purpose, DevicePurpose::ProbeDownloadableSeed)))
    {
        return Err(NoPackagedPipelineSeed(info.name, info.driver_info).into());
    }
    #[cfg(not(target_os = "linux"))]
    let _ = (purpose, has_seed_candidate);
    if !noop && selected.is_some() {
        driver = check_selected(&adapter)?;
    }
    Ok((adapter, info, driver))
}

#[test]
fn eligibility_skips_rejected_adapters_and_reports_each_reason() {
    let full = wgpu::Features::all();
    let preferred = ("integrated", full - wgpu::Features::TIMESTAMP_QUERY, true);
    let discrete = ("discrete", full, true);
    let inspect = |&(name, features, msaa): &(&str, _, _)| {
        (name.to_owned(), check_render_features(name, features, msaa))
    };
    let choose = |first, rest| pollster::block_on(eligible_adapter(first, std::future::ready(rest), inspect, |_| (0, 0, String::new())));
    assert_eq!(choose(preferred, vec![preferred, discrete]).unwrap().0, discrete);
    assert_eq!(choose(discrete, vec![preferred]).unwrap().0, discrete);
    let error = choose(preferred, vec![("external", full, false)]).unwrap_err();
    assert!(error.is::<NoEligibleAdapter>());
    assert!(error.is::<rt::NoSupportedGpu>());
    let diagnostic = format!("{error:#}");
    assert!(diagnostic.contains("integrated: GPU timestamp queries are required"), "{diagnostic}");
    assert!(diagnostic.contains("external: 4x integer object ID target unsupported"), "{diagnostic}");
}

#[cfg(all(test, target_os = "linux"))]
#[test]
fn vulkan_admission_requires_ray_queries_and_checks_cuda_only_when_enabled() {
    let mut info = wgpu::AdapterInfo {
        name: "Vulkan test adapter".into(), vendor: constants::NVIDIA_VENDOR_ID, device: 0,
        device_type: wgpu::DeviceType::DiscreteGpu, device_pci_bus_id: String::new(),
        driver: "NVIDIA".into(), driver_info: String::new(), backend: wgpu::Backend::Vulkan,
        subgroup_min_size: 32, subgroup_max_size: 32, transient_saves_memory: false,
    };
    let rays = wgpu::Features::EXPERIMENTAL_RAY_QUERY;
    let raster = wgpu::Features::all() - rays;
    let full = raster | rays;
    let with_rays = AdapterRequirements { allow_cpu: false, ..AdapterRequirements::new(rays, None) };
    let cuda_unavailable = || -> Result<()> { anyhow::bail!("GPU hidden from CUDA") };
    let missing_rays = with_rays.check_driver(&info, raster, true, cuda_unavailable).unwrap_err();
    assert!(missing_rays.is::<NoEligibleAdapter>() && missing_rays.is::<rt::NoSupportedGpu>(), "{missing_rays:#}");
    let error = with_rays.check_driver(&info, full, true, cuda_unavailable).unwrap_err();
    assert_eq!(error.to_string(), "GPU hidden from CUDA");
    let no_rays = AdapterRequirements { allow_cpu: false, ..AdapterRequirements::new(wgpu::Features::empty(), None) };
    assert!(no_rays.check_driver(&info, raster, true, cuda_unavailable).unwrap_err().is::<rt::NoSupportedGpu>());
    assert!(no_rays.check_driver(&info, full, true, cuda_unavailable).is_ok());
    info.vendor = 0x8086;
    assert!(with_rays.check_driver(&info, full, true, cuda_unavailable).is_ok());
    info.device_type = wgpu::DeviceType::Cpu;
    assert!(with_rays.check_driver(&info, full, true, cuda_unavailable).unwrap_err().is::<rt::NoSupportedGpu>());
    let cpu = AdapterRequirements { allow_cpu: true, ..with_rays };
    assert!(cpu.check_driver(&info, full, true, cuda_unavailable).is_ok());
    assert!(cpu.check_driver(&info, raster, true, cuda_unavailable).unwrap_err().is::<rt::NoSupportedGpu>());
}

#[test]
fn automatic_selection_retains_the_driver_of_a_usable_candidate() {
    // Both devices pass the Vulkan feature checks. Their driver admissions differ.
    for reason in ["missing libcuda.so.1", "GPU hidden from CUDA"] {
        let inspect = |&name: &&str| {
            let driver = if name == "preferred" { Err(anyhow::anyhow!("{reason}")) } else { Ok("loaded driver") };
            (name.to_owned(), driver)
        };
        let choose = |rest| pollster::block_on(eligible_adapter(
            "preferred", std::future::ready(rest), inspect, |_| (0, 0, String::new()),
        ));
        assert_eq!(choose(vec!["preferred", "second"]).unwrap(), ("second", "loaded driver"));
        let error = choose(vec!["preferred"]).unwrap_err();
        assert!(format!("{error:#}").contains(&format!("preferred: {reason}")));
    }
}

#[test]
fn driver_failure_prevents_capability_fallback_in_either_order() {
    let inspect = |&name: &&str| {
        let error = match name {
            "NVIDIA" => anyhow::anyhow!("GPU hidden from CUDA"),
            _ => anyhow::Error::new(NoEligibleAdapter("missing ray queries".into())).context(rt::NoSupportedGpu),
        };
        (name.to_owned(), Err::<(), _>(error))
    };
    for (preferred, rest) in [("NVIDIA", vec![]), ("NVIDIA", vec!["CPU"]), ("CPU", vec!["NVIDIA"])] {
        let error = pollster::block_on(eligible_adapter(
            preferred, std::future::ready(rest), inspect, |_| (0, 0, String::new()),
        )).unwrap_err();
        assert!(!error.is::<NoEligibleAdapter>());
        assert!(!error.is::<rt::NoSupportedGpu>());
        let diagnostic = format!("{error:#}");
        assert!(diagnostic.contains("NVIDIA: GPU hidden from CUDA"));
        assert!(!diagnostic.contains(&rt::NoSupportedGpu.to_string()));
    }
}

#[test]
fn fallback_ranks_eligible_adapters_in_both_orders() {
    use wgpu::DeviceType::{DiscreteGpu, IntegratedGpu};
    let missing = ("missing timestamp", DiscreteGpu, 64, false);
    let integrated = ("integrated", IntegratedGpu, 32, true);
    let small = ("discrete", DiscreteGpu, 8, true);
    let large = ("Intel discrete", DiscreteGpu, 16, true);
    for rest in [vec![small, integrated, large], vec![integrated, large, small]] {
        let selected = pollster::block_on(eligible_adapter(missing, std::future::ready(rest), |&(name, _, _, ok)| {
            (name.to_owned(), if ok { Ok(()) } else { Err(anyhow::anyhow!("missing timestamp")) })
        }, |&(name, kind, memory, _)| fallback_rank(kind, memory, name.into()))).unwrap();
        assert_eq!(selected.0, large);
    }
}

const CPU_ADAPTER_UNAVAILABLE: &str = "No CPU Vulkan adapter with ray queries and storage buffer arrays. To select a hardware GPU, use --gpu 0 or VORK_GPU=0.";

fn cpu_adapter_index(
    adapters: impl IntoIterator<Item = (wgpu::AdapterInfo, wgpu::Features)>, requirements: AdapterRequirements,
) -> Result<usize> {
    adapters.into_iter().position(|(info, features)| {
        info.device_type == wgpu::DeviceType::Cpu
            && rt::check_adapter_requirements(&info, features, requirements.required, requirements.allow_cpu).is_ok()
    }).context(CPU_ADAPTER_UNAVAILABLE)
}

#[test]
fn explicit_hardware_selection_reports_no_gpu_or_invalid_index() {
    let mut adapter = wgpu::AdapterInfo {
        name: "synthetic".into(), vendor: 0, device: 0, device_type: wgpu::DeviceType::Cpu,
        device_pci_bus_id: String::new(), driver: String::new(), driver_info: String::new(),
        backend: wgpu::Backend::Vulkan, subgroup_min_size: 32, subgroup_max_size: 32,
        transient_saves_memory: false,
    };
    for adapters in [&[][..], std::slice::from_ref(&adapter)] {
        let error = hardware_adapter_index(adapters, 0).unwrap_err();
        let diagnostic = failure::diagnostic(&error);
        assert!(error.is::<rt::NoSupportedGpu>(), "{diagnostic}");
        assert!(diagnostic.contains("https://voyager.so/cloud/vork") && !diagnostic.contains("use 0 to 0"), "{diagnostic}");
    }
    adapter.device_type = wgpu::DeviceType::DiscreteGpu;
    assert_eq!(hardware_adapter_index(std::slice::from_ref(&adapter), 0).unwrap(), 0);
    let error = hardware_adapter_index(&[adapter], 1).unwrap_err();
    assert!(!error.is::<rt::NoSupportedGpu>());
    assert!(error.to_string().contains("has 1 GPU(s); use 0 to 0"));
}

#[test]
fn explicit_cpu_selection_reports_the_requested_backend() {
    let required = wgpu::Features::EXPERIMENTAL_RAY_QUERY | rt::HIT_BUFFER_FEATURES;
    let requirements = AdapterRequirements::new(wgpu::Features::EXPERIMENTAL_RAY_QUERY, Some(GpuSelection::Cpu));
    let candidate = |device_type, features| (wgpu::AdapterInfo {
        name: "synthetic".into(), vendor: 0, device: 0, device_type, device_pci_bus_id: String::new(),
        driver: String::new(), driver_info: String::new(), backend: wgpu::Backend::Vulkan,
        subgroup_min_size: 32, subgroup_max_size: 32, transient_saves_memory: false,
    }, features);
    let hardware = candidate(wgpu::DeviceType::DiscreteGpu, required);
    let unsuitable = candidate(wgpu::DeviceType::Cpu, wgpu::Features::empty());
    let raster = candidate(wgpu::DeviceType::Cpu, rt::HIT_BUFFER_FEATURES);
    for adapters in [&[hardware.clone()][..], &[hardware.clone(), unsuitable.clone()], &[hardware.clone(), raster.clone()]] {
        let error = cpu_adapter_index(adapters.iter().cloned(), requirements).unwrap_err();
        let diagnostic = failure::diagnostic(&error);
        assert!(!error.is::<rt::NoSupportedGpu>(), "{diagnostic}");
        assert!(diagnostic.contains("No CPU Vulkan adapter") && diagnostic.contains("--gpu 0"), "{diagnostic}");
        assert!(!diagnostic.contains("https://voyager.so/cloud/vork"), "{diagnostic}");
    }
    let path = candidate(wgpu::DeviceType::Cpu, required);
    assert_eq!(cpu_adapter_index([hardware, unsuitable, raster, path], requirements).unwrap(), 3);
}

#[cfg(target_os = "linux")]
#[test]
fn packaged_seed_probes_use_default_adapter_fallback_without_rechecking() {
    use std::cell::Cell;
    let adapter_info = |name: &str, vendor, device_type| wgpu::AdapterInfo {
        name: name.into(), vendor, device: 0, device_type, device_pci_bus_id: String::new(),
        driver: String::new(), driver_info: "595.0".into(), backend: wgpu::Backend::Vulkan,
        subgroup_min_size: 32, subgroup_max_size: 32, transient_saves_memory: false,
    };
    let full = wgpu::Features::all();
    let rayless = full - wgpu::Features::EXPERIMENTAL_RAY_QUERY;
    let igpu = (adapter_info("Intel iGPU", 0x8086, wgpu::DeviceType::IntegratedGpu), rayless);
    let nvidia = (adapter_info("NVIDIA L4", constants::NVIDIA_VENDOR_ID, wgpu::DeviceType::DiscreteGpu), full);
    let amd = (adapter_info("AMD RX", 0x1002, wgpu::DeviceType::DiscreteGpu), full);
    let requirements = AdapterRequirements { allow_cpu: false, ..AdapterRequirements::new(wgpu::Features::EXPERIMENTAL_RAY_QUERY, None) };

    for purpose in [DevicePurpose::Render, DevicePurpose::ProbeExistingSeed, DevicePurpose::ProbeDownloadableSeed] {
        let fallback_checks = Cell::new(0usize);
        let selected_checks = Cell::new(0usize);
        let seed_probes = Cell::new(0usize);
        let (chosen, info, driver) = pollster::block_on(select_opened_adapter(
            false,
            None,
            purpose,
            |_| std::future::ready(Err(anyhow::anyhow!("unexpected explicit selection"))),
            || std::future::ready(Ok(igpu.clone())),
            |preferred| {
                let alternatives = vec![igpu.clone(), nvidia.clone()];
                eligible_adapter(
                    preferred,
                    std::future::ready(alternatives),
                    |(info, features)| {
                        fallback_checks.set(fallback_checks.get() + 1);
                        let admitted = requirements.check_driver(info, *features, true, || Ok(Some("cuda")));
                        (info.name.clone(), admitted)
                    },
                    |(info, _)| fallback_rank(info.device_type, 0, info.name.clone()),
                )
            },
            |(info, _)| info.clone(),
            |(info, _), fetch| {
                seed_probes.set(seed_probes.get() + 1);
                assert_eq!(fetch, matches!(purpose, DevicePurpose::ProbeDownloadableSeed));
                info.name == "NVIDIA L4"
            },
            |_| {
                selected_checks.set(selected_checks.get() + 1);
                Ok(None)
            },
        )).unwrap();
        assert_eq!(chosen.0.name, "NVIDIA L4");
        assert_eq!(info.vendor, constants::NVIDIA_VENDOR_ID);
        assert_eq!(driver, Some("cuda"));
        assert_eq!(selected_checks.get(), 0, "default_render_adapter already checked the chosen adapter");
        assert!(fallback_checks.get() >= 2, "must inspect preferred and fallback adapters");
        assert_eq!(seed_probes.get(), usize::from(!matches!(purpose, DevicePurpose::Render)));
    }

    // When fallback selects an eligible non-NVIDIA adapter, seed probing returns
    // NoPackagedPipelineSeed without attempting to open a device.
    for purpose in [DevicePurpose::ProbeExistingSeed, DevicePurpose::ProbeDownloadableSeed] {
        let error = pollster::block_on(select_opened_adapter(
            false,
            None,
            purpose,
            |_| std::future::ready(Err(anyhow::anyhow!("unexpected explicit selection"))),
            || std::future::ready(Ok(igpu.clone())),
            |preferred| {
                let alternatives = vec![igpu.clone(), amd.clone()];
                eligible_adapter(
                    preferred,
                    std::future::ready(alternatives),
                    |(info, features)| (info.name.clone(), requirements.check_driver(info, *features, true, || Ok(None::<&str>))),
                    |(info, _)| fallback_rank(info.device_type, 0, info.name.clone()),
                )
            },
            |(info, _)| info.clone(),
            |_, _| panic!("non-NVIDIA adapter must be refused before seed candidate lookup"),
            |_| panic!("default selection must not re-run selected adapter checks"),
        )).unwrap_err();
        assert!(error.is::<NoPackagedPipelineSeed>(), "{error:#}");
        assert!(error.to_string().contains("AMD RX"), "{error:#}");
    }

    // Explicit --gpu selection still runs check_selected once after the seed check passes.
    let explicit_checks = Cell::new(0usize);
    let (_, info, driver) = pollster::block_on(select_opened_adapter(
        false,
        Some(GpuSelection::Hardware(0)),
        DevicePurpose::ProbeExistingSeed,
        |_| std::future::ready(Ok(nvidia.clone())),
        || std::future::ready(Err(anyhow::anyhow!("unexpected default request"))),
        |_| std::future::ready(Err(anyhow::anyhow!("unexpected default fallback"))),
        |(info, _)| info.clone(),
        |(info, _), fetch| !fetch && info.name == "NVIDIA L4",
        |(info, features)| {
            explicit_checks.set(explicit_checks.get() + 1);
            requirements.check_driver(info, *features, true, || Ok(Some("cuda")))
        },
    )).unwrap();
    assert_eq!(info.name, "NVIDIA L4");
    assert_eq!(driver, Some("cuda"));
    assert_eq!(explicit_checks.get(), 1);
}

// Adapter limits can exceed wgpu-core's fixed-capacity descriptor storage (the
// no-op adapter intentionally advertises allocation-sized limits).
fn bounded_device_limits(mut limits: wgpu::Limits) -> wgpu::Limits {
    limits.max_bind_groups = limits.max_bind_groups.min(wgpu::hal::MAX_BIND_GROUPS as u32);
    limits.max_vertex_buffers = limits.max_vertex_buffers.min(wgpu::hal::MAX_VERTEX_BUFFERS as u32);
    limits.max_color_attachments = limits.max_color_attachments.min(wgpu::hal::MAX_COLOR_ATTACHMENTS as u32);
    limits
}

#[test]
fn adapter_limits_respect_fixed_descriptor_capacities() {
    let limits = bounded_device_limits(wgpu::Limits {
        max_bind_groups: u32::MAX,
        max_vertex_buffers: u32::MAX,
        max_color_attachments: u32::MAX,
        max_bindings_per_bind_group: u32::MAX,
        max_non_sampler_bindings: u32::MAX,
        max_uniform_buffer_binding_size: u32::MAX.into(),
        ..Default::default()
    });
    // max_bind_groups also bounds bind groups in each pipeline layout.
    assert_eq!(limits.max_bind_groups, wgpu::hal::MAX_BIND_GROUPS as u32);
    assert_eq!(limits.max_vertex_buffers, wgpu::hal::MAX_VERTEX_BUFFERS as u32);
    assert_eq!(limits.max_color_attachments, wgpu::hal::MAX_COLOR_ATTACHMENTS as u32);
    assert!(limits.check_limits(&wgpu::hal::noop::CAPABILITIES.limits));
    let defaults = wgpu::Limits::default();
    assert_eq!(bounded_device_limits(defaults.clone()), defaults);
}

#[test]
fn gpu_selection_follows_pci_bus_order_and_skips_software_adapters() {
    let card = |bus: &str, device_type| wgpu::AdapterInfo {
        name: bus.into(), vendor: 0x10de, device: 0x27b8, device_type, device_pci_bus_id: bus.into(),
        driver: String::new(), driver_info: String::new(), backend: wgpu::Backend::Vulkan,
        subgroup_min_size: 32, subgroup_max_size: 32, transient_saves_memory: false,
    };
    let adapters = [card("0000:80:03.0", wgpu::DeviceType::DiscreteGpu), card("", wgpu::DeviceType::Cpu),
        card("0000:00:07.0", wgpu::DeviceType::DiscreteGpu), card("0000:80:02.0", wgpu::DeviceType::DiscreteGpu)];
    assert_eq!(gpu_order(&adapters), [2, 3, 0]);
    assert_eq!(gpu_index(Some(" 1 ")).unwrap(), Some(GpuSelection::Hardware(1)));
    assert_eq!(gpu_index(None).unwrap(), None);
    assert_eq!(gpu_index(Some("")).unwrap(), None);
    assert_eq!(gpu_index(Some("cpu")).unwrap(), Some(GpuSelection::Cpu));
    assert_eq!(gpu_index_with_override(Some("cpu"), Some(GpuSelection::Hardware(2))).unwrap(), Some(GpuSelection::Hardware(2)));
    assert_eq!(gpu_index_with_override(Some("invalid"), Some(GpuSelection::Cpu)).unwrap(), Some(GpuSelection::Cpu));
    for value in ["first", "CPU", "-1", "1.5", "lavapipe"] { assert!(gpu_index(Some(value)).is_err()); }
}

/// The backends this build can run. Each build embeds its platform's shaders
/// only (native.rs): Metal source on Apple, SPIR-V everywhere else.
fn supported_backends(selection: Option<&str>) -> Result<wgpu::Backends> {
    use wgpu::Backends;
    let (required, allowed, diagnostic) = if cfg!(target_vendor = "apple") {
        (Backends::METAL, Backends::METAL, "vork on macOS renders with Metal only, and this build carries no Vulkan shaders; unset WGPU_BACKEND or select metal")
    } else {
        (Backends::VULKAN, Backends::VULKAN | Backends::METAL, "this build renders with Vulkan only; unset WGPU_BACKEND or select vulkan")
    };
    let Some(selection) = selection else { return Ok(allowed) };
    let mut requested = Backends::empty();
    for token in selection.split(',') {
        requested |= match token.trim().to_ascii_lowercase().as_str() {
            "vk" | "vulkan" => Backends::VULKAN,
            "mtl" | "metal" => Backends::METAL,
            _ => anyhow::bail!("unsupported WGPU_BACKEND={selection:?}: vork supports only Vulkan and Metal; unset WGPU_BACKEND or select vulkan or metal"),
        };
    }
    ensure!(requested.contains(required) && allowed.contains(requested),
        "unsupported WGPU_BACKEND={selection:?}: {diagnostic}");
    Ok(requested)
}

#[test]
fn backend_selection_refuses_unsupported_and_unknown_tokens() {
    for selection in ["dx12", "gl", "webgpu", "noop", "vulkan,dx12", "vulkan,typo", ""] {
        assert!(supported_backends(Some(selection)).unwrap_err().to_string().contains("only Vulkan and Metal"));
    }
    if cfg!(target_vendor = "apple") {
        // An Apple build carries Metal shaders only: Vulkan is refused by name.
        assert_eq!(supported_backends(None).unwrap(), wgpu::Backends::METAL);
        assert_eq!(supported_backends(Some("Metal")).unwrap(), wgpu::Backends::METAL);
        for selection in ["vulkan", "VK, Metal", "metal,vk"] {
            let error = supported_backends(Some(selection)).unwrap_err().to_string();
            assert!(error.contains("Metal only") && error.contains("select metal"), "{error}");
        }
    } else {
        assert_eq!(supported_backends(None).unwrap(), wgpu::Backends::VULKAN | wgpu::Backends::METAL);
        for selection in ["metal", " MTL "] {
            let error = supported_backends(Some(selection)).unwrap_err().to_string();
            assert!(error.contains("Vulkan only") && error.contains("select vulkan"), "{error}");
        }
        assert_eq!(supported_backends(Some("VK, Metal")).unwrap(), supported_backends(None).unwrap());
    }
}

fn compile_adapter(info: &wgpu::AdapterInfo) -> String {
    let known = |text: &str| if text.trim().is_empty() { "unavailable".to_owned() } else { format!("{text:?}") };
    format!("{:?} ({:?}, vendor {:#06x}, driver {}, version {})",
        info.name, info.backend, info.vendor, known(&info.driver), known(&info.driver_info))
}

/// Parent-side publication after the native worker dies. This uses the same
/// atomic, checksummed cache store as a normal compilation.
pub fn record_pipeline_failure(path: &Path, message: &str) {
    let _ = disk_cache::write_entry(path, message.as_bytes());
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum SetupTier {
    Common,
    All,
}

/// The backend and whether the opened device can build its path catalogue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SetupBackend {
    Vulkan { path: bool },
    Metal { path: bool },
    Other,
}

impl SetupBackend {
    fn for_device(backend: wgpu::Backend, path: bool) -> Self {
        match backend {
            wgpu::Backend::Vulkan => Self::Vulkan { path },
            wgpu::Backend::Metal => Self::Metal { path },
            _ => Self::Other,
        }
    }

    fn path(self) -> Option<wgpu::Backend> {
        match self {
            Self::Vulkan { path: true } => Some(wgpu::Backend::Vulkan),
            Self::Metal { path: true } => Some(wgpu::Backend::Metal),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum ComputePhase {
    /// Library compute recipes that warm explicit driver pipelines (e.g. rigid).
    Pipelines(SetupTier),
    /// Remaining compute setup for the tier (terrain + non-pipeline library recipes).
    Other(SetupTier),
}

/// One logical unit of shader setup warmup work, independent of backend
/// checkpointing or archive sealing policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum WarmPhase {
    Compute(ComputePhase),
    CommonStages,
    /// Standalone medium first-output generation sealed before reopening on Vulkan All.
    MediumFirstOutputs,
    PathEngines { exhaustive: bool, medium_prepared: bool },
    RasterCommon,
    StartupViews,
    CameraAll,
    BuiltinGeometry { samples: u32, attributes: u32 },
    LayeredTable,
    StandardLibrary,
    Ffmpeg,
    CanvasWorld,
}

impl WarmPhase {
    /// Single declarative warmup catalogue for each setup tier. Every backend
    /// and recipe-capture path warms these exact phases once; backend policies
    /// control only checkpointing, seal/reopen boundaries, and concurrency.
    fn catalogue(tier: SetupTier) -> Vec<Self> {
        match tier {
            SetupTier::Common => vec![
                Self::Compute(ComputePhase::Pipelines(tier)),
                Self::Compute(ComputePhase::Other(tier)),
                Self::CommonStages,
                Self::PathEngines { exhaustive: false, medium_prepared: false },
                Self::RasterCommon,
                Self::StartupViews,
            ],
            SetupTier::All => {
                let mut phases = vec![
                    Self::Compute(ComputePhase::Pipelines(tier)),
                    Self::Compute(ComputePhase::Other(tier)),
                    Self::CommonStages,
                    Self::PathEngines { exhaustive: true, medium_prepared: false },
                    Self::CameraAll,
                ];
                phases.extend(pipelines::builtin_geometry_batches()
                    .map(|(samples, attributes)| Self::BuiltinGeometry { samples, attributes }));
                phases.extend([Self::LayeredTable, Self::StandardLibrary, Self::Ffmpeg, Self::CanvasWorld]);
                phases
            }
        }
    }

    /// Metal archive seal boundary after this phase when segments are serialized
    /// sequentially into a single archive.
    fn metal_seal(self) -> Option<&'static str> {
        match self {
            Self::CommonStages => Some("common stages"),
            Self::PathEngines { .. } => Some("path"),
            Self::RasterCommon => Some("common raster"),
            Self::CameraAll => Some("camera"),
            Self::BuiltinGeometry { .. } => Some("built-in geometry"),
            Self::LayeredTable => Some("layered table"),
            Self::StandardLibrary => Some("standard library"),
            _ => None,
        }
    }

    fn detail(self) -> Option<String> {
        match self {
            Self::BuiltinGeometry { samples, attributes } => {
                Some(format!("geometry with {samples} samples and {attributes} attributes"))
            }
            _ => None,
        }
    }
}

/// Backend persistence and concurrency policy applied to `WarmPhase::catalogue`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CheckpointPolicy {
    VulkanBatch { record_seed_coverage: bool, reopenable: bool },
    MetalSealReopen { separate_path_archive: bool },
    None,
}

impl CheckpointPolicy {
    fn select(
        tier: SetupTier, backend: SetupBackend, reopenable: bool,
        separate_metal_path: bool, recipe_capture: bool, record_seed_coverage: bool,
    ) -> Self {
        if recipe_capture { return Self::None; }
        match backend {
            SetupBackend::Vulkan { .. } => match tier {
                SetupTier::Common if cfg!(any(target_os = "linux", target_os = "windows", target_os = "macos")) => {
                    Self::VulkanBatch { record_seed_coverage, reopenable }
                }
                SetupTier::All if reopenable => Self::VulkanBatch { record_seed_coverage: false, reopenable: true },
                _ => Self::None,
            },
            SetupBackend::Metal { path } if reopenable => Self::MetalSealReopen {
                separate_path_archive: matches!(tier, SetupTier::Common) && path && separate_metal_path,
            },
            _ => Self::None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum WarmStep {
    Phase(WarmPhase),
    Concurrent { spawned: Vec<WarmPhase>, main: Vec<WarmPhase> },
    VulkanCommonSplit { first_picture: Vec<WarmPhase>, remaining: Vec<WarmPhase>, record_seed_coverage: bool },
    ExhaustiveRasterWithPathPrep(Vec<WarmPhase>),
    SealAndReopen { label: &'static str, detail: Option<String> },
}

fn plan_warmup(tier: SetupTier, backend: SetupBackend, policy: CheckpointPolicy) -> Vec<WarmStep> {
    let catalogue = WarmPhase::catalogue(tier);
    match (tier, policy) {
        (SetupTier::Common, CheckpointPolicy::VulkanBatch { record_seed_coverage, .. }) => vec![
            WarmStep::Phase(WarmPhase::CommonStages),
            WarmStep::VulkanCommonSplit {
                first_picture: vec![
                    WarmPhase::RasterCommon,
                    WarmPhase::StartupViews,
                    WarmPhase::Compute(ComputePhase::Pipelines(tier)),
                ],
                remaining: vec![WarmPhase::Compute(ComputePhase::Other(tier))],
                record_seed_coverage,
            },
        ],
        (SetupTier::Common, CheckpointPolicy::MetalSealReopen { separate_path_archive: true }) => vec![
            // Separate writable path and raster archives overlap before sealing;
            // starter views then run once against the serialized archive.
            WarmStep::Concurrent {
                spawned: vec![WarmPhase::PathEngines { exhaustive: false, medium_prepared: false }, WarmPhase::CommonStages, WarmPhase::RasterCommon],
                main: vec![WarmPhase::Compute(ComputePhase::Pipelines(tier)), WarmPhase::Compute(ComputePhase::Other(tier))],
            },
            WarmStep::SealAndReopen { label: "common", detail: None },
            WarmStep::Phase(WarmPhase::StartupViews),
        ],
        (_, CheckpointPolicy::MetalSealReopen { .. }) => {
            // A mixed writable Metal archive can serve an entry live and miss it
            // after serialization; seal each transport/geometry segment in order.
            let mut steps = Vec::new();
            for phase in catalogue {
                steps.push(WarmStep::Phase(phase));
                if let Some(label) = phase.metal_seal() {
                    steps.push(WarmStep::SealAndReopen { label, detail: phase.detail() });
                }
            }
            steps
        }
        (SetupTier::Common, CheckpointPolicy::None) => vec![
            WarmStep::Phase(WarmPhase::CommonStages),
            WarmStep::Phase(WarmPhase::Compute(ComputePhase::Pipelines(tier))),
            WarmStep::Phase(WarmPhase::Compute(ComputePhase::Other(tier))),
            WarmStep::Concurrent {
                spawned: vec![WarmPhase::PathEngines { exhaustive: false, medium_prepared: false }],
                main: vec![WarmPhase::RasterCommon],
            },
            WarmStep::Phase(WarmPhase::StartupViews),
        ],
        (SetupTier::All, policy) => {
            let separate_medium = matches!(policy, CheckpointPolicy::VulkanBatch { reopenable: true, .. })
                && matches!(backend, SetupBackend::Vulkan { path: true });
            let mut steps = vec![
                WarmStep::Phase(WarmPhase::Compute(ComputePhase::Pipelines(tier))),
                WarmStep::Phase(WarmPhase::Compute(ComputePhase::Other(tier))),
            ];
            if separate_medium {
                // Keep the large medium first-output library in its own native generation.
                steps.push(WarmStep::Phase(WarmPhase::MediumFirstOutputs));
                steps.push(WarmStep::SealAndReopen { label: "medium first outputs", detail: None });
            }
            let raster = catalogue.into_iter().filter(|phase| {
                !matches!(phase, WarmPhase::Compute(_) | WarmPhase::CommonStages | WarmPhase::PathEngines { .. })
            }).collect();
            steps.push(WarmStep::Phase(WarmPhase::CommonStages));
            steps.push(WarmStep::ExhaustiveRasterWithPathPrep(raster));
            if separate_medium {
                // Retire the raster pipelines and their driver cache segments
                // before compiling Path libraries. The sealed archive keeps
                // their recipes without retaining the live graphics objects.
                steps.push(WarmStep::SealAndReopen { label: "raster catalogue", detail: None });
            }
            steps.push(WarmStep::Phase(WarmPhase::PathEngines { exhaustive: true, medium_prepared: separate_medium }));
            steps
        }
    }
}

#[cfg(test)]
mod warmup_plan_tests {
    use super::*;

    fn scheduled_phases(steps: &[WarmStep]) -> Vec<WarmPhase> {
        let mut phases = Vec::new();
        for step in steps {
            match step {
                WarmStep::Phase(WarmPhase::MediumFirstOutputs) => {}
                WarmStep::Phase(WarmPhase::PathEngines { exhaustive, .. }) => {
                    phases.push(WarmPhase::PathEngines { exhaustive: *exhaustive, medium_prepared: false });
                }
                WarmStep::Phase(phase) => phases.push(*phase),
                WarmStep::Concurrent { spawned, main } => {
                    phases.extend(spawned.iter().copied());
                    phases.extend(main.iter().copied());
                }
                WarmStep::VulkanCommonSplit { first_picture, remaining, .. } => {
                    phases.push(WarmPhase::PathEngines { exhaustive: false, medium_prepared: false });
                    phases.extend(first_picture.iter().copied());
                    phases.extend(remaining.iter().copied());
                }
                WarmStep::ExhaustiveRasterWithPathPrep(raster) => {
                    phases.extend(raster.iter().copied());
                }
                WarmStep::SealAndReopen { .. } => {}
            }
        }
        phases
    }

    #[test]
    fn every_backend_and_policy_warms_declared_catalogue_exactly_once() {
        let backends = [
            SetupBackend::Vulkan { path: true },
            SetupBackend::Vulkan { path: false },
            SetupBackend::Metal { path: true },
            SetupBackend::Metal { path: false },
            SetupBackend::Other,
        ];
        for tier in [SetupTier::Common, SetupTier::All] {
            let mut expected = WarmPhase::catalogue(tier);
            expected.sort();
            for backend in backends {
                for reopenable in [false, true] {
                    for separate_metal_path in [false, true] {
                        for recipe_capture in [false, true] {
                            for record_seed_coverage in [false, true] {
                                let policy = CheckpointPolicy::select(
                                    tier, backend, reopenable, separate_metal_path,
                                    recipe_capture, record_seed_coverage,
                                );
                                if recipe_capture {
                                    assert_eq!(policy, CheckpointPolicy::None);
                                }
                                let steps = plan_warmup(tier, backend, policy);
                                if !reopenable {
                                    assert!(
                                        !steps.iter().any(|s| matches!(s, WarmStep::SealAndReopen { .. })),
                                        "non-reopenable plan contained SealAndReopen: {tier:?} {backend:?} {policy:?}",
                                    );
                                }
                                let mut actual = scheduled_phases(&steps);
                                actual.sort();
                                assert_eq!(
                                    actual, expected,
                                    "plan drifted from declared catalogue for {tier:?} {backend:?} {policy:?}",
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn metal_plans_never_double_warm_startup_views() {
        for separate_path_archive in [false, true] {
            let steps = plan_warmup(
                SetupTier::Common,
                SetupBackend::Metal { path: true },
                CheckpointPolicy::MetalSealReopen { separate_path_archive },
            );
            let startup_positions: Vec<_> = steps.iter().enumerate()
                .filter_map(|(index, step)| matches!(step, WarmStep::Phase(WarmPhase::StartupViews)).then_some(index))
                .collect();
            assert_eq!(startup_positions.len(), 1, "Metal Common must warm startup views once: {steps:?}");
            let last_reopen = steps.iter().rposition(|step| matches!(step, WarmStep::SealAndReopen { .. }))
                .expect("Metal Common seals before startup views");
            assert!(startup_positions[0] > last_reopen, "startup views must run after the reopened archive");
        }
        let all = plan_warmup(
            SetupTier::All,
            SetupBackend::Metal { path: true },
            CheckpointPolicy::MetalSealReopen { separate_path_archive: false },
        );
        assert!(
            !scheduled_phases(&all).contains(&WarmPhase::StartupViews),
            "Metal All warms inline starter once inside StandardLibrary and must not rerun fallback startup views",
        );
        let std_seal = all.iter().position(|step| matches!(step, WarmStep::SealAndReopen { label: "standard library", .. }))
            .expect("Metal All seals standard library");
        let canvas_world = all.iter().position(|step| matches!(step, WarmStep::Phase(WarmPhase::CanvasWorld)))
            .expect("Metal All warms canvas world");
        assert!(canvas_world > std_seal, "CanvasWorld must run after StandardLibrary is sealed");
    }

    #[test]
    fn vulkan_all_separates_medium_first_outputs_only_when_reopenable_with_path() {
        let with_path = plan_warmup(
            SetupTier::All,
            SetupBackend::Vulkan { path: true },
            CheckpointPolicy::VulkanBatch { record_seed_coverage: false, reopenable: true },
        );
        let medium = with_path.iter().position(|step| matches!(step, WarmStep::Phase(WarmPhase::MediumFirstOutputs)))
            .expect("Vulkan All with path seals medium first outputs");
        assert!(matches!(with_path[medium + 1], WarmStep::SealAndReopen { label: "medium first outputs", .. }));
        let raster = with_path.iter().position(|step| matches!(step, WarmStep::ExhaustiveRasterWithPathPrep(_))).unwrap();
        let path = with_path.iter().position(|step| matches!(step, WarmStep::Phase(WarmPhase::PathEngines { exhaustive: true, medium_prepared: true }))).unwrap();
        assert!(with_path[raster + 1..path].iter().any(|step| matches!(step, WarmStep::SealAndReopen { .. })));

        for (backend, policy) in [
            (SetupBackend::Vulkan { path: false }, CheckpointPolicy::VulkanBatch { record_seed_coverage: false, reopenable: true }),
            (SetupBackend::Vulkan { path: true }, CheckpointPolicy::None),
        ] {
            let steps = plan_warmup(SetupTier::All, backend, policy);
            assert!(!steps.iter().any(|step| matches!(step, WarmStep::Phase(WarmPhase::MediumFirstOutputs) | WarmStep::SealAndReopen { .. })));
            assert!(steps.contains(&WarmStep::Phase(WarmPhase::PathEngines { exhaustive: true, medium_prepared: false })));
        }
    }

    #[test]
    fn compute_recipes_are_declared_in_library_metadata() {
        let recipes: Vec<_> = vork_scene::libraries::LIBRARIES.iter()
            .flat_map(|library| library.compute_scenes.iter())
            .collect();
        let rigid = recipes.iter().find(|recipe| recipe.name == "rigid").expect("rigid compute recipe");
        assert!(!rigid.common && rigid.warm_pipelines);
        let smoke = recipes.iter().find(|recipe| recipe.name == "smoke").expect("smoke compute recipe");
        assert!(!smoke.common && !smoke.warm_pipelines);
    }
}

#[cfg(target_os = "linux")]
#[doc(hidden)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PipelineSeedProbe {
    Available,
    DriverCacheMode,
    ReleasePair,
}

#[cfg(target_os = "linux")]
#[doc(hidden)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PipelineSeedAdmission {
    GeneralDonor,
    QueuedPathDonor,
    LocalCoveringDonor,
}

impl Renderer {
    /// Preserve a planner's native policy on an unrestricted worker. On a
    /// budgeted worker also account for allocations since device creation.
    pub(crate) fn planning_memory(&self, native: u64) -> u64 {
        if wgpu::hal::worker_memory::limit().is_none() { return native; }
        native.min(residency::gpu_headroom(&self.device).unwrap_or(0))
    }

    /// Wait for GPU work, reporting a lost or hung device as an error (gpu_memory::wait).
    pub(crate) fn wait(&self, submission: Option<wgpu::SubmissionIndex>) -> Result<()> {
        gpu_memory::wait(&self.device, &self.queue, &self.errors, submission)
    }
    pub(crate) fn wait_or_stop(&self, submission: &wgpu::SubmissionIndex, stop: &dyn crate::shot::StopSignal) -> Result<bool> {
        gpu_memory::wait_or_stop(&self.device, &self.queue, &self.errors, submission, stop)
    }
    /// Use BGRA storage when advertised, with RGBA as the portable fallback.
    pub fn output_format(&self) -> wgpu::TextureFormat {
        if self
            .device
            .features()
            .contains(wgpu::Features::BGRA8UNORM_STORAGE)
        {
            wgpu::TextureFormat::Bgra8Unorm
        } else {
            wgpu::TextureFormat::Rgba8Unorm
        }
    }

    #[cfg(target_os = "macos")]
    fn load_metal_path_archive(&self) -> Option<&pipelines::CacheLoad<Option<pipelines::Compiler>>> {
        if !matches!(pipelines::Mode::for_device(self.mode,
            self.adapter_info.backend, &self.device), pipelines::Mode::Native) {
            return None;
        }
        Some(self.metal_path.get_or_init(|| {
            let compiler = self.compiler.clone();
            let store = self.disk_cache.clone();
            let adapter = self.adapter_info.clone();
            pipelines::CacheLoad::start("path", move || compiler.metal_path_archive(store, &adapter))
        }))
    }

    #[cfg(target_os = "macos")]
    fn opened_metal_path_archive(&self) -> Option<&pipelines::Compiler> {
        self.metal_path.get()?.opened()?.as_ref()
    }

    #[cfg(target_os = "macos")]
    fn metal_path_archive(&self) -> Option<&pipelines::Compiler> {
        self.load_metal_path_archive()?.get().as_ref()
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn metal_path_compiler(&self) -> &pipelines::Compiler {
        self.metal_path_archive().unwrap_or(&self.compiler)
    }

    fn setup_path_backend(&self) -> Option<wgpu::Backend> {
        if self.noop() { None } else { self.setup_backend.path() }
    }

    /// Start loading the Path archive before installing Path stages.
    #[doc(hidden)]
    pub fn prepare_path_cache(&self) {
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        if self.setup_path_backend() == Some(wgpu::Backend::Vulkan) {
            self.path_libraries.start_cache(&self.device);
        }
        #[cfg(target_os = "macos")]
        if self.setup_path_backend() == Some(wgpu::Backend::Metal) {
            let _ = self.load_metal_path_archive();
        }
    }

    /// Finish both asynchronous opens before leaving supervised cache admission.
    #[doc(hidden)]
    pub fn resolve_setup_caches(&self) -> Result<()> {
        self.prepare_path_cache();
        let _ = self.compiler.cache_report();
        if let DeviceMode::Setup(_, activity) = self.mode { activity(SetupActivity::PathArchive)?; }
        #[cfg(any(target_os = "linux", windows))]
        if self.setup_path_backend() == Some(wgpu::Backend::Vulkan) {
            let _ = self.path_libraries.compiler(&self.device);
        }
        #[cfg(target_os = "macos")]
        if self.setup_path_backend() == Some(wgpu::Backend::Metal) {
            let _ = self.metal_path_archive();
        }
        Ok(())
    }

    /// Bake the install cache through the same reopen boundary as a render.
    pub fn install_setup(self, tier: SetupTier) -> Result<()> {
        self.install_setup_for(tier, false)
    }

    /// Warm a release donor and record the catalogue it completed.
    #[doc(hidden)]
    pub fn install_release_seed(self) -> Result<()> {
        self.install_setup_for(SetupTier::Common, true)
    }

    fn warm_slang_stdlib(&self) -> Result<()> {
        if self.recipe_capture.is_some()
            || matches!(self.mode, DeviceMode::Noop(NoopWork::Check { shaders: false } | NoopWork::Recipes))
            || std::env::var_os("VORK_DISABLE_SLANG_STDLIB_CACHE").is_some()
        {
            return Ok(());
        }
        let compiler = vork_slang::Compiler::discover();
        let cache_dir = std::env::var_os("VORK_SLANG_STDLIB_CACHE")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| self.disk_cache.root().to_path_buf());
        compiler
            .prewarm_surface_stdlib(&programs::abi(), &cache_dir)
            .with_context(|| format!("prewarming Slang stdlib cache in {}", cache_dir.display()))
    }

    /// Install the common raster, path and canvas pipelines, or the full bundled catalogue.
    pub fn warm_setup(&self, tier: SetupTier) -> Result<()> {
        let policy = self.warmup_policy(tier, false, false);
        let plan = plan_warmup(tier, self.setup_backend, policy);
        self.prepare_path_cache();
        self.warm_slang_stdlib()?;
        for step in &plan {
            debug_assert!(!matches!(step, WarmStep::SealAndReopen { .. }), "borrowed warmup cannot reopen");
            self.run_warmup_step(step)?;
        }
        self.remember_native_catalogue();
        self.finish_shader_warmup()
    }

    #[doc(hidden)]
    pub fn continue_native_catalogue(&self) -> Result<()> {
        self.warm_setup(SetupTier::Common)
    }

    fn has_separate_metal_path_archive(&self) -> bool {
        #[cfg(target_os = "macos")]
        {
            matches!(self.setup_backend, SetupBackend::Metal { path: true })
                && self.metal_path_archive().is_some()
        }
        #[cfg(not(target_os = "macos"))]
        {
            false
        }
    }

    fn warmup_policy(&self, tier: SetupTier, reopenable: bool, record_seed_coverage: bool) -> CheckpointPolicy {
        let separate_metal_path = reopenable
            && matches!(tier, SetupTier::Common)
            && self.recipe_capture.is_none()
            && self.has_separate_metal_path_archive();
        CheckpointPolicy::select(
            tier,
            self.setup_backend,
            reopenable,
            separate_metal_path,
            self.recipe_capture.is_some(),
            record_seed_coverage,
        )
    }

    fn install_setup_for(mut self, tier: SetupTier, record_seed_coverage: bool) -> Result<()> {
        let mode = self.mode;
        let policy = self.warmup_policy(tier, true, record_seed_coverage);
        let plan = plan_warmup(tier, self.setup_backend, policy);
        let metal_batch = matches!(policy, CheckpointPolicy::MetalSealReopen { .. });
        self.prepare_path_cache();
        self.warm_slang_stdlib()?;
        if metal_batch { self.compiler.save_batch_at_finish(); }
        for (index, step) in plan.iter().enumerate() {
            match step {
                WarmStep::SealAndReopen { label, detail } => {
                    let mut save = self.finish_shader_warmup()
                        .with_context(|| format!("saving {label} pipelines"));
                    if let Some(detail) = detail {
                        save = save.with_context(|| detail.clone());
                    }
                    save?;
                    if let DeviceMode::Setup(_, activity) = mode { activity(SetupActivity::Reopen)?; }
                    drop(self);
                    self = pollster::block_on(Self::create(DeviceNeeds::ALL, mode))?;
                    // Metal seals each graphics batch separately. Do not open,
                    // settle and verify an unrelated Path archive at every seal.
                    let raster_only = metal_batch && plan[index + 1..].iter()
                        .take_while(|step| !matches!(step, WarmStep::SealAndReopen { .. }))
                        .all(|step| matches!(step, WarmStep::Phase(
                            WarmPhase::CameraAll | WarmPhase::BuiltinGeometry { .. } | WarmPhase::LayeredTable
                            | WarmPhase::RasterCommon | WarmPhase::Ffmpeg | WarmPhase::CanvasWorld
                        )));
                    if let DeviceMode::Setup(_, activity) = mode {
                        if raster_only {
                            let _ = self.compiler.cache_report();
                        } else {
                            self.resolve_setup_caches()?;
                        }
                        activity(SetupActivity::Warmup)?;
                    } else if !raster_only {
                        self.prepare_path_cache();
                    }
                    if metal_batch { self.compiler.save_batch_at_finish(); }
                }
                step => self.run_warmup_step(step)?,
            }
        }
        self.remember_native_catalogue();
        self.finish_shader_warmup()
    }

    fn run_warmup_step(&self, step: &WarmStep) -> Result<()> {
        match step {
            WarmStep::Phase(phase) => self.run_warm_phase(*phase),
            WarmStep::Concurrent { spawned, main } => {
                let mut preplanned_camera = spawned.contains(&WarmPhase::RasterCommon)
                    .then(|| passes::decoupled::CameraWarmup::plan(self, SetupTier::Common))
                    .transpose()?;
                std::thread::scope(|scope| -> Result<()> {
                    let handles: Vec<_> = spawned.iter().map(|&phase| {
                        let camera = matches!(phase, WarmPhase::RasterCommon)
                            .then(|| preplanned_camera.take()).flatten();
                        scope.spawn(move || match (phase, camera) {
                            (WarmPhase::RasterCommon, Some(camera)) => self.warm_common_raster(Some(camera)),
                            _ => self.run_warm_phase(phase),
                        })
                    }).collect();
                    for &phase in main {
                        self.run_warm_phase(phase)?;
                    }
                    for handle in handles {
                        pipelines::join(handle)?;
                    }
                    Ok(())
                })
            }
            WarmStep::VulkanCommonSplit { first_picture, remaining, record_seed_coverage } => {
                // Checkpoint common stages before heavy path and raster compiles compete for slots.
                self.checkpoint_vulkan_general(None, false)?;
                self.run_vulkan_common_split(first_picture, remaining, *record_seed_coverage)
            }
            WarmStep::ExhaustiveRasterWithPathPrep(phases) => {
                // Prepare the exhaustive path inputs while the raster catalogue installs. Their native
                // builds follow it: overlapped, their driver reservations starve
                // the raster catalogue's largest Slang jobs on 32 GB hosts.
                let finished = std::sync::atomic::AtomicBool::new(false);
                std::thread::scope(|scope| -> Result<()> {
                    let inputs = scope.spawn(|| passes::path::prepare_exhaustive_until(self, &finished));
                    let raster = (|| -> Result<()> {
                        self.run_warm_phase(WarmPhase::CameraAll)?;
                        std::thread::scope(|scope| -> Result<()> {
                            let layered = scope.spawn(|| self.run_warm_phase(WarmPhase::LayeredTable));
                            for &phase in phases {
                                if !matches!(phase, WarmPhase::CameraAll | WarmPhase::LayeredTable | WarmPhase::CanvasWorld) {
                                    self.run_warm_phase(phase)?;
                                }
                            }
                            pipelines::join(layered)
                        })?;
                        self.run_warm_phase(WarmPhase::CanvasWorld)
                    })();
                    finished.store(true, std::sync::atomic::Ordering::Relaxed);
                    raster?;
                    pipelines::join(inputs)
                })
            }
            WarmStep::SealAndReopen { .. } => unreachable!("reopen handled by owned runner"),
        }
    }

    fn run_warm_phase(&self, phase: WarmPhase) -> Result<()> {
        match phase {
            WarmPhase::CommonStages => pipelines::warm_common_stages(self),
            WarmPhase::Compute(compute) => self.warm_compute_phase(compute),
            WarmPhase::MediumFirstOutputs => {
                passes::path::warm_engines(self, false, &[passes::path::MEDIUM_FIRST_OUTPUTS])
            }
            WarmPhase::PathEngines { exhaustive, medium_prepared } => {
                passes::path::warm_engine_catalogue(self, exhaustive, &[], medium_prepared)
            }
            WarmPhase::RasterCommon => self.warm_common_raster(None),
            WarmPhase::StartupViews => {
                std_warm::warm_startup_views(self, pipelines::VariantCompile::Fallback)
            }
            WarmPhase::CameraAll => passes::decoupled::warm_shaders(self),
            WarmPhase::BuiltinGeometry { samples, attributes } => {
                pipelines::warm_builtin_batch(self, samples, attributes)
                    .with_context(|| format!("geometry with {samples} samples and {attributes} attributes"))
            }
            WarmPhase::LayeredTable => std_warm::warm_layered_table(self),
            WarmPhase::StandardLibrary => std_warm::warm(self),
            WarmPhase::CanvasWorld => std_warm::warm_canvas_world(self),
            WarmPhase::Ffmpeg => {
                if !self.noop() { ffmpeg_cache::warm(); }
                Ok(())
            }
        }
    }

    fn warm_common_raster(&self, camera: Option<passes::decoupled::CameraWarmup<'_>>) -> Result<()> {
        let camera = match camera {
            Some(camera) => camera,
            None => passes::decoupled::CameraWarmup::plan(self, SetupTier::Common)?,
        };
        std::thread::scope(|scope| -> Result<()> {
            let raster = scope.spawn(|| camera.execute());
            std_warm::warm_environment_map(self)?;
            std_warm::warm_raster_tables(self, SetupTier::Common)?;
            std_warm::warm_startup_canvas(self)?;
            if !self.noop() { ffmpeg_cache::warm(); }
            pipelines::join(raster)
        })
    }

    fn checkpoint_vulkan_general(&self, trace_line: Option<&str>, always: bool) -> Result<()> {
        if !always {
            #[cfg(not(any(target_os = "linux", target_os = "windows")))]
            return Ok(());
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            if self.recipe_capture.is_some() {
                return Ok(());
            }
        }
        self.compiler.settle()?;
        if let DeviceMode::Setup(_, activity) = self.mode { activity(SetupActivity::Checkpoint)?; }
        self.compiler.checkpoint_setup_cache()?;
        if let DeviceMode::Setup(_, activity) = self.mode { activity(SetupActivity::Warmup)?; }
        if let Some(line) = trace_line && std::env::var_os("VORK_TRACE_OPEN").is_some() {
            vork_slang::progress::line(line.into());
        }
        Ok(())
    }

    fn run_vulkan_common_split(
        &self,
        first_picture: &[WarmPhase],
        remaining_phases: &[WarmPhase],
        _record_seed_coverage: bool,
    ) -> Result<()> {
        #[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
        {
            for &phase in first_picture.iter().chain(remaining_phases) {
                self.run_warm_phase(phase)?;
            }
            return Ok(());
        }
        #[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos"))]
        {
            let (first_pictures, remaining) = if self.setup_path_backend().is_some() {
                passes::path::common_vulkan_jobs(_record_seed_coverage)?
            } else {
                Default::default()
            };
            let trace = std::env::var_os("VORK_TRACE_OPEN").is_some();
            if trace {
                vork_slang::progress::line(format!(
                    "setup path catalogue: {} first-picture jobs, {} remaining",
                    first_pictures.len(), remaining.len(),
                ));
            }
            // With a driver-accepted cache, ordinary setup can select each
            // current variant as it becomes available, just like a render.
            // A producer or recorder needs a reproducible catalogue and
            // selects those variants after the tables finish publishing.
            let overlap_startup = !_record_seed_coverage && self.recipe_capture.is_none()
                && matches!(self.compiler.cache_report().admission, pipelines::Admission::Accepted { .. })
                && first_picture.contains(&WarmPhase::StartupViews);
            let overlap_camera = !overlap_startup
                && first_picture.contains(&WarmPhase::RasterCommon)
                && first_picture.contains(&WarmPhase::StartupViews);
            let preplanned_camera = overlap_camera
                .then(|| passes::decoupled::CameraWarmup::plan(self, SetupTier::Common))
                .transpose()?;
            std::thread::scope(|scope| -> Result<()> {
                let engines = scope.spawn(|| passes::path::warm_engine_jobs(self, &first_pictures, true));
                let mut camera = preplanned_camera.map(|camera| scope.spawn(move || camera.execute()));
                let mut starter = overlap_startup
                    .then(|| scope.spawn(|| self.run_warm_phase(WarmPhase::StartupViews)));
                for &phase in first_picture {
                    match phase {
                        WarmPhase::RasterCommon if overlap_camera => {
                            std_warm::warm_environment_map(self)?;
                            std_warm::warm_common_raster_opaque_tables(self)?;
                            std_warm::warm_startup_canvas(self)?;
                            if !self.noop() { ffmpeg_cache::warm(); }
                        }
                        WarmPhase::StartupViews => {
                            match starter.take() {
                                Some(job) => pipelines::join(job)?,
                                None => self.run_warm_phase(phase)?,
                            }
                            if let Some(camera_job) = camera.take() {
                                std_warm::warm_common_cutout_clay(self)?;
                                pipelines::join(camera_job)?;
                            }
                        }
                        other => self.run_warm_phase(other)?,
                    }
                    match phase {
                        WarmPhase::RasterCommon if !overlap_camera => self.checkpoint_vulkan_general(None, false)?,
                        // The raster compiler can publish while the separate queued
                        // path cache is still compiling. A cutoff during path work
                        // must leave any completed starter and rigid pipelines on disk.
                        WarmPhase::StartupViews => {
                            self.checkpoint_vulkan_general(Some("setup first-picture raster checkpoint saved"), true)?;
                        }
                        WarmPhase::Compute(ComputePhase::Pipelines(_)) => {
                            self.checkpoint_vulkan_general(Some("setup compute checkpoint saved"), true)?;
                        }
                        _ => {}
                    }
                }
                if let Some(camera_job) = camera.take() {
                    pipelines::join(camera_job)?;
                }
                pipelines::join(engines)
            })?;
            // Publish both caches before admitting the rest of the catalogue.
            // The supervisor may stop warmup while any later job is in flight.
            self.errors.check()?;
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            if let Some(path) = self.path_libraries.opened_cache() {
                path.settle()?;
                if let DeviceMode::Setup(_, activity) = self.mode { activity(SetupActivity::Checkpoint)?; }
                path.checkpoint_setup_cache()?;
                if let DeviceMode::Setup(_, activity) = self.mode { activity(SetupActivity::Warmup)?; }
            }
            if trace { vork_slang::progress::line("setup first-picture checkpoint saved".into()); }
            std::thread::scope(|scope| -> Result<()> {
                let engines = scope.spawn(|| passes::path::warm_engine_jobs(self, &remaining, true));
                for &phase in remaining_phases {
                    self.run_warm_phase(phase)?;
                }
                pipelines::join(engines)
            })?;
            #[cfg(target_os = "linux")]
            if _record_seed_coverage && self.pipeline_cache_supported() {
                let path = self.setup_backend.path().is_some();
                let queued = if path {
                    Some(self.path_libraries.opened_cache().context("missing queued-path donor")?)
                } else {
                    None
                };
                let recipe = disk_cache::setup_recipe(&self.device, &self.adapter, path)?;
                self.compiler.remember(recipe);
                if let Some(queued) = queued { queued.remember(recipe); }
            }
            Ok(())
        }
    }

    fn warm_compute_recipe(&self, recipe: &vork_scene::libraries::ComputeRecipe) -> Result<()> {
        self.warm_compute_layout(recipe.scene, recipe.warm_pipelines)
    }

    fn warm_compute_layout(&self, recipe: &str, warm_pipelines: bool) -> Result<()> {
        let scene = Scene::from_json_for_export(recipe.as_bytes(), recipe.as_bytes(), None)?;
        let base = Path::new(".");
        let decoded = buffers::SceneBuffers::decode(&scene, base)?;
        let mut buffers = buffers::ProgramBuffers::seed(self, &scene, &decoded)?;
        let (prepared, ()) = compute::admit_seed(self, &scene, base, &mut buffers, &[], &Default::default(), |_| Ok(()))?;
        if warm_pipelines {
            compute::warm_explicit_pipelines(self, &prepared)?;
        }
        Ok(())
    }

    pub(crate) fn warm_compute_phase(&self, phase: ComputePhase) -> Result<()> {
        let (tier, pipelines_only) = match phase {
            ComputePhase::Pipelines(tier) => (tier, true),
            ComputePhase::Other(tier) => (tier, false),
        };
        if !pipelines_only {
            terrain_erosion::TerrainPipelines::new(self)?;
        }
        for recipe in vork_std::sim::setup_recipes()
            .filter(|recipe| recipe.warm_pipelines == pipelines_only
                && (matches!(tier, SetupTier::All) || recipe.common))
        {
            for scene in (recipe.scenes)()? {
                self.warm_compute_layout(&scene, recipe.warm_pipelines)?;
            }
        }
        for recipe in vork_scene::libraries::LIBRARIES.iter()
            .flat_map(|library| library.compute_scenes.iter())
            .filter(|recipe| recipe.warm_pipelines == pipelines_only
                && (matches!(tier, SetupTier::All) || recipe.common))
        {
            self.warm_compute_recipe(recipe)?;
        }
        Ok(())
    }

    fn catalogue_stamp() -> blake3::Hash {
        blake3::derive_key("vork common native setup", env!("VORK_BUILD_ID").as_bytes()).into()
    }

    fn remember_native_catalogue(&self) {
        if matches!(self.setup_backend, SetupBackend::Vulkan { .. }) && self.pipeline_cache_supported() {
            self.compiler.remember(Self::catalogue_stamp());
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            if let Some(path) = self.path_libraries.opened_cache() { path.remember(Self::catalogue_stamp()); }
        }
    }

    pub(crate) fn common_raster_recipes(caps: &disk_cache::RasterCapabilities, path: bool) -> Result<blake3::Hash> {
        let renderer = pollster::block_on(Self::create_device(DeviceNeeds::ALL, DeviceMode::Noop(NoopWork::Recipes), Default::default(), Some((caps, path))))?;
        let capture = renderer.recipe_capture.clone().context("missing setup recorder")?;
        renderer.warm_setup(SetupTier::Common)?;
        capture.catalogue()
    }

    /// Warm the selected built-in stages using setup's driver recipes.
    /// The CLI setup supervisor owns the native failure boundary.
    pub fn warm_path_stages(&self, stages: &[u32]) -> Result<()> {
        if stages.is_empty() { return Ok(()); }
        self.prepare_path_cache();
        passes::path::warm_engines(self, false, stages)?;
        self.finish_shader_warmup()
    }

    fn finish_shader_warmup(&self) -> Result<()> {
        vork_slang::progress::phase(vork_slang::progress::Phase::Setup("finishing driver pipelines and saving cache"), 0);
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(canvas) = &self.canvas_pipelines {
            canvas.settle();
        }
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        if matches!(self.setup_backend, SetupBackend::Vulkan { .. }) {
            self.compiler.settle()?;
            self.errors.check()?;
            let path = self.path_libraries.opened_cache();
            if let Some(path) = path { path.settle()?; }
            if let DeviceMode::Setup(_, activity) = self.mode { activity(SetupActivity::Checkpoint)?; }
            self.compiler.checkpoint_setup_cache()?;
            if let Some(path) = path { path.checkpoint_setup_cache()?; }
            return Ok(());
        }
        self.settle_pipelines()?;
        if self.pipeline_cache_supported() {
            self.compiler.verify_saved(&self.compiler.cache_report().path)?;
        }
        #[cfg(target_os = "macos")]
        // Admission also opens Path for a raster-only batch. A fresh,
        // unused archive has no blob until its first pipeline is created.
        if let Some(path) = self.opened_metal_path_archive()
            && (path.created() != 0 || matches!(path.cache_report().admission, pipelines::Admission::Accepted { .. }))
        {
            path.verify_saved(&path.cache_report().path)?;
        }
        Ok(())
    }

    /// Report device and tool availability before shader warmup.
    /// Include captured subprocess diagnostics only when explicitly requested.
    pub fn setup_report_verbose(&self, out: &mut impl std::io::Write, verbose: bool) -> Result<bool> {
        macro_rules! report {
            ($($arg:tt)*) => { writeln!(out, $($arg)*)? };
        }
        let driver = self.adapter_info.driver_info.trim();
        if driver.is_empty() {
            report!("GPU: {} ({:?}; driver version unavailable through the graphics API; this does not indicate a missing driver)", self.adapter_info.name, self.adapter_info.backend);
        } else {
            report!("GPU: {} ({:?}; driver {driver})", self.adapter_info.name, self.adapter_info.backend);
        }
        if self.adapter_info.device_type == wgpu::DeviceType::Cpu {
            report!("GPU: software rendering on the CPU; expect slow renders. Install your GPU vendor's Vulkan driver for hardware rendering.");
        }
        report!("{}", self.path_unavailable.as_deref().unwrap_or("Path rendering available."));
        report!("Ray queries: {}", if self.device.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY) { "available; the renderer can select scene queries" } else { "unavailable; profiles refuse effects that need scene queries" });
        let mut failures = Vec::new();
        let slang = vork_slang::Compiler::discover();
        match slang.version() {
            Ok(version) => {
                // Keep the readiness probe live and publish its result for render workers.
                programs::admit(&|key| self.disk_cache.path("slang-input", 1, key), &slang)?;
                report!("Slang: {version} ready");
            }
            Err(error) => { report!("Slang: {error:#}"); failures.push("Slang"); }
        }
        let denoiser = denoise::open_fast(self);
        self.errors.check()?;
        let gpu_denoiser = denoiser.is_ok();
        match denoiser {
            Ok(()) => report!("Denoiser: OIDN on the GPU ({})", self.adapter_info.name),
            Err(reason) => match denoise::check_runtime() {
                Ok(()) => report!("Denoiser: no fast GPU denoiser for {} ({reason}). Explicit denoising uses the slow CPU denoiser.", self.adapter_info.name),
                Err(error) => { report!("Denoiser: {error:#}."); report!("Rendering will continue without OIDN."); }
            }
        }
        if cfg!(target_os = "linux") {
            report!("Video: native NVENC on NVIDIA, then FFmpeg NVENC after readback, then libx264, with a diagnostic at each step; other Linux adapters use libx264 at its quality target. MOV uses prores_ks.");
        }
        if cfg!(target_os = "windows") {
            report!("Video: FFmpeg NVENC after readback when usable; otherwise software libx264. MOV uses software prores_ks.");
        }
        if cfg!(target_os = "macos") {
            report!("Video: system VideoToolbox for MP4; MOV may need ffmpeg prores_ks as fallback.");
        }
        match std::process::Command::new("ffmpeg").args(["-hide_banner", "-encoders"]).output() {
            Ok(output) if output.status.success() => {
                let listing = String::from_utf8_lossy(&output.stdout);
                if cfg!(target_os = "windows") || (cfg!(target_os = "linux") && self.adapter_info.vendor == constants::NVIDIA_VENDOR_ID) {
                    if listing.contains("h264_nvenc") {
                        tool_report::encoder_probe(out, "FFmpeg h264_nvenc", vork_encode::probe_ffmpeg_nvenc(256, 256), verbose)?;
                    } else {
                        report!("FFmpeg h264_nvenc: not installed; readback MP4 uses libx264 if available");
                    }
                }
                // libx264 is an encoder, never the muxer: FFmpeg itself muxes native NVENC's stream (vork_encode::validate_video_output).
                let listed = listing.contains("libx264");
                report!("FFmpeg libx264: {}", if cfg!(target_os = "macos") {
                    if listed { "available (listed); optional, native VideoToolbox MP4 needs no FFmpeg" } else { "absent (optional; native VideoToolbox MP4 needs no FFmpeg)" }
                } else if cfg!(target_os = "windows") {
                    if listed { "software H.264 available (listed; initialization checked when opening output); required for MP4, as the fallback when NVENC is unusable" } else { "WARNING: libx264 missing; MP4 requires it as the software fallback. Install ffmpeg with libx264 (ffmpeg-release-essentials.zip from https://www.gyan.dev/ffmpeg/builds/) and add bin to PATH" }
                } else if self.adapter_info.vendor == constants::NVIDIA_VENDOR_ID {
                    if listed { "software H.264 fallback available (listed; initialization checked when opening output); used only when NVENC is unusable. Native NVENC needs FFmpeg to mux, not libx264" } else { "absent; MP4 has no software fallback if NVENC is unusable. Native NVENC needs FFmpeg to mux, not libx264" }
                } else if listed {
                    "software H.264 available (listed; initialization checked when opening output); it encodes this adapter's MP4"
                } else {
                    "WARNING: libx264 missing; this adapter's MP4 is encoded by libx264. Install an ffmpeg build with libx264"
                });
                report!("FFmpeg prores_ks: {}", if listing.contains("prores_ks") { "MOV available (listed; initialization checked when opening output)" } else { "prores_ks unavailable; install an ffmpeg build with prores_ks" });
            }
            _ if cfg!(target_os = "macos") => report!("FFmpeg: missing or unusable; native VideoToolbox MP4 is ready without FFmpeg; MOV fallback needs ffmpeg prores_ks (brew install ffmpeg). Encoder availability is checked when opening video output."),
            _ => report!("FFmpeg: missing or unusable; required for MP4/MOV, including Linux native NVENC muxing. Install ffmpeg (Ubuntu: sudo apt install ffmpeg; Windows: winget install Gyan.FFmpeg, or extract ffmpeg-release-essentials.zip from https://www.gyan.dev/ffmpeg/builds/ and add its bin folder to PATH). PNG/EXR remain available."),
        }
        if let DeviceMode::Setup(_, activity) = self.mode { activity(SetupActivity::Archive)?; }
        let cache = self.compiler.cache_report();
        self.errors.check()?;
        report!("Cache: {}", cache.path.parent().unwrap_or(&cache.path).display());
        use PipelineCacheUnsupportedReason::{Driver, LavapipeDriver, MetalWithoutArchives, NoopDevice};
        match &cache.admission {
            PipelineCacheAdmission::Unsupported(LavapipeDriver) => report!("Pipeline cache: disabled on Mesa lavapipe before 26.2 to avoid a Gallivm compiler crash. Portable shader artifacts and Mesa's own shader disk cache remain available."),
            PipelineCacheAdmission::Unsupported(MetalWithoutArchives) => report!("Pipeline cache: this Metal GPU has no binary archives; Apple's shared shader cache may keep what setup compiles but evicts large pipelines. Compiled shader assets use the cache above."),
            PipelineCacheAdmission::Unsupported(Driver | NoopDevice) => report!("Pipeline cache: driver does not expose persistent pipeline caching; compiled shader assets still use the cache above."),
            PipelineCacheAdmission::Empty => report!("Pipeline cache: empty for this build and GPU driver. Pipelines will compile locally."),
            admission => report!("Pipeline cache: {} for this build and GPU driver", admission.as_str()),
        }
        anyhow::ensure!(failures.is_empty(), "setup tools failed: {}; follow the fixes above", failures.join(", "));
        Ok(gpu_denoiser)
    }

    /// Check the selected NVIDIA cache without installing a donor. Release
    /// qualification requires both families to be accepted directly from the package.
    #[cfg(target_os = "linux")]
    #[doc(hidden)]
    pub fn probe_packaged_pipeline_seeds(
        probe: PipelineSeedProbe,
        prepare: Option<impl FnOnce(&str, &Path)>,
    ) -> Result<Option<PipelineSeedAdmission>> {
        let needs = DeviceNeeds::ALL;
        let require_pair = probe == PipelineSeedProbe::ReleasePair;
        let purpose = if prepare.is_some() {
            DevicePurpose::ProbeDownloadableSeed
        } else {
            DevicePurpose::ProbeExistingSeed
        };
        let opened = match pollster::block_on(Self::open_device(needs, DeviceMode::Hardware, Default::default(), purpose, Instant::now(), None)) {
            Err(error) if !require_pair && error.is::<NoPackagedPipelineSeed>() => return Ok(None),
            result => result?,
        };
        let info = &opened.info;
        let mut store = disk_cache::Store::new(info, &opened.device);
        let supported = matches!(pipelines::Mode::for_device(DeviceMode::Hardware, info.backend, &opened.device), pipelines::Mode::Native);
        let prepare = prepare.and_then(|prepare| {
            if !supported {
                return None;
            }
            let (key, dir) = disk_cache::pending_seed_download(&opened.device, info)?;
            Some(move || prepare(&key, &dir))
        });
        let required = std::cell::OnceCell::new();
        let current_recipe = || *required.get_or_init(|| {
            match disk_cache::setup_recipe(&opened.device, &opened.adapter, opened.path_unavailable.is_none()) {
                Ok(recipe) => Some(recipe),
                Err(error) => {
                    let _ = writeln!(std::io::stderr(), "could not verify native setup coverage: {error:#}");
                    None
                }
            }
        });
        let accepts = |input: &disk_cache::PipelineInput| match probe {
            // Ordinary setup can use any populated donor for its unchanged stages.
            PipelineSeedProbe::Available => true,
            // Turning off NVIDIA's implicit cache also affects stages absent from
            // the donor. The common warmup records this stamp in each family.
            PipelineSeedProbe::DriverCacheMode => input.covers_current_setup(Self::catalogue_stamp()),
            PipelineSeedProbe::ReleasePair => current_recipe().is_some_and(|key| input.covers_current_setup(key)),
        };
        let mut admitted = |family| {
            if !supported {
                return None;
            }
            let cache = pipelines::NativeCache::open(&mut store, &opened.device, info, family, Some(&accepts))?;
            match cache.report.admission {
                PipelineCacheAdmission::Accepted { source: PipelineCacheSource::Donor { populated: true }, .. } => {
                    Some(match family {
                        disk_cache::PipelineFamily::General => PipelineSeedAdmission::GeneralDonor,
                        disk_cache::PipelineFamily::QueuedPath => PipelineSeedAdmission::QueuedPathDonor,
                    })
                }
                PipelineCacheAdmission::Accepted { source: PipelineCacheSource::Local { covers_seed: true }, .. }
                    if !require_pair => Some(PipelineSeedAdmission::LocalCoveringDonor),
                _ => None,
            }
        };
        if probe == PipelineSeedProbe::DriverCacheMode {
            let source = disk_cache::probe_driver_cache_families(opened.path_unavailable.is_none(), admitted);
            opened.errors.check()?;
            return Ok(source);
        }
        if !require_pair {
            let source = disk_cache::probe_seed_families(prepare, admitted);
            opened.errors.check()?;
            return Ok(source);
        }
        if let Some(prepare) = prepare { prepare(); }
        let general = admitted(disk_cache::PipelineFamily::General);
        let queued = opened.path_unavailable.is_none()
            && admitted(disk_cache::PipelineFamily::QueuedPath).is_some();
        opened.errors.check()?;
        anyhow::ensure!(general.is_some() && queued,
            "{} (driver {}): packaged pipeline seeds must both be accepted (general: {}, queued-path: {})",
            info.name, info.driver_info, general.is_some(), queued);
        Ok(general)
    }

    /// Active Vulkan adapter pipeline cache key (64-hex), matching `open_pipeline`.
    #[cfg(target_os = "linux")]
    #[doc(hidden)]
    pub fn pipeline_cache_key() -> Result<Option<String>> {
        let opened = pollster::block_on(Self::open_device(
            DeviceNeeds::ALL, DeviceMode::Hardware, Default::default(),
            DevicePurpose::Render, Instant::now(), None,
        ))?;
        let supported = matches!(
            pipelines::Mode::for_device(DeviceMode::Hardware, opened.info.backend, &opened.device),
            pipelines::Mode::Native,
        );
        Ok(supported.then(|| disk_cache::vulkan_adapter_seed_key(&opened.adapter).map(|key| key.to_hex().to_string())).flatten())
    }

    /// Check whether the current cache/seed view has any driver-admitted donor
    /// pipeline artifact (general or queued-path blob, retained generation,
    /// populated seed, or importable segment) in its original form.
    #[cfg(target_os = "linux")]
    #[doc(hidden)]
    pub fn probe_donor_pipeline_cache() -> Result<bool> {
        let opened = pollster::block_on(Self::open_device(
            DeviceNeeds::ALL, DeviceMode::Hardware, Default::default(),
            DevicePurpose::Render, Instant::now(), None,
        ))?;
        let info = &opened.info;
        let supported = matches!(
            pipelines::Mode::for_device(DeviceMode::Hardware, info.backend, &opened.device),
            pipelines::Mode::Native,
        );
        if !supported {
            return Ok(false);
        }
        let admitted = |family| {
            let mut store = disk_cache::Store::new(info, &opened.device);
            pipelines::NativeCache::probe_donor_admission(&mut store, &opened.device, info, family)
        };
        let ok = admitted(disk_cache::PipelineFamily::General)
            || (opened.path_unavailable.is_none() && admitted(disk_cache::PipelineFamily::QueuedPath));
        opened.errors.check()?;
        Ok(ok)
    }

    /// A renderer for scenes not yet known: its device provides everything vork can use.
    pub fn new() -> Result<Self> {
        Self::providing(None, DeviceNeeds::ALL)
    }
    /// Open the default adapter for setup using the same admission policy as rendering.
    #[doc(hidden)]
    pub fn new_for_setup(
        prepare_seed: Option<fn(&str, &Path)>,
        acquire: &mut (dyn FnMut(&Path) -> Result<()> + Send),
        activity: fn(SetupActivity) -> Result<()>,
    ) -> Result<Self> {
        let loss = failure::SessionLoss::default();
        let health = vork_encode::gpu_memory::DeviceHealth::new(loss.clone());
        health.checked(pollster::block_on(Self::create_device_with_owner(
            DeviceNeeds::ALL, DeviceMode::Setup(prepare_seed, activity), loss, None, Some(acquire),
        )))
    }

    /// Whether this renderer's device provides `needs`.
    pub(crate) fn provides(&self, needs: DeviceNeeds) -> bool {
        self.needs.covers(needs)
    }
    /// The renderer for work with `needs`: `held` when its device provides them, otherwise a new device that
    /// provides them and everything `held` did, so a process's device only ever gains. Nothing made on `held`
    /// can be used with the new device: the caller drops its installations first when `held` does not provide
    /// `needs`. The pipelines `held` compiled reach the new device through the disk pipeline cache, which
    /// `held` saves when it is dropped here, before the new device reads it.
    pub(crate) fn providing(held: Option<Self>, needs: DeviceNeeds) -> Result<Self> {
        let loss = held.as_ref().map(|r| r.errors.health().session.clone()).unwrap_or_default();
        Self::providing_in(held, needs, loss)
    }
    pub(crate) fn providing_in(held: Option<Self>, needs: DeviceNeeds, loss: failure::SessionLoss) -> Result<Self> {
        loss.check()?;
        let needs = match held {
            Some(held) if held.provides(needs) => return Ok(held),
            Some(held) => {
                let needs = held.needs.with(needs);
                drop(held);
                needs
            }
            None => needs,
        };
        loss.check()?;
        pollster::block_on(Self::create_in(needs, DeviceMode::Hardware, loss))
    }
    /// The device `providing` would replace this one with, opened while this one and what is installed on it
    /// stay: a session proves a candidate on it and only then lets this one go. This renderer's pipelines are
    /// saved first, so the new device reads them from the disk pipeline cache.
    pub(crate) fn beside(&self, needs: DeviceNeeds) -> Result<Self> {
        self.settle_pipelines()?;
        pollster::block_on(Self::create_in(self.needs.with(needs), DeviceMode::Hardware, self.errors.health().session.clone()))
    }
    /// Compile release assets without a GPU or any native driver execution. The
    /// no-op device retains normal scene planning and Slang/cache paths. This
    /// entry point never renders and is separate from production device admission.
    #[doc(hidden)]
    pub fn prepare_release_shaders(scenes: &[PathBuf], settings: &[vork_scene::Settings]) -> Result<()> {
        let renderer = pollster::block_on(Self::create(DeviceNeeds::ALL, DeviceMode::Noop(NoopWork::ReleaseUnits)))?;
        #[cfg(any(target_os="linux",target_os="windows",target_os="macos"))]
        {
            if programs::preparation_workers() > 1 {
                return std::thread::scope(|scope| {
                    let engines = scope.spawn(|| passes::path::prepare_engine(&renderer));
                    renderer.prepare_release_scenes(scenes, settings)?;
                    pipelines::join(engines)
                });
            }
            passes::path::prepare_engine(&renderer)?;
        }
        renderer.prepare_release_scenes(scenes, settings)
    }

    fn prepare_release_scenes(&self, scenes: &[PathBuf], settings: &[vork_scene::Settings]) -> Result<()> {
        // Common selects first-picture fallbacks that exhaustive scene
        // installation can bypass in favor of exact variants.
        self.warm_setup(SetupTier::Common)?;
        self.warm_setup(SetupTier::All)?;
        let mut jobs = Vec::new();
        for path in scenes {
            let scene = Arc::new(load_scene_document(path)?);
            for settings in settings {
                for variants in [pipelines::VariantCompile::Setup, pipelines::VariantCompile::Inline] {
                    jobs.push((path, scene.clone(), settings, variants));
                }
            }
        }
        programs::parallel_map_with_limit(&jobs, programs::preparation_workers(), |(path, scene, settings, variants)| {
            let mut scene = scene.as_ref().clone();
            scene.render.resolution = [64, 64];
            scene.render.settings = (*settings).clone();
            let base = path.parent().unwrap_or(Path::new("."));
            let options = InstallOptions { variants: variants.clone(), ..Default::default() };
            match self.install_with_options(scene, base, options) {
                Err(error) if failure::raster_refused(&error) => {
                    vork_slang::progress::line(format!("prepare {}: raster skipped: {error:#}", path.display()));
                }
                result => {
                    let installed = result.with_context(|| format!("prepare {} with {:?}", path.display(), settings.integrator))?;
                    let _frame = installed.create_frame_slot(self, Default::default())?;
                }
            }
            Ok(())
        })?;
        self.finish_shader_warmup()
    }
    /// Run scene installation against the CPU-only no-op backend. No driver is
    /// opened and no frame is submitted; all install diagnostics are shared.
    pub fn check(path: &Path, profile: &vork_scene::Profile, shaders: bool) -> Result<()> {
        Self::check_with_overrides(path, profile, shaders, &Default::default())
    }

    pub fn check_with_overrides(path: &Path, profile: &vork_scene::Profile, shaders: bool, call: &vork_scene::CallOverrides) -> Result<()> {
        let _warnings = warnings::Collector::current().is_none()
            .then(|| warnings::Collector::default().enter());
        let settings = profile.resolve(&call.settings).map_err(|error| error.context(failure::FailureKind::Usage))?;
        let opened = footage::Opened::default();
        let base = path.parent().unwrap_or(Path::new("."));
        let (scene, _) = shot::admit_picture(shot::load_document(path, None, None)?, path, profile, settings,
            call, None, None, false, false, true, InputIdentity::Reuse, &opened)?;
        let scene = Arc::unwrap_or_clone(scene);
        if audio::may_have_audio(&scene) { audio::Mix::new_in(&scene, base, &opened).map_err(failure::scene)?; }
        let renderer = pollster::block_on(Self::create(DeviceNeeds::ALL, DeviceMode::Noop(NoopWork::Check { shaders })))
            .map_err(failure::setup)?;
        // A 2D canvas: its fonts load and its text lays out (Moda's text engine, CPU side).
        if scene.is_canvas() {
            return canvas::check(&scene, base, &renderer, &opened).with_context(|| format!("check scene {}", path.display())).map_err(failure::scene);
        }
        let installed = renderer.install_with_options(scene, base,
            InstallOptions { opened, diagnose_camera: true, variants: pipelines::VariantCompile::Setup, ..Default::default() })
            .with_context(|| format!("install scene {}", path.display()))?;
        shot::check_timeline(&installed)?;
        camera_program::check_samples(&installed).map_err(failure::scene)?;
        let frames = shot::clip_frame_count(installed.render())?;
        installed.warn_shutter_copies(&profile.name, shot::shutter_probe_indices(frames)
            .map(|index| vork_time::Request::Frame(index as u32, installed.render().fps)));
        installed.warn_enclosing_lights(&vork_time::Request::Numeric(0.));
        if let Some(obstruction) = installed.obstruction_at(&vork_time::Request::Numeric(0.)) { obstruction.warn_inside(); }
        Ok(())
    }

    async fn create(needs: DeviceNeeds, mode: DeviceMode) -> Result<Self> {
        Self::create_in(needs, mode, Default::default()).await
    }

    async fn create_in(needs: DeviceNeeds, mode: DeviceMode, loss: failure::SessionLoss) -> Result<Self> {
        loss.check()?;
        let health = vork_encode::gpu_memory::DeviceHealth::new(loss.clone());
        health.checked(Self::create_device(needs, mode, loss, None).await)
    }

    async fn open_device(
        needs: DeviceNeeds, mode: DeviceMode, loss: failure::SessionLoss, purpose: DevicePurpose, start: Instant, caps: Option<&disk_cache::RasterCapabilities>,
    ) -> Result<OpenedDevice> {
        let noop = mode.noop();
        // One process-wide instance: wgpu-core numbers devices per instance, so
        // separate instances would give every Renderer the same device id and
        // mix their timing receipts (one Renderer's drop forgot another's).
        static INSTANCE: OnceLock<wgpu::Instance> = OnceLock::new();
        static INSTANCE_INIT: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let backends = if noop { wgpu::Backends::NOOP }
            else { supported_backends(std::env::var("WGPU_BACKEND").ok().as_deref())? };
        let make_instance = || -> Result<wgpu::Instance> {
            let mut flags = wgpu::InstanceFlags::default();
            if !cfg!(debug_assertions) {
                // Only engine-owned indexed draw commands are indirect: index ranges
                // come from installed meshes and instance counts are capacity-clamped
                // by compute/camera culling. Authored programs cannot write commands.
                // Avoid wgpu's eager validation pipelines and per-draw validation pass.
                flags.remove(wgpu::InstanceFlags::VALIDATION_INDIRECT_CALL);
            }
            let descriptor = wgpu::InstanceDescriptor {
                backends,
                memory_budget_thresholds: wgpu::MemoryBudgetThresholds {
                    for_resource_creation: Some(100),
                    for_device_loss: None,
                },
                flags: if noop { flags } else { flags.with_env() },
                backend_options: if noop {
                    wgpu::BackendOptions { noop: wgpu::NoopBackendOptions { enable: true }, ..Default::default() }
                } else { Default::default() },
                ..wgpu::InstanceDescriptor::new_without_display_handle()
            };
            if noop {
                // The CPU-only backend numbers devices per instance too. Independent
                // preparation sessions must have distinct live device identities.
                static NOOP: OnceLock<wgpu::Instance> = OnceLock::new();
                return Ok(NOOP.get_or_init(|| wgpu::Instance::new(descriptor)).clone());
            }
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            return vulkan_runtime::instance(descriptor, &loss);
            #[cfg(not(any(target_os = "linux", target_os = "windows")))]
            Ok(wgpu::Instance::new(descriptor))
        };
        let selected = if noop { None } else { selected_gpu()? };
        let preparation_instance;
        let instance = if noop {
            preparation_instance = make_instance()?;
            &preparation_instance
        } else {
            if INSTANCE.get().is_none() {
                let _guard = INSTANCE_INIT.lock().map_err(|_| anyhow::anyhow!("GPU instance initialization lock poisoned"))?;
                if INSTANCE.get().is_none() {
                    // Failed initialization remains retryable in library callers.
                    let instance = make_instance().map_err(|error| match selected {
                        Some(GpuSelection::Cpu) => error.context(CPU_ADAPTER_UNAVAILABLE),
                        _ => error.context(rt::NoSupportedGpu),
                    })?;
                    let _ = INSTANCE.set(instance);
                }
            }
            INSTANCE.get().unwrap()
        };
        let instance_ms = start.elapsed().as_secs_f64() * 1000.;
        let adapter_start = Instant::now();
        let capability_features = caps.map(|caps| {
            wgpu::Features::from_bits(caps.features).context("invalid adapter capability flags")
        }).transpose()?;
        let ray_query = wgpu::Features::EXPERIMENTAL_RAY_QUERY;
        let requested_rays = if needs.ray_queries {
            capability_features.unwrap_or(ray_query) & ray_query
        } else {
            wgpu::Features::empty()
        };
        let requirements = AdapterRequirements::new(requested_rays, selected);
        let (adapter, mut info, _driver) = select_opened_adapter(
            noop,
            selected,
            purpose,
            |selection| async move {
                let adapters = instance.enumerate_adapters(backends).await;
                let chosen = match selection {
                    GpuSelection::Cpu => cpu_adapter_index(adapters.iter().map(|adapter| {
                        (adapter.get_info(), adapter.features())
                    }), requirements)?,
                    GpuSelection::Hardware(index) => {
                        let infos: Vec<_> = adapters.iter().map(wgpu::Adapter::get_info).collect();
                        hardware_adapter_index(&infos, index)?
                    }
                };
                Ok(adapters.into_iter().nth(chosen).expect("index from the same enumeration"))
            },
            || async {
                instance
                    .request_adapter(&wgpu::RequestAdapterOptions {
                        power_preference: wgpu::PowerPreference::HighPerformance,
                        ..Default::default()
                    })
                    .await.map_err(|error| {
                        #[cfg(any(target_os = "linux", target_os = "windows"))]
                        {
                            let diagnostic = vulkan_runtime::adapter_failure(instance, &error);
                            return match diagnostic {
                                Ok((message, true)) => anyhow::Error::new(error).context(NoEligibleAdapter(message)),
                                Ok((message, false)) => anyhow::Error::new(error).context(message),
                                Err(native) => native,
                            };
                        }
                        #[cfg(not(any(target_os = "linux", target_os = "windows")))]
                        anyhow::Error::new(error).context(NoEligibleAdapter(
                            "No usable GPU adapter exposed by the platform driver; check the graphics driver and device access (Metal requires Apple Silicon)".into(),
                        ))
                    }).context(rt::NoSupportedGpu)
            },
            |preferred| default_render_adapter(instance, backends, preferred, requirements, &loss),
            wgpu::Adapter::get_info,
            |adapter, fetch| {
                #[cfg(target_os = "linux")]
                { disk_cache::has_pipeline_seed_candidate(adapter, fetch) }
                #[cfg(not(target_os = "linux"))]
                { let _ = (adapter, fetch); false }
            },
            |adapter| check_adapter(adapter, requirements, &loss),
        ).await?;
        let adapter_ms = adapter_start.elapsed().as_secs_f64() * 1000.;
        if !noop && info.device_type == wgpu::DeviceType::Cpu {
            let _ = writeln!(std::io::stderr(), "GPU: software rendering on the CPU; expect slow renders.");
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            let lavapipe_bug = info.backend == wgpu::Backend::Vulkan
                && vulkan_runtime::adapter_has_lavapipe_cache_bug(&adapter);
            #[cfg(not(any(target_os = "linux", target_os = "windows")))]
            let lavapipe_bug = false;
            if lavapipe_bug {
                let _ = writeln!(std::io::stderr(), "First-run CPU shader compilation can take several minutes. vork's pipeline cache is disabled on Mesa lavapipe before 26.2 due to a Gallivm compiler crash; Mesa's own shader disk cache can still speed later runs.");
            } else {
                let _ = writeln!(std::io::stderr(), "First-run CPU shader compilation can take several minutes.");
            }
        }
        let device_start = Instant::now();
        // Vulkan exposes the actual single-allocation limit; it is independent
        // of buffer binding budgets and texture dimensions.
        #[allow(unused_mut)]
        let mut max_texture_allocation = u64::MAX;
        #[allow(unused_mut)]
        let mut device_memory = u64::MAX;
        #[allow(unused_mut)]
        let mut vulkan_driver_version = None;
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        if let Some(hal) = unsafe { adapter.as_hal::<wgpu::hal::api::Vulkan>() } {
            let mut maintenance = ash::vk::PhysicalDeviceMaintenance3Properties::default();
            let mut properties = ash::vk::PhysicalDeviceProperties2::default()
                .push_next(&mut maintenance);
            unsafe { hal.shared_instance().raw_instance().get_physical_device_properties2(hal.raw_physical_device(), &mut properties); }
            vulkan_driver_version = Some(properties.properties.driver_version);
            max_texture_allocation = maintenance.max_memory_allocation_size;
            device_memory = device_local_heaps(&vulkan_memory_properties(&hal)).max().unwrap_or(u64::MAX);
        }

        if noop {
            info.backend = if cfg!(target_os = "macos") { wgpu::Backend::Metal } else { wgpu::Backend::Vulkan };
            info.device_type = wgpu::DeviceType::DiscreteGpu;
            device_memory = 8 << 30;
        }
        if !noop && vork_slang::progress::journaling() {
            let radv = info.backend == wgpu::Backend::Vulkan && info.vendor == 0x1002
                && info.driver.to_ascii_lowercase().contains("radv");
            vork_slang::progress::adapter(&compile_adapter(&info), radv);
        }
        let material_table = material_table_features();
        let supported = capability_features.unwrap_or_else(|| adapter.features());
        let mappable_undo = wgpu::Features::MAPPABLE_PRIMARY_BUFFERS;
        let use_mappable_undo = caps.map_or(info.device_type == wgpu::DeviceType::DiscreteGpu, |caps| {
            wgpu::Features::from_bits(caps.enabled_features).is_some_and(|features| features.contains(mappable_undo))
        });
        // Even without any ray pipeline, enabling ray queries initializes
        // the Vulkan driver's ray runtime.
        let features = requirements.enabled_rays(supported) | (supported
            & (wgpu::Features::TIMESTAMP_QUERY
                | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS
                | wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES
                | if needs.prefer_layered_captures { wgpu::Features::MULTIVIEW | wgpu::Features::MULTISAMPLE_ARRAY } else { wgpu::Features::empty() }
                | material_table
                | if use_mappable_undo { mappable_undo } else { wgpu::Features::empty() }
                | wgpu::Features::DUAL_SOURCE_BLENDING
                | wgpu::Features::INDIRECT_FIRST_INSTANCE
                // Slang uses BaseVertex for draw-relative SV_VertexID in visibility and depth.
                | wgpu::Features::SHADER_FLOAT32_ATOMIC
                | wgpu::Features::SHADER_DRAW_INDEX
                | wgpu::Features::PIPELINE_CACHE
                | wgpu::Features::PASSTHROUGH_SHADERS
                | wgpu::Features::PRIMITIVE_INDEX
                | wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES
                | wgpu::Features::TEXTURE_FORMAT_16BIT_NORM
                | wgpu::Features::TEXTURE_COMPRESSION_BC
                | wgpu::Features::TEXTURE_COMPRESSION_ASTC
                // Ray-hit surfaces read raster geometry through a buffer array.
                | crate::rt::HIT_BUFFER_FEATURES
                // Encoder/compositor surfaces may use BGRA storage whenever
                // the adapter advertises it, independently of its backend.
                | wgpu::Features::BGRA8UNORM_STORAGE));
        if noop {
            let integer_msaa = adapter.get_texture_format_features(wgpu::TextureFormat::Rgba32Uint)
                .flags.contains(wgpu::TextureFormatFeatureFlags::MULTISAMPLE_X4);
            rt::check_adapter_requirements(&info, features, rt::HIT_BUFFER_FEATURES, true)?;
            check_render_features(&info.name, features, integer_msaa)?;
        }
        let mut limits = bounded_device_limits(caps.map_or_else(|| adapter.limits(), |caps| caps.limits.clone()));
        if noop && caps.is_none() {
            // Offline checks cover the largest storage binding exposed by our
            // backends. Hardware admission happens on the rendering adapter.
            limits.max_storage_buffer_binding_size = limits.max_storage_buffer_binding_size
                .min(u64::from(u32::MAX)) & !(wgpu::wgt::STORAGE_BINDING_SIZE_ALIGNMENT as u64 - 1);
            limits.max_texture_dimension_2d = 16384;
            limits.min_uniform_buffer_offset_alignment = 256;
            limits.min_storage_buffer_offset_alignment = 256;
            #[cfg(target_os = "macos")]
            {
                // Match Metal's hardware workgroup row limit so WGSL shaders that
                // embed it (TLAS placement, shadow bounds) lower to identical MSL.
                limits.max_compute_workgroups_per_dimension = 0xFFFF;
            }
        }
        let callables = wgpu::Features::EXPERIMENTAL_PATH_CALLABLES;
        let mut missing: Option<&str> = None;
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        if !noop {
            let hal = unsafe { adapter.as_hal::<wgpu::hal::api::Vulkan>() }.context("Vulkan adapter unavailable")?;
            missing = hal.get_physical_device_features().missing_path_requirement(hal.physical_device_capabilities());
        }
        let enable_callables = caps.is_none_or(|caps| {
            wgpu::Features::from_bits(caps.enabled_features).is_some_and(|features| features.contains(callables))
        });
        let requested = if enable_callables && missing.is_none() && features.contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY) {
            features | (supported & callables)
        } else { features };
        if let Some(caps) = caps {
            ensure!(requested.bits() == caps.enabled_features, "target receipt lacks current device feature selection");
        }
        let descriptor = wgpu::DeviceDescriptor {
            label: Some("vork"),
            required_features: requested,
            required_limits: limits,
            // SAFETY: the renderer owns the query resources and optional trace commands.
            experimental_features: if features.contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY) {
                unsafe { wgpu::ExperimentalFeatures::enabled() }
            } else {
                wgpu::ExperimentalFeatures::disabled()
            },
            ..Default::default()
        };
        #[cfg(target_os = "linux")]
        let external_semaphore = if info.backend == wgpu::Backend::Vulkan && info.vendor == constants::NVIDIA_VENDOR_ID {
            let hal = unsafe { adapter.as_hal::<wgpu::hal::api::Vulkan>() }.context("Vulkan adapter unavailable")?;
            let extensions = unsafe { hal.shared_instance().raw_instance().enumerate_device_extension_properties(hal.raw_physical_device())? };
            extensions.iter().any(|ext| unsafe {
                std::ffi::CStr::from_ptr(ext.extension_name.as_ptr()) == ash::khr::external_semaphore_fd::NAME
            })
        } else { false };
        let admission = vork_encode::gpu_memory::DeviceHealth::new(loss.clone());
        let open = async |descriptor: wgpu::DeviceDescriptor<'_>| -> Result<(wgpu::Device, wgpu::Queue)> {
            admission.check()?;
            let result = async {
                #[cfg(target_os = "linux")]
                if external_semaphore {
                    // SAFETY: use this adapter's device and the same descriptor for both calls.
                    unsafe {
                        let hal = adapter.as_hal::<wgpu::hal::api::Vulkan>().context("Vulkan adapter unavailable")?;
                        let device = hal.open_with_callback(
                            descriptor.required_features,
                            &descriptor.required_limits,
                            &descriptor.memory_hints,
                            Some(Box::new(|args| {
                                args.extensions.push(ash::khr::external_semaphore_fd::NAME);
                            })),
                        )?;
                        return Ok(adapter.create_device_from_hal::<wgpu::hal::api::Vulkan>(device, &descriptor)?);
                    }
                }
                Ok(adapter.request_device(&descriptor).await?)
            }.await;
            admission.checked(result)
        };
        let raster = (!noop && requested.contains(callables)).then(|| wgpu::DeviceDescriptor {
            required_features: features,
            ..descriptor.clone()
        });
        let adapter_label = device_open::adapter_label(&info, vulkan_driver_version);
        let ((device, queue), path_open_failure) =
            device_open::open(&adapter_label, descriptor, raster, open).await?;
        // Apple GPUs share system memory; Metal reports how much one device should use.
        #[cfg(target_os = "macos")]
        if let Some(hal) = unsafe { device.as_hal::<wgpu::hal::api::Metal>() } {
            use objc2_metal::MTLDevice;
            device_memory = hal.raw_device().recommendedMaxWorkingSetSize();
            if !hal.raw_device().supportsFunctionPointers() {
                missing = Some("Metal function tables (supportsFunctionPointers)");
            } else if !hal.raw_device().supportsRaytracing() {
                missing = Some("Metal ray tracing (supportsRaytracing)");
            }
        } else if !noop {
            missing = Some("a native Metal device");
        }
        let mut missing = missing.map(str::to_owned);
        #[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos"))]
        if !noop && path_open_failure.is_none() && missing.is_none() {
            missing = passes::path::missing_layout_requirement(&device);
        }
        let path_unavailable = path_open_failure.or_else(|| {
            missing.map(|requirement| device_open::path_unavailable(
                &adapter_label, &format!("this GPU driver does not offer {requirement}"), true,
            ))
        });
        let errors = gpu_memory::Errors::install(&device, loss);
        #[cfg(target_os = "macos")]
        if let Some(hal) = unsafe { queue.as_hal::<wgpu::hal::api::Metal>() } {
            // A callback on an already discarded queue still belongs to this session.
            let health = errors.health().clone();
            hal.observe_command_buffer_errors(move |error| health.observe_source(error));
        }
        Ok(OpenedDevice {
            adapter, info, device, queue, errors, path_unavailable,
            max_texture_allocation, device_memory, instance_ms, adapter_ms, device_start,
        })
    }

    async fn create_device(
        needs: DeviceNeeds, mode: DeviceMode, loss: failure::SessionLoss,
        target: Option<(&disk_cache::RasterCapabilities, bool)>,
    ) -> Result<Self> {
        Self::create_device_with_owner(needs, mode, loss, target, None).await
    }

    async fn create_device_with_owner(
        needs: DeviceNeeds, mode: DeviceMode, loss: failure::SessionLoss,
        target: Option<(&disk_cache::RasterCapabilities, bool)>,
        acquire: Option<&mut (dyn FnMut(&Path) -> Result<()> + Send)>,
    ) -> Result<Self> {
        #[cfg(target_os = "macos")]
        crate::metal_libraries::install();
        let caps = target.map(|(caps, _)| caps);
        let start = Instant::now();
        let OpenedDevice {
            adapter, info, mut device, queue, errors, path_unavailable,
            max_texture_allocation, device_memory, instance_ms, adapter_ms, device_start,
        } = Self::open_device(needs, mode, loss, DevicePurpose::Render, start, caps).await?;
        let info = caps.map_or(info, |caps| caps.adapter.clone());
        let setup_backend = SetupBackend::for_device(info.backend, target.map_or(path_unavailable.is_none(), |(_, path)| path));
        let recipe_capture = matches!(mode, DeviceMode::Noop(NoopWork::Recipes)).then(|| {
            let capture = Arc::new(disk_cache::setup_recipes::Recorder::default());
            device.observe_pipeline_creation(capture.clone());
            capture
        });
        let uploads = upload::Uploads::register(&device, &queue, &errors);
        let residency = gpu_memory::ledger(&device);
        let device_ms = device_start.elapsed().as_secs_f64() * 1000.;
        let cache_start = Instant::now();
        // Reopens retain the producer lease, so they have no acquisition
        // callback to mark the transition from device creation to cache I/O.
        if acquire.is_none() && let DeviceMode::Setup(_, activity) = mode {
            activity(SetupActivity::Archive)?;
        }
        let disk_cache = disk_cache::Store::new(&info, &device);
        let cache_mode = pipelines::Mode::for_device(mode, info.backend, &device);
        let native_cache = matches!(cache_mode, pipelines::Mode::Native);
        // Serialize only producers for this device. Open after ownership
        // so a waiter sees the last producer's completed checkpoints.
        if native_cache && disk_cache::disk_cache_enabled()
            && let Some(acquire) = acquire
            && let Some(path) = disk_cache.setup_cache_path(&device, &info)
        {
            acquire(&path)?;
        }
        #[cfg(any(target_os = "linux", target_os = "macos", windows))]
        if let DeviceMode::Setup(Some(prepare), _) = mode
            && native_cache
            && let Some((key, directory)) = disk_cache::pending_seed_download(&device, &info)
        {
            prepare(&key, &directory);
        }
        let compiler = pipelines::Compiler::general(&device, &disk_cache, &info, cache_mode);
        #[cfg(any(target_os="linux",target_os="windows"))]
        let path_libraries = path_trace::LibraryCache::new(
            disk_cache.clone(), info.clone(), compiler.clone(),
            native_cache && info.backend == wgpu::Backend::Vulkan,
        );
        let pipelines = pipelines::Registry::default();
        errors.check()?;
        // Qualification can lower the startup headroom on a larger device. It
        // cannot increase native memory or bypass allocation/binding limits.
        let camera_memory_override=match std::env::var("VORK_CAMERA_MEMORY_BYTES") {
            Ok(value)=>Some(value.parse::<u64>().context("VORK_CAMERA_MEMORY_BYTES must be an unsigned byte count")?),
            Err(std::env::VarError::NotPresent)=>None,
            Err(error)=>return Err(error.into()),
        };
        let (camera_memory, camera_memory_usage_at_creation, camera_memory_override_lowered) =
            residency::camera_budget(&device, device_memory, camera_memory_override);
        // Moda's 2D engine creates its pipelines on this device through the same compiler and cache.
        let canvas_pipelines = moda_text_draw::device::PipelineDevice::register(&device, Some(queue.clone()), Some(std::sync::Arc::new(compiler.clone())));
        let canvas_sample_counts = match caps {
            Some(caps) => caps.sample_counts(device.features())?,
            None => moda_engine::device::SampleCounts::query(&adapter, &device),
        };
        let unorm16_mips = match caps {
            Some(caps) => caps.unorm16_mips(device.features())?,
            None => materials::Unorm16MipSupport::query(&adapter, &device),
        };
        #[cfg(not(target_arch = "wasm32"))]
        if needs.prefer_layered_captures && (!mode.noop() || matches!(mode, DeviceMode::Noop(NoopWork::Recipes))) {
            moda_engine::frame::prepare_capture_pipelines(&device, canvas_sample_counts);
            if matches!(mode, DeviceMode::Noop(NoopWork::Recipes)) {
                canvas_pipelines.settle();
            }
        }
        errors.check()?;
        Ok(Self {
            probe_placement: Default::default(),
            path_unavailable,
            setup_backend,
            canvas_sample_counts,
            unorm16_mips,
            canvas_pipelines: Some(canvas_pipelines),
            denoiser: Mutex::new(None),
            failed_gpu_denoiser: Default::default(),
            command_finish: OnceLock::new(),
            raster_query_pool: Default::default(),
            timestamp_marker: OnceLock::new(),
            #[cfg(any(test, feature = "test-support"))]
            reference_transport_bounces: None,
            #[cfg(any(test, feature = "test-support"))]
            reference_transparent_bounces: None,
            #[cfg(test)]
            dielectric_arena_cap: None,
            #[cfg(test)]
            test_compute_fault_frames: Default::default(),
            #[cfg(test)]
            test_gpu_segment_times: None,
            #[cfg(test)]
            test_candidate_allowance: None,
            #[cfg(test)]
            test_initial_candidate_allowance: None,
            #[cfg(test)]
            test_path_launches: None,
            #[cfg(test)]
            evaluation_estimate: None,
            #[cfg(test)]
            evaluation_memory: None,
            recipe_capture,
            errors,
            device,
            queue,
            uploads,
            adapter,
            adapter_info: info,
            // Reopening between warmup batches must not repeat an offline lookup.
            mode: match mode {
                DeviceMode::Setup(_, activity) => DeviceMode::Setup(None, activity),
                other => other,
            },
            needs,
            max_texture_allocation,
            device_memory,
            camera_memory,
            camera_memory_usage_at_creation,
            camera_memory_override_lowered,
            residency,
            startup: start.elapsed(),
            startup_stages_ms: [
                ("instance", instance_ms),
                ("adapter", adapter_ms),
                ("device", device_ms),
                ("cache", cache_start.elapsed().as_secs_f64() * 1000.),
            ],
            disk_cache,
            compiler,
            #[cfg(target_os = "macos")]
            metal_path: OnceLock::new(),
            #[cfg(any(target_os="linux",target_os="windows"))]
            path_libraries: std::sync::Arc::new(path_libraries),
            path_pool: Default::default(),
            program_pipelines: Mutex::new(Default::default()),
            pipelines,
            brdf: Mutex::new(None),
            scattering_fits: OnceLock::new(),
            coated_scattering_fits: OnceLock::new(),
        })
    }
    /// Pipelines for a scene shader variant with material programs, kept for
    /// the process lifetime per variant (the driver pipeline cache persists them).
    #[cfg(test)]
    fn program_pipelines(
        &self,
        raster_samples:u32,
        ray_shadows:bool,
        slang:slang_forward::SlangScene,
        geometry:&std::collections::HashSet<pipelines::GeometryKey>,
        kernels:&[pipelines::ProgramKernel],
    ) -> Result<(std::sync::Arc<CachedPipelines>, pipelines::KernelInputs)> {
        self.program_pipelines_for(raster_samples, ray_shadows, slang, geometry, kernels, false)
    }
    fn program_pipelines_for(
        &self,
        raster_samples:u32,
        ray_shadows:bool,
        slang:slang_forward::SlangScene,
        geometry:&std::collections::HashSet<pipelines::GeometryKey>,
        kernels:&[pipelines::ProgramKernel],
        defer_cold_lookups: bool,
    ) -> Result<(std::sync::Arc<CachedPipelines>, pipelines::KernelInputs)> {
        let scope=self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let candidate=std::sync::Arc::new(CachedPipelines::with_sources(self,raster_samples,ray_shadows,slang));
        if let Some(error)=pollster::block_on(scope.pop()) {
            self.errors.health().observe_source(&error);
            // Slang accepted the program, so its own diagnostics are past: what the device's
            // validation then refuses is a device or renderer limit, after whatever it recorded.
            self.errors.check()?;
            return Err(anyhow::Error::new(error).context("program shader").context(failure::FailureKind::Device));
        }
        // A check-only install never executes pipelines or reuses their registry.
        // In particular, it must not capture native compiler inputs or receipts.
        if self.check_only() { return Ok((candidate, Default::default())); }
        // Requested kernels are scene inputs. Fallback selection and background
        // compilation are slot state and must not change the registry identity.
        let (key, kernel_inputs) = candidate.prepare_identity(&self.pipelines, geometry, kernels, defer_cold_lookups)?;
        let mut registries=self.program_pipelines.lock().unwrap();
        Ok((registries.entry(key).or_insert(candidate).clone(), kernel_inputs))
    }
    /// The shared built-in pipelines for one raster coverage sample count.
    fn cached_pipelines(
        &self,
        raster_samples: u32,
    ) -> std::sync::Arc<CachedPipelines> {
        let cached = self.pipelines.scene[usize::from(raster_samples > 1)]
        .get_or_init(|| {
            std::sync::Arc::new(CachedPipelines::with_sources(
                self,
                raster_samples,
                false,
                Default::default(),
            ))
        });
        std::sync::Arc::clone(cached)
    }
    /// Wall time per driver pipeline creation call; concurrent times overlap.
    pub fn pipeline_timings(&self) -> Vec<(String, f64)> {
        self.compiler.pipeline_timings()
    }
    fn create_compute_pipeline(
        &self,
        descriptor: &wgpu::ComputePipelineDescriptor<'_>,
    ) -> wgpu::ComputePipeline {
        self.compiler.compute(descriptor)
    }
    fn create_render_pipeline(
        &self,
        descriptor: &wgpu::RenderPipelineDescriptor<'_>,
    ) -> wgpu::RenderPipeline {
        self.compiler.render(descriptor)
    }
    fn noop(&self) -> bool {
        self.mode.noop()
    }

    fn check_only(&self) -> bool {
        matches!(self.mode, DeviceMode::Noop(NoopWork::Check { shaders: false } | NoopWork::Recipes))
    }

    fn check_scene_shaders(&self) -> bool {
        matches!(self.mode, DeviceMode::Noop(NoopWork::Check { shaders: true }))
    }

    fn prepare_path_units(&self) -> bool {
        matches!(self.mode, DeviceMode::Noop(NoopWork::ReleaseUnits))
    }

    /// Cache file identifying the device and driver used for native Vulkan pipelines.
    #[doc(hidden)]
    pub fn native_catalogue_cache(&self) -> Option<&Path> {
        if !disk_cache::disk_cache_enabled()
            || !matches!(self.setup_backend, SetupBackend::Vulkan { .. })
            || !self.pipeline_cache_supported()
        {
            return None;
        }
        let stamp = Self::catalogue_stamp();
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        if self.path_libraries.opened_cache().is_some_and(|path| !path.is_known(&stamp)) {
            return Some(&self.compiler.cache_report().path);
        }
        (!self.compiler.is_known(&stamp)).then(|| self.compiler.cache_report().path.as_path())
    }

    /// Report what the driver accepted, waiting for background cache opening if needed.
    pub fn pipeline_cache_admission(&self) -> &PipelineCacheAdmission {
        &self.compiler.cache_report().admission
    }

    pub fn pipeline_cache_supported(&self) -> bool {
        self.compiler.cache().is_some()
    }
    /// Save new pipelines in the background (`pipelines::Compiler::save_soon`): the caller never
    /// waits for the driver's serialization or for the filesystem.
    ///
    /// Delivering a render's output never waits for a save, and creating a pipeline never waits
    /// for one either: the save runs on another thread, and neither driver cache makes a creation
    /// wait for a serialization (Metal defers an addition that meets one). Each completion through
    /// the persistent cache requests a checkpoint. Renders also request a save at milestones to
    /// retry any failed publication and cover driver work on devices without a persistent cache.
    /// A process about to exit
    /// saves whatever is finished,
    /// after its output is delivered (`finish_pipeline_save`): otherwise a one-shot would never
    /// leave its pipelines for the next process. Setup and library teardown wait for outstanding
    /// variants and save synchronously.
    pub(crate) fn save_pipelines_soon(&self) {
        self.compiler.save_soon();
        #[cfg(target_os = "macos")]
        if let Some(path) = self.opened_metal_path_archive() {
            path.save_soon();
        }
        #[cfg(any(target_os="linux",target_os="windows"))]
        if let Some(path) = self.path_libraries.opened_cache() {
            path.save_soon();
        }
    }
    /// Leave on disk whatever pipelines this renderer has finished: wait for a save that is running,
    /// then save what is still new, such as a background variant that finished after the last
    /// `save_pipelines_soon`. Variants still compiling are not waited for. For a process that
    /// exits with its GPU owners alive, once every output is delivered and flushed.
    #[doc(hidden)]
    pub fn finish_pipeline_save(&self) {
        self.compiler.finish_save();
        #[cfg(target_os = "macos")]
        if let Some(path) = self.opened_metal_path_archive() {
            path.finish_save();
        }
        #[cfg(any(target_os="linux",target_os="windows"))]
        if let Some(path) = self.path_libraries.opened_cache() {
            path.finish_save();
        }
    }
    /// Wait for background feature variants and persist newly compiled pipelines.
    /// Library callers may explicitly warm all variants for a later process.
    /// Dropping the renderer also settles; one-shot CLI rendering exits with its
    /// GPU owners alive instead of waiting for unused variants.
    pub fn settle_pipelines(&self) -> Result<()> {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(canvas) = &self.canvas_pipelines {
            canvas.settle();
        }
        self.compiler.settle()?;
        #[cfg(target_os = "macos")]
        if let Some(path) = self.opened_metal_path_archive() {
            path.settle()?;
        }
        if let DeviceMode::Setup(_, activity) = self.mode { activity(SetupActivity::Checkpoint)?; }
        #[cfg(target_os = "macos")]
        if let Some(path) = self.opened_metal_path_archive() {
            path.save()?;
        }
        self.errors.check()?;
        self.compiler.save()?;
        #[cfg(any(target_os="linux",target_os="windows"))]
        if let Some(path) = self.path_libraries.opened_cache() {
            path.save()?;
        }
        Ok(())
    }
    /// Install a fixed subtree and render settings; omitted options use the scene defaults.
    /// Paths in the scene resolve relative to `base`, the scene file's directory.
    pub fn install_with_options(
        &self,
        scene: Scene,
        base: &Path,
        mut options: InstallOptions,
    ) -> Result<InstalledScene> {
        // Direct installs have no shot plan. Use the authored clip budget for
        // small jobs so dropping the renderer does not wait for specializations
        // that cannot pay back their compile cost. Keep retained banks adaptive.
        let render = options.render.as_ref().unwrap_or(&scene.render);
        if options.previous_resources.is_none()
            && matches!(options.variants, pipelines::VariantCompile::Background)
            && render.settings.integrator.is_path()
            && shot::clip_frame_count(render).is_ok_and(|frames|
                shot::small_path_clip(render.resolution, frames, render.settings.samples))
        {
            options.variants = pipelines::VariantCompile::Fallback;
        }
        self.install_with_options_boxed(scene, base, options).map(|installed| *installed)
    }

    pub(crate) fn install_with_options_boxed(
        &self,
        scene: Scene,
        base: &Path,
        options: InstallOptions,
    ) -> Result<Box<InstalledScene>> {
        // Direct library installs also coalesce repeated notices across views.
        let _warnings = warnings::Collector::current().is_none()
            .then(|| warnings::Collector::default().enter());
        let origins = scene.origins.clone();
        let program_files = scene.programs.iter().filter_map(|(name, program)|
            program.file.as_ref().map(|file| (name.clone(), file.clone()))).collect::<Vec<_>>();
        self.install_with_options_inner(scene, base, options)
            .map_err(|error| {
                if let Some(refusal) = failure::cause::<failure::RasterRefused>(&error) {
                    let mut reasons = refusal.0.clone();
                    for (_, objects) in &mut reasons {
                        for object in objects {
                            let label = anyhow::Error::msg(std::mem::take(object));
                            *object = format!("{:#}", vork_scene::v2::diagnostics::authored_error(&origins, label));
                        }
                    }
                    return failure::scene(anyhow::Error::new(failure::RasterRefused(reasons)));
                }
                let kind = failure::kind(&error);
                let text = format!("{error:#}").replace('\\', "/");
                // File-backed compiler diagnostics name their file, not the scene table key.
                let programs = program_files.iter().filter(|(_, file)| {
                    let file = file.replace('\\', "/");
                    [format!("{file}:"), format!("{file}("), format!("read {file}")]
                        .iter().any(|label| text.contains(label))
                }).map(|(name, _)| format!("program {name}")).collect::<Vec<_>>();
                let error = if programs.is_empty() { error } else { error.context(programs.join("; ")) };
                let error = vork_scene::v2::diagnostics::authored_error(&origins, error);
                // Installing reads, validates, compiles and lowers the scene, so what it
                // refuses is the scene's unless a device cause or category says otherwise:
                // the device's recorded errors outrank the installation's own result, and
                // the GPU work inside it categorises what the device hands back.
                // A rewritten diagnostic keeps the category its original had.
                failure::scene(match kind {
                    Some(kind) if kind != failure::FailureKind::Scene && failure::kind(&error).is_none() => error.context(kind),
                    _ => error,
                })
            })
    }
    fn install_with_options_inner(&self, scene: Scene, base: &Path, options: InstallOptions) -> Result<Box<InstalledScene>> {
        let _program_cache = programs::install_cache::begin_if_none();
        options.initial_time.numeric().context("initial scene time must be finite")?;
        self.errors.check()?;
        let start = Instant::now();
        let mut timing = timing::InstallStages::new(start, "admit simulation storage");
        compute::admit_tiled_volume_seeds(self, &scene)?;
        timing.begin("admit recorded solvers");
        let mut options = options;
        // The scene as installed, however it was built or edited. The words
        // admission checked are the words installation uploads. Reuse the
        // admission result from `decode_scene_value` when the scene has not
        // been mutated and we are not capturing an identified export snapshot.
        let cached_admitted = if vork_inputs::ExportBytes::current().is_none() {
            let key = admission_base_key(base);
            scene
                .admitted_solvers()
                .and_then(|cached| cached.downcast_ref::<CachedAdmission>())
                .filter(|cached| cached.base == key)
                .map(|cached| cached.admitted.clone())
        } else {
            None
        };
        options.admitted = match cached_admitted {
            Some(admitted) => admitted,
            None => admit_solvers(&scene, base)?,
        };
        timing.begin("validate typed world");
        let mut scene = scene;
        scene.solver_ownership = options.admitted.ownership.clone();
        // What the simulation's buffers are written by is known now, with solver ownership.
        let mut scene = if options.simulation_outputs_only {
            install::simulation_outputs(scene, base, options.simulation_state_reads.as_ref())?
        } else { scene };
        if let Some(render) = options.render.take() {
            scene.render = render;
        }
        // Delivery drivers retain release admission, including test-support builds.
        #[cfg(any(test, feature = "test-support"))]
        let experimental_media = options.test_participating_media;
        #[cfg(not(any(test, feature = "test-support")))]
        let experimental_media = false;
        scene.validate()?;
        pack_surface_graphs(&mut scene)?;
        if scene.render.settings.integrator.is_path() && !self.check_only() {
            self.prepare_path_cache();
        }
        raster_admission::authored(&mut scene)?;
        if scene.render.settings.approximate_path_looks && !scene.render.settings.integrator.is_path()
            && scene.propagation.is_some() {
            // Validate the callback before substituting straight rays. Later motion
            // and capture passes must see the same transport as the beauty view.
            propagation::prepare(self, &scene, base)?;
            scene.propagation = None;
        }
        // A canvas in the world (a node with composition {space: "2d"}) is drawn by the 2D engine and seen
        // through its pictures; the world installs without its nodes.
        if scene.has_composition_parts() {
            for (image, root) in scene.canvas_pictures() {
                let resolution = scene.images[image].render.as_ref().expect("a picture renders").resolution;
                let picture = canvas_world::Picture::new(self, root, scene.composition_scene(root, resolution)?, base, &options.opened)
                    .with_context(|| format!("images.{image}: node {root:?}"))?;
                options.canvases.insert(image.to_string(), picture);
            }
            scene = scene.without_compositions()?.into_owned();
        }
        self.install_world_body(scene, base, options, start, timing, experimental_media)
    }
    // Keep the main world installation frame off the stack while recursive canvas
    // pictures above install their own nested worlds.
    #[inline(never)]
    fn install_world_body(
        &self,
        mut scene: Scene,
        base: &Path,
        options: InstallOptions,
        start: Instant,
        mut timing: timing::InstallStages,
        experimental_media: bool,
    ) -> Result<Box<InstalledScene>> {
        if !options.simulation_outputs_only { render_images::resolve_main_root(&mut scene); }
        let compiler_scope = vork_slang::CompilerBatch::default().enter();
        timing.begin("first stage discovery and normalize bindings");
        scene.delivery=!experimental_media;
        take_playback::prepare_counts(&mut scene);
        splats::prepare(self,&mut scene,base)?;
        if scene.delivery {
            let original=programs::mesh_stages(self,&scene,base)?;
            install::admit_stage_effects(&scene,base,&original)?;
            let clay_aovs = scene.render.settings.object_grey && !scene.render.aovs.is_empty()
                && original.values().any(|stages| stages.aov)
                && compositor::needs_material_aovs(self, &scene, base, &options)?;
            programs::normalize_launch_bindings(self,&mut scene,base,&original,clay_aovs)?;
        }
        timing.begin("resolve stages and transport facts");
        let (stages,transport_facts)=install::admit_delivery_effects(self,&scene,base,true)?;
        timing.begin("resolve transport, validate and fold inputs");
        let automatic_probes=rt::automatic_indirect_requested(&scene);
        rt::resolve_empty_receivers(&mut scene, &stages);
        rt::resolve_indirect(&mut scene,self.device.features())?;
        rt::resolve_reflections(&mut scene);
        rt::resolve_refraction(&mut scene, self.adapter_info.device_type, self.device.features());
        validate(&scene)?;
        // Approximate providers retain their existing visibility diagnostics.
        // Entirely unavailable effects were refused on resolved binding facts.
        lights::validate_visibility(&scene)?;
        // The media this open reads, once each: every clock plan compiled from here on and
        // the images installed share it, and it ends with the open.
        let opened = options.opened.clone();
        animation::fold_material_inputs(&mut scene, base, &opened)?;
        timing.begin("prepare camera, outputs and device requirements");
        let raster = !scene.render.settings.integrator.is_path();
        let outputs = compositor::output_plan(self, &scene, base, &options)?;
        let camera = camera_program::transport(self,&scene,base,&options.initial_time,&opened,&outputs.image_order,options.suppress_camera_cuts)?;
        let camera_controls = camera.uncalibrated;
        // The one raster admission decision for facts known only after stage and
        // camera analysis; document-visible features were refused above.
        let spectral = if raster {
            let mut unsupported = raster_admission::Unsupported::default();
            for (effect, object) in &transport_facts.raster_reasons {
                if scene.render.settings.approximate_path_looks {
                    raster_admission::warn_node(effect.feature(), object, effect.fallback());
                } else {
                    unsupported.add(effect.feature(), &object.label());
                }
            }
            unsupported.extend(camera.reasons);
            if scene.render.settings.integrator.probe_volume().is_some() && !transport_facts.computed_meshes.is_empty() {
                let feature = "computed geometry under retained indirect probes";
                if scene.render.settings.approximate_path_looks {
                    scene.render.settings.integrator.raster_mut().expect("raster view").probes = None;
                    for node in &transport_facts.computed_meshes {
                        raster_admission::warn_node(feature, node, "drawn without indirect probes");
                    }
                } else {
                    for node in &transport_facts.computed_meshes { unsupported.add(feature, &node.label()); }
                }
            }
            for material in camera_program::spectral_materials(self,&scene,base,&stages,&transport_facts.bound_materials)? {
                if scene.render.settings.approximate_path_looks {
                    for node in transport_facts.material_nodes.get(&material).into_iter().flatten() {
                        raster_admission::warn_node("wavelength-dependent materials", node, &format!("material `{material}` drawn in RGB"));
                    }
                } else { unsupported.add("wavelength-dependent materials", format!("material `{material}`")); }
            }
            unsupported.refuse()?;
            Some(false)
        } else { None };
        ensure!(!options.raster_only || !scene.render.settings.integrator.is_path(),
            "interactive session requires raster transport; use a projective camera and remove path-only effects, or render this scene offline");
        if scene.render.settings.integrator.denoiser().is_some() {
            if let Err(error) = denoise::ensure_runtime(self) {
                denoise::warn_unavailable(&error);
                scene.render.settings.disable_denoiser();
            }
        }
        // Before any ray-query shader compiles, including the prewarm thread below.
        rt::require(self, &scene)?;
        // A scene in the working directory has an empty parent path.
        let base = if base.as_os_str().is_empty() {
            Path::new(".")
        } else {
            base
        };
        let mut effects = EffectPlan::for_scene(&scene);
        #[cfg(test)]
        {
            effects.force_standalone_controls = options.test_standalone_controls;
        }
        effects.implicit |= camera_controls;
        // Program variants own their validated compiler path; do not create an
        // unused built-in registry for those shots (including filtered roots).
        let background = scene.compositor().is_empty()
            && (options.gpu_color || options.readback.color || options.readback.color16 || options.readback.float.color)
            && pipelines::prewarm_builtin(&scene, effects)?;
        let samples = options.raster_samples(&scene.render);
        // Deferred variant workers wait until every foreground pipeline below exists.
        let installed: Result<Box<InstalledScene>> = std::thread::scope(|scope| {
            // Start base-registry initialization and required lazy effects while
            // install builds AgX, environment resources and the flattened scene.
            let compiler = background.then(|| {
                scope.spawn(|| {
                    self.cached_pipelines(samples)
                        .ensure_effects(self, effects)
                })
            });
            let installed = InstalledScene::new(
                compiler_scope,
                self,
                scene,
                base,
                outputs,
                effects,
                background,
                automatic_probes,
                &stages,
                spectral,
                &transport_facts,
                &options,
                &opened,
                &mut timing,
            );
            timing.begin("join effect compiler and install views");
            let wait = Instant::now();
            let compiled = compiler
                .map_or(Ok(Ok(())), |compiler| compiler.join())
                .map_err(|panic| failure::panicked("effect pipeline compiler", panic));
            let mut installed = installed?;
            compiled??;
            let _retained_shadows = installed.retain_shadows()?;
            installed.graph.views = views::ViewTable::new(&installed, self)?;
            if let Some(root) = installed.render.root.as_deref() {
                installed.main_subset = Some(render_images::subset(&installed, Some(root))?);
            }
            installed.pipeline_ms += wait.elapsed().as_secs_f64() * 1000.;
            Ok(installed)
        });
        let mut installed = installed?;
        let end = Instant::now();
        installed.install_time = end - start;
        installed.install_stages_ms = timing.finish(end);
        self.errors.check()?;
        if !options.defer_sealed_glass {
            installed.warn_sealed_glass(&options.initial_time);
        }
        Ok(installed)
    }
    /// Exercise retained participating-media transport in internal GPU fixtures.
    #[doc(hidden)]
    #[cfg(any(test, feature = "test-support"))]
    pub fn install_media_for_test(&self, scene: Scene, base: &Path) -> Result<InstalledScene> {
        self.install_media_with_depth_for_test(scene, base, 64)
    }
    #[doc(hidden)]
    #[cfg(any(test, feature = "test-support"))]
    pub fn install_media_with_depth_for_test(&self, scene: Scene, base: &Path, volume_depth: u32) -> Result<InstalledScene> {
        self.install_with_options(scene, base, InstallOptions {
            test_participating_media: true, test_volume_bounces: volume_depth, ..Default::default()
        })
    }
    /// Isolate direct medium connections for single-scattering analytic oracles.
    /// Production media retains complete-camera multiple scattering.
    #[doc(hidden)]
    #[cfg(any(test, feature = "test-support"))]
    pub fn install_single_scatter_media_for_test(&self, scene: Scene, base: &Path) -> Result<InstalledScene> {
        self.install_with_options(scene, base, InstallOptions {
            test_participating_media: true, test_volume_bounces: 0, ..Default::default()
        })
    }
    /// Decision D finite-carrier experiment; never enables delivery admission.
    #[doc(hidden)]
    #[cfg(any(test, feature = "test-support"))]
    pub fn install_convex_media_for_test(&self, scene: Scene, base: &Path) -> Result<InstalledScene> {
        self.install_with_options(scene, base, InstallOptions {
            test_participating_media: true, test_volume_bounces: 64,
            test_convex_media: true, test_convex_work_limit: Some(131072), ..Default::default()
        })
    }
    pub fn install(&self, scene: Scene, base: &Path) -> Result<InstalledScene> {
        self.install_with_options(scene, base, InstallOptions::default())
    }
}
/// Scene validation plus the checks for options this renderer does not implement yet.
pub fn validate(scene: &Scene) -> Result<()> {
    scene.validate()?;
    validate_renderer_support(scene)
}

fn validate_revision(scene: &Scene) -> Result<()> {
    scene.validate_for_session_open()?;
    validate_renderer_support(scene)
}

// Only the installed world is normalized. The document keeps its graph for
// edits, diagnostics and profile selection on later pictures.
fn pack_surface_graphs(scene: &mut Scene) -> Result<()> {
    let mut records = Vec::new();
    for (name, material) in &scene.materials {
        if let Some(graph) = &material.graph
            && let Some(inputs) = graph.openpbr_inputs(&format!("materials.{name}.graph"), &scene.images)
                .map_err(anyhow::Error::msg)?
        {
            records.push((name.clone(), inputs));
        }
    }
    for (name, inputs) in records {
        let material = scene.materials.get_mut(&name).unwrap();
        material.program = "std/openpbr".into();
        material.inputs = inputs;
        material.graph = None;
    }
    Ok(())
}

fn validate_renderer_support(scene: &Scene) -> Result<()> {
    if scene.has_composition_parts() {
        validate_renderer_support(scene.without_compositions()?.as_ref())?;
        for part in scene.composition_parts() {
            let child = scene.composition_scene(&part.name, scene.render.resolution)?;
            validate_renderer_support(&child).with_context(|| format!("node {:?}", part.name))?;
        }
        return Ok(());
    }
    buffers::validate_attributes(scene)?;
    attributes::names(scene)?;
    // One environment, without light links (not implemented yet).
    environment_node::Settings::from_scene(scene)?;
    // std/openpbr inputs this renderer applies, and their images; then material tracks,
    // which write std/openpbr record parameters only.
    let animated = materials::animated_inputs(scene)?;
    for (name, material) in &scene.materials {
        if material.implementation() == vork_scene::v2::MaterialImplementation::OpenPbr {
            let animated = animated.get(name).cloned().unwrap_or_default();
            materials::openpbr_values(scene, Some(name), &animated, |_| Ok(0))?;
        }
    }
    for target in scene.track_targets()?.into_iter().flatten() {
        if let vork_scene::TrackTarget::Material { material, input } = &target {
            if scene.materials[material].implementation() == vork_scene::v2::MaterialImplementation::OpenPbr {
                materials::track_targets((material, input), &[], &[])?;
            }
        }
    }
    Ok(())
}
/// Load and validate a scene file; its directory is the install base.
fn load_scene_document(path: &Path) -> Result<Scene> {
    load_scene_document_with_erosion(path, None)
}

fn load_scene_document_with_erosion(path: &Path, erosion: Option<&terrain_erosion::ErosionDevice<'_>>) -> Result<Scene> {
    let bytes = if path == Path::new("-") {
        let mut bytes = Vec::new();
        std::io::Read::read_to_end(&mut std::io::stdin(), &mut bytes)?;
        bytes
    } else if let Some(files) = vork_inputs::ExportBytes::current() {
        return decode_scene_document_with_erosion(&files.parsed_document(path)?, path, erosion);
    } else { std::fs::read(path)? };
    decode_scene_document_with_erosion(&bytes, path, erosion)
}
/// The ordinary expansion/parser path, also used for in-memory session documents.
fn decode_scene_document(bytes: &[u8], path: &Path) -> Result<Scene> {
    decode_scene_document_with_erosion(bytes, path, None)
}

fn decode_scene_document_with_erosion(bytes: &[u8], path: &Path, erosion: Option<&terrain_erosion::ErosionDevice<'_>>) -> Result<Scene> {
    decode_scene_value(bytes, path, || vork_scene::v2::diagnostics::read_document(bytes), erosion)
}

/// Expand from a fresh value on each attempt. A session already owns the authored value.
fn decode_scene_value(bytes: &[u8], path: &Path, read: impl Fn() -> Result<serde_json::Value>, erosion: Option<&terrain_erosion::ErosionDevice<'_>>) -> Result<Scene> {
    let mut scene = parse_scene_value(bytes, path, read, erosion)?;
    let base = path.parent().unwrap_or(Path::new("."));
    // Refuse a solver that differs from its record at load. An identified
    // picture export admits it after capturing its buffer words.
    let cached = if vork_inputs::ExportBytes::current().is_none() {
        let admitted = admit_solvers(&scene, base)?;
        scene.solver_ownership = admitted.ownership.clone();
        Some(Arc::new(CachedAdmission { base: admission_base_key(base), admitted }))
    } else {
        None
    };
    programs::validate_fixed_triangle_materials(&scene, base)
        .map_err(|error| failure::scene(scene.authored_error(error)))?;
    compositor::resolve_media_reads(&mut scene, base).map_err(|error| scene.authored_error(error))?;
    if let Some(cached) = cached {
        scene.set_admitted_solvers(cached);
    }
    Ok(scene)
}

struct CachedAdmission {
    base: PathBuf,
    admitted: programs::solvers::Admitted,
}

fn admission_base_key(base: &Path) -> PathBuf {
    std::fs::canonicalize(base).unwrap_or_else(|_| base.to_owned())
}

/// Validate a simulation builder's rewritten graph with the scene loader's
/// expansion, parser, and the simulation library's own post-build check.
/// A builder can run before the author adds a camera.
pub fn validate_sim_builder(builder: &str, response: &serde_json::Value, base: &Path) -> Result<()> {
    validate_sim_builder_staged(builder, response, &std::collections::BTreeMap::new(), base)
}

/// Validate a simulation builder's staged reply whose typed row buffers are
/// supplied directly as packed GPU words instead of inline JSON arrays.
pub fn validate_sim_builder_staged(
    builder: &str,
    response: &serde_json::Value,
    staged_words: &std::collections::BTreeMap<String, Arc<Vec<u32>>>,
    base: &Path,
) -> Result<()> {
    if !vork_std::sim::has_post_build_validation(builder) {
        return Ok(());
    }
    let mut scene = parse_scene_value(b"", &base.join("scene.json"), || Ok(response["scene"].clone()), None)?;
    if !staged_words.is_empty() {
        scene.generated_buffer_words.extend(
            staged_words.iter().map(|(k, v)| (k.clone(), v.clone())),
        );
    }
    scene.validate_content(false).map_err(|error| scene.authored_error(error))?;
    vork_std::sim::post_build_validate(
        builder,
        &scene,
        response,
        &|missing, t0| {
            let cpu = crate::ask::evaluation::CpuScene::new(
                Arc::new(scene.clone()),
                base,
                Default::default(),
                None,
            )?;
            let pose = cpu.sample(&vork_time::Request::from(t0))?;
            missing
                .iter()
                .map(|&node| Ok((node.to_owned(), pose.worlds[cpu.node(node)?])))
                .collect()
        },
        &mut |warning| {
            crate::warnings::scoped_diagnostic(warning.code, warning.payload, warning.message);
        },
    )?;
    Ok(())
}

fn parse_scene_value(bytes: &[u8], path: &Path, read: impl Fn() -> Result<serde_json::Value>, erosion: Option<&terrain_erosion::ErosionDevice<'_>>) -> Result<Scene> {
    let base = path.parent().unwrap_or(Path::new("."));
    let expansion = std::cell::RefCell::new(modelling::Expansion::default());
    let mode = if vork_inputs::ExportBytes::current().is_some() {
        GeometryExpansion::IdentifiedExport
    } else {
        GeometryExpansion::Load
    };
    let expanded = || -> Result<serde_json::Value> {
        let mut document = read()?;
        vork_scene::v2::experimental::admit(&document, Some(path))?;
        expansion.replace(expand_geometry(&mut document, base, mode, erosion)?);
        Ok(document)
    };
    // The expanded document is read into the scene and gone; a decode error makes it again to explain itself.
    let mut scene = expanded().and_then(|document| {
        let deferred = std::mem::take(&mut expansion.borrow_mut().deferred);
        let deferred = deferred.into_iter().map(|(name, definition)| (name, Arc::new(definition))).collect();
        Scene::parse_loaded(document, deferred, bytes, Some(path), expanded)
    }).map_err(failure::scene)?;
    let modelling::Expansion { files, columns, deferred: _ } = expansion.into_inner();
    scene.expansion_files = files;
    scene.generated_buffer_words = columns;
    Ok(scene)
}

/// The one solver admission: every recorded solver's expansion equals its
/// regeneration, and nothing else writes it. Loading runs it to refuse early;
/// installation runs it on the scene it installs and uploads the words it
/// returns.
fn admit_solvers(scene: &Scene, base: &Path) -> Result<programs::solvers::Admitted> {
    programs::solvers::admit(scene, base).map_err(|error| failure::scene(scene.authored_error(error)))
}

/// Publish a CLI bevel directly from its admitted mesh, including cache hits.
pub fn publish_bevel_fragment(
    document: &mut serde_json::Value, base: &Path, key: &str,
    sidecar: Option<(&str, usize)>,
    mut write: impl FnMut(&[u8], Option<(&str, &[u8])>) -> Result<()>,
) -> Result<()> {
    let erosion = terrain_erosion::ErosionDevice::new(None, DeviceNeeds::default(), Default::default());
    modelling::expand_for(document, base,
        |document, base, _| expand_leaf_geometry(document, base, vork_std::Expansion::Complete, Some(&erosion)),
        subdivision::host_budget, disk_cache::Store::host,
        modelling::Output::Fragment(key, &mut |mesh, budget| modelling::publication::fragment(key, mesh, budget, sidecar, &mut write)),
    )?;
    Ok(())
}

/// Explicit expansion publishes all geometry as ordinary JSON.
pub fn expand_standard_geometry(document: &mut serde_json::Value, base: &Path) -> Result<std::collections::BTreeMap<PathBuf, vork_scene::v2::ExpansionFile>> {
    let erosion = terrain_erosion::ErosionDevice::new(None, DeviceNeeds::default(), Default::default());
    Ok(expand_geometry(document, base, GeometryExpansion::Complete, Some(&erosion))?.files)
}

#[derive(Clone, Copy)]
enum GeometryExpansion {
    Complete,
    IdentifiedExport,
    Load,
}

fn expand_geometry(document: &mut serde_json::Value, base: &Path, mode: GeometryExpansion, erosion: Option<&terrain_erosion::ErosionDevice<'_>>) -> Result<modelling::Expansion> {
    let erode = |bake: &mut vork_std::terrain::Bake, grid: &vork_std::terrain::Grid,
                 storm: &vork_scene::libraries::terrain::Erode, beds: Option<&vork_std::terrain::Bedding>| {
        terrain_erosion::erode_cached(erosion, bake, grid, storm, beds)
    };
    modelling::expand_for(document, base, |document, base, operands| {
        let mode = match mode {
            GeometryExpansion::Complete | GeometryExpansion::IdentifiedExport => vork_std::Expansion::Complete,
            GeometryExpansion::Load => vork_std::Expansion::Load { operands, erosion: &erode },
        };
        expand_leaf_geometry(document, base, mode, erosion)
    }, subdivision::host_budget, disk_cache::Store::host, match mode {
        GeometryExpansion::Load | GeometryExpansion::IdentifiedExport => modelling::Output::Load,
        GeometryExpansion::Complete => modelling::Output::Json,
    })
}

fn expand_leaf_geometry(document: &mut serde_json::Value, base: &Path, mode: vork_std::Expansion<'_>, erosion: Option<&terrain_erosion::ErosionDevice<'_>>) -> Result<modelling::Expansion> {
    use vork_scene::v2::ExpansionFile;
    let sources = std::cell::RefCell::new(std::collections::BTreeMap::<PathBuf, ExpansionFile>::new());
    let cache = std::cell::OnceCell::new();
    let vork_std::Packed { columns, deferred } = vork_std::expand_geometry_with(document, base, mode, &|owner, options, function, argument| {
        let mut key = blake3::Hasher::new();
        // Conservatively bind every builder source and the target/build options.
        key.update(env!("VORK_BUILD_ID").as_bytes());
        key.update(&(function.len() as u64).to_le_bytes());
        key.update(function.as_bytes());
        key.update(argument.as_bytes());
        if function == "geo/terrain" {
            return terrain_erosion::bake_cached(erosion, argument, cache.get_or_init(disk_cache::Store::host), key);
        }
        let key = key.finalize();
        // Expanded-buffer scenes and file-dependent native builders never open the store.
        let path = || cache.get_or_init(disk_cache::Store::host).path("std-geometry", 1, key);
        vork_std::evaluate_observed(function, argument, &|path, bytes| {
            let digest = blake3::hash(bytes);
            let mut sources = sources.borrow_mut();
            let authored = options.get("font").and_then(|font| font.as_str());
            let source = ExpansionFile {
                digest: *digest.as_bytes(),
                owner: owner.into(),
                authored: authored.map_or_else(|| path.to_string_lossy().into_owned(), str::to_owned),
            };
            if let Some(old) = sources.insert(path.to_owned(), source) {
                check_expansion_digest(&old, digest)?;
            }
            Ok(())
        },
            || String::from_utf8(disk_cache::read(&path())?).ok(),
            |result| { let _ = disk_cache::write(&path(), result.as_bytes()); })
    })?;
    Ok(modelling::Expansion { files: sources.into_inner(), columns, deferred })
}

#[cfg(test)]
thread_local! {
    /// Deferred geometry entries this thread built.
    pub(crate) static DEFERRED_BUILDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Terrain a load deferred, built as that load would have built it had a node
/// drawn it. Apply it to every view of the scene that must hold it.
pub(crate) struct DeferredGeometry {
    geometry: Vec<(String, vork_scene::v2::Geometry)>,
    buffers: Vec<(String, vork_scene::v2::Buffer)>,
    words: vork_std::PackedColumns,
}

impl DeferredGeometry {
    /// Build the deferred entries `only` names, or every one: for callers that
    /// read or rewrite geometry after loading (a shot's edit, an answer that
    /// reads it). None when that selects nothing.
    pub(crate) fn build(scene: &Scene, only: Option<&std::collections::BTreeSet<String>>, erosion: Option<&terrain_erosion::ErosionDevice<'_>>) -> Result<Option<Self>> {
        let selected = scene.deferred_geometry.iter().filter(|(name, _)| only.is_none_or(|only| only.contains(*name))).collect::<Vec<_>>();
        if selected.is_empty() {
            return Ok(None);
        }
        let erode = |bake: &mut vork_std::terrain::Bake, grid: &vork_std::terrain::Grid,
                     storm: &vork_scene::libraries::terrain::Erode, beds: Option<&vork_std::terrain::Bedding>| {
            terrain_erosion::erode_cached(erosion, bake, grid, storm, beds)
        };
        let reserved = scene.buffers.keys().filter(|name| !scene.generated_buffer_words.contains_key(*name)).cloned().collect();
        let mut built = Self { geometry: Vec::new(), buffers: Vec::new(), words: Default::default() };
        for (name, definition) in selected {
            #[cfg(test)]
            DEFERRED_BUILDS.with(|count| count.set(count.get() + 1));
            (|| -> Result<()> {
                let packed = vork_std::pack_terrain((**definition).clone(), &reserved, &erode)?;
                built.geometry.push((name.clone(), serde_json::from_value(packed.geometry)?));
                for (buffer, descriptor) in packed.buffers {
                    built.buffers.push((buffer, serde_json::from_value(descriptor)?));
                }
                built.words.extend(packed.words);
                Ok(())
            })().with_context(|| format!("geometry {name:?}")).map_err(|error| scene.authored_error(error))?;
        }
        Ok(Some(built))
    }

    pub(crate) fn apply(&self, scene: &mut Scene) {
        let fields = scene.fields_mut();
        for (name, buffer) in &self.buffers {
            fields.buffers.entry(name.clone()).or_insert_with(|| buffer.clone());
        }
        for (name, words) in &self.words {
            fields.generated_buffer_words.entry(name.clone()).or_insert_with(|| words.clone());
        }
        for (name, geometry) in &self.geometry {
            fields.deferred_geometry.remove(name);
            fields.geometry.insert(name.clone(), geometry.clone());
        }
    }

    /// Add what `apply` added to `scene` to buffers already decoded from it:
    /// only the built columns are decoded and only the built geometry checked.
    pub(crate) fn decode_into(&self, scene: &Scene, decoded: &mut buffers::SceneBuffers, base: &Path) -> Result<()> {
        for (name, _) in &self.buffers {
            if !decoded.data.contains_key(name) {
                decoded.data.insert(name.clone(), buffers::AttributeData::decode_for_scene(scene, name, base)?);
            }
        }
        for (name, geometry) in &self.geometry {
            buffers::validate_geometry_buffers(scene, name, geometry, &decoded.data)?;
        }
        Ok(())
    }
}
fn check_expansion_digest(source: &vork_scene::v2::ExpansionFile, found: blake3::Hash) -> Result<()> {
    let expected = blake3::Hash::from_bytes(source.digest);
    anyhow::ensure!(expected == found,
        "{}, file {:?}: expected BLAKE3 digest {expected}, found {found} (file changed during expansion). Retry the command.",
        source.owner, source.authored);
    Ok(())
}
/// A repository scene with its authored render settings: `X.json` plus, when
/// present, the sibling profile `X.profile.json` (the repo's convention for its
/// own scenes, used by tests and harnesses; users pick profiles at render time).
#[doc(hidden)]
pub fn load_authored(path: &Path) -> Result<Scene> {
    load_authored_inner(path).map_err(failure::scene)
}
fn load_authored_inner(path: &Path) -> Result<Scene> {
    let mut scene = load_scene_document(path).with_context(|| format!("load scene {}", path.display()))?;
    let sibling = path.with_file_name(format!("{}.profile.json", path.file_stem().unwrap_or_default().to_string_lossy()));
    if sibling.exists() {
        let profile = vork_scene::Profile::load(&sibling.to_string_lossy())?;
        scene.apply_settings(profile.resolve(&Default::default())?)
            .with_context(|| format!("load scene {} with profile {}", path.display(), profile.name))?;
    }
    #[cfg(any(test, feature = "test-support"))]
    {
        let forced = sibling.with_extension("test-settings.json");
        if forced.exists() {
            let overrides = serde_json::from_slice(&std::fs::read(forced)?)?;
            scene.render.settings = vork_scene::test_settings(&scene.render.settings, &overrides)?;
        }
    }
    validate(&scene).with_context(|| format!("load scene {}", path.display()))?;
    Ok(scene)
}
/// Author-side decoding for renderer fixtures; internal test settings stay outside public scene JSON.
#[doc(hidden)]
#[cfg(any(test, feature = "test-support"))]
pub fn test_scene(mut document: serde_json::Value, base: &Path) -> Result<Scene> {
    let settings = document.get_mut("render").and_then(serde_json::Value::as_object_mut)
        .and_then(|render| render.remove("settings"));
    vork_std::expand_scene(&mut document, base)?;
    let mut scene = Scene::from_json(&serde_json::to_vec(&document)?)?;
    if let Some(settings) = settings { scene.render.settings = serde_json::from_value(settings)?; }
    Ok(scene)
}
/// Load a renderer test fixture with explicit internal provider controls.
/// Production profiles and CLI overrides never accept these controls.
#[cfg(any(test, feature = "test-support"))]
pub fn load_test_fixture(path: &Path, techniques: &str) -> Result<Scene> {
    (|| {
        let mut scene = load_scene_document(path)?;
        scene.apply_settings(serde_json::from_str(techniques)?)?;
        validate(&scene).with_context(|| format!("load test fixture {}", path.display()))?;
        Ok(scene)
    })().map_err(failure::scene)
}
#[cfg(test)]
pub(crate) fn load_with_settings(path: &Path, settings: vork_scene::Settings, edit: Option<shot::SceneEdit>) -> Result<Scene> {
    load_with_settings_in(path, settings, edit, &Default::default())
}
#[cfg(test)]
/// Load content and resolved settings, apply the optional rewrite, then validate renderer support.
fn load_with_settings_in(path: &Path, settings: vork_scene::Settings, edit: Option<shot::SceneEdit>, opened: &footage::Opened) -> Result<Scene> {
    let mut scene = load_scene_document(path).with_context(|| format!("load scene {}", path.display()))?;
    scene.render.settings = settings;
    admit_scene(Arc::new(scene), path, edit, InputIdentity::Reuse, opened, validate).map(|(scene, _)| Arc::unwrap_or_clone(scene))
}

fn admit_scene(mut scene: Arc<Scene>, path: &Path, edit: Option<impl FnOnce(&mut Scene) -> Result<()>>,
    identity: InputIdentity, opened: &footage::Opened, check: fn(&Scene) -> Result<()>) -> Result<(Arc<Scene>, Option<std::collections::BTreeSet<PathBuf>>)> {
    let base = path.parent().unwrap_or(Path::new("."));
    let admit = |scene: &mut Arc<Scene>, check: fn(&Scene) -> Result<()>| -> Result<InputSources> {
        if identity == InputIdentity::Export {
            let inspected = inspect_sources(scene, base, identity, opened);
            if let Ok(sources) = &inspected {
                anyhow::ensure!(sources.complete && sources.painted_sequences.is_empty(), "incomplete export closure");
                let bytes = opened.files.export.as_ref().context("missing export snapshot")?;
                capture_export_inputs(scene, base, bytes, &sources.paths)
                    .context("cannot establish export identity").map_err(failure::scene)?;
                let ownership = admit_solvers(scene, base)?.ownership;
                Arc::make_mut(scene).solver_ownership = ownership;
            }
            validate_inspected_sources(scene, base, check(scene), || inspected)
        } else {
            validate_sources(scene, base, identity, opened, check)
        }
    };
    let mut files = admit(&mut scene, check)
        .with_context(|| format!("load scene {}", path.display()))?.into_identity();
    if let Some(edit) = edit {
        // An edit can draw or read any geometry, so it sees all of it.
        if let Some(deferred) = DeferredGeometry::build(&scene, None, None).map_err(failure::scene)? {
            deferred.apply(Arc::make_mut(&mut scene));
        }
        edit(Arc::make_mut(&mut scene)).with_context(|| format!("edit scene {}", path.display())).map_err(failure::scene)?;
        compositor::resolve_media_reads(Arc::make_mut(&mut scene), base).map_err(|error| scene.authored_error(error))?;
        files = admit(&mut scene, validate)?.into_identity();
    }
    Ok((scene, files))
}

/// Capture the file-backed views that the admitted export will replay.
fn capture_export_inputs(scene: &mut Arc<Scene>, base: &Path, inputs: &vork_inputs::ExportBytes, assets: &std::collections::BTreeSet<PathBuf>) -> Result<()> {
    shot::export_identity::pin_shared_sound(scene, base, inputs)?;

    use std::collections::BTreeMap;
    use vork_scene::v2::{ExportFile, ExportSnapshot, diagnostics};

    let (paths, mut errors) = buffer_files(scene, base);
    let mut files = BTreeMap::new();
    let mut columns = BTreeMap::new();
    for (path, names) in paths {
        // A capture expansion made (and keeps) serves admission; any other
        // file is streamed once and released after it is identified.
        let capture = match inputs.captured::<vdb::Snapshot>(&path) {
            Ok(Some(capture)) => Ok(capture),
            Ok(None) => inputs.stream(&path, |reader, size| read_buffer_file(scene, &path, &names, reader, size)).map(Arc::new),
            Err(error) => Err(error.into()),
        };
        let capture = match capture {
            Ok(capture) => capture,
            Err(error) => {
                errors.push(error.context(diagnostics::buffer_file_problem(scene, &names, &path)));
                continue;
            }
        };
        let (snapshot, digest) = (&capture.value, *capture.digest.as_bytes());
        let mut grids = BTreeMap::new();
        for name in names {
            let buffer = &scene.buffers[name];
            let result = if buffer.grid.is_some() {
                vdb::Grid::capture(buffer, &path, snapshot, &mut grids)
            } else if scene.generated_buffer_words.contains_key(name) {
                Ok(())
            } else {
                snapshot.numeric_words(buffer, &path).map(|words| { columns.insert(name.to_owned(), Arc::new(words)); })
            };
            if let Err(error) = result {
                let reference = diagnostics::scene_buffer_reference(scene, name);
                errors.push(error.context(format!("{reference}: capture from {}", path.display())));
            }
        }
        let whole_asset = inputs.uses_whole_asset(&path);
        files.insert(path, ExportFile { digest, whole_asset, grids });
    }
    for path in assets {
        let key = std::path::absolute(path)?;
        if files.contains_key(&key) { continue; }
        let capture = || -> Result<_> {
            let digest = *inputs.digest(path)?.as_bytes();
            Ok(ExportFile { digest, whole_asset: true, grids: Default::default() })
        };
        match capture() {
            Ok(file) => { files.insert(key, file); }
            Err(error) => errors.push(error.context(format!("capture input {}", path.display()))),
        }
    }
    diagnostics::joined(errors)?;

    let scene = Arc::make_mut(scene);
    scene.export_snapshot = Some(Arc::new(ExportSnapshot { inputs: inputs.clone(), files, numeric: columns }));
    Ok(())
}

/// The scene's buffers by the absolute path of their file, and the buffers
/// whose file cannot be named.
fn buffer_files<'a>(scene: &'a Scene, base: &Path) -> (std::collections::BTreeMap<PathBuf, Vec<&'a str>>, Vec<anyhow::Error>) {
    #[cfg(test)]
    BUFFER_FILE_GROUPINGS.with(|count| count.set(count.get() + 1));
    let mut paths = std::collections::BTreeMap::<_, Vec<_>>::new();
    let mut errors = Vec::new();
    for (name, buffer) in &scene.buffers {
        let Some(file) = &buffer.file else {
            if buffer.grid.is_some() {
                errors.push(buffers::buffer_source_error(scene, name, base, anyhow::anyhow!("grid file required")));
            }
            continue;
        };
        match std::path::absolute(base.join(file)) {
            Ok(path) => paths.entry(path).or_default().push(name.as_str()),
            Err(error) => errors.push(buffers::buffer_source_error(scene, name, base, error.into())),
        }
    }
    (paths, errors)
}

#[cfg(test)]
thread_local! {
    static BUFFER_FILE_GROUPINGS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Every view the scene takes from one stream of a buffer file during an
/// identified export; the stream's owner hashes the file.
fn read_buffer_file(scene: &Scene, path: &Path, names: &[&str], reader: &mut dyn std::io::Read, size: u64) -> Result<vdb::Snapshot> {
    let has_grid = names.iter().any(|name| scene.buffers[*name].grid.is_some());
    let numeric = names.iter().filter(|name| !scene.generated_buffer_words.contains_key(**name))
        .map(|name| &scene.buffers[*name]);
    vdb::Snapshot::read(path, reader, size, has_grid, numeric)
}

#[cfg(test)]
fn validate_inputs(scene: &Scene, base: &Path) -> Result<Option<std::collections::BTreeSet<PathBuf>>> {
    Ok(validate_sources(scene, base, InputIdentity::Reuse, &Default::default(), validate)?.into_identity())
}

fn validate_sources(scene: &Scene, base: &Path, identity: InputIdentity, opened: &footage::Opened, check: fn(&Scene) -> Result<()>) -> Result<InputSources> {
    validate_inspected_sources(scene, base, check(scene), || inspect_sources(scene, base, identity, opened))
}

fn validate_inspected_sources(scene: &Scene, base: &Path, checked: Result<()>,
    inspect: impl FnOnce() -> Result<InputSources>) -> Result<InputSources> {
    let mut errors = Vec::new();
    let mut files = None;
    for result in [checked, inspect().map(|paths| files = Some(paths))] {
        if let Err(error) = result { errors.push(scene.authored_error(error)); }
    }
    if errors.is_empty() {
        let result = (|| -> Result<()> {
            if !programs::needs_fog_admission(scene, base).map_err(|error| scene.authored_error(error))? {
                return Ok(());
            }
            let stages = programs::source_mesh_stages(&disk_cache::Store::host(), scene, base)
                .map_err(|error| scene.authored_error(error))?;
            install::admit_stage_effects(scene, base, &stages)
        })();
        if let Err(error) = result { errors.push(error); }
    }
    vork_scene::v2::diagnostics::joined(errors).map_err(failure::scene)?;
    Ok(files.expect("source inspection succeeded"))
}

/// File-backed sources must be readable regular files, not directories that
/// File::open happens to accept on Unix.
fn source_file(path: impl AsRef<Path>) -> std::io::Result<std::fs::File> {
    let path = path.as_ref();
    if vork_inputs::ExportBytes::current().is_some() {
        return Err(std::io::Error::other(format!("live file reader reached during export: {}", path.display())));
    }
    open_regular_file(path)
}

fn open_regular_file(path: &Path) -> std::io::Result<std::fs::File> {
    vork_inputs::open_regular_file(path)
}

/// Replace an existing open/read context when the file was absent. Keep
/// other diagnostics and the underlying I/O failure intact.
fn source_error(error: anyhow::Error, missing: impl FnOnce() -> String,
                other: impl FnOnce(anyhow::Error) -> anyhow::Error) -> anyhow::Error {
    if error.downcast_ref::<std::io::Error>().is_some_and(|io| io.kind() == std::io::ErrorKind::NotFound) {
        // A numbered pattern and the actual frame are distinct references.
        if error.is::<footage::SequenceFrame>() {
            error.context(missing())
        } else {
            anyhow::Error::new(error.downcast::<std::io::Error>().expect("missing I/O cause")).context(missing())
        }
    } else {
        other(error)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum InputIdentity {
    Reuse,
    Export,
}

#[cfg(test)]
fn validate_files(scene: &Scene, base: &Path) -> Result<Option<std::collections::BTreeSet<PathBuf>>> {
    inspect_files(scene, base, InputIdentity::Reuse, &Default::default())
}

/// Source admission uses the CPU validators before any native pipeline or upload.
/// Independent sources are all visited even when another source cannot be opened.
/// Install reuse may fall back when its input set is incomplete. Chunk export
/// requires a complete set so the first range can refuse unprovable inputs.
#[cfg(test)]
fn inspect_files(scene: &Scene, base: &Path, identity: InputIdentity, opened: &footage::Opened) -> Result<Option<std::collections::BTreeSet<PathBuf>>> {
    Ok(inspect_sources(scene, base, identity, opened)?.into_identity())
}

struct InputSources {
    painted_sequences: std::collections::BTreeSet<PathBuf>,
    paths: std::collections::BTreeSet<PathBuf>,
    optional_stills: std::collections::BTreeSet<PathBuf>,
    complete: bool,
}
impl InputSources {
    fn into_identity(self) -> Option<std::collections::BTreeSet<PathBuf>> {
        (self.complete && self.painted_sequences.is_empty()).then_some(self.paths)
    }
}

fn inspect_sources(scene: &Scene, base: &Path, identity: InputIdentity, opened: &footage::Opened) -> Result<InputSources> {
    inspect_sources_with(scene, base, identity, opened, |path| source_file(path))
}

fn inspect_sources_with(scene: &Scene, base: &Path, identity: InputIdentity, opened: &footage::Opened,
    mut open_container: impl FnMut(&Path) -> std::io::Result<std::fs::File>) -> Result<InputSources> {
    use vork_scene::v2::diagnostics::{file_reference, member};

    let base = if base.as_os_str().is_empty() {Path::new(".")} else {base};
    let mut errors = Vec::new();
    let mut files: std::collections::BTreeSet<_> = scene.expansion_files.keys().cloned().collect();
    let mut optional_stills = std::collections::BTreeSet::new();
    // Standalone canvas graph and view stages use the same observed program
    // compiler as worlds. Installed canvas worlds contribute their compiler receipts on retention and draw.
    let compiler_tracked = identity == InputIdentity::Reuse && (scene.is_canvas() || !scene.has_composition_parts())
        && programs::session_inputs::current().is_some();
    let for_export = identity == InputIdentity::Export;
    if for_export {
        if scene.simulation.is_some() && (scene.is_canvas() || scene.has_composition_parts()) {
            errors.push(anyhow::anyhow!("cannot establish export identity: simulation replay inputs of composed worlds are not captured"));
        }
        let geometry = scene.geometry.iter().filter_map(|(name, g)|
            Some(("geometry", name.as_str(), g.take.as_ref()?, &g.generation, &g.output)));
        let instances = scene.instance_takes().filter_map(|(name, inst)|
            Some(("node", name, inst.take.as_ref()?, &inst.generation, &inst.output)));
        for (kind, name, file, generation, output) in geometry.chain(instances) {
            let path = base.join(file);
            let capture = (|| -> Result<()> {
                anyhow::ensure!(!path.is_dir(), "interchange take payloads are not captured; supply a published .vtake archive");
                let archive = opened.take(&path)?;
                anyhow::ensure!(Some(archive.generation()) == generation.as_deref(), "take generation mismatch");
                archive.held_time(output.as_deref().context("missing take output")?,
                    &vork_time::exact::Germ::point(vork_time::Time::ZERO.exact()))?;
                files.insert(path);
                Ok(())
            })();
            if let Err(error) = capture {
                errors.push(error.context(format!("cannot capture {kind} {name:?} take {file:?}")));
            }
        }
    }
    let mut complete = (for_export || scene.programs.is_empty() || compiler_tracked)
        && (for_export || scene.simulation.is_none() || (compiler_tracked && !scene.has_composition_parts() && !scene.is_canvas()));
    fn audio_files<'a>(nodes: &'a [vork_scene::v2::Node], audio: &mut std::collections::BTreeMap<&'a str, &'a str>) {
        for node in nodes {
            if let Some(file) = node.audio.as_ref().and_then(|audio| audio.file.as_deref()) {
                audio.entry(file).or_insert(&node.name);
            }
            audio_files(&node.children, audio);
        }
    }
    let mut audio = std::collections::BTreeMap::new();
    if !for_export { audio_files(&scene.nodes, &mut audio); }
    for (file, node) in audio {
        let path = base.join(file);
        files.insert(path.clone());
        if let Err(error) = opened.audio(&path) {
            errors.push(source_error(error,
                || format!("{}: restore the file or correct its path", file_reference(&format!("node {node:?}.audio.file"), file, &path)),
                |error| error.context(format!("audio {file}: restore the file or correct its path"))));
        }
    }
    // A file that does not open is one problem, naming everything that reads it;
    // a file that opens is checked against each numeric buffer's own range.
    let mut buffer_files = std::collections::BTreeMap::<_, Vec<&str>>::new();
    for (name, buffer) in &scene.buffers {
        if let Some(file) = &buffer.file {
            let path = base.join(file);
            // Path equality ignores redundant dots. A trailing slash or "/."
            // still requires a directory in the actual file lookup.
            let directory = matches!(file.rsplit(std::path::is_separator).next(), Some("" | "."));
            let resolved = std::path::absolute(&path).unwrap_or(path);
            buffer_files.entry((resolved, directory)).or_default().push(name);
        }
    }
    for names in buffer_files.into_values() {
        let path = base.join(scene.buffers[names[0]].file.as_ref().unwrap());
        // Capture checks every exported range against the handle it streams.
        if for_export { continue; }
        files.insert(path.clone());
        let file_size = match source_file(&path).and_then(|file| Ok(file.metadata()?.len())) {
            Ok(size) => size,
            Err(error) => {
                errors.push(anyhow::Error::new(error)
                    .context(vork_scene::v2::diagnostics::buffer_file_problem(scene, &names, &path)));
                continue;
            }
        };
        for name in names {
            let buffer = &scene.buffers[name];
            if buffer.grid.is_some() { continue; }
            if let Err(error) = buffer.file_length(file_size) {
                errors.push(buffers::buffer_source_error(scene, name, base, error)
                    .context("restore the buffer file or correct its offset/count"));
            }
        }
    }
    let mut paths = std::collections::BTreeMap::new();
    for (i, layer) in scene.animation.iter().enumerate() {
        if let Some(file) = layer.clip.as_ref().and_then(|clip| clip.file.as_deref()) {
            paths.entry(file).or_insert_with(|| format!("animation[{i}].clip.file"));
        }
    }
    // Every composition's local view reads sources: the scene's own and each node's.
    let mut views = vec![scene.view()];
    fn composition_views(nodes: &[vork_scene::v2::Node], views: &mut Vec<vork_scene::v2::NameOr<vork_scene::v2::Material>>) {
        for node in nodes {
            if let Some(composition) = &node.composition { views.push(composition.local_view()); }
            composition_views(&node.children, views);
        }
    }
    composition_views(&scene.nodes, &mut views);
    // Every composition's compositor reads sources too: the scene's own here, each node's in `sources`, and
    // each rendered image's in the loop below.
    let mut pending: Vec<&str> = scene.compositor().iter().map(|entry|entry.material().as_str()).collect();
    let mut images = std::collections::BTreeSet::new();
    fn sources<'a>(nodes: &'a [vork_scene::v2::Node], paths: &mut std::collections::BTreeMap<&'a str, String>, light_images: &mut std::collections::BTreeSet<&'a str>, images: &mut std::collections::BTreeSet<&'a str>, materials: &mut Vec<&'a str>, parent_mask: u32, parent_dynamic: bool, animated: &mut impl FnMut(&str) -> Result<bool>) -> Result<()> {
        use vork_scene::v2::NodeKind;
        for node in nodes {
            let mask = parent_mask & lights::object_visibility_mask(&node.visibility);
            let dynamic = parent_dynamic || node.has_clock() || node.target.is_some() || animated(&node.name)?;
            for layer in &node.animation {
                if let Some(file) = layer.clip.as_ref().and_then(|clip| clip.file.as_deref()) {
                    paths.entry(file).or_insert_with(|| format!("node {:?}.animation.clip.file", node.name));
                }
            }
            if let Some(composition) = &node.composition {
                materials.extend(composition.compositor.iter().map(|entry| entry.material().as_str()));
            }
            match &node.kind {
                NodeKind::Asset {file,materials:bindings,nodes} => {
                    paths.entry(file).or_insert_with(|| format!("asset node {:?}.file", node.name));
                    materials.extend(vork_scene::AssetNodeOverrides::material_names(bindings, nodes).map(String::as_str));
                }
                NodeKind::Mesh {materials:bindings,..} => materials.extend(bindings.iter().map(String::as_str)),
                NodeKind::Camera {material:Some(material),..} => materials.push(material),
                NodeKind::Light {image,face_image,material,medium,..} => {
                    light_images.extend(image.iter().map(String::as_str));
                    // Even hidden assets can belong to a dynamic plan. Seal an
                    // existing file for export without requiring it for a disabled light.
                    images.extend(face_image.iter().map(String::as_str));
                    if dynamic || mask & (constants::RAY_DIFFUSE | constants::RAY_SPECULAR) != 0 { light_images.extend(face_image.iter().map(String::as_str)); }
                    materials.extend(material.iter().chain(medium).map(String::as_str));
                }
                _ => {}
            }
            sources(&node.children, paths, light_images, images, materials, mask, dynamic, animated)?;
        }
        Ok(())
    }
    let mut light_images = std::collections::BTreeSet::new();
    let mut bound_tracks = None;
    sources(&scene.nodes, &mut paths, &mut light_images, &mut images, &mut pending, constants::RAY_VISIBILITY_ALL, false, &mut |name| {
        let tracks = match &bound_tracks {
            Some(tracks) => tracks,
            None => bound_tracks.insert(scene.resolved_tracks()?.into_iter().filter_map(|(_,target)| match target {
                vork_scene::v2::TrackTarget::Node {node, ..} => Some(node),
                _ => None,
            }).collect::<std::collections::BTreeSet<_>>()),
        };
        Ok(tracks.contains(name))
    })?;
    let required_light_files: std::collections::BTreeSet<_> = light_images.iter()
        .filter_map(|name| scene.images.get(*name)?.file.as_ref()).map(|file| base.join(file)).collect();
    images.extend(light_images);
    let mut inline_views = Vec::new();
    for view in &views {
        match view {
            vork_scene::v2::NameOr::Name(name) => pending.push(name),
            vork_scene::v2::NameOr::Inline(material) => inline_views.push(material),
        }
    }
    let view_materials = views.iter().filter_map(|view| match view {
        vork_scene::v2::NameOr::Name(name) => scene.materials.get(name),
        vork_scene::v2::NameOr::Inline(material) => Some(material),
    });
    let mut display_images = std::collections::BTreeSet::new();
    for (input, value) in view_materials.flat_map(|material| &material.inputs) {
        let vork_scene::v2::Input::Texture(binding) = value else {continue};
        let Some(image) = scene.images.get(&binding.image) else {continue};
        let result = (|| -> Result<()> {
            let file = image.file.as_ref().context("display programs read file images; export the rendered image to a file and bind that file")?;
            let path = base.join(file);
            let result = if footage::is_media(&path) && !footage::is_sequence(&path) {
                opened.revision(&path).map(|_| ())
            } else { opened.files.source(&path).open_regular().map(|_| ()).map_err(anyhow::Error::from) };
            result.map_err(|error| source_error(error,
                || {
                    let resolved = std::path::absolute(&path).unwrap_or_else(|_| path.clone());
                    let field = format!("{}.file", member("images", &binding.image));
                    let resolution = if resolved == Path::new(file) { String::new() }
                        else { format!(" (resolved to {resolved:?})") };
                    format!("{field}: restore display image {}{resolution} or correct its path", file.escape_debug())
                },
                |error| error.context(format!("restore display image {file} or correct its path"))))?;
            files.insert(path);
            Ok(())
        })();
        if let Err(error) = result {
            // A view and a material can share a file. Its missing-file
            // diagnostic has already named the source and the view input.
            if error.downcast_ref::<std::io::Error>().is_some_and(|io| io.kind() == std::io::ErrorKind::NotFound) {
                if !display_images.insert(binding.image.as_str()) { continue; }
            }
            errors.push(error.context(format!("composition.view: input {input}")));
        }
    }
    let mut programs: std::collections::BTreeSet<_> = scene.programs.iter()
        .filter(|(_, program)|program.is_compute()).map(|(name,_)|name.as_str()).collect();
    programs.extend(scene.propagation.iter().map(|p|p.program.as_str()));
    let mut materials = std::collections::BTreeSet::new();
    let mut visited_images = std::collections::BTreeSet::new();
    for material in &inline_views {
        programs.insert(material.program.as_str());
        images.extend(material.image_names().map(String::as_str));
    }
    loop {
        while let Some(name) = pending.pop() {
            if !materials.insert(name) {continue;}
            let Some(material) = scene.materials.get(name) else {continue};
            programs.insert(material.program.as_str());
            images.extend(material.image_names().map(String::as_str));
        }
        for &name in &images {
            if !visited_images.insert(name) {continue;}
            if let Some(image) = scene.images.get(name).filter(|image|image.render.is_some()) {
                pending.extend(image.compositor().iter().map(|entry|entry.material().as_str()));
            }
        }
        if pending.is_empty() {break;}
    }
    for name in programs {
        if let Some(file) = scene.programs.get(name).and_then(|program|program.file.as_ref()) {
            let path = base.join(file);
            // Export hashes the root together with Slang's captured imports.
            if !for_export { files.insert(path.clone()); }
            if !vork_slang::RevisionFiles::contains_source(&path) && let Err(error) = opened.files.source(&path).open_regular() {
                errors.push(source_error(error.into(),
                    || format!("{}: restore the source file or correct its path", file_reference(&format!("{}.file", member("programs", name)), file, &path)),
                    |error| error.context(format!("program {name} ({file}): restore the source file or correct its path"))));
            }
        }
    }
    for material in materials.into_iter().filter_map(|name|scene.materials.get(name)).chain(inline_views.iter().copied()) {
        for library in vork_scene::libraries::LIBRARIES {
            for &vork_scene::libraries::ProgramData { program, input, image, .. } in library.images {
                if material.program != program || material.inputs.contains_key(input) {continue;}
                if let vork_scene::libraries::ProgramImage::File(relative) = image {
                    let result = (|| -> Result<()> {
                        let executable = std::env::current_exe()?.canonicalize()?;
                        let path = display_program::library_file(&executable, relative, &scene.library_files)?;
                        opened.files.source(scene.library_files.get(&path).unwrap_or(&path)).open_regular().with_context(|| format!("library image {}", path.display()))?;
                        files.insert(path);
                        Ok(())
                    })();
                    if let Err(error) = result {
                        errors.push(error.context(format!("{program}.{input}: reinstall the complete vork archive with its libraries directory")));
                    }
                }
            }
        }
    }
    for name in images {
        if display_images.contains(name) { continue; }
        let Some(image) = scene.images.get(name).filter(|image| image.file.is_some() || image.render.is_some()) else {continue};
        let source = texture_source::TextureSource::scene(name, image);
        let path = match source {
            texture_source::TextureSource::File(file) => base.join(file),
            texture_source::TextureSource::Media {file, ..} => {
                complete &= identity == InputIdentity::Export;
                base.join(file)
            }
            // A rendered image is drawn from this document at the frame's time: its definition is in the scene
            // the export identity digests, and the files it reads are this walk's (its world's sources and image
            // graph) and its canvas's paints, read below. Session reuse does not prove it unchanged.
            texture_source::TextureSource::Render(_) => {
                complete &= for_export;
                continue;
            }
            // A picture of a canvas this document no longer holds: the canvas's inputs are not here to read.
            texture_source::TextureSource::Canvas(_) => {
                if for_export {
                    errors.push(anyhow::anyhow!("cannot establish export identity for rendered image {name:?}: its canvas is not in this document"));
                }
                complete = false;
                continue;
            }
        };
        let result = (|| -> Result<()> {
            if footage::is_sequence(&path) {
                files.extend(opened.sequence_files(&path)?);
            } else {
                files.insert(path.clone());
                if footage::is_media(&path) {
                    opened.revision(&path)?;
                    return Ok(());
                }
                let allows_missing = !required_light_files.contains(&path) && !path.extension().is_some_and(|e| e.eq_ignore_ascii_case("ies"));
                if allows_missing { optional_stills.insert(path.clone()); }
                match opened.files.source(&path).open_regular() {
                    Ok(_) => {}
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound && allows_missing => {}
                    Err(error) => return Err(error.into()),
                }
            }
            Ok(())
        })();
        if let Err(error) = result {
            errors.push(source_error(error,
                || format!("{}: restore valid image/media frames or correct the path",
                    file_reference(&format!("{}.file", member("images", name)), image.file.as_deref().expect("file source"), &path)),
                |error| error.context(format!("image {name} ({}): restore valid image/media frames or correct the path", path.display()))));
        }
    }
    // A published glTF container rewrites its external URIs to verified copies.
    // A missing sidecar still takes the ordinary live import path.
    let mut container_dependencies = Vec::new();
    for (file, field) in paths {
        let path = base.join(file);
        files.insert(path.clone());
        let result = if splats::is_file(&path) {
            splats::inspect_in(&path, &opened.files).map(|_| Default::default())
        } else {
            import::asset_dependencies(&path, import::ImageUse::Render, &opened.files, &mut open_container)
        };
        match result {
            Ok(dependencies) => {
                files.extend(dependencies.required.iter().cloned());
                files.extend(dependencies.optional_images.iter().cloned());
                optional_stills.extend(dependencies.optional_images);
                container_dependencies.extend(dependencies.required);
            }
            Err(error) => {
                let fix = "restore a valid asset and its referenced files";
                if import::usd::is_file(&path)
                    || vork_scene::v2::diagnostics::primary(&error).downcast_ref::<gltf::Error>().is_some_and(|error|
                    matches!(error, gltf::Error::Io(io) if io.kind() == std::io::ErrorKind::NotFound)) {
                    errors.push(error.context(format!("{}: {fix}", file_reference(&field, file, &path))));
                } else {
                    errors.push(source_error(error,
                        || format!("{}: {fix}", file_reference(&field, file, &path)),
                        |error| error.context(format!("asset {file}: {fix}"))));
                }
            }
        }
    }
    // A 2D canvas reads its fonts and painted images itself (canvas::Document reports their errors); they are
    // part of what a session must see unchanged before it reuses the document. A canvas in a world is a
    // document of its own, which the 2D engine draws from its part of this one: its pictures read what that
    // part reads.
    let mut inputs = InputSources { paths: files, optional_stills, complete, painted_sequences: Default::default() };
    let mut canvases = Vec::new();
    if scene.is_canvas() {
        canvases.push((None, Ok(std::borrow::Cow::Borrowed(scene))));
    } else if for_export {
        let mut roots = std::collections::BTreeSet::new();
        for (image, root) in scene.canvas_pictures() {
            if !roots.insert(root) { continue; }
            let resolution = scene.images[image].render.as_ref().expect("a picture renders").resolution;
            canvases.push((Some(image), scene.composition_scene(root, resolution).map(std::borrow::Cow::Owned)));
        }
    }
    for (image, canvas) in canvases {
        if let Err(error) = canvas.and_then(|canvas| canvas::sources(&canvas, base, &mut inputs, opened)) {
            if for_export {
                let error = match image {
                    Some(image) => error.context(format!("cannot establish export identity for rendered image {image:?}")),
                    None => error.context("cannot establish export identity"),
                };
                errors.push(error);
            }
            inputs.complete = false;
        }
    }
    if for_export {
        for pattern in std::mem::take(&mut inputs.painted_sequences) {
            match opened.sequence_files(&pattern) {
                Ok(frames) => inputs.paths.extend(frames),
                Err(error) => errors.push(error.context(format!("cannot establish export identity for image sequence {}", pattern.display()))),
            }
        }
    }
    if for_export {
        // Capture non-buffer roles before reducing a shared backing to ranges.
        if let Some(snapshot) = &opened.files.export {
            for path in &inputs.paths {
                if let Err(error) = snapshot.admit_asset(path, false) {
                    errors.push(anyhow::Error::new(error).context(format!("cannot establish export identity for {}", path.display())));
                }
            }
        }
        inputs.paths.extend(scene.buffers.values().filter_map(|buffer| buffer.file.as_ref()).map(|file| base.join(file)));
    }
    vork_scene::v2::diagnostics::joined(errors).map_err(failure::scene)?;
    for path in container_dependencies.into_iter().chain(required_light_files) { inputs.optional_stills.remove(&path); }
    Ok(inputs)
}
pub fn load(path: &Path) -> Result<Scene> {
    let scene = load_scene_document(path).with_context(|| format!("load scene {}", path.display()))?;
    validate(&scene).with_context(|| format!("load scene {}", path.display())).map_err(failure::scene)?;
    Ok(scene)
}
fn init(d: &wgpu::Device, label: &str, contents: &[u8], usage: wgpu::BufferUsages) -> wgpu::Buffer {
    gpu_memory::buffer_init(d, label, contents, usage)
}

fn extent(w: u32, h: u32) -> wgpu::Extent3d {
    wgpu::Extent3d {
        width: w,
        height: h,
        depth_or_array_layers: 1,
    }
}
fn entry(binding: u32, resource: wgpu::BindingResource<'_>) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry { binding, resource }
}
fn color_attachment<'a>(
    view: &'a wgpu::TextureView,
    clear: wgpu::Color,
) -> wgpu::RenderPassColorAttachment<'a> {
    wgpu::RenderPassColorAttachment {
        view,
        depth_slice: None,
        resolve_target: None,
        ops: wgpu::Operations {
            load: wgpu::LoadOp::Clear(clear),
            store: wgpu::StoreOp::Store,
        },
    }
}
fn texture(
    d: &wgpu::Device,
    label: &str,
    w: u32,
    h: u32,
    samples: u32,
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
) -> wgpu::Texture {
    crate::gpu_memory::texture(&d, &wgpu::TextureDescriptor {
        label: Some(label),
        size: extent(w, h),
        mip_level_count: 1,
        sample_count: samples,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
    })
}
fn timestamps(q: &wgpu::QuerySet, index: u32) -> wgpu::RenderPassTimestampWrites<'_> {
    wgpu::RenderPassTimestampWrites {
        query_set: q,
        beginning_of_pass_write_index: Some(index),
        end_of_pass_write_index: Some(index + 1),
    }
}
fn depth_attachment(
    view: &wgpu::TextureView,
    read_only: bool,
    clear: bool,
) -> wgpu::RenderPassDepthStencilAttachment<'_> {
    wgpu::RenderPassDepthStencilAttachment {
        view,
        depth_ops: if read_only {
            None
        } else {
            Some(wgpu::Operations {
                load: if clear {
                    wgpu::LoadOp::Clear(1.)
                } else {
                    wgpu::LoadOp::Load
                },
                store: wgpu::StoreOp::Store,
            })
        },
        stencil_ops: None,
    }
}

#[cfg(all(test, vork_private_tests))]
include!("lib_device_startup_tests_private.rs");

#[cfg(test)]
mod tests {
    use vork_scene::v2;

    /// The loader behind render, check and session documents says the nesting limit in scene terms.
    #[test]
    fn the_scene_loader_states_the_nesting_limit() {
        // Each node is two levels (its object and its children array) under the scene object and the nodes array.
        let chain = |nodes: usize| {
            let mut text = String::from(r#"{"version":2,"composition":{"space":"2d"},"nodes":["#);
            for depth in 0..nodes { text.push_str(&format!(r#"{{"name":"n{depth}","children":["#)); }
            for _ in 0..nodes { text.push_str("]}"); }
            text.push_str("]}");
            text.into_bytes()
        };
        let limit = vork_scene::MAX_JSON_DEPTH;
        let error = format!("{:#}", super::decode_scene_document(&chain(limit / 2), std::path::Path::new("deep.json")).err().unwrap());
        assert!(error.contains(&format!("nests arrays and objects more than {limit} deep")) && error.contains("flatten the hierarchy"), "{error}");
        // Any other reader error keeps its own words.
        let error = format!("{:#}", super::decode_scene_document(b"{\"version\":", std::path::Path::new("cut.json")).err().unwrap());
        assert!(!error.contains("nests arrays"), "{error}");
    }

    use super::*;

    #[test]
    fn missing_rectangle_face_files_are_reported_together() -> Result<()> {
        let scene = v2::from_test_value(serde_json::json!({"version":2,"nodes":[
            {"type":"camera","name":"camera"},
            {"type":"light","shape":"rectangle","face_image":{"file":"missing-softbox-A.png"}},
            {"type":"light","shape":"rectangle","face_image":{"file":"missing-softbox-B.png"}}
        ]}))?;
        let error = inspect_files(&scene, Path::new("."), InputIdentity::Export, &Default::default())
            .expect_err("both face images are required");
        let message = format!("{error:#}");
        assert!(message.contains("missing-softbox-A.png") && message.contains("missing-softbox-B.png"), "{message}");
        Ok(())
    }

    #[test]
    fn export_identity_of_a_rendered_image_is_its_worlds_inputs() -> Result<()> {
        let mut authored = serde_json::json!({
            "version":2, "composition":{"space":"3d"},
            "images":{"capture":{"render":{"camera":"camera","resolution":[8,8]}}, "tile":{"file":"tile.png"}},
            "geometry":{"triangle":{"attributes":{"POSITION":{"type":"vec3","data":[[-1,-1,0],[1,-1,0],[0,1,0]]}}}},
            "materials":{"surface":{}, "backdrop":{"inputs":{"base_color":{"image":"tile"}}}},
            "nodes":[{"type":"camera","name":"camera","translation":[0,0,4]},
                     {"type":"mesh","geometry":"triangle","materials":["surface"]},
                     {"type":"mesh","geometry":"triangle","materials":["backdrop"],"translation":[0,0,-1]}]
        });
        let inspect = |value| inspect_files(&v2::from_test_value(value)?, Path::new("."),
            InputIdentity::Export, &Default::default());
        let unused = inspect(authored.clone())?.expect("an unused capture leaves a complete source identity");
        authored["materials"]["surface"]["inputs"]["base_color"] = serde_json::json!({"image":"capture"});
        let used = inspect(authored)?.expect("a capture of this world reads this world's inputs");
        assert_eq!(used, unused);
        assert!(used.contains(Path::new("./tile.png")), "{used:?}");
        Ok(())
    }

    /// A chunk export pins and parses a take once without copying it to
    /// temporary storage however many references play it, survives atomic
    /// replacement of the authored path, and installation reads that same
    /// parsed index.
    #[test]
    fn export_identity_parses_a_shared_take_once() -> Result<()> {
        use vork_take::{Array, Scalar, Topology, Writer};
        let dir = tempfile::tempdir()?;
        let write_take = |path: &Path, generation: &str, x: f32| -> Result<()> {
            let mut writer = Writer::new(dir.path(), generation.into())?;
            let positions = [x, 0., 0.];
            writer.append("bricks", vork_time::Time::ZERO, Topology::Points,
                &[(Array { semantic: "POSITION".into(), scalar: Scalar::F32, components: 3, count: 1 },
                   bytemuck::cast_slice(&positions))])?;
            writer.publish(path)
        };
        let wall = dir.path().join("wall.vtake");
        write_take(&wall, "wall", 1.0)?;
        let mut scene = serde_json::json!({"version":2, "buffers":{"p":{"type":"vec3","data":[[0,0,0]]}},
            "geometry":{}, "nodes":[{"type":"camera","name":"camera","translation":[0,0,4]}]});
        for (name, file) in [("a", "wall.vtake"), ("b", "wall.vtake"), ("c", "./wall.vtake")] {
            scene["geometry"][name] = serde_json::json!({"topology":"points","attributes":{"POSITION":"p"},
                "take":file,"generation":"wall","output":"bricks"});
            scene["nodes"].as_array_mut().unwrap().push(serde_json::json!({"type":"mesh","name":name,"geometry":name}));
        }
        let scene: Scene = v2::from_test_value(scene)?;
        let mut opened = footage::Opened::default();
        opened.files.export = Some(vork_inputs::ExportBytes::default());
        let files = inspect_files(&scene, dir.path(), InputIdentity::Export, &opened)?
            .expect("a published take has a complete export identity");
        assert!(files.contains(&wall), "{files:?}");
        assert_eq!(opened.take_counts(), (1, 1));
        assert!(opened.has_take(&dir.path().join("./wall.vtake"))?);
        assert!(opened.held(&wall)?.is_none(), "export takes pin by open handle rather than MediaRevision temp copy");
        // Atomically replace wall.vtake after admission; installation still reads the pinned take.
        let replacement = dir.path().join("replacement.vtake");
        write_take(&replacement, "other", 2.0)?;
        std::fs::rename(&replacement, &wall)?;
        let installed = opened.pins();
        let reader = installed.take(&dir.path().join("./wall.vtake"))?;
        assert_eq!(reader.generation(), "wall");
        let snapshot = reader.read("bricks", &vork_time::exact::Germ::point(vork_time::Time::ZERO.exact()))?;
        assert_eq!(bytemuck::cast_slice::<u8, f32>(&snapshot.arrays[0].1), &[1.0, 0.0, 0.0]);
        assert_eq!(installed.take_counts(), (1, 1));
        opened.files.export.as_ref().unwrap().verify_pinned()?;
        Ok(())
    }

    /// A canvas seen on a 3D screen is read as its own document: its fonts are inputs of the export, even when
    /// its tracks key canvas-only fields the world's own tracks cannot.
    #[test]
    fn export_identity_of_a_canvas_picture_reads_its_fonts() -> Result<()> {
        let mut authored = serde_json::json!({
            "version":2,
            "nodes":[
                {"name":"ui","composition":{"space":"2d"},"children":[
                    {"type":"text","name":"label","content":"A","font":"face.ttf","font-size":24}]},
                {"type":"mesh","name":"panel","geometry":"triangle","materials":["screen"]},
                {"type":"camera","name":"cam","translation":[0,0,2]}],
            "geometry":{"triangle":{"attributes":{"POSITION":{"type":"vec3","data":[[-1,-1,0],[1,-1,0],[0,1,0]]},
                "TEXCOORD_0":{"type":"vec2","data":[[0,1],[1,1],[0.5,0]]}}}},
            "images":{"ui":{"render":{"root":"ui","resolution":[64,32]}}},
            "materials":{"screen":{"inputs":{"emission_color":{"image":"ui"},"emission_luminance":1}}},
            "animation":[{"tracks":[
                {"path":["nodes","label","content"],"keys":[[0,"A"],[0.5,"AB"]],"interpolation":"STEP"}]}]
        });
        let inspect = |value: &serde_json::Value| inspect_files(&v2::from_test_value(value.clone())?, Path::new("."),
            InputIdentity::Export, &Default::default());
        let files = inspect(&authored)?.expect("a canvas picture has a complete source identity");
        assert!(files.contains(Path::new("./face.ttf")), "{files:?}");
        authored["nodes"][0]["children"][0]["font"] = "other.ttf".into();
        let files = inspect(&authored)?.expect("a canvas picture has a complete source identity");
        assert!(files.contains(Path::new("./other.ttf")) && !files.contains(Path::new("./face.ttf")), "{files:?}");
        Ok(())
    }

    #[test]
    #[ignore = "requires GPU and pinned Slang"]
    fn response_audit_keeps_requested_scene_reflections_for_bound_lit() -> Result<()> {
        if std::env::var("VORK_NO_PROOFS").as_deref() != Ok("response") {
            let status = std::process::Command::new(std::env::current_exe()?)
                .args(["--exact", std::thread::current().name().unwrap(), "--ignored", "--nocapture"])
                .env("VORK_NO_PROOFS", "response").status()?;
            ensure!(status.success(), "response audit installation failed");
            return Ok(());
        }
        let mut scene: serde_json::Value = serde_json::from_str(include_str!("../tests/fixtures/lit-fog.json"))?;
        scene["nodes"].as_array_mut().unwrap().pop();
        scene["materials"].as_object_mut().unwrap().remove("mist");
        scene["programs"]["reflector"]["source"] = concat!(
            "struct Inputs {}; ",
            "Closure surface(ShadingContext c, Inputs i) { Closure m = {}; return m; } ",
            "Closure lit(ShadingContext c, Inputs i, Lighting light) { return unlit(light.color); }"
        ).into();
        vork_scene::v2::replace_integrator(&mut scene,
            serde_json::json!({"integrator":"raster","reflections":"ray","denoiser":null}));
        let r = Renderer::new()?;
        let installed = r.install(v2::from_test_value(scene)?, Path::new("."))?;
        let reflections = installed.render.settings.integrator.reflections();
        eprintln!("response-off raster reflections: {reflections:?}; requested: Ray");
        assert_eq!(reflections, Some(vork_scene::Reflections::Ray));
        assert!(installed.reflections.is_some(), "scene reflection transport must be installed");
        Ok(())
    }

    #[test]
    fn terrain_load_packs_drawn_columns_and_skips_unreferenced_terrain() -> Result<()> {
        use serde_json::json;
        let terrain = json!({"geo":"terrain", "spacing":1.25, "origin":[-0.75, 1.125],
            "height":[[0.1,1.2,0.3],[0.4,-0.5,0.7]], "height_mask":[0., 2.]});
        let mut authored = json!({"version":2, "geometry":{"drawn":terrain,"unused":terrain},
            "nodes":[{"type":"node","children":[{"type":"mesh","geometry":"drawn"},
                {"type":"mesh","geometry":terrain}]}]});
        let path = Path::new("terrain-load.json");
        let bytes = serde_json::value_to_vec(&authored)?;
        let loaded = decode_scene_document(&bytes, path)?;
        loaded.validate_content(false)?;
        assert!(!loaded.geometry.contains_key("unused") && loaded.deferred_geometry.contains_key("unused"));
        let v2::NodeKind::Mesh { geometry: inline, .. } = &loaded.nodes[0].children[1].kind else { panic!() };
        let packed = &loaded.geometry["drawn"];
        assert_eq!(loaded.geometry[inline].attributes, packed.attributes);

        expand_standard_geometry(&mut authored, Path::new("."))?;
        let explicit = Scene::parse_value_with_source(authored.clone(), &bytes, Some(path), || Ok(authored))?;
        assert!(explicit.geometry["unused"].attributes.contains_key("POSITION"));
        assert!(explicit.generated_buffer_words.is_empty());
        let original = &explicit.geometry["drawn"];
        let numeric = buffers::SceneBuffers::decode(&loaded, Path::new("."))?;
        for (semantic, packed_name) in &packed.attributes {
            let buffer = &numeric.data[packed_name];
            let expected = &explicit.buffers[&original.attributes[semantic]];
            let words = expected.inline_words(expected.data.as_ref().unwrap())?;
            assert!(std::sync::Arc::ptr_eq(&buffer.words.shared(), &loaded.generated_buffer_words[packed_name]));
            assert_eq!(buffer.words.len(), words.len());
            for (&actual, expected) in buffer.words.iter().zip(words) {
                assert!((f32::from_bits(actual) - f32::from_bits(expected)).abs() <= 1e-6, "{semantic}");
            }
        }
        let original = &explicit.buffers[original.indices.as_ref().unwrap()];
        let actual = &numeric.data[packed.indices.as_ref().unwrap()].words;
        assert_eq!(actual.len(), 12);
        assert_eq!(actual.as_slice(), original.inline_words(original.data.as_ref().unwrap())?);
        Ok(())
    }

    /// Two named terrains: one a node draws, one that nothing draws.
    fn drawn_and_unused_terrain() -> serde_json::Value {
        serde_json::json!({"version":2, "render":{"resolution":[16,12]},
            "geometry":{
                "drawn":{"geo":"terrain","spacing":1,"height":[[0,0.5],[0.5,1]]},
                "unused":{"geo":"terrain","spacing":0.5,"origin":[-1,-1],
                    "height":[[0,1,0],[1,2,1],[0,1,0]],"height_mask":[0,2]}},
            "nodes":[{"type":"camera","translation":[0,3,6]},{"type":"mesh","name":"ground","geometry":"drawn"}]})
    }

    /// The words of each column of a named geometry, by semantic.
    fn geometry_words(scene: &Scene, name: &str) -> Result<std::collections::BTreeMap<String, Vec<u32>>> {
        let numeric = buffers::SceneBuffers::decode(scene, Path::new("."))?;
        let geometry = scene.geometry.get(name).with_context(|| format!("no geometry {name:?}"))?;
        Ok(geometry.attributes.iter().map(|(semantic, buffer)| (semantic.clone(), buffer))
            .chain(geometry.indices.iter().map(|buffer| ("indices".to_owned(), buffer)))
            .map(|(semantic, buffer)| (semantic, numeric.data[buffer].words.to_vec())).collect())
    }

    /// The columns explicit expansion publishes for a named geometry.
    fn expanded_words(document: &serde_json::Value, name: &str) -> Result<std::collections::BTreeMap<String, Vec<u32>>> {
        let mut document = document.clone();
        expand_standard_geometry(&mut document, Path::new("."))?;
        geometry_words(&Scene::from_json(&serde_json::to_vec(&document)?)?, name)
    }

    /// Same columns, floats within 1e-6 (both builders write f32 from the same
    /// f64 arithmetic; only the JSON route rounds through decimal text).
    fn assert_same_columns(actual: &std::collections::BTreeMap<String, Vec<u32>>, expected: &std::collections::BTreeMap<String, Vec<u32>>) {
        assert_eq!(actual.keys().collect::<Vec<_>>(), expected.keys().collect::<Vec<_>>());
        for (semantic, words) in expected {
            assert_eq!(actual[semantic].len(), words.len(), "{semantic}");
            if semantic == "indices" {
                assert_eq!(&actual[semantic], words);
                continue;
            }
            for (&found, &wanted) in actual[semantic].iter().zip(words) {
                assert!((f32::from_bits(found) - f32::from_bits(wanted)).abs() <= 1e-6, "{semantic}");
            }
        }
        assert!(!expected["POSITION"].is_empty());
    }

    #[test]
    fn an_edit_that_draws_unused_terrain_sees_and_draws_its_mesh() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("scene.json");
        let document = drawn_and_unused_terrain();
        std::fs::write(&path, serde_json::to_vec(&document)?)?;
        let settings = vork_scene::Profile::load(vork_scene::DEFAULT_PROFILE)?.resolve(&Default::default())?;
        let edited = load_with_settings(&path, settings, Some(|scene: &mut Scene| {
            let v2::NodeKind::Mesh { geometry, .. } = &mut scene.nodes[1].kind else { anyhow::bail!("expected the mesh node") };
            *geometry = "unused".into();
            Ok(())
        }))?;
        assert_same_columns(&geometry_words(&edited, "unused")?, &expanded_words(&document, "unused")?);
        Ok(())
    }

    #[test]
    fn ask_reads_unused_terrain_as_explicit_expansion_publishes_it() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("scene.json");
        let document = drawn_and_unused_terrain();
        std::fs::write(&path, serde_json::to_vec(&document)?)?;
        let mut expanded = document.clone();
        expand_standard_geometry(&mut expanded, Path::new("."))?;
        let expected = &expanded["geometry"]["unused"]["attributes"];
        let answers = ask::run(&path, &serde_json::json!([{"field":"geometry.unused.attributes"}]), None)?;
        let attributes = answers[0].as_object().context("attributes answer")?;
        let names = |table: &serde_json::Map<String, serde_json::Value>| table.keys().cloned().collect::<std::collections::BTreeSet<_>>();
        assert_eq!(names(attributes), names(expected.as_object().unwrap()));
        let position = attributes["POSITION"].as_str().context("POSITION names a buffer")?;
        let rows = ask::run(&path, &serde_json::json!([{"field":format!("buffers.{position}.data")}]), None)?;
        let rows = rows[0].as_array().context("rows")?;
        let wanted = expected["POSITION"]["data"].as_array().unwrap();
        assert_eq!(rows.len(), wanted.len());
        for (row, wanted) in rows.iter().zip(wanted) {
            for axis in 0..3 {
                assert!((row[axis].as_f64().unwrap() - wanted[axis].as_f64().unwrap()).abs() <= 1e-6);
            }
        }
        Ok(())
    }

    #[test]
    fn answers_about_other_geometry_and_buffers_build_no_unused_terrain() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("scene.json");
        std::fs::write(&path, serde_json::to_vec(&drawn_and_unused_terrain())?)?;
        let builds = || DEFERRED_BUILDS.with(std::cell::Cell::get);
        let before = builds();
        let answers = ask::run(&path, &serde_json::json!([{"field":"geometry.drawn.attributes.POSITION"}]), None)?;
        let position = answers[0].as_str().context("POSITION names a buffer")?;
        let answers = ask::run(&path, &serde_json::json!([{"field":format!("buffers.{position}.data")}, {"buffer":position}]), None)?;
        assert_eq!(answers[0].as_array().context("rows")?.len(), 4);
        assert_eq!(answers[1], answers[0]);
        assert_eq!(builds() - before, 0, "answers about other geometry and admitted buffers build no unused terrain");
        // An answer that reads the unused terrain builds it.
        let answers = ask::run(&path, &serde_json::json!([{"field":"geometry.unused.attributes.POSITION"}]), None)?;
        assert!(answers[0].is_string(), "{}", answers[0]);
        assert_eq!(builds() - before, 1);
        Ok(())
    }

    #[test]
    fn a_loaded_terrain_scene_serializes_to_a_document_that_loads_the_same_meshes() -> Result<()> {
        let document = drawn_and_unused_terrain();
        let path = Path::new("terrain-serialize.json");
        let loaded = decode_scene_document(&serde_json::value_to_vec(&document)?, path)?;
        // Resolved settings serialize for in-memory round trips; they are not scene content.
        let mut written = serde_json::to_value(&loaded)?;
        written["render"].as_object_mut().context("render")?.remove("settings");
        let written = serde_json::value_to_vec(&written)?;
        let reloaded = decode_scene_document(&written, path).context("reload the serialized scene")?;
        reloaded.validate_content(false)?;
        assert_same_columns(&geometry_words(&reloaded, "drawn")?, &geometry_words(&loaded, "drawn")?);
        // Explicit expansion of the written document publishes both meshes.
        let written = serde_json::from_slice(&written)?;
        for name in ["drawn", "unused"] {
            assert_same_columns(&expanded_words(&written, name)?, &expanded_words(&document, name)?);
        }
        Ok(())
    }

    #[test]
    fn unused_terrain_under_an_inline_meshs_content_name_never_replaces_that_mesh() -> Result<()> {
        // The name loading gives this inline triangle, authored as an unused terrain's key.
        let triangle = serde_json::json!({"attributes":{"POSITION":{"type":"vec3","data":[[0,0,0],[1,0,0],[0,1,0]]}}});
        let mut document = serde_json::json!({"version":2, "render":{"resolution":[16,12]},
            "nodes":[{"type":"camera","translation":[0,0,4]},{"type":"mesh","name":"triangle","geometry":triangle}]});
        let alone = decode_scene_document(&serde_json::value_to_vec(&document)?, Path::new("inline.json"))?;
        let v2::NodeKind::Mesh { geometry: generated, .. } = &alone.nodes[1].kind else { panic!() };
        document["geometry"] = serde_json::json!({generated.clone(): {"geo":"terrain","spacing":1,"height":[[0,1,0],[1,3,1],[0,1,0]]}});
        let triangle = geometry_words(&alone, generated)?;
        let drawn = |scene: &Scene| -> Result<_> {
            let v2::NodeKind::Mesh { geometry, .. } = &scene.nodes[1].kind else { anyhow::bail!("expected the mesh node") };
            geometry_words(scene, geometry)
        };

        let dir = tempfile::tempdir()?;
        let path = dir.path().join("scene.json");
        std::fs::write(&path, serde_json::to_vec(&document)?)?;
        let loaded = decode_scene_document(&std::fs::read(&path)?, &path)?;
        assert!(loaded.deferred_geometry.contains_key(generated));
        assert_eq!(drawn(&loaded)?, triangle);
        // An edit sees every geometry, the deferred terrain built under its own key.
        let settings = vork_scene::Profile::load(vork_scene::DEFAULT_PROFILE)?.resolve(&Default::default())?;
        let edited = load_with_settings(&path, settings, Some(|_: &mut Scene| Ok(())))?;
        assert_eq!(drawn(&edited)?, triangle);
        assert_same_columns(&geometry_words(&edited, generated)?, &expanded_words(&document, generated)?);
        // The saved document loads back drawing the same triangle.
        let mut written = serde_json::to_value(&loaded)?;
        written["render"].as_object_mut().context("render")?.remove("settings");
        let reloaded = decode_scene_document(&serde_json::value_to_vec(&written)?, &path)?;
        assert_eq!(drawn(&reloaded)?, triangle);
        assert!(reloaded.deferred_geometry.contains_key(generated));
        Ok(())
    }

    #[test]
    fn loading_an_unchanged_wet_terrain_again_restores_its_whole_erosion() -> Result<()> {
        // A spacing no other run uses, so the first load misses the host cache.
        let unique = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_nanos();
        let spacing = 1. + (unique % 1_000_000) as f64 * 1e-9 + f64::from(std::process::id() % 1000) * 1e-3;
        // Rain makes the erosion incise rivers: 40 steps are three incision epochs.
        let document = serde_json::json!({"version":2,
            "geometry":{"ground":{"geo":"terrain","spacing":spacing,
                "height":[[0,2,4,2],[1,3,5,3],[0,2,4,2],[1,1,1,1]],"erode":{"steps":40,"rain":0.4}}},
            "nodes":[{"type":"camera","translation":[2,4,8]},{"type":"mesh","name":"ground","geometry":"ground"}]});
        let bytes = serde_json::value_to_vec(&document)?;
        let path = Path::new("eroded-terrain.json");
        let runs = || (terrain_erosion::EROSIONS.with(std::cell::Cell::get), vork_std::terrain::INCISIONS.with(std::cell::Cell::get));
        let before = runs();
        let first = decode_scene_document(&bytes, path)?;
        let after_first = runs();
        assert_eq!((after_first.0 - before.0, after_first.1 - before.1), (1, 3), "the first load erodes and incises");
        let second = decode_scene_document(&bytes, path)?;
        assert_eq!(runs(), after_first, "a warm load restores the erosion and incises nothing");
        assert_same_columns(&geometry_words(&second, "ground")?, &geometry_words(&first, "ground")?);
        Ok(())
    }

    #[test]
    fn invalid_unused_terrain_is_refused_with_complete_expansions_words() -> Result<()> {
        let mut document = drawn_and_unused_terrain();
        document["geometry"]["unused"]["spacing"] = (-1).into();
        let ordinary = decode_scene_document(&serde_json::value_to_vec(&document)?, Path::new("invalid-unused.json"))
            .err().context("ordinary admission accepted an invalid unused terrain")?;
        let complete = expand_standard_geometry(&mut document.clone(), Path::new("."))
            .err().context("complete expansion accepted an invalid terrain")?;
        let (ordinary, complete) = (format!("{ordinary:#}"), format!("{complete:#}"));
        assert!(complete.contains("geometry unused") && complete.contains("positive spacing"), "{complete}");
        assert!(ordinary.contains(&complete), "{ordinary}\n{complete}");
        Ok(())
    }

    #[test]
    fn ask_reads_a_generated_column_the_same_from_the_table_and_the_entry() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("scene.json");
        std::fs::write(&path, serde_json::to_vec(&drawn_and_unused_terrain())?)?;
        let position = ask::run(&path, &serde_json::json!([{"field":"geometry.drawn.attributes.POSITION"}]), None)?;
        let position = position[0].as_str().context("POSITION names a buffer")?;
        let field = |tail: &str| serde_json::json!({"field":format!("buffers.{position}{tail}")});
        let answers = ask::run(&path, &serde_json::json!([{"field":"buffers"}, field(".data"), field(".data.3"),
            field(".data.3.1"), field(".count"), field(".type")]), None)?;
        let entry = &answers[0][position];
        assert_eq!((&entry["data"], &entry["count"], &entry["type"]), (&answers[1], &answers[4], &answers[5]));
        assert_eq!(answers[1].as_array().map(Vec::len), Some(4));
        assert_eq!((&answers[1][3], &answers[1][3][1]), (&answers[2], &answers[3]));
        assert!(answers[4].is_null());
        Ok(())
    }

    #[test]
    fn terrain_load_keeps_modelling_operands_and_covers_their_column_content() -> Result<()> {
        let mut document = serde_json::json!({"version":2,
            "geometry":{"ground":{"geo":"terrain","spacing":1,"height":[[0,0],[0,0]]}},
            "nodes":[{"type":"mesh","name":"ground","geometry":"ground"}]});
        let base = Path::new(".");
        let path = Path::new("terrain-load-identity.json");
        let original = decode_scene_document(&serde_json::value_to_vec(&document)?, path)?;
        document["geometry"]["ground"]["height"][0][0] = 1.into();
        let changed = decode_scene_document(&serde_json::value_to_vec(&document)?, path)?;
        assert_ne!(original.geometry["ground"].attributes["POSITION"], changed.geometry["ground"].attributes["POSITION"]);

        // The terrain is only named by the modelling operation.
        document["nodes"][0]["geometry"] = "result".into();
        document["geometry"]["result"] = serde_json::json!({"geo":"bevel","width":0.1,"input":"ground"});
        let error = expand_geometry(&mut document, base, GeometryExpansion::Load, None).err()
            .context("open terrain must fail the bevel's closed-surface check")?;
        assert!(format!("{error:#}").contains("close the boundary"), "{error:#}");
        Ok(())
    }

    #[test]
    fn file_and_session_document_admission_match_expanded_bytes() -> Result<()> {
        let root = std::env::temp_dir().join(format!("vork-document-admission-{}", std::process::id()));
        std::fs::create_dir_all(&root)?;
        let path = root.join("scene.json");
        let authored = br#"{"version":2,"nodes":[{"type":"camera","name":"camera",
            "material":{"program":"std/camera","inputs":{"lens":35}}}]}"#;
        std::fs::write(&path, authored)?;
        let result = (|| -> Result<()> {
            let mut expanded = serde_json::from_slice(authored)?;
            vork_std::expand_scene(&mut expanded, &root)?;
            let old = Scene::parse_json_with_source(&serde_json::to_vec(&expanded)?, authored, Some(&path))?;
            // File loading and session document loading share this decoder.
            for scene in [load_scene_document(&path)?, decode_scene_document(authored, &path)?] {
                assert_eq!(serde_json::to_vec(&scene)?, serde_json::to_vec(&old)?);
                assert_eq!(scene.origins, old.origins);
            }
            Ok(())
        })();
        std::fs::remove_dir_all(root)?;
        result
    }

    #[test]
    fn drop_saves_queued_pipeline_keys_after_variant_failure_but_skips_a_lost_device() -> Result<()> {
        for failure in ["variant", "device", "healthy"] {
            let mut renderer = pollster::block_on(Renderer::create(crate::DeviceNeeds::ALL, crate::DeviceMode::Noop(crate::NoopWork::Compile)))?;
            let root = tempfile::tempdir()?;
            let path = root.path().join("keys.entry");
            renderer.compiler = pipelines::Compiler::new(
                &renderer.device, None, pipelines::Known::load(path.clone(), false), pipelines::Blob::LedgerOnly,
            );
            if failure == "variant" {
                renderer.compiler.spawn_variant(pipelines::VariantCompile::Background, || anyhow::bail!("test variant failed"));
            }

            // Keep the shared persistence worker busy until after the embedder drops the renderer.
            let (release, gate) = std::sync::mpsc::channel::<()>();
            disk_cache::persist(move || { let _ = gate.recv_timeout(std::time::Duration::from_secs(10)); });
            let key = blake3::hash(b"finished canvas pipeline");
            renderer.compiler.remember(key);
            renderer.save_pipelines_soon();
            assert!(renderer.compiler.save_pending());
            if failure == "device" {
                let error = renderer.errors.frame_complete::<()>(Err(anyhow::anyhow!("test device failure"))).unwrap_err();
                assert!(error.is::<failure::GpuLost>());
            }
            assert_eq!(renderer.settle_pipelines().is_err(), failure != "healthy");
            drop(renderer);
            let expected = (failure != "device").then(|| key.as_bytes().to_vec());
            assert_eq!(disk_cache::read(&path), expected, "{failure}: synchronous drop save");
            release.send(())?;
            disk_cache::wait_persistence()?;
            assert_eq!(disk_cache::read(&path), expected, "{failure}: queued save after drop");
        }
        Ok(())
    }

    #[test]
    fn shader_cache_retries_failed_key_publication() -> Result<()> {
        let mut renderer = pollster::block_on(Renderer::create(crate::DeviceNeeds::ALL, crate::DeviceMode::Noop(crate::NoopWork::Compile)))?;
        // Use the no-op device to exercise normal publication without a GPU. CPU-only
        // preparation deliberately skips publication; the compiler below publishes its ledger.
        let root = std::env::temp_dir().join(format!("vork-cache-retry-{}", std::process::id()));
        std::fs::create_dir_all(&root)?;
        let path = root.join("keys.entry");
        renderer.disk_cache = disk_cache::Store::for_test(root.clone());
        renderer.compiler = pipelines::Compiler::new(
            &renderer.device, None, pipelines::Known::load(path.clone(), false), pipelines::Blob::LedgerOnly,
        );
        let key = blake3::hash(b"unsaved pipeline");
        renderer.compiler.remember(key);
        // A directory at the destination makes atomic rename fail on every OS.
        std::fs::create_dir(&path)?;
        assert!(renderer.settle_pipelines().is_err());
        std::fs::remove_dir(&path)?;
        renderer.settle_pipelines()?;
        assert_eq!(disk_cache::read(&path), Some(key.as_bytes().to_vec()));
        assert!(renderer.compiler.known_snapshot().is_none());
        drop(renderer);
        std::fs::remove_dir_all(root)?;
        Ok(())
    }
    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "requires a Metal GPU with binary archives"]
    fn shader_cache_retries_failed_driver_publication() -> Result<()> {
        let mut renderer = Renderer::new()?;
        if renderer.adapter_info.device_type == wgpu::DeviceType::Cpu
            || !renderer.device.features().contains(wgpu::Features::PIPELINE_CACHE)
        {
            eprintln!("driver publication test skipped: {:?} has no supported persistent pipeline cache", renderer.adapter_info);
            return Ok(());
        }
        anyhow::ensure!(renderer.pipeline_cache_supported(), "persistent driver cache required");
        let root = std::env::temp_dir().join(format!("vork-driver-retry-{}", std::process::id()));
        let path = root.join("keys.entry");
        let cache_path = root.join("driver.entry");
        renderer.disk_cache = disk_cache::Store::for_test(root.clone());
        renderer.compiler = pipelines::Compiler::new(
            &renderer.device, renderer.compiler.cache(), pipelines::Known::load(path.clone(), false),
            pipelines::Blob::Native { target: cache_path.clone().into(), loaded: None },
        );
        let module = renderer.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cache retry"),
            source: wgpu::ShaderSource::Wgsl("@compute @workgroup_size(1) fn main() {}".into()),
        });
        // Fail the automatic checkpoint, then show that it is retried and leaves a
        // readable blob before any render milestone, explicit settle or teardown.
        std::fs::create_dir_all(&cache_path)?;
        let descriptor = wgpu::ComputePipelineDescriptor {
            label: Some("cache retry"), layout: None, module: &module,
            entry_point: Some("main"), compilation_options: Default::default(),
            cache: renderer.compiler.cache(),
        };
        let key = blake3::hash(b"driver retry pipeline");
        let _pipeline = renderer.compiler.compute_with_recipe(&descriptor, false, Some(key));
        disk_cache::wait_persistence()?;
        assert!(disk_cache::read_pipeline(&cache_path).is_none());
        assert_eq!(renderer.compiler.saved().0, 0);
        assert!(!renderer.compiler.is_known(&key));
        std::fs::remove_dir(&cache_path)?;
        let _pipeline = renderer.compiler.compute_with_recipe(&descriptor, false, Some(key));
        disk_cache::wait_persistence()?;
        assert!(disk_cache::read_pipeline(&cache_path).is_some());
        assert_eq!(disk_cache::read(&path), Some(key.as_bytes().to_vec()));
        assert_eq!(renderer.compiler.saved().0, renderer.compiler.created());
        assert!(renderer.compiler.known_snapshot().is_none());
        drop(renderer);
        std::fs::remove_dir_all(root)?;
        Ok(())
    }
    /// A Metal binary archive that wgpu's header accepts but Metal cannot open is
    /// rejected with a reason, never a failed render: the process compiles into
    /// a fresh archive and rewrites the entry, which the next process accepts.
    #[test]
    #[ignore = "requires a Metal GPU with binary archives"]
    fn metal_contract_corrupt_archive_recompiles_and_rewrites() -> Result<()> {
        const CHILD: &str = "VORK_CORRUPT_ARCHIVE_TEST";
        if std::env::var_os(CHILD).is_none() {
            let root = std::env::temp_dir().join(format!("vork-corrupt-archive-{}", std::process::id()));
            let status = std::process::Command::new(std::env::current_exe()?)
                .args(["--exact", "tests::metal_contract_corrupt_archive_recompiles_and_rewrites", "--ignored", "--nocapture"])
                .env(CHILD, "1").env("VORK_CACHE_DIR", &root).status()?;
            let _ = std::fs::remove_dir_all(&root);
            anyhow::ensure!(status.success(), "corrupt archive child failed");
            return Ok(());
        }
        let compile = |renderer: &Renderer| -> Result<()> {
            let module = renderer.device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("archive contract"),
                source: wgpu::ShaderSource::Wgsl("@group(0) @binding(0) var<storage, read_write> out: array<u32>;\n@compute @workgroup_size(1) fn main() { out[0] = 7u; }".into()),
            });
            let _pipeline = renderer.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("archive contract"), layout: None, module: &module,
                entry_point: Some("main"), compilation_options: Default::default(),
                cache: renderer.compiler.cache(),
            });
            renderer.errors.check()?;
            renderer.settle_pipelines()
        };
        let first = metal_contract_renderer()?;
        anyhow::ensure!(first.pipeline_cache_supported(), "Metal binary archives required: {:?}", first.adapter_info);
        compile(&first)?;
        let saved = disk_cache::read_pipeline(&first.compiler.cache_report().path).expect("archive saved");
        let path = first.compiler.cache_report().path.clone();
        drop(first);
        // Keep wgpu's valid header (GPU and OS key); replace the archive body.
        let header = 64;
        let mut corrupt = saved[..header].to_vec();
        corrupt.extend(std::iter::repeat_n(0xA5, saved.len() - header));
        anyhow::ensure!(disk_cache::write_entry(&path, &corrupt)?, "corrupt entry not written");
        let second = metal_contract_renderer()?;
        let admission = second.pipeline_cache_admission();
        assert_eq!(admission.as_str(), "rejected");
        assert_eq!(admission.input_bytes(), corrupt.len());
        let reason = admission.rejection().unwrap_or_default();
        assert!(reason.contains("binary archive"), "{reason}");
        assert!(second.pipeline_cache_supported(), "a rejected archive recovers with an empty one");
        compile(&second)?;
        drop(second);
        let third = metal_contract_renderer()?;
        let admission = third.pipeline_cache_admission();
        assert_eq!(admission.as_str(), "accepted");
        assert!(admission.input_bytes() > 0);
        assert_eq!(admission.rejection(), None);
        Ok(())
    }
    #[test]
    fn shader_cache_budget_refusal_keeps_keys_dirty() -> Result<()> {
        const CHILD: &str = "VORK_KEY_BUDGET_TEST";
        if std::env::var_os(CHILD).is_none() {
            let root = std::env::temp_dir().join(format!("vork-key-budget-{}", std::process::id()));
            let status = std::process::Command::new(std::env::current_exe()?)
                .args(["--exact", "tests::shader_cache_budget_refusal_keeps_keys_dirty"])
                .env(CHILD, "1").env("VORK_CACHE_BYTES", "0")
                .env("VORK_CACHE_DIR", &root).status()?;
            anyhow::ensure!(status.success(), "cache budget child failed");
            return Ok(());
        }
        let mut renderer = pollster::block_on(Renderer::create(crate::DeviceNeeds::ALL, crate::DeviceMode::Noop(crate::NoopWork::Compile)))?;
        let root = PathBuf::from(std::env::var_os("VORK_CACHE_DIR").unwrap());
        let path = root.join("keys.entry");
        renderer.disk_cache = disk_cache::Store::for_test(root.clone());
        renderer.compiler = pipelines::Compiler::new(
            &renderer.device, None, pipelines::Known::load(path.clone(), false), pipelines::Blob::LedgerOnly,
        );
        renderer.compiler.remember(blake3::hash(b"unsaved pipeline"));
        renderer.settle_pipelines()?;
        assert!(disk_cache::read(&path).is_none());
        assert!(renderer.compiler.known_snapshot().is_some());
        renderer.settle_pipelines()?;
        assert!(renderer.compiler.known_snapshot().is_some());
        drop(renderer);
        std::fs::remove_dir_all(root)?;
        Ok(())
    }
    #[test]
    fn warm_setup_surfaces_stdlib_prewarm_failures_and_populates_each_target_cache() -> Result<()> {
        const CHILD: &str = "VORK_STDLIB_WARM_SETUP_TEST";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe()?)
                .args(["--exact", "tests::warm_setup_surfaces_stdlib_prewarm_failures_and_populates_each_target_cache", "--nocapture"])
                .env(CHILD, "1")
                .env_remove("VORK_SLANG_STDLIB_CACHE")
                .env_remove("VORK_DISABLE_SLANG_STDLIB_CACHE")
                .output()?;
            anyhow::ensure!(
                output.status.success(),
                "warm_setup stdlib child failed ({}):\nstdout:\n{}\nstderr:\n{}",
                output.status,
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            return Ok(());
        }
        let dir = tempfile::tempdir()?;
        let dir_a = dir.path().join("cache-a");
        let dir_b = dir.path().join("cache-b");
        let invalid_dest = dir.path().join("not-a-dir");
        std::fs::write(&invalid_dest, b"occupant")?;

        let mut renderer = pollster::block_on(Renderer::create(
            crate::DeviceNeeds::ALL,
            crate::DeviceMode::Noop(crate::NoopWork::Compile),
        ))?;

        renderer.disk_cache = disk_cache::Store::for_test(dir_a.clone());
        renderer.warm_slang_stdlib()?;
        let count_bins = |root: &Path| -> Result<usize> {
            let sub = root.join("slang-stdlib-v1");
            Ok(std::fs::read_dir(&sub)?
                .flatten()
                .filter(|e| e.path().extension().is_some_and(|ext| ext == "bin"))
                .count())
        };
        assert_eq!(count_bins(&dir_a)?, 2, "expected base and effects bundles in dir_a");

        renderer.disk_cache = disk_cache::Store::for_test(dir_b.clone());
        renderer.warm_slang_stdlib()?;
        assert_eq!(count_bins(&dir_b)?, 2, "expected base and effects bundles in dir_b on memory hit");

        renderer.disk_cache = disk_cache::Store::for_test(invalid_dest.clone());
        let err = renderer
            .warm_setup(SetupTier::Common)
            .expect_err("warm_setup must surface stdlib persistence failure");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("prewarming Slang stdlib cache")
                && msg.contains(&invalid_dest.display().to_string()),
            "unexpected warm_setup diagnostic: {msg}"
        );
        Ok(())
    }
    #[test]
    fn worker_types_are_shareable() {
        fn shared<T: Send + Sync>() {}
        shared::<Renderer>();
        shared::<InstalledScene>();
        shared::<FrameSlot>();
    }
    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn file_texture_table_install_uses_the_material_bind_interval() -> Result<()> {
        use serde_json::json;
        let dir = tempfile::tempdir()?;
        image::RgbImage::from_pixel(1, 1, image::Rgb([180u8, 110, 60]))
            .save(dir.path().join("paint.png"))?;
        let mut scene = test_scene(json!({
            "version": 2,
            "images": {"paint": {"file": "paint.png"}},
            "materials": {"paint": {"inputs": {"base_color": {"image": "paint"}}}},
            "buffers": {
                "positions": {"type": "vec3", "data": [[-1,-1,0],[1,-1,0],[0,1,0]]},
                "uv": {"type": "vec2", "data": [[0,0],[1,0],[0.5,1]]}
            },
            "geometry": {"triangle": {"topology": "triangles",
                "attributes": {"POSITION": "positions", "TEXCOORD_0": "uv"}}},
            "nodes": [{"type": "camera", "translation": [0,0,4]},
                {"type": "mesh", "geometry": "triangle", "materials": ["paint"]}],
            "render": {"resolution": [16,16]}
        }), dir.path())?;
        let profile = vork_scene::Profile::parse("file-texture-previs", br#"{"version":2,"base":"std/previs"}"#)?;
        scene.apply_settings(profile.resolve(&Default::default())?)?;
        let renderer = test_renderer()?;
        let installed = renderer.install(scene, dir.path())?;
        // This fixture creates the shared GPU bind group during installation.
        installed.material_table.shared_frame();
        let material_stage = installed.install_stages_ms.iter()
            .find(|(name, _)| *name == "pack material and slot tables")
            .expect("material install stage");
        assert!(material_stage.1 > 0.);
        assert_eq!(installed.material_bind_ms, material_stage.1);
        Ok(())
    }
    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn medium_ray_visibility_binds_multiple_lights() -> Result<()> {
        let renderer = crate::test_renderer()?;
        let scene = vork_scene::v2::from_test_value(serde_json::json!({
            "version": 2,
            "render": {"resolution": [8,8],
                "settings": {"integrator":"path","samples":1}},
            "materials": {"fog": {"program":{"source":include_str!("../../vork-scene/tests/fixtures/medium.slang")}, "inputs": {"density": 0.1}}},
            "nodes": [
                {"type": "camera", "name": "camera", "translation": [0,0,3]},
                {"type": "light", "name": "world", "shape": "environment", "medium": "fog"},
                {"type": "light", "name": "first", "shape": "point"},
                {"type": "light", "name": "second", "shape": "point"}
            ]
        }))?;
        let mut installed = renderer.install(scene, Path::new("."))?;
        let mut frame = installed.create_frame_slot(&renderer, crate::ReadbackPrecision::Float)?;
        installed.render_frame(&renderer, &mut frame, 0.)?;
        renderer.errors.check()?;
        Ok(())
    }
    /// VORK_TEST_SCENE can override the checked-in analytic fixture.
    #[test]
    #[ignore = "requires Metal/Vulkan and pinned Slang toolchain"]
    fn install_is_shared_and_worker_outputs_match() -> Result<()> {
        let path = std::env::var_os("VORK_TEST_SCENE").map(PathBuf::from)
            .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/analytic.json"));
        let scene = load(&path)?;
        let r = Renderer::new()?;
        let mut a = r.install(scene.clone(), path.parent().unwrap())?;
        let b = r.install(scene, path.parent().unwrap())?;
        assert!(
            std::sync::Arc::ptr_eq(&a.pipelines, &b.pipelines),
            "pipeline registry must be shared across scenes"
        );
        let mut warm = a.create_frame_slot(&r, crate::ReadbackPrecision::Float)?;
        a.render_frame(&r, &mut warm, 0.)?;
        let outputs = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..3)
                .map(|_| {
                    scope.spawn(|| -> Result<FrameOutput> {
                        let mut slot = a.create_frame_slot(&r, crate::ReadbackPrecision::Float)?;
                        slot.profile = true;
                        slot.submit(&a, &r, 0.)?;
                        let first = slot.collect(&r)?;
                        slot.submit(&a, &r, 0.)?;
                        let second = slot.collect(&r)?;
                        crate::test_linear::assert_linear_eq((first).linear_rgba.as_ref().expect("linear readback"), (second).linear_rgba.as_ref().expect("linear readback"));
                        crate::test_linear::assert_depth_eq(first.depth_f32.as_ref().expect("float depth readback"), second.depth_f32.as_ref().expect("float depth readback"));
                        assert_eq!(first.ids, second.ids);
                        Ok(second)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap())
                .collect::<Result<Vec<_>>>()
        })?;
        for output in &outputs[1..] {
            crate::test_linear::assert_linear_eq((outputs[0]).linear_rgba.as_ref().expect("linear readback"), (output).linear_rgba.as_ref().expect("linear readback"));
            crate::test_linear::assert_depth_eq(outputs[0].depth_f32.as_ref().expect("float depth"), output.depth_f32.as_ref().expect("float depth"));
            assert_eq!(outputs[0].ids, output.ids);
        }
        Ok(())
    }
}

#[cfg(test)]
mod gpu_object_tests {
    use super::*;
    #[test]
    fn affine_residency_preserves_all_poses_and_attributes() {
        assert_eq!(std::mem::size_of::<GpuObject>(), 176);
        let mut value = Object::new(Mat4::from_scale_rotation_translation(
            Vec3::new(-2., 3., 0.5),
            glam::Quat::from_rotation_y(0.7),
            Vec3::new(11., -3., 5.),
        ));
        value.previous_model = Mat4::from_translation(Vec3::new(3., 2., 1.));
        value.opacity = [0.25, 65535., 0., 0.];
        value.material_index[0] = 123;
        value.metadata = [17, 29, 0, 0];
        value.metadata[2] = 113;
        let gpu = value.gpu();
        let unpack = |rows: [[f32; 4]; 3]| {
            Mat4::from_cols_array_2d(&[rows[0], rows[1], rows[2], [0., 0., 0., 1.]]).transpose()
        };
        assert_eq!(unpack(gpu.model), value.model);
        assert_eq!(unpack(gpu.previous_model), value.previous_model);
        assert_eq!(unpack(gpu.next_model), value.next_model);
        assert_eq!(gpu.opacity, [0.25, 65535.]);
        assert_eq!(gpu.material_index, 123);
        assert_eq!(gpu.metadata, [17, 29]);
        assert_eq!(gpu.reserved, 113);
    }
}

/// Focused contracts must never turn missing native execution into a green skip.
#[cfg(test)]
fn metal_contract_renderer() -> Result<Renderer> {
    let renderer = Renderer::new()?;
    anyhow::ensure!(renderer.adapter_info.backend == wgpu::Backend::Metal,
        "Metal contracts require a real Metal GPU, got {:?}", renderer.adapter_info);
    eprintln!("Metal contract device: {:?}", renderer.adapter_info);
    Ok(renderer)
}

/// Ignored GPU contracts must execute when explicitly selected, or fail visibly.
#[cfg(test)]
fn test_renderer() -> Result<Renderer> {
    anyhow::ensure!(std::env::var("VORK_GPU_TESTS").as_deref() == Ok("1"),
        "GPU test requires VORK_GPU_TESTS=1, a supported GPU and pinned Slang; see vork help build");
    Renderer::new().context("GPU test requires a working renderer; adapter discovery and device creation must succeed")
}

#[cfg(all(test, vork_private_tests))]
fn arm_hung_fence(renderer: &Renderer) -> Result<tempfile::TempPath> {
    // Device loss skips joins on potentially wedged driver threads. Finish startup
    // compilation before injecting loss so those threads cannot race process exit.
    renderer.settle_pipelines()?;
    let path = std::env::var_os("VORK_TEST_HUNG_FENCE_MARKER")
        .map(PathBuf::from)
        .context("set VORK_TEST_HUNG_FENCE_MARKER with internal/gpu-test/oom-session/hang.py")?;
    anyhow::ensure!(path.is_absolute(), "hung-fence test requires an absolute marker path");
    std::fs::File::create_new(&path)?;
    Ok(tempfile::TempPath::try_from_path(path)?)
}

#[cfg(test)]
mod gpu_test_harness_tests {
    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn renderer_initialization() -> anyhow::Result<()> {
        super::test_renderer()?;
        Ok(())
    }

    #[test]
    fn explicitly_selected_gpu_test_fails_without_opt_in() -> anyhow::Result<()> {
        // Exercise libtest itself: a diagnostic printed by a passing test is
        // captured and cannot serve as an explicit skip or a required failure.
        let output = std::process::Command::new(std::env::current_exe()?)
            .args(["gpu_test_harness_tests::renderer_initialization", "--exact", "--ignored", "--nocapture"])
            .env_remove("VORK_GPU_TESTS")
            .output()?;
        assert!(!output.status.success(), "GPU test passed without executing its renderer");
        assert!(String::from_utf8_lossy(&output.stderr).contains("requires VORK_GPU_TESTS=1"),
            "{}", String::from_utf8_lossy(&output.stderr));
        assert!(String::from_utf8_lossy(&output.stdout).contains("1 failed;"),
            "{}", String::from_utf8_lossy(&output.stdout));
        Ok(())
    }
}

#[cfg(test)]
mod scene_error_context_tests {
    #[test]
    fn authored_scene_sidecar_retains_the_draft_profile() -> anyhow::Result<()> {
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("scene.json");
        let providers = serde_json::json!({"reflections":"environment"});
        let document = serde_json::json!({
            "version": 2,
            "nodes": [{"type":"camera"}],
            "render": {"settings": providers.clone()}
        });
        let error = vork_scene::Scene::from_json(&serde_json::to_vec(&document)?).unwrap_err();
        assert!(error.to_string().contains("render settings are not scene content"));

        let profile = vork_scene::v2::write_authored(&path, &document)?.unwrap();
        let base = profile.resolve(&Default::default())?;
        let expected = vork_scene::test_settings(&base, providers.as_object().unwrap())?;
        let scene = super::load_authored(&path)?;
        assert_eq!(scene.render.settings, expected);
        Ok(())
    }

    #[test]
    fn scene_edit_precedes_renderer_support_validation() -> anyhow::Result<()> {
        let path = std::env::temp_dir().join(format!("vork-edit-opacity-{}.json", std::process::id()));
        std::fs::write(&path, serde_json::to_vec(&serde_json::json!({"version":2,
            "buffers":{"p":{"type":"vec3","data":[[-1,-1,0],[1,-1,0],[0,1,0]]},
                "color":{"type":"vec4","data":[[1,0,0,1],[1,0,0,1],[1,0,0,1]]}},
            "geometry":{"g":{"attributes":{"POSITION":"p","COLOR_0":"color"}}},
            "materials":{"paint":{"inputs":{"geometry_opacity":{"attribute":"COLOR_0","channel":"r"}}}},
            "nodes":[{"type":"mesh","geometry":"g","materials":["paint"]},{"type":"camera"}]
        }))?)?;
        let profile = vork_scene::Profile::load(vork_scene::DEFAULT_PROFILE)?;
        let settings = vork_scene::test_settings(&profile.resolve(&Default::default())?, serde_json::json!({"refraction":"ray"}).as_object().unwrap())?;
        let load = |edit| super::load_with_settings(&path, settings.clone(), edit);
        let unedited = load(None);
        let edited = load(Some(|scene| {
            assert!(super::rt::uses_rays(scene), "the edit must receive resolved settings");
            assert!(scene.materials["paint"].inputs.contains_key("geometry_opacity"),
                "the edit must receive authored bindings before launch normalization");
            scene.materials.get_mut("paint").unwrap().inputs.remove("geometry_opacity");
            Ok(())
        }));
        let invalid_edit = load(Some(|scene| {
            scene.render.resolution = [0, 0];
            Ok(())
        }));
        std::fs::remove_file(&path)?;
        // Installation retains authored bindings; bound effect proofs select coverage.
        let unedited = unedited?;
        assert!(unedited.materials["paint"].inputs.contains_key("geometry_opacity"));
        assert!(!edited?.materials["paint"].inputs.contains_key("geometry_opacity"));
        assert!(format!("{:#}", invalid_edit.unwrap_err()).contains("positive dimensions"));
        Ok(())
    }
    #[test]
    fn resolved_profile_precedes_renderer_validation() -> anyhow::Result<()> {
        let path = std::env::temp_dir().join(format!("vork-profile-visibility-{}.json", std::process::id()));
        let profile = vork_scene::v2::write_authored(&path, &serde_json::json!({"version":2,
            "nodes":[{"type":"camera"},{"type":"node","name":"hidden","visible_transmission":false}],
            "render":{"settings":{"refraction":"ray"}}
        }))?.unwrap();
        let explicit = serde_json::json!({"refraction":"ray"}).as_object().unwrap().clone();
        let default = vork_scene::Profile::load(vork_scene::DEFAULT_PROFILE)?;
        let resolved = super::load_with_settings(&path, vork_scene::test_settings(&default.resolve(&Default::default())?, &explicit)?, None);
        let authored = super::load_authored(&path);
        let deferred = super::load_with_settings(&path, vork_scene::test_settings(&default.resolve(&Default::default())?, serde_json::json!({"refraction":"environment"}).as_object().unwrap())?, None);
        let repaired = super::load_with_settings(&path, vork_scene::test_settings(&default.resolve(&Default::default())?, serde_json::json!({"refraction":"environment"}).as_object().unwrap())?, Some(|scene| {
            scene.nodes[1].visibility.transmission = true;
            Ok(())
        }));
        std::fs::remove_file(&path)?;
        std::fs::remove_file(&profile.name)?;
        assert!(super::rt::ray_refraction(&resolved?));
        authored?;
        // Loading preserves requests; installation checks capabilities after
        // release normalization. The resolved profile still reaches the edit.
        let deferred = deferred?;
        assert!(!deferred.nodes[1].visibility.transmission);
        assert!(!super::rt::ray_refraction(&deferred));
        assert!(!deferred.delivery);
        // Loading leaves installation-time capability checks deferred.
        assert!(super::lights::validate_visibility(&deferred).is_err());
        let repaired = repaired?;
        assert!(repaired.nodes[1].visibility.transmission);
        super::lights::validate_visibility(&repaired)?;
        Ok(())
    }
    #[test]
    fn scene_validation_retains_the_scene_filename() {
        let path = std::env::temp_dir().join(format!("vork-invalid-resolution-{}.json", std::process::id()));
        vork_scene::v2::write_authored(&path, &serde_json::json!({"version":2,"nodes":[{"type":"camera"},{"type":"node","visible_transmission":false}],
            "render":{"resolution":[0,1080],"settings":{"integrator":"raster","refraction":"environment"}}})).unwrap();
        let error = format!("{:#}", super::load_authored(&path).unwrap_err());
        std::fs::remove_file(&path).unwrap();
        std::fs::remove_file(path.with_file_name(format!("{}.profile.json", path.file_stem().unwrap().to_string_lossy()))).unwrap();
        assert!(error.contains(path.to_str().unwrap()), "{error}");
        assert!(error.contains("positive dimensions"), "{error}");
    }
}

#[cfg(all(test, vork_private_tests))]
include!("lib_path_dielectric_tests_private.rs");
#[cfg(test)]
mod implicit_cell_tests;
#[cfg(test)]
mod sample_clamp_tests;
#[cfg(test)]
mod implicit_scene_tests;
#[cfg(test)]
mod path_texture_tests;
#[cfg(all(test, vork_private_tests))]
mod trace_tests;
#[cfg(all(test, vork_private_tests))]
include!("lib_path_medium_tests_private.rs");

/// Authoring declarations from the renderer's current shader-program ABI.
pub fn program_help() -> String {
    let abi = programs::abi();
    abi.public_declarations()
}

#[cfg(all(test, vork_private_tests))]
include!("lib_subsurface_tests_private.rs");

#[cfg(test)]
mod texture_precision_tests;

#[cfg(test)]
mod hair_sampling;

#[cfg(test)]
mod sampling_regressions;

#[cfg(test)]
mod path_sampler;

mod camera_native;

#[cfg(test)]
mod visibility_regressions;

#[cfg(test)]
mod instance_attribute_tests;


#[cfg(test)]
mod light_connection_tests;

#[cfg(test)]
mod animinputs_tests;

/// Internal transport tooling links the same BSDF modules as production.
#[doc(hidden)]
pub fn transport_modules() -> &'static [(&'static str, &'static str)] { native::SOURCES }

/// Offline asset delivery, isolated from rendering.
pub mod export;
/// SHA-256 backed by `ring::digest::SHA256`.
pub mod sha256;
#[cfg(test)]
pub(crate) use vork_limits::test_heap;
#[cfg(test)]
#[global_allocator]
static COUNTING: vork_limits::test_heap::Counting = vork_limits::test_heap::Counting;
#[cfg(test)]
#[path = "../tests/support/linear.rs"]
mod test_linear;
#[cfg(test)]
#[path = "../tests/support/display.rs"]
mod test_display;

#[cfg(test)]
mod linear_equivalence_tests {
    use super::*;
    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn linear_comparison_rejects_small_real_radiance_change() -> Result<()> {
        let r = crate::test_renderer()?;
        let render = |brightness: f32| -> Result<Vec<[f32; 4]>> {
            let scene = vork_scene::v2::from_test_value(serde_json::json!({
                "version":2,"render":{"resolution":[16,16],"background":[brightness,brightness,brightness],
                    "settings":{"integrator":"path","samples":4,"denoiser":null}},
                "nodes":[{"type":"camera"}]
            }))?;
            let mut installed = r.install(scene,Path::new("."))?;
            let mut slot = installed.create_frame_slot(&r,ReadbackPrecision::Float)?;
            Ok(installed.render_frame(&r,&mut slot,0.)?.linear_rgba.expect("linear readback"))
        };
        let base=render(0.18)?;
        let repeat=render(0.18)?;
        crate::test_linear::assert_linear_eq(&base,&repeat);
        // Inject a real scene radiance regression, not an encoded-byte difference.
        let changed=render(0.18*1.0001)?;
        assert!(std::panic::catch_unwind(||crate::test_linear::assert_linear_eq(&base,&changed)).is_err(),
            "0.01% real radiance change escaped the image comparator");
        Ok(())
    }
}
#[cfg(test)]
mod test_geometry;

#[cfg(test)]
mod metal_generated_tests;
#[cfg(all(test, vork_private_tests))]
#[path = "scene_code_budget_private.rs"]
mod scene_code_budget;

#[cfg(test)]
mod software_raster_tests;
