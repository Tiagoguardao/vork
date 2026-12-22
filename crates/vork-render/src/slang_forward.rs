//! The Slang shader backend for built-in and programmed scenes (docs/design/shader-rules.md).
//! Geometry pipelines use the shader stages and specialization constants selected
//! for their role. Slang stages generated at install retain their native code in
//! the disk cache. Media link the same transport as resolve.
use crate::{
    disk_cache,
    forward_variant::{ForwardKey, METAL_TARGET, NATIVE_OPTIMIZATION, SLANG_FLAGS, SPIRV_TARGET, Stage},
    native, programs,
    pipelines::{GeometryKey, ProgramKernel, Role, try_init},
};
use anyhow::Context;
use std::{
    fs::{File, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
    sync::{Arc, Mutex, OnceLock},
};

/// Compiler inputs that outlive the frame which requested an optional path stage.
pub(crate) struct PathTarget {
    supports_builtin_compute: bool,
    blackwell_vulkan: bool,
    metal: bool,
    group_row: u32,
    disk_cache: disk_cache::Store,
    pub(crate) check_spirv_shape: bool,
}

impl PathTarget {
    pub(crate) fn supports_builtin_compute(r: &crate::Renderer) -> bool {
        Self::compute_width(&r.device) >= crate::passes::path::BUILTIN_SURFACE_WIDTH
    }

    /// Whether first-hit denoising guides and camera outputs are written inline in
    /// `SURFACE_STAGE` and `shade_opaque_endpoint` (stage 27) instead of falling
    /// back to `CallShader` inside `FIRST_OUTPUTS_STAGE` (stage 30).
    pub(crate) fn inline_first_guides(&self) -> bool {
        self.metal || self.supports_builtin_compute
    }

    pub(crate) fn compute_width(device: &wgpu::Device) -> u32 {
        let limits = device.limits();
        limits.max_compute_invocations_per_workgroup.min(limits.max_compute_workgroup_size_x)
    }

    pub(crate) fn new(r: &crate::Renderer) -> Self {
        Self { supports_builtin_compute: Self::supports_builtin_compute(r),
            blackwell_vulkan: nvidia_blackwell_vulkan(&r.adapter_info),
            metal: r.adapter_info.backend == wgpu::Backend::Metal,
            group_row: wgpu::Limits::default().max_compute_workgroups_per_dimension.min(r.device.limits().max_compute_workgroups_per_dimension),
            disk_cache: r.disk_cache.clone(), check_spirv_shape: r.noop() }
    }

    pub(crate) fn with_blackwell_vulkan(mut self, blackwell_vulkan: bool) -> Self {
        self.blackwell_vulkan = blackwell_vulkan;
        self
    }

    #[cfg(test)]
    pub(crate) fn for_loop_proof(r: &crate::Renderer) -> Self {
        Self { check_spirv_shape: false, ..Self::new(r) }
    }

    #[cfg(test)]
    pub(crate) fn metal_for_test(dir: &Path) -> Self {
        Self {
            supports_builtin_compute: false,
            blackwell_vulkan: false,
            metal: true,
            group_row: 65535,
            disk_cache: disk_cache::Store::for_test(dir.to_path_buf()),
            check_spirv_shape: false,
        }
    }

    pub(crate) fn limit_group_row(&mut self, limit: u32) { self.group_row = self.group_row.min(limit); }

    /// A device-free target for comparing fixed engine keys.
    pub(crate) fn for_keys(metal: bool, supports_builtin_compute: bool, disk_cache: disk_cache::Store) -> Self {
        Self { supports_builtin_compute, blackwell_vulkan: false, metal, group_row: wgpu::Limits::default().max_compute_workgroups_per_dimension,
            disk_cache, check_spirv_shape: false }
    }
}

/// The Surface stage shades each path's closest hit.
pub(crate) const SURFACE_STAGE: u32 = 0;
/// Thin authored-material callable caller executed before `SURFACE_STAGE`.
pub(crate) const AUTHORED_SURFACE_STAGE: u32 = 58;
/// Photon light-pass surface stage: deposits caustic photons and scatters dielectric photons.
pub(crate) const PHOTON_SURFACE_STAGE: u32 = 60;
/// Eye-pass caustic photon gather stage: gathers deposited photons before `SURFACE_STAGE`.
pub(crate) const PHOTON_GATHER_STAGE: u32 = 20;
pub(crate) const PATH_ENVIRONMENT_UNIT: &str = "path_environment_unit";
/// The compile name of a stage's medium-leg callable (`PathStage::medium_leg_unit`).
const MEDIUM_LEG_MAIN: &str = "path_medium_leg";
/// Entries built from a path stage's raygen source and arguments.
fn path_stage_program(main: &str) -> bool {
    main == "path_raygen" || main == MEDIUM_LEG_MAIN
}
/// The closest-hit stage traverses straight rays.
pub(crate) const CLOSEST_STAGE: u32 = 2;
/// The shadow trace stage tests connection visibility.
pub(crate) const SHADOW_STAGE: u32 = 3;
/// The shadow shading stage shades the blockers a shadow ray passes through.
pub(crate) const BOUNDARY_CONTACT_STAGE: u32 = 28;
/// On NVIDIA Blackwell (`sm_120`, e.g. RTX 5090 / RTX PRO 6000 Blackwell,
/// driver 595.112.07), the Vulkan compute compiler miscompiles mega-surface
/// compute stages (`SURFACE_STAGE` / walk-exit alias `19`, and
/// `PHOTON_GATHER_STAGE` / walk-exit alias `21`), causing deterministic
/// `VK_ERROR_DEVICE_LOST` (`READ_INVALID` / `INSTRUCTION_POINTER_FAULT` or
/// `INSTRUCTION_POINTER_UNKNOWN`) at runtime. Compiling and dispatching those
/// stages as Vulkan ray-generation libraries avoids the compute backend fault
/// while unaffected Vulkan adapters keep compute pipelines.
pub(crate) fn vulkan_compute_stage(mode: u32, flight: bool, blackwell_vulkan: bool) -> bool {
    if blackwell_vulkan && matches!(mode, SURFACE_STAGE | 19 | PHOTON_GATHER_STAGE | 21) {
        return false;
    }
    matches!(
        mode,
        SURFACE_STAGE | PHOTON_SURFACE_STAGE | PHOTON_GATHER_STAGE | 5 | 9 | 10 | 11 | 15 | 16 | 19 | 21 | BOUNDARY_CONTACT_STAGE
    ) || (mode == 4 && !flight)
}

/// Pipeline creation sub-labels for Vulkan path stages (`path_trace.rs`).
pub(crate) const VULKAN_COMPUTE_STAGE_LABEL: &str = "built-in compute stage";
pub(crate) const VULKAN_RAYGEN_LIBRARY_LABEL: &str = "path raygen library";

pub(crate) fn vulkan_stage_pipeline_label(mode: u32, kind: &str) -> String {
    format!("path stage {mode} {kind}")
}

/// The Vulkan pipeline label used for `SURFACE_STAGE` (`mode 0`) on adapters
/// supporting built-in compute stages (Vulkan's minimum compute limits exceed
/// `BUILTIN_SURFACE_WIDTH`).
pub(crate) fn vulkan_surface_stage_pipeline_label() -> String {
    let kind = if vulkan_compute_stage(SURFACE_STAGE, false, false) {
        VULKAN_COMPUTE_STAGE_LABEL
    } else {
        VULKAN_RAYGEN_LIBRARY_LABEL
    };
    vulkan_stage_pipeline_label(SURFACE_STAGE, kind)
}

pub(crate) const SHADOW_SHADING_STAGE: u32 = 12;

pub(crate) const MEDIUM_INTEGRATION_STAGE: u32 = 32;
pub(crate) const MEDIUM_CONNECTION_STAGE: u32 = 34;
pub(crate) const MEDIUM_LIGHT_SOURCES_STAGE: u32 = 35;

const BASE_SURFACE: &str = "-DVORK_BASE_SURFACE";
const NO_FIELD_SOURCE: &str = "-DVORK_NO_FIELD_SOURCE";

/// Surface variants in selector order, with their shader proposal loop bounds.
pub(crate) const SURFACE_VARIANTS: &[(&str, Option<&str>, Option<&str>)] = &[
    ("no-field", Some(NO_FIELD_SOURCE), Some("-DVORK_SURFACE_FAMILY_COUNT=3")),
    ("base", Some(BASE_SURFACE), Some("-DVORK_SURFACE_FAMILY_COUNT=4")),
    ("general", None, None),
];

/// Code a fixed path stage keeps only for scenes with one fact. Installation
/// drops it with `define` when the scene lacks the fact; exhaustive setup
/// prepares the stage again with the fact. Both read this table, so a new
/// specialization cannot change an installed key without changing setup.
pub(crate) struct StagePrune {
    stage: u32,
    define: &'static str,
    /// Whether the scene, or the stage's flight implementation, runs the code.
    needs: fn(&SlangScene, bool) -> bool,
    /// Give a setup scene the fact that keeps the code.
    pub(crate) keep: fn(&mut SlangScene),
}

// Camera admission, visibility and film publication are separate kernels.
// Prune surface rows in each consumer, including the camera refill path.
const fn surface_outputs(stage: u32) -> StagePrune {
    StagePrune { stage, define: "-DVORK_NO_SURFACE_PASSES",
        needs: |scene, _| scene.surface_passes,
        keep: |scene| scene.surface_passes = true }
}

pub(crate) const STAGE_PRUNES: [StagePrune; 19] = [
    surface_outputs(crate::passes::path::MARKER_ADMIT_CAMERA),
    surface_outputs(4), // miss
    surface_outputs(5), // finish
    surface_outputs(6), // reset
    surface_outputs(7), // publish
    surface_outputs(27), // opaque endpoint
    surface_outputs(crate::passes::path::stages::FIRST_OUTPUTS_STAGE),
    surface_outputs(SHADOW_STAGE),
    surface_outputs(SHADOW_SHADING_STAGE),
    surface_outputs(16), // attenuate connection
    surface_outputs(MEDIUM_CONNECTION_STAGE),
    // Deferred spectral response: glass dispersion, pane connections, and
    // propagated flight resolve wavelengths after shading. Non-dispersive
    // curves never activate deferred_spectrum() and drop the spectral BSDF.
    StagePrune { stage: SURFACE_STAGE, define: "-DVORK_NO_DEFERRED_SPECTRUM",
        needs: |scene, flight| flight || scene.dispersion_only
            || scene.pane_connection,
        keep: |scene| scene.dispersion_only = true },
    // Stage 38 supplies every field and volume proposal consumed by Surface.
    StagePrune { stage: SURFACE_STAGE, define: NO_FIELD_SOURCE,
        needs: |scene, flight| flight || scene.dispersion_only || scene.pane_connection
            || scene.path_field_sources
            || scene.surface_response == SurfaceResponse::Base,
        keep: |scene| scene.path_field_sources = true },
    // Only photon passes need transmittance-only tracking and the sun tail.
    StagePrune { stage: MEDIUM_INTEGRATION_STAGE, define: "-DVORK_NO_MEDIUM_PHOTONS",
        needs: |scene, _| scene.path_photons, keep: |scene| scene.path_photons = true },
    // Medium lighting samples these emitters directly. Without either
    // source, even the implicit grid walk can leave the lighting kernel.
    StagePrune { stage: MEDIUM_LIGHT_SOURCES_STAGE, define: NO_FIELD_SOURCE,
        needs: |scene, flight| flight || scene.path_field_sources, keep: |scene| scene.path_field_sources = true },
    // Lighting layers, extra denoising guides, and light groups only run when a
    // view requests those EXR passes. Pruning them keeps SURFACE_STAGE lean on
    // standard renders with zero extra plain-setup variants.
    StagePrune { stage: SURFACE_STAGE, define: "-DVORK_NO_PATH_AOV_PASSES",
        needs: |scene, flight| flight || scene.path_aov_passes,
        keep: |scene| scene.path_aov_passes = true },
    // Implicit field hits.
    StagePrune { stage: SHADOW_SHADING_STAGE, define: "-DVORK_NO_IMPLICIT",
        needs: |scene, _| scene.path_fields, keep: |scene| scene.path_fields = true },
    // The studio rig's key and fill responses in lit receiver lighting. Only a
    // raster profile carries the rig; a path view has it only when a camera
    // program promotes one.
    StagePrune { stage: crate::passes::path::MARKER_RECORD_LIT, define: "-DVORK_NO_STUDIO_LIGHTING",
        needs: |scene, _| scene.studio_lighting, keep: |scene| scene.studio_lighting = true },
    // Clay previs samples each light at its centre; the same promotion rule applies.
    StagePrune { stage: crate::passes::path::MARKER_RECORD_LIT, define: "-DVORK_NO_CENTER_LIGHTING",
        needs: |scene, _| scene.center_lighting, keep: |scene| scene.center_lighting = true },
];

impl StagePrune {
    /// Whether building `stage` for this scene drops the code.
    pub(crate) fn applies(&self, scene: &SlangScene, stage: u32, flight: bool) -> bool {
        stage == self.stage && !(self.needs)(scene, flight)
    }
}

/// What a path stage build produces: native code, an offline check, or
/// (in tests) only the fixed engine's cache key and compiler arguments.
#[derive(Clone, Copy, PartialEq, Eq)]
enum StageBuild { Code, Check, Installed, #[cfg(test)] Key }

/// Authored stage inputs selected by the installed camera bin plan. A single
/// primary uses its prebuilt program module. A group dispatches on the draw tag.
#[derive(Clone, Default)]
pub(crate) struct CameraConsumers {
    pub(crate) primary_transparent: Option<bool>,
    pub(crate) table: Option<Arc<programs::Native>>,
    pub(crate) primary: Option<Arc<programs::Native>>,
    pub(crate) casters: Option<Arc<programs::Native>>,
    pub(crate) prepared_hybrid: bool,
    pub(crate) prepared_lobes: bool,
    pub(crate) prepared_hair: bool,
    pub(crate) eval_uses_attributes: bool,
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum SurfaceResponse {
    #[default]
    Full,
    NoFilm,
    Base,
}

impl SurfaceResponse {
    pub(crate) fn no_film(self) -> bool { self != Self::Full }
}

/// What a scene adds to the Slang modules: its material programs and its named
/// geometry attributes (VORK_ATTRIBUTES; then the stages carrying full varyings
/// compile at install too), and the shared mesh-medium transport.
#[derive(Clone, Default)]
pub(crate) struct SlangScene {
    pub(crate) preparation_program: Option<String>,
    pub(crate) setup_lit_direction: bool,
    /// No lamp, emitting mesh or field reaches Surface: only the environment
    /// is sampled there. The lamp count otherwise is a runtime choice.
    pub(crate) no_local_surface_sources: bool,
    /// At least one drawn built-in surface reads a named material tap.
    pub(crate) camera_table_attributes: bool,
    pub(crate) object_grey: bool,
    pub(crate) base_color_emission: bool,
    pub(crate) studio_lighting: bool,
    /// Some view samples analytic lights at their centre (clay previs).
    pub(crate) center_lighting: bool,
    pub(crate) queued: bool,
    /// Whether the installed lights use narrow area emission. Shared raster
    /// registries carry no installed-light proof.
    pub(crate) area_spread: Option<bool>,
    pub(crate) batch_shadow_domains:bool,
    pub(crate) revision_files: vork_slang::RevisionFiles,
    pub(crate) installed_inputs: Option<Arc<Mutex<vork_slang::InstalledInputs>>>,
    pub(crate) program_trace: bool,
    pub(crate) propagation: Option<crate::propagation::Native>,
    pub(crate) camera: Option<Arc<crate::camera_program::Native>>,
    pub(crate) environment: Option<crate::environment_program::Primary>,
    pub(crate) programs: Option<Arc<programs::Native>>,
    pub(crate) control_programs: std::collections::HashMap<u32, Arc<programs::Native>>,
    /// Pre-prefixed shadow caster dispatcher (`ShadowPrograms`) for secondary ray
    /// kernels (`gi_programs` / `reflections_programs`) when transmission casters
    /// are a strict subset of installed programs; `Some(None)` means `NoPrograms`.
    pub(crate) secondary_shadow_subset: Option<Option<Arc<programs::Native>>>,
    /// Per-material secondary-hit evaluation units (`hit_program_eval_unit.slang`),
    /// keyed by one-based material tag and shared by GI and reflections wavefronts.
    pub(crate) hit_eval_units: std::collections::HashMap<u32, Arc<programs::Native>>,
    pub(crate) hit_prepared_hair: bool,
    pub(crate) hit_prepared_physical_hair: bool,
    pub(crate) camera_consumers: std::collections::HashMap<crate::pipelines::ShadeStage, CameraConsumers>,
    pub(crate) attributes: u32,
    pub(crate) hit_attribute_table: bool,
    pub(crate) textures: u32,
    pub(crate) samplers: u32,
    pub(crate) aov_count: usize,
    pub(crate) ray_refraction: bool,
    pub(crate) no_screen_refraction: bool,
    pub(crate) no_solid_transmission_bounces: bool,
    pub(crate) connection_transmission: bool,
    pub(crate) pane_connection: bool,
    pub(crate) thin_sheet_connection: bool,
    /// Installed coverage proof, shared by table, imported and program materials.
    pub(crate) surface_coverage: bool,
    pub(crate) ranked_coverage: bool,
    pub(crate) attribute_coverage: bool,
    pub(crate) evaluated_coverage: bool,
    pub(crate) opacity_only: bool,
    pub(crate) direct_emission_only: bool,
    pub(crate) shadow_capacity: u32,
    pub(crate) no_shadow_containment: bool,
    /// Installed geometry contains no point domains; omit compact hit decoding.
    pub(crate) no_points: bool,
    pub(crate) procedural_hits: bool,
    pub(crate) native_curves: bool,
    pub(crate) mesh_surface_calls: bool,
    /// All solid boundary materials are callable-free (`prepare_boundary<NoPrograms>` on Vulkan compute and Metal).
    pub(crate) boundary_compute: bool,
    /// All solid boundary materials have proven constant optical words (no textures/closures in mode 14).
    pub(crate) boundary_constant_only: bool,
    /// At most one solid exists so boundary contact ray queries are unreachable in mode 14.
    pub(crate) boundary_no_contacts: bool,
    /// Neither solids nor the camera can introduce optical occupancy in this installation.
    pub(crate) no_camera_optics: bool,
    /// All installed closures have specular_weight == 1, including program outputs.
    pub(crate) unit_ior: bool,
    /// All possible transmitting closures have unit weight; opaque weights do not occupy media.
    pub(crate) unit_boundary_ior: bool,
    /// No installed record uses glTF boundary tint semantics.
    pub(crate) no_gltf_tint: bool,
    pub(crate) gltf_dielectric_specular: bool,
    /// No installed material can produce film, including secondary ray hits.
    pub(crate) surface_response: SurfaceResponse,
    pub(crate) surface_ranges: Option<[u32; 2]>,
    /// One-based callable slots reached by ordinary, uncached material evaluation.
    pub(crate) direct_surface_slots: Vec<usize>,
    /// One-based authored program IDs reachable by shadow blocker, solid boundary,
    /// and opaque endpoint stages (for minimal per-stage callable linking).
    pub(crate) shadow_surface_programs: Vec<u32>,
    pub(crate) solid_surface_programs: Vec<u32>,
    pub(crate) endpoint_surface_programs: Vec<u32>,
    pub(crate) setup_catalogue: bool,
    /// Whether a reachable material record can call an authored surface. Before records
    /// are available the compiler conservatively uses the supplied material bank.
    pub(crate) surface_calls: Option<bool>,
    /// The irradiance volume (probes.slang) replaces world diffuse light.
    pub(crate) probes: bool,
    /// Raster physical-fibre resources participate in pipeline layout identity.
    pub(crate) fibre: bool,
    pub(crate) denoise: bool,
    pub(crate) no_spatial_lighting: bool,
    pub(crate) centroid_composition: bool,
    pub(crate) opaque_camera_slots: bool,
    pub(crate) opaque_camera_composition: bool,
    pub(crate) field_controls: bool,
    pub(crate) path_fields: bool,
    pub(crate) path_field_sources: bool,
    pub(crate) path_photons: bool,
    pub(crate) path_aov_passes: bool,
    pub(crate) surface_passes: bool,
    pub(crate) spectral: bool,
    pub(crate) dispersion_only: bool,
    pub(crate) triangle_flight: bool,
    pub(crate) native_triangle_closest: bool,
    pub(crate) native_curve_closest: bool,
    pub(crate) native_triangle_shadow: bool,
    pub(crate) split_shadow: bool,
    pub(crate) native_curve_shadow: bool,
    pub(crate) opaque_procedural_closest: bool,
    pub(crate) opaque_procedural_shadow: bool,
    pub(crate) closest_active_slots: Option<std::collections::BTreeSet<u32>>,
    pub(crate) shadow_active_slots: Option<std::collections::BTreeSet<u32>>,
    pub(crate) shadow_shade_active_slots: Option<std::collections::BTreeSet<u32>>,
    pub(crate) opaque_transport_surfaces: bool,
    pub(crate) shared_lamp_hits: bool,
    pub(crate) face_images: bool,
    pub(crate) closest_filter_programs: std::collections::BTreeSet<u32>,
    pub(crate) shadow_filter_programs: std::collections::BTreeSet<u32>,
    /// Software raster interpolation must use the retained surface point before depth tests.
    pub(crate) software_raster: bool,
    pub(crate) approximate_field_boundaries: bool,
    pub(crate) medium: Option<Arc<crate::medium::Native>>,
}

impl SlangScene {
    /// Callable slots (1-based indices into `code[1..]`) reachable from `mode`,
    /// or `None` when the full scene callable bank must be linked.
    pub(crate) fn stage_active_callables(&self, mode: u32) -> Option<&std::collections::BTreeSet<u32>> {
        match mode {
            CLOSEST_STAGE => self.closest_active_slots.as_ref(),
            SHADOW_STAGE => self.shadow_active_slots.as_ref(),
            SHADOW_SHADING_STAGE => self.shadow_shade_active_slots.as_ref(),
            _ => None,
        }
    }
}

/// Input selection for shader compilation. Only the general compute kernels
/// also select a pipeline recipe.
#[derive(Clone, Copy)]
enum ShaderInputs {
    General(Option<ProgramKernel>),
    StagedPath { medium_bounds: Option<u32> },
    PathMaterialCallable,
    PathMediumCallable { motion_grids: bool, dense_grids_only: bool },
    PathEnvironment,
}

#[derive(Clone, Copy)]
struct EntryPrograms<'a> {
    table: Option<&'a programs::Native>,
    primary: Option<&'a programs::Native>,
    casters: Option<&'a programs::Native>,
}

impl<'a> EntryPrograms<'a> {
    fn camera(self) -> Option<&'a programs::Native> {
        self.primary.or(self.table.filter(|_| self.casters.is_none()))
    }
}

fn screen_camera_evaluator(kernel: Option<crate::pipelines::ProgramKernel>) -> bool {
    use crate::pipelines::{ProgramKernel, ShadeStage};
    matches!(kernel, Some(ProgramKernel::Decoupled {
        stage: ShadeStage::EvaluateProgram(_) | ShadeStage::Evaluate | ShadeStage::EvaluateOpaque
            | ShadeStage::EvaluatePrepared | ShadeStage::EvaluatePreparedOpaque, ..
    }))
}

// Release catalogues and scene installs can request the same cold input.
fn path_compile_lock(path: &Path) -> Arc<Mutex<()>> {
    type Locks = std::collections::HashMap<PathBuf, std::sync::Weak<Mutex<()>>>;
    static LOCKS: std::sync::LazyLock<Mutex<Locks>> = std::sync::LazyLock::new(Default::default);
    let mut locks = LOCKS.lock().unwrap();
    if let Some(lock) = locks.get(path).and_then(std::sync::Weak::upgrade) {
        return lock;
    }
    locks.retain(|_, lock| lock.strong_count() > 0);
    let lock = Arc::new(Mutex::new(()));
    locks.insert(path.to_owned(), Arc::downgrade(&lock));
    lock
}

type PathStageTrace = (PathBuf, Mutex<Option<File>>);
static PATH_STAGE_TRACE: OnceLock<Option<PathStageTrace>> = OnceLock::new();

pub(crate) fn finish_path_stage_trace() {
    // Only the process whose stages initialized the sink can complete it.
    // The render supervisor must never open a new sink over a failed trace.
    if PATH_STAGE_TRACE.get().is_some() {
        path_stage_event(|| serde_json::json!({"event": "path_stage_trace_complete"}));
    }
}

fn path_stage_event(event: impl FnOnce() -> serde_json::Value) {
    let Some((path, file)) = PATH_STAGE_TRACE.get_or_init(|| {
        let path = PathBuf::from(std::env::var_os("VORK_PATH_STAGE_EVENTS")?);
        match OpenOptions::new().create(true).append(true).open(&path) {
            Ok(file) => Some((path, Mutex::new(Some(file)))),
            Err(error) => {
                crate::warnings::scoped_diagnostic("stage_trace_io", serde_json::json!(path), format!("warning: could not open path stage trace {}: {error}", path.display()));
                None
            }
        }
    }) else { return };
    let mut file = file.lock().unwrap();
    if let Some(stream) = file.as_mut() {
        let line = format!("{}\n", event());
        if let Err(error) = stream.write_all(line.as_bytes()) {
            crate::warnings::scoped_diagnostic("stage_trace_io", serde_json::json!(path), format!("warning: could not write path stage trace {}: {error}", path.display()));
            *file = None;
        }
    }
}

impl SlangScene {
    /// Straight camera escapes keep their original direction and observer through
    /// null coverage. Evaluate that radiance separately from reusable transport.
    /// Authored propagation can bend the escape and evaluates it in transport.
    pub(crate) fn path_environment_prepass(&self)->bool {
        self.environment.as_ref().is_some_and(|e|e.constant_camera.is_none()) && self.propagation.is_none()
    }

    /// Kernels that see the environment program along camera rays: raster
    /// composition, the straight-ray prepass, and propagated path escapes. Material
    /// evaluation keeps its shipped executables; its world-unlinked glass
    /// estimate reads the retained camera layer (environment.md).
    fn camera_environment(&self, inputs: ShaderInputs) -> Option<&crate::environment_program::Primary> {
        self.environment.as_ref().filter(|_| match inputs {
            ShaderInputs::StagedPath { .. } => self.propagation.is_some(),
            ShaderInputs::PathEnvironment => true,
            ShaderInputs::General(Some(ProgramKernel::Decoupled { stage, .. })) =>
                stage == crate::pipelines::ShadeStage::Compose,
            _ => false,
        })
    }

    /// Owning-cell admission only changes kernels that can encounter implicit fields.
    pub(crate) fn approximate_field_admission(&self) -> bool {
        self.field_controls && self.approximate_field_boundaries
    }

    #[cfg(test)]
    pub(crate) fn test_entry_inputs(&self,main:&str,entry:(&str,&str),kernel:Option<crate::pipelines::ProgramKernel>)->(Vec<String>,blake3::Hash) {
        self.test_shader_inputs(main, entry, ShaderInputs::General(kernel))
    }

    #[cfg(test)]
    fn test_shader_inputs(&self, main: &str, entry: (&str, &str), inputs: ShaderInputs) -> (Vec<String>, blake3::Hash) {
        self.with_entry_inputs(false,false,false,main,None,entry,inputs,None,|modules,args,_,_,transforms| {
            let mut hash=transforms.prefix((0,0,0));
            // This test fingerprint observes the actual assembled request. Runtime
            // keys use Slang's validated import closure rather than the full module list.
            for part in modules.iter().flat_map(|(name,source)|[*name,*source]).chain(args.iter().copied()) {
                hash.update(&(part.len() as u64).to_le_bytes());hash.update(part.as_bytes());
            }
            (args.iter().map(|arg|(*arg).to_owned()).collect(),hash.finalize())
        })
    }

    /// Assemble the exact request consumed by native compilation and cache lookup.
    /// Keep policy decisions here; pipeline identities must not reinterpret scene flags.
    #[allow(clippy::too_many_arguments)]
    fn with_entry_inputs<T>(
        &self, metal:bool, blackwell_screen_solid_o0:bool, ray_shadows:bool,
        main:&str, text:Option<&str>, entry:(&str,&str),
        inputs:ShaderInputs, program:Option<u32>,
        consume:impl FnOnce(&[(&str,&str)],&[&str],&std::collections::BTreeMap<String,Vec<u8>>,&[vork_slang::InputIdentity],EntryTransforms)->T,
    )->T {
        let _revision = self.revision_files.enter();
        let _host = self.installed_inputs.as_ref().and_then(|inputs| inputs.lock().unwrap().host.enter_worker());
        use crate::pipelines::{ProgramKernel, ShadeStage};
        let (_, target, flags) = if metal {
            METAL_TARGET
        } else {
            SPIRV_TARGET
        };
        let kernel = match inputs { ShaderInputs::General(kernel) => kernel, _ => None };
        if let Some(ProgramKernel::Decoupled { stage: stage @ ShadeStage::PrepareProgram(_), .. }) = kernel {
            let consumer = self.camera_consumers.get(&stage).expect("prepared program consumer");
            let unit = consumer.primary.as_deref().expect("prepared program unit");
            let mut modules = native::SOURCES.to_vec();
            for (name, source) in &unit.modules {
                if let Some(module) = modules.iter_mut().find(|(n, _)| *n == name) {
                    *module = (name, source);
                } else {
                    modules.push((name, source));
                }
            }
            if let Some(text) = text {
                modules.push((main, text));
            }
            let attributes = if consumer.eval_uses_attributes { self.attributes } else { 0 };
            let mut defines = vec![
                format!("-DVORK_AOV_COUNT={}", unit.aov_count),
                "-DVORK_NO_IMPLICIT".to_owned(),
                "-DVORK_NO_PROCEDURAL_HITS".to_owned(),
                "-DVORK_CAMERA_SPLIT".to_owned(),
            ];
            if self.no_points {
                defines.push("-DVORK_NO_POINTS".to_owned());
            }
            if self.native_curves {
                defines.push("-DVORK_NATIVE_CURVES".to_owned());
                if metal {
                    defines.push("-DVORK_METAL_CURVES".to_owned());
                }
            } else {
                defines.push("-DVORK_NO_CURVES".to_owned());
            }
            if metal {
                defines.push(format!("-D{}", crate::camera_native::HIT_REGISTER_DEFINE));
            } else {
                defines.extend(crate::camera_native::COMPILER_FLAGS.iter().map(|flag| (*flag).to_owned()));
            }
            if attributes > 0 {
                defines.push(format!("-DVORK_ATTRIBUTES={attributes}"));
            }
            let include: Vec<String> = unit.include.iter().map(|d| d.display().to_string()).collect();
            let args: Vec<&str> = ["-target", target]
                .into_iter()
                .chain(SLANG_FLAGS.iter().copied())
                .chain(flags.iter().copied())
                .chain(defines.iter().map(String::as_str))
                .chain(include.iter().flat_map(|d| ["-I", d.as_str()]))
                .collect();
            return consume(
                &modules,
                &args,
                &unit.identities,
                &unit.inputs,
                EntryTransforms { localize_blends: false, driver_inline: false },
            );
        }
        if let Some(ProgramKernel::HitProgramEval { tag }) = kernel {
            let unit = self
                .hit_eval_units
                .get(&tag)
                .expect("prepared secondary hit program unit");
            let mut modules = native::SOURCES.to_vec();
            for (name, source) in &unit.modules {
                if let Some(module) = modules.iter_mut().find(|(n, _)| *n == name) {
                    *module = (name, source);
                } else {
                    modules.push((name, source));
                }
            }
            if let Some(text) = text {
                modules.push((main, text));
            }
            let attributes = self.attributes;
            let mut defines = vec![
                "-DVORK_AOV_COUNT=0".to_owned(),
                "-DVORK_NO_IMPLICIT".to_owned(),
            ];
            if self.native_curves {
                defines.push("-DVORK_NATIVE_CURVES".to_owned());
                if metal {
                    defines.push("-DVORK_METAL_CURVES".to_owned());
                }
            } else {
                defines.push("-DVORK_NO_CURVES".to_owned());
            }
            if !self.procedural_hits {
                defines.push("-DVORK_NO_PROCEDURAL_HITS".to_owned());
            }
            if self.no_points {
                defines.push("-DVORK_NO_POINTS".to_owned());
            }
            if self.unit_ior {
                defines.push("-DVORK_UNIT_IOR".to_owned());
            }
            if self.no_gltf_tint {
                defines.push("-DVORK_NO_GLTF_TINT".to_owned());
            }
            if self.hit_attribute_table {
                defines.push("-DVORK_HIT_ATTRIBUTE_TABLE".to_owned());
            }
            if metal {
                defines.extend(crate::forward_variant::hit_kernel_registers("hit_program_eval", false));
            }
            if attributes > 0 {
                defines.push(format!("-DVORK_ATTRIBUTES={attributes}"));
            }
            let include: Vec<String> = unit.include.iter().map(|d| d.display().to_string()).collect();
            let args: Vec<&str> = ["-target", target]
                .into_iter()
                .chain(SLANG_FLAGS.iter().copied())
                .chain(flags.iter().copied())
                .chain(defines.iter().map(String::as_str))
                .chain(include.iter().flat_map(|d| ["-I", d.as_str()]))
                .collect();
            return consume(
                &modules,
                &args,
                &unit.identities,
                &unit.inputs,
                EntryTransforms { localize_blends: false, driver_inline: false },
            );
        }
        let compose = matches!(kernel, Some(ProgramKernel::Decoupled { stage: ShadeStage::Compose, .. }));
        let staged_path = matches!(inputs, ShaderInputs::StagedPath { .. });
        let path_environment = matches!(inputs, ShaderInputs::PathEnvironment);
        let path_inputs = staged_path || path_environment;
        let control_stage = matches!(entry.0, "controls_fs" | "transparent_controls_fs");
        let clay_geometry = self.object_grey && program.is_none()
            && matches!(main, "depth" | "decoupled_visibility" | "scene_controls");
        let selection = if path_environment || clay_geometry {
            EntryPrograms { table: None, primary: None, casters: None }
        } else {
            self.entry_programs(kernel, program, control_stage, ray_shadows)
        };
        let EntryPrograms {table: all_programs, primary, casters} = selection;
        let programs = selection.camera();
        let medium_bounds = match inputs { ShaderInputs::StagedPath { medium_bounds } => medium_bounds, _ => None };
        let path_medium = medium_bounds.map(|_| self.medium.as_ref().expect("installed path medium"));
        let material_callable = matches!(inputs, ShaderInputs::PathMaterialCallable);
        let medium_callable = matches!(inputs, ShaderInputs::PathMediumCallable { .. });
        let mut kernel_defines = vec![format!("-DVORK_AOV_COUNT={}", self.aov_count)];
        // Composition reads retained shading results. It does not trace
        // shadow connections or decode their candidates.
        if !compose {
            kernel_defines.push(format!("-DVORK_SHADOW_CAPACITY={}", self.shadow_capacity));
        }
        if !metal && main == "path_material" {
            kernel_defines.push("-DVORK_PATH_MATERIAL_COLORS".into());
        }
        if let Some(flag) = crate::forward_variant::raster_film_flag(main, Some(entry.0)) {
            kernel_defines.push(flag.into());
        }
        if self.object_grey && !path_inputs {
            kernel_defines.push("-DVORK_OBJECT_GREY".into());
        }
        if self.base_color_emission && !path_inputs {
            kernel_defines.push("-DVORK_SKIP_LIT".into());
        }
        if programs.is_some() {
            let outputs: &[&str] = match (main, entry.0) {
                ("program_depth", "depth_fs" | "masked_fs") | ("path_coverage", "path_coverage") =>
                    &["-DVORK_SELECT_OUTPUTS", "-DVORK_READ_geometry_opacity"],
                ("path_material", "path_material") if self.opacity_only =>
                    &["-DVORK_SELECT_OUTPUTS", "-DVORK_READ_geometry_opacity"],
                ("path_material", "path_material") if self.direct_emission_only =>
                    &["-DVORK_SELECT_OUTPUTS", "-DVORK_READ_base_color", "-DVORK_READ_emission_color", "-DVORK_READ_emission_luminance", "-DVORK_READ_geometry_opacity"],
                _ if self.object_grey && !path_inputs =>
                    &["-DVORK_SELECT_OUTPUTS", "-DVORK_READ_geometry_opacity"],
                _ if self.base_color_emission && !path_inputs =>
                    &["-DVORK_SELECT_OUTPUTS", "-DVORK_READ_base_color", "-DVORK_READ_emission_color", "-DVORK_READ_emission_luminance", "-DVORK_READ_geometry_opacity"],
                // pack_response consumes reflected and diffuse response, roughness
                // and normal. Emission contributes only to the discarded radiance.
                (_, "controls_fs" | "transparent_controls_fs") =>
                    &["-DVORK_SKIP_emission_color", "-DVORK_SKIP_emission_luminance"],
                _ => &[],
            };
            kernel_defines.extend(outputs.iter().map(|flag| (*flag).to_owned()));
        }
        if self.approximate_field_admission() && !staged_path {
            kernel_defines.push("-DVORK_APPROXIMATE_FIELD_ADMISSION".into());
        }
        if self.batch_shadow_domains {kernel_defines.push("-DVORK_BATCH_SHADOW_DOMAINS".into());}
        if path_stage_program(main) && self.queued && self.batch_shadow_domains {
            kernel_defines.push("-DVORK_STAGED_CAMERA".into());
        }
        if self.queued {
            kernel_defines.push("-DVORK_QUEUED_PATH".into());
        }
        // Reconstruct named inputs on demand from the immutable hit buffers.
        let raster_hit_attributes = (1..=4).contains(&self.attributes)
            && !self.field_controls && !self.procedural_hits
            // A shadow candidate can change the current hit before a later lighting
            // stage or lobe evaluates the original receiver again.
            // With multiple evaluators, reloading vertices in each material body
            // costs more than interpolating the shared hit once before dispatch.
            && self.programs.as_ref().is_none_or(|p| {
                p.camera.len() <= 1 && !p.capabilities.lit && !p.capabilities.lobes
            })
            && matches!(main, "gi_programs" | "reflections_programs" | "probe_programs");
        let camera_attribute_table = kernel.is_some_and(|kernel| self.packed_camera_attributes(kernel))
            && !self.software_raster && !self.field_controls;
        if self.hit_attribute_table || raster_hit_attributes || camera_attribute_table {
            kernel_defines.push("-DVORK_HIT_ATTRIBUTE_TABLE".into());
        }
        if camera_attribute_table {
            kernel_defines.push("-DVORK_CAMERA_ATTRIBUTE_TABLE".into());
        }
        if metal && matches!(kernel, Some(ProgramKernel::Decoupled { .. })) {
            kernel_defines.push(format!("-D{}", crate::camera_native::HIT_REGISTER_DEFINE));
        }
        if self.mesh_surface_calls {kernel_defines.push("-DVORK_MESH_SURFACE_CALLS".into());}
        if self.no_spatial_lighting && matches!(kernel,Some(ProgramKernel::Decoupled {..} | ProgramKernel::Reflections {..} | ProgramKernel::ReflectionsWavefront {..})) {
            kernel_defines.push("-DVORK_NO_SPATIAL_LIGHTING".into());
        }
        let wavefront_secondary = matches!(kernel, Some(ProgramKernel::GiWavefront { .. } | ProgramKernel::ReflectionsWavefront { .. }));
        let wavefront_shade = matches!(
            kernel,
            Some(
                ProgramKernel::GiWavefront { stage: crate::pipelines::GiStage::Shade, .. }
                    | ProgramKernel::ReflectionsWavefront { stage: crate::pipelines::ReflectionsStage::Shade, .. }
            )
        );
        if wavefront_secondary {
            kernel_defines.push("-DVORK_HIT_WAVEFRONT".into());
        }
        if wavefront_shade {
            kernel_defines.push("-DVORK_HIT_PREPARED".into());
        }
        if self.software_raster {kernel_defines.push("-DVORK_SOFTWARE_RASTER".into());}
        if self.program_trace {kernel_defines.push("-DVORK_PROGRAM_TRACE".into());}
        if self.program_trace && ((main=="program_depth" && entry.0=="masked_fs") || (self.software_raster && (matches!(main,"depth"|"decoupled_visibility"|"program_depth") || matches!(entry.0,"controls_fs"|"transparent_controls_fs")))) {
            kernel_defines.push("-DVORK_RAY_BINDING_GROUP=4".into());
            if metal {
                // Global/material buffers, fragment storage, and four fragment
                // geometry buffers precede visibility's retained shadow group.
                kernel_defines.extend(["-DVORK_RAY_SCENE_REGISTER=t17","-DVORK_RAY_ALPHA_REGISTER=t18","-DVORK_RAY_HITS_REGISTER=b19"].map(str::to_owned));
            }
        }
        if !self.field_controls && !self.path_fields && !staged_path {kernel_defines.push("-DVORK_NO_IMPLICIT".into());}
        if self.queued {kernel_defines.push("-DVORK_FIELD_OUTLINE".into());}
        if self.unit_ior {kernel_defines.push("-DVORK_UNIT_IOR".into());}
        if self.unit_boundary_ior {kernel_defines.push("-DVORK_UNIT_BOUNDARY_IOR".into());}
        if self.no_gltf_tint {kernel_defines.push("-DVORK_NO_GLTF_TINT".into());}
        if self.no_points {kernel_defines.push("-DVORK_NO_POINTS".into());}
        if self.native_curves {
            kernel_defines.push("-DVORK_NATIVE_CURVES".into());
            if metal { kernel_defines.push("-DVORK_METAL_CURVES".into()); }
        } else {
            // Curve hit records exist only for curve draws (rt::hit_record).
            kernel_defines.push("-DVORK_NO_CURVES".into());
        }
        if !self.procedural_hits {kernel_defines.push("-DVORK_NO_PROCEDURAL_HITS".into());}
        if !compose && self.no_shadow_containment {kernel_defines.push("-DVORK_NO_SHADOW_CONTAINMENT".into());}
        if !compose && !self.connection_transmission {kernel_defines.push("-DVORK_NO_CONNECTION_TRANSMISSION".into());}
        // Medium kernels already have their own outlining policy. Combining it
        // with field outlining makes the NVIDIA driver expand nested closures.
        if self.field_controls && self.medium.is_none() {kernel_defines.push("-DVORK_FIELD_OUTLINE".into());}
        if self.field_controls && matches!(entry.0,"controls_fs"|"transparent_controls_fs") {kernel_defines.push("-DVORK_IMPLICIT_CONTROLS".into());}
        #[cfg(any(test, feature="test-support"))]
        if staged_path {
            if let Ok(mode)=std::env::var("VORK_TEST_POISON_PATH_SAMPLE") {
                kernel_defines.push(format!("-DVORK_TEST_POISON_PATH_SAMPLE={}",if mode=="all" {2}else{1}));
            }
        }
        if let ShaderInputs::PathMediumCallable { motion_grids: true, dense_grids_only } = inputs {
            kernel_defines.push("-DVORK_VOLUME_MOTION=1".into());
            if dense_grids_only {
                kernel_defines.push("-DVORK_DENSE_GRIDS_ONLY=1".into());
            }
        }
        if let Some((count, native)) = medium_bounds.zip(path_medium) {
            if native.spatial_majorants {kernel_defines.push("-DVORK_SPATIAL_MAJORANTS".to_owned());}
            if native.local_lights {kernel_defines.push("-DVORK_MEDIUM_LOCAL_LIGHTS".into());}
            if native.punctual_lights {kernel_defines.push("-DVORK_MEDIUM_PUNCTUAL_LIGHTS".into());}
            if native.opaque_views {kernel_defines.push("-DVORK_OPAQUE_MEDIA_VIEWS".to_owned());}
            if native.convex {
                kernel_defines.push("-DVORK_MEDIUM_CONVEX".to_owned());
            }
            if let Some(limit)=native.work_limit {kernel_defines.push(format!("-DVORK_MEDIUM_WORK_LIMIT={limit}"));}
            if native.dense_grids_only {kernel_defines.push("-DVORK_DENSE_GRIDS_ONLY=1".to_owned());}
            if native.motion_grids {kernel_defines.push("-DVORK_VOLUME_MOTION=1".into());}
            if !native.homogeneous && !native.emission_free {kernel_defines.push("-DVORK_MEDIUM_EMISSION".to_owned());}
            if !native.homogeneous && native.finite_analytic && native.scattering_free && native.emission_free {kernel_defines.push("-DVORK_MEDIUM_ABSORPTION_ONLY".to_owned());}
            kernel_defines.extend(["-DVORK_PATH_MEDIA".to_owned(),format!("-DVORK_PATH_MEDIUM_BOUNDS={count}"),format!("-DVORK_PATH_HETEROGENEOUS={}",u8::from(!native.homogeneous))]);
        }
        // Secondary hits can reach every installed material. The same union
        // used by camera evaluators proves the shared film response absent.
        if self.surface_response.no_film()
            && (matches!(kernel, Some(ProgramKernel::Gi { .. } | ProgramKernel::Reflections { .. }))
                || wavefront_secondary
                || (control_stage && program.is_some()))
        {
            kernel_defines.push("-DVORK_NO_FILM".into());
        }
        if let Some(ProgramKernel::Decoupled {stage,features,boundaries,..})=kernel {
            if self.surface_response.no_film() && (stage.table() || stage.prepared() || matches!(stage,ShadeStage::EvaluateProgram(_))) {
                kernel_defines.push("-DVORK_NO_FILM".into());
            }
            if stage.prepared() || self.camera_consumers.get(&stage).is_some_and(|c| c.prepared_hybrid) {
                kernel_defines.push("-DVORK_CAMERA_PREPARED".into());
                if self.camera_consumers.get(&stage).is_some_and(|c| c.prepared_lobes) {
                    kernel_defines.push("-DVORK_CAMERA_PREPARED_LOBES".into());
                }
                if self.camera_consumers.get(&stage).is_some_and(|c| c.prepared_hair) {
                    kernel_defines.push("-DVORK_CAMERA_PREPARED_HAIR".into());
                }
            }
            if !metal {
                kernel_defines.extend(crate::camera_native::COMPILER_FLAGS.iter().map(|flag|(*flag).to_owned()));
            }
            kernel_defines.push(format!("-DVORK_REFRACTION_BOUNDARIES={boundaries}"));
            kernel_defines.push("-DVORK_CAMERA_SPLIT".into());
            if stage==ShadeStage::Compose {
                kernel_defines.push("-DVORK_COMPOSE_STORED".into());
                if self.ranked_coverage {
                    kernel_defines.push("-DVORK_RANKED_COVERAGE".into());
                }
                if self.opaque_camera_composition {
                    kernel_defines.push("-DVORK_CAMERA_OPAQUE_SLOTS".into());
                }
            }
            if self.opaque_camera_slots && matches!(stage, ShadeStage::Classify | ShadeStage::Scatter) {
                kernel_defines.push("-DVORK_CAMERA_OPAQUE_SLOTS".into());
            }
            if features & crate::forward_variant::FEATURE_RECEIVER_DIFFUSION!=0 {kernel_defines.push("-DVORK_RECEIVER_DIFFUSION".into());}
            if matches!(stage,ShadeStage::Index|ShadeStage::Classify|ShadeStage::Prefix|ShadeStage::Scatter) {kernel_defines.push("-DVORK_CAMERA_CLASSIFY".into());}
            if stage==ShadeStage::Compose {kernel_defines.push(NATIVE_OPTIMIZATION.to_owned());}
        }

        // Bound secondary material graphs at every quality. Keep O2 draft-only:
        // changing optimization changes final secondary sample results.
        let secondary_kernel = matches!(kernel, Some(ProgramKernel::Gi {..} | ProgramKernel::Reflections {..}))
            || wavefront_secondary;
        let probe_kernel = matches!(kernel, Some(ProgramKernel::Probes {..}));
        // Authored Metal hit kernels already have scene-specific cache keys.
        // Apply installed scene facts without making a new fixed recipe.
        let authored_metal_secondary = metal && secondary_kernel && (programs.is_some() || wavefront_secondary);
        let camera_evaluator = screen_camera_evaluator(kernel);
        let vulkan_lighting = !metal && (secondary_kernel || camera_evaluator);
        if (authored_metal_secondary || vulkan_lighting || (metal && camera_evaluator)) && self.area_spread == Some(false) {
            kernel_defines.push("-DVORK_NO_AREA_SPREAD".into());
        }
        if ((secondary_kernel && (!metal || authored_metal_secondary)) || camera_evaluator || (control_stage && program.is_some())) && !self.studio_lighting {
            kernel_defines.push("-DVORK_NO_STUDIO_LIGHTING".into());
        }
        if camera_evaluator && self.no_screen_refraction {
            kernel_defines.push("-DVORK_NO_SCREEN_REFRACTION".into());
        }
        if camera_evaluator && self.no_solid_transmission_bounces {
            kernel_defines.push("-DVORK_NO_SOLID_TRANSMISSION_BOUNCES".into());
        }
        if self.screen_solid_evaluate_o0(metal, blackwell_screen_solid_o0, ray_shadows, kernel) {
            kernel_defines.push("-O0".into());
        }
        let surface_outlining = !metal && !self.field_controls && self.medium.is_none() && secondary_kernel;
        // Camera kernels otherwise duplicate the implicit grid walk at every
        // classify/evaluate call site. Keep their existing Slang boundaries.
        let camera_outlining = !metal && matches!(kernel, Some(ProgramKernel::Decoupled {..}));
        let camera_slang_outlining = camera_outlining && !self.field_controls;
        if camera_slang_outlining { kernel_defines.push("-DVORK_CAMERA_SLANG_OUTLINE".into()); }
        let camera_dispatch_outlining = camera_outlining && self.medium.is_none()
            && self.ray_refraction && casters.is_none()
            && matches!(kernel,Some(ProgramKernel::Decoupled {
                stage:ShadeStage::Evaluate | ShadeStage::EvaluatePrepared | ShadeStage::EvaluateProgram(_), boundaries:1.., ..
            }));
        // Retain one surface-lighting body through Slang for camera receivers
        // too. For implicit refraction, keep that boundary through native
        // compilation like the field walk and material dispatch.
        let camera_surface_outlining = camera_outlining && self.medium.is_none()
            && (!self.field_controls || camera_dispatch_outlining)
            && matches!(kernel, Some(ProgramKernel::Decoupled {stage,..}) if stage.table() || stage.prepared() || matches!(stage,ShadeStage::EvaluateProgram(_)));
        let controls_outlining = !self.field_controls && self.medium.is_none() && control_stage && program.is_some();
        if surface_outlining || camera_surface_outlining || controls_outlining {kernel_defines.push("-DVORK_SURFACE_SLANG_OUTLINE".into());}
        let transport_outlining = path_inputs
            || surface_outlining;
        if transport_outlining || material_callable || medium_callable {
            if !metal && (staged_path || material_callable || medium_callable) {
                // Slang 2026.21 only appends -Xspirv-opt flags to its preset.
                // Select the empty preset to omit O2's early local promotion
                // and keep its later ssa-rewrite. SPIRV-Tools has no such preset.
                kernel_defines.push("-O0".into());
                for pass in include_str!("path_spirv_opt.txt").split_whitespace() {
                    kernel_defines.push("-Xspirv-opt".into());
                    kernel_defines.push(pass.into());
                }
            } else if path_inputs || medium_callable {
                kernel_defines.push(NATIVE_OPTIMIZATION.to_owned());
            }
        }
        if transport_outlining {
            kernel_defines.push("-DVORK_PATH_SLANG_OUTLINE".into());
        }
        if path_medium.is_some() || medium_callable {
            kernel_defines.extend(vork_slang::MEDIUM_FP_FLAGS.map(str::to_owned));
        }
        let mut program_modules = if wavefront_secondary {
            Vec::new()
        } else {
            programs.map_or_else(Vec::new, |p| p.modules.clone())
        };
        if staged_path {
            if let Some(p)=&self.propagation {
                kernel_defines.push("-DVORK_PROPAGATION".into());
                for module in &p.modules {
                    if !program_modules.iter().any(|(name,_)|name==&module.0) {program_modules.push(module.clone());}
                }
            }
        }
        let camera = self.camera.as_ref().filter(|_| path_inputs);
        if let Some(camera) = camera {
            kernel_defines.push("-DVORK_LIGHT_PATHS".into());
            for module in &camera.modules {
                if !program_modules.iter().any(|(name,_)|name==&module.0) {program_modules.push(module.clone());}
            }
        }

        if let Some(environment)=self.camera_environment(inputs) {
            kernel_defines.push("-DVORK_CAMERA_ENVIRONMENT".into());
            for module in &environment.modules {
                if !program_modules.iter().any(|(name,_)|name==&module.0) {program_modules.push(module.clone());}
            }
        }
        let full_candidates = self.full_candidate_inputs(all_programs.is_some_and(|p|p.capabilities.coverage || self.fibre));
        // Screen evaluators have no refraction transport. Their only secondary
        // consumer is a shadow candidate reaching a planned caster.
        let screen=!self.ray_refraction && screen_camera_evaluator(kernel);
        let secondary=entry.1=="compute" && !compose && !(screen && casters.is_none())
            && (self.ray_refraction || ray_shadows && full_candidates);
        // A secondary hit may call the same material under a different key.
        // Only an exclusively primary evaluator inherits the camera key's reads.
        if !secondary && !self.program_trace && primary.is_some() {
            if let Some(ProgramKernel::Decoupled { stage: ShadeStage::EvaluateProgram(_), features, .. }) = kernel {
                use crate::forward_variant::*;
                if features & FEATURE_SPECIALIZED != 0 {
                    // surface_response overwrites these outputs before any consumer
                    // sees them. The program can still read them to compute live fields.
                    for (feature, field) in [
                        (FEATURE_COAT, "coat_weight"),
                        (FEATURE_FUZZ, "fuzz_weight"),
                        (FEATURE_TINT, "specular_color"),
                        (FEATURE_ANISOTROPY, "specular_roughness_anisotropy"),
                        (FEATURE_COAT_ANISOTROPY, "coat_roughness_anisotropy"),
                        (FEATURE_FILM, "thin_film_weight"),
                        (FEATURE_WEIGHTED_IOR, "specular_weight"),
                    ] {
                        if features & feature == 0 {
                            kernel_defines.push(format!("-DVORK_SKIP_{field}"));
                        }
                    }
                }
            }
        }
        let extra_programs = casters.or(all_programs.filter(|_| primary.is_some() && secondary));
        // Keep the source of the lighting loops identical for entries without
        // a retained reader. Specializing a wider function later changed
        // Slang's inlining decisions even when it removed all ranking work.
        if (path_inputs || !self.base_color_emission) && [programs, extra_programs]
            .into_iter().flatten().any(|p| p.capabilities.lit_reads_direction)
        {
            kernel_defines.push("-DVORK_LIT_DIRECTION".into());
        }
        if let Some(extra) = extra_programs {
            for module in &extra.modules {
                if let Some(existing)=program_modules.iter_mut().find(|(name,_)|name==&module.0) {*existing=module.clone();} else {program_modules.push(module.clone());}
            }
        }
        let mut wavefront_extra_identities = std::collections::BTreeMap::new();
        let mut wavefront_extra_inputs = Vec::new();
        let mut wavefront_extra_includes: Vec<String> = Vec::new();
        if secondary_kernel && let Some(p) = programs {
            let (cov_type, cov, shadow_type, shadow) = self.secondary_hit_roles(p);
            let use_shadow = !wavefront_secondary || wavefront_shade;
            if wavefront_secondary && (cov_type == "Programs" || (use_shadow && shadow_type == "Programs")) {
                for module in &p.modules {
                    if !program_modules.iter().any(|(name, _)| name == &module.0) {
                        program_modules.push(module.clone());
                    }
                }
                wavefront_extra_identities.extend(p.identities.clone());
                wavefront_extra_inputs.extend(p.inputs.iter().cloned());
                wavefront_extra_includes.extend(p.include.iter().map(|d| d.display().to_string()));
            }
            for extra in cov.iter().chain(shadow.iter().filter(|_| use_shadow).map(Arc::as_ref)) {
                for module in &extra.modules {
                    if !program_modules.iter().any(|(name, _)| name == &module.0) {
                        program_modules.push(module.clone());
                    }
                }
                if wavefront_secondary {
                    wavefront_extra_identities.extend(extra.identities.clone());
                    wavefront_extra_inputs.extend(extra.inputs.iter().cloned());
                    wavefront_extra_includes.extend(extra.include.iter().map(|d| d.display().to_string()));
                }
            }
        }
        if camera_dispatch_outlining {
            // Lighting and the dielectric walk call the same tag switches.
            // Use their existing value ABI to keep one copy through Slang.
            // Implicit field kernels also keep those calls outlined for the driver.
            for (name, source) in &mut program_modules {
                if matches!(name.as_str(), "program_dispatch" | "lobe_dispatch" | "hair_dispatch"
                    | "primary_program_dispatch" | "primary_lobe_dispatch" | "primary_hair_dispatch") {
                    source.insert_str(0, "#define VORK_PATH_SLANG_OUTLINE\n");
                }
            }
        }
        // Secondary camera transport already receives CameraPrograms as P.
        // Shadow/probe candidate callbacks still import their shared dispatcher.
        let medium_sources=self.medium.as_ref().is_some_and(|m|m.mesh_sources);
        // Screen evaluators link no secondary material (#3723), but their ray
        // shadow candidates still read blocker attributes, transmission colour and the
        // absorption of the domain a connection starts in. That route reads the
        // installed hit tables through NoPrograms: the dispatcher stays out and
        // authored casters keep their table records.
        let screen_candidates=entry.1=="compute" && !self.ray_refraction && screen_camera_evaluator(kernel)
            && ray_shadows && self.full_candidate_inputs(false);
        let program_coverage = main != "path_coverage"
            && !wavefront_secondary
            && (screen_candidates || secondary && ray_shadows && (medium_sources || full_candidates));
        if let Some(p)=all_programs.filter(|_|program_coverage) {
            let p=casters.unwrap_or_else(|| if !self.connection_transmission && !medium_sources {p.for_coverage()} else {p});
            program_modules.push(("scene_programs".into(),p.code.replace("struct Programs :","struct ScenePrograms :")));
        }
        if program_coverage && all_programs.is_none() {
            program_modules.push(("scene_programs".into(), "import surface; typedef NoPrograms ScenePrograms;".into()));
        }
        if let Some(native)=path_medium {
            if programs.is_none() {program_modules.extend(programs::abi().native_modules());}
            program_modules.extend(native.modules.clone());
            program_modules.push(("path_medium_scene".into(),format!("import frame;\n{}",native.point)));
        }
        let camera_without_attributes = camera_attribute_table
            || kernel.is_some_and(|kernel| self.camera_without_attributes(kernel, ray_shadows));
        let attributes = if raster_hit_attributes || camera_without_attributes
            || (main == "decoupled_visibility" && matches!(entry.0, "fs" | "single_fs")) {
            0
        } else {
            self.attributes
        };
        let define = format!("-DVORK_ATTRIBUTES={attributes}");
        // Controls do not produce lighting; only compute consumers read probes.
        let probes = self.probes && entry.1 == "compute";
        // Secondary compute kernels own group 2; decoupled colour shares the
        // raster shadow group and reads the volume after its shadow entries.
        let fibre = self.fibre && main == "decoupled_programs";
        let fibre_binding="-DVORK_FIBRE_BINDING=4";
        let probe_binding = format!("-DVORK_PROBE_BINDING={}", if main == "decoupled_programs" { 9 } else { 0 });
        // Decoupled frame, sampling and record buffers precede probes.
        let probe_register: Option<u32> = if metal && probes {
            match main { "decoupled_programs" => Some(16), _ => None }
        } else {None};
        let denoise=self.denoise && matches!(entry.0,"controls_fs"|"transparent_controls_fs");
        let mut modules = native::SOURCES.to_vec();
        for (name, source) in &program_modules {
            if let Some(module)=modules.iter_mut().find(|(n,_)|*n==name) {*module=(name,source);} else {modules.push((name,source));}
        }
        if let Some(text) = text {
            modules.push((main, text));
        }
        let dependencies = if wavefront_secondary {
            None
        } else if casters.is_some() {
            primary
        } else if secondary {
            all_programs
        } else {
            programs
        };
        let mut include: Vec<String> = dependencies
            .map_or(&[][..], |p| &p.include[..])
            .iter()
            .map(|d| d.display().to_string())
            .collect();
        if !wavefront_extra_includes.is_empty() {
            include.extend(wavefront_extra_includes);
            include.sort();
            include.dedup();
        }
        if let Some(casters) = casters {
            include.extend(casters.include.iter().map(|p|p.display().to_string()));
            include.sort();
            include.dedup();
        }
        if let Some(environment)=self.camera_environment(inputs) {include.extend(environment.include.iter().map(|p|p.display().to_string()));}
        if let Some(p)=&self.propagation {include.extend(p.include.iter().map(|p|p.display().to_string()));}
        if let Some(camera)=&self.camera {include.extend(camera.include.iter().map(|p|p.display().to_string()));}
        if let Some(native)=path_medium {include.extend(native.includes.iter().map(|p|p.display().to_string()));}
        let query_defines:Vec<_> = if metal && entry.1=="vertex" {
            vec!["-DVORK_MATERIAL_WORDS_REGISTER=t3","-DVORK_FRAME_LIGHTS_REGISTER=t30","-DVORK_FRAME_CLUSTERS_REGISTER=b29","-DVORK_POINT_WORDS_REGISTER=t2"]
        }else{Vec::new()};
        let kernel_module = match main {
            "gi_programs" | "gi_wavefront_trace" | "gi_wavefront_shade" => "gi_ray",
            "reflections_programs" | "reflections_wavefront_trace" | "reflections_wavefront_shade" | "reflections_wavefront_continue" => "reflections_hits",
            "probe_programs" => "probe_update",
            _ => "",
        };
        let mut native_registers = if metal {
            crate::forward_variant::hit_kernel_registers(kernel_module,
                main == "probe_programs" || (self.probes && matches!(main,
                    "gi_programs" | "gi_wavefront_trace" | "gi_wavefront_shade"
                    | "reflections_programs" | "reflections_wavefront_trace" | "reflections_wavefront_shade"
                    | "reflections_wavefront_continue")))
        } else {Vec::new()};
        if metal && matches!(main, "path_raygen"|"path_coverage"|"path_material"|"path_camera_unit"|"path_environment_unit"|"path_propagation_unit") {
            native_registers=crate::forward_variant::hit_kernel_registers("path",false);
        }
        if let Some(first) = probe_register {
            native_registers.extend(crate::forward_variant::probe_registers(first));
        }
        let args: Vec<&str> = ["-target", target]
            .into_iter()
            .chain(SLANG_FLAGS.iter().copied())
            .chain(flags.iter().copied())
            .chain(native_registers.iter().map(String::as_str))
            .chain(program_coverage.then_some("-DVORK_PROGRAM_COVERAGE"))
            .chain(self.attribute_coverage.then_some("-DVORK_ATTRIBUTE_COVERAGE"))
            .chain(self.evaluated_coverage.then_some("-DVORK_EVALUATED_COVERAGE"))
            .chain(kernel_defines.iter().map(String::as_str))
            .chain(query_defines.iter().copied())

            .chain((ray_shadows || (main=="decoupled_programs" && self.ray_refraction && casters.is_none())).then_some("-DVORK_RAY_BINDINGS"))
            .chain((main=="decoupled_programs" && self.ray_refraction && casters.is_none()).then_some("-DVORK_RAY_REFRACTION"))
            .chain(denoise.then_some("-DVORK_DENOISE"))
            .chain(probes.then_some("-DVORK_PROBES"))
            .chain(fibre.then_some("-DVORK_FIBRE"))
            .chain(fibre.then_some(fibre_binding))
            .chain(probes.then_some(probe_binding.as_str()))
            .chain((self.attributes > 0 && !camera_without_attributes).then_some(define.as_str()))
            // Metal takes no array as a raster stage input (vertex attribute or
            // fragment varying): stream.slang then declares the attributes after
            // the eighth as separate members. Compute stages use Varying only in
            // thread-local storage, where Metal accepts arrays of any length.
            .chain((metal && entry.1 != "compute" && attributes > 8).then_some("-DVORK_STAGE_SCALARS"))
            .chain(include.iter().flat_map(|d| ["-I", d.as_str()]))
            .collect();
        let mut identities=dependencies.map(|p|p.identities.clone()).unwrap_or_default();
        identities.extend(wavefront_extra_identities);
        let inputs=dependencies.map(|p|p.inputs.as_slice()).unwrap_or(&[]);
        let wf_inputs;
        let inputs = if !wavefront_extra_inputs.is_empty() {
            wf_inputs = [inputs, wavefront_extra_inputs.as_slice()].concat();
            wf_inputs.as_slice()
        } else { inputs };
        let selected_inputs;
        let inputs = if let Some(casters) = casters {
            identities.extend(casters.identities.clone());
            selected_inputs = [inputs, casters.inputs.as_slice()].concat();
            selected_inputs.as_slice()
        } else { inputs };
        let combined;
        let inputs = if let Some(camera) = camera.filter(|camera| !camera.inputs.is_empty()) {
            combined = [inputs, camera.inputs.as_slice()].concat();
            combined.as_slice()
        } else { inputs };
        consume(&modules,&args,&identities,inputs,EntryTransforms {
            localize_blends:(transport_outlining || material_callable) && !metal,
            // Callable material helpers can otherwise retain a driver call that faults
            // on the first dense-grid lookup (the water table on an L4), and retained
            // OpFunction DontInline in probe trace compute shaders causes device loss
            // on NVIDIA Blackwell (issue #5865).
            driver_inline:(secondary_kernel || probe_kernel || entry.1=="callable" || self.field_controls || transport_outlining || camera_slang_outlining || controls_outlining)
                && !metal && !(camera_outlining && self.field_controls),
        })
    }

    pub(crate) fn secondary_hit_roles(
        &self,
        programs: &programs::Native,
    ) -> (&'static str, Option<programs::Native>, &'static str, Option<Arc<programs::Native>>) {
        let medium_sources = self.medium.as_ref().is_some_and(|m| m.mesh_sources);
        let (cov_type, cov_native) = if crate::proofs::Group::Coverage.disabled() {
            ("Programs", None)
        } else {
            let cov = programs.for_coverage();
            let retained = cov.retained_program_count();
            if retained == 0 {
                ("NoPrograms", None)
            } else if retained < programs.camera.len() {
                let mut prefixed = cov.clone();
                prefixed.prefix_modules("coverage_", Some("CoveragePrograms"));
                ("CoveragePrograms", Some(prefixed))
            } else {
                ("Programs", None)
            }
        };
        let (shadow_type, shadow_native) = if crate::proofs::Group::Coverage.disabled() || medium_sources {
            ("Programs", None)
        } else if !self.connection_transmission {
            (cov_type, None)
        } else {
            match &self.secondary_shadow_subset {
                Some(None) => ("NoPrograms", None),
                Some(Some(shadow)) => ("ShadowPrograms", Some(shadow.clone())),
                None => ("Programs", None),
            }
        };
        (cov_type, cov_native, shadow_type, shadow_native)
    }

    pub(crate) fn control_program(&self, id: u32) -> Option<&programs::Native> {
        self.control_programs
            .get(&id)
            .map(Arc::as_ref)
            .or_else(|| self.programs.as_deref().map(|p| &p.camera[id as usize - 1]))
    }

    fn entry_programs(&self, kernel: Option<crate::pipelines::ProgramKernel>, program: Option<u32>, control_stage: bool, ray_shadows: bool) -> EntryPrograms<'_> {
        use crate::pipelines::{ProgramKernel, ShadeStage};
        let table = self.table_programs(kernel,ray_shadows);
        let consumers = match kernel {
            Some(ProgramKernel::Decoupled { stage, .. }) => self.camera_consumers.get(&stage),
            _ => None,
        };
        let tag = program.or_else(|| match kernel {
            Some(ProgramKernel::Decoupled {stage: ShadeStage::EvaluateProgram(id), ..}) => Some(id),
            _ => None,
        });
        let primary = consumers.and_then(|c| c.primary.as_deref())
            .or_else(|| program.filter(|_| control_stage).and_then(|id| self.control_programs.get(&id).map(Arc::as_ref)))
            .or_else(|| tag.and_then(|id| table.map(|p| &p.camera[id as usize - 1])));
        let casters = consumers.and_then(|c| c.casters.as_deref());
        // The primary bin still supports its material. Screen transport and shadow
        // candidate admission consume the material table, including texture alpha.
        // Only ray shadow candidates that evaluate authored coverage link the
        // planned casters; every other screen evaluator keeps table-free inputs.
        if !self.ray_refraction && screen_camera_evaluator(kernel) {
            let primary = primary.filter(|source| self.needs_surface_program(source));
            let coverage = table.is_some_and(|p| p.capabilities.coverage || self.fibre);
            let casters = casters.filter(|_| ray_shadows && self.full_candidate_inputs(coverage));
            return EntryPrograms {table: table.filter(|_| casters.is_some()), primary, casters};
        }
        EntryPrograms {table, primary, casters}
    }

    pub(crate) fn needs_surface_program(&self, source: &programs::Native) -> bool {
        // Displacement retains the material tag and input words. Clay's
        // camera and guide shaders only need the surface for coverage, or
        // for a retained fibre or material AOV consumer.
        !self.object_grey || self.ray_refraction || self.fibre || self.aov_count != 0
            || source.capabilities.coverage
    }

    fn table_programs(&self,kernel:Option<crate::pipelines::ProgramKernel>,ray_shadows:bool)->Option<&programs::Native> {
        // Composition consumes stored closures and explicitly calls NoPrograms.
        // Do not import the scene dispatcher merely to define an unused type.
        if matches!(kernel,Some(crate::pipelines::ProgramKernel::Decoupled {stage:crate::pipelines::ShadeStage::Compose,..})) {return None;}
        if let Some(crate::pipelines::ProgramKernel::Decoupled {stage, ..}) = kernel {
            if let Some(table) = self.camera_consumers.get(&stage).and_then(|c| c.table.as_deref()) { return Some(table); }
        }
        let table=matches!(kernel,Some(crate::pipelines::ProgramKernel::Decoupled {stage,..}) if stage.table() || stage.prepared());
        self.programs.as_deref().filter(|_|!table || self.transport_programs(ray_shadows))
    }
    fn transport_programs(&self,ray_shadows:bool)->bool {
        self.programs.as_ref().is_some_and(|p|self.ray_refraction || ray_shadows && (p.capabilities.coverage || self.connection_transmission) || self.fibre)
    }


    fn slang_stage_for(&self, request: &Entry, ray_shadows: bool) -> vork_slang::compile_memory::SlangStage {
        let refractive = self.ray_refraction
            && self.entry_programs(request.kernel, request.program, false, ray_shadows).casters.is_none();
        request.slang_stage(refractive)
    }

    #[allow(clippy::too_many_arguments)]
    fn entry_key(&self,metal:bool,blackwell_screen_solid_o0:bool,ray_shadows:bool,request:&Entry,lookup_only:bool,cache:&dyn Fn(blake3::Hash)->PathBuf,prepared:&PreparedEntries)->anyhow::Result<blake3::Hash> {
        let slang_stage = self.slang_stage_for(request, ray_shadows);
        self.with_entry_inputs(metal,blackwell_screen_solid_o0,ray_shadows,&request.main,request.text.as_deref(),request.entry,ShaderInputs::General(request.kernel),request.program,|modules,args,identities,inputs,transforms| {
            let compiler=vork_slang::Compiler::discover();
            let identity=if lookup_only {
                // A scheduling lookup never compiles or prepares inputs; it admits the compiler,
                // which runs it only when the store has not seen this toolchain pass.
                // Unknown receipts are cold.
                programs::cached_native_input_identity(cache,&compiler,modules,&request.main,&[request.entry],args,identities,inputs)?
                    .context("native entry inputs have not been captured")?
            } else {
                // Registry lookup must validate external imports, too. Reuse the
                // existing resolver receipt; on a cold request capture inputs
                // without generating code or publishing a remembered pipeline.
                let (identity, snapshot)=programs::native_input_identity_with_work(cache,&compiler,modules,&request.main,&[request.entry],args,identities,inputs,slang_stage)?;
                let artifact = request.artifact_key(metal, transforms, &identity.identity);
                if let Some(snapshot)=snapshot.filter(|_|disk_cache::read(&cache(artifact)).is_none()) {
                    let path=programs::native_input_receipt_path(cache,&compiler,modules,&request.main,&[request.entry],args,identities,inputs)?;
                    prepared.lock().unwrap().insert(path,snapshot);
                }
                identity
            };
            if !lookup_only && let Some(inputs) = &self.installed_inputs {
                inputs.lock().unwrap().record(&identity)?;
            }
            Ok(request.artifact_key(metal, transforms, &identity.identity))
        })
    }

    /// Content-addressed key for a cold generated kernel without running `slangc`.
    /// Hashes the receipt path (compiler version, module names/sources, args,
    /// identities, inputs) plus target transforms so distinct scenes never collide.
    #[allow(clippy::too_many_arguments)]
    fn entry_provisional_key(&self, metal: bool, blackwell_screen_solid_o0: bool, ray_shadows: bool, request: &Entry, cache: &dyn Fn(blake3::Hash) -> PathBuf) -> anyhow::Result<blake3::Hash> {
        self.with_entry_inputs(metal, blackwell_screen_solid_o0, ray_shadows, &request.main, request.text.as_deref(), request.entry, ShaderInputs::General(request.kernel), request.program, |modules, args, identities, inputs, transforms| {
            let compiler = vork_slang::Compiler::discover();
            let receipt_path = programs::native_input_receipt_path(cache, &compiler, modules, &request.main, &[request.entry], args, identities, inputs)?;
            let mut hash = blake3::Hasher::new();
            hash.update(b"provisional-cold-v1");
            hash.update(receipt_path.to_string_lossy().as_bytes());
            Ok(request.artifact_key(metal, transforms, hash.finalize().as_bytes()))
        })
    }


}

/// A generated entry is shared by code generation and remembered-key lookup.
struct Entry {
    main:String,
    text:Option<String>,
    entry:(&'static str,&'static str),
    threads:(u32,u32,u32),
    kernel:Option<crate::pipelines::ProgramKernel>,
    program:Option<u32>,
    driver_stage:vork_slang::compile_memory::DriverStage,
}

impl Entry {
    fn driver_stage(&self) -> vork_slang::compile_memory::DriverStage {
        self.kernel
            .map(crate::pipelines::ProgramKernel::driver_stage)
            .unwrap_or(self.driver_stage)
    }

    fn slang_stage(&self, refractive: bool) -> vork_slang::compile_memory::SlangStage {
        self.kernel
            .map(|kernel| kernel.slang_stage(refractive))
            .unwrap_or(vork_slang::compile_memory::SlangStage::Default)
    }

    fn artifact_key(&self, metal: bool, transforms: EntryTransforms, inputs: &[u8]) -> blake3::Hash {
        let threads = if metal { self.threads } else { (0, 0, 0) };
        let mut hash = transforms.prefix(threads);
        hash.update(inputs);
        hash.finalize()
    }
}

enum ComputeModule<'a> {
    Shipped(&'static native::Compiled),
    Surface(&'static native::Compiled, Vec<(&'static str, crate::forward_variant::Capability)>),
    Generated(&'a SlangForward, Entry),
}

fn finish_path_unit(compiler: &vork_slang::Compiler, metal: bool, main: &str, code: Vec<u8>) -> anyhow::Result<Vec<u8>> {
    if !metal && main == "path_material" {
        compiler.compact_large_callable(code)
    } else {
        Ok(code)
    }
}

#[derive(Clone, Copy, serde::Serialize, serde::Deserialize)]
pub(crate) struct EntryTransforms {
    pub(crate) localize_blends:bool,
    pub(crate) driver_inline:bool,
}
impl EntryTransforms {
    pub(crate) fn prefix(self,threads:(u32,u32,u32))->blake3::Hasher {
        let mut hash=blake3::Hasher::new();
        hash.update(b"native-entry-transforms-v2");
        hash.update(&[u8::from(self.localize_blends),u8::from(self.driver_inline)]);
        for size in [threads.0,threads.1,threads.2] {hash.update(&size.to_le_bytes());}
        hash
    }
}

type PreparedEntries = Mutex<std::collections::HashMap<PathBuf,vork_slang::PreparedModules>>;

/// A retained capture has the same resolver validation as a disk receipt. It
/// remains usable when persistence is disabled or its receipt was evicted.
fn take_prepared(
    prepared:&PreparedEntries,
    path:&std::path::Path,inputs:&[vork_slang::InputIdentity],
)->Option<vork_slang::PreparedModules> {
    let snapshot=prepared.lock().unwrap().remove(path);
    snapshot.filter(|snapshot| {
        let identity=snapshot.receipt();
        identity.valid() && inputs.iter().all(|input|identity.verify(input).is_ok())
    })
}

/// NVIDIA Blackwell (`sm_120`, e.g. RTX 5090 / RTX PRO Blackwell) faults with
/// `VK_ERROR_DEVICE_LOST` (`INSTRUCTION_POINTER_UNKNOWN`) inside Vulkan
/// shadowless screen-refraction camera evaluation when solid transmission is
/// compiled under Slang `-O1`/`-O2`. Unaffected Vulkan adapters (L4, L40S,
/// RTX 4090 on the same 595.112.07 driver, AMD, Intel) and Metal keep shipped
/// `-O2` shaders and provisional fallbacks.
pub(crate) fn nvidia_blackwell_vulkan(info: &wgpu::AdapterInfo) -> bool {
    if info.backend != wgpu::Backend::Vulkan || info.vendor != crate::constants::NVIDIA_VENDOR_ID {
        return false;
    }
    // NVIDIA PCI device IDs: Ada Lovelace (AD102-AD107) ends at 0x28ff;
    // Blackwell (GB100/GB102/GB202/GB203/GB205/GB206/GB207/GB10) occupies
    // 0x2900..=0x2fff (e.g. RTX 5090 = 0x2b85, RTX PRO 6000 = 0x2bb5,
    // RTX 5080 = 0x2c02, RTX 5060 Ti = 0x2d04, RTX 5070 = 0x2f04).
    if info.device != 0 {
        if (0x2900..=0x2fff).contains(&info.device) {
            return true;
        }
        if info.device < 0x2900 {
            return false;
        }
    }
    is_blackwell_adapter_name(&info.name)
}

fn is_blackwell_adapter_name(name: &str) -> bool {
    if name.contains("Blackwell") {
        return true;
    }
    // Match GeForce RTX 5050..5090 without matching Ada workstation models
    // such as "RTX 5000 Ada Generation" or "RTX 500 Ada".
    let bytes = name.as_bytes();
    for (i, _) in name.match_indices("RTX 50") {
        let rest = &bytes[i + "RTX 50".len()..];
        if let [b'5'..=b'9', b'0', next @ ..] = rest
            && next.first().is_none_or(|b| !b.is_ascii_digit())
        {
            return true;
        }
    }
    false
}

impl SlangScene {
    /// NVIDIA Blackwell (sm_120, driver 595.112.07) faults with VK_ERROR_DEVICE_LOST
    /// (instruction fault, zero memory addresses) inside decoupled camera evaluation
    /// when screen refraction and solid transmission are compiled without ray shadow
    /// bindings under Slang -O1/-O2 SPIR-V optimization. Compiling that evaluation
    /// kernel at -O0 on affected Blackwell Vulkan adapters lets the driver backend
    /// optimize the clean SPIR-V directly without faulting, while unaffected Vulkan
    /// adapters keep shipped -O2 shaders and provisional fallbacks.
    pub(crate) fn screen_solid_evaluate_o0(
        &self,
        metal: bool,
        blackwell_screen_solid_o0: bool,
        ray_shadows: bool,
        kernel: Option<crate::pipelines::ProgramKernel>,
    ) -> bool {
        use crate::forward_variant::{FEATURE_SOLID_TRANSMISSION, FEATURE_SPECIALIZED};
        use crate::pipelines::{ProgramKernel, ShadeStage};
        !metal
            && blackwell_screen_solid_o0
            && !ray_shadows
            && !self.ray_refraction
            && !self.no_screen_refraction
            && matches!(
                kernel,
                Some(ProgramKernel::Decoupled {
                    stage: ShadeStage::Evaluate | ShadeStage::EvaluatePrepared | ShadeStage::EvaluateProgram(_),
                    features,
                    ..
                }) if features & FEATURE_SPECIALIZED == 0 || features & FEATURE_SOLID_TRANSMISSION != 0
            )
    }

    /// Scalar table candidates use the compact UV/alpha record. These inputs
    /// need the full hit resources, including an authored caster off camera.
    pub(crate) fn full_candidate_inputs(&self, program_coverage: bool) -> bool {
        self.connection_transmission || self.attribute_coverage || program_coverage
    }

    /// Match the installed hit and camera payloads to the resource interface of
    /// a shipped surface. Feature specialization happens after this succeeds.
    fn shipped_surface_interface(
        &self,
        kernel: crate::pipelines::ProgramKernel,
        metal: bool,
        blackwell_screen_solid_o0: bool,
        ray_shadows: bool,
    ) -> Option<(u32, bool)> {
        use crate::pipelines::ProgramKernel;
        if self.screen_solid_evaluate_o0(metal, blackwell_screen_solid_o0, ray_shadows, Some(kernel)) { return None; }
        // Shipped surface modules compile with -DVORK_NO_PROCEDURAL_HITS and
        // without -DVORK_NATIVE_CURVES, so any kernel that traces scene rays
        // when curves or procedural points are present must compile its scene
        // entry instead.
        if (self.procedural_hits || self.native_curves)
            && (ray_shadows
                || self.probes
                || !matches!(
                    kernel,
                    ProgramKernel::Decoupled {
                        stage: crate::pipelines::ShadeStage::Evaluate
                            | crate::pipelines::ShadeStage::EvaluateOpaque,
                        ..
                    }
                ))
        {
            return None;
        }
        // Shipped probe modules require VORK_PROBES and omit program ray traces,
        // attribute coverage, and clay overrides.
        if matches!(kernel, ProgramKernel::Probes { .. })
            && (!self.probes
                || self.program_trace
                || self.attribute_coverage
                || self.object_grey)
        {
            return None;
        }
        // The shipped secondary modules omit the studio rig.
        if self.studio_lighting && matches!(kernel, ProgramKernel::Gi { .. } | ProgramKernel::Reflections { .. }) {
            return None;
        }
        if self.software_raster && matches!(kernel,ProgramKernel::Decoupled {..}) {return None;}
        if self.ranked_coverage && matches!(kernel,ProgramKernel::Decoupled {stage:crate::pipelines::ShadeStage::Compose,..}) {return None;}
        if self.surface_coverage && matches!(kernel,crate::pipelines::ProgramKernel::Decoupled {..}) {return None;}
        if metal || self.evaluated_coverage || self.field_controls || (self.attributes != 0 && !self.packed_secondary_attributes(kernel)
                && !self.packed_camera_attributes(kernel) && !self.camera_without_attributes(kernel, ray_shadows)) || self.aov_count!=0
            || self.camera_environment(ShaderInputs::General(Some(kernel))).is_some() || self.fibre
            || !self.no_shadow_containment || self.connection_transmission && (self.programs.is_some() || !ray_shadows)
            || self.table_programs(Some(kernel),ray_shadows).is_some() {return None;}
        let boundaries=match kernel {ProgramKernel::Decoupled {boundaries,..}=>boundaries,_=>0};
        // Shared transport has no authored medium continuation. Keep those links
        // on their existing runtime path even when the active set fits one slot.
        if boundaries>1 || self.ray_refraction && self.medium.is_some() {return None;}
        // Setup warms refraction with probes. Keep non-probe refraction on its
        // established runtime executable: late-specialized native arithmetic can
        // perturb narrow glass highlights before denoising in that configuration.
        if self.ray_refraction && !self.probes {return None;}
        // Full candidate evaluation reads hit records installed for transmission.
        // No containment alone does not provide those records: an opaque scene
        // can have only compact alpha entries, whose hit address is NO_ALPHA.
        // Caster links force even opaque geometry through the candidate reader.
        let coverage=self.connection_transmission && self.no_shadow_containment && ray_shadows;
        Some((boundaries, coverage))
    }

    // The camera bins for table materials never read authored surface inputs.
    // Keep the full varying ABI when rays can call authored transport.
    fn camera_without_attributes(&self, kernel: crate::pipelines::ProgramKernel, ray_shadows: bool) -> bool {
        use crate::pipelines::ProgramKernel;
        match kernel {
            ProgramKernel::Decoupled { stage, .. } if stage.table() =>
                !self.camera_table_attributes && self.table_programs(Some(kernel), ray_shadows).is_none(),
            ProgramKernel::Decoupled { stage, .. } if stage.prepared() =>
                !self.attribute_coverage && self.camera_consumers.get(&stage).is_none_or(|c| c.casters.is_none())
                    && self.table_programs(Some(kernel), ray_shadows).is_none(),
            _ => false,
        }
    }

    fn packed_camera_attributes(&self, kernel: crate::pipelines::ProgramKernel) -> bool {
        use crate::pipelines::{ProgramKernel, ShadeStage};
        self.camera_table_attributes && !self.connection_transmission && !self.ray_refraction
            && !self.surface_coverage && !self.evaluated_coverage && !self.native_curves
            && !self.procedural_hits && !self.program_trace
            && matches!(kernel, ProgramKernel::Decoupled { stage: ShadeStage::EvaluateOpaque, .. })
    }

    fn packed_secondary_attributes(&self, kernel: crate::pipelines::ProgramKernel) -> bool {
        use crate::pipelines::ProgramKernel;
        self.attributes != 0 && self.surface_response.no_film()
            && !self.probes && !self.native_curves && !self.connection_transmission
            && !self.attribute_coverage && !self.surface_coverage && !self.program_trace
            && matches!(kernel, ProgramKernel::Gi { .. } | ProgramKernel::Reflections { .. })
    }
}

pub(crate) struct SlangForward {
    // Transfer cold registry captures to code generation; dropping a candidate
    // also drops snapshots for entries that will never be built.
    prepared: PreparedEntries,
    device: wgpu::Device,
    metal: bool,
    blackwell_screen_solid_o0: bool,
    check_only: bool,
    recipe_capture: Option<Arc<disk_cache::setup_recipes::Recorder>>,
    ray_shadows: bool,
    /// The camera vertex stage, shared by depth and forward (bit-identical depth).
    camera: wgpu::ShaderModule,
    single_depth: [wgpu::ShaderModule; 2],
    opaque_depth_fragment: Option<wgpu::ShaderModule>,
    masked_depth: OnceLock<wgpu::ShaderModule>,
    hashed_depth: OnceLock<wgpu::ShaderModule>,
    /// Decoupled visibility keys (decoupled_visibility.slang): vertex, double- and
    /// single-sided fragment, the alpha-tested vertex, then transparent draws' fragment lists.
    visibility: [wgpu::ShaderModule; 5],
    masked_visibility: OnceLock<wgpu::ShaderModule>,
    /// Shared geometry vertex stage for fibre captures.
    fibre_vertex: wgpu::ShaderModule,

    authored_coverage: Mutex<std::collections::HashMap<(u32,crate::pipelines::CoverageStage),Arc<OnceLock<wgpu::ShaderModule>>>>,
    fibre: [OnceLock<wgpu::ShaderModule>;crate::fibre_transport::Stage::ALL.len()],
    scene: SlangScene,
    authored_controls: Mutex<std::collections::HashMap<(ForwardKey,u32),Arc<OnceLock<wgpu::ShaderModule>>>>,
    /// One generic fragment module per controls stage and input width.
    generic: Mutex<std::collections::HashMap<(Stage, u32), Arc<OnceLock<wgpu::ShaderModule>>>>,
    /// Alternate embedded controls vertices, shared across fetch layouts and roles.
    embedded_vertices: Mutex<std::collections::HashMap<blake3::Hash, Arc<OnceLock<wgpu::ShaderModule>>>>,
    /// Disk-cache path for a variant's native code, by its module text.
    cache: Box<dyn Fn(blake3::Hash) -> PathBuf + Send + Sync>,
}

#[derive(Clone, Copy)]
enum ControlFragment {
    Generic(ForwardKey, u32, Option<&'static native::Compiled>),
    Program(ForwardKey, u32),
}

#[derive(Clone, Copy)]
enum GeometryStage<'a> {
    Stream(StreamStage<'a>),
    Embedded(&'static native::Compiled),
    Shipped(&'static native::Compiled, &'a wgpu::ShaderModule),
    Generated(&'static str, &'static str, &'a OnceLock<wgpu::ShaderModule>),
    Software(&'static str, &'static str, Option<&'a wgpu::ShaderModule>),
    Coverage {program:u32, stage:crate::pipelines::CoverageStage, entry:&'static str},
    Fibre(crate::fibre_transport::Stage),
    Control(ControlFragment),
}

impl GeometryStage<'_> {
    fn entry(self) -> &'static str {
        match self {
            Self::Stream(stage) => stage.entry,
            Self::Embedded(shader) | Self::Shipped(shader, _) => shader.entry,
            Self::Generated(_, entry, _) | Self::Software(_, entry, _) |
                Self::Coverage { entry, .. } => entry,
            Self::Fibre(stage) => stage.entry(),
            Self::Control(ControlFragment::Generic(_, _, Some(shader))) => shader.entry,
            Self::Control(ControlFragment::Generic(key, _, None) | ControlFragment::Program(key, _)) => key.entry().0,
        }
    }
}

/// The chosen stages supply the entry names, input keys and modules.
#[derive(Clone, Copy)]
pub(crate) struct GeometryStages<'a> {
    vertex: GeometryStage<'a>,
    fragment: Option<GeometryStage<'a>>,
}

impl GeometryStages<'_> {
    pub(crate) fn entries(self) -> (&'static str, Option<&'static str>) {
        (self.vertex.entry(), self.fragment.map(GeometryStage::entry))
    }
}

#[derive(Clone, Copy)]
struct StreamStage<'a> {
    main: &'static str,
    entry: &'static str,
    base: &'static native::Compiled,
    module: &'a wgpu::ShaderModule,
}

impl SlangForward {
    #[cfg(test)]
    pub(crate) fn native_triangle_closest(&self) -> bool {
        self.scene.native_triangle_closest
    }

    pub(crate) fn new(
        r: &crate::Renderer,
        ray_shadows: bool,
        scene: SlangScene,
    ) -> Self {
        let store = r.disk_cache.clone();
        let metal = r.adapter_info.backend == wgpu::Backend::Metal;
        let blackwell_screen_solid_o0 = nvidia_blackwell_vulkan(&r.adapter_info);
        let mut this = Self {
            prepared: Default::default(),
            device: r.device.clone(),
            check_only: r.check_only(),
            recipe_capture: r.recipe_capture.clone(),
            metal,
            blackwell_screen_solid_o0,
            ray_shadows,
            camera: native::shader_module(&r.device, &native::DEPTH_MAIN_VS),
            single_depth: [
                native::shader_module(&r.device, &native::DEPTH_OPAQUE_SINGLE_DEPTH_VS),
                native::shader_module(&r.device, &native::DEPTH_OPAQUE_SINGLE_DEPTH_FS),
            ],
            opaque_depth_fragment: (metal && !scene.software_raster)
                .then(|| native::shader_module(&r.device, &native::DEPTH_OPAQUE_DEPTH_FS)),
            masked_depth: OnceLock::new(),
            hashed_depth: OnceLock::new(),
            visibility: [
                native::shader_module(&r.device, &native::DECOUPLED_VISIBILITY_VS),
                native::shader_module(&r.device, &native::DECOUPLED_VISIBILITY_FS),
                native::shader_module(&r.device, &native::DECOUPLED_VISIBILITY_SINGLE_FS),
                native::shader_module(&r.device, &native::DECOUPLED_VISIBILITY_MASKED_VS),
                native::shader_module(&r.device, if scene.field_controls {&native::DECOUPLED_VISIBILITY_TRANSPARENT_FRAGMENTS_FS} else {&native::DECOUPLED_VISIBILITY_TRANSPARENT_TRIANGLES_FS}),
            ],
            masked_visibility: OnceLock::new(),
            fibre_vertex: native::shader_module(&r.device,&native::DEPTH_SHADOW_VS),
            authored_coverage:Default::default(),
            fibre:Default::default(),
            scene,
            authored_controls:Default::default(),
            generic: Default::default(),
            embedded_vertices: Default::default(),
            cache: Box::new(move |hash| store.path("slang-variant", 1, hash)),
        };
        let attributes=this.scene.attributes;
        if this.scene.software_raster {
            let compile=|module,entry| this.build_entry(&this.stream_entry(module,entry)).expect("compile software raster surface");
            let camera=compile("depth","main_vs");
            let opaque=compile("depth","software_depth_vs");
            let single=[opaque,compile("depth","software_single_depth_fs")];
            let visibility=[compile("decoupled_visibility","vs"),compile("decoupled_visibility","fs"),compile("decoupled_visibility","single_fs"),compile("decoupled_visibility","masked_vs"),compile("decoupled_visibility","transparent_fragments_fs")];
            this.camera=camera;this.single_depth=single;this.visibility=visibility;
        }
        if attributes > 0 && !this.scene.software_raster {
            let stream = |module, entry| {
                if let Some(shader)=this.stream_shader(module,entry) {
                    native::shader_module(&this.device,shader)
                } else {
                    this.build_entry(&this.stream_entry(module,entry)).expect("compile scene attribute stream")
                }
            };
            let camera=stream("depth","main_vs");
            let fibre_vertex=stream("depth","shadow_vs");
            let masked_vs=stream("decoupled_visibility","masked_vs");
            let transparent_fs=stream("decoupled_visibility",if this.scene.field_controls {"transparent_fragments_fs"} else {"transparent_triangles_fs"});
            let base_camera = std::mem::replace(&mut this.camera, camera);
            this.embedded_vertices.get_mut().unwrap().insert(
                native::DEPTH_MAIN_VS.input_key(metal),
                Arc::new(OnceLock::from(base_camera)),
            );
            this.fibre_vertex=fibre_vertex;
            this.visibility[3]=masked_vs;this.visibility[4]=transparent_fs;
        }
        this
    }
    fn generic(&self,key:ForwardKey,attributes:u32,shipped:Option<&'static native::Compiled>)->wgpu::ShaderModule {
        let slot = self.generic.lock().unwrap().entry((key.stage, attributes)).or_default().clone();
        slot.get_or_init(|| {
            if let Some(shader)=shipped {
                native::shader_module_for_stage(
                    &self.device,
                    shader,
                    vork_slang::compile_memory::DriverStage::Control,
                )
            } else {
                let request=self.control_entry(key,None);
                self.build_entry(&request).expect("compile scene attribute controls")
            }
        }).clone()
    }

    /// A coverage stage with the scene's programs: masked depth, masked shadow, or
    /// alpha-tested visibility keys (surface.slang program_covers).
    fn coverage_entry(&self, entry: &'static str, program:u32) -> Entry {
        let programs=&self.scene.programs.as_ref().unwrap().camera[program as usize-1];
        let (visibility,ret,body)=match entry {
            "depth_fs" => ("","void","v.primitive=primitive;let s=surface<Unspecialized,Programs>(v,front);if(s.discarded){discard;}"),
            "masked_fs" => ("import decoupled_fragments;","VisibilityOutput","return masked_visibility<Programs>(v,front,primitive);"),
            _ => unreachable!("unsupported coverage entry"),
        };
        let software_depth=self.scene.software_raster && entry=="depth_fs";
        let (visibility,ret,body)=if software_depth {("import software_surface;","float","v=software_surface(v.object,primitive,v.position,floor(v.position.xy)+sample_position,float2(0.));v.primitive=primitive;let s=surface<Unspecialized,Programs>(v,front);if(s.discarded){discard;}return v.position.z;")} else {(visibility,ret,body)};
        let sample=if software_depth {",float2 sample_position:SV_VulkanSamplePosition"} else {""};
        let target=if software_depth {" : SV_Depth"} else if matches!(ret,"void"|"VisibilityOutput") {""} else {" : SV_Target0"};
        let text=format!("import vork_constants;import frame;import stream;import material;import surface;import variant;import vork_shadow_coverage;{visibility}\n{}\n[shader(\"fragment\")] {ret} {entry}(Varying v,bool front:SV_IsFrontFace,uint primitive:SV_PrimitiveID{sample}){target} {{{body}}}",programs.code);
        let text=if self.scene.program_trace {format!("import vork_rays;\n{text}")} else {text};
        Entry {
            main:"program_depth".into(),
            text:Some(text),
            entry:(entry,"fragment"),
            threads:(0,0,0),
            kernel:None,
            program:Some(program),
            driver_stage:vork_slang::compile_memory::DriverStage::Standard,
        }
    }

    fn build_entry(&self, request: &Entry) -> anyhow::Result<wgpu::ShaderModule> {
        self.entry_module(request).map(|(module, _)| module)
    }

    fn entry_module(&self, request: &Entry) -> anyhow::Result<(wgpu::ShaderModule, Option<blake3::Hash>)> {
        let (main,text,entry,threads,kernel,program)=(&*request.main,request.text.as_deref(),request.entry,request.threads,request.kernel,request.program);
        let label=entry.0;
        let driver_stage = request.driver_stage();
        let slang_stage = self.scene.slang_stage_for(request, self.ray_shadows);
        // Authored stages and their effect proofs were validated before this
        // backend link. The check-only renderer cannot execute this module and
        // never writes a native artifact or marks a cache entry as compiled.
        if self.check_only && self.recipe_capture.is_none() {
            return Ok((native::module_with_stage(&self.device, label, None, Some(""), threads, driver_stage, wgpu::ShaderMathMode::Fast), None));
        }
        let diagnostic=kernel.and_then(crate::pipelines::ProgramKernel::camera_label);
        let label=diagnostic.as_deref().unwrap_or(label);
        self.scene.with_entry_inputs(self.metal,self.blackwell_screen_solid_o0,self.ray_shadows,main,text,entry,ShaderInputs::General(kernel),program,|modules,args,identities,inputs,transforms| {
        let math_mode = wgpu::ShaderMathMode::from_safe(vork_slang::metal_source::requests_safe_math(args));
        let compiler=vork_slang::Compiler::discover();
        // Embedded renderer modules and compiler inputs have a shader-only
        // content identity in the store, independent of host builds/devices.
        let artifact = |identity: &[u8]| (self.cache)(request.artifact_key(self.metal, transforms, identity));
        if self.recipe_capture.is_some() {
            let identity = programs::cached_native_input_identity(self.cache.as_ref(), &compiler, &modules,
                main, &[entry], &args, &identities, inputs)?.with_context(|| format!("missing prepared inputs for {label}"))?;
            let code = disk_cache::read(&artifact(&identity.identity)).with_context(|| format!("missing prepared raster module {label}"))?;
            let module = if self.metal {
                native::module_with_stage(&self.device, label, None, Some(std::str::from_utf8(&code)?), threads, driver_stage, math_mode)
            } else {
                native::module_with_stage(&self.device, label, Some(&code), None, (0, 0, 0), driver_stage, wgpu::ShaderMathMode::Fast)
            };
            let key = request.artifact_key(self.metal, transforms, &identity.identity);
            return Ok((module, Some(key)));
        }
        let receipt_path = programs::native_input_receipt_path(self.cache.as_ref(), &compiler, &modules, main, &[entry], &args, &identities, inputs)?;
        let (identity,prepared)=if let Some(snapshot)=take_prepared(&self.prepared,&receipt_path,inputs) {
            (snapshot.receipt(),Some(snapshot))
        } else {
            programs::native_input_identity_with_work(self.cache.as_ref(),&compiler,&modules,main,&[entry],&args,&identities,inputs,slang_stage)?
        };
        let expected = self.scene.installed_inputs.as_ref().map(|_| identity.identity.clone());
        let (code, installed_identity) = programs::native_code(identity, prepared, inputs, &receipt_path, artifact, || compiler.prepare_identified_modules_with_work(&modules, main, &[entry], &args, &identities, slang_stage), |prepared| {
            let start = std::time::Instant::now();
            if crate::setup_audit::enabled() && inputs.is_empty() && !args.contains(&"-I") {
                anyhow::bail!("fixed raster stage {label} requires Slang compilation");
            }
            let mut code = prepared.compile()?;
            crate::timing::creation(&self.device,label,"Slang",start.elapsed().as_secs_f64()*1000.,0.);
            if transforms.localize_blends {
                let start = std::time::Instant::now();
                let _event = vork_slang::progress::announce("SPIR-V optimization", label);
                code=compiler.localize_native_blends(&code)?;
                crate::timing::creation(&self.device,label,"SPIR-V optimization",start.elapsed().as_secs_f64()*1000.,0.);
            }
            if transforms.driver_inline {
                vork_slang::spirv::allow_driver_inlining(&mut code)?;
            }
            Ok(code)
        })?;
        if let Some(inputs) = &self.scene.installed_inputs {
            anyhow::ensure!(expected.as_deref() == Some(&installed_identity.identity),
                "native inputs for {label} changed after pipeline lookup; retry the command");
            inputs.lock().unwrap().record(&installed_identity)?;
        }
        let module = if self.metal {
            let source=String::from_utf8(code)?;
            vork_slang::metal_source::validate(&source)?;
            native::module_with_stage(&self.device, label, None, Some(&source), threads, driver_stage, math_mode)
        } else {
            native::module_with_stage(&self.device, label, Some(&code), None, (0, 0, 0), driver_stage, wgpu::ShaderMathMode::Fast)
        };
        if !inputs.is_empty() || args.contains(&"-I") {
            crate::setup_audit::scene_dependent(&self.device, &module);
        }
        let key = request.artifact_key(self.metal, transforms, &installed_identity.identity);
        Ok((module, Some(key)))
        })
    }

    fn camera_scalar_opaque(&self, kernel: ProgramKernel) -> bool {
        use crate::pipelines::ShadeStage;
        let hybrid = matches!(kernel, ProgramKernel::Decoupled { stage, .. }
            if self.scene.camera_consumers.get(&stage).is_some_and(|c| c.prepared_hybrid));
        !hybrid
            && matches!(kernel, ProgramKernel::Decoupled { stage: ShadeStage::EvaluateOpaque | ShadeStage::EvaluatePreparedOpaque, boundaries: 0, .. })
            && self.ray_shadows && self.scene.surface_coverage
            && !self.scene.connection_transmission && !self.scene.ray_refraction
            && !self.scene.attribute_coverage && !self.scene.evaluated_coverage
            && !self.scene.procedural_hits && !self.scene.native_curves
            && !self.scene.fibre && !self.scene.program_trace
            && self.scene.medium.is_none()
            && self.scene.entry_programs(Some(kernel), None, false, self.ray_shadows).casters.is_none()
    }

    fn camera_shipped(&self,kernel:crate::pipelines::ProgramKernel,allow_generic_table:bool)->Option<&'static native::Compiled> {
        use crate::pipelines::{ProgramKernel,ShadeStage};
        if self.scene.screen_solid_evaluate_o0(self.metal, self.blackwell_screen_solid_o0, self.ray_shadows, Some(kernel)) {
            return None;
        }
        let ProgramKernel::Decoupled {stage,features,boundaries,..}=kernel else {return None;};
        if self.scene.camera_consumers.get(&stage).is_some_and(|c| c.prepared_hybrid) {
            return None;
        }
        let table_or_prepared = stage.table() || stage.prepared();
        let scalar_screen_shadows = self.camera_scalar_opaque(kernel);
        if table_or_prepared && !scalar_screen_shadows
            && (!allow_generic_table || self.scene.transport_programs(self.ray_shadows)
                || self.scene.connection_transmission || boundaries > 0) {
            return None;
        }
        // Shipped camera evaluators compile with -DVORK_NO_PROCEDURAL_HITS and
        // without -DVORK_NATIVE_CURVES, so ray-tracing camera stages on scenes
        // with curves or procedural points must compile the scene entry instead.
        if table_or_prepared
            && (self.scene.procedural_hits || self.scene.native_curves)
            && (self.ray_shadows || self.scene.probes)
        {
            return None;
        }
        if !table_or_prepared && allow_generic_table { return None; }
        // Shipped camera kernels specialize for triangle-only scenes.
        // Prefix scans material counts and writes indirect dispatch arguments. Its inputs
        // are identical for field, software and triangle visibility producers.
        if stage!=ShadeStage::Prefix && (self.scene.software_raster || self.scene.field_controls) {return None;}
        if stage == ShadeStage::Compose && self.scene.attributes > crate::constants::PRECOMPILED_ATTRIBUTE_SLOTS as u32 {return None;}
        if self.scene.ranked_coverage && stage == ShadeStage::Compose { return None; }
        let image_composition = stage == ShadeStage::Compose && self.scene.environment.as_ref().is_some_and(|environment|
            environment.builtin_image
                && !self.scene.procedural_hits && !self.scene.native_curves
                && features & crate::forward_variant::FEATURE_RECEIVER_DIFFUSION == 0
        );
        // Shipped records carry no AOVs. Composition reads retained opacity,
        // and the screen evaluator reads scalar candidate coverage from
        // built-in material records, including texture and vertex alpha.
        if matches!(stage, ShadeStage::EvaluateOpaque | ShadeStage::Evaluate | ShadeStage::EvaluatePreparedOpaque | ShadeStage::EvaluatePrepared | ShadeStage::Compose)
            && (self.scene.aov_count != 0
                || self.scene.surface_coverage && !(stage == ShadeStage::Compose || scalar_screen_shadows)) {
            return None;
        }
        let name=match stage {
            ShadeStage::Index=>"index",
            ShadeStage::Classify if self.scene.opaque_camera_slots => "classify_opaque",
            ShadeStage::Scatter if self.scene.opaque_camera_slots => "scatter_opaque",
            ShadeStage::Classify=>"classify",ShadeStage::Prefix=>"prefix",ShadeStage::Scatter=>"scatter",
            ShadeStage::EvaluateOpaque if self.scene.packed_camera_attributes(kernel) => crate::camera_native::OPAQUE_ATTRIBUTES_ENTRY,
            ShadeStage::EvaluateOpaque | ShadeStage::Evaluate if self.scene.camera_table_attributes => return None,
            ShadeStage::EvaluateOpaque if scalar_screen_shadows => crate::camera_native::SCALAR_COVERAGE_ENTRY,
            ShadeStage::EvaluateOpaque=>"evaluate_opaque",ShadeStage::Evaluate=>"evaluate",
            ShadeStage::EvaluatePreparedOpaque
                if scalar_screen_shadows
                    && !self.scene.camera_consumers.get(&stage).is_some_and(|c| c.prepared_hair) =>
                crate::camera_native::PREPARED_OPAQUE_SCALAR_COVERAGE_ENTRY,
            ShadeStage::EvaluatePreparedOpaque => crate::camera_native::PREPARED_OPAQUE_ENTRY,
            ShadeStage::EvaluatePrepared => crate::camera_native::PREPARED_ENTRY,
            ShadeStage::PrepareProgram(_)|ShadeStage::EvaluateProgram(_)|ShadeStage::Occupancy|ShadeStage::Indirect=>return None,
            // The bundled image program and its decoder ship with the same
            // composition ABI. Image handles and camera transforms are frame data.
            ShadeStage::Compose if image_composition && self.scene.no_spatial_lighting => "combine_environment_unfiltered",
            ShadeStage::Compose if image_composition => "combine_environment",
            ShadeStage::Compose if self.scene.environment.is_some() => return None,
            ShadeStage::Compose if features & crate::forward_variant::FEATURE_RECEIVER_DIFFUSION!=0=>"combine_diffusion",
            ShadeStage::Compose if self.scene.centroid_composition=>"combine_centroid",
            ShadeStage::Compose if self.scene.opaque_camera_composition && self.scene.no_spatial_lighting
                && features & crate::forward_variant::FEATURE_RECORD_WORDS == 0 => "combine_opaque_color",
            ShadeStage::Compose if self.scene.opaque_camera_composition && self.scene.no_spatial_lighting => "combine_opaque_unfiltered",
            ShadeStage::Compose if self.scene.opaque_camera_composition => "combine_opaque",
            ShadeStage::Compose if self.scene.no_spatial_lighting=>"combine_unfiltered",
            ShadeStage::Compose=>"combine",
        };
        Some(native::CAMERAS.iter().find(|(r,n,_)|*r==u8::from(self.ray_shadows) && *n==name).unwrap().2)
    }
    /// Fixed classification, composition and table evaluation without authored shadow casters.
    fn camera_fixed(&self,kernel:crate::pipelines::ProgramKernel)->Option<&'static native::Compiled> {
        self.camera_shipped(kernel, false)
    }

    fn surface_fixed(&self,kernel:crate::pipelines::ProgramKernel)->Option<(&'static native::Compiled,Vec<(&'static str,crate::forward_variant::Capability)>)> {
        use crate::pipelines::{ProgramKernel,ShadeStage};
        use crate::surface_native::{SurfaceInterface, SurfaceKernel};
        if let ProgramKernel::Decoupled { stage, .. } = kernel
            && self.scene.camera_consumers.get(&stage).is_some_and(|c| c.prepared_hybrid)
        {
            return None;
        }
        let (boundaries, coverage) = self.scene.shipped_surface_interface(kernel, self.metal, self.blackwell_screen_solid_o0, self.ray_shadows)?;
        let (family,features,ray_shadows,subsurface,emitter_profiles)=match kernel {
            // The existing fixed probe entry owns the unspecialized zero key.
            ProgramKernel::Probes {features:0,..}=>return None,
            ProgramKernel::Gi {features,emitter_profiles} if self.scene.medium.is_none()=>(SurfaceKernel::Gi,features,false,false,emitter_profiles),
            ProgramKernel::Reflections {features,emitter_profiles} if self.scene.medium.is_none()=>(SurfaceKernel::Reflections,features,false,false,emitter_profiles),
            ProgramKernel::Probes {features,directional:true} if self.scene.medium.is_none()=>(SurfaceKernel::Directional,features,false,false,false),
            ProgramKernel::Probes {features,directional:false} if self.scene.medium.is_none()=>(SurfaceKernel::Probes,features,false,false,false),
            ProgramKernel::Decoupled {stage:ShadeStage::Evaluate|ShadeStage::EvaluateOpaque,features,subsurface,emitter_profiles,..}=>(SurfaceKernel::Evaluate,features,self.ray_shadows,subsurface,emitter_profiles),
            ProgramKernel::Decoupled {stage:ShadeStage::Indirect,features,subsurface,emitter_profiles,..}
                if self.scene.medium.is_none() && self.scene.probes && self.ray_shadows=>(SurfaceKernel::Indirect,features,self.ray_shadows,subsurface,emitter_profiles),
            ProgramKernel::Decoupled {stage:ShadeStage::Occupancy,features,subsurface,emitter_profiles,boundaries:1}
                if coverage=>(SurfaceKernel::Occupancy,features,self.ray_shadows,subsurface,emitter_profiles),
            _=>return None,
        };
        if subsurface && !self.ray_shadows {return None;}
        let interface = SurfaceInterface {
            family,
            rays: family.camera() && self.ray_shadows,
            probes: self.scene.probes,
            coverage,
            boundaries,
            packed_attributes: self.scene.packed_secondary_attributes(kernel)
                || self.scene.packed_camera_attributes(kernel),
        };
        let &(_, shader) = native::SURFACES.iter()
            .find(|(key, _)| *key == interface)
            .expect("shipped surface resource interface");
        Some((shader,crate::forward_variant::variant_capabilities(features,ray_shadows,subsurface,emitter_profiles)))
    }


    /// Each program owns its evaluation bin, so table slots hold only built-in
    /// materials: table camera stages take the scene's programs only when secondary
    /// transport (ray refraction, program shadow coverage, fibres) can reach one.
    /// Then no table kernel grows with the scene's program count.
    fn camera_entry(&self,kernel:crate::pipelines::ProgramKernel)->Entry {
        use crate::pipelines::{ProgramKernel,ShadeStage};
        if let ProgramKernel::Decoupled {stage,..}=kernel {
            if matches!(stage, ShadeStage::PrepareProgram(_)) {
                let unit = self.scene.camera_consumers.get(&stage)
                    .and_then(|c| c.primary.as_deref())
                    .expect("prepared camera program unit");
                return Entry {
                    main: "camera_program_eval_unit".into(),
                    text: Some(unit.code.clone()),
                    entry: ("camera_program_eval", "compute"),
                    threads: (vork_slang::registry::CAMERA_BIN_GROUP_WIDTH, 1, 1),
                    kernel: Some(kernel),
                    program: None,
                    driver_stage: kernel.driver_stage(),
                };
            }
            let fixed=match stage {
                ShadeStage::Index=>Some(("index","camera_index")),
                ShadeStage::Classify=>Some(("classify","camera_classify")),
                ShadeStage::Prefix=>Some(("prefix","camera_prefix")),
                ShadeStage::Scatter=>Some(("scatter","camera_scatter")),
                _=>None,
            };
            if let Some((stage,entry))=fixed {
                let source=crate::camera_native::entry_source(stage);
                return Entry {main:"camera_field_classification".into(),text:Some(source),entry:(entry,"compute"),threads:(8,8,1),kernel:Some(kernel),program:None,driver_stage:kernel.driver_stage()};
            }
        }
        let selection = self.scene.entry_programs(Some(kernel), None, false, self.ray_shadows);
        let narrow = selection.casters.is_some();
        let stage_kind = match kernel { ProgramKernel::Decoupled { stage, .. } => stage, _ => unreachable!() };
        let prepared_hybrid = self.scene.camera_consumers.get(&stage_kind).is_some_and(|c| c.prepared_hybrid);
        let uses_prepared = stage_kind.prepared() || prepared_hybrid;
        let camera = if uses_prepared { None } else { selection.camera() };
        let code=camera.map_or_else(String::new,|source|source.code.replace("struct Programs :","struct CameraPrograms :"));
        let secondary=selection.table.filter(|_|(selection.primary.is_some() || uses_prepared) && self.scene.ray_refraction && !narrow).map_or_else(String::new,|source|source.code.clone());
        let program=if uses_prepared {"PreparedCameraPrograms"} else if camera.is_some() {"CameraPrograms"} else {"NoPrograms"};
        let transport=if narrow {"NoPrograms"} else if secondary.is_empty() { if uses_prepared {"NoPrograms"} else {program} } else {"Programs"};
        let decode_table = if stage_kind.prepared() {
            false
        } else {
            !matches!(kernel,crate::pipelines::ProgramKernel::Decoupled {stage:crate::pipelines::ShadeStage::EvaluateProgram(_),..})
        };
        let compose=matches!(kernel,crate::pipelines::ProgramKernel::Decoupled {stage:crate::pipelines::ShadeStage::Compose,..});
        let occupancy=matches!(kernel,crate::pipelines::ProgramKernel::Decoupled {stage:crate::pipelines::ShadeStage::Occupancy,..});
        let indirect=matches!(kernel,crate::pipelines::ProgramKernel::Decoupled {stage:crate::pipelines::ShadeStage::Indirect,..});
        let (threads,call)=if occupancy {
            ((8,8,1),format!("prepare_refraction_occupancy<Key,{transport}>(gid);"))
        } else if indirect {
            ((vork_slang::registry::CAMERA_INDIRECT_GROUP,1,1),format!("indirect_material<Key,{program}>(gid);"))
        } else if compose {
            ((8,8,1),crate::camera_native::compose_body("Key", self.scene.opaque_camera_composition))
        } else {
            // Classification splits built-in slots by transparency. An authored bin
            // can also have one slot kind across all installed material records.
            let stage=match kernel {ProgramKernel::Decoupled {stage,..}=>stage,_=>unreachable!()};
            let kind=match stage {
                ShadeStage::Evaluate=>Some(true),
                ShadeStage::EvaluateOpaque|ShadeStage::EvaluatePreparedOpaque=>Some(false),
                _=>self.scene.camera_consumers.get(&stage).and_then(|c|c.primary_transparent),
            };
            let kind=kind.map_or(-1,i32::from);
            let primary=if uses_prepared { "PreparedCameraPrograms" } else if decode_table {"NoPrograms"} else {program};
            ((vork_slang::registry::CAMERA_BIN_GROUP_WIDTH,1,1),format!("evaluate_material<Key,{primary},{decode_table},{transport},{kind}>(gid);"))
        };
        let text=format!("import camera_config;import decoupled;import surface;import frame;\n{secondary}\n{code}\n[shader(\"compute\")][numthreads({},{},{})] void decoupled_programs(uint3 gid:SV_DispatchThreadID) {{{call}}}",threads.0,threads.1,threads.2);
        let text={
            let crate::pipelines::ProgramKernel::Decoupled {features,subsurface,emitter_profiles,..}=kernel else {unreachable!("camera program key")};
            crate::forward_variant::variant_module(features,self.ray_shadows,subsurface,emitter_profiles,None,&text)
        };
        Entry {main:"decoupled_programs".into(),text:Some(text),entry:("decoupled_programs","compute"),threads,kernel:Some(kernel),program:None,driver_stage:kernel.driver_stage()}
    }

    fn fibre_entry(&self,stage:crate::fibre_transport::Stage)->Entry {
        let programs=self.scene.programs.as_ref().expect("fibre entry needs compiled hair programs");
        let entry=stage.entry();
        let body:String=match stage {
            crate::fibre_transport::Stage::Accumulate=>"return fibre_accumulate<Programs>(v,front);".into(),
            crate::fibre_transport::Stage::Near=>"fibre_depth<Programs>(v,front);return uint2(v.object,uint(v.tangent_metadata.y));".into(),
            crate::fibre_transport::Stage::Far=>"fibre_depth<Programs>(v,front);".into(),
        };
        let result=match stage {
            crate::fibre_transport::Stage::Accumulate=>"float4",
            crate::fibre_transport::Stage::Near=>"uint2", _=>"void"};
        let semantic=if result!="void" {":SV_Target0"} else {""};
        let text=format!("import fibre_capture;\n{}\n[shader(\"fragment\")] {result} {entry}(Varying v,bool front:SV_IsFrontFace,uint primitive:SV_PrimitiveID,out float depth:SV_Depth) {semantic} {{v.primitive=primitive;depth=fibre_capture_depth(v);{body}}}",programs.code);
        Entry {main:"fibre_programs".into(),text:Some(text),entry:(entry,"fragment"),threads:(0,0,0),kernel:None,program:None,driver_stage:vork_slang::compile_memory::DriverStage::Standard}
    }

    fn control_entry(&self,key:ForwardKey,program:Option<u32>)->Entry {
        let source=program.and_then(|program|self.scene.control_program(program));
        Entry {main:if program.is_some() {key.name()} else {"scene_controls".into()},text:Some(key.module_with(source.map(|p|p.code.as_str()))),entry:key.entry(),threads:(0,0,0),kernel:None,program,driver_stage:vork_slang::compile_memory::DriverStage::Control}
    }

    fn generic_shader(&self,stage:Stage,attributes:u32)->Option<&'static native::Compiled> {
        native::CONTROL_GENERICS.iter().find(|&&(a,d,s,_)|!self.scene.software_raster && !self.scene.field_controls && a==attributes && d==self.scene.denoise && s==stage as usize).map(|v|v.3)
    }

    fn stream_key(&self,main:&str,entry:&'static str,base:&native::Compiled,lookup_only:bool)->anyhow::Result<blake3::Hash> {
        if self.scene.software_raster {
            if entry=="shadow_vs" {Ok(base.input_key(self.metal))}
            else {self.entry_key(&self.stream_entry(main,entry),lookup_only)}
        }
        else if self.scene.attributes==0 {Ok(base.input_key(self.metal))}
        else if let Some(shader)=self.stream_shader(main,entry) {Ok(shader.input_key(self.metal))}
        else {self.entry_key(&self.stream_entry(main,entry),lookup_only)}
    }
    fn camera_vertex(&self) -> StreamStage<'_> {
        StreamStage {main:"depth",entry:"main_vs",base:&native::DEPTH_MAIN_VS,module:&self.camera}
    }
    fn masked_vertex(&self) -> StreamStage<'_> {
        StreamStage {main:"decoupled_visibility",entry:"masked_vs",base:&native::DECOUPLED_VISIBILITY_MASKED_VS,module:&self.visibility[3]}
    }
    fn coverage_stages(&self,stage:crate::pipelines::CoverageStage)->(StreamStage<'_>, &'static str) {
        use crate::pipelines::CoverageStage;
        match stage {
            CoverageStage::Depth=>(self.camera_vertex(),"depth_fs"),
            CoverageStage::Visibility=>(self.masked_vertex(),"masked_fs"),
        }
    }
    fn transparent_fragment(&self)->StreamStage<'_> {
        let (entry,base)=if self.scene.field_controls || self.scene.software_raster {
            ("transparent_fragments_fs",&native::DECOUPLED_VISIBILITY_TRANSPARENT_FRAGMENTS_FS)
        } else {
            ("transparent_triangles_fs",&native::DECOUPLED_VISIBILITY_TRANSPARENT_TRIANGLES_FS)
        };
        StreamStage {main:"decoupled_visibility",entry,base,module:&self.visibility[4]}
    }
    fn stream_shader(&self,main:&str,entry:&str)->Option<&'static native::Compiled> {
        native::STREAMS.iter().find(|&&(a,m,e,_)|a==self.scene.attributes && m==main && e==entry).map(|v|v.3)
    }

    fn stream_entry(&self,main:&str,entry:&'static str)->Entry {
        Entry {main:main.into(),text:None,entry:(entry,if entry.ends_with("vs") {"vertex"} else {"fragment"}),threads:(0,0,0),kernel:None,program:None,driver_stage:vork_slang::compile_memory::DriverStage::Standard}
    }

    fn control_stages(&self,role:Role,attributes:u32)->(GeometryStage<'_>,ControlFragment) {
        let (stage,features,program)=match role {
            Role::Controls(features)=>(Stage::OpaqueControls,features,None),
            Role::TransparentControls(features)=>(Stage::Controls,features,None),
            Role::ProgramControls {program,features,transparent}=>
                (if transparent {Stage::Controls} else {Stage::OpaqueControls},features,Some(program)),
            _=>unreachable!("expected a controls role"),
        };
        let key=ForwardKey::new(stage,features);
        let program = program.filter(|&id| {
            self.scene.control_program(id).is_some_and(|source| self.scene.needs_surface_program(source))
        });
        let fragment=match program {
            Some(program)=>ControlFragment::Program(key,program),
            None=>ControlFragment::Generic(ForwardKey::generic(stage),attributes,self.generic_shader(stage,attributes)),
        };
        let vertex = if attributes == self.scene.attributes {
            GeometryStage::Stream(self.camera_vertex())
        } else {
            let shader = if attributes == 0 { &native::DEPTH_MAIN_VS } else {
                native::STREAMS.iter().find(|&&(count, module, entry, _)|
                    count == attributes && module == "depth" && entry == "main_vs").unwrap().3
            };
            GeometryStage::Embedded(shader)
        };
        (vertex,fragment)
    }
    fn control_module(&self,fragment:ControlFragment)->anyhow::Result<wgpu::ShaderModule> {
        match fragment {
            ControlFragment::Generic(key,attributes,shipped)=>Ok(self.generic(key,attributes,shipped)),
            ControlFragment::Program(key,program)=> {
                let slot=self.authored_controls.lock().unwrap().entry((key,program)).or_default().clone();
                try_init(&slot,||self.build_entry(&self.control_entry(key,Some(program)))).cloned()
            }
        }
    }
    fn control_key(&self,fragment:ControlFragment,lookup_only:bool)->anyhow::Result<blake3::Hash> {
        match fragment {
            ControlFragment::Generic(_,_,Some(shader))=>Ok(shader.input_key(self.metal)),
            ControlFragment::Generic(key,_,None)=>self.entry_key(&self.control_entry(key,None),lookup_only),
            ControlFragment::Program(key,program)=>self.entry_key(&self.control_entry(key,Some(program)),lookup_only),
        }
    }

    pub(crate) fn geometry_stages(&self, (layout, role): GeometryKey) -> GeometryStages<'_> {
        use GeometryStage::*;
        let (vertex, fragment) = match role {
            Role::OpaqueDepth if self.scene.software_raster=>(
                Software("depth","software_depth_vs",Some(&self.single_depth[0])),Some(Software("depth","software_depth_fs",None))),
            Role::OpaqueDepth=>(
                Shipped(&native::DEPTH_OPAQUE_SINGLE_DEPTH_VS,&self.single_depth[0]),
                self.opaque_depth_fragment.as_ref().map(|module| Shipped(&native::DEPTH_OPAQUE_DEPTH_FS,module))),
            Role::OpaqueSingleDepth if self.scene.software_raster=>(
                Software("depth","software_depth_vs",Some(&self.single_depth[0])),
                Some(Software("depth","software_single_depth_fs",Some(&self.single_depth[1])))),
            Role::OpaqueSingleDepth=>(Shipped(&native::DEPTH_OPAQUE_SINGLE_DEPTH_VS,&self.single_depth[0]),
                Some(Shipped(&native::DEPTH_OPAQUE_SINGLE_DEPTH_FS,&self.single_depth[1]))),
            Role::Visibility|Role::VisibilitySingle=> {
                let (entry,shader,module)=if role==Role::Visibility {("fs",&native::DECOUPLED_VISIBILITY_FS,&self.visibility[1])}
                    else {("single_fs",&native::DECOUPLED_VISIBILITY_SINGLE_FS,&self.visibility[2])};
                if self.scene.software_raster {
                    (Software("decoupled_visibility","vs",Some(&self.visibility[0])),Some(Software("decoupled_visibility",entry,Some(module))))
                } else {
                    (Shipped(&native::DECOUPLED_VISIBILITY_VS,&self.visibility[0]),Some(Shipped(shader,module)))
                }
            }
            Role::MaskedDepth {hashed}=>{
                let (entry,module)=if hashed {("hashed_depth_fs",&self.hashed_depth)} else {("depth_fs",&self.masked_depth)};
                (Stream(self.camera_vertex()),Some(Generated("depth",entry,module)))
            }
            Role::VisibilityMasked=>(Stream(self.masked_vertex()),Some(Generated("decoupled_visibility","masked_fs",&self.masked_visibility))),
            Role::TransparentFragments=>(Stream(self.masked_vertex()),Some(Stream(self.transparent_fragment()))),
            Role::ProgramCoverage {program,stage}=> {
                let (vertex,entry)=self.coverage_stages(stage);
                (Stream(vertex),Some(Coverage {program,stage,entry}))
            }
            Role::Fibre(stage)=>(Stream(StreamStage {main:"depth",entry:"shadow_vs",base:&native::DEPTH_SHADOW_VS,module:&self.fibre_vertex}),Some(Fibre(stage))),
            Role::Controls(_)|Role::TransparentControls(_)|Role::ProgramControls {..}=> {
                let (vertex,fragment)=self.control_stages(role,u32::from(layout.custom));
                (vertex,Some(Control(fragment)))
            }
        };
        GeometryStages { vertex, fragment }
    }
    fn geometry_stage_key(&self,stage:GeometryStage<'_>,lookup_only:bool)->anyhow::Result<blake3::Hash> {
        use GeometryStage::*;
        match stage {
            Stream(s)=>self.stream_key(s.main,s.entry,s.base,lookup_only),
            Embedded(shader)|Shipped(shader,_)=>Ok(shader.input_key(self.metal)),
            Generated(main,entry,_)|Software(main,entry,_)=>self.entry_key(&self.stream_entry(main,entry),lookup_only),
            Coverage {program,entry,..}=>self.entry_key(&self.coverage_entry(entry,program),lookup_only),
            Fibre(stage)=>self.entry_key(&self.fibre_entry(stage),lookup_only),
            Control(fragment)=>self.control_key(fragment,lookup_only),
        }
    }
    fn geometry_module(&self,stage:GeometryStage<'_>)->anyhow::Result<wgpu::ShaderModule> {
        use GeometryStage::*;
        match stage {
            Stream(s)=>Ok(s.module.clone()),
            Embedded(shader) => {
                let slot = self.embedded_vertices.lock().unwrap()
                    .entry(shader.input_key(self.metal)).or_default().clone();
                Ok(slot.get_or_init(|| native::shader_module(&self.device, shader)).clone())
            }
            Shipped(_,module)|Software(_,_,Some(module))=>Ok(module.clone()),
            Generated(main,entry,module)=>try_init(module,||self.build_entry(&self.stream_entry(main,entry))).cloned(),
            Software(main,entry,None)=>self.build_entry(&self.stream_entry(main,entry)),
            Coverage {program,stage,entry}=> {
                let slot=self.authored_coverage.lock().unwrap().entry((program,stage)).or_default().clone();
                try_init(&slot,||self.build_entry(&self.coverage_entry(entry,program))).cloned()
            }
            Fibre(stage)=>try_init(&self.fibre[stage.index()],||self.build_entry(&self.fibre_entry(stage))).cloned(),
            Control(fragment)=>self.control_module(fragment),
        }
    }

}

impl SlangForward {
    pub(crate) fn has_shipped_controls(&self, transparent: bool, attributes: u32) -> bool {
        let stage = if transparent { Stage::Controls } else { Stage::OpaqueControls };
        self.generic_shader(stage, attributes).is_some()
    }

    fn geometry_stage_provisional_key(&self, stage: GeometryStage<'_>) -> anyhow::Result<blake3::Hash> {
        use GeometryStage::*;
        match stage {
            Coverage { program, entry, .. } => self.entry_provisional_key(&self.coverage_entry(entry, program)),
            Control(ControlFragment::Program(key, program)) => self.entry_provisional_key(&self.control_entry(key, Some(program))),
            Control(ControlFragment::Generic(key, _, None)) => self.entry_provisional_key(&self.control_entry(key, None)),
            other => self.geometry_stage_key(other, true).or_else(|_| match other {
                Generated(main, entry, _) | Software(main, entry, _) => self.entry_provisional_key(&self.stream_entry(main, entry)),
                Stream(s) => self.entry_provisional_key(&self.stream_entry(s.main, s.entry)),
                Fibre(stage) => self.entry_provisional_key(&self.fibre_entry(stage)),
                _ => self.geometry_stage_key(other, false),
            }),
        }
    }

    pub(crate) fn geometry_provisional_input_key(&self, stages: GeometryStages<'_>) -> anyhow::Result<blake3::Hash> {
        let GeometryStages { vertex, fragment } = stages;
        let mut hash = blake3::Hasher::new();
        hash.update(self.geometry_stage_provisional_key(vertex)?.as_bytes());
        if let Some(fragment) = fragment {
            hash.update(self.geometry_stage_provisional_key(fragment)?.as_bytes());
        }
        Ok(hash.finalize())
    }

    pub(crate) fn geometry_input_key(&self, stages: GeometryStages<'_>, lookup_only: bool) -> anyhow::Result<blake3::Hash> {
        let GeometryStages { vertex, fragment } = stages;
        let mut hash=blake3::Hasher::new();
        hash.update(self.geometry_stage_key(vertex,lookup_only)?.as_bytes());
        if let Some(fragment)=fragment {hash.update(self.geometry_stage_key(fragment,lookup_only)?.as_bytes());}
        Ok(hash.finalize())
    }
    #[cfg(test)]
    pub(crate) fn kernel_input_key(&self,kernel:crate::pipelines::ProgramKernel,lookup_only:bool)->anyhow::Result<blake3::Hash> {
        self.compute_program(kernel).input_key(lookup_only)
    }
    pub(crate) fn geometry_modules(&self, stages: GeometryStages<'_>) -> anyhow::Result<[wgpu::ShaderModule; 2]> {
        let GeometryStages { vertex, fragment } = stages;
        let vertex=self.geometry_module(vertex)?;
        // The pipeline builder ignores the second slot for position-only depth.
        let fragment=match fragment {Some(stage)=>self.geometry_module(stage)?,None=>vertex.clone()};
        Ok([vertex,fragment])
    }
    pub(crate) fn camera_generic(&self, kernel: crate::pipelines::ProgramKernel) -> Option<&'static native::Compiled> {
        self.camera_shipped(kernel,true)
    }
    /// Shipped table evaluator or composition kernel that can stand in for a
    /// cold camera stage while the real authored or specialized kernel compiles
    /// in the background. Authored materials carry OpenPBR defaults in
    /// `MaterialRecord`, so `NoPrograms` renders them cleanly as a clay
    /// fallback until the real shader swaps in.
    pub(crate) fn camera_provisional_fallback(&self, kernel: crate::pipelines::ProgramKernel) -> Option<&'static native::Compiled> {
        use crate::pipelines::{ProgramKernel, ShadeStage};
        let ProgramKernel::Decoupled { stage, features, .. } = kernel else { return None; };
        if self.scene.software_raster || self.scene.field_controls || self.scene.program_trace
            || self.scene.aov_count != 0 || self.scene.native_curves
        {
            return None;
        }
        if stage == ShadeStage::Compose {
            if self.scene.ranked_coverage {
                return None;
            }
            let image_composition = self.scene.environment.as_ref().is_some_and(|environment| {
                environment.builtin_image
                    && !self.scene.procedural_hits
                    && features & crate::forward_variant::FEATURE_RECEIVER_DIFFUSION == 0
            });
            let name = if image_composition {
                "combine_environment_unfiltered"
            } else if self.scene.opaque_camera_composition {
                "combine_opaque_unfiltered"
            } else {
                "combine_unfiltered"
            };
            return native::CAMERAS.iter()
                .find(|(r, n, _)| *r == u8::from(self.ray_shadows) && *n == name)
                .map(|(_, _, shader)| *shader);
        }
        if self.scene.screen_solid_evaluate_o0(self.metal, self.blackwell_screen_solid_o0, self.ray_shadows, Some(kernel)) {
            return None;
        }
        let opaque_bin = match stage {
            ShadeStage::EvaluateOpaque | ShadeStage::EvaluatePreparedOpaque => true,
            ShadeStage::Evaluate | ShadeStage::EvaluatePrepared => false,
            ShadeStage::EvaluateProgram(_) => {
                self.scene.camera_consumers.get(&stage).and_then(|c| c.primary_transparent) == Some(false)
            }
            _ => return None,
        };
        let name = if self.ray_shadows {
            if self.scene.connection_transmission {
                // Every shipped evaluate* kernel defines VORK_NO_CONNECTION_TRANSMISSION
                // so plain `vork setup` stays free of the slow transmissive ray-shadow
                // mega-shader. Scenes with transmissive shadow blockers compile their
                // exact evaluator directly (while PrepareProgram still defers to clay
                // defaults via zeroed camera_surface_transfer).
                return None;
            }
            // SetupTier::Common warms the unified scalar-coverage evaluator
            // (`primary_transparent = -1`), which serves both opaque and
            // transparent/mixed provisional bins without duplicating a ~100s shader.
            crate::camera_native::SCALAR_COVERAGE_ENTRY
        } else if opaque_bin {
            "evaluate_opaque"
        } else {
            "evaluate"
        };
        native::CAMERAS.iter()
            .find(|(r, n, _)| *r == u8::from(self.ray_shadows) && *n == name)
            .map(|(_, _, shader)| *shader)
    }
    pub(crate) fn constants(&self, key: GeometryKey) -> Vec<(&'static str, f64)> {
        match key.1 {
            Role::Fibre(_) | Role::ProgramCoverage {..} => Vec::new(),

            Role::OpaqueDepth
            | Role::OpaqueSingleDepth
            | Role::Visibility
            | Role::VisibilitySingle
            | Role::VisibilityMasked
            | Role::TransparentFragments
            | Role::MaskedDepth {..}
            | Role::ProgramControls {..}
            | Role::Controls(_)
            | Role::TransparentControls(_) => Vec::new(),
        }
    }
}

impl SlangForward {
    fn probe_fixed(&self, kernel: crate::pipelines::ProgramKernel) -> Option<&'static native::Compiled> {
        if let crate::pipelines::ProgramKernel::Probes { features: 0, directional } = kernel
            && self.scene.medium.is_none()
            && self.scene.programs.is_none()
            && self.scene.attributes == 0
            && !self.scene.native_curves
            && !self.scene.procedural_hits
            && !self.scene.program_trace
            && !self.scene.attribute_coverage
            && !self.scene.evaluated_coverage
            && !self.scene.object_grey
            && !self.scene.approximate_field_admission()
            && self.scene.shadow_capacity <= 1
        {
            Some(if directional { &native::PROBE_UPDATE_DIRECTIONAL_TRACE } else { &native::PROBE_UPDATE_TRACE })
        } else {
            None
        }
    }

    fn hit_entry(&self,kernel:crate::pipelines::ProgramKernel)->Entry {
        use crate::pipelines::{GiStage, ProgramKernel, ReflectionsStage};
        if let ProgramKernel::HitProgramEval { tag } = kernel {
            let unit = self
                .scene
                .hit_eval_units
                .get(&tag)
                .expect("prepared secondary hit program unit");
            return Entry {
                main: "hit_program_eval_unit".into(),
                text: Some(unit.code.clone()),
                entry: ("hit_program_eval", "compute"),
                threads: (64, 1, 1),
                kernel: Some(kernel),
                program: None,
                driver_stage: kernel.driver_stage(),
            };
        }
        if let ProgramKernel::GiWavefront { stage, features, emitter_profiles } = kernel {
            let (entry_name, threads, call, needs_prepared, needs_shadow) = match stage {
                GiStage::Trace => ("gi_wavefront_trace", native::GI_RAY_COMPUTE.threads, "gi_trace<Key,", false, false),
                GiStage::Shade => ("gi_wavefront_shade", (64, 1, 1), "gi_shade<Key,PreparedHitPrograms,", true, true),
            };
            let mut code = String::new();
            if needs_prepared {
                code.push_str(&crate::programs::hit_prepared_programs_source(
                    self.scene.hit_prepared_hair,
                    self.scene.hit_prepared_physical_hair,
                ));
            }
            let type_args = if let Some(p) = self.scene.programs.as_deref() {
                let (cov_type, cov_native, shadow_type, shadow_native) = self.scene.secondary_hit_roles(p);
                if cov_type == "Programs" || (needs_shadow && shadow_type == "Programs") {
                    code.push('\n');
                    code.push_str(&p.code);
                }
                if let Some(cov) = &cov_native {
                    code.push('\n');
                    code.push_str(&cov.code);
                }
                if needs_shadow {
                    if let Some(shadow) = &shadow_native {
                        code.push('\n');
                        code.push_str(&shadow.code);
                    }
                    format!("{cov_type},{shadow_type}>")
                } else {
                    format!("{cov_type}>")
                }
            } else if needs_shadow {
                "NoPrograms,NoPrograms>".to_owned()
            } else {
                "NoPrograms>".to_owned()
            };
            let text = format!(
                "// Generated by slang_forward.rs: wavefront GI stage {entry_name}.\n\
                 import vork_constants;\nimport gi_ray;\nimport hit_eval_wavefront;\nimport stream;\nimport material_bindings;\nimport material;\nimport closure;\nimport surface;\nimport frame;\n{code}\
                 [shader(\"compute\")]\n[numthreads({},{},{})]\n\
                 void {entry_name}(uint3 gid:SV_DispatchThreadID) {{{call}{type_args}(gid);}}\n",
                threads.0, threads.1, threads.2
            );
            let text = crate::forward_variant::variant_module(features, false, false, emitter_profiles, None, &text);
            return Entry {
                main: entry_name.into(),
                text: Some(text),
                entry: (entry_name, "compute"),
                threads,
                kernel: Some(kernel),
                program: None,
                driver_stage: kernel.driver_stage(),
            };
        }
        if let ProgramKernel::ReflectionsWavefront { stage, features, emitter_profiles } = kernel {
            let threads = native::REFLECTIONS_HITS_COMPUTE.threads;
            let (entry_name, call, needs_prepared, needs_shadow) = match stage {
                ReflectionsStage::Trace => ("reflections_wavefront_trace", "reflections_trace<Key,", false, false),
                ReflectionsStage::Shade => ("reflections_wavefront_shade", "reflections_shade<Key,PreparedHitPrograms,", true, true),
                ReflectionsStage::Continue => ("reflections_wavefront_continue", "reflections_continue<Key,", false, false),
            };
            let mut code = String::new();
            if needs_prepared {
                code.push_str(&crate::programs::hit_prepared_programs_source(
                    self.scene.hit_prepared_hair,
                    self.scene.hit_prepared_physical_hair,
                ));
            }
            let type_args = if let Some(p) = self.scene.programs.as_deref() {
                let (cov_type, cov_native, shadow_type, shadow_native) = self.scene.secondary_hit_roles(p);
                if cov_type == "Programs" || (needs_shadow && shadow_type == "Programs") {
                    code.push('\n');
                    code.push_str(&p.code);
                }
                if let Some(cov) = &cov_native {
                    code.push('\n');
                    code.push_str(&cov.code);
                }
                if needs_shadow {
                    if let Some(shadow) = &shadow_native {
                        code.push('\n');
                        code.push_str(&shadow.code);
                    }
                    format!("{cov_type},{shadow_type}>")
                } else {
                    format!("{cov_type}>")
                }
            } else if needs_shadow {
                "NoPrograms,NoPrograms>".to_owned()
            } else {
                "NoPrograms>".to_owned()
            };
            let text = format!(
                "// Generated by slang_forward.rs: wavefront reflections stage {entry_name}.\n\
                 import vork_constants;\nimport reflections_hits;\nimport hit_eval_wavefront;\nimport stream;\nimport material_bindings;\nimport material;\nimport closure;\nimport surface;\nimport frame;\n{code}\
                 [shader(\"compute\")]\n[numthreads({},{},{})]\n\
                 void {entry_name}(uint3 gid:SV_DispatchThreadID) {{{call}{type_args}(gid);}}\n",
                threads.0, threads.1, threads.2
            );
            let text = crate::forward_variant::variant_module(features, false, false, emitter_profiles, None, &text);
            return Entry {
                main: entry_name.into(),
                text: Some(text),
                entry: (entry_name, "compute"),
                threads,
                kernel: Some(kernel),
                program: None,
                driver_stage: kernel.driver_stage(),
            };
        }
        let (native, module, entry, kernel_call) = match kernel {
            ProgramKernel::Gi { .. } => (&native::GI_RAY_COMPUTE, "gi_ray", "gi_programs", "gi_pixel<Key,"),
            ProgramKernel::Reflections { .. } => (&native::REFLECTIONS_HITS_COMPUTE, "reflections_hits", "reflections_programs", "reflections_pixel<Key,"),
            ProgramKernel::Probes {directional,..} => if directional {
                (&native::PROBE_UPDATE_DIRECTIONAL_TRACE,"probe_update","probe_programs","probe_directional_trace<Key,")
            } else {(&native::PROBE_UPDATE_TRACE,"probe_update","probe_programs","probe_trace<Key,")},
            ProgramKernel::Decoupled {..} | ProgramKernel::HitProgramEval {..} | ProgramKernel::GiWavefront {..} | ProgramKernel::ReflectionsWavefront {..} => unreachable!("handled above"),
        };
        // Programs or named attributes (VORK_ATTRIBUTES) need a per-scene compile;
        // every other kernel but the probe update (precompiled with VORK_PROBES)
        // is specialized to the scene's features.
        let (type_arguments, code) = if let Some(p) = self.scene.programs.as_deref() {
            if matches!(kernel, ProgramKernel::Gi { .. } | ProgramKernel::Reflections { .. }) {
                let (cov_type, cov_native, shadow_type, shadow_native) = self.scene.secondary_hit_roles(p);
                let mut combined = p.code.clone();
                if let Some(cov) = &cov_native {
                    combined.push('\n');
                    combined.push_str(&cov.code);
                }
                if let Some(shadow) = &shadow_native {
                    combined.push('\n');
                    combined.push_str(&shadow.code);
                }
                (format!("Programs,{cov_type},{shadow_type}"), combined)
            } else {
                ("Programs".to_owned(), p.code.clone())
            }
        } else {
            ("NoPrograms".to_owned(), String::new())
        };
        // The registered kernel's threadgroup, on both native targets.
        let threads = native.threads;
        let (parameters, arguments) = match kernel {
            ProgramKernel::Probes { .. } => ("uint3 group:SV_GroupID,uint thread:SV_GroupIndex", "group,thread"),
            _ => ("uint3 gid:SV_DispatchThreadID", "gid"),
        };
        let text = format!(
            "// Generated by slang_forward.rs: {module} with the scene's programs and attributes at ray hits.\n\
             import vork_constants;\nimport {module};\nimport surface;\nimport frame;\n{code}\
             [shader(\"compute\")]\n[numthreads({},{},{})]\n\
             void {entry}({parameters}) {{{kernel_call}{type_arguments}>({arguments});}}\n",
            threads.0, threads.1, threads.2
        );
        let specialization = match kernel {
            ProgramKernel::Reflections { features, emitter_profiles } | ProgramKernel::Gi { features, emitter_profiles } => Some((features, emitter_profiles, false)),
            ProgramKernel::Probes {features,..} => Some((features, false, false)),

            _ => None,
        };
        let text = if let Some((features, emitter_profiles, ray_shadows)) = specialization {
            crate::forward_variant::variant_module(features, ray_shadows, false, emitter_profiles, None, &text)
        } else { text };
        Entry {main:entry.into(),text:Some(text),entry:(entry,"compute"),threads,kernel:Some(kernel),program:None,driver_stage:kernel.driver_stage()}
    }

    fn entry_key(&self,request:&Entry,lookup_only:bool)->anyhow::Result<blake3::Hash> {
        self.scene.entry_key(self.metal,self.blackwell_screen_solid_o0,self.ray_shadows,request,lookup_only,self.cache.as_ref(),&self.prepared)
    }

    fn entry_provisional_key(&self, request: &Entry) -> anyhow::Result<blake3::Hash> {
        self.scene.entry_provisional_key(self.metal, self.blackwell_screen_solid_o0, self.ray_shadows, request, self.cache.as_ref())
    }

    pub(crate) fn compute_program(&self, kernel: crate::pipelines::ProgramKernel) -> ComputeProgram<'_> {
        use crate::pipelines::ProgramKernel;
        let module = if let Some(shader) = self.probe_fixed(kernel) {
            ComputeModule::Shipped(shader)
        } else if let Some(shader) = self.camera_fixed(kernel) {
            ComputeModule::Shipped(shader)
        } else if let Some((shader, capabilities)) = self.surface_fixed(kernel) {
            ComputeModule::Surface(shader, capabilities)
        } else {
            ComputeModule::Generated(self, match kernel {
                ProgramKernel::Decoupled { .. } => self.camera_entry(kernel),
                _ => self.hit_entry(kernel),
            })
        };
        ComputeProgram { metal: self.metal, device: &self.device, stage: kernel.driver_stage(), module }
    }
}

pub(crate) struct ComputeProgram<'a> {
    metal: bool,
    device: &'a wgpu::Device,
    stage: vork_slang::compile_memory::DriverStage,
    module: ComputeModule<'a>,
}

impl<'a> ComputeProgram<'a> {
    pub(crate) fn driver_target(&self) -> vork_slang::compile_memory::DriverTarget {
        vork_slang::compile_memory::DriverTarget::from_metal(self.metal)
    }

    pub(crate) fn driver_stage(&self) -> vork_slang::compile_memory::DriverStage {
        match &self.module {
            ComputeModule::Generated(_, request) => request.driver_stage(),
            ComputeModule::Shipped(_) | ComputeModule::Surface(_, _) => self.stage,
        }
    }

    pub(crate) fn shipped_for_stage(
        r: &'a crate::Renderer,
        shader: &'static native::Compiled,
        stage: vork_slang::compile_memory::DriverStage,
    ) -> Self {
        Self { metal: r.adapter_info.backend == wgpu::Backend::Metal, device: &r.device,
            stage, module: ComputeModule::Shipped(shader) }
    }
    pub(crate) fn input_key(&self, lookup_only: bool) -> anyhow::Result<blake3::Hash> {
        match &self.module {
            ComputeModule::Shipped(shader) => Ok(shader.input_key(self.metal)),
            ComputeModule::Surface(shader, capabilities) => {
                let mut hash = blake3::Hasher::new();
                hash.update(shader.input_key(self.metal).as_bytes());
                hash.update(b"surface-specialization-driver-inline-v2\0");
                hash.update(&(capabilities.len() as u64).to_le_bytes());
                for (name, capability) in capabilities {
                    hash.update(&(name.len() as u64).to_le_bytes());
                    hash.update(name.as_bytes());
                    match *capability {
                        crate::forward_variant::Capability::Bool(value) => {
                            hash.update(&[0, u8::from(value)]);
                        }
                        crate::forward_variant::Capability::Uint(value) => {
                            hash.update(&[1]);
                            hash.update(&value.to_le_bytes());
                        }
                    }
                }
                Ok(hash.finalize())
            }
            ComputeModule::Generated(shader, request) => shader.entry_key(request, lookup_only),
        }
    }

    pub(crate) fn provisional_key(&self) -> anyhow::Result<blake3::Hash> {
        match &self.module {
            ComputeModule::Generated(shader, request) => shader.entry_provisional_key(request),
            _ => self.input_key(true),
        }
    }

    pub(crate) fn build(&self) -> anyhow::Result<(wgpu::ShaderModule, &'static str, Option<blake3::Hash>)> {
        Ok(match &self.module {
            ComputeModule::Generated(shader, request) => {
                let (module, input) = shader.entry_module(request)?;
                (module, request.entry.0, input)
            }
            ComputeModule::Shipped(shader) => {
                (native::shader_module_for_stage(self.device, shader, self.stage), shader.entry, Some(self.input_key(true)?))
            }
            ComputeModule::Surface(shader, capabilities) => {
                (native::surface_module_for_stage(self.device, shader, capabilities, self.stage)?, shader.entry, Some(self.input_key(true)?))
            }
        })
    }

    pub(crate) fn stored_input(&self, input: blake3::Hash) -> bool {
        match &self.module {
            ComputeModule::Generated(shader, _) => disk_cache::read(&(shader.cache)(input)).is_some(),
            _ => true,
        }
    }



}

pub(crate) use vork_slang::spirv::allow_driver_inlining;

#[cfg(test)]
mod tests {
    #[test]
    fn typed_compile_work_follows_stage_declarations_across_entry_renames() {
        use super::Entry;
        use crate::pipelines::{CoverageStage, GiStage, ProgramKernel, ReflectionsStage, Role, ShadeStage};
        use vork_slang::compile_memory::{
            DriverStage, DriverTarget, DriverWork, SlangStage, SlangWork, driver_working_set,
            slang_working_set,
        };

        let renamed = |kernel: Option<ProgramKernel>, driver_stage: DriverStage| Entry {
            main: "renamed_module".into(),
            text: None,
            entry: ("renamed_entry", "compute"),
            threads: (8, 8, 1),
            kernel,
            program: None,
            driver_stage,
        };

        for kernel in [
            ProgramKernel::Gi { features: 0, emitter_profiles: false },
            ProgramKernel::Reflections { features: 0, emitter_profiles: false },
            ProgramKernel::GiWavefront { stage: GiStage::Trace, features: 0, emitter_profiles: false },
            ProgramKernel::GiWavefront { stage: GiStage::Shade, features: 0, emitter_profiles: false },
            ProgramKernel::ReflectionsWavefront { stage: ReflectionsStage::Trace, features: 0, emitter_profiles: false },
            ProgramKernel::ReflectionsWavefront { stage: ReflectionsStage::Shade, features: 0, emitter_profiles: false },
            ProgramKernel::ReflectionsWavefront { stage: ReflectionsStage::Continue, features: 0, emitter_profiles: false },
        ] {
            let request = renamed(Some(kernel), DriverStage::Standard);
            assert_eq!(request.driver_stage(), DriverStage::SecondaryHit);
            assert_eq!(request.slang_stage(false), SlangStage::SecondaryHit);
            assert_eq!(
                slang_working_set(SlangWork::Codegen(request.slang_stage(false))),
                vork_limits::compiler::SLANG_SECONDARY_WORKING_SET
            );
            let metal = DriverWork::new(DriverTarget::from_metal(true), request.driver_stage(), 587_059);
            let spirv = DriverWork::new(DriverTarget::from_metal(false), request.driver_stage(), 587_059);
            assert!(driver_working_set(metal) < vork_limits::compiler::DRIVER_SECONDARY_WORKING_SET);
            assert_eq!(driver_working_set(spirv), vork_limits::compiler::DRIVER_SECONDARY_WORKING_SET);
        }

        let probes = renamed(Some(ProgramKernel::Probes { features: 0, directional: false }), DriverStage::Standard);
        assert_eq!(probes.driver_stage(), DriverStage::SecondaryHit);
        assert_eq!(probes.slang_stage(false), SlangStage::Default);

        let eval = renamed(
            Some(ProgramKernel::Decoupled {
                stage: ShadeStage::Evaluate,
                features: 0,
                subsurface: false,
                emitter_profiles: false,
                boundaries: 1,
            }),
            DriverStage::Standard,
        );
        assert_eq!(eval.driver_stage(), DriverStage::Camera);
        assert_eq!(eval.slang_stage(true), SlangStage::Camera { refractive: true });
        assert_eq!(
            slang_working_set(SlangWork::Codegen(eval.slang_stage(true))),
            vork_limits::compiler::SLANG_REFRACTIVE_WORKING_SET
        );
        assert_eq!(
            slang_working_set(SlangWork::Codegen(eval.slang_stage(false))),
            vork_limits::compiler::SLANG_DEFAULT_WORKING_SET
        );

        let classify = renamed(
            Some(ProgramKernel::Decoupled {
                stage: ShadeStage::Classify,
                features: 0,
                subsurface: false,
                emitter_profiles: false,
                boundaries: 0,
            }),
            DriverStage::Standard,
        );
        assert_eq!(classify.driver_stage(), DriverStage::Camera);
        assert_eq!(classify.slang_stage(true), SlangStage::Camera { refractive: false });

        let hit_eval = renamed(Some(ProgramKernel::HitProgramEval { tag: 1 }), DriverStage::Standard);
        assert_eq!(hit_eval.driver_stage(), DriverStage::Camera);
        assert_eq!(hit_eval.slang_stage(true), SlangStage::Default);

        let control = renamed(None, DriverStage::Control);
        assert_eq!(control.driver_stage(), DriverStage::Control);
        assert_eq!(
            driver_working_set(DriverWork::new(DriverTarget::Spirv, control.driver_stage(), 256 * 1024)),
            vork_limits::compiler::DRIVER_CONTROL_WORKING_SET
        );

        for role in [
            Role::Controls(0),
            Role::TransparentControls(0),
            Role::ProgramControls { program: 1, features: 0, transparent: false },
            Role::ProgramControls { program: 1, features: 0, transparent: true },
        ] {
            assert_eq!(role.driver_stage(), DriverStage::Control);
        }
        for role in [
            Role::OpaqueDepth,
            Role::OpaqueSingleDepth,
            Role::MaskedDepth { hashed: false },
            Role::Visibility,
            Role::VisibilitySingle,
            Role::VisibilityMasked,
            Role::TransparentFragments,
            Role::ProgramCoverage { program: 1, stage: CoverageStage::Depth },
            Role::Fibre(crate::fibre_transport::Stage::Accumulate),
        ] {
            assert_eq!(role.driver_stage(), DriverStage::Standard);
        }
    }

    #[test]
    fn compute_program_preserves_stage_and_target_across_shipped_surface_and_generated_modules() -> anyhow::Result<()> {
        use super::{ComputeModule, SlangForward, SlangScene};
        use crate::pipelines::{ProgramKernel, ShadeStage};
        use vork_slang::compile_memory::{DriverStage, DriverTarget};

        let renderer = pollster::block_on(crate::Renderer::create(
            crate::DeviceNeeds::ALL,
            crate::DeviceMode::Noop(crate::NoopWork::Compile),
        ))?;
        let mut forward = SlangForward::new(
            &renderer,
            true,
            SlangScene {
                no_shadow_containment: true,
                ..Default::default()
            },
        );
        for metal in [false, true] {
            forward.metal = metal;
            let expected_target = DriverTarget::from_metal(metal);

            // Shipped camera composition (`combine`) keeps Camera stage.
            let compose = forward.compute_program(ProgramKernel::Decoupled {
                stage: ShadeStage::Compose,
                features: 0,
                subsurface: false,
                emitter_profiles: false,
                boundaries: 0,
            });
            assert!(matches!(compose.module, ComputeModule::Shipped(_)));
            assert_eq!(compose.driver_target(), expected_target);
            assert_eq!(compose.driver_stage(), DriverStage::Camera);

            // Surface-specialized (Vulkan `surface_main`) or generated (Metal)
            // camera evaluation keeps Camera stage.
            let evaluate = forward.compute_program(ProgramKernel::Decoupled {
                stage: ShadeStage::EvaluateOpaque,
                features: 0,
                subsurface: false,
                emitter_profiles: false,
                boundaries: 0,
            });
            if metal {
                assert!(matches!(evaluate.module, ComputeModule::Generated(_, _)));
            } else {
                assert!(matches!(evaluate.module, ComputeModule::Surface(_, _)));
            }
            assert_eq!(evaluate.driver_target(), expected_target);
            assert_eq!(evaluate.driver_stage(), DriverStage::Camera);

            // Surface-specialized (Vulkan) or generated (Metal) GI & Reflections
            // keep SecondaryHit regardless of entry spelling (`surface_main` vs `gi_programs`).
            for kernel in [
                ProgramKernel::Gi { features: 0, emitter_profiles: false },
                ProgramKernel::Reflections { features: 0, emitter_profiles: false },
            ] {
                let program = forward.compute_program(kernel);
                if metal {
                    assert!(matches!(program.module, ComputeModule::Generated(_, _)));
                } else {
                    assert!(matches!(program.module, ComputeModule::Surface(_, _)));
                }
                assert_eq!(program.driver_target(), expected_target);
                assert_eq!(program.driver_stage(), DriverStage::SecondaryHit);
            }
        }
        Ok(())
    }

    #[test]
    fn probe_runtime_kernels_allow_driver_inlining_on_vulkan() {
        use crate::pipelines::ProgramKernel;
        let scene = SlangScene::default();
        for directional in [false, true] {
            let kernel = ProgramKernel::Probes { features: 0, directional };
            let entry = if directional { ("directional_trace", "compute") } else { ("trace", "compute") };
            let driver_inline = scene.with_entry_inputs(
                false, false, true, "probe_programs", None, entry,
                ShaderInputs::General(Some(kernel)), None,
                |_, _, _, _, transforms| transforms.driver_inline,
            );
            assert!(driver_inline, "Vulkan probe kernel (directional={directional}) must clear OpFunction DontInline");
        }
    }

    #[test]
    fn probe_compute_program_respects_authored_programs_and_specialization() -> anyhow::Result<()> {
        use crate::forward_variant::FEATURE_SPECIALIZED;
        use crate::pipelines::ProgramKernel;

        let renderer = pollster::block_on(crate::Renderer::create(
            crate::DeviceNeeds::ALL,
            crate::DeviceMode::Noop(crate::NoopWork::Compile),
        ))?;
        let base_scene = || SlangScene {
            probes: true,
            no_shadow_containment: true,
            ..Default::default()
        };
        let make = |metal: bool, scene: SlangScene| {
            let mut forward = SlangForward::new(&renderer, true, scene);
            forward.metal = metal;
            forward
        };

        for metal in [false, true] {
            // Unspecialized built-in scenes use the shipped probe trace entry.
            let plain = make(metal, base_scene());
            for directional in [false, true] {
                let unspec = plain.compute_program(ProgramKernel::Probes { features: 0, directional });
                assert!(matches!(unspec.module, ComputeModule::Shipped(_)),
                    "metal={metal} directional={directional} unspecialized built-in should use Shipped");

                // Specialized built-in scenes route through Surface on Vulkan and Generated on Metal.
                let spec = plain.compute_program(ProgramKernel::Probes { features: FEATURE_SPECIALIZED, directional });
                if metal {
                    assert!(matches!(spec.module, ComputeModule::Generated(_, _)),
                        "Metal specialized probe should use Generated");
                } else {
                    assert!(matches!(spec.module, ComputeModule::Surface(_, _)),
                        "Vulkan specialized built-in probe (directional={directional}) should use Surface");
                }
            }

            // Authored Slang programs must never be bypassed by probe_fixed or surface_fixed.
            let authored = make(metal, SlangScene {
                programs: Some(Arc::new(programs::Native::default())),
                ..base_scene()
            });
            for features in [0, FEATURE_SPECIALIZED] {
                for directional in [false, true] {
                    let program = authored.compute_program(ProgramKernel::Probes { features, directional });
                    assert!(matches!(program.module, ComputeModule::Generated(_, _)),
                        "metal={metal} features={features} directional={directional} authored probe must use Generated");
                }
            }
        }

        // Scene capabilities omitted from shipped probe modules must force Generated on Vulkan.
        let non_shipped_cases = [
            ("attributes", SlangScene { attributes: 1, ..base_scene() }),
            ("native_curves", SlangScene { native_curves: true, ..base_scene() }),
            ("procedural_hits", SlangScene { procedural_hits: true, ..base_scene() }),
            ("program_trace", SlangScene { program_trace: true, ..base_scene() }),
            ("attribute_coverage", SlangScene { attribute_coverage: true, ..base_scene() }),
            ("evaluated_coverage", SlangScene { evaluated_coverage: true, ..base_scene() }),
            ("object_grey", SlangScene { object_grey: true, ..base_scene() }),
            ("shadow_capacity_gt_1", SlangScene { no_shadow_containment: false, shadow_capacity: 2, ..base_scene() }),
        ];
        for (label, scene) in non_shipped_cases {
            let forward = make(false, scene);
            for features in [0, FEATURE_SPECIALIZED] {
                for directional in [false, true] {
                    let program = forward.compute_program(ProgramKernel::Probes { features, directional });
                    assert!(matches!(program.module, ComputeModule::Generated(_, _)),
                        "Vulkan probe with {label} (features={features}, directional={directional}) must use Generated");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn hit_entries_use_registered_threadgroups() -> anyhow::Result<()> {
        use crate::pipelines::ProgramKernel;
        let renderer = pollster::block_on(crate::Renderer::create(
            crate::DeviceNeeds::ALL, crate::DeviceMode::Noop(crate::NoopWork::Compile),
        ))?;
        let forward = SlangForward::new(&renderer, false, SlangScene::default());
        for (kernel, shader) in [
            (ProgramKernel::Gi { features: 0, emitter_profiles: false }, &native::GI_RAY_COMPUTE),
            (ProgramKernel::Reflections { features: 0, emitter_profiles: false }, &native::REFLECTIONS_HITS_COMPUTE),
            (ProgramKernel::Probes { features: 0, directional: false }, &native::PROBE_UPDATE_TRACE),
            (ProgramKernel::Probes { features: 0, directional: true }, &native::PROBE_UPDATE_DIRECTIONAL_TRACE),
        ] {
            let entry = forward.hit_entry(kernel);
            assert_eq!(entry.threads, shader.threads);
            let (x, y, z) = shader.threads;
            let source = entry.text.context("missing hit shader source")?;
            assert!(source.contains(&format!("[numthreads({x},{y},{z})]")), "{}", entry.main);
        }
        Ok(())
    }

    #[test]
    fn surface_lamp_class_specializes_only_environment_recipes() {
        use super::{SlangScene, SURFACE_STAGE, CLOSEST_STAGE};
        let lit = SlangScene::default();
        // Setup-warmed recipes share one runtime flat/tree choice.
        assert_eq!(lit.surface_lamp_class(SURFACE_STAGE, false, false), None);
        assert_eq!(lit.surface_lamp_class(CLOSEST_STAGE, false, true), None);
        assert_eq!(lit.surface_lamp_class(SURFACE_STAGE, false, true), None);
        let environment = SlangScene { no_local_surface_sources: true, ..Default::default() };
        for direct in [false, true] {
            assert_eq!(environment.surface_lamp_class(SURFACE_STAGE, false, direct), Some("-DVORK_NO_LOCAL_SURFACE_SOURCES"));
        }
        // Authored flight and field sources keep the local proposals.
        assert_eq!(environment.surface_lamp_class(SURFACE_STAGE, true, false), None);
        let fields = SlangScene { path_field_sources: true, ..environment };
        assert_eq!(fields.surface_lamp_class(SURFACE_STAGE, false, false), None);
    }

    use super::*;

    #[test]
    fn packaged_path_camera_leaves_environment_to_the_scene() {
        let camera = SlangScene::queued_mesh().camera.unwrap();
        assert!(camera.modules.iter().any(|(name, _)| name == "camera_dispatch"));
        assert!(camera.modules.iter().all(|(name, _)| name != "camera_environment"));
    }

    #[test]
    fn medium_callable_uses_staged_math_and_optimization() {
        let stages = SlangScene {
            medium: Some(Arc::new(crate::medium::Native::default())),
            ..Default::default()
        };
        let callable = SlangScene::default();
        for metal in [false, true] {
            let flags = |scene: &SlangScene, main, entry, inputs| {
                scene.with_entry_inputs(metal, false, true, main, None, entry, inputs, None,
                    |_, args, _, _, _| {
                        args.iter().enumerate().filter(|&(index, arg)| {
                            arg.starts_with("-O")
                                || ["-fp-mode", "-Xspirv-opt"].contains(arg)
                                || index > 0 && ["-fp-mode", "-Xspirv-opt"].contains(&args[index - 1])
                        }).map(|(_, arg)| (*arg).to_owned()).collect::<Vec<_>>()
                    })
            };
            let staged = flags(&stages, "path_raygen", ("path_raygen", if metal { "compute" } else { "raygeneration" }),
                ShaderInputs::StagedPath { medium_bounds: Some(1) });
            let separate = flags(&callable, "path_material", ("path_material", if metal { "compute" } else { "callable" }),
                ShaderInputs::PathMediumCallable { motion_grids: false, dense_grids_only: false });
            assert!(staged.ends_with(&["-fp-mode".into(), "precise".into()]));
            assert_eq!(separate, staged);
        }
    }

    #[test]
    fn metal_path_material_omits_o2_and_environment_unit_drops_staged_transport() -> anyhow::Result<()> {
        let callable = SlangScene::default();
        let metal_opt = |main, entry, inputs| {
            callable.with_entry_inputs(true, false, true, main, None, entry, inputs, None, |_, args, _, _, _| {
                args.iter().filter(|arg| arg.starts_with("-O")).map(|arg| (*arg).to_owned()).collect::<Vec<_>>()
            })
        };
        assert!(metal_opt("path_material", ("path_material", "compute"), ShaderInputs::PathMaterialCallable).is_empty());
        assert_eq!(metal_opt("path_raygen", ("path_raygen", "compute"), ShaderInputs::StagedPath { medium_bounds: None }), vec!["-O2"]);

        let mut env_scene = SlangScene::queued_mesh();
        env_scene.environment = Some(crate::environment_program::Primary {
            spatial: false,
            uses_time: false,
            builtin_image: false,
            modules: vec![("camera_environment".into(),
                "import vork;\npublic float3 primary_environment(float kind, float3 origin, float3 direction, float time) { EnvironmentContext ctx = {}; return sample(vork_image(0x80000000u), direction.xy, ctx).rgb; }".into())],
            include: Vec::new(),
            words: Vec::new(),
            layout: vork_slang::InputLayout { fields: Vec::new(), words: 0 },
            material: "world".into(),
            image_data: None,
            constant_camera: None,
        });
        let dir = tempfile::tempdir()?;
        let metal = PathTarget::metal_for_test(dir.path());
        let metal_units = env_scene.path_stage_units(
            &metal,
            &crate::programs::Programs::default(),
            1,
            false,
            None,
            false,
        )?;
        assert_eq!(metal_units.len(), 2);
        let msl = std::str::from_utf8(&metal_units[1].bytes)?;
        assert!(msl.contains("path_material"), "Metal path_environment_unit must emit path_material");
        assert!(!msl.contains("shade_opaque"), "Metal path_environment_unit must not pull staged_transport");
        let vulkan = PathTarget::for_keys(false, true, disk_cache::Store::for_test(dir.path().to_path_buf()));
        let vulkan_units = env_scene.path_stage_units(
            &vulkan,
            &crate::programs::Programs::default(),
            1,
            false,
            None,
            false,
        )?;
        assert_eq!(vulkan_units.len(), 2);
        assert!(!vulkan_units[1].bytes.is_empty(), "Vulkan path_environment_unit must emit SPIR-V");
        Ok(())
    }

    #[test]
    fn raster_hit_requests_share_small_attribute_widths() {
        let fingerprint = |attributes, module, entry| {
            SlangScene { attributes, ..Default::default() }.test_entry_inputs(module, entry, None).1
        };
        for module in ["gi_programs", "reflections_programs", "probe_programs"] {
            let hit = |width| fingerprint(width, module, (module, "compute"));
            let shared = hit(1);
            for width in 2..=4 {
                assert_eq!(hit(width), shared, "{module}, width {width}");
            }
            assert_ne!(hit(0), shared);
            assert_ne!(hit(5), shared);
        }
        let vertex = |width| fingerprint(width, "depth", ("main_vs", "vertex"));
        assert_ne!(vertex(1), vertex(2));
    }

    #[test]
    fn raster_lighting_omits_spread_only_with_an_installed_light_proof() {
        use crate::pipelines::ShadeStage;
        let requests = [
            ("gi_programs", ProgramKernel::Gi { features: 0, emitter_profiles: false }),
            ("reflections_programs", ProgramKernel::Reflections { features: 0, emitter_profiles: false }),
            ("decoupled_programs", ProgramKernel::Decoupled {
                stage: ShadeStage::EvaluateOpaque, features: 0, subsurface: false,
                emitter_profiles: false, boundaries: 0,
            }),
        ];
        for (module, kernel) in requests {
            for area_spread in [None, Some(true), Some(false)] {
                let scene = SlangScene { area_spread, ..Default::default() };
                let (flags, _) = scene.test_entry_inputs(module, (module, "compute"), Some(kernel));
                assert_eq!(
                    flags.iter().any(|flag| flag == "-DVORK_NO_AREA_SPREAD"),
                    area_spread == Some(false),
                    "{module} with installed area spread {area_spread:?}",
                );
            }
        }
    }

    #[test]
    fn path_stages_share_fixed_keys_regardless_of_area_spread() -> anyhow::Result<()> {
        let dir = std::env::temp_dir().join(format!("vork-area-spread-keys-{}", std::process::id()));
        let store = disk_cache::Store::for_test(dir);
        let programs = crate::programs::Programs::default();
        for metal in [false, true] {
            let target = PathTarget::for_keys(metal, !metal, store.clone());
            for stage in crate::passes::path::stages::PathStage::engines() {
                for &flight in stage.flight.implementations() {
                    let base = SlangScene::queued_mesh();
                    let expected = base.path_stage_engine_key(&target, &programs, stage.mode, flight)?;
                    for area_spread in [Some(false), Some(true)] {
                        let scene = SlangScene { area_spread, ..base.clone() };
                        let actual = scene.path_stage_engine_key(&target, &programs, stage.mode, flight)?;
                        assert_eq!(actual, expected, "stage {} flight={flight} metal={metal} area_spread={area_spread:?}", stage.mode);
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn retained_camera_composition_ignores_shadow_candidates() {
        let request = |scene: SlangScene, stage| {
            let kernel = ProgramKernel::Decoupled {
                stage, features: 0, subsurface: false, emitter_profiles: false, boundaries: 0,
            };
            scene.with_entry_inputs(
                false, false, true, "decoupled_programs", None, ("decoupled_programs", "compute"),
                ShaderInputs::General(Some(kernel)), None,
                |modules, args, _, _, _| {
                    let args = args.iter().map(|arg| (*arg).to_owned()).collect::<Vec<_>>();
                    let linked_casters = modules.iter().any(|(name, source)| {
                        *name == "scene_programs" && *source != include_str!("../shaders/scene_programs.slang")
                    });
                    (args, linked_casters)
                },
            )
        };
        use crate::pipelines::ShadeStage;
        let opaque = SlangScene { no_shadow_containment: true, ..Default::default() };
        let glass = SlangScene { connection_transmission: true, shadow_capacity: 3, ..Default::default() };
        let opaque_compose = request(opaque.clone(), ShadeStage::Compose);
        let glass_compose = request(glass.clone(), ShadeStage::Compose);
        assert_eq!(opaque_compose, glass_compose);
        assert!(!glass_compose.1);
        assert_ne!(request(opaque, ShadeStage::EvaluateOpaque), request(glass, ShadeStage::EvaluateOpaque));
    }

    #[test]
    fn camera_recipe_defines_opaque_for_both_opaque_evaluators() {
        use crate::camera_native::{
            OPAQUE_ATTRIBUTES_ENTRY, PREPARED_ENTRY, PREPARED_OPAQUE_ENTRY,
            PREPARED_OPAQUE_SCALAR_COVERAGE_ENTRY, RECIPES, SCALAR_COVERAGE_ENTRY, defines,
            entry_source,
        };

        let opaque = "VORK_CAMERA_OPAQUE";
        let no_tx = "VORK_NO_CONNECTION_TRANSMISSION";
        let no_containment = "VORK_NO_SHADOW_CONTAINMENT";
        for rays in [false, true] {
            assert!(!defines(rays, "evaluate").iter().any(|define| define == opaque));
            assert!(!defines(rays, PREPARED_ENTRY).iter().any(|define| define == opaque));
            for stage in ["evaluate_opaque", OPAQUE_ATTRIBUTES_ENTRY, PREPARED_OPAQUE_ENTRY] {
                assert!(defines(rays, stage).iter().any(|define| define == opaque), "{stage}");
            }
            for stage in ["evaluate", "evaluate_opaque", OPAQUE_ATTRIBUTES_ENTRY] {
                assert!(defines(rays, stage).iter().any(|define| define == no_tx));
                assert!(defines(rays, stage).iter().any(|define| define == no_containment));
            }
            let packed = defines(rays, OPAQUE_ATTRIBUTES_ENTRY);
            assert!(packed.iter().any(|d| d == "VORK_CAMERA_ATTRIBUTE_TABLE"));
            assert!(packed.iter().any(|d| d == "VORK_HIT_ATTRIBUTE_TABLE"));
            assert!(!packed.iter().any(|d| d == "VORK_ATTRIBUTES=8"));
            assert!(!packed.iter().any(|d| d == "VORK_RAY_REFRACTION"));
        }
        assert!(defines(true, SCALAR_COVERAGE_ENTRY).iter().any(|define| define == opaque));
        assert!(defines(true, SCALAR_COVERAGE_ENTRY).iter().any(|define| define == no_tx));
        assert!(defines(true, SCALAR_COVERAGE_ENTRY).iter().any(|define| define == no_containment));
        assert!(!entry_source(SCALAR_COVERAGE_ENTRY).contains(",0>("));

        assert!(defines(true, PREPARED_OPAQUE_SCALAR_COVERAGE_ENTRY).iter().any(|define| define == opaque));
        assert!(!defines(true, PREPARED_OPAQUE_SCALAR_COVERAGE_ENTRY).iter().any(|d| d == "VORK_CAMERA_PREPARED_HAIR"));

        // Verify typed descriptors cover environment, opaque-slot, threadgroup,
        // and entry metadata consistently with generated entry sources.
        let mut names = std::collections::HashSet::new();
        for recipe in RECIPES {
            assert!(names.insert(recipe.stage), "duplicate camera recipe {}", recipe.stage);
            let source = recipe.entry_source();
            assert!(source.contains(&format!("void {}(", recipe.entry)), "{}", recipe.stage);
            assert!(source.contains(&format!("[numthreads({})]", recipe.threads.slang())), "{}", recipe.stage);
            let defs = recipe.defines(true);
            assert_eq!(defs.iter().any(|d| d == "VORK_CAMERA_ENVIRONMENT"), recipe.environment);
            assert_eq!(defs.iter().any(|d| d == "VORK_CAMERA_OPAQUE_SLOTS"), recipe.opaque_slots);
            assert!(!defs.iter().any(|d| d == "VORK_RASTER_MSAA"), "{}", recipe.stage);
        }
    }

    #[test]
    fn camera_provisional_fallback_respects_opacity_and_shadow_transmission() -> anyhow::Result<()> {
        use crate::pipelines::{ProgramKernel, ShadeStage};
        let renderer = pollster::block_on(crate::Renderer::create(
            crate::DeviceNeeds::ALL, crate::DeviceMode::Noop(crate::NoopWork::Recipes),
        ))?;
        let kernel = |stage| ProgramKernel::Decoupled {
            stage, features: 0, subsurface: false, emitter_profiles: false, boundaries: 0,
        };
        let with_program_kind = |mut scene: SlangScene, kind: Option<bool>| {
            scene.camera_consumers.insert(
                ShadeStage::EvaluateProgram(1),
                CameraConsumers { primary_transparent: kind, ..Default::default() },
            );
            scene
        };

        // Ray shadows without connection_transmission: one unified scalar-coverage
        // fallback (`primary_transparent = -1`) covers opaque, transparent, and mixed bins.
        let scalar = SlangForward::new(&renderer, true, SlangScene {
            surface_coverage: true, no_shadow_containment: true, ..Default::default()
        });
        for stage in [
            ShadeStage::EvaluateOpaque, ShadeStage::EvaluatePreparedOpaque,
            ShadeStage::Evaluate, ShadeStage::EvaluatePrepared,
        ] {
            assert_eq!(scalar.camera_provisional_fallback(kernel(stage)).unwrap().name,
                "camera_1_evaluate_opaque_scalar_coverage");
        }
        assert_eq!(scalar.camera_provisional_fallback(kernel(ShadeStage::Compose)).unwrap().name,
            "camera_1_combine_unfiltered");
        let opaque_comp = SlangForward::new(&renderer, true, SlangScene {
            opaque_camera_composition: true, ..Default::default()
        });
        assert_eq!(opaque_comp.camera_provisional_fallback(kernel(ShadeStage::Compose)).unwrap().name,
            "camera_1_combine_opaque_unfiltered");
        assert!(scalar.camera_provisional_fallback(kernel(ShadeStage::Occupancy)).is_none());
        assert!(scalar.camera_provisional_fallback(kernel(ShadeStage::PrepareProgram(1))).is_none());

        for kind in [Some(false), Some(true), None] {
            let f = SlangForward::new(&renderer, true, with_program_kind(SlangScene::default(), kind));
            assert_eq!(f.camera_provisional_fallback(kernel(ShadeStage::EvaluateProgram(1))).unwrap().name,
                "camera_1_evaluate_opaque_scalar_coverage");
        }

        // Ray shadows with connection_transmission never fall back to a
        // VORK_NO_CONNECTION_TRANSMISSION shipped shader (regardless of shadow containment).
        for no_shadow_containment in [true, false] {
            let tx = SlangForward::new(&renderer, true, with_program_kind(SlangScene {
                connection_transmission: true, no_shadow_containment, ..Default::default()
            }, Some(false)));
            for stage in [
                ShadeStage::EvaluateOpaque, ShadeStage::Evaluate,
                ShadeStage::EvaluatePreparedOpaque, ShadeStage::EvaluatePrepared,
                ShadeStage::EvaluateProgram(1),
            ] {
                assert!(tx.camera_provisional_fallback(kernel(stage)).is_none());
            }
        }

        // Without ray shadows on an unaffected adapter: opaque bins use evaluate_opaque,
        // and transparent/mixed bins (both specialized and unspecialized) use evaluate.
        let specialized = |stage| ProgramKernel::Decoupled {
            stage, features: crate::forward_variant::FEATURE_SPECIALIZED,
            subsurface: false, emitter_profiles: false, boundaries: 0,
        };
        let no_rays = SlangForward::new(&renderer, false, with_program_kind(SlangScene::default(), None));
        assert_eq!(no_rays.camera_provisional_fallback(specialized(ShadeStage::EvaluateOpaque)).unwrap().name,
            "camera_0_evaluate_opaque");
        assert_eq!(no_rays.camera_provisional_fallback(specialized(ShadeStage::Evaluate)).unwrap().name,
            "camera_0_evaluate");
        assert_eq!(no_rays.camera_provisional_fallback(specialized(ShadeStage::EvaluateProgram(1))).unwrap().name,
            "camera_0_evaluate");
        assert_eq!(no_rays.camera_provisional_fallback(kernel(ShadeStage::Evaluate)).unwrap().name,
            "camera_0_evaluate");
        assert_eq!(no_rays.camera_provisional_fallback(kernel(ShadeStage::EvaluateProgram(1))).unwrap().name,
            "camera_0_evaluate");
        Ok(())
    }

    #[test]
    fn shared_screen_evaluator_accepts_scalar_material_coverage() -> anyhow::Result<()> {
        use crate::pipelines::{ProgramKernel, ShadeStage};
        let renderer = pollster::block_on(crate::Renderer::create(
            crate::DeviceNeeds::ALL, crate::DeviceMode::Noop(crate::NoopWork::Recipes),
        ))?;
        let kernel = ProgramKernel::Decoupled {
            stage: ShadeStage::EvaluateOpaque, features: 0, subsurface: false,
            emitter_profiles: false, boundaries: 0,
        };
        let scene = SlangScene {
            surface_coverage: true,
            ..Default::default()
        };
        let selected = SlangForward::new(&renderer, true, scene.clone());
        let fixed = selected.camera_fixed(kernel).unwrap();
        assert_eq!(fixed.name, "camera_1_evaluate_opaque_scalar_coverage");
        assert_eq!(selected.camera_generic(kernel).unwrap().name, fixed.name);
        for excluded in [
            SlangScene { connection_transmission: true, ..scene.clone() },
            SlangScene { attribute_coverage: true, ..scene.clone() },
            SlangScene { evaluated_coverage: true, ..scene.clone() },
            SlangScene { aov_count: 1, ..scene.clone() },
        ] {
            let generated = SlangForward::new(&renderer, true, excluded);
            assert!(generated.camera_fixed(kernel).is_none());
            assert!(generated.camera_generic(kernel).is_none());
        }
        let opaque = SlangForward::new(&renderer, true, SlangScene::default());
        assert!(opaque.camera_fixed(kernel).is_none());
        assert_eq!(opaque.camera_generic(kernel).unwrap().name, "camera_1_evaluate_opaque");
        Ok(())
    }

    #[test]
    fn shared_compositor_accepts_surface_coverage() -> anyhow::Result<()> {
        use crate::pipelines::{ProgramKernel, ShadeStage};
        let renderer = pollster::block_on(crate::Renderer::create(
            crate::DeviceNeeds::ALL, crate::DeviceMode::Noop(crate::NoopWork::Recipes),
        ))?;
        let kernel = ProgramKernel::Decoupled {
            stage: ShadeStage::Compose, features: 0, subsurface: false,
            emitter_profiles: false, boundaries: 0,
        };
        let scene = SlangScene {
            surface_coverage: true,
            ..Default::default()
        };
        let selected = SlangForward::new(&renderer, true, scene.clone());
        assert_eq!(selected.camera_fixed(kernel).unwrap().name, "camera_1_combine");
        let unfiltered = SlangForward::new(&renderer, true, SlangScene {
            no_spatial_lighting: true, ..scene.clone()
        });
        assert_eq!(unfiltered.camera_fixed(kernel).unwrap().name, "camera_1_combine_unfiltered");
        let opaque = SlangForward::new(&renderer, true, SlangScene {
            opaque_camera_composition: true, ..scene.clone()
        });
        assert_eq!(opaque.camera_fixed(kernel).unwrap().name, "camera_1_combine_opaque");
        for excluded in [
            SlangScene { aov_count: 1, ..scene.clone() },
            SlangScene { ranked_coverage: true, ..scene.clone() },
        ] {
            let generated = SlangForward::new(&renderer, true, excluded);
            assert!(generated.camera_fixed(kernel).is_none());
        }
        Ok(())
    }

    /// Screen camera evaluators (no ray refraction) keep #3723's table-free
    /// inputs. Their ray shadow candidates still need built-in transmission
    /// colour and contained absorption, so a scene with transmission and ray
    /// shadows takes the full candidate route through NoPrograms. An opaque bin's
    /// evaluator never follows an authored program, and a scene without
    /// attribute coverage and transmission keeps the scalar candidate route.
    #[test]
    fn screen_candidates_carry_transmission_without_the_dispatcher() -> anyhow::Result<()> {
        use crate::pipelines::{ProgramKernel, ShadeStage};
        let renderer = pollster::block_on(crate::Renderer::create(crate::DeviceNeeds::ALL, crate::DeviceMode::Noop(crate::NoopWork::Compile)))?;
        let base = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/fixtures");
        let install = |grey: f32| -> anyhow::Result<Arc<programs::Native>> {
            let scene = crate::test_scene(serde_json::json!({
                "version": 2,
                "materials": {"tint": {"program": "tint"}},
                "nodes": [{"type": "camera", "translation": [0, 0, 5]}],
                "programs": {"tint": {"source": format!("import vork; struct Inputs {{}}; Closure surface(ShadingContext ctx, Inputs i) {{Closure c = {{}}; c.base_color = float3({grey}); return c;}}")}},
            }), &base)?;
            let instance = programs::instance(&scene, "tint")?.context("program material")?;
            programs::install(&renderer, &scene, std::iter::once(("tint", &instance)), &base, false)?
                .context("programs")?.native.context("native programs")
        };
        let kernel = ProgramKernel::Decoupled {stage: ShadeStage::EvaluateOpaque, features: 0, subsurface: false, emitter_profiles: false, boundaries: 0};
        let forward = |programs: &Arc<programs::Native>, transmission: bool, rays: bool| SlangForward::new(&renderer, rays,
            SlangScene {programs: Some(programs.clone()), connection_transmission: transmission, ..Default::default()});
        // Whether the candidates take the full route, and with which programs.
        let route = |forward: &SlangForward| {
            let entry = forward.camera_entry(kernel);
            forward.scene.with_entry_inputs(false, false, forward.ray_shadows, &entry.main, entry.text.as_deref(), entry.entry,
                ShaderInputs::General(entry.kernel), entry.program, |_, args, _, _, _| {
                    args.contains(&"-DVORK_PROGRAM_COVERAGE")
                })
        };
        let (light, dark) = (install(0.2)?, install(0.8)?);
        for rays in [false, true] {
            let mut masked = forward(&light, false, rays);
            masked.scene.attribute_coverage = true;
            assert_eq!(route(&masked), rays, "attribute opacity on a shadow candidate");
            for transmission in [false, true] {
                let full = route(&forward(&light, transmission, rays));
                assert_eq!(full, rays && transmission, "rays={rays}, transmission={transmission}: full candidate route");
                assert_eq!(forward(&light, transmission, rays).kernel_input_key(kernel, false)?,
                    forward(&dark, transmission, rays).kernel_input_key(kernel, false)?,
                    "rays={rays}, transmission={transmission}: an authored program edit leaves the opaque bin's evaluator unchanged");
            }
        }
        Ok(())
    }

    /// Metal refuses an array as a vertex attribute or a fragment varying. A
    /// scene with more than eight named attributes (a Gaussian capture with SH
    /// degree 2 or 3 binds 9 or 16) failed to create its raster stream modules.
    #[test]
    fn metal_stage_inputs_past_eight_attributes_are_not_arrays() -> anyhow::Result<()> {
        for attributes in [9,16,19] {
            let scene=SlangScene {attributes,..Default::default()};
            for entry in [("main_vs","vertex"),("shadow_vs","vertex"),("depth_fs","fragment")] {
                let code=scene.with_entry_inputs(true,false,false,"depth",None,entry,ShaderInputs::General(None),None,|modules,args,_,_,_| {
                    assert!(args.contains(&"-DVORK_STAGE_SCALARS"),"{args:?}");
                    vork_slang::Compiler::discover().compile_modules(modules,"depth",&[entry],args)
                })?;
                let source=String::from_utf8(code)?;
                vork_slang::metal_source::validate(&source)?;
                for line in source.lines().filter(|line|line.contains("[[attribute(") || line.contains("[[user(")) {
                    assert!(!line.contains("array<"),"{attributes} attributes, {}: {line}",entry.0);
                }
                if entry.0=="main_vs" {
                    let varyings=source.lines().filter(|line|line.contains("[[user(VARYING_ATTRIBUTE")).count();
                    assert_eq!(varyings,attributes as usize,"one varying per named attribute");
                }
            }
            let (vulkan,_)=scene.test_entry_inputs("depth",("main_vs","vertex"),None);
            assert!(!vulkan.iter().any(|arg|arg=="-DVORK_STAGE_SCALARS"),"{vulkan:?}");
        }
        let (eight,_)=SlangScene {attributes:8,..Default::default()}.test_entry_inputs("depth",("main_vs","vertex"),None);
        assert!(!eight.iter().any(|arg|arg=="-DVORK_STAGE_SCALARS"));
        // Compute path stages read attributes from storage buffers into local
        // structs, where Metal accepts arrays of any length (so >19 named
        // attributes work on Metal std/path, matching Vulkan).
        let scene24 = SlangScene { attributes: 24, ..Default::default() };
        let compute_entry = ("attr24_cs", "compute");
        let compute_src = "\
import stream;\n\
import material;\n\
RWStructuredBuffer<float4> out_attr;\n\
[shader(\"compute\")][numthreads(1,1,1)]\n\
void attr24_cs(uint3 id : SV_DispatchThreadID) {\n\
    Varying v = {};\n\
    v.attr_extra[15] = float4(1.0, 2.0, 3.0, 4.0);\n\
    let _uv = material_uv(v, float2(0.0), float2(0.0), float2(0.0), float2(0.0));\n\
    out_attr[id.x] = material_attributes[23];\n\
}\n";
        let code = scene24.with_entry_inputs(true, false, false, "attr24_test", Some(compute_src), compute_entry, ShaderInputs::General(None), None, |modules, args, _, _, _| {
            assert!(!args.contains(&"-DVORK_STAGE_SCALARS"), "{args:?}");
            assert!(args.contains(&"-DVORK_ATTRIBUTES=24"), "{args:?}");
            vork_slang::Compiler::discover().compile_modules(modules, "attr24_test", &[compute_entry], args)
        })?;
        let source = String::from_utf8(code)?;
        vork_slang::metal_source::validate(&source)?;
        Ok(())
    }

    /// Screen camera evaluators (no ray refraction) link a planned caster only
    /// for ray shadow candidates. Otherwise a caster edit must not touch an
    /// unrelated bin's evaluator: #3723 keeps those inputs table-free.
    #[test]
    fn screen_casters_reach_only_ray_shadow_candidates() -> anyhow::Result<()> {
        use crate::pipelines::{ProgramKernel, ShadeStage};
        let renderer = pollster::block_on(crate::Renderer::create(crate::DeviceNeeds::ALL, crate::DeviceMode::Noop(crate::NoopWork::Compile)))?;
        let base = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/fixtures");
        let veil = |opacity: f32| serde_json::json!({
            "source": format!("import vork; struct Inputs {{}}; Closure surface(ShadingContext ctx, Inputs i) {{Closure c = {{}}; c.geometry_opacity = ctx.POSITION.x > 0. ? {opacity} : 0.; return c;}}"),
        });
        let install = |opacity: f32| -> anyhow::Result<_> {
            let scene = crate::test_scene(serde_json::json!({
                "version": 2,
                "materials": {"bin": {"program": "bin"}, "veil": {"program": "veil", "opacity": "transmittance"}},
                "nodes": [{"type": "camera", "translation": [0, 0, 5]}],
                "programs": {
                    "bin": {"source": "import vork; struct Inputs {}; Closure surface(ShadingContext ctx, Inputs i) {Closure c = {}; c.base_color = float3(.5); return c;}"},
                    "veil": veil(opacity),
                },
            }), &base)?;
            let instances = ["bin", "veil"].map(|name| programs::instance(&scene, name).map(|i| (name, i.expect("program material"))));
            let instances = instances.into_iter().collect::<anyhow::Result<Vec<_>>>()?;
            let installed = programs::install(&renderer, &scene, instances.iter().map(|(name, i)| (*name, i)), &base, false)?.context("programs")?;
            let tag = |index: usize| installed.pack(&instances[index].1, &Default::default(), &scene, &base).map(|p| p.0);
            let tags = (tag(0)?, tag(1)?);
            Ok((installed, tags))
        };
        let key = |(programs, (bin, veil)): &(programs::Programs, (u32, u32)), casters: bool, rays: bool| -> anyhow::Result<blake3::Hash> {
            let stage = ShadeStage::EvaluateProgram(*bin);
            let kernel = ProgramKernel::Decoupled {stage, features: 0, subsurface: false, emitter_profiles: false, boundaries: 0};
            let native = programs.native.clone().context("native programs")?;
            assert!(native.capabilities.coverage, "the veil's opacity varies");
            let casters = casters.then(|| programs.camera_subset(&[*veil].into(), 0)).transpose()?.map(Arc::new);
            let scene = SlangScene {
                programs: Some(native),
                camera_consumers: [(stage, CameraConsumers {primary_transparent: Some(false), casters, ..Default::default()})].into(),
                ..Default::default()
            };
            SlangForward::new(&renderer, rays, scene).kernel_input_key(kernel, false)
        };
        let (light, dark) = (install(0.35)?, install(0.6)?);
        let table_free = key(&light, false, false)?;
        assert_eq!(key(&light, true, false)?, table_free, "without ray shadows no candidate reaches the caster");
        assert_eq!(key(&dark, true, false)?, table_free, "a caster edit must not touch another bin");
        let linked = key(&light, true, true)?;
        assert_ne!(linked, key(&light, false, true)?, "ray shadow candidates link the planned caster");
        assert_ne!(linked, key(&dark, true, true)?, "and follow its edits");
        Ok(())
    }

    #[test]
    fn only_lit_receiver_keys_follow_material_direction() -> anyhow::Result<()> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/toon.json");
        let scene = crate::load_scene_document(&path)?;
        let renderer = pollster::block_on(crate::Renderer::create(crate::DeviceNeeds::ALL,
            crate::DeviceMode::Noop(crate::NoopWork::Compile)))?;
        let install = |name| -> anyhow::Result<_> {
            let instance = programs::instance(&scene, name)?.context("Toon material")?;
            programs::install(&renderer, &scene, std::iter::once((name, &instance)),
                path.parent().unwrap(), false)?.context("Toon programs")
        };
        let floor = install("floor")?;
        let toon = install("toon")?;
        assert!(!floor.has_lit_direction() && toon.has_lit_direction());
        let store = tempfile::tempdir()?;
        let scene = SlangScene::queued_mesh();
        for metal in [false, true] {
            let target = PathTarget::for_keys(metal, true, disk_cache::Store::for_test(store.path().into()));
            for (mode, receiver) in [(10, false), (6, true), (26, true)] {
                let key = |scene: &SlangScene, programs| scene.path_stage_engine_key(&target, programs, mode, false);
                let ordinary = key(&scene, &floor)?.context("fixed stage")?;
                let directional = key(&scene, &toon)?.context("fixed stage")?;
                assert_eq!(ordinary != directional, receiver, "stage {mode}, metal {metal}");
                let mut setup = scene.clone();
                setup.setup_lit_direction = receiver;
                assert_eq!(key(&setup, &programs::Programs::default())?, Some(directional));
            }
        }
        Ok(())
    }

    #[test]
    fn direct_surface_and_sbt_share_the_evaluator_body() -> anyhow::Result<()> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/fixtures/path-callables.json");
        let scene = crate::load_scene_document(&path)?;
        let renderer = pollster::block_on(crate::Renderer::create(crate::DeviceNeeds::ALL, crate::DeviceMode::Noop(crate::NoopWork::Compile)))?;
        let instance = programs::instance(&scene, "probe")?.context("fixture material")?;
        let programs = programs::install(&renderer, &scene, std::iter::once(("probe", &instance)),
            path.parent().unwrap(), false)?.context("fixture programs")?;
        let (shell, units) = programs.path_stages(Some(&[1]), true, false)?;
        let unit = units[0].as_ref().context("missing SBT surface")?;
        assert!(units[1..].iter().all(Option::is_none));
        let callable = programs::callable::CALLABLE_ENTRY;
        assert_eq!(unit.code.matches(callable).count(), 1);
        let expected = unit.code.replace(callable, "public void direct_path_slot_0");
        let expected = crate::forward_variant::variant_module(0, false, false, true, None, &expected);
        let module = |name| shell.modules.iter().find(|(id, _)| id == name).map(|(_, source)| source);
        assert_eq!(module("direct_path_slot_0"), Some(&expected));
        let dispatch = module("direct_dispatch").context("missing selected-slot dispatch")?;
        assert!(dispatch.contains("case 0: direct_path_slot_0(data)"));
        assert!(!dispatch.contains("case 1:"));
        assert!(dispatch.contains("default: CallShader(slot,data)"));
        Ok(())
    }

    #[test]
    fn emitted_material_callables_have_no_dynamic_payload_chains() -> anyhow::Result<()> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("src/fixtures/path-callables.json");
        let scene = crate::load_scene_document(&path)?;
        let instance = programs::instance(&scene, "probe")?.context("fixture material")?;
        let mut renderer = pollster::block_on(crate::Renderer::create(crate::DeviceNeeds::ALL, crate::DeviceMode::Noop(crate::NoopWork::Compile)))?;
        let base = path.parent().unwrap();
        let programs = programs::install(&renderer, &scene,
            std::iter::once(("probe", &instance)), base, false)?
            .context("fixture programs")?;
        assert_eq!(programs.callable_slots(), vec![[1, 2, 3]],
            "surface plus coverage, emission and lit");
        let compiler = vork_slang::Compiler::discover();
        let (_, units) = programs.path_stages(None, false, false)?;
        for unit in units {
            let unit = unit.context("generated callable")?;
            let source = crate::forward_variant::variant_module(0, false, false, true, None, &unit.code);
            let material = SlangScene {
                programs: Some(Arc::new(unit)),
                hit_attribute_table: true,
                procedural_hits: true,
                mesh_surface_calls: true,
                ..Default::default()
            };
            let entry = ("path_material", "callable");
            let bytes = material.with_entry_inputs(false, false, true, "path_material",
                Some(&source), entry, ShaderInputs::General(None), None, |modules, args, _, _, _| {
                    let mut args = args.to_vec();
                    args.extend(["-profile", "spirv_1_5"]);
                    compiler.compile_modules(modules, "path_material", &[entry], &args)
                })?;
            let bytes = compiler.compact_large_callable(bytes)?;
            vork_slang::spirv::check_shader_shape(&bytes)?;
        }
        let scene = SlangScene::queued_mesh();
        // Release preparation uses a no-op device. Select the compiler target
        // explicitly so both shader interfaces are exercised on either host.
        renderer.adapter_info.backend = wgpu::Backend::Vulkan;
        for mode in [8, 26] {
            let stages = scene.path_stage_code(&renderer, &programs, mode, false, None)?;
            let raygen = stages.first().context("missing lit raygen")?;
            vork_slang::spirv::check_shader_shape(&raygen.bytes)
                .with_context(|| format!("lit raygen mode {mode}"))?;
        }
        // Metal dispatches through a visible-function table with whole-value
        // payloads. The emitted hooks describe that callable interface.
        renderer.adapter_info.backend = wgpu::Backend::Metal;
        for mode in [8, 26] {
            let stages = scene.path_stage_code(&renderer, &programs, mode, false, None)
                .with_context(|| format!("Metal lit stage mode {mode}"))?;
            let (caller, units) = stages.split_first().context("missing Metal lit stage")?;
            let source = std::str::from_utf8(&caller.bytes)?;
            vork_slang::metal_source::validate(source)?;
            for hook in ["[[kernel]] void path_raygen(", "[[buffer(30)]]", "vork_metal_call("] {
                assert!(source.contains(hook), "Metal lit stage mode {mode} missing {hook}");
            }
            assert_eq!(units.len(), programs.callable_count() as usize);
            for (slot, unit) in units.iter().enumerate() {
                let source = std::str::from_utf8(&unit.bytes)?;
                vork_slang::metal_source::validate(source)?;
                for hook in ["[[kernel]] void path_material(", "[[buffer(29)]]",
                    "vork_load_payload(", "vork_store_payload("] {
                    assert!(source.contains(hook), "Metal lit stage mode {mode}, callable {slot} missing {hook}");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn generated_path_query_loops_have_counted_back_edges() -> anyhow::Result<()> {
        let mut renderer = pollster::block_on(crate::Renderer::create(crate::DeviceNeeds::ALL, crate::DeviceMode::Noop(crate::NoopWork::Compile)))?;
        renderer.adapter_info.backend = wgpu::Backend::Vulkan;
        let target = PathTarget::for_loop_proof(&renderer);
        let programs = programs::Programs::default();
        let mut scene = SlangScene::queued_mesh();
        use crate::passes::path::MediumFirstOutputs;

        let check = |scene: &SlangScene, mode| -> anyhow::Result<usize> {
            let mut checked = 0;
            let stages = scene.path_stage_units(&target, &programs, mode, false, None, false)?;
            for (unit, stage) in stages.iter().enumerate() {
                vork_slang::spirv::check_shader_shape(&stage.bytes)
                    .with_context(|| format!("shader shape of path stage {mode}, unit {unit}"))?;
                vork_slang::spirv::check_engine_loop_bounds(&stage.bytes)
                    .with_context(|| format!("all loops in path stage {mode}"))?;
                checked += vork_slang::spirv::check_query_loop_bounds(&stage.bytes)
                    .with_context(|| format!("query loops in path stage {mode}"))?;
            }
            Ok(checked)
        };

        let modes = [
            2, 3, 13, 17, 32, 34, 39,
            MediumFirstOutputs::Coverage as u32,
            MediumFirstOutputs::Opaque as u32,
            MediumFirstOutputs::TriangleGuides as u32,
        ];
        let checked: usize =
            programs::parallel_map_with_limit(&modes, programs::preparation_workers(), |&mode| {
                check(&scene, mode)
            })?
            .into_iter()
            .sum();
        assert!(checked > 0, "path fixtures did not instantiate any candidate loops");
        scene.pane_connection = true;
        scene.triangle_flight = true;
        scene.procedural_hits = false;
        scene.native_curves = false;
        assert_eq!(check(&scene, 0)?, 0);
        let pane_checked = check(&scene, 9)?;
        assert!(pane_checked > 0, "pane fixture did not instantiate a candidate loop");
        scene.pane_connection = false;
        scene.thin_sheet_connection = true;
        assert_eq!(check(&scene, 0)?, 0);
        assert_eq!(check(&scene, 4)?, 0);
        let thin_checked = check(&scene, 9)?;
        assert!(thin_checked > 0, "thin-sheet resolve fixture did not instantiate a candidate loop");
        Ok(())
    }

    #[test]
    fn filtered_metal_closest_emits_linkable_coverage_entry() -> anyhow::Result<()> {
        let mut renderer = pollster::block_on(crate::Renderer::create(crate::DeviceNeeds::ALL, crate::DeviceMode::Noop(crate::NoopWork::Compile)))?;
        renderer.adapter_info.backend = wgpu::Backend::Metal;
        let mut scene = SlangScene::queued_mesh();
        scene.native_triangle_closest = true;
        scene.closest_filter_programs.insert(0);
        let code = scene.path_stage_code(&renderer, &programs::Programs::default(), 2, false, None)?;
        let source = crate::passes::path::metal::filtered_caller(
            std::str::from_utf8(&code[0].bytes)?, std::str::from_utf8(&code[1].bytes)?, (64,16))?;
        assert!(source.contains("vork_triangle_coverage"));
        assert!(!source.contains("intersection_query<"));
        if let Some(directory) = std::env::var_os("VORK_INSTALLED_METAL_DIR") {
            std::fs::write(std::path::Path::new(&directory).join("closest.metal"), source)?;
        }
        Ok(())
    }

    #[test]
    fn driver_inlining_clears_only_dont_inline() {
        let words = [0x07230203u32, 0x00010500, 0, 32, 0,
            (5 << 16) | 54, 1, 2, 0xe, 3, (1 << 16) | 56,
            (3 << 16) | 71, 2, 42]; // Preserve NoContraction decorations.
        let mut code: Vec<u8> = words.into_iter().flat_map(u32::to_le_bytes).collect();
        allow_driver_inlining(&mut code).unwrap();
        let mut expected = words;
        expected[8] = 0xc; // Preserve Pure and Const; remove only DontInline.
        assert_eq!(code, expected.into_iter().flat_map(u32::to_le_bytes).collect::<Vec<_>>());
        for tail in [vec![0u32], vec![(5 << 16) | 54, 1]] {
            let mut bad: Vec<u8> = words[..5].iter().copied().chain(tail).flat_map(u32::to_le_bytes).collect();
            assert!(allow_driver_inlining(&mut bad).is_err());
        }
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn camera_profile_follows_installed_transport() -> anyhow::Result<()> {
        let r = crate::test_renderer()?;
        let kernel=crate::pipelines::ProgramKernel::Decoupled {
            stage:crate::pipelines::ShadeStage::Classify, features:0,
            subsurface:false, emitter_profiles:false, boundaries:0,
        };
        for rays in [false,true] {
            let shader=SlangForward::new(&r,rays,SlangScene::default());
            assert_eq!(shader.camera_fixed(kernel).unwrap().name,
                "camera_0_classify");
        }
        Ok(())
    }

}


impl SlangScene {
    /// Compile-time lamp class of a Surface build. Setup recipes choose flat
    /// or tree at run time; only an environment-only scene drops the local
    /// proposals.
    fn surface_lamp_class(&self, mode: u32, flight: bool, _direct: bool) -> Option<&'static str> {
        if mode != SURFACE_STAGE { return None; }
        if self.no_local_surface_sources && !self.path_field_sources && !flight && self.propagation.is_none() {
            Some("-DVORK_NO_LOCAL_SURFACE_SOURCES")
        } else {
            None
        }
    }

    pub(crate) fn queued_mesh() -> Self {
        static CAMERA: std::sync::LazyLock<Arc<crate::camera_program::Native>> = std::sync::LazyLock::new(|| {
            let modules = serde_json::from_str(
                include_str!(concat!(env!("OUT_DIR"), "/camera-dispatch-modules.json"))
            ).expect("build-generated standard camera modules");
            Arc::new(crate::camera_program::Native {modules,standard_camera:true,..Default::default()})
        });
        Self { mesh_surface_calls:true, procedural_hits:true, native_curves:true, no_points:false, attributes:0, hit_attribute_table:true, aov_count:0,
            surface_coverage:true, attribute_coverage:true, evaluated_coverage:true, connection_transmission:true,
            batch_shadow_domains:true, shadow_capacity:4, camera:Some(CAMERA.clone()),..Default::default() }
    }

    pub(crate) fn plan_surface_calls<'a>(&mut self, records: impl Iterator<Item=&'a crate::materials::MaterialRecord>) {
        let mut reachable = false;
        self.direct_surface_slots.clear();
        for record in records.filter(|record| record.tag[0] != 0) {
            // A packed closure still calls its program outside the proof domain.
            reachable = true;
            if record.tag[2] & vork_slang::registry::FLAG_CONSTANT_SURFACE == 0 {
                self.direct_surface_slots.push(record.tag[0] as usize);
            }
        }
        self.direct_surface_slots.sort_unstable();
        self.direct_surface_slots.dedup();
        self.surface_calls = Some(reachable);
    }

    pub(crate) fn single_density_stage(&self, mode: u32) -> bool {
        crate::passes::path::stages::PathStage::of(mode).straight_medium
            && self.medium.as_ref().is_some_and(|m| !m.world_only && m.point_entries.len() == 1)
    }

    // Homogeneous media still use the full dispatcher when inlined. Only
    // varying density can call the single point evaluator by name.
    pub(crate) fn single_density_evaluator(&self, mode: u32) -> bool {
        self.single_density_stage(mode) && self.medium.as_ref().is_some_and(|m| !m.homogeneous)
    }

    /// Build the path stages from the same installed proofs and resource ABI as compute.
    pub(crate) fn path_stage_code(&self, r: &crate::Renderer, programs: &programs::Programs, mode:u32, flight:bool, retained: Option<(&[crate::passes::path::StageCode], &[usize])>) -> anyhow::Result<Vec<crate::passes::path::StageCode>> {
        self.path_stage_units(&PathTarget::new(r), programs, mode, flight, retained, false)
    }

    /// Build the path stages and invoke `on_callable` on the worker thread as soon
    /// as each callable unit's SPIR-V is ready so driver library compiles overlap
    /// with remaining Slang compiles.
    pub(crate) fn path_stage_code_pipelined(
        &self,
        r: &crate::Renderer,
        programs: &programs::Programs,
        mode: u32,
        flight: bool,
        on_callable: &(dyn Fn(usize, &crate::passes::path::StageCode) -> anyhow::Result<()> + Sync),
    ) -> anyhow::Result<Vec<crate::passes::path::StageCode>> {
        self.build_path_stage_units(
            &PathTarget::new(r),
            programs,
            mode,
            flight,
            None,
            false,
            StageBuild::Code,
            Some(on_callable),
            None,
        )
        .map(|units| units.into_iter().map(|unit| unit.expect("render path stage")).collect())
    }

    pub(crate) fn path_stage_units(&self, target: &PathTarget, programs: &programs::Programs, mode: u32, flight: bool,
        retained: Option<(&[crate::passes::path::StageCode], &[usize])>, direct: bool) -> anyhow::Result<Vec<crate::passes::path::StageCode>> {
        self.build_path_stage_units(target, programs, mode, flight, retained, direct, StageBuild::Code, None, None)
            .map(|units| units.into_iter().map(|unit| unit.expect("render path stage")).collect())
    }

    /// Only replace the caller. A warm probe must use the same inputs as
    /// installation without starting a compiler on a cache miss.
    #[cfg(any(target_os="linux", target_os="windows"))]
    pub(crate) fn direct_density_units(&self, target: &PathTarget, programs: &programs::Programs,
        mode: u32, flight: bool, retained: &[crate::passes::path::StageCode], installed_only: bool,
    ) -> anyhow::Result<Vec<crate::passes::path::StageCode>> {
        let build = if installed_only { StageBuild::Installed } else { StageBuild::Code };
        self.build_path_stage_units(target, programs, mode, flight, Some((retained, &[0])), true, build, None, None)?
            .into_iter().map(|unit| unit.context("missing direct density stage")).collect()
    }

    /// Build path stage units for a background specialization worker, stopping
    /// before unstarted Slang compiles once `cancel` trips.
    pub(crate) fn path_stage_units_cancellable(
        &self,
        target: &PathTarget,
        programs: &programs::Programs,
        mode: u32,
        flight: bool,
        retained: Option<(&[crate::passes::path::StageCode], &[usize])>,
        cancel: &crate::pipelines::VariantCancel,
    ) -> anyhow::Result<Vec<crate::passes::path::StageCode>> {
        self.build_path_stage_units(target, programs, mode, flight, retained, true, StageBuild::Code, None, Some(cancel))
            .map(|units| units.into_iter().map(|unit| unit.expect("render path stage")).collect())
    }

    pub(crate) fn check_path_stage(&self, target: &PathTarget, programs: &programs::Programs,
        mode: u32, flight: bool) -> anyhow::Result<()> {
        self.build_path_stage_units(target, programs, mode, flight, None, false, StageBuild::Check, None, None)?;
        Ok(())
    }

    /// Catalogue lookup reads current portable units through their normal cache keys.
    /// Missing prepared inputs defer admission to the worker without invoking Slang.
    pub(crate) fn installed_stage_units(&self, target: &PathTarget, programs: &programs::Programs,
        mode: u32, flight: bool) -> anyhow::Result<Vec<crate::passes::path::StageCode>> {
        self.build_path_stage_units(target, programs, mode, flight, None, false, StageBuild::Installed, None, None)?
            .into_iter().map(|unit| unit.context("missing prepared stage")).collect()
    }

    /// Planned stage units (fixed engine keys, builtin-compute flag, and callable
    /// slots) without invoking Slang. Non-fixed units appear as `None`.
    #[cfg(test)]
    pub(crate) fn path_stage_key_units(&self, target: &PathTarget, programs: &programs::Programs,
        mode: u32, flight: bool) -> anyhow::Result<Vec<Option<crate::passes::path::StageCode>>> {
        self.build_path_stage_units(target, programs, mode, flight, None, false, StageBuild::Key, None, None)
    }

    /// The cache file and compiler arguments of the shippable fixed engine this
    /// scene installs for a stage, without compiling. None for a stage whose
    /// raygen is built from scene inputs.
    #[cfg(test)]
    pub(crate) fn path_stage_engine_key(&self, target: &PathTarget, programs: &programs::Programs,
        mode: u32, flight: bool) -> anyhow::Result<Option<String>> {
        let units = self.path_stage_key_units(target, programs, mode, flight)?;
        Ok(units.into_iter().next().flatten().map(|code| String::from_utf8_lossy(&code.bytes).into_owned()))
    }

    /// Every unit's engine key, in callable order; `None` for a unit that is not a fixed engine.
    #[cfg(test)]
    pub(crate) fn path_stage_unit_keys(&self, target: &PathTarget, programs: &programs::Programs,
        mode: u32, flight: bool) -> anyhow::Result<Vec<Option<String>>> {
        let units = self.path_stage_key_units(target, programs, mode, flight)?;
        Ok(units.into_iter().map(|code| code.map(|code| String::from_utf8_lossy(&code.bytes).into_owned())).collect())
    }

    fn build_path_stage_units(&self, target: &PathTarget, programs: &programs::Programs, mode: u32, flight: bool,
        retained: Option<(&[crate::passes::path::StageCode], &[usize])>, direct: bool,
        build: StageBuild,
        on_callable: Option<&(dyn Fn(usize, &crate::passes::path::StageCode) -> anyhow::Result<()> + Sync)>,
        cancel: Option<&crate::pipelines::VariantCancel>) -> anyhow::Result<Vec<Option<crate::passes::path::StageCode>>> {
        if let Some(cancel) = cancel { cancel.check()?; }
        let check = build == StageBuild::Check;
        #[cfg(test)]
        let key_only = build == StageBuild::Key;
        #[cfg(not(test))]
        let key_only = false;
        // Straight transport can name the density body at install when every
        // bounded carrier uses one program. Each carrier still supplies its own
        // transform and input base.
        use crate::passes::path::stages::{Launch, PathStage, Sensor};
        let requested = PathStage::of(mode);
        let stage_variant = crate::passes::path::StageVariant::select(mode,
            self.medium.as_ref().is_some_and(|m| m.repeated_homogeneous_binding),
            self.camera.as_ref().is_some_and(|camera| camera.sensor));
        // Homogeneous stages already have a direct dispatcher. Keep its code
        // identical whether it is required at install or promoted later.
        let single_density = direct && self.single_density_evaluator(mode);
        // Only a reflecting lit closure can introduce a film response after surface evaluation.
        let no_film = requested.film && self.surface_response.no_film() && !programs.has_reflecting_lit();
        use crate::passes::path::MediumFirstOutputs;
        let stage = mode;
        let variant = MediumFirstOutputs::from_stage(mode);
        let opaque_medium_outputs = variant == Some(MediumFirstOutputs::Opaque);
        let medium_first_outputs = variant.is_some();
        // A variant has its own entry and material table; every other fact is its stage's.
        let mode = requested.installs_for();
        let row = PathStage::of(mode);
        let lit_direction = row.lit_direction && (self.setup_lit_direction || programs.has_lit_direction());
        let boundary_no_programs = mode == BOUNDARY_CONTACT_STAGE || (mode == 14 && self.boundary_compute);
        let boundary_compute = boundary_no_programs && !target.metal && target.supports_builtin_compute;
        let material_stage = requested.material_table && !boundary_no_programs;
        let mut scene=Self::queued_mesh();
        if boundary_no_programs { scene.native_curves = false; }
        if variant == Some(MediumFirstOutputs::TriangleGuides) { scene.native_curves = false; }
        // Fixed traversal engines decode the candidate geometry type at traversal.
        // Setup and scene installs must share these engines across geometry mixes.
        let mut medium_bounds = None;
        // On Vulkan, keep one fixed compute SURFACE_STAGE (PreparedPrograms) so
        // `vork setup` stays inside its 300s budget without compiling duplicate
        // Surface pipelines. On Metal, setup is ~97s and splitting NoPrograms
        // saves ~4% on pure built-in scenes (starter) while keeping zero
        // function tables on SURFACE_STAGE.
        let prepared_surface = matches!(mode, SURFACE_STAGE | PHOTON_SURFACE_STAGE | PHOTON_GATHER_STAGE)
            && (!target.metal || flight || self.surface_calls.unwrap_or_else(|| programs.has_surface_programs()));
        let native_closest = mode == CLOSEST_STAGE && self.native_triangle_closest
            && (target.metal || self.closest_filter_programs.is_empty());
        let native_shadow = mode == SHADOW_STAGE && self.native_triangle_shadow;
        let split_shadow = self.split_shadow && matches!(mode, SHADOW_STAGE | SHADOW_SHADING_STAGE);
        let split_shadow_trace = mode == SHADOW_STAGE && self.split_shadow;
        let direct_coverage = direct && !target.metal
            && matches!(mode, CLOSEST_STAGE | SHADOW_STAGE | SHADOW_SHADING_STAGE);
        let empty_traversal = !direct_coverage && matches!(mode, CLOSEST_STAGE | SHADOW_STAGE)
            && (native_shadow || split_shadow_trace || native_closest
                || self.stage_active_callables(mode).is_some_and(|s| s.is_empty()));
        // Surface guides need the same Chiang response as the bounce stages.
        let link_hair = |shell: &mut programs::Native| {
            if row.hair {
                shell.modules.push(("hair_lighting".into(), include_str!("../shaders/programs/hair_lighting.slang").into()));
            }
        };
        let (units, first_medium_unit) = if matches!(mode, SURFACE_STAGE | PHOTON_SURFACE_STAGE | PHOTON_GATHER_STAGE) {
            scene.mesh_surface_calls = true;
            let mut shell = if prepared_surface {
                programs::callable::prepared_surface_shell()?
            } else {
                programs::callable::empty_surface_shell()?
            };
            link_hair(&mut shell);
            scene.programs = Some(Arc::new(shell));
            (Vec::new(), 0)
        } else if boundary_no_programs {
            scene.mesh_surface_calls = true;
            let shell = programs::callable::empty_surface_shell()?;
            scene.programs = Some(Arc::new(shell));
            (Vec::new(), 0)
        } else if direct_coverage {
            let filter_programs = if mode == CLOSEST_STAGE { &self.closest_filter_programs } else { &self.shadow_filter_programs };
            let mut shell = programs.camera_subset(filter_programs, 0)?;
            shell.modules.push(("surface_transfer".into(), programs::callable::surface_transfer_module()));
            scene.revision_files = self.revision_files.clone();
            scene.installed_inputs = self.installed_inputs.clone();
            scene.programs = Some(Arc::new(shell));
            (Vec::new(), 0)
        } else if empty_traversal {
            let shell = programs::callable::empty_surface_shell()?;
            scene.programs = Some(Arc::new(shell));
            (Vec::new(), 0)
        } else {
            scene.mesh_surface_calls = true;
            // Every material-table stage uses the same surface callable bank.
            // The check builds that bank with AUTHORED_SURFACE_STAGE (or mode 2 if absent).
            let requested = if direct && mode == AUTHORED_SURFACE_STAGE && !self.direct_surface_slots.is_empty() {
                Some(self.direct_surface_slots.as_slice())
            } else if direct {
                None
            } else if material_stage && (!check || mode == AUTHORED_SURFACE_STAGE) {
                retained.map(|(_, slots)| slots)
            } else { Some(&[][..]) };
            let (mut shell,mut units)=programs.path_stages(requested, direct && mode == AUTHORED_SURFACE_STAGE, lit_direction)?;
            let first_medium_unit = units.len();
            link_hair(&mut shell);
            if row.medium_calls || (row.volume_sources && self.medium.as_ref().is_some_and(|m| m.volume_emitters)) {
                medium_bounds = Some(1); // One bounded component is cached locally.
                let payload="import vork_medium_point; public struct MediumCall { public float3 position; public float3 local_position; public uint base; public float wavelength; public MediumSample sample; };";
                shell.modules.push(("medium_call".into(),payload.into()));
                let mut dispatch = direct.then(|| programs::callable::DirectDispatch::new("medium_call", "MediumCall"));
                if let Some(native)=&self.medium {
                    anyhow::ensure!(native.modules.len() == native.point_entries.len(), "medium module and entry counts differ");
                    let medium_shell = shell.clone();
                    for ((name,source),entry) in native.modules.iter().zip(&native.point_entries) {
                        let mut unit=medium_shell.clone();
                        unit.include.extend(native.includes.clone());
                        unit.modules.push((name.clone(),source.clone()));
                        let source = |declaration: &str| format!("import medium_call; import vork_medium_point; import frame; import vork; import material; import {name}; {declaration}(inout MediumCall data) {{let m={entry}(data.local_position,frame.scene.x,data.base,data.position,data.wavelength);data.sample=MediumSample(m.absorption,m.scattering,m.emission,medium_phase_parameter(m.anisotropy,m.diameter));}}");
                        unit.code = source(programs::callable::CALLABLE_ENTRY);
                        if let Some(dispatch) = &mut dispatch { dispatch.add(&mut shell, &unit, units.len(), source)?; }
                        units.push(Some(unit));
                    }
                }
                if let Some(dispatch) = dispatch { dispatch.finish(&mut shell)?; }
                let binding = include_str!("passes/path_medium_binding.slang");
                let point = if stage_variant.repeated_binding {
                    // Keep the ordinary module and its installed cache key identical
                    // for every scene that cannot reuse a coefficient evaluation.
                    format!("#define path_medium_coefficients path_uncached_coefficients\n{binding}\n#undef path_medium_coefficients\n{}",
                        include_str!("passes/path_medium_binding_cache.slang"))
                } else { binding.into() };
                scene.medium=Some(Arc::new(crate::medium::Native {
                    point,world_only:true,opaque_views:false,local_lights:true,punctual_lights:true,
                    spatial_majorants: self.medium.as_ref().is_some_and(|m| m.spatial_majorants),
                    motion_grids: direct && self.medium.as_ref().is_some_and(|native| native.motion_grids),
                    dense_grids_only: direct && self.medium.as_ref().is_some_and(|native| native.motion_grids && native.dense_grids_only),
                    ..Default::default()
                }));
            }
            if direct {
                scene.revision_files = self.revision_files.clone();
                scene.installed_inputs = self.installed_inputs.clone();
                if mode == AUTHORED_SURFACE_STAGE {
                    shell.code = format!("import direct_dispatch;\n#define VORK_DIRECT_SURFACE 1\n{}", shell.code);
                } else {
                    let medium = Arc::make_mut(scene.medium.as_mut().context("direct medium stage without a medium")?);
                    let (module, call) = if single_density {
                        let entry = format!("direct_path_slot_{first_medium_unit}");
                        let call = format!("{entry}(payload)");
                        (entry, call)
                    } else {
                        ("direct_dispatch".to_owned(), "direct_path_call(slot,payload)".to_owned())
                    };
                    medium.point = format!("import {module};\n#define VORK_DIRECT_MEDIUM(slot,payload) {call}\n{}", medium.point);
                }
            }
            shell.modules.push(("surface_transfer".into(), programs::callable::surface_transfer_module()));
            scene.programs=Some(Arc::new(shell));
            (units, first_medium_unit)
        };
        let inline_flight = row.inline_flight && self.propagation.is_some();
        let coverage_flight = variant == Some(MediumFirstOutputs::Coverage) && self.propagation.is_some();
        let full_flight_coverage = inline_flight && self.triangle_flight
            && !self.surface_coverage && !crate::proofs::Group::Coverage.disabled();
        // Camera, coverage and connection rays traverse the same installed geometry.
        let flight_connection = row.flight_connection() && self.propagation.is_some();
        if (inline_flight || row.medium_leg_unit || coverage_flight || flight_connection) && !self.procedural_hits && !self.native_curves {
            scene.native_curves = false;
            scene.procedural_hits = false;
        }
        if inline_flight {
            scene.attribute_coverage = self.attribute_coverage;
            scene.propagation = self.propagation.clone();
            scene.revision_files = self.revision_files.clone();
            scene.installed_inputs = self.installed_inputs.clone();
        }
        scene.queued=true;
        anyhow::ensure!(!requested.entry.is_empty(), "path stage {stage} has no program of its own");
        let entry = if (matches!(mode, SURFACE_STAGE | PHOTON_SURFACE_STAGE | PHOTON_GATHER_STAGE) && !prepared_surface) || boundary_no_programs {
            requested.entry.replace("<Programs>", "<NoPrograms>")
        } else {
            requested.entry.to_string()
        };
        let stage_source = include_str!("passes/path_stages.slang");
        let lit_receiver_layout = crate::passes::path::LitReceiver::shader_layout(
            lit_direction,
        );
        let photon_source = if row.photon { include_str!("passes/path_photons.slang") } else { "" };
        let stage_source_owned;
        let pane_connection = matches!(mode, SURFACE_STAGE | 9 | PHOTON_SURFACE_STAGE) && self.pane_connection;
        let thin_sheet_connection = row.thin_sheet_connection() && self.thin_sheet_connection;
        let stage_source = if pane_connection || thin_sheet_connection {
            let mut prefix = String::new();
            let mut suffix = String::new();
            if pane_connection {
                prefix.push_str(&format!("#define VORK_PANE_CONNECTION 1\n#define VORK_PANE_SCALAR_MISMATCH(c) {}\n",
                    crate::materials::PANE_SCALAR_MISMATCH));
                suffix.push('\n');
                suffix.push_str(include_str!("passes/pane_connection.slang"));
            }
            if thin_sheet_connection {
                prefix.push_str("#define VORK_THIN_ROUGH_CONNECTION 1\n");
                if mode == SURFACE_STAGE {
                    prefix.push_str("#define VORK_THIN_ROUGH_SURFACE 1\n");
                } else if mode == 9 {
                    prefix.push_str("#define VORK_THIN_ROUGH_RESOLVE 1\n");
                }
                suffix.push('\n');
                suffix.push_str(include_str!("passes/thin_sheet_connection.slang"));
            }
            stage_source_owned = format!("{prefix}{stage_source}{suffix}");
            &stage_source_owned
        } else { stage_source };
        let medium_sensor = stage_variant.medium_sensor;
        let flight_sensor = stage_variant.flight_sensor;
        let mut invocation="catcher_without_cg=catcher_pass(); catcher_enabled=has_catcher_film();".to_owned();
        if flight_sensor {
            invocation.push_str("path_camera_callable_base=path_settings.authored_flight.y+1u;");
        } else if medium_sensor {
            invocation.push_str("path_camera_callable_base=material_words[frame.medium.x+17u];");
        }
        let metal = target.metal;
        let builtin_compute = target.supports_builtin_compute && !metal && (vulkan_compute_stage(mode, flight, target.blackwell_vulkan) || boundary_compute);
        let group_width = if builtin_compute { crate::passes::path::BUILTIN_SURFACE_WIDTH } else { crate::passes::path::GROUP_WIDTH };
        // The indirect dimension kernel and stage entry use the same grid. Keep the source
        // portable between release preparation and real Metal devices.
        let group_row = if metal {
            target.group_row
        } else { 1 };
        let wrapper=if builtin_compute {
            let surface_program = if prepared_surface { "Programs" } else { "NoPrograms" };
            if mode == AUTHORED_SURFACE_STAGE {
                format!("[shader(\"compute\")][numthreads({group_width},1,1)] void path_raygen(uint3 id:SV_DispatchThreadID) {{ uint word=path_settings.propagation.z==PATH_MARKER_WALK_EXIT_AUTHORED ? PATH_QUEUE_WALK_EXIT_AUTHORED : PATH_QUEUE_AUTHORED_SURFACE; if(id.x < path_pixels[header(word)]) {{ {invocation} prepare_authored_surface<Programs>(id); }} }}")
            } else if mode == PHOTON_SURFACE_STAGE {
                format!("[shader(\"compute\")][numthreads({group_width},1,1)] void path_raygen(uint3 id:SV_DispatchThreadID) {{ if(id.x < path_pixels[header(PATH_QUEUE_SURFACE)]) {{ {invocation} shade_photon_surface<{surface_program}>(id); }} }}")
            } else if mode == PHOTON_GATHER_STAGE {
                format!("[shader(\"compute\")][numthreads({group_width},1,1)] void path_raygen(uint3 id:SV_DispatchThreadID) {{ uint word=path_settings.propagation.z==PATH_MARKER_WALK_EXIT_PHOTON_GATHER ? PATH_QUEUE_WALK_EXIT : PATH_QUEUE_SURFACE; if(id.x < path_pixels[header(word)]) {{ {invocation} shade_photon_gather<{surface_program}>(id); }} }}")
            } else if mode == SURFACE_STAGE {
                format!("[shader(\"compute\")][numthreads({group_width},1,1)] void path_raygen(uint3 id:SV_DispatchThreadID) {{ uint word=path_settings.propagation.z==PATH_MARKER_WALK_EXIT ? PATH_QUEUE_WALK_EXIT : PATH_QUEUE_SURFACE; if(id.x < path_pixels[header(word)]) {{ {invocation} shade_opaque<{surface_program}>(id); }} }}")
            } else if mode == 10 {
                format!("[shader(\"compute\")][numthreads({group_width},1,1)] void path_raygen(uint3 gid:SV_GroupID, uint3 lid:SV_GroupThreadID) {{ {invocation} uint count=path_pixels[header(PATH_QUEUE_REGION_PREFIX)]; uint steps=gid.x<count ? (count-1u-gid.x)/65535u+1u : 0u; for(uint step=0u; step<steps; ++step) {{ prefix_regions_group(gid.x+step*65535u, lid.x); }} }}")
            } else {
                let entry = entry.replace("DispatchRaysIndex()", "id");
                let Launch::Queue(word) = row.launch else {
                    unreachable!("Vulkan compute path stage {mode} must use a queue launch");
                };
                format!("[shader(\"compute\")][numthreads({group_width},1,1)] void path_raygen(uint3 id:SV_DispatchThreadID) {{ if(id.x < path_pixels[header({word}u)]) {{ {invocation} {entry}; }} }}")
            }
        } else if metal {
            let entry=entry.replace("DispatchRaysIndex()", "id").replace("DispatchRaysDimensions().x", "path_settings.metal_dispatch.y");
            let bound=match row.launch {
                Launch::Camera=>"(path_settings.propagation.z==PATH_MARKER_REFILL_CAMERA ? path_pixels[PATH_STREAM_REFILL_DISPATCH] : path_settings.metal_dispatch.z)".to_owned(),Launch::Image=>"path_image_size().x".to_owned(),Launch::CatcherCamera=>"path_pixels[PATH_CATCHER_DISPATCH]".to_owned(),Launch::Reset=>"path_settings.metal_dispatch.y".to_owned(),
                Launch::StreamRefill=>"path_pixels[PATH_STREAM_REFILL_DISPATCH]".to_owned(),
                Launch::Queue(_) if mode==SURFACE_STAGE=>"path_pixels[path_settings.metal_dispatch.x]".to_owned(),
                Launch::Queue(word)=>{
                    let word=row.alias().and_then(|alias| Some((alias.marker, alias.queue_word()?))).map_or_else(||word.to_string(),
                        |(marker,alternate)|format!("(path_settings.propagation.z=={marker}u ? {alternate}u : {word}u)"));
                    format!("path_pixels[header({word})]")
                }
            };
            let flatten = match row.launch {
                Launch::Camera => "if(path_settings.propagation.z==PATH_MARKER_REFILL_CAMERA) { id.x+=id.y*group_row*group_width; } else { if(id.x>=path_settings.metal_dispatch.z) return; }",
                Launch::CatcherCamera => "if(id.x>=path_settings.metal_dispatch.z) return; id.x+=id.y*path_settings.metal_dispatch.z;",
                Launch::Reset | Launch::Image => "",
                Launch::Queue(_) | Launch::StreamRefill => "id.x += id.y * group_row * group_width;",
            };
            format!("[shader(\"compute\")][numthreads({group_width},1,1)] void path_raygen(uint3 id:SV_DispatchThreadID) {{ {flatten} if(id.x < {bound}) {{ {invocation} {entry}; }} }}")
        } else { format!("[shader(\"raygeneration\")] void path_raygen() {{ {invocation} {entry}; }}") };
        let transfer_helpers = programs::callable::closure_transfer_helpers();
        let dispatch = scene.programs.as_ref().map_or("typedef NoPrograms Programs;", |p| p.code.as_str());
        let body=format!("import vork_constants; import staged_transport; import frame; import variant; import closure; import surface_transfer;\n{dispatch}\nstatic const uint group_width = {group_width}u, group_row = {group_row}u;\n{transfer_helpers}{lit_receiver_layout}{stage_source}\n{photon_source}\n");
        let raygen=format!("{body}{wrapper}");
        // The medium leg's callable is compiled from the raygen's own source and
        // arguments, so the leg runs the same code on either side of the call.
        // Vulkan ray-tracing pipelines always split this leg out of the chord
        // loop so drivers do not duplicate or corrupt continuation state across
        // nested loop CallShader sites (RADV ACO < 25.3.4, NVIDIA 595.91.07).
        let medium_leg_unit = row.medium_leg_unit && !metal;
        let medium_leg_source = medium_leg_unit.then(|| format!(
            "{body}{}(inout MediumLegCall call) {{ medium_leg_unit<Programs>(call); }}", programs::callable::CALLABLE_ENTRY));
        let trace_libraries = std::env::var_os("VORK_TRACE_PATH_LIBRARIES").is_some();
        path_stage_event(|| serde_json::json!({"event": "path_stage_request", "mode": mode}));
        let trace_compile = |main: &str, started: std::time::Instant| {
            let seconds = started.elapsed().as_secs_f64();
            if trace_libraries {
                vork_slang::progress::line(format!("path stage build {main} {seconds:.3}s"));
            }
            path_stage_event(|| serde_json::json!({
                "event": "path_stage_compile", "entry": main, "mode": mode, "seconds": seconds,
            }));
        };
        let metal_callable_table = target.metal
            && !empty_traversal
            && !boundary_no_programs
            && !direct_coverage
            && !direct
            && requested.metal_callables.active(flight, full_flight_coverage);
        let compile=|scene:&Self, inputs, main:&'static str, entry, source:&str| {
            if let Some(cancel) = cancel { cancel.check()?; }
            let stage_program = path_stage_program(main);
            // A material can reconstruct the hit again for texture gradients.
            // Use the same interpolation in its callable and inlined forms.
            let surface_math = matches!(inputs, ShaderInputs::PathMaterialCallable)
                || (stage_program && mode == AUTHORED_SURFACE_STAGE);
            let callable_table = metal_callable_table && main == "path_raygen";
            let code = scene.with_entry_inputs(metal, false, true,main,Some(source),entry,inputs,None,|modules,args,ids,inputs,mut transforms| {
                // Keep the general shadow blocker's hit and optical routines out of
                // line on RT pipelines. Surface shading samples the dielectric in
                // its albedo integral, where a native call per quadrature point
                // slows warm frames.
                // Direct coverage embeds the blocker programs. Retaining nested
                // DontInline calls here hangs stage 12 on NVIDIA Vulkan 595 (Xid 109).
                if stage_program && mode == SHADOW_SHADING_STAGE && !no_film && !direct_coverage {
                    transforms.driver_inline=false;
                }
                let compiler=vork_slang::Compiler::discover();
                let cache=|hash|target.disk_cache.path("path-stage",if main=="path_material" {2} else {1},hash);
                let mut args=args.to_vec();
                if !metal && surface_math {
                    args.push("-DVORK_PRECISE_HIT_POSITION");
                }
                // The shared callable shell has no installed lamps. Use the
                // owning scene for both raygen and its medium-leg callable.
                if stage_program && self.face_images {
                    args.push("-DVORK_FACE_IMAGES");
                }
                if stage_program && mode == AUTHORED_SURFACE_STAGE {
                    args.push("-DVORK_AUTHORED_SURFACE_STAGE");
                }
                if stage_program && boundary_no_programs {
                    args.push("-DVORK_NO_IMPLICIT");
                    if self.boundary_constant_only {
                        args.push("-DVORK_CONSTANT_BOUNDARY_ONLY");
                    }
                    if mode == 14 {
                        args.push("-DVORK_NO_BOUNDARY_CONTACTS");
                        if !self.boundary_no_contacts {
                            args.push("-DVORK_BOUNDARY_DEFER_CONTACTS");
                        }
                    }
                }
                if stage_program && builtin_compute && mode == 10 {
                    args.push("-DVORK_REGION_PREFIX_GROUP");
                }
                if stage_program && row.photon {
                    args.push("-DVORK_PHOTON_STAGE");
                }
                // Use the installed scene here. The shared callable shell has
                // no carrier bindings of its own, even for bounded media.
                if stage_program && mode == MEDIUM_INTEGRATION_STAGE && !flight
                    && self.medium.as_ref().is_some_and(|m| m.world_only)
                {
                    args.push("-DVORK_WORLD_INTERVAL_ONLY");
                }
                if stage_program && mode == 32 && single_density
                    && self.medium.as_ref().is_some_and(|medium| !medium.local_lights) {
                    args.push("-DVORK_NO_LOCAL_MEDIUM_GUIDES");
                }
                if stage_program {
                    args.extend(STAGE_PRUNES.iter().filter(|prune| prune.applies(self, mode, flight)).map(|prune| prune.define));
                }
                if !metal && main == "path_raygen" && matches!(mode, SURFACE_STAGE | PHOTON_SURFACE_STAGE | PHOTON_GATHER_STAGE) && !self.gltf_dielectric_specular {
                    args.push("-DVORK_OPENPBR_SPECULAR");
                }
                if !metal && stage_program && matches!(mode, SURFACE_STAGE | PHOTON_SURFACE_STAGE | PHOTON_GATHER_STAGE) {
                    args.push("-DVORK_PATH_SURFACE_SLANG_OUTLINE");
                }
                if stage_program && target.inline_first_guides()
                    && matches!(mode, SURFACE_STAGE | 27 | crate::passes::path::stages::FIRST_OUTPUTS_STAGE)
                {
                    args.push("-DVORK_INLINE_FIRST_GUIDES");
                }
                if main == "path_raygen" {
                    if let Some(class) = self.surface_lamp_class(mode, flight, direct) {
                        args.push(class);
                        if class == "-DVORK_NO_LOCAL_SURFACE_SOURCES" {
                            args.push("-DVORK_NO_AREA_SPREAD");
                        }
                    }
                }
                if stage_program && variant == Some(MediumFirstOutputs::TriangleGuides) {
                    args.push("-DVORK_TRIANGLE_GUIDES");
                }
                if opaque_medium_outputs {
                    args.push("-DVORK_OPAQUE_FIRST_OUTPUTS");
                }
                if metal && stage_program && crate::proofs::Group::Coverage.disabled() {
                    args.push("-DVORK_AUDIT_COVERAGE");
                }
                if !metal {args.extend(["-profile","spirv_1_5"]);}
                if stage_program && !flight && row.lamp_hits && self.shared_lamp_hits {
                    args.push("-DVORK_SHARED_LAMP_HITS");
                }
                if stage_program && native_closest {
                    args.push("-DVORK_NATIVE_TRIANGLE_CLOSEST");
                    if metal && self.native_curve_closest { args.push("-DVORK_NATIVE_CURVE_CLOSEST"); }
                    if metal && !self.closest_filter_programs.is_empty() { args.push("-DVORK_FILTERED_TRIANGLE_CLOSEST"); }
                }
                if stage_program && native_shadow {
                    args.push("-DVORK_NATIVE_TRIANGLE_SHADOW");
                    if metal && self.native_curve_shadow { args.push("-DVORK_NATIVE_CURVE_SHADOW"); }
                }
                if stage_program && split_shadow {
                    args.push("-DVORK_SPLIT_SHADOW");
                }
                if stage_program && direct_coverage {
                    args.push("-DVORK_DIRECT_COVERAGE");
                }
                if stage_program && ((mode == CLOSEST_STAGE && self.opaque_procedural_closest)
                    || (mode == SHADOW_STAGE && self.opaque_procedural_shadow))
                {
                    args.push("-DVORK_OPAQUE_PROCEDURAL");
                }
                let fixed_engine = stage_program && !args.contains(&"-I") && inputs.is_empty();
                if stage_program && no_film {
                    args.push("-DVORK_NO_FILM");
                    if mode == SURFACE_STAGE && self.surface_response == SurfaceResponse::Base && !flight
                        && !pane_connection && !thin_sheet_connection {
                        args.push(BASE_SURFACE);
                    }
                }
                if stage_program && coverage_flight {
                    args.push("-DVORK_COVERAGE_FLIGHT");
                    if self.no_camera_optics {
                        args.push("-DVORK_NO_CAMERA_OPTICS");
                    }
                }
                if stage_program && (coverage_flight || flight_connection) && !self.path_fields {
                    args.push("-DVORK_NO_IMPLICIT");
                }
                if stage_program && inline_flight {
                    args.push("-DVORK_INLINE_FLIGHT");
                    if self.triangle_flight {
                        args.push("-DVORK_TRIANGLE_FLIGHT");
                    }
                    if full_flight_coverage {
                        args.push("-DVORK_FULL_FLIGHT_COVERAGE");
                    }
                }
                if stage_program && flight {
                    args.push("-DVORK_STAGED_PROPAGATION");
                }
                if main=="path_raygen" && medium_leg_unit {
                    args.push("-DVORK_MEDIUM_LEG_CALLABLE");
                }
                if stage_program && (inline_flight || row.staged_flight) {
                    args.extend(["-DVORK_STAGED_FLIGHT","-DVORK_PROPAGATION"]);
                }
                if main == "path_raygen" && mode == SURFACE_STAGE {
                    let &(variant, _, bound) = SURFACE_VARIANTS.iter()
                        .find(|(_, selector, _)| selector.is_none_or(|flag| args.contains(&flag)))
                        .expect("Surface variants need a fallback");
                    args.extend(bound);
                    path_stage_event(|| serde_json::json!({
                        "event": "path_surface_variant",
                        "variant": variant,
                        "defines": args.iter().filter(|arg| arg.starts_with("-D")).collect::<Vec<_>>(),
                    }));
                }
                let mut staged_modules;
                let modules = if !metal {
                    static BINDINGS: std::sync::LazyLock<String> = std::sync::LazyLock::new(||
                        crate::binding_abi::material_source_for(true));
                    staged_modules = modules.to_vec();
                    let bindings = staged_modules.iter_mut().find(|(name, _)| *name == "material_bindings")
                        .context("missing staged material binding declarations")?;
                    bindings.1 = BINDINGS.as_str();
                    staged_modules.as_slice()
                } else { modules };
                let entries=[entry];
                let math_mode = wgpu::ShaderMathMode::from_safe(
                    metal && vork_slang::metal_source::requests_safe_math(&args),
                );
                // Fixed stages with exclusively embedded imports can ship in the
                // release bundle. The target flags and full module graph are the key.
                if fixed_engine {
                    let fixed = !direct && !inline_flight;
                    let sensor_stage_53 = mode == 53 && self.camera.as_ref().is_some_and(|camera| camera.sensor);
                    let code = |bytes| {
                        let mut code = crate::passes::path::StageCode::new_with_math_mode(bytes, fixed, math_mode);
                        code.unit = main;
                        code.sensor_stage_53 = sensor_stage_53;
                        code.callable_table = callable_table;
                        code
                    };
                    let engine_inputs = |args: &[&str]| {
                        let mut hash = transforms.prefix((0,0,0));
                        for part in args.iter().copied().chain(modules.iter().flat_map(|&(name, text)| [name, text])) {
                            hash.update(&(part.len() as u64).to_le_bytes());
                            hash.update(part.as_bytes());
                        }
                        hash.finalize()
                    };
                    let engine_path = |args: &[&str]| target.disk_cache.path("path-engine", 1, engine_inputs(args));
                    let read_engine = |path: &Path| {
                        if check { crate::disk_cache::read(path) }
                        else { crate::disk_cache::read_artifact(path, Some) }
                    };
                    let path = engine_path(&args);
                    if key_only {
                        let key = format!("{} {}", engine_inputs(&args).to_hex(), args.join(" "));
                        return Ok(fixed.then(|| code(key.into_bytes())));
                    }
                    if let Some(bytes) = read_engine(&path) { return Ok(Some(code(bytes))); }
                    anyhow::ensure!(build != StageBuild::Installed, "missing prepared path stage {stage}");
                    // Release preparation qualifies the fixed engine. An offline scene
                    // check only compiles a caller if the scene changes its shader code.
                    if check && !inline_flight && !medium_sensor && !flight_sensor
                        && !(metal && mode == CLOSEST_STAGE && self.native_triangle_closest)
                        && !(mode == SHADOW_STAGE && (self.native_triangle_shadow || self.split_shadow))
                    {
                        return Ok(None);
                    }
                    if fixed && crate::setup_audit::enabled() {
                        anyhow::bail!("fixed path stage {stage} requires Slang compilation: {}", path.display());
                    }
                    let flight = path_compile_lock(&path);
                    let _flight = flight.lock().unwrap();
                    if let Some(cancel) = cancel { cancel.check()?; }
                    if let Some(bytes) = read_engine(&path) { return Ok(Some(code(bytes))); }
                    let start = std::time::Instant::now();
                    if fixed && medium_first_outputs && !self.setup_catalogue {
                        vork_slang::progress::line("Render: compiling the medium first-output pipeline for first use".into());
                    }
                    let mut bytes = compiler.compile_modules_with_work(
                        modules,
                        main,
                        &entries,
                        &args,
                        vork_slang::compile_memory::SlangStage::Path,
                    )?;
                    if transforms.localize_blends { bytes = compiler.localize_native_blends(&bytes)?; }
                    if transforms.driver_inline {
                        vork_slang::spirv::allow_driver_inlining(&mut bytes)?;
                    }
                    let _ = crate::disk_cache::write(&path, &bytes);
                    trace_compile(main, start);
                    return Ok(Some(code(bytes)));
                }
                if key_only { return Ok(None); }
                if build == StageBuild::Installed {
                    let identity = programs::cached_native_input_identity(&cache, &compiler, modules, main, &entries, &args, ids, inputs)?
                        .context("missing validated path stage inputs")?;
                    let mut hash = transforms.prefix((0, 0, 0));
                    hash.update(&identity.identity);
                    let bytes = crate::disk_cache::read(&cache(hash.finalize())).context("missing prepared path module")?;
                    let mut code = crate::passes::path::StageCode::new_with_math_mode(bytes, false, math_mode);
                    code.unit = main;
                    code.callable_table = callable_table;
                    return Ok(Some(code));
                }
                let receipt=programs::native_input_receipt_path(&cache,&compiler,modules,main,&entries,&args,ids,inputs)?;
                let flight = path_compile_lock(&receipt);
                let _flight=flight.lock().unwrap();
                if let Some(cancel) = cancel { cancel.check()?; }
                let started=std::time::Instant::now();
                let (identity,prepared)=programs::native_input_identity_with_work(&cache,&compiler,modules,main,&entries,&args,ids,inputs,vork_slang::compile_memory::SlangStage::Path)?;
                let (bytes,input)=programs::native_code(identity,prepared,inputs,&receipt,|identity| {
                    let mut hash=transforms.prefix((0,0,0)); hash.update(identity); cache(hash.finalize())
                },||compiler.prepare_identified_modules_with_work(modules,main,&entries,&args,ids,vork_slang::compile_memory::SlangStage::Path),|p|{
                    let mut bytes=p.compile()?;
                    trace_compile(main, started);
                    if transforms.localize_blends {bytes=compiler.localize_native_blends(&bytes)?;}
                    if transforms.driver_inline {vork_slang::spirv::allow_driver_inlining(&mut bytes)?;}
                    finish_path_unit(&compiler, metal, main, bytes)
                })?;
                if let Some(installed)=&scene.installed_inputs {installed.lock().unwrap().record(&input)?;}
                let mut code = crate::passes::path::StageCode::new_with_math_mode(bytes, false, math_mode);
                code.unit = main;
                code.callable_table = callable_table;
                anyhow::Ok(Some(code))
            })?;
            if target.check_spirv_shape && !metal && let Some(code) = &code {
                // Mode 28 (prepare_boundary_contact), mode 16 (attenuate_connection, for
                // shadow_skip_ior_scale), mode 9 (resolve_vertex with pane or thin-sheet
                // connections) intentionally run inline
                // ray queries on Vulkan compute. Surface/photon/authored-surface/upkeep
                // stages and callable-free mode 14 (which defers contacts to mode 28) stay
                // ray-query-free.
                let ray_query_compute = mode == BOUNDARY_CONTACT_STAGE
                    || mode == 16
                    || (mode == 9 && (pane_connection || thin_sheet_connection));
                if builtin_compute && main == "path_raygen" && !ray_query_compute {
                    vork_slang::spirv::check_compute_surface(&code.bytes)
                        .with_context(|| format!("stage {mode} {main} {}", code.digest))?;
                }
                let program = self.preparation_program.as_deref().unwrap_or(main);
                let kind = if entry.1 == "raygeneration" { "raygen" } else { entry.1 };
                let label = format!("{program} stage-{mode} {kind}");
                use vork_slang::spirv::RaygenQualification;
                let qualification = if check { RaygenQualification::ReportMissing } else { RaygenQualification::Required };
                vork_slang::spirv::check_program_shape(&code.bytes, Some(&label), qualification)
                    .with_context(|| format!("stage {mode} {main} {}", code.digest))?;
            }
            anyhow::Ok(code)
        };
        if native_shadow || split_shadow_trace || (native_closest && !metal) {
            let inputs = ShaderInputs::StagedPath { medium_bounds: None };
            let caller = compile(&scene, inputs, "path_raygen", ("path_raygen", if metal { "compute" } else { "raygeneration" }), &raygen)?;
            return Ok(vec![caller]);
        }
        if metal && mode == CLOSEST_STAGE && self.native_triangle_closest {
            let inputs = ShaderInputs::StagedPath { medium_bounds: None };
            let caller = compile(&scene,inputs,"path_raygen",("path_raygen","compute"),&raygen)?;
            if self.closest_filter_programs.is_empty() { return Ok(vec![caller]); }
            let mut coverage = self.clone();
            coverage.mesh_surface_calls = false;
            coverage.hit_attribute_table = true;
            coverage.evaluated_coverage = true;
            coverage.programs = if self.closest_filter_programs.iter().any(|&id| id != 0) {
                Some(Arc::new(programs.coverage_subset(&self.closest_filter_programs, self.aov_count)?))
            } else { None };
            coverage.program_trace = coverage.programs.as_ref().is_some_and(|p| p.requires_trace);
            let dispatch = coverage.programs.as_ref().map_or(
                "import stream; import material; struct ClosestCoverage { static const bool coverage = false; static bool gradient_material(uint object) { return false; } static float coverage_opacity(Varying v, bool entering, Coordinates k) { return authored_base_opacity(material_record(v.object), v.COLOR_0.a); } };",
                |p| p.code.as_str(),
            );
            let source = format!("import surface;\n{dispatch}\n{}", include_str!("passes/closest_coverage.slang"));
            let mut filter = compile(&coverage,inputs,"path_coverage",("path_coverage","compute"),&source)?;
            if let Some(filter) = &mut filter { filter.fixed = coverage.programs.is_none(); }
            return Ok(vec![caller,filter]);
        }
        let mut slots = vec![0];
        if material_stage {
            slots.extend(units.iter().enumerate().filter_map(|(i, unit)|
                (!check || unit.is_some()).then_some(i + 1)));
        }
        let compile_unit = |material:&Self,inputs,main:&'static str,source:&str| {
            if metal {
                let begin=source.find("[shader(\"callable\")] void path_material(inout ").context("missing material entry")?;
                let signature=&source[begin..];
                let ty=signature.split_once("inout ").unwrap().1.split_whitespace().next().unwrap();
                // A visible function receives a thread-local value. A structured
                // buffer of the actual type would impose packed buffer layout.
                let evaluator=signature.replacen("[shader(\"callable\")] void path_material", "void evaluate_unit",1);
                let source=format!(r#"{prefix}{evaluator}
struct VorkPayloadRef {{ uint unused; }};
[[vk::binding(29,0)]] RWStructuredBuffer<VorkPayloadRef> vork_payload : register(u29);
T load_payload<T>(T witness,RWStructuredBuffer<VorkPayloadRef> p) {{ __intrinsic_asm "vork_load_payload($0,$1)"; }}
void store_payload<T>(T value,RWStructuredBuffer<VorkPayloadRef> p) {{ __intrinsic_asm "vork_store_payload($0,$1)"; }}
[shader("compute")][numthreads(1,1,1)] void path_material() {{
    {ty} witness={{}}; var data=load_payload(witness,vork_payload);
    evaluate_unit(data);
    store_payload(data,vork_payload);
}}"#,prefix=&source[..begin]);
                return compile(material,inputs,main,("path_material","compute"),&source);
            }
            compile(material,inputs,main,("path_material","callable"),source)
        };
        let build_slot = |&slot: &usize| {
            if let Some(cancel) = cancel { cancel.check()?; }
            if let Some((code, changed)) = retained && !changed.contains(&slot) { return Ok(Some(code[slot].clone())); }
            if slot==0 {return compile(&scene,ShaderInputs::StagedPath { medium_bounds },"path_raygen",("path_raygen",if metal || builtin_compute {"compute"} else {"raygeneration"}),&raygen).map(|unit| unit.map(|mut code| {code.builtin_compute=builtin_compute; code}));}
            let Some(unit) = units[slot - 1].as_ref() else {
                return Ok((!key_only && !check).then(crate::passes::path::StageCode::unused));
            };
            let opacity_only = unit.code.contains("inout MeshCoverageCall ");
            let direct_emission_only = unit.code.contains("inout MeshEmissionCall ") && !unit.code.contains("surface_at<");
            let material=Self { revision_files:self.revision_files.clone(),installed_inputs:self.installed_inputs.clone(),
                programs:Some(Arc::new(unit.clone())),aov_count:unit.aov_count,attributes:0,hit_attribute_table:true,
                program_trace:unit.requires_trace,
                opacity_only, direct_emission_only,
                procedural_hits:self.procedural_hits,path_fields:self.path_fields,
                no_points:self.no_points,no_gltf_tint:self.no_gltf_tint,
                native_curves:self.native_curves,mesh_surface_calls:scene.mesh_surface_calls,..Default::default() };
            let source=crate::forward_variant::variant_module(0,false,false,true,None,&unit.code);
            let started = std::time::Instant::now();
            // These evaluators can also be linked directly into the medium
            // stage. Use its math and optimization settings at either entry.
            let inputs = if slot > first_medium_unit {
                ShaderInputs::PathMediumCallable {
                    motion_grids: self.medium.as_ref().is_some_and(|native| native.motion_grids),
                    dense_grids_only: self.medium.as_ref().is_some_and(|native| native.dense_grids_only),
                }
            } else {
                ShaderInputs::PathMaterialCallable
            };
            let code = compile_unit(&material, inputs, "path_material", &source)?;
            if trace_libraries && let Some(code) = &code {
                vork_slang::progress::line(format!("path material input {slot} {} {:.6}s", code.digest, started.elapsed().as_secs_f64()));
            }
            if let (Some(hook), Some(code)) = (on_callable, &code) {
                hook(slot, code)?;
            }
            Ok(code)
        };
        // Schedule largest authored material units first (longest-processing-time
        // order) while preserving original slot indices in the output vector so
        // heavy Blend/procedural shaders never become late parallel tail stragglers.
        let build_slots_parallel = |limit: usize| -> anyhow::Result<Vec<Option<crate::passes::path::StageCode>>> {
            let mut order: Vec<(usize, usize)> = slots.iter().copied().enumerate().collect();
            order.sort_by(|&(ai, a), &(bi, b)| {
                let weight = |slot: usize| -> usize {
                    if slot == 0 {
                        usize::MAX
                    } else {
                        units.get(slot - 1)
                            .and_then(|u| u.as_ref())
                            .map_or(0, |u| u.code.len() + u.modules.iter().map(|(_, s)| s.len()).sum::<usize>())
                    }
                };
                weight(b).cmp(&weight(a)).then_with(|| ai.cmp(&bi))
            });
            let built = programs::parallel_map_with_limit(&order, limit, |&(_, slot)| build_slot(&slot))?;
            let mut out = vec![None; slots.len()];
            for ((idx, _), code) in order.into_iter().zip(built) {
                out[idx] = code;
            }
            Ok(out)
        };
        let compile_environment=|| {
            let env_scene=Self {camera:scene.camera.clone(), environment:self.environment.clone(),
                revision_files:self.revision_files.clone(),installed_inputs:self.installed_inputs.clone(),..Default::default()};
            let source=r#"import frame; import vork_prelude; import vork_material_table; import camera_dispatch; import camera_environment;
                [[vk::binding(27,0)]] StructuredBuffer<uint> path_environment_images : register(t17);
                export float4 camera_environment_image(uint address,float2 uv) {
                    return environment_image_at(path_environment_images,material_words,address,uv);
                }
                [shader("callable")] void path_material(inout PathCameraRay ray) {
                    ray.weight=primary_environment(frame.medium.z,mul(float4(ray.origin,0.),frame.environment_rotation).xyz,
                        normalize(mul(float4(ray.direction,0.),frame.environment_rotation).xyz),frame.scene.x);
                }"#;
            compile_unit(&env_scene,ShaderInputs::PathEnvironment,
                PATH_ENVIRONMENT_UNIT,source)
        };
        // The leg follows the propagation and camera units in the callable table.
        let append_medium_leg = |mut code: Vec<Option<crate::passes::path::StageCode>>| -> anyhow::Result<_> {
            if let Some(source) = &medium_leg_source {
                code.push(compile(&scene,ShaderInputs::StagedPath { medium_bounds },MEDIUM_LEG_MAIN,("path_material","callable"),source)?);
            }
            Ok(code)
        };
        if mode==4 && self.propagation.is_some() && self.environment.as_ref().is_some_and(|env|env.constant_camera.is_none()) {
            return Ok(vec![build_slot(&0)?,compile_environment()?]);
        }
        if (row.flight == crate::passes::path::stages::Flight::Only || coverage_flight)
            && let Some(propagation)=&self.propagation {
            let mut code=build_slots_parallel(4)?;
            // Coverage resumes the same propagation callable as closest hit.
            // Preserve its slot without compiling the unused density programs.
            if coverage_flight && !check {
                let densities = self.medium.as_ref().map_or(0, |m| m.point_entries.len());
                code.resize_with(code.len() + densities, || (!key_only).then(crate::passes::path::StageCode::unused));
            }
            // Sensor tables use the slot immediately after the propagation unit.
            if !inline_flight || (mode == 52 && self.camera.as_ref().is_some_and(|c| c.sensor)) {
                let propagation_scene=Self { propagation:Some(propagation.clone()),revision_files:self.revision_files.clone(),
                    installed_inputs:self.installed_inputs.clone(),..Default::default() };
                code.push(compile_unit(&propagation_scene,ShaderInputs::StagedPath { medium_bounds: None },"path_propagation_unit",
                    include_str!("passes/path_propagation_unit.slang"))?);
            }
            if row.sensor == Sensor::Flight && let Some(camera)=&self.camera && camera.sensor {
                for unit in &camera.units {
                    let sensor_scene=Self { camera:Some(unit.clone()),revision_files:self.revision_files.clone(),
                        installed_inputs:self.installed_inputs.clone(),..Default::default() };
                    code.push(compile_unit(&sensor_scene,ShaderInputs::StagedPath { medium_bounds: None },"path_camera_unit",
                        "import camera_dispatch; [shader(\"callable\")] void path_material(inout CameraCall call) {call.ray.weight=sensor_dispatch(1u,call.base,call.sensor);}")?);
                }
            }
            return append_medium_leg(code);
        }
        let admission_environment=mode==1 && self.path_environment_prepass()
            || mode==31 && self.propagation.is_some() && self.environment.as_ref().is_some_and(|env|env.constant_camera.is_none());
        if admission_environment && self.camera.as_ref().is_none_or(|camera|camera.units.is_empty()) {
            return Ok(vec![build_slot(&0)?,compile_environment()?]);
        }
        if let Some(camera) = &self.camera && !camera.units.is_empty()
            && (matches!(row.launch, Launch::Camera | Launch::CatcherCamera) || camera.sensor && row.sensor.appends_camera_units()) {
            let mut code = build_slots_parallel(usize::MAX)?;
            if let Some((previous,_)) = retained {
                code.extend(previous[slots.len()..].iter().cloned().map(Some));
                return Ok(code);
            }
            for unit in &camera.units {
                let camera_scene = Self { camera:Some(unit.clone()), revision_files:self.revision_files.clone(),
                    installed_inputs:self.installed_inputs.clone(), ..Default::default() };
                code.push(compile_unit(&camera_scene,ShaderInputs::StagedPath { medium_bounds: None },"path_camera_unit",
                    "import camera_dispatch; [shader(\"callable\")] void path_material(inout CameraCall call) {if (call.sensing) call.ray.weight=sensor_dispatch(1u,call.base,call.sensor); else call.ray=camera_dispatch(1u,call.base,call.context);}")?);
            }
            if admission_environment {
                code.push(compile_environment()?);
            }
            return Ok(code);
        }
        if slots.len() == 1 || retained.is_some_and(|(_, changed)| changed.len() <= 1) {
            // Release preparation keeps each worker's checked imports for the next stage.
            let mut out = Vec::with_capacity(slots.len());
            for slot in &slots {
                out.push(build_slot(slot)?);
            }
            return append_medium_leg(out);
        }
        append_medium_leg(build_slots_parallel(usize::MAX)?)
    }
}

#[cfg(test)]
#[test]
fn secondary_hit_roles_separate_coverage_and_shadow_subsets() {
    let mut empty_cov = programs::Native::default();
    empty_cov.code = "import program_dispatch;\nstruct Programs : IProgram {}".into();
    let mut partial_cov = programs::Native::default();
    partial_cov.code = "import program_dispatch;\nstruct Programs : IProgram {}".into();
    partial_cov.modules.push(("program_a".into(), String::new()));
    partial_cov.modules.push(("program_dispatch".into(), "program_dispatch".into()));
    let mut all = programs::Native {
        camera: vec![programs::Native::default(), programs::Native::default()],
        receivers: Some(Box::new(empty_cov)),
        ..Default::default()
    };
    let mut scene = SlangScene::default();
    let (cov_ty, cov, sh_ty, sh) = scene.secondary_hit_roles(&all);
    assert_eq!((cov_ty, cov.is_none(), sh_ty, sh.is_none()), ("NoPrograms", true, "NoPrograms", true));

    all.receivers = Some(Box::new(partial_cov.clone()));
    let (cov_ty, cov, sh_ty, sh) = scene.secondary_hit_roles(&all);
    assert_eq!(cov_ty, "CoveragePrograms");
    assert_eq!(sh_ty, "CoveragePrograms");
    assert!(sh.is_none());
    let cov = cov.expect("prefixed coverage dispatcher");
    assert!(cov.code.contains("struct CoveragePrograms :"));
    assert!(cov.modules.iter().any(|(name, _)| name == "coverage_program_dispatch"));

    scene.connection_transmission = true;
    let mut shadow_native = partial_cov;
    shadow_native.prefix_modules("shadow_", Some("ShadowPrograms"));
    scene.secondary_shadow_subset = Some(Some(Arc::new(shadow_native)));
    let (cov_ty, _, sh_ty, sh) = scene.secondary_hit_roles(&all);
    assert_eq!((cov_ty, sh_ty, sh.is_some()), ("CoveragePrograms", "ShadowPrograms", true));

    scene.secondary_shadow_subset = Some(None);
    let (_, _, sh_ty, sh) = scene.secondary_hit_roles(&all);
    assert_eq!((sh_ty, sh.is_none()), ("NoPrograms", true));
}

#[cfg(test)]
#[test]
fn screen_solid_evaluate_o0_scopes_to_blackwell_vulkan_shadowless_screen_refraction() -> anyhow::Result<()> {
    use crate::forward_variant::{FEATURE_SOLID_TRANSMISSION, FEATURE_SPECIALIZED, FEATURE_TRANSMISSION};
    use crate::pipelines::{ProgramKernel, ShadeStage};

    let adapter = |name: &str, vendor: u32, device: u32, driver_info: &str, backend: wgpu::Backend| wgpu::AdapterInfo {
        name: name.into(),
        vendor,
        device,
        device_type: wgpu::DeviceType::DiscreteGpu,
        device_pci_bus_id: String::new(),
        driver: if vendor == crate::constants::NVIDIA_VENDOR_ID { "NVIDIA".into() } else { String::new() },
        driver_info: driver_info.into(),
        backend,
        subgroup_min_size: 32,
        subgroup_max_size: 32,
        transient_saves_memory: false,
    };

    // Affected NVIDIA Blackwell Vulkan adapters (PCI IDs 0x2900..=0x2fff and synthetic names).
    let rtx_5090 = adapter("NVIDIA GeForce RTX 5090", crate::constants::NVIDIA_VENDOR_ID, 0x2b85, "595.112.07", wgpu::Backend::Vulkan);
    let rtx_pro_6000 = adapter("NVIDIA RTX PRO 6000 Blackwell Server Edition", crate::constants::NVIDIA_VENDOR_ID, 0x2bb5, "620.70.06", wgpu::Backend::Vulkan);
    let rtx_5080 = adapter("NVIDIA GeForce RTX 5080", crate::constants::NVIDIA_VENDOR_ID, 0x2c02, "595.112.07", wgpu::Backend::Vulkan);
    let rtx_5070 = adapter("NVIDIA GeForce RTX 5070", crate::constants::NVIDIA_VENDOR_ID, 0x2f04, "595.112.07", wgpu::Backend::Vulkan);
    let rtx_5060_laptop = adapter("NVIDIA GeForce RTX 5060 Laptop GPU", crate::constants::NVIDIA_VENDOR_ID, 0x2d19, "591.44", wgpu::Backend::Vulkan);
    let rtx_5090_synthetic = adapter("NVIDIA GeForce RTX 5090", crate::constants::NVIDIA_VENDOR_ID, 0, "595.112.07", wgpu::Backend::Vulkan);
    for info in [&rtx_5090, &rtx_pro_6000, &rtx_5080, &rtx_5070, &rtx_5060_laptop, &rtx_5090_synthetic] {
        assert!(nvidia_blackwell_vulkan(info), "expected Blackwell Vulkan match for {info:?}");
    }

    // Unaffected adapters: same-driver RTX 4090, L4, L40S, RTX 5000/500 Ada, AMD, Metal, DX12.
    let rtx_4090 = adapter("NVIDIA GeForce RTX 4090", crate::constants::NVIDIA_VENDOR_ID, 0x2684, "595.112.07", wgpu::Backend::Vulkan);
    let l4 = adapter("NVIDIA L4", crate::constants::NVIDIA_VENDOR_ID, 0x27b8, "595.91.07", wgpu::Backend::Vulkan);
    let l40s = adapter("NVIDIA L40S", crate::constants::NVIDIA_VENDOR_ID, 0x26b9, "620.70.06", wgpu::Backend::Vulkan);
    let rtx_5000_ada = adapter("NVIDIA RTX 5000 Ada Generation", crate::constants::NVIDIA_VENDOR_ID, 0x26b2, "595.112.07", wgpu::Backend::Vulkan);
    let rtx_5000_ada_synthetic = adapter("NVIDIA RTX 5000 Ada Generation", crate::constants::NVIDIA_VENDOR_ID, 0, "595.112.07", wgpu::Backend::Vulkan);
    let rtx_500_ada_synthetic = adapter("NVIDIA RTX 500 Ada Generation Laptop GPU", crate::constants::NVIDIA_VENDOR_ID, 0, "595.112.07", wgpu::Backend::Vulkan);
    let amd = adapter("AMD Radeon RX 7900 XTX", 0x1002, 0x744c, "25.3.4", wgpu::Backend::Vulkan);
    let metal_m4 = adapter("Apple M4", 0, 0, "", wgpu::Backend::Metal);
    let dx12_5090 = adapter("NVIDIA GeForce RTX 5090", crate::constants::NVIDIA_VENDOR_ID, 0x2b85, "595.112.07", wgpu::Backend::Dx12);
    for info in [&rtx_4090, &l4, &l40s, &rtx_5000_ada, &rtx_5000_ada_synthetic, &rtx_500_ada_synthetic, &amd, &metal_m4, &dx12_5090] {
        assert!(!nvidia_blackwell_vulkan(info), "unexpected Blackwell Vulkan match for {info:?}");
    }

    let scene = SlangScene { no_shadow_containment: true, ..Default::default() };
    let solid = FEATURE_SPECIALIZED | FEATURE_TRANSMISSION | FEATURE_SOLID_TRANSMISSION;
    let thin = FEATURE_SPECIALIZED | FEATURE_TRANSMISSION;
    let eval_table = ProgramKernel::Decoupled {
        stage: ShadeStage::Evaluate, features: solid, subsurface: false, emitter_profiles: false, boundaries: 0,
    };
    let eval_prog = ProgramKernel::Decoupled {
        stage: ShadeStage::EvaluateProgram(1), features: solid, subsurface: false, emitter_profiles: false, boundaries: 0,
    };
    let eval_prepared = ProgramKernel::Decoupled {
        stage: ShadeStage::EvaluatePrepared, features: solid, subsurface: false, emitter_profiles: false, boundaries: 0,
    };
    let eval_unspecialized = ProgramKernel::Decoupled {
        stage: ShadeStage::Evaluate, features: 0, subsurface: false, emitter_profiles: false, boundaries: 0,
    };
    let eval_thin = ProgramKernel::Decoupled {
        stage: ShadeStage::Evaluate, features: thin, subsurface: false, emitter_profiles: false, boundaries: 0,
    };
    let eval_opaque = ProgramKernel::Decoupled {
        stage: ShadeStage::EvaluateOpaque, features: solid, subsurface: false, emitter_profiles: false, boundaries: 0,
    };

    // Blackwell Vulkan + shadowless + screen refraction + solid transmission uses -O0 and bypasses shipped -O2 shaders.
    assert!(scene.screen_solid_evaluate_o0(false, true, false, Some(eval_table)));
    assert!(scene.screen_solid_evaluate_o0(false, true, false, Some(eval_prepared)));
    assert!(scene.screen_solid_evaluate_o0(false, true, false, Some(eval_prog)));
    assert!(scene.screen_solid_evaluate_o0(false, true, false, Some(eval_unspecialized)));
    assert!(scene.shipped_surface_interface(eval_table, false, true, false).is_none());

    // Unaffected Vulkan adapters keep shipped shaders and provisional fallbacks.
    assert!(!scene.screen_solid_evaluate_o0(false, false, false, Some(eval_table)));
    assert!(!scene.screen_solid_evaluate_o0(false, false, false, Some(eval_prepared)));
    assert!(!scene.screen_solid_evaluate_o0(false, false, false, Some(eval_prog)));
    assert!(!scene.screen_solid_evaluate_o0(false, false, false, Some(eval_unspecialized)));
    assert_eq!(scene.shipped_surface_interface(eval_table, false, false, false), Some((0, false)));

    // Metal, ray shadows, ray refraction, environment refraction, thin-only, and opaque stay unchanged even on Blackwell.
    assert!(!scene.screen_solid_evaluate_o0(true, true, false, Some(eval_table)));
    assert!(!scene.screen_solid_evaluate_o0(false, true, true, Some(eval_table)));
    assert!(!scene.screen_solid_evaluate_o0(false, true, false, Some(eval_thin)));
    assert!(!scene.screen_solid_evaluate_o0(false, true, false, Some(eval_opaque)));
    let env_only = SlangScene { no_screen_refraction: true, ..scene.clone() };
    assert!(!env_only.screen_solid_evaluate_o0(false, true, false, Some(eval_table)));
    let ray_refract = SlangScene { ray_refraction: true, ..scene.clone() };
    assert!(!ray_refract.screen_solid_evaluate_o0(false, true, false, Some(eval_table)));

    // End-to-end SlangForward selection on affected (RTX 5090 / RTX PRO 6000) vs unaffected (RTX 4090 / L4 / AMD) adapters.
    let mut renderer = pollster::block_on(crate::Renderer::create(
        crate::DeviceNeeds::ALL, crate::DeviceMode::Noop(crate::NoopWork::Recipes),
    ))?;
    for unaffected in [&rtx_4090, &l4, &l40s, &amd] {
        renderer.adapter_info = unaffected.clone();
        let forward = SlangForward::new(&renderer, false, scene.clone());
        assert_eq!(forward.camera_generic(eval_unspecialized).unwrap().name, "camera_0_evaluate");
        assert_eq!(forward.surface_fixed(eval_table).unwrap().0.name, "surface_evaluate_0_0_0_0");
        assert_eq!(forward.camera_provisional_fallback(eval_unspecialized).unwrap().name, "camera_0_evaluate");
        assert_eq!(forward.camera_provisional_fallback(eval_table).unwrap().name, "camera_0_evaluate");
        assert_eq!(forward.camera_provisional_fallback(eval_prepared).unwrap().name, "camera_0_evaluate");
        assert_eq!(forward.camera_provisional_fallback(eval_prog).unwrap().name, "camera_0_evaluate");
    }
    for affected in [&rtx_5090, &rtx_pro_6000] {
        renderer.adapter_info = affected.clone();
        let forward = SlangForward::new(&renderer, false, scene.clone());
        assert!(forward.camera_generic(eval_unspecialized).is_none());
        assert!(forward.surface_fixed(eval_table).is_none());
        assert!(forward.camera_provisional_fallback(eval_unspecialized).is_none());
        assert!(forward.camera_provisional_fallback(eval_table).is_none());
        assert!(forward.camera_provisional_fallback(eval_prepared).is_none());
        assert!(forward.camera_provisional_fallback(eval_prog).is_none());
        assert_eq!(forward.camera_provisional_fallback(eval_thin).unwrap().name, "camera_0_evaluate");
        assert_eq!(forward.camera_provisional_fallback(eval_opaque).unwrap().name, "camera_0_evaluate_opaque");
    }

    // Verify with_entry_inputs appends -O0 only for affected Blackwell Vulkan shadowless evaluation kernels.
    let collect_args = |blackwell, ray_shadows| {
        let mut collected = Vec::new();
        scene.with_entry_inputs(false, blackwell, ray_shadows, "decoupled_programs", Some(""), ("decoupled_programs", "compute"),
            ShaderInputs::General(Some(eval_table)), None, |_, args, _, _, _| {
                collected = args.iter().map(|s| (*s).to_owned()).collect();
            });
        collected
    };
    assert!(collect_args(true, false).iter().any(|a| a == "-O0"));
    assert!(!collect_args(false, false).iter().any(|a| a == "-O0"));
    assert!(!collect_args(true, true).iter().any(|a| a == "-O0"));
    Ok(())
}

#[test]
fn shipped_ray_tracing_evaluators_exclude_procedural_hits_and_curves() -> anyhow::Result<()> {
    use crate::pipelines::{ProgramKernel, ShadeStage};
    let renderer = pollster::block_on(crate::Renderer::create(
        crate::DeviceNeeds::ALL, crate::DeviceMode::Noop(crate::NoopWork::Recipes),
    ))?;
    let eval_opaque = ProgramKernel::Decoupled {
        stage: ShadeStage::EvaluateOpaque, features: 0, subsurface: false, emitter_profiles: false, boundaries: 0,
    };
    let eval_prepared = ProgramKernel::Decoupled {
        stage: ShadeStage::EvaluatePreparedOpaque, features: 0, subsurface: false, emitter_profiles: false, boundaries: 0,
    };
    let gi = ProgramKernel::Gi { features: 0, emitter_profiles: false };
    let probes = ProgramKernel::Probes { features: 0, directional: false };
    for scene in [
        SlangScene { native_curves: true, procedural_hits: true, no_shadow_containment: true, ..Default::default() },
        SlangScene { native_curves: false, procedural_hits: true, no_shadow_containment: true, ..Default::default() },
    ] {
        // Ray-shadowed camera evaluators and secondary ray kernels must not pick shipped triangle-only modules.
        let with_rays = SlangForward::new(&renderer, true, scene.clone());
        assert!(with_rays.surface_fixed(eval_opaque).is_none());
        assert!(with_rays.camera_generic(eval_opaque).is_none());
        assert!(with_rays.camera_generic(eval_prepared).is_none());
        assert!(with_rays.surface_fixed(gi).is_none());
        assert!(with_rays.surface_fixed(probes).is_none());
        // Shadowless, probe-free camera evaluation traces no rays and can still reuse shipped table evaluators.
        let no_rays = SlangForward::new(&renderer, false, scene.clone());
        assert!(no_rays.surface_fixed(eval_opaque).is_some());
        assert!(no_rays.camera_generic(eval_opaque).is_some());
        // Probe-enabled camera evaluation traces probe rays and must also bypass shipped modules.
        let with_probes = SlangForward::new(&renderer, false, SlangScene { probes: true, ..scene });
        assert!(with_probes.surface_fixed(eval_opaque).is_none());
        assert!(with_probes.camera_generic(eval_opaque).is_none());
    }
    Ok(())
}
