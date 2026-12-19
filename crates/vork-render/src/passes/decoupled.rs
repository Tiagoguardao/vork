//! Decoupled shading (shaders/decoupled.slang, decoupled_merge.slang). Each
//! scene-time stratum collects spatial visibility samples into per-pixel slots,
//! then shades each slot once into resolved HDR. Static exposures collect all
//! spatial samples together; sampled shutters retain one sample per time stratum.
//! Transparent draws list their fragments in front of each pass's opaque depth;
//! the merge folds them into the same slots, and the shade blends them front to
//! back over the opaque slots per visibility sample.
use crate::*;
use crate::pipelines::ShadeStage;
use vork_slang::registry::{
    CAMERA_BIN_COUNT, CAMERA_BIN_DISPATCH_LIMIT, CAMERA_BIN_GROUP_WIDTH, CAMERA_BIN_WORDS,
    CAMERA_IMPLICIT_SLOTS, INCIDENT_GATHER_RADIUS, REFLECTION_GATHER_RADIUS,
};

const CAMERA_BIN_BYTES: u64 = CAMERA_BIN_WORDS as u64 * size_of::<u32>() as u64;

// Tag zero has separate general and opaque table evaluation bins.
const TABLE_MATERIAL_BINS: u32 = 2;

fn table_only(material_count: u32) -> bool {
    material_count == TABLE_MATERIAL_BINS
}

fn studio_receivers(plan: &crate::plan::ScenePlan, render: &vork_scene::Render) -> bool {
    plan.effects.studio_contact
        && plan.effects.fuse_controls()
        && !plan.transparent
        && !plan.effects.subsurface
        && render.settings.pinhole_instant
        && render.settings.samples == 1
}

fn camera_bin_count_word(material: usize) -> usize {
    material * CAMERA_BIN_WORDS as usize + CAMERA_BIN_COUNT as usize
}

pub(crate) fn camera_bin_groups(words: &[u32], count_word: usize) -> u32 {
    words[count_word].div_ceil(CAMERA_BIN_GROUP_WIDTH)
}
use constants::{EVALUATION_BAND_RECORDS, EVALUATION_ESTIMATE_HEADROOM, EVALUATION_MEMORY_SHARE, VISIBILITY_DIFFUSION_WORDS, VISIBILITY_KEY_WORDS, VISIBILITY_REFLECTION_WORDS, REFLECTION_CLASSES, VISIBILITY_SLOTS};

/// Host allocation and generated shade modules must select the same slot source.
/// Diffusion traverses merged slots to match center and donor objects; reflections
/// use the opaque dense-zero record in either one-sample representation.
pub(crate) fn direct_visibility(samples:u32, transparent:bool, diffusion:bool)->bool {samples==1 && !transparent && !diffusion}

/// What sizes a camera view's whole-frame bindings, besides its extent and samples.
#[derive(Clone, Copy)]
pub(crate) struct ViewShape {
    pub(crate) transparent: bool,
    pub(crate) diffusion: bool,
    pub(crate) reflections: bool,
    pub(crate) screen_refraction: bool,
    /// Every material is a table material.
    pub(crate) table_only: bool,
    /// Active solid capacity retained for each camera ray in a shading band.
    pub(crate) boundaries: u32,
    /// Mesh corners across drawn instances, or no estimate for procedural topology.
    pub(crate) mesh_corners: Option<u64>,
    /// Installed overflow-pool reservation.
    pub(crate) reserved: u32,
}
impl ViewShape {
    pub(crate) fn new(plan: &crate::plan::ScenePlan, table_only: bool, boundaries: u32, reserved: u32, mesh_corners: Option<u64>) -> Self {
        Self {
            mesh_corners,
            transparent: plan.transparent,
            diffusion: plan.effects.subsurface,
            reflections: plan.effects.reflections,
            screen_refraction: plan.screen_refraction,
            table_only,
            boundaries,
            reserved,
        }
    }

    fn composition_weights(self) -> bool {
        self.transparent && (self.reflections || (self.diffusion && !self.screen_refraction))
    }

    fn composition_bytes(self) -> u64 {
        (u64::from(self.transparent) * COMPOSITION_ORDER_WORDS
            + u64::from(self.composition_weights()) * COMPOSITION_WEIGHT_WORDS) * 4
    }

    fn direct_keys(self, samples: u32) -> bool {
        direct_visibility(samples, self.transparent, self.diffusion)
    }
}
pub(crate) fn mesh_corners(draws: &[install::Draw]) -> Option<u64> {
    draws.iter().try_fold(0u64, |total, draw| {
        if draw.computed || draw.implicit.is_some() || draw.pulled_points || draw.curves.is_some()
            || draw.procedural_points.is_some() || draw.displacement.is_some() {
            return None;
        }
        Some(total.saturating_add(u64::from(draw.count) * draw.instances.len() as u64))
    })
}
/// Speculative overflow is optional; measured reservation demand is mandatory.
/// Bound the film-footprint estimate by every dependent binding.
fn visibility_pool(limits: &wgpu::Limits, shape: ViewShape, extent: [u32; 2], samples: u32) -> u64 {
    if shape.direct_keys(samples) {return 0;}
    let pixels = u64::from(extent[0]) * u64::from(extent[1]);
    let limit = limits.max_storage_buffer_binding_size.min(limits.max_buffer_size);
    let mut radius = [0.5_f32; 2];
    for i in 0..samples {
        let offset = crate::sampling::offset(i as usize, samples as usize);
        for axis in 0..2 { radius[axis] = radius[axis].max(offset[axis].abs()); }
    }
    // An opaque triangle interior uses one key and an ordinary edge two.
    // Estimate crossings beyond four keys from the footprint around mesh
    // corners. Thin overlapping geometry can exceed the estimate and replay.
    let sites = if shape.transparent { pixels } else { shape.mesh_corners.unwrap_or(pixels).min(pixels) };
    let estimate = sites * (4. * radius[0] * radius[1]).ceil() as u64;
    // Opaque visibility contributes at most one key per sample. Only keys
    // beyond the dense slots can reach the overflow list. A reservation from
    // a different view cannot raise this physical bound.
    let maximum = if shape.transparent { u64::MAX } else {
        pixels * u64::from(samples.saturating_sub(VISIBILITY_SLOTS))
    };
    let demand = u64::from(shape.reserved).min(maximum);
    let target = estimate.max(demand.next_power_of_two()).min(maximum);
    let (mut lo, mut hi) = (0, target.min(u64::from(u32::MAX)));
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        let bindings=view_bindings_with_pool(shape, extent, samples, mid);
        // Splitting fields must not enlarge the speculative overflow reservation.
        // Keep its existing one-allocation target; measured demand below can grow
        // past that target and is checked against the individual field limits.
        if bindings.iter().all(|(_, bytes)| *bytes <= limit)
            && bindings[3].1*u64::from(VISIBILITY_REFLECTION_WORDS)<=limits.max_buffer_size {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo.max(demand)
}
fn reflection_field_bytes(records: u64) -> u64 {
    (records * 4).div_ceil(256) * 256
}

fn view_bindings(limits: &wgpu::Limits, shape: ViewShape, extent: [u32; 2], samples: u32) -> [(&'static str, u64); 5] {
    view_bindings_with_pool(shape, extent, samples, visibility_pool(limits, shape, extent, samples))
}
// At one visibility sample the camera sample table already contains every
// occupied slot's centroid and lens offset. Its footprint has zero variance.
fn metadata_words(samples: u32) -> u64 {
    u64::from(if samples == 1 { vork_slang::registry::CAMERA_SINGLE_METADATA_WORDS }
        else { vork_slang::registry::CAMERA_EVALUATION_METADATA_WORDS })
}
/// Byte sizes of a view's whole-frame storage bindings and minimum containment
/// band. The metadata binding must leave room for at least one tile row.
fn view_bindings_with_pool(shape: ViewShape, [w, h]: [u32; 2], samples: u32, pool: u64) -> [(&'static str, u64); 5] {
    let pixels = u64::from(w) * u64::from(h);
    let direct_keys = shape.direct_keys(samples);
    // SlotLayout: dense slots and a list head per pixel, then the pool.
    // Transparent views append the merge's sorted index, one head per pixel
    // and one link per pool entry.
    let stride = u64::from(VISIBILITY_KEY_WORDS + samples.div_ceil(32));
    let index_words = if shape.transparent {pixels + pool} else {0};
    let slots = if direct_keys {4} else {4 * (pixels * (u64::from(VISIBILITY_SLOTS) * stride + 1) + 1 + pool * (1 + stride) + index_words)};
    let records = if direct_keys {pixels} else {pixels * u64::from(VISIBILITY_SLOTS) + pool};
    // Slot records, then (transparent scenes) per-sample transmittance (CameraTransmittance);
    // one table evaluation per pixel needs neither (decoupled.slang direct_evaluations).
    let metadata = if direct_keys && shape.table_only {4} else {
        records * metadata_words(samples) * 4
            + if shape.transparent {pixels * u64::from(samples) * 4} else {0}
    };
    // Camera and refraction diffusion use separate bindings of equal size.
    let subsurface = if shape.diffusion {records * u64::from(VISIBILITY_DIFFUSION_WORDS) * 4} else {4};
    // Direct visibility has one receiver per pixel; merged visibility keeps one
    // per dense/pool slot. Each packed field is a separate binding.
    let reflections = if shape.reflections { reflection_field_bytes(records) } else {256};
    let guides = if shape.reflections {pixels * u64::from(REFLECTION_CLASSES) * 4} else {4};
    // Leave room for at least one tile row of containment beside the whole-frame
    // metadata, including when the speculative visibility pool fills a binding.
    let metadata=metadata+occupancy_row_bytes(w,samples,shape.boundaries)*u64::from(h.min(TILE));
    [("visibility slots", slots), ("camera evaluation metadata", metadata), ("subsurface records", subsurface),
        ("reflection record field", reflections), ("reflection guides", guides)]
}
/// Fields packed into each reflection-record allocation. The complete array may
/// exceed the device's single-buffer limit, so it is split into several buffers.
fn reflection_fields_per_buffer(field_bytes:u64,max_buffer_size:u64)->u32 {
    (max_buffer_size/field_bytes.max(1)).clamp(1,u64::from(VISIBILITY_REFLECTION_WORDS)) as u32
}

/// Check the camera view's whole-frame bindings against the device, at install
/// before any per-frame resource exists and again when the view is created.
pub(crate) fn check_view(limits: &wgpu::Limits, extent: [u32; 2], samples: u32, shape: ViewShape) -> Result<[u64; 5]> {
    let sizes=gpu_memory::frame_bindings(limits, extent, samples, |extent, samples| view_bindings(limits, shape, extent, samples))?;
    // Record fields are separate bindings packed across allocations
    // (reflection_fields_per_buffer), so the complete array need not fit one buffer.
    Ok(sizes)
}

pub(crate) fn camera_limits(limits: wgpu::Limits) -> wgpu::Limits {
    #[cfg(test)]
    let limits = wgpu::Limits { max_storage_buffer_binding_size: tests::CAMERA_BINDING_LIMIT.get().min(limits.max_storage_buffer_binding_size), ..limits };
    limits
}

#[derive(PartialEq, Eq)]
pub(crate) enum CameraLighting { Ordinary, Spatial, EmissionOnly, CustomIndirect }

fn hemisphere_bytes(pixels: u64, samples: u32) -> u64 {
    pixels * (4 + u64::from(samples) * u64::from(vork_slang::registry::CAMERA_HEMISPHERE_WORDS)) * 4
}

/// Scene inputs available before camera pipelines are built.
pub(crate) struct LightingFacts<'a> {
    pub scene: &'a Scene,
    pub plan: &'a crate::plan::ScenePlan,
    pub cameras: &'a [crate::camera_program::Instance],
    pub nodes: &'a [install::EvalNode],
    pub lights: &'a LightPlan,
    pub has_catchers: bool,
    pub has_media: bool,
    pub spectral: bool,
    pub probe_lit: bool,
    pub evaluation_words: u32,
    pub materials: u32,
    pub emission_only: bool,
    pub mesh_source_lighting: bool,
}

pub(crate) struct CameraAdmission {
    pub lighting: CameraLighting,
    packet_rows: Option<u32>,
    incident_halo: u32,
    packet_halo: u32,
    work_stride: u32,
    indirect_words: u32,
    local_lights: u32,
    spatial_lights: u32,
}

pub(crate) fn admit_camera(
    memory: u64, s: LightingFacts, settings: &vork_scene::Render, view_graph: &crate::graph::Graph,
    exposure_samples: u32, samples: u32, fixed_camera: Option<usize>,
    shape: ViewShape, limits: &wgpu::Limits,
) -> Result<CameraAdmission> {
    use crate::graph::Pass;
    let [iw, ih] = settings.resolution;
    let hemisphere = view_graph.runs(Pass::Ao);

    let mut spatial_lighting=!settings.settings.center_lighting && exposure_samples==1 && samples>1
        && samples<=constants::REFLECTION_BATCH_SAMPLES
        && settings.settings.filtering == vork_scene::RasterFiltering::SpatialGather
        && settings.settings.integrator.denoiser().is_some()
        && crate::plan::effective_shutter(settings).is_none_or(|m|m.shutter==0.)
        && (!view_graph.runs(Pass::Ao) || s.plan.effects.ray_indirect) && !view_graph.runs(Pass::Path)
        && !s.has_catchers && !s.plan.effects.implicit && !s.plan.effects.fibre;
    if spatial_lighting {
        let animated=materials::animated_inputs(s.scene)?;
        for camera in s.cameras {
            if fixed_camera.is_some_and(|node| node != camera.node) { continue; }
            let optics=s.nodes[camera.node].camera.as_ref().context("installed camera optics")?;
            spatial_lighting &= camera.standard_camera && camera.unit_weight && !camera.spectral
                && !camera.sensor && !animated.contains_key(&camera.material)
                && optics.calibration(settings.camera_aspect())?.is_some_and(|c|c[2][0]==0.);
        }
    }
    // The reconstruction mask assumes fixed installed light slots.
    let spatial_incident=spatial_lighting && s.lights.limit.is_none() && s.plan.effects.denoise && !s.plan.transparent && !s.plan.effects.path
        && !s.plan.effects.subsurface && !s.has_media && !s.spectral && !shape.direct_keys(samples)
        && s.lights.nodes.len()<=vork_slang::renderer_registry::REG_ANALYTIC_LIGHT_SAMPLES as usize
        && !s.probe_lit;
    // A view made entirely of deterministic emission has no lighting
    // samples to reconstruct. Keep the normal coverage and shading path.
    let emission_only=spatial_incident && shape.table_only && s.emission_only;
    // Analytic lights have a per-source visibility guide. Reflected and
    // indirect connections to emissive triangles do not, so keep OIDN
    // and omit spatial storage when those connections can light a receiver.
    let spatial_incident=spatial_incident && !emission_only && !s.mesh_source_lighting;
    let pixels=u64::from(iw)*u64::from(ih);
    let hemisphere_bytes=hemisphere_bytes(pixels, samples);
    let storage_limit=limits.max_storage_buffer_binding_size.min(limits.max_buffer_size);
    let spatial_incident=spatial_incident && (!hemisphere || hemisphere_bytes<=storage_limit);
    let mut lighting = if emission_only { CameraLighting::EmissionOnly }
        else if !spatial_incident { CameraLighting::Ordinary }
        else if shape.table_only { CameraLighting::Spatial }
        else if hemisphere && s.plan.effects.ray_indirect { CameraLighting::CustomIndirect }
        else { CameraLighting::Ordinary };
    let spatial_incident = lighting == CameraLighting::Spatial;
    let extent = settings.resolution;
    let [w,h] = extent;
    let check_spatial_records = || -> Result<()> {
        let pool = visibility_pool(limits, shape, settings.resolution, samples);
        let field = reflection_field_bytes(pixels * u64::from(VISIBILITY_SLOTS) + pool);
        let alignment = u64::from(limits.min_storage_buffer_offset_alignment);
        gpu_memory::storage_binding(limits, "spatial reflection records", field.div_ceil(alignment) * alignment * 4,
            "reduce resolution or request fewer samples")
    };
    let indirect_words=if !(s.plan.effects.probes && !s.plan.effects.ray_indirect) {0} else if s.probe_lit {24} else if s.plan.effects.subsurface {16} else {8};
    let spatial_lights=if spatial_incident {s.lights.nodes.len() as u32} else {0};
    let local_lights=s.lights.nodes.iter().take(spatial_lights as usize).enumerate()
        .filter(|(_,id)| !matches!(s.nodes[**id].node.kind,NodeKind::Light {shape:vork_scene::LightShape::Sun,..}))
        .fold(0u32,|mask,(i,_)|mask|(1<<i));
    // Finite lights exchange a fixed 9x9 footprint. Directional shadows
    // and indirect irradiance can expand to the full adaptive radius.
    let incident_halo=if indirect_words!=0 || local_lights.count_ones() < s.lights.nodes.len() as u32 {
        INCIDENT_GATHER_RADIUS
    } else if local_lights!=0 {4} else {0};
    let plan=|spatial:bool| -> Result<_> {
        let lights=if spatial {s.lights.nodes.len() as u32} else {0};
        let stride=indirect_words+if spatial {vork_slang::registry::CAMERA_INCIDENT_WORDS+vork_slang::registry::CAMERA_INCIDENT_LIGHT_WORDS*lights} else {0};
        let halo=if !spatial {0} else if shape.reflections {REFLECTION_GATHER_RADIUS.max(incident_halo)} else {incident_halo};
        // With one opaque visibility batch all keys remain in the full-frame
        // texture. Unfiltered ray reflections consume only the current
        // pixel's slots and the scene TLAS, so their scratch can be reused
        // as soon as that packet has traced its rays.
        if spatial && shape.reflections {
            if let CameraFit::TooLarge(reason) = binding_fit(check_spatial_records())? {
                return Ok(CameraFit::TooLarge(reason));
            }
        }
        let eligible = !s.has_media && packet_eligible(shape, samples, spatial);
        let rows = if eligible {
            let maximum = if shape.reflections {
                // Keep one reflection dispatch per sample in flight, in whole camera tiles.
                let pixels = u64::from(constants::REFLECTION_DISPATCH_PIXELS) * u64::from(samples);
                ((pixels / u64::from(w)) as u32 / TILE).max(1) * TILE
            } else { h };
            camera_packet_rows(limits, shape, extent, samples, s.evaluation_words, memory, s.materials, stride, halo, maximum)
        } else {
            check_view(limits, extent, samples, shape).map(|_| None)
        };
        Ok(match binding_fit(rows)? {
            CameraFit::Fits(rows) => CameraFit::Fits((spatial,lights,stride,halo,rows)),
            CameraFit::TooLarge(reason) => CameraFit::TooLarge(reason),
        })
    };
    // A native binding can fit the original visibility tile but not its
    // filtered neighborhood. Use the ordinary whole-image denoiser there.
    let (spatial_incident,spatial_lights,work_stride,packet_halo,packet_rows)=
        select_camera_plan(spatial_incident, plan)?;
    if lighting == CameraLighting::Spatial && !spatial_incident { lighting = CameraLighting::Ordinary; }
    Ok(CameraAdmission { lighting, packet_rows, incident_halo, packet_halo, work_stride, indirect_words, local_lights, spatial_lights })
}

enum CameraFit<T> {
    Fits(T),
    TooLarge(anyhow::Error),
}

/// The binding checks report their native limit through DeviceLimit.
fn binding_fit<T>(checked: Result<T>) -> Result<CameraFit<T>> {
    match checked {
        Ok(value) => Ok(CameraFit::Fits(value)),
        Err(error) if error.is::<gpu_memory::DeviceLimit>() => Ok(CameraFit::TooLarge(error)),
        Err(error) => Err(error),
    }
}

fn select_camera_plan<T>(spatial: bool, plan: impl Fn(bool) -> Result<CameraFit<T>>) -> Result<T> {
    match plan(spatial)? {
        CameraFit::Fits(value) => Ok(value),
        CameraFit::TooLarge(reason) if spatial => match plan(false)? {
            CameraFit::Fits(value) => Ok(value),
            CameraFit::TooLarge(ordinary) => Err(ordinary.context(format!("spatial camera layout did not fit: {reason}"))),
        },
        CameraFit::TooLarge(reason) => Err(reason),
    }
}

#[test]
fn spatial_planning_failure_propagates() {
    let error = select_camera_plan::<()>(true, |spatial| {
        assert!(spatial, "unexpected ordinary fallback");
        anyhow::bail!("invalid camera program")
    }).unwrap_err();
    assert_eq!(error.to_string(), "invalid camera program");
}

pub(crate) fn packet_eligible(shape:ViewShape,samples:u32,spatial:bool)->bool {
    let local_reflections = !spatial && shape.table_only && samples<=MERGE_BATCH;
    samples>1 && (!shape.reflections || local_reflections) && !shape.transparent && !shape.diffusion
        && !shape.screen_refraction && shape.boundaries==0
}
/// Independent lower-bound check used by the native-limit render regressions.
#[cfg(test)]
fn check_packet_minimum(limits:&wgpu::Limits,extent:[u32;2],samples:u32,shape:ViewShape)->Result<()> {
    let local=[extent[0],extent[1].min(TILE)];
    let pool=u64::from(local[0])*u64::from(local[1])*u64::from(samples.saturating_sub(VISIBILITY_SLOTS));
    let fields=view_bindings_with_pool(shape,local,samples,pool);
    for (label,bytes) in fields {gpu_memory::storage_binding(limits,label,bytes, "reduce resolution or request fewer samples")?;}
    let (label,bytes)=view_bindings_with_pool(shape,extent,samples,0)[4];
    gpu_memory::storage_binding(limits,label,bytes, "reduce resolution or request fewer samples")?;
    Ok(())
}

fn band_range(height: u32, rows: u32, index: u32) -> std::ops::Range<u32> {
    index * rows..((index + 1) * rows).min(height)
}

fn with_packet_halo(core: std::ops::Range<u32>, height: u32, halo: u32) -> std::ops::Range<u32> {
    core.start.saturating_sub(halo)..(core.end + halo).min(height)
}

/// Reserve at most a quarter of available device memory for camera records,
/// leaving headroom for retained images, geometry and downstream passes. Frames
/// whose existing layout fits use the existing dispatch path without packets.
fn camera_packet_rows(limits:&wgpu::Limits,shape:ViewShape,[w,h]:[u32;2],samples:u32,words:u32,memory:u64,materials:u32,indirect_words:u32,halo:u32,maximum:u32)->Result<Option<u32>> {
    let budget=memory/constants::CAMERA_RECORD_MEMORY_SHARE;
    let header=u64::from(vork_slang::registry::CAMERA_INDIRECT_HEADER_WORDS)*4;
    let binding=limits.max_storage_buffer_binding_size.min(limits.max_buffer_size);
    let work_limit=if indirect_words==0 {u64::MAX} else {binding.saturating_sub(header)/(u64::from(indirect_words)*4)};
    let full=view_bindings(limits,shape,[w,h],samples);
    gpu_memory::storage_binding(limits,full[4].0,full[4].1,"reduce resolution or choose --profile std/previs")?;
    let accumulation_bytes=|sizes:[(&str,u64);5]| if shape.reflections && halo!=0 {sizes[3].1*4} else {0};
    let root_bytes=|sizes:[(&str,u64);5],evaluations:u64| {
        sizes[0].1+sizes[1].1+sizes[2].1+sizes[3].1*u64::from(VISIBILITY_REFLECTION_WORDS)
            +accumulation_bytes(sizes)+u64::from(materials) * CAMERA_BIN_BYTES+header
            +evaluations*(u64::from(words)*16+16+u64::from(indirect_words)*4+shape.composition_bytes())
    };
    let fits_bindings=|sizes:[(&str,u64);5]| sizes.iter().all(|(_,b)|*b<=binding) && accumulation_bytes(sizes)<=binding;
    let records=if shape.table_only {u64::from(w)*u64::from(h)*u64::from(VISIBILITY_SLOTS)+visibility_pool(limits,shape,[w,h],samples)}
        else {u64::from(w)*u64::from(h)*u64::from(samples)};
    let evaluations=records.min(evaluation_budget(limits,memory,words,shape.composition_bytes())).min(work_limit);
    let full_fits = fits_bindings(full);
    if maximum >= h && full_fits && root_bytes(full,evaluations)<=budget {return Ok(None);}
    let fits=|core_rows:u32, target:u64| {
        let rows=(core_rows+2*halo).min(h);
        let pixels=u64::from(w)*u64::from(rows);
        let pool=pixels*u64::from(samples.saturating_sub(VISIBILITY_SLOTS));
        let sizes=view_bindings_with_pool(shape,[w,rows],samples,pool);
        fits_bindings(sizes) && pixels*u64::from(samples)<=evaluation_limit(limits,materials,words).min(work_limit)
            && root_bytes(sizes,pixels*u64::from(samples))<=target
    };
    let minimum=h.min(TILE);
    // Memory headroom is a scheduling target, never a new scene refusal.
    // Native limits remain hard and are checked again before allocation.
    if full_fits && !fits(minimum,u64::MAX) { return Ok(None); }
    ensure!(fits(minimum,u64::MAX),
        gpu_memory::DeviceLimit(format!("camera packet with {minimum} core rows and {halo} halo rows exceeds a native buffer limit at width {w}; reduce resolution or camera samples")));
    if !fits(minimum,budget) {return Ok(Some(minimum));}
    let mut lo=1;let mut hi=h.min(maximum).div_ceil(TILE);
    while lo<hi {let mid=(lo+hi+1)/2;if fits((mid*TILE).min(h),budget) {lo=mid;} else {hi=mid-1;}}
    Ok(Some(balanced_band_rows(h, (lo*TILE).min(h))))
}

fn balanced_band_rows(height: u32, maximum: u32) -> u32 {
    if maximum >= height { return height; }
    if maximum < TILE { return height.div_ceil(height.div_ceil(maximum)); }
    // Once the pass count is fixed, balance the packets. Keeping a maximum-size
    // backing for four full packets and a tiny fifth retains memory for no
    // scheduling benefit. Round in tile units so the sample/workgroup mapping
    // remains unchanged and the balanced size cannot exceed the fitted size.
    let bands = height.div_ceil(maximum / TILE * TILE);
    (height.div_ceil(TILE).div_ceil(bands) * TILE).min(height)
}

/// One key per pixel: (object + 1, primitive).
pub(crate) const KEY_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg32Uint;
/// Merge and shade workgroup side (REG_COMPUTE_TILE).
const TILE: u32 = 8;

/// Keep the fixed field offsets, but do not stride over an unused result tail.
/// These are the same runtime gates as camera_native::evaluation_source.
fn evaluation_words(features:crate::forward_variant::FeatureMask,transparent:bool,diffusion:bool,thickness:bool,aovs:u32)->u32 {
    use crate::forward_variant::{FEATURE_CAMERA_RECEIVERS,FEATURE_REFLECTIONS,FEATURE_INDIRECT_CONTROLS};
    if features&FEATURE_REFLECTIONS!=0 {return 8+u32::from(diffusion)*6+aovs+vork_slang::registry::REFLECTION_EVALUATION_VECTORS;}
    if diffusion || aovs!=0 {return 8+u32::from(diffusion)*6+aovs;}
    if transparent {return 8;}
    if thickness || features&FEATURE_CAMERA_RECEIVERS!=0 {return 7;}
    if features&FEATURE_INDIRECT_CONTROLS!=0 {return 4;}
    2
}
/// Words a transparent view's composition keeps per retained evaluation
/// (decoupled.slang): its order entry (depth, next, slot) and its weight
/// (incoming transmittance times opacity, and the opacity it reaches with).
const COMPOSITION_ORDER_WORDS:u64=3;
const COMPOSITION_WEIGHT_WORDS:u64=2;
fn evaluation_page_capacity(limits: &wgpu::Limits,words:u32) -> u32 {
    (limits.max_storage_buffer_binding_size.min(limits.max_buffer_size) / (u64::from(words)*16)) as u32
}
/// Reserve one descriptor table for every record width. Ordinary views allocate
/// only the pages they use. Wide AOV records can reuse the pages across bands.
pub(crate) const EVALUATION_PAGES: u32 = 32;
/// The material bins' work list (header plus 16 bytes per evaluation)
/// and the fixed evaluation descriptor table both bound retained evaluations.
fn evaluation_limit(limits: &wgpu::Limits,materials:u32,words:u32) -> u64 {
    let binding=limits.max_storage_buffer_binding_size.min(limits.max_buffer_size);
    (binding.saturating_sub(u64::from(materials) * CAMERA_BIN_BYTES)/16)
        .min(u64::from(evaluation_page_capacity(limits, words)) * u64::from(EVALUATION_PAGES))
        .min(u64::from(u32::MAX))
}
/// Opaque visibility can shade one receiver per sample. A transparent surface
/// can shade the same samples again while retaining the receiver behind it.
/// Deeper overlaps can exceed the estimate and report their actual demand.
fn per_sample_evaluation_estimate(pixels: u64, samples: u32, transparent: bool) -> u64 {
    let front = if transparent { samples.max(VISIBILITY_SLOTS) } else { 0 };
    let records = pixels * (u64::from(samples) + u64::from(front));
    records + records / EVALUATION_ESTIMATE_HEADROOM
}
/// Retained evaluations a band reserves before any frame reports demand: a
/// content estimate (slots, or per-sample content) bounded by the band
/// budget. Reported demand is always reserved, with power-of-two headroom
/// within the budget; the caller rejects demand beyond what the view can address.
fn evaluation_capacity(slots:u64, content:u64, demand:u64, budget:u64) -> u64 {
    slots.max(content.max(demand.next_power_of_two()).min(budget)).max(demand)
}
/// At least `records / budget` bands of whole tile rows, each holding about an
/// equal share of `records`: (bands, rows per band). One tile row is the finest band.
fn shading_bands(records:u64, budget:u64, height:u32) -> (u32,u32) {
    let bands=u32::try_from(records.div_ceil(budget.max(1))).unwrap_or(u32::MAX).max(1);
    if bands==1 {return (1,height);}
    let rows=(height/bands/TILE).max(1)*TILE;
    (height.div_ceil(rows),rows.min(height))
}
fn occupancy_row_bytes(width:u32,samples:u32,boundaries:u32)->u64 {
    // The producer retains only the kernel's inline descriptors; deeper active
    // sets already use containment reconstruction, never a scene-sized cache.
    let boundaries=boundaries.min(crate::passes::path::INLINE_BOUNDARIES);
    if boundaries==0 {0} else {u64::from(width)*u64::from(samples)*(1+9*u64::from(boundaries))*4}
}
/// Containment shares a binding with whole-frame metadata, but is regenerated
/// for each band. Refine the evaluation bands against the remaining binding
/// range and the same memory share used for retained evaluations.
fn occupancy_bands(limits:&wgpu::Limits,memory:u64,metadata:u64,row_bytes:u64,height:u32,rows:u32)->Result<(u32,u32)> {
    if row_bytes==0 {return Ok((height.div_ceil(rows),rows));}
    let minimum=height.min(TILE);
    gpu_memory::storage_binding(limits,"camera metadata and one tile row of dielectric occupancy",metadata+row_bytes*u64::from(minimum), "reduce resolution or request fewer samples")?;
    let available=limits.max_storage_buffer_binding_size.min(limits.max_buffer_size)-metadata;
    let budget=available.min(memory/EVALUATION_MEMORY_SHARE);
    // Device limits are hard; the memory target may yield to one tile row.
    let capacity=(budget/row_bytes).max(u64::from(minimum));
    let rows=rows.min(u32::try_from(capacity).unwrap_or(u32::MAX));
    let rows=if rows<height {(rows/TILE).max(1)*TILE} else {rows};
    Ok((height.div_ceil(rows),rows))
}
/// Retained evaluations per band: EVALUATION_BAND_RECORDS, one storage
/// binding, or EVALUATION_MEMORY_SHARE of device memory, whichever is least.
fn evaluation_budget(limits:&wgpu::Limits, device_memory:u64, words:u32, composition_bytes:u64) -> u64 {
    EVALUATION_BAND_RECORDS.min(u64::from(evaluation_page_capacity(limits,words)))
        .min(device_memory/EVALUATION_MEMORY_SHARE/(u64::from(words)*16+composition_bytes))
}
/// Decoupled shading so far covers opaque and transparent surfaces (material
/// tables and programs, transmission of the world) lit by the scene's lights
/// through triangle visibility, against any background. Any other raster feature
/// is an install error.
pub(crate) fn supported(_plan: &crate::plan::ScenePlan, bounded_transmission: bool) -> Result<()> {
    let unsupported = [
        (bounded_transmission, "transmission with bounded media (the shade does not link VORK_BOUNDED_MEDIUM interior transport)"),
    ];
    if let Some((_, feature)) = unsupported.iter().find(|(used, _)| *used) {
        bail!("decoupled shading does not support {feature} yet");
    }
    Ok(())
}

/// Visibility passes per merge: a batch's keys go to successive layers of one
/// array target and one dispatch merges them. A divisor of 32, so a batch's
/// samples share one coverage mask word (decoupled_merge.slang).
const MERGE_BATCH: u32 = vork_slang::registry::MERGE_BATCH;
const _: () = assert!(32 % MERGE_BATCH == 0);
/// The merges of `passes` visibility passes: (first sample, count) per batch of
/// `batch`, each within one coverage mask word.
fn merge_batches(passes: u32, batch: u32) -> impl Iterator<Item = (u32, u32)> {
    (0..passes).step_by(batch as usize).map(move |first| (first, batch.min(passes - first)))
}
/// decoupled_visibility.slang transparent fragments group 2: the view's fragment list.
pub(crate) fn fragments_entries() -> Vec<wgpu::BindGroupLayoutEntry> {
    vec![pipelines::buffer_entry(0,wgpu::ShaderStages::FRAGMENT,wgpu::BufferBindingType::Storage {read_only:false})]
}
/// The same current-pose geometry and sampling table used by retained shading.
pub(crate) fn fragments_geometry_entries() -> Vec<wgpu::BindGroupLayoutEntry> {
    let stage=wgpu::ShaderStages::FRAGMENT;
    std::iter::once(crate::rt::hit_buffers_entry(0,stage)).chain((1..=3).map(|binding|
        pipelines::buffer_entry(binding,stage,wgpu::BufferBindingType::Storage {read_only:true}))).collect()
}
/// decoupled_merge.slang group 0: the batch's keys, slots, overflow, transparent
/// fragments and parameters (Install::merges, at the batch's dynamic offset).
pub(crate) fn merge_entries() -> Vec<wgpu::BindGroupLayoutEntry> {
    let compute = wgpu::ShaderStages::COMPUTE;
    vec![
        wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: compute,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Uint,
                view_dimension: wgpu::TextureViewDimension::D2Array,
                multisampled: false,
            },
            count: None,
        },
        pipelines::buffer_entry(1, compute, wgpu::BufferBindingType::Storage { read_only: false }),
        pipelines::buffer_entry(2, compute, wgpu::BufferBindingType::Storage { read_only: false }),
        pipelines::buffer_entry(3, compute, wgpu::BufferBindingType::Storage { read_only: false }),
        wgpu::BindGroupLayoutEntry {
            binding: 4,
            visibility: compute,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: true,
                min_binding_size: std::num::NonZeroU64::new(PARAMETERS),
            },
            count: None,
        },
        pipelines::buffer_entry(5, compute, wgpu::BufferBindingType::Storage { read_only: false }),
    ]
}
// The ABI field list also generates camera_config.slang at build time.
macro_rules! camera_config {
    ($($field:ident:$rust:ty=>$slang:ident),*) => {
        #[repr(C)]
        #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        pub(crate) struct CameraConfig {$(pub(crate) $field:$rust,)*}
    };
}
crate::camera_native::camera_config_fields!(camera_config);
const _: () = {
    assert!(std::mem::offset_of!(CameraConfig, boundaries) % 16 == 0);
    assert!(std::mem::size_of::<CameraConfig>() % 16 == 0);
};
// The composition-only trailing binding in decoupled.slang.
const AMBIENT_BINDING: u32 = 14;
/// Camera group 4, in dense descriptor order. Composition appends its ambient
/// output so the shorter layout keeps the same Vulkan and Metal slot numbering.
pub(crate) fn camera_entries(composition: bool) -> Vec<wgpu::BindGroupLayoutEntry> {
    let compute = wgpu::ShaderStages::COMPUTE;
    let mut entries = vec![
        wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: compute,
            ty: wgpu::BindingType::StorageTexture {
                access: wgpu::StorageTextureAccess::ReadWrite,
                format: wgpu::TextureFormat::Rgba32Float,
                view_dimension: wgpu::TextureViewDimension::D2,
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry { visibility: compute, ..pipelines::environment_texture_entry(1) },
        wgpu::BindGroupLayoutEntry { visibility: compute, ..pipelines::sampler_entry(2, false) },
        wgpu::BindGroupLayoutEntry { binding: 3, visibility: compute, ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly, format: wgpu::TextureFormat::Rgba32Float, view_dimension: wgpu::TextureViewDimension::D2,
        }, count: None },
        wgpu::BindGroupLayoutEntry { binding: 4, visibility: compute, ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly, format: wgpu::TextureFormat::Rgba32Float, view_dimension: wgpu::TextureViewDimension::D2,
        }, count: None },
    ];
    entries.push(pipelines::buffer_entry(5, compute, wgpu::BufferBindingType::Storage { read_only: false }));
    entries.push(pipelines::buffer_entry(6, compute, wgpu::BufferBindingType::Storage { read_only: true }));
    // Screen refraction's receivers and opaque image: the opaque pass writes the
    // image's base level, the composite samples its pyramid.
    entries.push(wgpu::BindGroupLayoutEntry { visibility: compute, ..pipelines::texture_entry(7, wgpu::TextureSampleType::Float {filterable:true},false) });
    entries.push(wgpu::BindGroupLayoutEntry { visibility: compute, ..pipelines::sampler_entry(8, false) });
    entries.push(wgpu::BindGroupLayoutEntry { binding: 9, visibility: compute, ty: wgpu::BindingType::Texture {
        sample_type: wgpu::TextureSampleType::Uint, view_dimension: wgpu::TextureViewDimension::D2Array, multisampled: false,
    }, count: None });
    entries.push(wgpu::BindGroupLayoutEntry {binding:crate::camera_native::CONFIG_BINDING,visibility:compute,ty:wgpu::BindingType::Buffer {ty:wgpu::BufferBindingType::Uniform,has_dynamic_offset:true,min_binding_size:std::num::NonZeroU64::new(std::mem::size_of::<CameraConfig>() as u64)},count:None});
    entries.push(wgpu::BindGroupLayoutEntry {binding:11,visibility:compute,ty:wgpu::BindingType::StorageTexture {access:wgpu::StorageTextureAccess::WriteOnly,format:REFRACTION_FORMAT,view_dimension:wgpu::TextureViewDimension::D2},count:None});
    entries.push(pipelines::buffer_entry(12, compute, wgpu::BufferBindingType::Storage {read_only:false}));
    entries.push(pipelines::buffer_entry(13, compute, wgpu::BufferBindingType::Storage {read_only:true}));
    if composition {
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: AMBIENT_BINDING,
            visibility: compute,
            ty: wgpu::BindingType::StorageTexture {
                access: wgpu::StorageTextureAccess::WriteOnly,
                format: pipelines::resolved_ambient_format(1),
                view_dimension: wgpu::TextureViewDimension::D2,
            },
            count: None,
        });
    }
    entries
}
/// Screen refraction's opaque image (decoupled.slang refraction_source).
const REFRACTION_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// The opaque image pyramid's levels down to 1x1 so rough screen refraction
/// reaches resolution- and distance-scaled cone footprints at any resolution.
fn refraction_levels([w, h]: [u32; 2]) -> u32 {
    w.max(h).ilog2() + 1
}
/// One merge batch's parameter block (decoupled_merge.slang MergePass).
const PARAMETERS: u64 = 32;
/// Clip offset, sample index and unit-disk lens point (decoupled_visibility.slang).
const VISIBILITY_PARAMETERS: u64 = 32;
pub(crate) fn merge_pipeline(r: &Renderer) -> Result<wgpu::ComputePipeline> {
    // Sample count and packet dimensions travel in the merge parameters.
    pipelines::try_init(&r.pipelines.decoupled_merge, || {
        let label = "decoupled merge";
        let recipe = pipelines::ComputePipeline::shipped(r, &native::DECOUPLED_MERGE_MERGE, vec![Some(merge_entries())]);
        let layout = recipe.layout(&r.device, label, &[]);
        recipe.build(&r.compiler, &layout, label, None)
    }).cloned()
}
pub(crate) fn camera_geometry_entries()->Vec<wgpu::BindGroupLayoutEntry> {
    let mut pages=pipelines::buffer_entry(1,wgpu::ShaderStages::COMPUTE,wgpu::BufferBindingType::Storage {read_only:false});
    pages.count=std::num::NonZeroU32::new(EVALUATION_PAGES);
    let mut entries=vec![crate::rt::hit_buffers_entry(0,wgpu::ShaderStages::COMPUTE),pages];
    for description in &crate::camera_native::TABLES {
        let (binding,count,read_only)=(description.binding,description.resources.len() as u32,description.read_only);
        let mut table=pipelines::buffer_entry(binding,wgpu::ShaderStages::COMPUTE,wgpu::BufferBindingType::Storage {read_only});
        table.count=std::num::NonZeroU32::new(count);
        entries.push(table);
    }
    entries.push(crate::passes::reflections::record_fields_entry(5, false));
    entries
}
fn camera_geometry_layout(d:&wgpu::Device)->wgpu::BindGroupLayout {
    d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {label:Some("camera geometry and evaluations"),entries:&camera_geometry_entries()})
}
type EvaluationPipeline = pipelines::Drawn<wgpu::ComputePipeline>;
/// The renderer may choose a warmer executable for the same resource layout.
struct CameraAlternatives {
    choices: pipelines::KernelChoices,
    groups: pipelines::ComputeGroups,
    generic: Option<&'static native::Compiled>,
    provisional_fallback: Option<&'static native::Compiled>,
    provisional_skip: bool,
}

impl CameraAlternatives {
    fn declare(p: &CachedPipelines, requested: pipelines::ProgramKernel, provisional_shaders: bool) -> Self {
        let generic = p.shader.camera_generic(requested);
        let provisional_fallback = provisional_shaders
            .then(|| p.shader.camera_provisional_fallback(requested))
            .flatten();
        let provisional_skip = provisional_shaders
            && matches!(
                requested,
                pipelines::ProgramKernel::Decoupled {
                    stage: ShadeStage::Occupancy | ShadeStage::PrepareProgram(_),
                    ..
                }
            );
        Self {
            choices: requested.choices(),
            groups: p.compute_groups(requested),
            generic,
            provisional_fallback,
            provisional_skip,
        }
    }

    fn select(self, r: &Renderer, p: &CachedPipelines, captured: &pipelines::KernelInputs,
        mode: &pipelines::VariantCompile) -> Result<CameraRecipe> {
        let (kernel, generic, provisional) = p.select_kernel(r, self.choices, &self.groups, captured, mode, |kernel, known| {
            let (generic, provisional) = if let Some(shader) = self.generic {
                let recipe = pipelines::ComputePipeline::shipped_for_stage(
                    r,
                    shader,
                    self.groups.clone(),
                    vork_slang::compile_memory::DriverStage::Camera,
                );
                let generic_ready = r.compiler.is_known(&recipe.key(true)?);
                let exact_ready = p.camera_slot(kernel).get().is_some() || (generic_ready && known(kernel));
                if mode.defer(exact_ready, generic_ready) {
                    (Some(shader), false)
                } else if let Some(fallback) = self.provisional_fallback {
                    let exact_ready = p.camera_slot(kernel).get().is_some() || known(kernel);
                    if !exact_ready && !r.check_only() {
                        (Some(fallback), true)
                    } else {
                        (None, false)
                    }
                } else {
                    (None, false)
                }
            } else if let Some(shader) = self.provisional_fallback {
                let exact_ready = p.camera_slot(kernel).get().is_some() || known(kernel);
                if !exact_ready && !r.check_only() {
                    (Some(shader), true)
                } else {
                    (None, false)
                }
            } else if self.provisional_skip {
                let exact_ready = p.camera_slot(kernel).get().is_some() || known(kernel);
                (None, !exact_ready && !r.check_only())
            } else {
                (None, false)
            };
            Ok::<_, anyhow::Error>((kernel, generic, provisional))
        })?;
        Ok(CameraRecipe { kernel, groups: self.groups, generic, provisional })
    }
}

struct CameraRecipe {
    kernel: pipelines::ProgramKernel,
    groups: pipelines::ComputeGroups,
    generic: Option<&'static native::Compiled>,
    provisional: bool,
}

impl CameraRecipe {
    fn build(&self, compiler: &pipelines::Compiler, p: &CachedPipelines, device: &wgpu::Device) -> Result<wgpu::ComputePipeline> {
        let layout = p.compute_layout_for(device, self.kernel, &self.groups, "decoupled shade");
        self.build_in(compiler, p, &layout)
    }

    fn build_in(&self, compiler: &pipelines::Compiler, p: &CachedPipelines, layout: &wgpu::PipelineLayout) -> Result<wgpu::ComputePipeline> {
        crate::pipelines::try_init(&p.camera_slot(self.kernel), || {
            p.compute_pipeline_for(self.kernel, self.groups.clone())
                .build(compiler, layout, &self.kernel.camera_label().expect("camera label"), None)
        }).cloned()
    }

    fn evaluate(&self, r: &Renderer, p: &std::sync::Arc<CachedPipelines>, mode: &pipelines::VariantCompile) -> Result<EvaluationPipeline> {
        let layout = p.compute_layout_for(&r.device, self.kernel, &self.groups, "decoupled shade");
        let slot = p.camera_slot(self.kernel);
        if self.provisional {
            let fallback = self.generic
                .map(|shader| p.provisional_camera_pipeline(r, shader, &self.groups, &layout))
                .transpose()?;
            let p = p.clone();
            let kernel = self.kernel;
            let groups = self.groups.clone();
            return r.compiler.install_provisional(mode, slot, fallback, move |compiler| {
                p.compute_pipeline_for(kernel, groups)
                    .build(compiler, &layout, &kernel.camera_label().expect("camera label"), None)
            });
        }
        let fallback = self.generic.map(|shader| {
            pipelines::ComputePipeline::shipped_for_stage(
                r,
                shader,
                self.groups.clone(),
                vork_slang::compile_memory::DriverStage::Camera,
            )
                .build(&r.compiler, &layout, shader.name, None)
        }).transpose()?;
        let p = p.clone();
        let kernel = self.kernel;
        let groups = self.groups.clone();
        r.compiler.install_variant(mode, slot, fallback, move |compiler| {
            p.compute_pipeline_for(kernel, groups)
                .build(compiler, &layout, &kernel.camera_label().expect("camera label"), None)
        })
    }
}

fn compute_pipeline(r: &Renderer, label: &str, layout: &wgpu::PipelineLayout, shader: &native::Compiled) -> wgpu::ComputePipeline {
    r.compiler.compute_entry(layout,&native::shader_module(&r.device,shader),shader.entry,label)
}

/// Compile the shipped camera entries without installing or rendering a scene.
pub(crate) fn warm_shaders(r: &Renderer) -> Result<()> {
    CameraWarmup::plan(r, SetupTier::All)?.execute()
}

struct CameraWarmEntry<'a> {
    label: &'static str,
    key: blake3::Hash,
    pipeline: pipelines::ComputePipeline<'a>,
}

fn camera_recipes(device_rays: bool, startup: bool) -> impl Iterator<Item = (
    &'static native::Compiled, Vec<Option<Vec<wgpu::BindGroupLayoutEntry>>>,
)> {
    native::CAMERAS.iter().filter_map(move |&(ray, stage, shader)| {
        let rays = ray != 0;
        if rays && !device_rays || startup && (rays != device_rays ||
            !matches!(stage, "classify" | "classify_opaque" | "scatter" | "scatter_opaque" | "prefix" |
                "combine_unfiltered" | "combine_opaque" | "combine_opaque_unfiltered" |
                "combine_opaque_color" | "combine_environment_unfiltered" |
                crate::camera_native::SCALAR_COVERAGE_ENTRY |
                crate::camera_native::PREPARED_OPAQUE_SCALAR_COVERAGE_ENTRY)) {
            return None;
        }
        let composition = crate::camera_native::composition_entry(stage);
        Some((shader, pipelines::camera_groups(pipelines::material_entries(rays), rays, false, composition)))
    })
}

pub(crate) fn startup_recipes(metal: bool, ray_queries: bool) -> impl Iterator<Item = blake3::Hash> {
    [false, true].into_iter().filter(move |rays| !rays || ray_queries)
        .flat_map(|rays| camera_recipes(rays, true))
        .map(move |(shader, groups)| pipelines::compute_pipeline_key(shader.input_key(metal), &groups))
}

/// Fixed camera recipes and their layouts, ready for driver admission.
pub(crate) struct CameraWarmup<'a> {
    renderer: &'a Renderer,
    entries: Vec<CameraWarmEntry<'a>>,
}

fn camera_warm_priority(label: &str) -> u8 {
    if label.ends_with(crate::camera_native::SCALAR_COVERAGE_ENTRY) {
        0
    } else if label.ends_with("_combine_environment")
        || label.ends_with("_combine_environment_unfiltered")
        || label.ends_with("_combine")
        || label.ends_with("_combine_unfiltered")
    {
        1
    } else if label.ends_with("_classify") {
        2
    } else if label.ends_with("_combine_opaque") || label.ends_with("_combine_opaque_unfiltered") {
        3
    } else {
        4
    }
}

impl<'a> CameraWarmup<'a> {
    pub(crate) fn plan(r: &'a Renderer, tier: SetupTier) -> Result<Self> {
        let startup = matches!(tier, SetupTier::Common);
        let device_rays = r.device.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY);
        let mut entries = Vec::new();
        let mut planned = std::collections::HashSet::new();
        for (shader, groups) in camera_recipes(device_rays, startup) {
            let pipeline = pipelines::ComputePipeline::shipped_for_stage(
                r,
                shader,
                groups,
                vork_slang::compile_memory::DriverStage::Camera,
            );
            let key = pipeline.key(true)?;
            if planned.insert(key) {
                entries.push(CameraWarmEntry { label: shader.name, key, pipeline });
            }
        }
        // Start the slowest camera pipelines first so they do not become a late solo tail.
        entries.sort_by_key(|entry| camera_warm_priority(entry.label));
        Ok(Self { renderer: r, entries })
    }

    pub(crate) fn execute(self) -> Result<()> {
        let r = self.renderer;
        let workers = crate::programs::preparation_workers().min(self.entries.len()).max(1);
        crate::programs::parallel_map_with_limit(&self.entries, workers, |entry| {
            if !r.compiler.is_known(&entry.key) {
                let layout = entry.pipeline.layout(&r.device, "decoupled shade", &[]);
                entry.pipeline.build(&r.compiler, &layout, entry.label, None)?;
            }
            Ok(())
        })?;
        Ok(())
    }
}

/// The scene's shade kernel, the camera's draw table and the hit buffers over
/// the geometry its records address (rt::draw_table).
pub(crate) struct Install {
    mesh_corners: Option<u64>,
    shades: ShadePipelines,
    classification_recipes: Vec<CameraRecipe>,
    /// Slots can evaluate every covered sample, including table transparency.
    per_sample: bool,
    pub(crate) evaluation_words: u32,
    composition_flags: u32,
    pub(crate) materials: u32,
    prepared_layouts: std::collections::HashMap<u32, [u32; 4]>,
    evaluation_budget: [Vec<crate::raster_budget::Budget>; 2],
    compose_budget: [crate::raster_budget::Budget; 2],
    draw_table: wgpu::Buffer,
    /// The draw of every object: visibility keys name the object (decoupled.slang key).
    object_draws: wgpu::Buffer,
    buffers: Vec<crate::rt::HitBuffer>,
}

#[derive(Clone)]
struct BinEvaluation {
    bin: u32,
    opaque: bool,
    pipeline: EvaluationPipeline,
    prepare: Option<(EvaluationPipeline, u32)>,
    provisional_fallback: Option<wgpu::ComputePipeline>,
}

#[derive(Clone)]
struct ShadePipelines {
    occupancy: Option<EvaluationPipeline>,
    boundaries: u32,
    indirect:Option<wgpu::ComputePipeline>,
    compose: EvaluationPipeline,
    classification: Option<Vec<wgpu::ComputePipeline>>,
    evaluate: Vec<BinEvaluation>,
}

/// Visibility offsets and merge budgets belong to a view's resolution and samples.
pub(crate) struct Sampling {
    passes: wgpu::Buffer,
    merges: wgpu::Buffer,
    stride: u32,
}
impl Sampling {
    pub(crate) fn new(d: &wgpu::Device, resolution: [u32; 2], samples: u32) -> Self {
        let batch = MERGE_BATCH.min(samples);
        // The same installed table is a constant vertex stream and the shade's
        // lens sequence. Its first record carries the sequence length.
        let mut passes = Vec::with_capacity(samples as usize + 1);
        passes.push([samples, 0, 0, 0, 0, 0, 0, 0]);
        passes.extend((0..samples).map(|sample| {
            let [x, y] = crate::sampling::clip_offset(resolution, sample as usize, samples as usize);
            let disk = crate::sampling::lens_disk(sample as usize, samples as usize);
            [x.to_bits(), y.to_bits(), sample, 0, disk.x.to_bits(), disk.y.to_bits(),
                (x*resolution[0] as f32*0.5).to_bits(), (y*resolution[1] as f32*0.5).to_bits()]
        }));
        // Whole-slot moments are view invariants, shared by every fully covered
        // pixel instead of walking the visibility lattice in each GPU lane.
        passes[0][1]=(passes.len()*2) as u32;
        let mut moments=[0f32;8];
        for sample in 0..samples {
            let [x,y]=crate::sampling::offset(sample as usize,samples as usize);
            moments[0]+=x;moments[1]+=y;moments[2]+=x*x;
            moments[3]+=y*y;moments[4]+=x*y;
            let disk=crate::sampling::lens_disk(sample as usize,samples as usize);
            moments[5]+=disk.x;moments[6]+=disk.y;
        }
        passes.push(moments.map(f32::to_bits));
        // A byte-mask lookup sums retained film moments without a
        // per-covered-sample loop in every slot.
        if samples.is_power_of_two() && samples <= 128 {
            passes[0][2]=(passes.len()*2) as u32;
            for first in (0..samples).step_by(8) {
                for mask in 0u32..256 {
                    let mut moments=[0f32;8];
                    for bit in 0..8 {
                        if first+bit>=samples || mask&(1<<bit)==0 {continue;}
                        let [x,y]=crate::sampling::offset((first+bit) as usize,samples as usize);
                        moments[0]+=x;moments[1]+=y;moments[2]+=x*x;
                        moments[3]+=y*y;moments[4]+=x*y;
                        let disk=crate::sampling::lens_disk((first+bit) as usize,samples as usize);
                        moments[5]+=disk.x;moments[6]+=disk.y;
                    }
                    passes.push(moments.map(f32::to_bits));
                }
            }
        }
        let passes = gpu_memory::buffer_init(d, "decoupled visibility passes", bytemuck::cast_slice(&passes), wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::STORAGE);
        let stride = d.limits().min_uniform_buffer_offset_alignment.max(PARAMETERS as u32);
        let mut blocks = Vec::new();
        for (first, count) in merge_batches(samples, batch) {
            blocks.extend_from_slice(bytemuck::cast_slice(&[first, count, samples, 0, 0, 0, 0, 0]));
            blocks.resize(blocks.len().next_multiple_of(stride as usize), 0);
        }
        let merges = gpu_memory::buffer_init(d, "decoupled merge batches", &blocks, wgpu::BufferUsages::UNIFORM);
        Self { passes, merges, stride }
    }
    pub(crate) fn pass_parameters(&self, sample: u32) -> wgpu::BufferSlice<'_> {
        let offset = (u64::from(sample) + 1) * VISIBILITY_PARAMETERS;
        self.passes.slice(offset..offset + VISIBILITY_PARAMETERS)
    }
}
pub(crate) struct RasterGeometry {
    draw_table: wgpu::Buffer,
    buffers: Vec<crate::rt::HitBuffer>,
    object_draws: wgpu::Buffer,
}
impl RasterGeometry {
    pub(crate) fn new(r:&Renderer,draws:&[install::Draw],plan:&crate::plan::ScenePlan)->Result<Self> {
        let d=&r.device;
        let (draw_table, buffers) = crate::rt::draw_table(r, draws)?;
        // Install gives every draw its own objects; a transparent draw's word has the top bit.
        let mut object_draws = vec![0u32; draws.iter().map(|draw| draw.instances.end as usize).max().unwrap_or(0).max(1)];
        for (index, draw) in draws.iter().enumerate() {
            for object in draw.instances.clone() {
                object_draws[object as usize] = index as u32 | u32::from(plan.draws[index].transparent) << 31;
            }
        }
        let object_draws = gpu_memory::buffer_init(d, "decoupled object draws", bytemuck::cast_slice(&object_draws), wgpu::BufferUsages::STORAGE);
        Ok(Self {draw_table,buffers,object_draws})
    }
}
/// Camera compilation decisions, made before pipeline-registry lookup and
/// consumed unchanged by installation.
#[derive(Clone, Copy)]
struct PreparedBinPlan {
    bin: u32,
    opaque: bool,
    shade_stage: ShadeStage,
    transfer_layout: [u32; 4],
    chunk_groups: u32,
}

#[derive(Clone)]
pub(crate) struct KernelPlan {
    pub(crate) kernels:Vec<pipelines::ProgramKernel>,
    features:crate::forward_variant::FeatureMask,
    pub(crate) material_count:u32,
    per_sample:bool,
    pub(crate) evaluation_words:u32,
    pub(crate) implicit_slots:bool,
    camera_probe_work:bool,
    needs_classification:bool,
    evaluators: Vec<(ShadeStage, Vec<u32>)>,
    prepared_bins: Vec<PreparedBinPlan>,
    pub(crate) program_bins: std::collections::HashMap<u32, u32>,
}
fn camera_stage_features(stage:ShadeStage,features:crate::forward_variant::FeatureMask)->crate::forward_variant::FeatureMask {
    use crate::forward_variant::{FEATURE_TRANSMISSION,FEATURE_SOLID_TRANSMISSION};
    match stage {
        ShadeStage::EvaluateOpaque|ShadeStage::EvaluatePreparedOpaque=>features & !(FEATURE_TRANSMISSION|FEATURE_SOLID_TRANSMISSION),
        ShadeStage::PrepareProgram(_)=>0,
        _=>features,
    }
}

/// Prepared camera evaluation writes every lobe into a fixed-stride transfer
/// buffer before shading. Unbounded dynamic blends (`None`) and static blends
/// whose single-workgroup footprint exceeds `TRANSFER_CAPACITY_VEC4S` must
/// stay on `EvaluateProgram` so lobes are never truncated or written out of
/// bounds.
fn prepared_camera_lobes(max_lobes: Option<u32>, record_vec4s: u32, aov_slots: u32) -> Option<u32> {
    let max_lobes = max_lobes?.max(1);
    let eval_vec4s = u64::from(max_lobes)
        .checked_mul(u64::from(record_vec4s))?
        .checked_add(u64::from(aov_slots))?;
    (eval_vec4s.checked_mul(u64::from(CAMERA_BIN_GROUP_WIDTH))?
        <= u64::from(crate::camera_native::TRANSFER_CAPACITY_VEC4S))
        .then_some(max_lobes)
}

impl KernelPlan {
    pub(crate) fn table_only(&self) -> bool { table_only(self.material_count) }
    pub(crate) fn probe_lit(&self) -> bool { self.features & crate::forward_variant::FEATURE_LIT != 0 }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(draws:&[install::Draw],features:crate::forward_variant::FeatureMask,plan:&crate::plan::ScenePlan,render:&vork_scene::Render,visibility:&[u32],records:&[crate::materials::MaterialRecord],lit_programs:&std::collections::HashSet<u32>,boundary_capacity:u32,emitter_profiles:bool, scene:&mut crate::slang_forward::SlangScene, programs:Option<&crate::programs::Programs>, materials:&[crate::materials::Material],fixed_draws:bool)->Result<Self> {
        use crate::forward_variant::{FEATURE_CAMERA_RECEIVERS,FEATURE_REFLECTIONS,FEATURE_INDIRECT_CONTROLS};
        let features=features
            | if plan.effects.indirect || plan.effects.reflections || plan.screen_refraction || plan.effects.probes {FEATURE_CAMERA_RECEIVERS} else {0}
            | if plan.effects.reflections {FEATURE_REFLECTIONS} else {0}
            | if plan.effects.indirect || plan.effects.probes {FEATURE_INDIRECT_CONTROLS} else {0};
        // Keep coverage and material binning intact. The installed draw flags
        // reserve every transparent producer, including animated draws.
        scene.opaque_camera_slots = !plan.transparent && !scene.field_controls
            && !scene.software_raster && !scene.native_curves;
        scene.opaque_camera_composition = scene.opaque_camera_slots
            && !plan.screen_refraction && !plan.effects.subsurface;
        let material_count=records.iter().map(|r|r.tag[0]).max().unwrap_or(0)+TABLE_MATERIAL_BINS;
        let opacity=vork_scene::v2::OPENPBR.iter().position(|p|p.name=="geometry_opacity").expect("OpenPBR opacity");
        // ClassifyEvaluation also expands ordinary table transparency: a solid
        // rear can be hidden on only some samples, a transmitting silhouette
        // varies across its coverage, and sampled front opacity expands receivers.
        // These are visibility-dependent even with constant material inputs and
        // ray refraction. The installed transparent plan must reserve them before
        // the first exposure, rather than learning the policy through overflow.
        let per_sample=draws.iter().any(|d|d.implicit.is_some()) || !table_only(material_count) || plan.transparent || plan.screen_refraction || records.iter().any(|r|
            r.tag[2]&(constants::FLAG_VERTEX_ALPHA|vork_slang::registry::FLAG_SAMPLE_MATERIAL)!=0 || (r.inputs[opacity]&constants::MATERIAL_TAP_INDEX_MASK)!=0);
        let evaluation_words=evaluation_words(features,plan.transparent,plan.effects.subsurface,render.settings.integrator.subsurface_method()==Some(vork_scene::v2::SubsurfaceMethod::Thickness),render.aovs.len() as u32);
        let mut program_kinds = std::collections::HashMap::new();
        for material in materials {
            let kind = program_kinds.entry(material.program).or_insert(Some(material.transparent));
            if *kind != Some(material.transparent) { *kind = None; }
        }
        let kernel = |stage| {
            let opaque_program = matches!(stage, ShadeStage::EvaluateProgram(id) if program_kinds.get(&id) == Some(&Some(false)));
            let features=if opaque_program {
                features & !(crate::forward_variant::FEATURE_TRANSMISSION|crate::forward_variant::FEATURE_SOLID_TRANSMISSION)
            } else {
                camera_stage_features(stage,features)
            };
            let features=features | if stage==ShadeStage::Compose && plan.screen_refraction && plan.effects.subsurface {crate::forward_variant::FEATURE_RECEIVER_DIFFUSION} else {0};
            // Only transport evaluators and the containment prepass need the
            // installed active-set capacity. Opaque/classify/compose stages keep
            // their existing zero-transport kernels and generic fallbacks.
            let boundaries = match stage {
                ShadeStage::Evaluate | ShadeStage::Occupancy | ShadeStage::EvaluatePrepared => boundary_capacity,
                ShadeStage::EvaluateProgram(id) if !opaque_program && !lit_programs.contains(&id) => boundary_capacity,
                _ => 0,
            };
            crate::pipelines::ProgramKernel::Decoupled {stage,features,subsurface:render.settings.integrator.subsurface_method()==Some(vork_scene::v2::SubsurfaceMethod::Thickness),emitter_profiles,boundaries}
        };
        let implicit_slots=!per_sample && !plan.transparent;
        let needs_classification=!table_only(material_count) || visibility.iter().any(|&samples|!direct_visibility(samples,plan.transparent,plan.effects.subsurface));
        // Each program owns one bin; table slots split by transparency.
        let mut bins = std::collections::BTreeMap::new();
        let mut boundaries = std::collections::BTreeSet::new();
        for (draw, flags) in draws.iter().zip(&plan.draws) {
            let tag = records[draw.material].tag[0];
            let bin = if tag == 0 && !flags.transparent { material_count - 1 } else { tag };
            *bins.entry(bin).or_insert(false) |= flags.transparent;
            if boundary_capacity > 0 && materials[draw.material].solid_transmission { boundaries.insert(tag); }
        }
        // A full-coverage surface can still tint the shadow reaching a screen receiver.
        let tags: std::collections::BTreeSet<u32> = materials.iter()
            .filter(|m| m.camera_shadow_caster_program(scene.ray_refraction))
            .map(|m| m.program).collect();
        let casters = if let Some(programs) = programs.filter(|p| p.native.is_some() && fixed_draws && (scene.ray_refraction || !tags.is_empty())) {
            if scene.ray_refraction && boundary_capacity > 0 {
                let table = programs.camera_subset(&boundaries, scene.aov_count)?;
                scene.camera_consumers.entry(ShadeStage::Occupancy).or_default().table = Some(std::sync::Arc::new(table));
            }
            Some((std::sync::Arc::new(programs.camera_subset(&tags, scene.aov_count)?), tags))
        } else if let Some(native) = programs.and_then(|p| p.native.clone()).filter(|_| !scene.ray_refraction && !tags.is_empty()) {
            Some((native, tags))
        } else { None };
        let has_opaque_table = bins.contains_key(&(material_count - 1));
        let has_transparent_table = bins.contains_key(&0);
        let record_vec4s = (crate::programs::abi().closure_vec4s() + 1) as u32;
        let prepared_lobes = |tag: u32| -> Option<u32> {
            if scene.field_controls || scene.software_raster
                || lit_programs.contains(&tag)
                || ((scene.ray_refraction || plan.screen_refraction) && program_kinds[&tag] != Some(false))
            {
                return None;
            }
            let programs = programs.filter(|p| p.native.is_some() && !p.program_requires_trace(tag))?;
            let aov_slots = if programs.program_has_aov(tag) { scene.aov_count as u32 } else { 0 };
            prepared_camera_lobes(programs.program_blend_lobes(tag), record_vec4s, aov_slots)
        };
        let mut groups = std::collections::HashMap::new();
        let mut evaluators: Vec<(ShadeStage, Vec<u32>)> = Vec::new();
        let mut prepared_bins: Vec<PreparedBinPlan> = Vec::new();
        let mut prepared_shades: Vec<ShadeStage> = Vec::new();
        for (bin, transparent) in bins {
            let stage = if bin == material_count - 1 { ShadeStage::EvaluateOpaque }
                else if bin == 0 { ShadeStage::Evaluate } else { ShadeStage::EvaluateProgram(bin) };
            let caster_subset = casters.as_ref().filter(|_| !transparent || !scene.ray_refraction);
            if let ShadeStage::EvaluateProgram(tag) = stage && let Some(max_lobes) = prepared_lobes(tag) {
                let programs = programs.expect("authored camera programs");
                let unit = std::sync::Arc::new(programs.camera_eval_unit(tag, scene.aov_count)?);
                let prep_stage = ShadeStage::PrepareProgram(tag);
                let prep = scene.camera_consumers.entry(prep_stage).or_default();
                prep.primary = Some(unit);
                prep.eval_uses_attributes = programs.program_uses_attributes(tag);
                let shade_stage = if program_kinds[&tag] == Some(false) {
                    if has_opaque_table && caster_subset.is_some() {
                        scene.camera_consumers.entry(ShadeStage::EvaluateOpaque).or_default().prepared_hybrid = true;
                        ShadeStage::EvaluateOpaque
                    } else {
                        let consumer = scene.camera_consumers.entry(ShadeStage::EvaluatePreparedOpaque).or_default();
                        consumer.primary_transparent = Some(false);
                        if consumer.casters.is_none() {
                            consumer.casters = caster_subset.map(|(source, _)| source.clone());
                        }
                        ShadeStage::EvaluatePreparedOpaque
                    }
                } else if program_kinds[&tag] == Some(true) && has_transparent_table && (caster_subset.is_some() || scene.ray_refraction) {
                    scene.camera_consumers.entry(ShadeStage::Evaluate).or_default().prepared_hybrid = true;
                    ShadeStage::Evaluate
                } else {
                    let consumer = scene.camera_consumers.entry(ShadeStage::EvaluatePrepared).or_default();
                    let kind = program_kinds[&tag];
                    if !prepared_shades.contains(&ShadeStage::EvaluatePrepared) {
                        consumer.primary_transparent = kind;
                    } else if consumer.primary_transparent != kind {
                        consumer.primary_transparent = None;
                    }
                    if consumer.casters.is_none() {
                        consumer.casters = caster_subset.map(|(source, _)| source.clone());
                    }
                    ShadeStage::EvaluatePrepared
                };
                if !prepared_shades.contains(&shade_stage) {
                    prepared_shades.push(shade_stage);
                }
                if max_lobes > 1 {
                    scene.camera_consumers.entry(shade_stage).or_default().prepared_lobes = true;
                }
                if programs.camera_group_facts(tag).0 {
                    scene.camera_consumers.entry(shade_stage).or_default().prepared_hair = true;
                }
                let aov_slots = if programs.program_has_aov(tag) { scene.aov_count as u32 } else { 0 };
                let flags = 1u32 | (u32::from(programs.has_physical_hair()) << 1);
                let eval_vec4s = max_lobes * record_vec4s + aov_slots;
                let chunk_groups = (crate::camera_native::TRANSFER_CAPACITY_VEC4S / eval_vec4s / CAMERA_BIN_GROUP_WIDTH).max(1);
                let chunk_evals = chunk_groups.saturating_mul(CAMERA_BIN_GROUP_WIDTH);
                prepared_bins.push(PreparedBinPlan {
                    bin,
                    opaque: program_kinds[&tag] == Some(false),
                    shade_stage,
                    transfer_layout: [max_lobes, record_vec4s, aov_slots | (flags << 16), chunk_evals],
                    chunk_groups,
                });
                continue;
            }
            if let (ShadeStage::EvaluateProgram(tag), Some(programs)) = (stage, programs.filter(|p| p.native.is_some())) {
                let (hair, has_aov) = programs.camera_group_facts(tag);
                let caps = programs.native.as_ref().expect("authored camera programs").camera[tag as usize - 1].capabilities;
                let mut family = kernel(stage);
                if let pipelines::ProgramKernel::Decoupled { stage, .. } = &mut family {
                    *stage = ShadeStage::EvaluateProgram(0);
                }
                let reach = caster_subset.map(|(_, tags)| tags);
                let key = (family, reach, caps, hair, has_aov, program_kinds[&tag]);
                let index = *groups.entry(key).or_insert(evaluators.len());
                if index < evaluators.len() {
                    evaluators[index].1.push(bin);
                    continue;
                }
            }
            let consumer = scene.camera_consumers.entry(stage).or_default();
            if let ShadeStage::EvaluateProgram(tag) = stage {
                consumer.primary_transparent = program_kinds[&tag];
            }
            consumer.casters = caster_subset.map(|(source, _)| source.clone());
            evaluators.push((stage, vec![bin]));
        }
        let mut program_bins = std::collections::HashMap::new();
        for (stage, bins) in &evaluators {
            if bins.len() > 1 {
                let rep = bins[0];
                for &bin in bins {
                    program_bins.insert(bin, rep);
                }
                let mut primary = programs.expect("authored bins").camera_subset(&bins.iter().copied().collect(), scene.aov_count)?;
                primary.primary_modules();
                scene.camera_consumers.get_mut(stage).unwrap().primary = Some(std::sync::Arc::new(primary));
            }
        }
        // Register both visibility layouts. The count selects which pipelines
        // to build, and a retained install can need classification later.
        let mut stages=vec![ShadeStage::Compose, if implicit_slots {ShadeStage::Index} else {ShadeStage::Classify}, ShadeStage::Prefix];
        if !implicit_slots {stages.push(ShadeStage::Scatter);}
        for (stage, _) in &evaluators {
            if !stages.contains(stage) { stages.push(*stage); }
        }
        for stage in &prepared_shades {
            if !stages.contains(stage) { stages.push(*stage); }
        }
        for prepared in &prepared_bins {
            stages.push(ShadeStage::PrepareProgram(prepared.bin));
        }
        if boundary_capacity>0 {stages.push(ShadeStage::Occupancy);}
        // Screen GI reads the capture only at rejected endpoints. The camera
        // connection stage evaluates full materials at secondary intersections.
        let camera_probe_work=plan.effects.probes && !plan.effects.ray_indirect;
        if camera_probe_work {stages.push(ShadeStage::Indirect);}
        let kernels=stages.into_iter().map(kernel).collect();
        Ok(Self {kernels,features,material_count,per_sample,evaluation_words,implicit_slots,camera_probe_work,needs_classification,evaluators,prepared_bins,program_bins})
    }
}

pub(crate) struct CameraRecipes {
    draws: std::collections::HashMap<ShadeStage, CameraRecipe>,
    classification: Vec<CameraRecipe>,
}

impl CameraRecipes {
    pub(crate) fn declare(r: &Renderer, p: &CachedPipelines, plan: &KernelPlan, captured: &pipelines::KernelInputs,
        variants: &pipelines::VariantCompile, provisional_shaders: bool) -> Result<Self> {
        let recipes = crate::programs::parallel_map(&plan.kernels, |&kernel| {
            CameraAlternatives::declare(p, kernel, provisional_shaders).select(r, p, captured, variants)
        })?;
        let mut draws: std::collections::HashMap<_, _> = plan.kernels.iter().zip(recipes)
            .map(|(kernel, recipe)| {
                let pipelines::ProgramKernel::Decoupled { stage, .. } = *kernel else { unreachable!("camera kernel") };
                (stage, recipe)
            }).collect();
        let first = if plan.implicit_slots { ShadeStage::Index } else { ShadeStage::Classify };
        let classification = [first, ShadeStage::Prefix].into_iter()
            .chain((!plan.implicit_slots).then_some(ShadeStage::Scatter))
            .map(|stage| draws.remove(&stage).expect("planned classification stage"))
            .collect();
        Ok(Self { draws, classification })
    }
}

impl Install {
    pub(crate) fn variants_ready(&self)->bool {
        self.shades.compose.ready()
            && self.shades.evaluate.iter().all(|e| {
                e.pipeline.ready() && e.prepare.as_ref().is_none_or(|(p, _)| p.ready())
            })
            && self.shades.occupancy.as_ref().is_none_or(pipelines::Drawn::ready)
    }
    pub(crate) fn deferred_variants(&self)->usize {
        usize::from(self.shades.compose.deferred())
            + self.shades.evaluate.iter().filter(|e|e.pipeline.deferred()).count()
            + self.shades.evaluate.iter().filter(|e| e.prepare.as_ref().is_some_and(|(p, _)| p.deferred())).count()
            + usize::from(self.shades.occupancy.as_ref().is_some_and(pipelines::Drawn::deferred))
    }

    pub(crate) fn new(r: &Renderer, pipelines: &std::sync::Arc<crate::pipelines::CachedPipelines>, draws: &[install::Draw], plan: &crate::plan::ScenePlan, render: &vork_scene::Render, ray_refraction: bool, boundary_capacity:u32, variants:&pipelines::VariantCompile, kernel_plan:&KernelPlan, recipes: CameraRecipes) -> Result<Self> {
        use crate::forward_variant::{FEATURE_CAMERA_RECEIVERS,FEATURE_REFLECTIONS,FEATURE_INDIRECT_CONTROLS};
        let KernelPlan { features, material_count, per_sample, evaluation_words,
            implicit_slots, camera_probe_work, needs_classification, evaluators, prepared_bins, .. } = kernel_plan;
        let CameraRecipes { draws: recipes, classification: classification_recipes } = recipes;
        let compile = |stage| recipes[&stage].build(&r.compiler, pipelines, &r.device);
        if *camera_probe_work && r.adapter_info.backend != wgpu::Backend::Metal { indirect_arguments_pipeline(r); }
        let RasterGeometry {draw_table,buffers,object_draws}=RasterGeometry::new(r,draws,plan)?;
        let mut unique_shade_stages: Vec<ShadeStage> = Vec::new();
        for (stage, _) in evaluators {
            if !unique_shade_stages.contains(stage) { unique_shade_stages.push(*stage); }
        }
        for prepared in prepared_bins {
            if !unique_shade_stages.contains(&prepared.shade_stage) { unique_shade_stages.push(prepared.shade_stage); }
        }
        let work_count = unique_shade_stages.len() + prepared_bins.len();
        let cursor=std::sync::atomic::AtomicUsize::new(0);
        let shades=std::thread::scope(|scope| {
            let compose=scope.spawn(||recipes[&ShadeStage::Compose].evaluate(r, pipelines, variants));
            let classify = needs_classification.then(|| scope.spawn(|| classification(r, pipelines, &classification_recipes)));
            let jobs:Vec<_>=(0..work_count.min(std::thread::available_parallelism().map_or(1,usize::from))).map(|_|scope.spawn(|| {
                let mut shade_results: Vec<(ShadeStage, EvaluationPipeline)> = Vec::new();
                let mut prep_results: Vec<(u32, EvaluationPipeline)> = Vec::new();
                loop {
                    let index=cursor.fetch_add(1,std::sync::atomic::Ordering::Relaxed);
                    if index < unique_shade_stages.len() {
                        let stage = unique_shade_stages[index];
                        let pipeline = recipes[&stage].evaluate(r, pipelines, variants)?;
                        shade_results.push((stage, pipeline));
                    } else if let Some(prepared) = prepared_bins.get(index - unique_shade_stages.len()) {
                        let pipeline = recipes[&ShadeStage::PrepareProgram(prepared.bin)].evaluate(r, pipelines, variants)?;
                        prep_results.push((prepared.bin, pipeline));
                    } else {
                        break;
                    }
                }
                anyhow::Ok((shade_results, prep_results))
            })).collect();
            let mut shade_map: std::collections::HashMap<ShadeStage, EvaluationPipeline> = std::collections::HashMap::new();
            let mut prep_map: std::collections::HashMap<u32, EvaluationPipeline> = std::collections::HashMap::new();
            for job in jobs {
                let (s, p) = pipelines::join(job)?;
                shade_map.extend(s);
                prep_map.extend(p);
            }
            let mut prepared_fallbacks: std::collections::HashMap<ShadeStage, wgpu::ComputePipeline> = std::collections::HashMap::new();
            let mut evaluate: Vec<BinEvaluation> = Vec::with_capacity(evaluators.len() + prepared_bins.len());
            for (stage, bins) in evaluators {
                evaluate.push(BinEvaluation {
                    bin: bins[0],
                    opaque: *stage == ShadeStage::EvaluateOpaque,
                    pipeline: shade_map[stage].clone(),
                    prepare: None,
                    provisional_fallback: None,
                });
            }
            for prepared in prepared_bins {
                let prep = prep_map.remove(&prepared.bin).expect("prepared pipeline");
                let provisional_fallback = if prep.pending() {
                    if let Some(existing) = prepared_fallbacks.get(&prepared.shade_stage) {
                        Some(existing.clone())
                    } else if let Some(shade_recipe) = recipes.get(&prepared.shade_stage)
                        && let Some(shader) = pipelines.shader.camera_provisional_fallback(shade_recipe.kernel)
                    {
                        let layout = pipelines.compute_layout_for(&r.device, shade_recipe.kernel, &shade_recipe.groups, "decoupled shade");
                        let fallback = pipelines.provisional_camera_pipeline(r, shader, &shade_recipe.groups, &layout)?;
                        prepared_fallbacks.insert(prepared.shade_stage, fallback.clone());
                        Some(fallback)
                    } else {
                        None
                    }
                } else {
                    None
                };
                evaluate.push(BinEvaluation {
                    bin: prepared.bin,
                    opaque: prepared.opaque,
                    pipeline: shade_map[&prepared.shade_stage].clone(),
                    prepare: Some((prep, prepared.chunk_groups)),
                    provisional_fallback,
                });
            }
            evaluate.sort_by_key(|e| e.bin);
            let compose = pipelines::join(compose)?;
            let classification=classify.map(pipelines::join).transpose()?;
            let occupancy=(boundary_capacity>0).then(||recipes[&ShadeStage::Occupancy].evaluate(r, pipelines, variants)).transpose()?;
            let indirect=camera_probe_work.then(||compile(ShadeStage::Indirect)).transpose()?;
            anyhow::Ok(ShadePipelines {occupancy,boundaries:boundary_capacity,indirect,compose,evaluate,classification})
        })?;
        let prepared_layouts: std::collections::HashMap<u32, [u32; 4]> = prepared_bins
            .iter()
            .map(|p| (p.bin, p.transfer_layout))
            .collect();
        let composition_flags= (u32::from(*camera_probe_work)*vork_slang::registry::CAMERA_PROBE_WORK) | (u32::from(features & crate::forward_variant::FEATURE_LIT!=0)*vork_slang::registry::CAMERA_PROBE_LIT) | (u32::from(*implicit_slots)*CAMERA_IMPLICIT_SLOTS) | (u32::from(render.settings.integrator.subsurface_method()==Some(vork_scene::v2::SubsurfaceMethod::Thickness))<<5) | (u32::from(ray_refraction)<<4) | u32::from(features & FEATURE_CAMERA_RECEIVERS != 0)
            | (u32::from(features & FEATURE_REFLECTIONS != 0)<<1)
            | (u32::from(features & FEATURE_INDIRECT_CONTROLS != 0)<<2)
            | (u32::from(features & crate::forward_variant::FEATURE_SOLID_TRANSMISSION != 0)<<3);
        Ok(Self {
            mesh_corners: mesh_corners(draws),
            shades, classification_recipes, per_sample: *per_sample, evaluation_words: *evaluation_words, composition_flags, materials: *material_count,
            prepared_layouts,
            evaluation_budget: std::array::from_fn(|_| (0..*material_count).map(|_| Default::default()).collect()),
            compose_budget: Default::default(),
            draw_table, object_draws, buffers,
        })
    }

    pub(crate) fn reset_budgets(&mut self) {
        self.evaluation_budget = std::array::from_fn(|_| (0..self.materials).map(|_| Default::default()).collect());
        self.compose_budget = Default::default();
    }

    pub(crate) fn probe_lit(&self) -> bool {
        self.composition_flags & vork_slang::registry::CAMERA_PROBE_LIT != 0
    }

    pub(crate) fn view_shape(&self, plan: &crate::plan::ScenePlan, reserved: u32) -> ViewShape {
        ViewShape::new(plan, table_only(self.materials), self.shades.boundaries, reserved, self.mesh_corners)
    }

    pub(crate) fn set_visibility_budget(&mut self, r: &Renderer, pipelines: &CachedPipelines, samples: u32) -> Result<()> {
        if samples > 1 && self.shades.classification.is_none() {
            self.shades.classification = Some(classification(r, pipelines, &self.classification_recipes)?);
        }
        Ok(())
    }

    pub(crate) fn pending_shaders(&self) -> usize {
        usize::from(self.shades.compose.pending())
            + self.shades.evaluate.iter().filter(|e| e.pipeline.pending()).count()
            + self.shades.evaluate.iter().filter(|e| e.prepare.as_ref().is_some_and(|(p, _)| p.pending())).count()
            + usize::from(self.shades.occupancy.as_ref().is_some_and(|pipeline| pipeline.pending()))
    }

    pub(crate) fn check_deferred_shaders(&self) -> Result<()> {
        self.shades.compose.check()?;
        for evaluate in &self.shades.evaluate {
            evaluate.pipeline.check()?;
            if let Some((prep, _)) = &evaluate.prepare {
                prep.check()?;
            }
        }
        if let Some(pipeline) = &self.shades.occupancy {
            pipeline.check()?;
        }
        Ok(())
    }
}

fn classification(r: &Renderer, pipelines: &CachedPipelines, recipes: &[CameraRecipe]) -> Result<Vec<wgpu::ComputePipeline>> {
    let first = recipes.first().expect("planned classification");
    let layout = pipelines.compute_layout_for(&r.device, first.kernel, &first.groups, "decoupled shade");
    recipes.iter().map(|recipe| recipe.build_in(&r.compiler, pipelines, &layout)).collect()
}

struct TieReplay {
    depth: wgpu::TextureView,
    enable: wgpu::Buffer,
}

/// A view's transparent fragment lists (decoupled_fragment_region.slang).
/// Successive regions and sample batches reuse the same records and list heads.
pub(crate) struct Fragments {
    replay: Option<TieReplay>,
    list_bytes: u64,
    pub(crate) buffer: wgpu::Buffer,
    /// Visibility group 2 over the list, for transparent draws' fragment stage.
    pub(crate) bind: Option<wgpu::BindGroup>,
    pub(crate) geometry: Option<wgpu::BindGroup>,
    explicit_depth: bool,
    regions: Vec<FragmentRegion>,
    origins: Option<wgpu::Buffer>,
}

// A binary partition has at most 32 leaves. A leaf at the floor grows
// against the binding limit. Each node retains only its own measured demand.
pub const FRAGMENT_NODES: usize = 63;
type FragmentMetadata = [u32; 8];
const FRAGMENT_METADATA_OFFSET: u64 = 2 * size_of::<u32>() as u64;
const FRAGMENT_METADATA_BYTES: u64 = size_of::<FragmentMetadata>() as u64;
pub(crate) const FRAGMENT_COUNTS_OFFSET: u64 = FRAGMENT_METADATA_OFFSET + FRAGMENT_METADATA_BYTES;
const FRAGMENT_HEADER: u64 = vork_slang::registry::FRAGMENT_HEADER_WORDS as u64 * 4;
const FRAGMENT_RECORD: u64 = vork_slang::registry::FRAGMENT_RECORD_WORDS as u64 * 4;
const FRAGMENT_MEMORY_SHARE: u64 = 16;

#[derive(Debug)]
struct FragmentRegion {
    node: usize,
    origin: [u32; 2],
    extent: [u32; 2],
    capacity: u32,
}

impl FragmentRegion {
    fn metadata(&self, [width, height]: [u32; 2]) -> FragmentMetadata {
        [
            self.capacity,
            width,
            height,
            self.origin[0],
            self.origin[1],
            self.extent[0],
            self.extent[1],
            self.node as u32,
        ]
    }

    fn heads(&self) -> u64 { FRAGMENT_HEADER + u64::from(self.capacity) * FRAGMENT_RECORD }
}

fn fragment_list_bytes(pixels:u64,samples:u32,transparent:bool,fields:bool)->u64 {
    if transparent {u64::from(MERGE_BATCH.min(samples))*pixels*if fields {8} else {4}} else {0}
}

fn fragment_storage(extent: [u32; 2], head: u64, replay: bool, demands: &[u32; FRAGMENT_NODES],
    preferred: u64, limit: u64) -> Result<(Vec<FragmentRegion>, u64)> {
    if head == 0 && !replay {
        return Ok((vec![FragmentRegion { node:0, origin:[0,0], extent, capacity:0 }], FRAGMENT_HEADER));
    }
    let mut pending = vec![(0, [0, 0], extent)];
    let mut regions = Vec::new();
    let mut bytes = FRAGMENT_HEADER;
    while let Some((node, origin, size)) = pending.pop() {
        let pixels = u64::from(size[0]) * u64::from(size[1]);
        let heads = FRAGMENT_HEADER + pixels * (head + if replay { 4 } else { 0 });
        let demand = if head == 0 { 0 } else { u64::from(demands[node]) };
        let records = if head == 0 { 0 } else { (2 * pixels).max(demand) };
        let desired = heads + records * FRAGMENT_RECORD;
        let axis = usize::from(size[1] > size[0]);
        if desired > preferred && node * 2 + 2 < FRAGMENT_NODES && size[axis] >= 2 * TILE {
            let mut first = size;
            first[axis] /= 2;
            let mut second = size;
            second[axis] -= first[axis];
            let mut next = origin;
            next[axis] += first[axis];
            pending.push((2 * node + 2, next, second));
            pending.push((2 * node + 1, origin, first));
            continue;
        }
        // After splitting, give the unmeasured child the available share on
        // its first attempt. A whole-view allocation starts at two faces/site.
        let target = if node == 0 { desired } else { desired.max(preferred) };
        let allocation = target.min(limit);
        if heads + demand * FRAGMENT_RECORD > allocation {
            return Err(crate::gpu_memory::device_limit("transparent fragments",
                format_args!("{}x{} region with {demand} measured records needs {} bytes",size[0],size[1],heads+demand*FRAGMENT_RECORD),
                format_args!("{limit} bytes"), "reduce overlapping transparent geometry or resolution").into());
        }
        let capacity = if head == 0 { 0 } else { u32::try_from((allocation - heads) / FRAGMENT_RECORD)? };
        bytes = bytes.max(heads + u64::from(capacity) * FRAGMENT_RECORD);
        regions.push(FragmentRegion { node, origin, extent:size, capacity });
    }
    Ok((regions, bytes))
}

impl Fragments {
    pub(crate) fn new(s: &InstalledScene, r: &Renderer, [w, h]: [u32; 2], samples: u32, sampling:&Sampling, ranks: &[u32], deforms:&[Option<EvaluatedGeometry>]) -> Result<Self> {
        let d = &r.device;
        let explicit_depth = s.plan.transparent && (s.pipelines.field_controls || s.pipelines.software_raster);
        let heads_per_pixel = fragment_list_bytes(1, samples, s.plan.transparent, explicit_depth);
        let limits = d.limits();
        let minimum = if s.plan.transparent { FRAGMENT_HEADER + heads_per_pixel + 2 * FRAGMENT_RECORD } else { FRAGMENT_HEADER };
        gpu_memory::storage_binding(&limits, "transparent fragment lists for one pixel", minimum,
            "reduce samples with --set samples=N")?;
        let memory = r.planning_memory(r.camera_memory);
        let limit = memory.min(limits.max_storage_buffer_binding_size).min(limits.max_buffer_size)
            .min((u64::from(u32::MAX) + 1) * 4);
        let preferred = (memory / FRAGMENT_MEMORY_SHARE).max(minimum).min(limit);
        let mut demands = s.reservations.fragment_regions;
        demands[0] = demands[0].max(s.reservations.transparent_fragments);
        // The table and one sample of nearest depths live after the list storage.
        // Keep the existing object and indirect instance indices in both passes.
        let rank_bytes = std::mem::size_of_val(ranks) as u64;
        let available = limit.saturating_sub(rank_bytes);
        let (regions, list_bytes) = fragment_storage([w,h], heads_per_pixel, !ranks.is_empty(),
            &demands, preferred.min(available), available)?;
        let bytes = list_bytes + rank_bytes;
        let buffer = gpu_memory::buffer(d, &wgpu::BufferDescriptor {
            label: Some("transparent fragments"),
            size: bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let replay = if ranks.is_empty() { None } else {
            let base = u32::try_from(list_bytes / 4)?;
            r.queue.write_buffer(&buffer, FRAGMENT_HEADER - 8, bytemuck::bytes_of(&base));
            r.queue.write_buffer(&buffer, list_bytes, bytemuck::cast_slice(ranks));
            let depth = s.transients.target(d, "visibility rank", w, h, 1, wgpu::TextureFormat::Depth32Float,
                wgpu::TextureUsages::RENDER_ATTACHMENT).create_view(&Default::default());
            let enable = gpu_memory::buffer_init(d, "rank replay", bytemuck::bytes_of(&1u32), wgpu::BufferUsages::COPY_SRC);
            Some(TieReplay { depth, enable })
        };
        let metadata = |region: &FragmentRegion| region.metadata([w, h]);
        r.queue.write_buffer(&buffer, FRAGMENT_METADATA_OFFSET, bytemuck::bytes_of(&metadata(&regions[0])));
        let origins = (regions.len() > 1).then(|| {
            let headers: Vec<_> = regions.iter().map(metadata).collect();
            gpu_memory::buffer_init(d, "transparent fragment regions", bytemuck::cast_slice(&headers), wgpu::BufferUsages::COPY_SRC)
        });
        let bind = Some(d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("transparent fragments"),
            layout: &s.pipelines.fragments_layout,
            entries: &[entry(0,buffer.as_entire_binding())],
        }));
        let geometry = bind.as_ref().map(|_| {
            let (table,objects,source)=if let Some(g)=&s.software_geometry {(&g.draw_table,&g.object_draws,&g.buffers)} else {
                let g=s.decoupled.as_ref().expect("installed decoupled geometry");(&g.draw_table,&g.object_draws,&g.buffers)
            };
            let buffers=crate::rt::resolve_hit_buffers(source,deforms);
            let bindings=crate::rt::hit_bindings(&buffers);
            d.create_bind_group(&wgpu::BindGroupDescriptor {label:Some("transparent opacity geometry"),layout:&s.pipelines.fragments_geometry_layout,entries:&[
                entry(0,wgpu::BindingResource::BufferArray(&bindings)),
                entry(1,table.as_entire_binding()),entry(2,objects.as_entire_binding()),
                entry(3,sampling.passes.as_entire_binding()),
            ]})
        });
        Ok(Self { buffer, bind, geometry, explicit_depth, regions, origins, replay, list_bytes })
    }

}

pub(crate) fn indirect_arguments_entries()->[wgpu::BindGroupLayoutEntry;4] {
    [pipelines::buffer_entry(0,wgpu::ShaderStages::COMPUTE,wgpu::BufferBindingType::Storage {read_only:true}),
            pipelines::buffer_entry(1,wgpu::ShaderStages::COMPUTE,wgpu::BufferBindingType::Storage {read_only:false}),
            pipelines::buffer_entry(2,wgpu::ShaderStages::COMPUTE,wgpu::BufferBindingType::Uniform),
            pipelines::buffer_entry(3,wgpu::ShaderStages::COMPUTE,wgpu::BufferBindingType::Storage {read_only:false})]
}

fn indirect_arguments_pipeline(r:&Renderer)->&wgpu::ComputePipeline {
    r.pipelines.camera_indirect_args.get_or_init(|| {
        let entries=indirect_arguments_entries();
        let bind=r.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {label:Some("camera indirect arguments"),entries:&entries});
        let layout=r.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {label:Some("camera indirect arguments"),bind_group_layouts:&[Some(&bind)],immediate_size:0});
        compute_pipeline(r,"size unsupported diffuse connections",&layout,&native::CAMERA_INDIRECT_ARGS_PREPARE)
    })
}

/// One bounded work block's configuration and direct-dispatch extent.
#[derive(Clone, Copy)]
struct IndirectBlock {
    offset:u32,
    groups:u32,
}

/// One camera view's visibility targets, slots and recorded passes.
pub(crate) struct View {
    pub(crate) coverage: Option<super::coverage::Coverage>,
    pub(crate) receivers: wgpu::TextureView,
    pub(crate) normals: wgpu::TextureView,
    /// Install::merges' block stride (the merge's dynamic offset per batch).
    stride: u32,
    /// One view per layer of the batch's key array (render attachments).
    keys: Vec<wgpu::TextureView>,
    depth: wgpu::TextureView,
    pub(crate) studio_visibility_controls: bool,
    pub(crate) slots: wgpu::Buffer,
    pub(crate) subsurface_records: wgpu::Buffer,
    pub(crate) refraction_source: Option<(wgpu::TextureView,wgpu::Buffer)>,
    /// Each slot's reflection record and each pixel's reflection reconstruction
    /// guides, for the reflection passes (passes/reflections.rs).
    pub(crate) reflection_records: Vec<wgpu::Buffer>,
    pub(crate) reflection_field_bytes: u64,
    pub(crate) reflection_fields_per_buffer: u32,
    pub(crate) reflection_guides: wgpu::Buffer,
    /// Bytes of dense slots and list heads; merged views clear these per exposure.
    listed: u64,
    /// One opaque sample already is one slot; shade and reflections need no slot buffer.
    pub(super) direct_keys: bool,
    /// The overflow pool's allocations this exposure, the frame's demand once it
    /// was full, and its entries (decoupled_merge.slang); frame.rs grows the
    /// reservation to a nonzero demand.
    pub(crate) overflow: wgpu::Buffer,
    capacity_feedback: wgpu::Buffer,
    pub(crate) fragments: Fragments,
    passes: Vec<wgpu::RenderBundle>,
    /// Each pass's transparent fragments, drawn after its opaque keys; empty without transparency.
    transparent_passes: Vec<wgpu::RenderBundle>,
    merge_pipeline: wgpu::ComputePipeline,
    shade_pipeline: EvaluationPipeline,
    evaluation: ShadePipelines,
    evaluation_bins: wgpu::Buffer,
    evaluation_counts: Option<wgpu::Buffer>,
    evaluation_args: Option<wgpu::Buffer>,
    surface_transfer: wgpu::Buffer,
    material_count: u32,
    config_stride:u32,
    transport_parts:u32,
    /// Indirect dispatch blocks by band, then coverage word.
    indirect_offsets:Vec<Vec<Vec<IndirectBlock>>>,
    evaluation_allocator:wgpu::Buffer,
    /// GPU-sized bounded work blocks; Metal retains its direct launch policy.
    indirect_dispatch:Option<(wgpu::ComputePipeline,wgpu::BindGroup,wgpu::Buffer,u32)>,
    /// Shading bands of `band_rows` pixel rows (the last may be shorter); each
    /// band's dispatch data starts at block band * materials.
    pub(crate) bands: u32,
    pub(crate) band_rows: u32,
    packet_halo: u32,
    pub(crate) packet_storage_pixels: u32,
    pub(crate) packets: bool,
    pub(crate) spatial_lighting: bool,
    pub(crate) lighting_resolved: bool,
    pub(crate) packet_reflections: std::sync::OnceLock<Vec<crate::raster_budget::Work>>,
    evaluation_groups:u32,
    expected_evaluation_groups: u32,
    max_band_compose_groups: u32,
    pub(super) is_metal: bool,
    ray_refraction: bool,
    max_camera_stripes: u32,
    evaluation_budget: [Vec<crate::raster_budget::Budget>; 2],
    compose_budget: [crate::raster_budget::Budget; 2],
    merge: wgpu::BindGroup,
    /// The forward pass's scene globals, material and shadow groups, the hit buffers, the shade's own group.
    shade: [wgpu::BindGroup; 4],
    configs: DispatchConfigs,
    refraction: Option<Refraction>,
    pub(crate) extent: [u32; 2],
}
/// Screen refraction after the opaque shade: the opaque image's pyramid levels
/// (each drawn from the one before) and the transparent composite, whose own
/// group samples the pyramid.
struct Refraction {
    mips: crate::materials::MipChain,
    configs: DispatchConfigs,
}

struct DispatchConfigs {
    ordinary: wgpu::BindGroup,
    composition: wgpu::BindGroup,
    evaluation_layout: wgpu::BindGroupLayout,
    composition_layout: wgpu::BindGroupLayout,
    entries: crate::raster_budget::Bindings,
    label: &'static str,
    base: Vec<u8>,
    stride: usize,
    striped: Vec<std::sync::OnceLock<wgpu::BindGroup>>,
}

impl DispatchConfigs {
    fn new(
        device: &wgpu::Device, label: &'static str, evaluation_layout: wgpu::BindGroupLayout,
        composition_layout: wgpu::BindGroupLayout, entries: Vec<wgpu::BindGroupEntry<'_>>, mut initial: Vec<u8>,
        base_bytes: usize, stride: u32, max_stripes: u32,
    ) -> Self {
        let bindings = crate::raster_budget::Bindings::new(&entries);
        let config = gpu_memory::buffer_init(device, label, &initial, wgpu::BufferUsages::UNIFORM);
        let ordinary = Self::bind_data(device, label, &evaluation_layout, entries.clone(), &config, false);
        let composition = Self::bind_data(device, label, &composition_layout, entries, &config, true);
        // Deferred indirect connections use the extra blocks in the ordinary
        // bind group. Only the base camera settings need copies for stripes.
        initial.truncate(base_bytes);
        let striped = (0..max_stripes.ilog2()).map(|_| std::sync::OnceLock::new()).collect();
        Self { ordinary, composition, evaluation_layout, composition_layout, entries: bindings, label, base: initial, stride: stride as usize, striped }
    }

    fn bind_data<'a>(
        device: &wgpu::Device, label: &'static str, layout: &wgpu::BindGroupLayout,
        mut entries: Vec<wgpu::BindGroupEntry<'a>>, config: &'a wgpu::Buffer, compose: bool,
    ) -> wgpu::BindGroup {
        if !compose {
            entries.retain(|entry| entry.binding != AMBIENT_BINDING);
        }
        entries.push(entry(crate::camera_native::CONFIG_BINDING, wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: config, offset: 0, size: std::num::NonZeroU64::new(std::mem::size_of::<CameraConfig>() as u64),
        })));
        device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some(label), layout, entries: &entries })
    }

    fn range(&self, device: &wgpu::Device, block: u32, first_group: u32) -> wgpu::BindGroup {
        let at = block as usize;
        let mut config: CameraConfig = bytemuck::pod_read_unaligned(&self.base[at..at + std::mem::size_of::<CameraConfig>()]);
        config.evaluation_first = first_group * CAMERA_BIN_GROUP_WIDTH;
        let buffer = gpu_memory::buffer_init(device, self.label, bytemuck::bytes_of(&config), wgpu::BufferUsages::UNIFORM);
        Self::bind_data(device, self.label, &self.evaluation_layout, self.entries.entries(), &buffer, false)
    }

    fn bind(&self, device: &wgpu::Device, stripes: u32) -> &wgpu::BindGroup {
        if stripes == 1 { return &self.composition; }
        self.striped[(stripes.ilog2()-1) as usize].get_or_init(|| {
            let mut data = self.base.repeat(stripes as usize);
            for (stripe, blocks) in data.chunks_exact_mut(self.base.len()).enumerate() {
                for block in blocks.chunks_exact_mut(self.stride) {
                    let bytes = &mut block[..std::mem::size_of::<CameraConfig>()];
                    let mut config: CameraConfig = bytemuck::pod_read_unaligned(bytes);
                    config.evaluation_first = stripe as u32 * CAMERA_BIN_GROUP_WIDTH;
                    config.evaluation_group_stride = stripes;
                    bytes.copy_from_slice(bytemuck::bytes_of(&config));
                }
            }
            let buffer = gpu_memory::buffer_init(device, self.label, &data, wgpu::BufferUsages::UNIFORM);
            Self::bind_data(device, self.label, &self.composition_layout, self.entries.entries(), &buffer, true)
        })
    }
}

impl View {
    pub(crate) fn core_rows(&self, index: u32) -> std::ops::Range<u32> {
        band_range(self.extent[1], self.band_rows, index)
    }

    pub(crate) fn work_rows(&self, index: u32) -> std::ops::Range<u32> {
        with_packet_halo(self.core_rows(index), self.extent[1], self.packet_halo)
    }

    pub(crate) fn samples(&self)->u32 {self.passes.len() as u32}
    pub(crate) fn new(
        s: &InstalledScene,
        r: &Renderer,
        settings: &vork_scene::Render,
        view_graph: &crate::graph::Graph,
        exposure_samples: u32,
        fixed_camera: Option<usize>,
        extent: [u32; 2],
        sampling: &Sampling,
        targets: &mut crate::view::Targets,
        [passes, transparent_passes]: [Vec<wgpu::RenderBundle>; 2],
        fragments: Fragments,
        deforms: &[Option<EvaluatedGeometry>],
        [global, material, shadow]: [wgpu::BindGroup; 3],
        shader_errors:Option<&wgpu::Buffer>,
        emitter_weights:Option<&wgpu::Buffer>,
        retain_budget: bool,
    ) -> Result<Self> {
        let d = &r.device;
        let installed = s.decoupled.as_ref().context("decoupled shading install")?;
        let samples = passes.len() as u32;
        let [w, h] = extent;
        let limits = camera_limits(d.limits());
        let shape = installed.view_shape(&s.plan, s.reservations.visibility_pool);
        let direct_keys = shape.direct_keys(samples);
        let memory=r.planning_memory(r.camera_memory);
        let hemisphere = view_graph.runs(crate::graph::Pass::Ao);
        let admission = admit_camera(memory, s.camera_lighting_facts(installed), settings, view_graph, exposure_samples, samples, fixed_camera, shape, &limits)?;
        let lighting = admission.lighting;
        let spatial_incident = lighting == CameraLighting::Spatial;
        let emission_only = lighting == CameraLighting::EmissionOnly;
        let pixels = u64::from(w) * u64::from(h);
        let hemisphere_bytes = hemisphere_bytes(pixels, samples);
        if lighting == CameraLighting::CustomIndirect
            && let Some(material) = &s.first_program_material {
            crate::warnings::approximated("raster_approximation",
                serde_json::json!({"feature": "spatial indirect lighting", "material": material}),
                format!("raster: custom surface material `{material}` selects one-hit ray GI with whole-image denoising for the whole view"));
        }
        let camera_probe_work=installed.composition_flags&vork_slang::registry::CAMERA_PROBE_WORK!=0;
        let CameraAdmission {packet_rows, incident_halo, packet_halo, work_stride, indirect_words, local_lights, spatial_lights, ..} = admission;
        let packets=packet_rows.is_some();
        let packet_rows=packet_rows.unwrap_or(h);
        let packet_count=h.div_ceil(packet_rows);
        let storage_rows=(0..packet_count).map(|index| {
            let work=with_packet_halo(band_range(h,packet_rows,index),h,packet_halo);
            work.end-work.start
        }).max().unwrap_or(h);
        let storage_extent=[w,storage_rows];
        let storage_pixels=u64::from(w)*u64::from(storage_rows);
        let layers = MERGE_BATCH.min(samples);
        let key_array = s.transients.texture(d, &wgpu::TextureDescriptor {
            label: Some("visibility keys"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: layers },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: KEY_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let keys: Vec<_> = (0..layers).map(|layer| key_array.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2),
            base_array_layer: layer,
            array_layer_count: Some(1),
            ..Default::default()
        })).collect();
        let batch = key_array.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        // The studio beauty can use the centred visibility sample directly.
        // Controls still use their own prepass depth so their equality test
        // compares depths produced by the nominal vertex program.
        let studio_visibility_controls = settings.settings.pinhole_instant
            && retain_budget
            && exposure_samples == 1
            && samples == 1
            && s.pipelines.raster_samples == 1
            && !s.pipelines.field_controls
            && !s.pipelines.software_raster
            && !packets
            && fragments.origins.is_none()
            && view_graph.uses("depth 4x")
            && direct_keys
            && studio_receivers(&s.plan, settings)
            && table_only(installed.materials);
        let depth = if studio_visibility_controls && !s.readback.has_controls() {
            targets.depth.clone()
        } else {
            s.transients.target(d, "visibility depth", w, h, 1, wgpu::TextureFormat::Depth32Float,
                wgpu::TextureUsages::RENDER_ATTACHMENT).create_view(&Default::default())
        };
        // decoupled_slots.slang SlotLayout: dense slots and a list head per pixel, then
        // the pool, bounded by all dependent bindings or the measured reservation.
        let stride = u64::from(VISIBILITY_KEY_WORDS + samples.div_ceil(32));
        let listed = storage_pixels * (u64::from(VISIBILITY_SLOTS) * stride + 1) * 4;
        let pool = if packets {storage_pixels*u64::from(samples.saturating_sub(VISIBILITY_SLOTS))} else {visibility_pool(&limits, shape, extent, samples)};
        let [bytes, metadata_size, capture_bytes, record_bytes, mut guide_bytes] = if packets {
            view_bindings_with_pool(shape,storage_extent,samples,pool).map(|(_,bytes)|bytes)
        } else {check_view(&limits, extent, samples, shape)?};
        if packets {
            guide_bytes=view_bindings_with_pool(shape,extent,samples,0)[4].1;
            for (label,bytes) in view_bindings_with_pool(shape,storage_extent,samples,pool) {gpu_memory::storage_binding(&limits,label,bytes, "reduce resolution or request fewer samples")?;}
            gpu_memory::storage_binding(&limits,"reflection guides",guide_bytes, "reduce resolution or request fewer samples")?;
        }
        let occupancy_row=occupancy_row_bytes(w,samples,shape.boundaries);
        let metadata_size=metadata_size-occupancy_row*u64::from(storage_rows.min(TILE));
        let slots = s.transients.buffer(d, "visibility slots", bytes, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC);
        let overflow = gpu_memory::buffer_init(d, "visibility slot overflow", bytemuck::cast_slice(&[0, 0, u32::try_from(pool)?]),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC);
        let merge_pipeline = merge_pipeline(r)?;
        let shade_pipeline = &installed.shades;
        let evaluation=shade_pipeline.clone();
        let shade_pipeline = shade_pipeline.compose.clone();
        let packet_merges=if packets {
            let mut blocks=Vec::new();
            for band in 0..packet_count {
                let work=with_packet_halo(band_range(h,packet_rows,band),h,packet_halo);
                for (first,count) in merge_batches(samples,layers) {
                    blocks.extend_from_slice(bytemuck::cast_slice(&[first,count,samples,storage_pixels as u32,work.start,work.end,0,0]));
                    blocks.resize(blocks.len().next_multiple_of(sampling.stride as usize),0);
                }
            }
            Some(gpu_memory::buffer_init(d,"packet visibility dispatches",&blocks,wgpu::BufferUsages::UNIFORM))
        } else {None};
        let merge = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("decoupled merge"),
            layout: &merge_pipeline.get_bind_group_layout(0),
            entries: &[
                entry(0, wgpu::BindingResource::TextureView(&batch)),
                entry(1, slots.as_entire_binding()),
                entry(2, overflow.as_entire_binding()),
                entry(3, fragments.buffer.as_entire_binding()),
                entry(4, wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: packet_merges.as_ref().unwrap_or(&sampling.merges), offset: 0, size: std::num::NonZeroU64::new(PARAMETERS) })),
                entry(5,shader_errors.context("visibility merge diagnostics")?.as_entire_binding()),
            ],
        });
        let [aw, ah] = if s.plan.effects.indirect || s.plan.effects.reflections { extent } else { [1, 1] };
        let receivers = s.transients.target(d, "decoupled AO receivers", aw, ah, 1, wgpu::TextureFormat::Rgba32Float,
            wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING).create_view(&Default::default());
        let [nw, nh] = if studio_visibility_controls { extent } else { [aw, ah] };
        let normals = s.transients.target(d, "decoupled AO normals", nw, nh, 1, wgpu::TextureFormat::Rgba32Float,
            wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING).create_view(&Default::default());
        let refraction_sampler = d.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("refraction pyramid"), mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear, mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let slot_records=if direct_keys {storage_pixels} else {storage_pixels * u64::from(VISIBILITY_SLOTS) + pool};
        let subsurface_records = s.transients.buffer(d, "subsurface records", capture_bytes, wgpu::BufferUsages::STORAGE|wgpu::BufferUsages::COPY_SRC);
        let receiver_records = s.transients.buffer(d, "receiver diffusion records",
            if s.plan.screen_refraction {capture_bytes} else {4}, wgpu::BufferUsages::STORAGE);
        // Keep each packed word in its own aligned slice. Bind fields separately
        // and split allocations at the native limit without changing record indices.
        // SlotLayout.reflection is the common record index in all fields.
        let reflection_field_bytes=record_bytes.div_ceil(u64::from(limits.min_storage_buffer_offset_alignment))*u64::from(limits.min_storage_buffer_offset_alignment);
        if spatial_incident && hemisphere {
            targets.diffuse_response=s.transients.buffer(d,"slot diffuse receivers",hemisphere_bytes,wgpu::BufferUsages::STORAGE);
        }
        // Each packed field is its own binding; pack as many fields per allocation
        // as the device allows so the complete record array can exceed one buffer.
        let reflection_fields_per_buffer=reflection_fields_per_buffer(reflection_field_bytes,limits.max_buffer_size);
        let reflection_records:Vec<_>=(0..VISIBILITY_REFLECTION_WORDS).step_by(reflection_fields_per_buffer as usize).enumerate().map(|(chunk,first)|
            s.transients.buffer(d,&format!("reflection records {chunk}"),reflection_field_bytes*u64::from((VISIBILITY_REFLECTION_WORDS-first).min(reflection_fields_per_buffer)),wgpu::BufferUsages::STORAGE)).collect();
        let guide_usage = wgpu::BufferUsages::STORAGE;
        #[cfg(test)]
        let guide_usage = guide_usage | wgpu::BufferUsages::COPY_SRC;
        let reflection_guides = s.transients.buffer(d, "reflection guides", guide_bytes, guide_usage);
        let screen = s.plan.screen_refraction;
        let refraction_receivers = s.transients.buffer(d, "refraction receivers", if screen { pixels * 16 } else { 16 }, wgpu::BufferUsages::STORAGE);
        let [rw, rh] = if screen { extent } else { [1, 1] };
        let levels = refraction_levels([rw, rh]);
        let pyramid = s.transients.texture(d, &wgpu::TextureDescriptor {
            label: Some(if screen { "refraction pyramid" } else { "unused refraction image" }),
            size: wgpu::Extent3d { width: rw, height: rh, depth_or_array_layers: 1 },
            mip_level_count: levels,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: REFRACTION_FORMAT,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let level_zero = pyramid.create_view(&wgpu::TextureViewDescriptor { mip_level_count: Some(1), ..Default::default() });
        let implicit_slots=!installed.per_sample && !s.plan.transparent && !direct_keys;
        // One table evaluation per pixel (decoupled.slang direct_evaluations):
        // no slot records, metadata or classification.
        let direct=direct_keys && shape.table_only;
        let occupancy_offset=u32::try_from(metadata_size/4)?;
        // Every dense/overflow slot can emit a centroid evaluation; per-sample
        // materials can evaluate each of the view's samples, plus a transparent
        // layer's. Their evaluations scale with pixels x samples, so the view
        // classifies, evaluates and composes in bands of rows that fit the band
        // budget; the bands reuse one evaluation store. Replay reserves the
        // reported demand (the frame's, estimated from its largest band's) and
        // adds bands until every band fits.
        let work_stride=u64::from(work_stride);
        let header=u64::from(vork_slang::registry::CAMERA_INDIRECT_HEADER_WORDS);
        let work_limit=if work_stride>0 {
            limits.max_storage_buffer_binding_size.min(limits.max_buffer_size).saturating_sub(header*4)/(work_stride*4)
        } else {u64::MAX};
        let limit=evaluation_limit(&limits,installed.materials,installed.evaluation_words).min(work_limit);
        let memory=r.planning_memory(r.device_memory);
        #[cfg(test)]
        let memory=r.evaluation_memory.unwrap_or(memory);
        let budget=evaluation_budget(&limits,memory,installed.evaluation_words,shape.composition_bytes()).min(limit).max(1);
        // The installation's demand may come from another view; this view's own
        // slots bound it (each evaluates at most every sample it covers).
        let demand=s.reservations.shading_evaluations;
        // The estimate includes headroom for rows holding more than an even share.
        let content=if implicit_slots {slot_records} else if installed.per_sample {
            per_sample_evaluation_estimate(pixels, samples, s.plan.transparent)
        } else {0};
        #[cfg(test)]
        let content=r.evaluation_estimate.unwrap_or(content);
        // Every classified route retains compact band-local results, including
        // opaque centroid slots. Containment can refine these same bands.
        let (_,band_rows)=if !direct_keys {shading_bands(content.max(demand.min(slot_records*u64::from(samples))),budget,h)} else {(1,h)};
        let (bands,band_rows)=if packets {(packet_count,packet_rows)} else {occupancy_bands(&limits,memory,metadata_size,occupancy_row,h,band_rows)?};
        // A full band's pixels and slots (the whole pool may fall in one band),
        // and its share of whole-frame counts; the last band may be shorter.
        // Reflection gathering runs over the whole visibility view unless it
        // is packetized. Only incident reconstruction reads band-local donors.
        let packet_halo=if packets {packet_halo} else if bands>1 && spatial_incident {incident_halo} else {0};
        let band_rows=if !packets && packet_halo>0 {
            (band_rows.saturating_sub(2*packet_halo)/TILE).max(1)*TILE
        } else {band_rows};
        let bands=h.div_ceil(band_rows);
        let max_work_rows=if packets {storage_rows} else {(band_rows+2*packet_halo).min(h)};
        let band_pixels=u64::from(w)*u64::from(max_work_rows);
        let band_slots=band_pixels*u64::from(VISIBILITY_SLOTS)+pool;
        let in_band=|records:u64|(records*u64::from(max_work_rows)).div_ceil(u64::from(h));
        // Direct views evaluate one record per pixel; classification never overflows them.
        let evaluation_capacity=u32::try_from(if direct_keys {pixels} else if implicit_slots {
            // The index pass appends only occupied centroid slots. Its bin can
            // hold every slot, but result pages need only the compact outputs.
            // Prefix records an exact shortage before shading, and frame retry
            // retains that demand for subsequent views.
            let ceiling = band_slots.min(slot_records).min(limit);
            let required = in_band(demand).min(ceiling);
            let estimate = band_pixels + band_pixels.div_ceil(EVALUATION_ESTIMATE_HEADROOM);
            evaluation_capacity(0, estimate, required, budget).min(ceiling)
        } else if packets {storage_pixels*u64::from(samples)} else {
            // The demand is an estimate, possibly another view's: a band reserves at
            // most what its slots and one band's addressing allow; a band that truly
            // needs more stops redo.
            evaluation_capacity(band_slots.min(slot_records).min(budget),in_band(content),in_band(demand).min(band_slots*u64::from(samples)).min(limit),budget)
        }).context("camera evaluation addressing")?;
        let page_capacity=evaluation_page_capacity(&limits,installed.evaluation_words);
        ensure!(evaluation_capacity.div_ceil(page_capacity)<=EVALUATION_PAGES, "camera evaluation pages exceed the available storage at this resolution");
        // Each occupied slot appends at most one ID; evaluation reservations do not
        // enlarge this list. Per-sample bins retain their evaluation capacity.
        let bin_bytes=u64::from(installed.materials) * CAMERA_BIN_BYTES+if direct {0} else if implicit_slots {slot_records*4} else {u64::from(evaluation_capacity)*16};
        crate::gpu_memory::storage_binding(&limits,"camera material bins",bin_bytes, "reduce resolution or request fewer samples")?;
        let evaluation_bins=s.transients.buffer(d,"camera material bins",bin_bytes,wgpu::BufferUsages::STORAGE|wgpu::BufferUsages::COPY_DST|wgpu::BufferUsages::COPY_SRC);
        let evaluation_budget = if retain_budget { installed.evaluation_budget.clone() } else {
            std::array::from_fn(|_| (0..installed.materials).map(|_| Default::default()).collect())
        };
        let ray_refraction = s.plan.transparent && installed.composition_flags & 16 != 0;
        let expected_groups = evaluation_groups_estimate(
            evaluation_capacity.div_ceil(CAMERA_BIN_GROUP_WIDTH), w.div_ceil(TILE)*max_work_rows.div_ceil(TILE),
            samples, ray_refraction,
        );
        // Allocate the tiny bin-header readback buffer for every classified view
        // so live bin counts remain available if a later frame learns a material
        // needs splitting or live pacing without rebuilding the view.
        let evaluation_counts = (!direct).then(|| gpu_memory::buffer(d, &wgpu::BufferDescriptor {
            label: Some("camera live material counts"), size: u64::from(installed.materials) * CAMERA_BIN_BYTES,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        }));
        let evaluation_args=(!direct && r.adapter_info.backend!=wgpu::Backend::Metal).then(||s.transients.buffer(d,"camera material dispatches",u64::from(installed.materials) * CAMERA_BIN_BYTES,wgpu::BufferUsages::INDIRECT|wgpu::BufferUsages::COPY_DST));
        // The allocator holds this view's capacities: its own buffer, never a
        // transient another view of the same size would share.
        let work_words=header+u64::from(evaluation_capacity)*work_stride;
        crate::gpu_memory::storage_binding(&limits,"camera indirect work",work_words*4, "reduce resolution or request fewer samples")?;
        // Only the header is initial state. Each active work record is written
        // by StoredEvaluation before indirect_material reads it.
        let evaluation_allocator=gpu_memory::buffer(d,&wgpu::BufferDescriptor {
            label:Some("camera evaluation allocator"),size:work_words*4,
            usage:wgpu::BufferUsages::STORAGE|wgpu::BufferUsages::COPY_DST|wgpu::BufferUsages::COPY_SRC,mapped_at_creation:false,
        });
        let mut initial=[0u32;vork_slang::registry::CAMERA_INDIRECT_HEADER_WORDS as usize];initial[vork_slang::registry::CAMERA_EVALUATION_CAPACITY as usize]=evaluation_capacity;
        r.queue.write_buffer(&evaluation_allocator,0,bytemuck::cast_slice(&initial));
        // Table views normally queue a sparse subset of camera receivers. Start
        // from one request per pixel plus the existing estimate headroom. This
        // is a reservation, not a cap: excess demand replays through the same
        // camera evaluation reservation. This estimate covers centroid records
        // only. Single-sample records grow from the other end of the same work
        // buffer and retain its full capacity with fewer, equally bounded launches.
        let centroid_capacity=if shape.table_only && r.adapter_info.backend!=wgpu::Backend::Metal {
            let block=u64::from(vork_slang::registry::CAMERA_INDIRECT_BLOCK);
            ((band_pixels+band_pixels/EVALUATION_ESTIMATE_HEADROOM).max(block).max(in_band(demand).next_power_of_two()).div_ceil(block)*block).min(u64::from(evaluation_capacity)) as u32
        } else {evaluation_capacity};
        // One sampled record traces one connection per word, versus up to 32
        // for a centroid. Late authored hooks also run once per record: those
        // scenes retain the original mixed queue and its invocation bound.
        let split=installed.composition_flags&vork_slang::registry::CAMERA_PROBE_LIT==0;
        let sampled_capacity=if !split {0} else if installed.per_sample || samples==1 {evaluation_capacity} else {centroid_capacity};
        let sampled_block=vork_slang::registry::CAMERA_INDIRECT_SAMPLE_BLOCK;
        let indirect_dispatch=if camera_probe_work && r.adapter_info.backend!=wgpu::Backend::Metal {
            let centroids=centroid_capacity.div_ceil(vork_slang::registry::CAMERA_INDIRECT_BLOCK);
            let blocks=centroids+sampled_capacity.div_ceil(sampled_block);
            let arguments=s.transients.buffer(d,"camera indirect arguments",u64::from(blocks)*12,wgpu::BufferUsages::STORAGE|wgpu::BufferUsages::INDIRECT);
            let pipeline=indirect_arguments_pipeline(r).clone();
            let params=gpu_memory::buffer_init(d,"camera indirect launch capacity",bytemuck::cast_slice(&[centroid_capacity,sampled_capacity,centroids,sampled_block]),wgpu::BufferUsages::UNIFORM);
            let bind=d.create_bind_group(&wgpu::BindGroupDescriptor {label:Some("camera indirect arguments"),layout:&pipeline.get_bind_group_layout(0),entries:&[
                entry(0,wgpu::BindingResource::Buffer(wgpu::BufferBinding {buffer:&evaluation_allocator,offset:0,size:std::num::NonZeroU64::new(header*4)})),
                entry(1,arguments.as_entire_binding()),entry(2,params.as_entire_binding()),
                entry(3,shader_errors.context("deferred camera work requires capacity diagnostics")?.as_entire_binding()),
            ]});
            Some((pipeline,bind,arguments,blocks))
        } else {None};
        // At most four words per retained evaluation each: within the bin list's
        // per-evaluation binding bound (evaluation_limit). Only transparent views compose layers.
        let composition=|label,words:u64,enabled| s.transients.buffer(d,label,
            if enabled {u64::from(evaluation_capacity)*words*4} else {16},wgpu::BufferUsages::STORAGE);
        let composition_order=composition("camera composition order",COMPOSITION_ORDER_WORDS,shape.transparent);
        let prefix=if shape.composition_weights() {u64::from(evaluation_capacity)*COMPOSITION_WEIGHT_WORDS*4} else {16};
        targets.coverage=if s.plan.effects.outputs.is_some_and(|d|d.coverage) && view_graph.uses("raster coverage") {
            super::coverage::Coverage::new(s,r,settings,[w,h],prefix)?
        } else {None};
        let composition_weights=targets.coverage.as_ref().map_or_else(
            || composition("camera composition weights",COMPOSITION_WEIGHT_WORDS,shape.composition_weights()),
            |coverage|coverage.buffer.clone());
        let evaluation_pages:Vec<_>=(0..evaluation_capacity.div_ceil(page_capacity).max(1)).map(|page| {
            let count=evaluation_capacity.saturating_sub(page*page_capacity).min(page_capacity).max(1);
            s.transients.buffer(d,&format!("camera evaluations {page}"),u64::from(count)*u64::from(installed.evaluation_words)*16,wgpu::BufferUsages::STORAGE)
        }).collect();

        // Reuse this band's per-camera-ray containment across every slot and lobe.
        let occupancy_bytes=occupancy_row*u64::from(max_work_rows);
        gpu_memory::storage_binding(&limits,"camera evaluation metadata and dielectric occupancy",metadata_size+occupancy_bytes, "reduce resolution or request fewer samples")?;
        let evaluation_metadata=s.transients.buffer(d,"camera evaluation metadata",metadata_size+occupancy_bytes,wgpu::BufferUsages::STORAGE);

        let config_size=std::mem::size_of::<CameraConfig>();
        let config_stride=(config_size as u32).next_multiple_of(d.limits().min_uniform_buffer_offset_alignment);
        // One block per band and material: (band * materials + material) * stride.
        let transport_parts=if installed.composition_flags&16!=0 && s.plan.transparent {
            transport_parts(samples,r.adapter_info.backend)
        } else {1u32};
        let evaluation_groups=if direct {w.div_ceil(TILE)*h.div_ceil(TILE)} else {evaluation_capacity.div_ceil(CAMERA_BIN_GROUP_WIDTH)};
        let compose_groups = w.div_ceil(TILE)*max_work_rows.div_ceil(TILE);
        let config_bytes=u32::try_from(u64::from(transport_parts)*u64::from(bands)*u64::from(installed.materials)*u64::from(config_stride))?;
        let max_config_bytes=limits.max_buffer_size.min(u64::from(u32::MAX));
        ensure!(u64::from(config_bytes) <= max_config_bytes, "camera dispatch parameters exceed the device buffer limit");
        let stripes_by_size=1 << (max_config_bytes/u64::from(config_bytes)).ilog2();
        let max_camera_stripes = evaluation_groups.max(compose_groups)
            .max(1).next_power_of_two().min(stripes_by_size);
        // Only opaque draw slots publish a screen transmission receiver.
        let empty_receivers = s.render.settings.integrator.raster()
            .is_some_and(|r| r.refraction == vork_scene::Refraction::Screen)
            && s.plan.draws.iter().all(|draw| draw.transparent);
        let refraction_flags = u32::from(empty_receivers) * vork_slang::registry::CAMERA_EMPTY_REFRACTION_RECEIVERS;
        let mut configs=vec![0u8;config_bytes as usize];
        let mut composite_configs=if screen {vec![0u8;configs.len()]} else {Vec::new()};
        for (band,material) in (0..bands).flat_map(|band|(0..installed.materials).map(move |material|(band,material))) {
            let core=band_range(h,band_rows,band);
            let work=with_packet_halo(core.clone(),h,packet_halo);
            let mut config=CameraConfig {
                boundaries:s.rays.as_ref().map_or([0;4],|r|[r.boundaries,r.occupancy_solids,r.object_boundaries,occupancy_offset]),
                materials:installed.materials, material, samples, direct:u32::from(direct_keys),
                diffusion:u32::from(s.plan.effects.subsurface), aovs:s.render.aovs.len() as u32,
                capacity:page_capacity, words:installed.evaluation_words,
                ray_shadows:u32::from(s.pipelines.ray_shadows), lit:u32::from(!screen), screen:u32::from(screen),
                flags:installed.composition_flags | refraction_flags | (u32::from(spatial_incident)*vork_slang::registry::CAMERA_SPATIAL_INCIDENT) | (u32::from(spatial_incident && hemisphere)*vork_slang::registry::CAMERA_SLOT_HEMISPHERE), transparent:u32::from(s.plan.transparent),
                transmittance_offset:u32::try_from(slot_records*metadata_words(samples))?,
                fibre_light_count:if s.fibre.is_some() {s.light_plan.nodes.len() as u32} else {0},
                band:work.start,
                receiver_record_offset:0,
                seed:s.render.settings.seed,
                transport_parts, transport_part:0, packet_pixels:if packets {storage_pixels as u32} else {0}, packet_first_pixel:if packets {u32::try_from(u64::from(work.start)*u64::from(w))?} else {0}, evaluation_first:0, evaluation_group_stride:1,
                spatial_lights, indirect_words, band_end:work.end, local_lights,
                packet_core_rows:[core.start,core.end,targets.coverage.as_ref().map_or(0,|c|c.header),0],
                transfer_layout: installed.prepared_layouts.get(&material).copied().map_or(
                    [1, (crate::programs::abi().closure_vec4s() + 1) as u32, 0, 1],
                    |mut l| {
                        l[3] = l[3].min(evaluation_capacity.max(1));
                        l
                    },
                ),

            };
            for part in 0..transport_parts {
                config.transport_part=part;
                let at=((part*bands+band)*installed.materials+material) as usize*config_stride as usize;
                config.lit=u32::from(!screen);
                configs[at..at+config_size].copy_from_slice(bytemuck::bytes_of(&config));
                if screen {
                    config.lit=1;
                    composite_configs[at..at+config_size].copy_from_slice(bytemuck::bytes_of(&config));
                }
            }
        }
        // Work records reuse the evaluation reservation. Each dispatch covers at
        // most one block's connections and one 32-bit coverage word, independently
        // of the complete camera budget. No receiver restarts that budget.
        // Grouped by word: one native pass per word, not per dispatch block.
        let mut indirect_offsets=vec![Vec::new();bands as usize];
        if camera_probe_work {
            for band in 0..bands {
                let first=(band*installed.materials) as usize*config_stride as usize;
                let template:CameraConfig=bytemuck::pod_read_unaligned(&configs[first..first+config_size]);
                let ray_batch=32;
                for word in 0..samples.div_ceil(ray_batch) {
                    let mut blocks=Vec::new();
                    for (sampled,capacity,size) in [(false,centroid_capacity,vork_slang::registry::CAMERA_INDIRECT_BLOCK),(true,sampled_capacity,sampled_block)] {
                        for offset in (0..capacity).step_by(size as usize) {
                            let mut block=template;block.material=word;block.receiver_record_offset=offset;
                            if sampled {block.flags|=vork_slang::registry::CAMERA_INDIRECT_SAMPLED;}
                            blocks.push(IndirectBlock {offset:configs.len() as u32,
                                groups:size.min(capacity-offset).div_ceil(vork_slang::registry::CAMERA_INDIRECT_GROUP)});
                            let append=|bytes:&mut Vec<u8>| {bytes.extend_from_slice(bytemuck::bytes_of(&block));bytes.resize(bytes.len().next_multiple_of(config_stride as usize),0);};
                            append(&mut configs);
                            if screen {block.lit=1;composite_configs.extend_from_slice(bytemuck::bytes_of(&block));composite_configs.resize(composite_configs.len().next_multiple_of(config_stride as usize),0);}
                        }
                    }
                    indirect_offsets[band as usize].push(blocks);
                }
            }
        }
        let page_bindings:Vec<_>=evaluation_pages.iter().map(|buffer|wgpu::BufferBinding {buffer,offset:0,size:None}).collect();
        let geometry=crate::rt::resolve_hit_buffers(&installed.buffers,deforms);
        let geometry_bindings=crate::rt::hit_bindings(&geometry);
        // Keep scene image data in the existing argument table: a scalar
        // binding would consume Metal's last slot reserved for buffer sizes.
        let environment_images=s.environment.primary.as_ref().and_then(|p|p.image_data.as_ref()).unwrap_or(&installed.draw_table);
        let read_words=[&slots,&installed.draw_table,&installed.object_draws,environment_images].map(|buffer|wgpu::BufferBinding {buffer,offset:0,size:None});
        let write_words=[&reflection_guides,&subsurface_records,&evaluation_metadata,&evaluation_bins,&evaluation_allocator,&composition_order,&composition_weights,&receiver_records].map(|buffer|wgpu::BufferBinding {buffer,offset:0,size:None});
        let reflection_fields=crate::passes::reflections::record_fields(&reflection_records,reflection_field_bytes,reflection_fields_per_buffer);
        let transfer_bytes = if installed.prepared_layouts.is_empty() {
            16
        } else {
            let max_vec4s = installed.prepared_layouts.values()
                .map(|l| {
                    let planes = u64::from(l[0]) * u64::from(l[1]) + u64::from(l[2] & 0xffff);
                    let stride = u64::from(l[3].min(evaluation_capacity.max(1)));
                    planes.saturating_mul(stride)
                })
                .max()
                .unwrap_or(1);
            max_vec4s.min(u64::from(crate::camera_native::TRANSFER_CAPACITY_VEC4S)).max(1) * 16
        };
        let surface_transfer = s.transients.buffer(d, "camera surface transfer", transfer_bytes, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST);
        let write_vectors=[&targets.aov_values,&refraction_receivers,&surface_transfer].map(|buffer|wgpu::BufferBinding {buffer,offset:0,size:None});
        let hits=d.create_bind_group(&wgpu::BindGroupDescriptor {label:Some("camera geometry and evaluations"),layout:&camera_geometry_layout(d),entries:&[
            entry(0,wgpu::BindingResource::BufferArray(&geometry_bindings)),entry(1,wgpu::BindingResource::BufferArray(&page_bindings)),
            entry(2,wgpu::BindingResource::BufferArray(&read_words)),entry(3,wgpu::BindingResource::BufferArray(&write_words)),entry(4,wgpu::BindingResource::BufferArray(&write_vectors)),entry(5,wgpu::BindingResource::BufferArray(&reflection_fields))]});
        let whole=pyramid.create_view(&Default::default());
        let unused=s.transients.target(d,"unused camera refraction binding",1,1,1,REFRACTION_FORMAT,wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING).create_view(&Default::default());
        let shared = [
                entry(12, targets.nonfinite.as_entire_binding()),
                entry(13,emitter_weights.unwrap_or(&installed.draw_table).as_entire_binding()),
                entry(0, wgpu::BindingResource::TextureView(&targets.resolved)),
                entry(1, wgpu::BindingResource::TextureView(&s.environment.source)),
                entry(2, wgpu::BindingResource::Sampler(&s.environment.image_sampler)),
                entry(AMBIENT_BINDING, wgpu::BindingResource::TextureView(&targets.post_ambient)),
                entry(3, wgpu::BindingResource::TextureView(&receivers)),
                entry(4, wgpu::BindingResource::TextureView(&normals)),
                entry(5, targets.diffuse_response.as_entire_binding()),
                entry(6, sampling.passes.as_entire_binding()),

                entry(8, wgpu::BindingResource::Sampler(&refraction_sampler)),
                entry(9, wgpu::BindingResource::TextureView(&batch)),
        ];
        let composition_layout = shade_pipeline.current(true).get_bind_group_layout(4);
        let evaluation_layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("camera evaluation"),
            entries: &camera_entries(false),
        });
        let configs = DispatchConfigs::new(d, "camera dispatch data", evaluation_layout.clone(), composition_layout.clone(),
            [&shared[..], &[entry(7,wgpu::BindingResource::TextureView(&unused)),entry(11,wgpu::BindingResource::TextureView(&level_zero))]].concat(),
            configs, config_bytes as usize, config_stride, max_camera_stripes);
        let refraction = screen.then(|| {
            let downsample = crate::materials::mip_resources(r).0[2].clone();
            let mips = crate::materials::MipChain::new(d, &pyramid, None, &downsample, &refraction_sampler);
            let configs = DispatchConfigs::new(d, "camera composite dispatch data", evaluation_layout, composition_layout,
                [&shared[..], &[entry(7,wgpu::BindingResource::TextureView(&whole)),entry(11,wgpu::BindingResource::TextureView(&unused))]].concat(),
                composite_configs, config_bytes as usize, config_stride, max_camera_stripes);
            Refraction { mips, configs }
        });
        Ok(Self {
            coverage:targets.coverage.clone(),
            studio_visibility_controls,
            lighting_resolved:spatial_incident || emission_only,spatial_lighting:spatial_incident,packets,packet_reflections:Default::default(),
            capacity_feedback: shader_errors.context("camera capacity diagnostics")?.clone(),
            evaluation, evaluation_bins, evaluation_counts, evaluation_args, surface_transfer, evaluation_allocator, indirect_dispatch, indirect_offsets, material_count:installed.materials, config_stride, transport_parts, bands, band_rows, packet_halo,
            packet_storage_pixels:if packets {u32::try_from(storage_pixels)?} else {0},
            evaluation_groups,expected_evaluation_groups: expected_groups,
            max_band_compose_groups: w.div_ceil(TILE) * max_work_rows.div_ceil(TILE),
            is_metal: r.adapter_info.backend == wgpu::Backend::Metal,
            ray_refraction,max_camera_stripes,
            evaluation_budget,
            compose_budget: if retain_budget { installed.compose_budget.clone() } else { Default::default() },
            subsurface_records, refraction_source: (screen && s.plan.effects.subsurface).then(||(level_zero.clone(),receiver_records)), direct_keys, receivers, normals, stride: sampling.stride, keys, depth, slots, reflection_records, reflection_field_bytes, reflection_fields_per_buffer, reflection_guides, listed, overflow, fragments, passes, transparent_passes, merge_pipeline, shade_pipeline, merge,
            shade: [global, material, shadow, hits],
            configs,
            refraction,
            extent,
        })
    }
}

/// Each batch's visibility passes into its key layers, then its merge into the slots.
pub(crate) fn visibility(encoder: &mut wgpu::CommandEncoder, f: &crate::view::ViewState, r: &Renderer, segments: &mut crate::command_finish::Segments) -> Result<()> {
    let v = f.decoupled.as_ref().context("decoupled view resources")?;
    if v.packets {return Ok(());}
    visibility_packet(encoder,f,r,segments,0)
}
fn visibility_packet(encoder:&mut wgpu::CommandEncoder,f:&crate::view::ViewState,r:&Renderer,segments:&mut crate::command_finish::Segments,packet:u32)->Result<()> {
    let v=f.decoupled.as_ref().context("packet visibility resources")?;
    let work=if v.packets {v.work_rows(packet)} else {0..v.extent[1]};

    if !v.direct_keys {
        encoder.clear_buffer(&v.slots, 0, Some(v.listed));
        encoder.copy_buffer_to_buffer(&v.overflow, 8, &v.slots, v.listed, 4);
        // The pool restarts each exposure; the frame's demand at its first.
        encoder.clear_buffer(&v.overflow, 0, Some(if f.sample_index == 0 { 8 } else { 4 }));
    }
    // Metal's fragment stage may not run for empty or fully culled visibility.
    // Use a marker to start the span, then end on the merge that consumes the
    // visibility keys when present. Packet visibility belongs to shade.
    let metal_timing = !v.packets && r.adapter_info.backend == wgpu::Backend::Metal;
    if metal_timing { timing::boundary(r, encoder, &f.queries, timing::query("visibility")); }
    if f.sample_index == 0 && packet == 0 {
        encoder.clear_buffer(&v.fragments.buffer, FRAGMENT_COUNTS_OFFSET, Some(FRAGMENT_NODES as u64 * 4));
    }
    for (index, region) in v.fragments.regions.iter().enumerate() {
        if let Some(headers) = &v.fragments.origins {
            encoder.copy_buffer_to_buffer(
                headers,
                index as u64 * FRAGMENT_METADATA_BYTES,
                &v.fragments.buffer,
                FRAGMENT_METADATA_OFFSET,
                FRAGMENT_METADATA_BYTES,
            );
        }
        let [left, top] = region.origin;
        let [rw, rh] = region.extent;
        // Retained keys cover the entire region on packet zero. Other
        // visibility passes only need the intersection with this packet.
        let start = top.max(work.start);
        let rows = (top + rh).min(work.end).saturating_sub(start);
        let retained = v.packets && v.passes.len() as u32 <= MERGE_BATCH;
        if rows == 0 && !(retained && packet == 0) { continue; }
        let bounds = if retained { [left, top, rw, rh] } else { [left, start, rw, rows] };
        visibility_region(encoder, f, r, segments, v, packet, bounds, region, rows,
            index == 0, index + 1 == v.fragments.regions.len(), metal_timing);
    }
    if metal_timing && v.direct_keys { timing::boundary(r, encoder, &f.queries, timing::query("visibility") + 1); }
    Ok(())
}

/// LoadOp::Clear covers the entire attachment, independent of the scissor.
fn fragment_clear(r: &Renderer) -> &wgpu::RenderPipeline {
    r.pipelines.fragment_clear.get_or_init(|| {
        let module = crate::timing::shader_module(&r.device, wgpu::ShaderModuleDescriptor {
            label: Some("clear visibility region"),
            source: wgpu::ShaderSource::Wgsl(r#"
                @vertex fn vs(@builtin(vertex_index) i:u32) -> @builtin(position) vec4f {
                    let corners = array<vec2f,3>(vec2f(-1,-1),vec2f(3,-1),vec2f(-1,3));
                    return vec4f(corners[i],1,1);
                }
                @fragment fn fs() -> @location(0) vec2u { return vec2u(0); }
            "#.into()),
        });
        r.compiler.render_cached(&wgpu::RenderPipelineDescriptor {
            label: Some("clear visibility region"), layout: None,
            vertex: wgpu::VertexState { module:&module, entry_point:Some("vs"), buffers:&[], compilation_options:Default::default() },
            fragment: Some(wgpu::FragmentState { module:&module, entry_point:Some("fs"), targets:&[Some(KEY_FORMAT.into())], compilation_options:Default::default() }),
            depth_stencil: Some(wgpu::DepthStencilState { format:wgpu::TextureFormat::Depth32Float,
                depth_write_enabled:Some(true), depth_compare:Some(wgpu::CompareFunction::Always),
                stencil:Default::default(), bias:Default::default() }),
            primitive:Default::default(), multisample:Default::default(), multiview_mask:None, cache:None,
        })
    })
}

fn visibility_region(
    encoder: &mut wgpu::CommandEncoder, f: &crate::view::ViewState, r: &Renderer,
    segments: &mut crate::command_finish::Segments, v: &View, packet: u32,
    [left, top, width, rows]: [u32; 4], region: &FragmentRegion, merge_rows: u32, first_region: bool, last_region: bool, metal_timing: bool,
) {
    let passes = v.passes.len() as u32;
    // In a one-batch packet view every opaque sample has its own texture layer.
    // Rasterize the complete image once, then merge each packet from those keys.
    let retained_keys = v.packets && passes <= MERGE_BATCH;
    let scissored = (v.packets && !retained_keys) || v.fragments.origins.is_some();
    let depth = if f.uses_studio_visibility_controls() { &f.depth } else { &v.depth };
    for (index, (first, count)) in merge_batches(passes, v.keys.len() as u32).enumerate() {
        // Reset the allocator and list heads for the batch. Keep the largest
        // overflow of all regions and exposures until the frame is collected.
        let reset_demand = f.sample_index == 0 && first_region && index == 0;
        encoder.clear_buffer(&v.fragments.buffer, 0, Some(if reset_demand { 8 } else { 4 }));
        let heads = region.heads();
        if heads < v.fragments.list_bytes {
            encoder.clear_buffer(&v.fragments.buffer, heads, Some(v.fragments.list_bytes - heads));
        }
        let render_layers = if retained_keys && packet != 0 { 0 } else { count };
        for layer in 0..render_layers {
            let sample = first + layer;
            // The batch clear already reset the first layer's depth plane.
            if layer != 0 && v.fragments.replay.is_some() {
                let bytes = 4 * u64::from(region.extent[0]) * u64::from(region.extent[1]);
                encoder.clear_buffer(&v.fragments.buffer, v.fragments.list_bytes - bytes, Some(bytes));
            }
            let clear_region = v.fragments.origins.is_some();
            let mut color = color_attachment(&v.keys[layer as usize], wgpu::Color::TRANSPARENT);
            if clear_region { color.ops.load = wgpu::LoadOp::Load; }
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("decoupled visibility"),
                color_attachments: &[Some(color)],
                depth_stencil_attachment: Some(depth_attachment(depth, false, !clear_region)),
                timestamp_writes: (!v.packets && !metal_timing && first_region && sample == 0).then(|| wgpu::RenderPassTimestampWrites {
                    query_set: &f.queries,
                    beginning_of_pass_write_index: Some(timing::query("visibility")),
                    end_of_pass_write_index: (v.direct_keys && v.fragments.replay.is_none()).then(|| timing::query("visibility")+1),
                }),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if scissored {pass.set_scissor_rect(left, top, width, rows);}
            if clear_region { pass.set_pipeline(fragment_clear(r)); pass.draw(0..3,0..1); }
            pass.execute_bundles(std::iter::once(&v.passes[sample as usize]));
            if !v.fragments.explicit_depth {
                if let Some(bundle)=v.transparent_passes.get(sample as usize) {pass.execute_bundles(std::iter::once(bundle));}
            }
            drop(pass);
            if let Some(replay) = &v.fragments.replay {
                encoder.copy_buffer_to_buffer(&replay.enable, 0, &v.fragments.buffer, FRAGMENT_HEADER - 4, 4);
                let mut color = color_attachment(&v.keys[layer as usize], wgpu::Color::TRANSPARENT);
                color.ops.load = wgpu::LoadOp::Load;
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("opaque placement order"),
                    color_attachments: &[Some(color)],
                    depth_stencil_attachment: Some(depth_attachment(&replay.depth, false, true)),
                    timestamp_writes: (!v.packets && !metal_timing && last_region && sample == 0 && v.direct_keys)
                        .then(|| wgpu::RenderPassTimestampWrites {
                            query_set: &f.queries, beginning_of_pass_write_index: None,
                            end_of_pass_write_index: Some(timing::query("visibility")+1),
                        }),
                    occlusion_query_set: None, multiview_mask: None,
                });
                if scissored { pass.set_scissor_rect(left, top, width, rows); }
                pass.execute_bundles(std::iter::once(&v.passes[sample as usize]));
                drop(pass);
                encoder.clear_buffer(&v.fragments.buffer, FRAGMENT_HEADER - 4, Some(4));
            }
            if let Some(bundle)=v.transparent_passes.get(sample as usize).filter(|_|v.fragments.explicit_depth) {
                let mut pass=encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label:Some("transparent visibility"),
                    color_attachments:&[Some(wgpu::RenderPassColorAttachment {view:&v.keys[layer as usize],resolve_target:None,depth_slice:None,ops:wgpu::Operations {load:wgpu::LoadOp::Load,store:wgpu::StoreOp::Store}})],
                    depth_stencil_attachment:Some(depth_attachment(&v.depth,false,false)),
                    timestamp_writes:None,occlusion_query_set:None,multiview_mask:None,
                });
                if scissored {pass.set_scissor_rect(left, top, width, rows);}
                pass.execute_bundles(std::iter::once(bundle));
            }
        }
        if v.direct_keys || merge_rows == 0 {continue;}
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("decoupled merge"),
            timestamp_writes: (!v.packets && last_region && first + count == passes).then(|| wgpu::ComputePassTimestampWrites {
                query_set: &f.queries,
                beginning_of_pass_write_index: None,
                end_of_pass_write_index: Some(timing::query("visibility") + 1),
            }),
        });
        pass.set_pipeline(&v.merge_pipeline);
        pass.set_bind_group(0, &v.merge, &[(packet*v.passes.len().div_ceil(v.keys.len()) as u32+index as u32)*v.stride]);
        pass.dispatch_workgroups(width.div_ceil(TILE), merge_rows.div_ceil(TILE), 1);
        drop(pass);
        if passes > MERGE_BATCH {
            crate::command_finish::submission_boundary(r, encoder, segments);
        }
    }

}

#[cfg(test)]
pub(crate) fn indirect_work_counts(v:&View,r:&Renderer)->Result<[u32;2]> {
    diagnostic!("camera indirect reservation: bytes={} recorded_blocks={}",v.evaluation_allocator.size(),v.indirect_offsets.iter().flatten().map(Vec::len).sum::<usize>());
    use vork_slang::registry::{CAMERA_CENTROID_COUNT, CAMERA_COVERED_SAMPLES, CAMERA_SAMPLED_COUNT};
    let first=CAMERA_CENTROID_COUNT;
    let bytes=4*u64::from(CAMERA_SAMPLED_COUNT-first+1);
    let read=r.device.create_buffer(&wgpu::BufferDescriptor {label:Some("indirect work counts"),size:bytes,usage:wgpu::BufferUsages::COPY_DST|wgpu::BufferUsages::MAP_READ,mapped_at_creation:false});
    let mut encoder=r.device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(&v.evaluation_allocator,4*u64::from(first),&read,0,bytes);r.queue.submit([encoder.finish()]);
    let (tx,rx)=std::sync::mpsc::channel();read.map_async(wgpu::MapMode::Read,..,move|v|{let _=tx.send(v);});
    r.device.poll(wgpu::PollType::Wait {submission_index:None,timeout:None})?;rx.recv()??;
    let mapped=read.get_mapped_range(..);let counts: &[u32]=bytemuck::cast_slice(&mapped);
    Ok([counts[0]+counts[(CAMERA_SAMPLED_COUNT-first) as usize],counts[(CAMERA_COVERED_SAMPLES-first) as usize]])
}

pub(crate) fn classified(v:&View)->bool {!v.direct_keys || !table_only(v.material_count)}
#[cfg(test)]
pub(crate) static TEST_TRANSPORT_PARTS:std::sync::atomic::AtomicU32=std::sync::atomic::AtomicU32::new(0);
/// Dispatches that share a glass slot's covered samples. One invocation tracing
/// all of them, each with its own unbounded interface chain, outlasts Metal's
/// execution window and aborts intermittently, at any resolution. Each part
/// reruns the slot's surface and adds its samples' transport to the stored record.
/// Other backends keep one dispatch: their watchdogs do not need this.
fn transport_parts(samples:u32,backend:wgpu::Backend)->u32 {
    #[cfg(test)]
    {let parts=TEST_TRANSPORT_PARTS.load(std::sync::atomic::Ordering::Relaxed);if parts!=0 {return parts;}}
    if backend!=wgpu::Backend::Metal {return 1;}
    samples.div_ceil(8).max(4).min(samples)
}
/// One band's dispatch block offset and its pixel extent in tiles.
fn band(v:&View,band:u32)->(u32,u32) {
    let offset=band*v.material_count*v.config_stride;
    let work=v.work_rows(band);
    (offset,(work.end-work.start).div_ceil(TILE))
}
const SHADE_SPAN: &str = "shade";

/// Timestamps of a span: its start and its end where flagged. One band times
/// classification, evaluation and composition apart; several bands interleave
/// them, so they time the whole banded shade as "shade" (graph.rs spans).
fn span<'a>(queries:Option<&'a wgpu::QuerySet>,name:&'static str,first:bool,last:bool)->Option<wgpu::ComputePassTimestampWrites<'a>> {
    queries.filter(|_|first || last).map(|q|wgpu::ComputePassTimestampWrites {query_set:q,
        beginning_of_pass_write_index:first.then(||timing::query(name)),end_of_pass_write_index:last.then(||timing::query(name)+1)})
}

/// The view's camera groups, with `own` (the shade's or the refraction
/// composite's group 4) at one dispatch block.
fn bind_camera(pass:&mut wgpu::ComputePass,v:&View,own:&wgpu::BindGroup,block:u32) {
    for (i,b) in v.shade.iter().enumerate() {pass.set_bind_group(i as u32,b,&[]);}
    pass.set_bind_group(4,own,&[block]);
}
/// Count every band's evaluations before shading any of them. A late band's
/// shortage otherwise discards expensive transport already run in earlier bands.
/// One-band views already classify their entire working set before evaluation.
fn preflight_evaluations(encoder:&mut wgpu::CommandEncoder,v:&View,own:&wgpu::BindGroup,queries:Option<&wgpu::QuerySet>) {
    let Some(classification)=v.evaluation.classification.as_ref().filter(|p|classified(v) && v.bands>1 && p.len()>1) else {return;};
    for index in 0..v.bands {
        let (base,tile_rows)=band(v,index);
        encoder.clear_buffer(&v.evaluation_bins,0,Some(u64::from(v.material_count) * CAMERA_BIN_BYTES));
        for (stage,pipeline) in classification.iter().take(2).enumerate() {
            let mut pass=encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {label:Some("camera evaluation capacity preflight"),
                timestamp_writes:span(queries,SHADE_SPAN,index==0 && stage==0,false)});
            pass.set_pipeline(pipeline);bind_camera(&mut pass,v,own,base);
            if stage==1 {pass.dispatch_workgroups(1,1,1);} else {pass.dispatch_workgroups(v.extent[0].div_ceil(TILE),tile_rows,1);}
        }
    }
}
/// Learn exactly which bins this band published. A reservation can contain
/// many empty bins; submitting the full reservation independently for every
/// material makes recording and queue traffic scale with those empty bins.
fn live_counts(
    r: &Renderer, v: &View, encoder: &mut wgpu::CommandEncoder,
    segments: &mut crate::command_finish::Segments,
) -> Result<Option<Vec<u32>>> {
    let Some(read) = &v.evaluation_counts else { return Ok(None); };
    encoder.copy_buffer_to_buffer(&v.evaluation_bins, 0, read, 0, read.size());
    let (submission, _) = segments.interop(r, encoder, "after camera material counts");
    let (send, receive) = std::sync::mpsc::channel();
    read.map_async(wgpu::MapMode::Read, .., move |status| { let _ = send.send(status); });
    r.wait(submission)?;
    segments.clear_metal_in_flight();
    receive.recv()??;
    let mapped = read.get_mapped_range(..);
    let words: &[u32] = bytemuck::cast_slice(&mapped);
    let groups = (0..v.material_count as usize)
        .map(|material| camera_bin_groups(words, camera_bin_count_word(material)).min(v.evaluation_groups))
        .collect();
    drop(mapped);
    read.unmap();
    Ok(Some(groups))
}

pub(crate) fn reads_live_counts(v: &View) -> bool {
    use crate::raster_budget as budget;
    let phases = if v.refraction.is_some() { 2 } else { 1 };
    let cold_ms = budget::camera_evaluation_cold_ms(v.samples(), v.ray_refraction);
    let eval_needs_streaming = v.evaluation.evaluate.iter().any(|e| {
        let cap_split = e.prepare.as_ref().is_some_and(|(_, cap)| v.expected_evaluation_groups > *cap);
        v.evaluation_budget[..phases].iter().enumerate().any(|(phase_idx, phase)| {
            if phase_idx == 1 && e.opaque {
                return false;
            }
            let b = &phase[e.bin as usize];
            let predicted_split = v.expected_evaluation_groups > b.groups(cold_ms) || cap_split;
            if !v.is_metal {
                return v.evaluation_counts.is_some() && predicted_split;
            }
            let cold_unmeasured = !b.measured()
                && !b.observed_empty()
                && v.expected_evaluation_groups > budget::COLD_CAMERA_UNSPLIT_GROUPS;
            let over_metal_target = b.measured()
                && b.unit_ms(cold_ms) * f64::from(v.expected_evaluation_groups) * f64::from(v.transport_parts)
                    > budget::DISPATCH_TARGET_MS;
            predicted_split || v.ray_refraction || cold_unmeasured || over_metal_target
        })
    });
    if eval_needs_streaming {
        return true;
    }
    if !v.is_metal {
        return false;
    }
    let compose_cold_ms = budget::camera_cold_ms(v.samples());
    v.compose_budget[..phases].iter().any(|b| {
        let cold_unmeasured = !b.measured()
            && v.max_band_compose_groups > budget::COLD_CAMERA_UNSPLIT_GROUPS;
        let over_metal_target = b.measured()
            && b.unit_ms(compose_cold_ms) * f64::from(v.max_band_compose_groups) > budget::DISPATCH_TARGET_MS;
        cold_unmeasured || over_metal_target
    })
}

fn evaluation_groups_estimate(capacity: u32, tiles: u32, samples: u32, ray_refraction: bool) -> u32 {
    // Multiple transparent layers may each produce a record for the same
    // pixel and sample. Use the reservation until the classifier gives the
    // live size of each bin.
    if ray_refraction { capacity } else { capacity.min(tiles*samples) }
}

/// One band's classification and material evaluation. The refraction composite
/// reuses the opaque pass's bins when one band covers the view.
fn evaluate(encoder:&mut wgpu::CommandEncoder,v:&View,configs:&DispatchConfigs,queries:Option<&wgpu::QuerySet>,composite:bool,index:u32,specialized:bool,r:&Renderer,segments:&mut crate::command_finish::Segments, measurements: &mut crate::raster_budget::Measurements) -> Result<()> {
    use crate::raster_budget as budget;
    let own = &configs.ordinary;
    let p=&v.evaluation;
    let direct=!classified(v);
    let (base,tile_rows)=band(v,index);
    let first=index==0;
    if p.indirect.is_some() {
        use vork_slang::registry::{CAMERA_CENTROID_COUNT, CAMERA_INDIRECT_HEADER_WORDS};
        encoder.clear_buffer(&v.evaluation_allocator,4*u64::from(CAMERA_CENTROID_COUNT),
            Some(4*u64::from(CAMERA_INDIRECT_HEADER_WORDS-CAMERA_CENTROID_COUNT)));
    }
    if !direct && (!composite || v.bands>1) {
        encoder.clear_buffer(&v.evaluation_bins,0,Some(u64::from(v.material_count) * CAMERA_BIN_BYTES));
        // Implicit slots append record IDs in the index pass; other materials
        // count, prefix and scatter their work. Both publish the same bin args.
        let classification=p.classification.as_ref().expect("visibility classification");
        for (stage,pipeline) in classification.iter().enumerate() {
            let mut pass=encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {label:Some("classify camera material slots"),
                timestamp_writes:if v.bands>1 {span(queries,SHADE_SPAN,first && stage==0 && (classification.len()==1 || v.packets),false)}
                    else {span(queries,"material classify",stage==0,stage==classification.len()-1)}});
            pass.set_pipeline(pipeline);bind_camera(&mut pass,v,own,base);
            if stage==1 {pass.dispatch_workgroups(1,1,1);} else {pass.dispatch_workgroups(v.extent[0].div_ceil(TILE),tile_rows,1);}
        }
    }
    if !direct && (!composite || v.bands>1) {
        if let Some(args) = &v.evaluation_args {
            encoder.copy_buffer_to_buffer(&v.evaluation_bins, 0, args, 0, u64::from(v.material_count) * CAMERA_BIN_BYTES);
        }
    }
    if let Some(pipeline)=p.occupancy.as_ref().and_then(|d|d.try_current(specialized)).filter(|_|composite || v.refraction.is_none()) {
        let mut pass=encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {label:Some("camera dielectric occupancy"),timestamp_writes:None});
        pass.set_pipeline(pipeline);bind_camera(&mut pass,v,own,base);
        pass.dispatch_workgroups(v.extent[0].div_ceil(TILE),tile_rows,1);
    }
    let budgets = &v.evaluation_budget[usize::from(composite)];
    let cold_ms = budget::camera_evaluation_cold_ms(v.samples(), v.ray_refraction);
    let estimate = evaluation_groups_estimate(
        v.evaluation_groups, v.extent[0].div_ceil(TILE)*tile_rows, v.samples(), v.ray_refraction,
    );
    let evaluations = || p.evaluate.iter().filter(|e| !composite || !e.opaque);
    let has_prepared = evaluations().any(|e| e.prepare.is_some());
    let is_metal = r.adapter_info.backend == wgpu::Backend::Metal;
    let unit_ms_for = |material: u32, segs: &crate::command_finish::Segments| {
        segs.effective_budget_rate(&budgets[material as usize]).unwrap_or(cold_ms)
    };
    let predicted_split = evaluations().any(|e| {
        estimate > budget::Budget::groups_for_rate(unit_ms_for(e.bin, segments))
            || e.prepare.as_ref().is_some_and(|(_, cap)| estimate > *cap)
    });
    let pass_ms = evaluations().map(|e| unit_ms_for(e.bin, segments))
        .fold(0.0, f64::max) * f64::from(estimate) * f64::from(v.transport_parts);
    let all_measured = evaluations().all(|e| {
        segments.effective_budget_rate(&budgets[e.bin as usize]).is_some()
    });
    let needs_cold_calibration = is_metal
        && estimate > budget::COLD_CAMERA_UNSPLIT_GROUPS
        && evaluations().any(|e| {
            let b = &budgets[e.bin as usize];
            segments.effective_budget_rate(b).is_none() && !segments.is_budget_observed_empty(b)
        });
    let pace_threshold = if is_metal { budget::DISPATCH_TARGET_MS } else { budget::TARGET_MS };
    let use_pacer = segments.streaming()
        && evaluations().next().is_some()
        && (predicted_split || v.ray_refraction || pass_ms > pace_threshold || needs_cold_calibration);
    if std::env::var_os("VORK_TRACE_RASTER_DISPATCHES").is_some()
        || std::env::var_os("VORK_METAL_SUBMISSION_TRACE").is_some()
    {
        use std::io::Write as _;
        let _ = writeln!(
            std::io::stderr(),
            "raster work: evaluate camera material bins paced={use_pacer} all_measured={all_measured} predicted_split={predicted_split} cold_cal={needs_cold_calibration} streaming={} estimate={estimate} pass_ms={pass_ms:.3}",
            segments.streaming(),
        );
    }
    let shade_queries = queries.filter(|_| v.bands == 1);
    if let Some(q) = shade_queries { timing::boundary(r, encoder, q, timing::query(SHADE_SPAN)); }
    let label = "evaluate camera material bins";
    let dispatch_raw = |pass: &mut wgpu::ComputePass<'_>, own: &wgpu::BindGroup, block, pipeline: &wgpu::ComputePipeline,
                        material, groups: u32, whole| {
        bind_camera(pass, v, own, block);
        pass.set_pipeline(pipeline);
        if let Some(args) = v.evaluation_args.as_ref().filter(|_| whole) {
            pass.dispatch_workgroups_indirect(args, u64::from(material) * CAMERA_BIN_BYTES);
        } else {
            pass.dispatch_workgroups(groups.min(CAMERA_BIN_DISPATCH_LIMIT), groups.div_ceil(CAMERA_BIN_DISPATCH_LIMIT), 1);
        }
    };
    let dispatch = |pass: &mut wgpu::ComputePass<'_>, own: &wgpu::BindGroup, block, pipeline: &crate::pipelines::Drawn<wgpu::ComputePipeline>,
                    material, groups: u32, whole| {
        dispatch_raw(pass, own, block, pipeline.current(specialized), material, groups, whole);
    };
    if use_pacer {
        let live_groups = if !direct { live_counts(r, v, encoder, segments)? } else { None };
        let mut drained_preceding = live_groups.is_some();
        let pacer_cold_ms = budget::camera_evaluation_pacer_cold_ms(v.samples(), v.ray_refraction);
        for e in evaluations() {
            let material = e.bin;
            let opaque = e.opaque;
            let total = live_groups.as_ref().map_or(v.evaluation_groups, |groups| groups[material as usize]);
            if total == 0 {
                segments
                    .raster_feedback
                    .get_or_insert_with(budget::Feedback::default)
                    .observe_empty(&budgets[material as usize]);
                continue;
            }
            let mat_budget = &budgets[material as usize];
            let effective_rate = segments.effective_budget_rate(mat_budget);
            let chunk_cap = e.prepare.as_ref().map_or(u32::MAX, |(_, cap)| *cap);
            let max_groups = total.min(chunk_cap).min(CAMERA_BIN_DISPATCH_LIMIT);
            let parts = if opaque { 1 } else { v.transport_parts };
            let policy = budget::PacerPolicy::new_with_rate(
                effective_rate,
                pacer_cold_ms,
                budget::PACED_CHUNK_TARGET_MS,
                parts,
                max_groups.saturating_mul(parts),
                true,
            );
            let mut pacer = budget::LivePacer::new(label, policy);
            let mut first = 0u32;
            while first < total {
                let limit = (pacer.chunk_groups() / parts).max(1).min(chunk_cap).min(CAMERA_BIN_DISPATCH_LIMIT);
                let groups = (total - first).min(limit);
                let work_units = groups * parts;
                let chunk_est_ms = f64::from(work_units) * pacer.estimate_rate();
                let dlabel = format!("{label} mat={material} first={first} groups={groups}");
                pacer.make_room(r, chunk_est_ms)?;
                if !drained_preceding {
                    pacer.flush_initial(r, encoder, segments, &dlabel)?;
                    drained_preceding = true;
                }
                let prep_ready = e.prepare.as_ref().map(|(prep, _)| prep.try_current(specialized));
                let use_fallback = prep_ready.is_some_and(|p| p.is_none());
                if let Some(Some(prep)) = prep_ready {
                    let block0 = base + material * v.config_stride;
                    let range0 = (first != 0).then(|| configs.range(&r.device, block0, first));
                    let (bind0, offset0) = range0.as_ref().map_or((own, block0), |binding| (binding, 0));
                    let mut prep_pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("prepare camera material bin"), timestamp_writes: None,
                    });
                    dispatch_raw(&mut prep_pass, bind0, offset0, prep, material, groups, false);
                } else if use_fallback && e.provisional_fallback.is_none() {
                    encoder.clear_buffer(&v.surface_transfer, 0, None);
                }
                for part in 0..parts {
                    let block = base + (part*v.bands*v.material_count+material)*v.config_stride;
                    let range = (first != 0).then(|| configs.range(&r.device, block, first));
                    let (bind, offset) = range.as_ref().map_or((own, block), |binding| (binding, 0));
                    let writes = measurements.writes_span_only(r);
                    {
                        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some(label), timestamp_writes: writes,
                        });
                        if use_fallback && let Some(fallback) = &e.provisional_fallback {
                            dispatch_raw(&mut pass, bind, offset, fallback, material, groups, false);
                        } else {
                            dispatch(&mut pass, bind, offset, &e.pipeline, material, groups, false);
                        }
                    }
                }
                first += groups;
                let next_label = if first < total {
                    format!("{label} mat={material} first={first}")
                } else {
                    format!("after {label}")
                };
                pacer.submit_batch(r, encoder, segments, groups * parts, chunk_est_ms, &next_label);
            }
            pacer.finish(r, mat_budget, segments)?;
            drained_preceding = true;
        }
    } else {
        let live_groups = if predicted_split { live_counts(r, v, encoder, segments)? } else { None };
        // Inline compute-pass timestamps insert a pipeline-draining counter sample
        // between every material bin on Metal (~1.3-1.6 ms per bin). Once every
        // bin is measured, time the combined pass once at its pass boundaries.
        let combine_without_inline_timestamps = !predicted_split && pass_ms <= budget::TARGET_MS
            && !v.ray_refraction && all_measured && evaluations().next().is_some();
        let combine_with_inline_timestamps = !combine_without_inline_timestamps && !has_prepared
            && !predicted_split && pass_ms <= budget::TARGET_MS && !v.ray_refraction
            && !is_metal
            && budget::inside_pass(&r.device) && evaluations().next().is_some();
        let count_base = (!direct && live_groups.is_none() && !combine_without_inline_timestamps && evaluations().next().is_some()).then(|| {
            measurements.snapshot_counts(&r.device, encoder, &v.evaluation_bins, u64::from(v.material_count) * CAMERA_BIN_BYTES, v.bands)
        });
        let measured_groups = |material: u32, first, groups| match count_base {
            Some(base) => budget::DispatchGroups::CameraBin { word: base + camera_bin_count_word(material as usize), first, length: groups },
            None => budget::DispatchGroups::Known(groups),
        };
        // A Metal compute pass is a native command buffer. Even when individual
        // refraction launches fit, their combined transport parts can time out.
        // Classified records are partitioned among the bins. Charge the
        // combined pass at the slowest material rate for each transport part.
        if combine_without_inline_timestamps && !has_prepared {
            segments.admit(r, encoder, pass_ms);
            let pass_budgets: Vec<_> = evaluations().map(|e| budgets[e.bin as usize].clone()).collect();
            let writes = measurements.writes_combined(r, pass_budgets);
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some(label), timestamp_writes: writes });
            for part in 0..v.transport_parts {
                for e in evaluations() {
                    if part > 0 && e.opaque { continue; }
                    let offset = base+(part*v.bands*v.material_count+e.bin)*v.config_stride;
                    dispatch(&mut pass, own, offset, &e.pipeline, e.bin, v.evaluation_groups, true);
                }
            }
        } else if combine_without_inline_timestamps && has_prepared {
            segments.admit(r, encoder, pass_ms);
            for e in evaluations() {
                let parts = if e.opaque { 1 } else { v.transport_parts };
                let prep_ready = e.prepare.as_ref().map(|(prep, _)| prep.try_current(specialized));
                let use_fallback = prep_ready.is_some_and(|p| p.is_none());
                if let Some(Some(prep)) = prep_ready {
                    let offset0 = base + e.bin * v.config_stride;
                    let mut prep_pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("prepare camera material bin"), timestamp_writes: None,
                    });
                    dispatch_raw(&mut prep_pass, own, offset0, prep, e.bin, v.evaluation_groups, true);
                } else if use_fallback && e.provisional_fallback.is_none() {
                    encoder.clear_buffer(&v.surface_transfer, 0, None);
                }
                for part in 0..parts {
                    let offset = base+(part*v.bands*v.material_count+e.bin)*v.config_stride;
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some(label), timestamp_writes: None });
                    if use_fallback && let Some(fallback) = &e.provisional_fallback {
                        dispatch_raw(&mut pass, own, offset, fallback, e.bin, v.evaluation_groups, true);
                    } else {
                        dispatch(&mut pass, own, offset, &e.pipeline, e.bin, v.evaluation_groups, true);
                    }
                }
            }
        } else if combine_with_inline_timestamps {
            segments.admit(r, encoder, pass_ms);
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some(label), timestamp_writes: None });
            for part in 0..v.transport_parts {
                for e in evaluations() {
                    if part > 0 && e.opaque { continue; }
                    let writes = measurements.writes_with_groups(
                        r, &budgets[e.bin as usize], measured_groups(e.bin, 0, v.evaluation_groups),
                    );
                    if let Some(writes) = &writes { budget::begin_dispatch(&mut pass, writes); }
                    let offset = base+(part*v.bands*v.material_count+e.bin)*v.config_stride;
                    dispatch(&mut pass, own, offset, &e.pipeline, e.bin, v.evaluation_groups, true);
                    if let Some(writes) = &writes { budget::end_dispatch(&mut pass, writes); }
                }
            }
        } else {
            for e in evaluations() {
                let material = e.bin;
                let opaque = e.opaque;
                let total = live_groups.as_ref().map_or(v.evaluation_groups, |groups| groups[material as usize]);
                if total == 0 { continue; }
                let budget = &budgets[material as usize];
                let expected = live_groups.as_ref().map_or(estimate, |_| total);
                let mut rate = unit_ms_for(material, segments);
                let chunk_cap = e.prepare.as_ref().map_or(u32::MAX, |(_, cap)| *cap);
                let mut limit = budget::Budget::groups_for_rate(rate).min(chunk_cap);
                let mut probe = None;
                let calibrate = segments.effective_budget_rate(budget).is_none() && expected > limit && segments.streaming()
                    && (direct || live_groups.is_some());
                let parts = if opaque { 1 } else { v.transport_parts };
                let mut first = 0;
                while first < total {
                    let whole = first == 0 && expected <= limit;
                    // A partial two-dimensional dispatch would round up its last row.
                    let groups = if whole { total } else { (total-first).min(limit).min(CAMERA_BIN_DISPATCH_LIMIT) };
                    let prep_ready = e.prepare.as_ref().map(|(prep, _)| prep.try_current(specialized));
                    let use_fallback = prep_ready.is_some_and(|p| p.is_none());
                    if let Some(Some(prep)) = prep_ready {
                        let block0 = base + material * v.config_stride;
                        let range0 = (first != 0).then(|| configs.range(&r.device, block0, first));
                        let (bind0, offset0) = range0.as_ref().map_or((own, block0), |binding| (binding, 0));
                        let mut prep_pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("prepare camera material bin"), timestamp_writes: None,
                        });
                        dispatch_raw(&mut prep_pass, bind0, offset0, prep, material, groups, whole);
                    } else if use_fallback && e.provisional_fallback.is_none() {
                        encoder.clear_buffer(&v.surface_transfer, 0, None);
                    }
                    for part in 0..parts {
                        let block = base + (part*v.bands*v.material_count+material)*v.config_stride;
                        let range = (first != 0).then(|| configs.range(&r.device, block, first));
                        let (bind, offset) = range.as_ref().map_or((own, block), |binding| (binding, 0));
                        segments.admit_labeled(r, encoder, rate * f64::from(groups.min(expected)), Some(&format!("{label} mat={material} part={part} first={first} groups={groups}")));
                        let measured = if calibrate {
                            budget::DispatchGroups::Pilot { groups, last: first + groups == total }
                        } else { measured_groups(material, first, groups) };
                        let writes = measurements.writes_with_groups(r, budget, measured);
                        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some(label), timestamp_writes: writes.clone(),
                        });
                        if use_fallback && let Some(fallback) = &e.provisional_fallback {
                            dispatch_raw(&mut pass, bind, offset, fallback, material, groups, whole);
                        } else {
                            dispatch(&mut pass, bind, offset, &e.pipeline, material, groups, whole);
                        }
                        drop(pass);
                        if calibrate && part == 0 && first + groups < total && let Some(writes) = writes {
                            let pilot = probe.get_or_insert_with(|| budget::Probe::new(r));
                            if let Some(ms) = pilot.elapsed(r, encoder, segments, &writes)? {
                                rate = ms / f64::from(groups);
                                // Grow gradually as the pilot covers more of the material.
                                limit = ((budget::TARGET_MS / rate) as u32).clamp(1, groups.saturating_mul(4)).min(chunk_cap);
                            }
                        }
                    }
                    first += groups;
                }
            }
        }
    }
    if let Some(q) = shade_queries { timing::boundary(r, encoder, q, timing::query(SHADE_SPAN)+1); }
    if let Some(pipeline)=&p.indirect {
        if let Some((pipeline,bind,_,blocks))=&v.indirect_dispatch {
            let mut pass=encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {label:Some("size unsupported diffuse connections"),..Default::default()});
            pass.set_pipeline(pipeline);pass.set_bind_group(0,bind,&[]);
            pass.dispatch_workgroups(blocks.div_ceil(vork_slang::registry::CAMERA_INDIRECT_GROUP),1,1);
        }
        // Words of one record accumulate in order, so each word keeps its own
        // pass. Its blocks address disjoint records and share that pass: Metal
        // opens command buffers per pass, and one per block exhausted its queue.
        for blocks in &v.indirect_offsets[index as usize] {
            let mut pass=encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {label:Some("unsupported diffuse connections"),..Default::default()});
            pass.set_pipeline(pipeline);
            for (i,block) in blocks.iter().enumerate() {
                let offset=block.offset;
                if i==0 {bind_camera(&mut pass,v,own,offset);} else {pass.set_bind_group(4,own,&[offset]);}
                if let Some((_,_,arguments,_))=&v.indirect_dispatch {
                    pass.dispatch_workgroups_indirect(arguments,i as u64*12);
                } else {
                    pass.dispatch_workgroups(block.groups,1,1);
                }
            }
        }
    }
    Ok(())
}
// Composition closes its stage after the last band. It opens the stage only
// when earlier classification, evaluation or refraction work does not own its start.
#[derive(Clone, Copy)]
struct CompositionSpan {
    name: &'static str,
    begins_here: bool,
}

/// One band's composition of its pixels.
fn compose(
    encoder: &mut wgpu::CommandEncoder, f: &crate::view::ViewState, v: &View, configs: &DispatchConfigs,
    stage: Option<CompositionSpan>, label: &'static str,
    index: u32, composite: bool, r: &Renderer, segments: &mut crate::command_finish::Segments,
    measurements: &mut crate::raster_budget::Measurements,
) -> Result<()> {
    use crate::raster_budget as budget;
    let (base, tile_rows) = band(v, index);
    let cols = v.extent[0].div_ceil(TILE);
    let total_groups = cols * tile_rows;
    let comp_budget = &v.compose_budget[usize::from(composite)];
    let cold_ms = budget::camera_cold_ms(v.samples());
    let effective_rate = segments.effective_budget_rate(comp_budget);
    let measured = effective_rate.is_some();
    let unit_ms = effective_rate.unwrap_or(cold_ms);
    let est_ms = unit_ms * f64::from(total_groups);
    let is_metal = r.adapter_info.backend == wgpu::Backend::Metal;
    let use_pacer = segments.streaming()
        && (est_ms > budget::TARGET_MS
            || (is_metal
                && ((!measured && total_groups > budget::COLD_CAMERA_UNSPLIT_GROUPS)
                    || est_ms > budget::DISPATCH_TARGET_MS)));
    let max_stripes = v.max_camera_stripes.min(tile_rows.next_power_of_two());
    let stripes = if use_pacer {
        if measured {
            budget::Budget::stripes_for_rate(total_groups, max_stripes, unit_ms, budget::PACED_CHUNK_TARGET_MS)
        } else {
            let cold_stripes = total_groups
                .div_ceil(budget::COLD_COMPOSE_STRIPE_GROUPS)
                .max(1)
                .next_power_of_two();
            let est_stripes = comp_budget.stripes(total_groups, max_stripes, cold_ms);
            cold_stripes.max(est_stripes).min(max_stripes)
        }
    } else {
        budget::Budget::stripes_for_rate(total_groups, max_stripes, unit_ms, budget::TARGET_MS)
    };
    if std::env::var_os("VORK_TRACE_RASTER_DISPATCHES").is_some()
        || std::env::var_os("VORK_METAL_SUBMISSION_TRACE").is_some()
    {
        use std::io::Write as _;
        let _ = writeln!(
            std::io::stderr(),
            "raster work: {label} paced={use_pacer} measured={measured} stripes={stripes} groups={total_groups} unit_ms={unit_ms:.6} est_ms={est_ms:.3}",
        );
    }
    let stride = v.transport_parts*v.bands*v.material_count*v.config_stride;
    let timestamps = stage.and_then(|stage| {
        if index == 0 {
            measurements.report_span(r, f, stage.name, stage.begins_here);
        }
        span(Some(&f.queries), stage.name, index == 0 && stage.begins_here, index + 1 == v.bands)
    });
    if let Some(writes) = &timestamps {
        if let Some(start) = writes.beginning_of_pass_write_index { timing::boundary(r, encoder, writes.query_set, start); }
    }
    let active = stripes.min(tile_rows);
    let own = configs.bind(&r.device, stripes);
    if use_pacer {
        let policy = budget::PacerPolicy::new_with_rate(
            effective_rate,
            cold_ms,
            budget::PACED_CHUNK_TARGET_MS,
            1,
            total_groups.max(1),
            true,
        );
        let mut pacer = budget::LivePacer::new(label, policy);
        for stripe in 0..active {
            let rows = (tile_rows - stripe).div_ceil(stripes);
            let groups = cols * rows;
            let stripe_est_ms = f64::from(groups) * pacer.estimate_rate();
            let dlabel = format!("{label} band={index} stripe={stripe}/{active} groups={cols}x{rows}");
            pacer.make_room(r, stripe_est_ms)?;
            pacer.flush_initial(r, encoder, segments, &dlabel)?;
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some(label), timestamp_writes: measurements.writes_span_only(r),
                });
                pass.set_pipeline(v.shade_pipeline.current(true));
                bind_camera(&mut pass, v, own, stripe * stride + base);
                pass.dispatch_workgroups(cols, rows, 1);
            }
            let next_label = if stripe + 1 < active {
                format!("{label} band={index} stripe={}/{active}", stripe + 1)
            } else {
                format!("after {label}")
            };
            pacer.submit_batch(r, encoder, segments, groups, stripe_est_ms, &next_label);
        }
        pacer.finish(r, comp_budget, segments)?;
    } else {
        for stripe in 0..active {
            let rows = (tile_rows-stripe).div_ceil(stripes);
            segments.admit_labeled(r, encoder, unit_ms * f64::from(cols * rows), Some(&format!("{label} band={index} stripe={stripe}/{active} groups={cols}x{rows}")));
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(label), timestamp_writes: measurements.writes(r, comp_budget, cols*rows),
            });
            pass.set_pipeline(v.shade_pipeline.current(true));
            bind_camera(&mut pass, v, own, stripe*stride+base);
            pass.dispatch_workgroups(cols, rows, 1);
        }
    }
    if let Some(writes) = &timestamps {
        if let Some(end) = writes.end_of_pass_write_index { timing::boundary(r, encoder, writes.query_set, end); }
    }
    Ok(())
}

/// Publish shortage feedback in queue order before material evaluation, without
/// a host readback. The regular collection counters still own exact retry demand.
fn capacity_feedback(encoder: &mut wgpu::CommandEncoder, v: &View) {
    encoder.copy_buffer_to_buffer(&v.overflow, 4, &v.capacity_feedback,
        u64::from(vork_slang::registry::CAMERA_VISIBILITY_OVERFLOW_WORD) * 4, 4);
    encoder.copy_buffer_to_buffer(&v.fragments.buffer, 4, &v.capacity_feedback,
        u64::from(vork_slang::registry::CAMERA_FRAGMENT_OVERFLOW_WORD) * 4, 4);
}

/// One evaluation per slot into the resolved colour, background included, band by band.
pub(crate) fn shade(encoder: &mut wgpu::CommandEncoder, f: &crate::view::ViewState, r: &Renderer,segments:&mut crate::command_finish::Segments) -> Result<()> {
    let v = f.decoupled.as_ref().context("decoupled view resources")?;
    if f.sample_index==0 {if let Some(coverage)=&v.coverage {coverage.clear(encoder);}}
    capacity_feedback(encoder, v);
    if v.packets {
        r.timestamp_marker.get_or_init(||timing::Marker::new(r)).encode_timestamps(encoder,span(Some(&f.queries),SHADE_SPAN,true,false).unwrap());
    } else {preflight_evaluations(encoder,v,&v.configs.ordinary,Some(&f.queries));}
    let mut evaluations = crate::raster_budget::Measurements::new("camera material evaluation");
    let mut compositions = crate::raster_budget::Measurements::new("camera composition");
    let composition_span = if v.packets {
        None
    } else {
        // A single band reports evaluation alone. Its independent start marker
        // can overlap earlier visibility work on Metal. Multiple bands include
        // classification before evaluation, so retain their original start.
        evaluations.report_span(r, f, SHADE_SPAN, v.bands == 1);
        Some(if v.bands == 1 {
            CompositionSpan { name: "material compose", begins_here: true }
        } else {
            CompositionSpan { name: SHADE_SPAN, begins_here: false }
        })
    };
    for index in 0..v.bands {
        if f.stop_still.as_ref().is_some_and(|flag| flag.requested()) { break; }
        if v.packets {visibility_packet(encoder,f,r,segments,index)?;}
        let queries=if v.packets {None} else {Some(&f.queries)};
        evaluate(encoder,v,&v.configs,queries,false,index,!f.variants_pending(),r,segments,&mut evaluations)?;
        compose(encoder,f,v,&v.configs,composition_span,"decoupled shade",index,false,r,segments,&mut compositions)?;
        if v.packets && !f.realtime.skip_reflections {
            if let Some(reflections)=v.packet_reflections.get() {
                reflections[index as usize].encode(r, encoder, segments, "hardware reflections", !f.variants_pending())?;
            }
            capacity_feedback(encoder,v);
        } else if v.packets {
            capacity_feedback(encoder,v);
        }
    }
    evaluations.finish(r, encoder, segments);
    compositions.finish(r, encoder, segments);
    if v.packets {
        r.timestamp_marker.get_or_init(||timing::Marker::new(r)).encode_timestamps(encoder,span(Some(&f.queries),SHADE_SPAN,false,true).unwrap());
    }
    Ok(())
}
/// Screen refraction: the opaque image's pyramid, then the transparent composite.
pub(crate) fn refraction(encoder: &mut wgpu::CommandEncoder, f: &crate::view::ViewState, r: &Renderer, segments: &mut crate::command_finish::Segments) -> Result<()> {
    let v = f.decoupled.as_ref().context("decoupled view resources")?;
    let refraction = v.refraction.as_ref().context("screen refraction resources")?;
    capacity_feedback(encoder, v);
    refraction.mips.encode(encoder, Some(wgpu::RenderPassTimestampWrites {
        query_set: &f.queries, beginning_of_pass_write_index: Some(timing::query("refraction")), end_of_pass_write_index: None,
    }));
    preflight_evaluations(encoder,v,&refraction.configs.ordinary,None);
    let mut evaluations = crate::raster_budget::Measurements::new("refraction material evaluation");
    let mut compositions = crate::raster_budget::Measurements::new("refraction composition");
    let composition_span = Some(CompositionSpan { name: "refraction", begins_here: refraction.mips.is_empty() });
    for index in 0..v.bands {
        if f.stop_still.as_ref().is_some_and(|flag| flag.requested()) { break; }
        evaluate(encoder,v,&refraction.configs,None,true,index,!f.variants_pending(),r,segments,&mut evaluations)?;
        compose(encoder,f,v,&refraction.configs,composition_span,"refraction composite",index,true,r,segments,&mut compositions)?;
    }
    evaluations.finish(r, encoder, segments);
    compositions.finish(r, encoder, segments);
    Ok(())
}

#[cfg(test)]
mod tests {
    thread_local! {
        pub(super) static CAMERA_BINDING_LIMIT: std::cell::Cell<u64> = const { std::cell::Cell::new(u64::MAX) };
    }

    #[test]
    fn camera_warmup_declares_fixed_recipes_before_driver_admission() -> Result<()> {
        let renderer = pollster::block_on(Renderer::create(
            crate::DeviceNeeds::ALL, crate::DeviceMode::Noop(crate::NoopWork::Check { shaders: false }),
        ))?;
        let created = renderer.compiler.created();
        let startup = CameraWarmup::plan(&renderer, SetupTier::Common)?;
        let exhaustive = CameraWarmup::plan(&renderer, SetupTier::All)?;
        let keys: std::collections::HashSet<_> = exhaustive.entries.iter().map(|entry| entry.key).collect();
        let rays = renderer.device.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY);

        assert_eq!(renderer.compiler.created(), created);
        assert!(startup.entries.iter().any(|entry| entry.label.ends_with("_classify")));
        assert!(startup.entries.iter().any(|entry| entry.label.ends_with("_scatter")));
        assert!(!startup.entries.iter().any(|entry| entry.label.ends_with("_combine")));
        assert!(startup.entries.iter().any(|entry| entry.label.ends_with("_combine_unfiltered")));
        assert!(startup.entries.iter().any(|entry| entry.label.ends_with("_combine_opaque")));
        assert!(!startup.entries.iter().any(|entry| entry.label.ends_with("_combine_environment")));
        assert!(startup.entries.iter().any(|entry| entry.label.ends_with("_combine_environment_unfiltered")));
        assert_eq!(startup.entries.iter().any(|entry| entry.label.ends_with("_evaluate_opaque_scalar_coverage")), rays);
        assert!(!startup.entries.iter().any(|entry| entry.label.ends_with("_evaluate_scalar_coverage")));
        assert!(!startup.entries.iter().any(|entry| entry.label.ends_with("_evaluate_transmissive")));
        assert_eq!(exhaustive.entries.len(), keys.len());
        assert!(startup.entries.iter().all(|entry| keys.contains(&entry.key)));
        Ok(())
    }

    #[test]
    fn common_setup_installs_the_device_visibility_merge() -> Result<()> {
        let renderer = pollster::block_on(Renderer::create(
            crate::DeviceNeeds::ALL, crate::DeviceMode::Noop(crate::NoopWork::Compile),
        ))?;
        assert!(renderer.pipelines.decoupled_merge.get().is_none());
        pipelines::warm_common_stages(&renderer)?;
        let warmed = renderer.pipelines.decoupled_merge.get().context("setup visibility merge")?;
        let created = renderer.compiler.created();
        assert_eq!(&merge_pipeline(&renderer)?, warmed);
        assert_eq!(renderer.compiler.created(), created);
        renderer.errors.check()
    }

    #[test]
    fn refraction_levels_reach_one_by_one_mip() {
        assert_eq!(refraction_levels([1, 1]), 1);
        assert_eq!(refraction_levels([640, 360]), 10);
        assert_eq!(refraction_levels([1920, 1080]), 11);
        assert_eq!(refraction_levels([3840, 2160]), 12);
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn visibility_timestamps_cover_empty_and_culled_geometry() -> Result<()> {
        let r = crate::test_renderer()?;
        let base: serde_json::Value = serde_json::from_str(include_str!("../../tests/fixtures/closed-glass-slab.json"))?;
        for kind in ["empty", "culled", "visible"] {
            for samples in [1, 4] {
                let mut doc = base.clone();
                doc["nodes"].as_array_mut().unwrap().remove(1);
                doc["materials"].as_object_mut().unwrap().remove("emitter");
                doc["materials"]["glass"]["inputs"]["transmission_weight"] = serde_json::json!(0);
                doc["render"]["resolution"] = serde_json::json!([32,32]);
                doc["render"]["settings"] = serde_json::json!({"integrator":"raster","samples":samples,"fast_gi":null});
                // Keep empty scenes on staged evaluation, exercising visibility
                // with both direct keys (one sample) and merged keys (four).
                doc["render"]["aovs"] = serde_json::json!([{"name":"unwritten","type":"value"}]);
                if kind == "empty" { doc["nodes"].as_array_mut().unwrap().pop(); }
                if kind == "culled" { doc["nodes"][1]["translation"] = serde_json::json!([1000,0,0]); }
                let mut installed = r.install(crate::test_scene(doc, std::path::Path::new("."))?, std::path::Path::new("."))?;
                let mut frame = installed.create_frame_slot(&r, crate::ReadbackPrecision::Float)?;
                let visibility = frame.view.decoupled.as_ref().expect("staged visibility");
                assert!(!visibility.packets, "fixture must use its own visibility span");
                assert_eq!(visibility.direct_keys, samples == 1);
                let plain = installed.render_frame(&r, &mut frame, 0.)?;
                frame.profile = true;
                for _ in 0..2 {
                    let measured = installed.render_frame(&r, &mut frame, 0.)?;
                    crate::test_linear::assert_linear_eq(plain.linear_rgba.as_ref().unwrap(), measured.linear_rgba.as_ref().unwrap());
                    let visibility = measured.timing.gpu_spans_ms.iter().find(|(name,_)| *name == "visibility").unwrap().1;
                    assert!(visibility.is_finite() && visibility >= 0., "{kind}, samples={samples}: {visibility}");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn camera_packets_follow_memory_and_native_limits() -> Result<()> {
        let limits=wgpu::Limits {max_storage_buffer_binding_size:2<<30,max_buffer_size:16<<30,..Default::default()};
        let shape=ViewShape {mesh_corners:None,transparent:false,diffusion:false,reflections:true,screen_refraction:false,table_only:true,boundaries:0,reserved:0};
        assert_eq!(camera_packet_rows(&limits,shape,[1920,1080],8,8,23<<30,2,0,0,u32::MAX)?,None);
        let rows=camera_packet_rows(&limits,shape,[3840,2160],8,8,23<<30,2,0,0,u32::MAX)?.unwrap();
        assert!(rows<2160 && rows%TILE==0,"{rows}");
        assert!(camera_packet_rows(&limits,shape,[1920,1080],8,8,4<<30,2,0,0,u32::MAX)?.unwrap()<1080);
        assert_eq!(camera_packet_rows(&limits,shape,[3840,64],64,8,23<<30,2,0,0,u32::MAX)?,None);
        let reserved=ViewShape {reserved:u32::MAX,..shape};
        assert_eq!(camera_packet_rows(&limits,reserved,[96,64],8,19,128<<20,2,0,0,u32::MAX)?,None,"another view's pool high-water cannot force a packet beyond this view's sample bound");
        Ok(())
    }

    #[test]
    fn fragment_region_metadata_matches_shader_layout() {
        let region = FragmentRegion { node: 7, origin: [3, 4], extent: [5, 6], capacity: 11 };
        assert_eq!(
            bytemuck::bytes_of(&region.metadata([13, 17])),
            bytemuck::bytes_of(&[11u32, 13, 17, 3, 4, 5, 6, 7])
        );
    }

    #[test]
    fn fragment_storage_fits_native_heads_and_records_in_one_budget() {
        let extent = [1920, 1080];
        let head = super::fragment_list_bytes(1, 8, true, true);
        let mut demands = [0; super::FRAGMENT_NODES];
        demands[0] = u32::MAX;
        demands[1] = u32::MAX;
        let (regions, bytes) = super::fragment_storage(extent, head, false, &demands, 512 << 20, 2 << 30).unwrap();
        assert_eq!(regions.iter().map(|r|r.node).collect::<Vec<_>>(), [3,4,2]);
        assert!(bytes <= 512 << 20);
        let mut small = [0; super::FRAGMENT_NODES];
        small[0] = 9000;
        let (regions, bytes) = super::fragment_storage([1,1], head, false, &small, 128 << 10, 2 << 20).unwrap();
        assert_eq!(regions[0].capacity, 9000);
        assert!(bytes <= 2 << 20);
        let (opaque, bytes) = super::fragment_storage(extent, 0, false, &demands, 512 << 20, 2 << 30).unwrap();
        assert_eq!(opaque[0].capacity, 0);
        assert_eq!(bytes, super::FRAGMENT_HEADER);
        let (regions, bytes) = super::fragment_storage([1024,1024], 0, true, &demands, 2 << 20, 2 << 20).unwrap();
        assert!(bytes <= 2 << 20);
        for region in regions {
            assert_eq!(region.capacity, 0);
            assert!(region.heads() + 4 * u64::from(region.extent[0]) * u64::from(region.extent[1]) <= bytes);
        }

    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn transparent_regions_preserve_float_color_across_sample_batches() -> Result<()> {
        let mut r = crate::test_renderer()?;
        let mut doc: serde_json::Value = serde_json::from_str(include_str!("../../tests/fixtures/closed-glass-slab.json"))?;
        doc["render"]["resolution"] = serde_json::json!([96,73]);
        doc["render"]["settings"] = serde_json::json!({"integrator":"raster","samples":16,"fast_gi":null});
        let render = |r: &Renderer, banded| -> Result<Vec<[f32; 4]>> {
            let mut options = crate::InstallOptions::default();
            if banded {
                options.reservations.fragment_regions[0] = u32::MAX;
            }
            let mut installed = r.install_with_options(crate::test_scene(doc.clone(), std::path::Path::new("."))?, std::path::Path::new("."), options)?;
            let mut frame = installed.create_frame_slot(r, crate::ReadbackPrecision::Float)?;
            let pixels = installed.render_frame(r, &mut frame, 0.)?.linear_rgba.unwrap();
            let view = frame.view.decoupled.as_ref().unwrap();
            assert_eq!(view.fragments.origins.is_some(), banded);
            if banded { assert!(view.fragments.regions.iter().any(|r| r.extent[1] % TILE != 0)); }
            Ok(pixels)
        };
        r.camera_memory = u64::MAX;
        let full = render(&r, false)?;
        r.camera_memory = 2 << 20;
        crate::test_linear::assert_linear_eq(&full, &render(&r, true)?);
        Ok(())
    }

    /// Stacks deeper than the composition window take the sorted list. Both
    /// paths must composite front to back: each plane adds its emission times
    /// opacity times what the planes in front of it transmit.
    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn deep_transparent_stacks_compose_front_to_back() -> Result<()> {
        let renderer = crate::test_renderer()?;
        let mut json:serde_json::Value=vork_scene::v2::with_test_settings(include_str!("../../tests/fixtures/analytic.json"), include_str!("../../tests/presets/analytic-7fefd52a.json"))?;
        json["geometry"].as_object_mut().unwrap().retain(|name,_|name=="shape_plane");
        json["buffers"].as_object_mut().unwrap().retain(|name,_|name.starts_with("shape_plane_"));
        json["animation"]=serde_json::json!([]);
        json["render"]=serde_json::json!({"dither":false,"resolution":[16,16],"settings":{"integrator":"raster","samples":4,"fast_gi":null}});
        let base=std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
        let emission=|k:usize,n:usize|[(k+1) as f64/n as f64,(n-k) as f64/n as f64,0.25];
        let mut render=|n:usize,opacity:f64| -> Result<[f64;3]> {
            let mut materials=serde_json::Map::new();
            let mut nodes=vec![serde_json::json!({"type":"camera","name":"camera","translation":[0,0,5],"material":{"program":"std/camera","inputs":{"projection":"ortho","ortho_scale":2,"clip_start":0.1,"clip_end":20}}})];
            for k in 0..n {
                materials.insert(format!("layer{k}"),serde_json::json!({"double_sided":true,"opacity":"transmittance","inputs":{"base_weight":0,"specular_weight":0,"emission_color":emission(k,n),"emission_luminance":1,"geometry_opacity":opacity}}));
                // Shuffled depths: list order is not depth order.
                let z=-(((k*5)%n) as f64);
                nodes.push(serde_json::json!({"type":"mesh","name":format!("layer{k}"),"geometry":"shape_plane","materials":[format!("layer{k}")],"translation":[0,0,z],"rotation":[0.70710678,0,0,0.70710678],"scale":[8,8,8]}));
            }
            json["materials"]=serde_json::Value::Object(materials);json["nodes"]=serde_json::Value::Array(nodes);
            let mut installed=renderer.install(vork_scene::v2::from_test_value(json.clone())?,&base)?;
            let mut frame=installed.create_frame_slot(&renderer,crate::ReadbackPrecision::Float)?;
            let image=installed.render_frame(&renderer,&mut frame,0.)?.linear_rgba.unwrap();
            let mut mean=[0.;3];
            for p in &image {for c in 0..3 {mean[c]+=f64::from(p[c])/image.len() as f64;}}
            Ok(mean)
        };
        for n in [3usize,9] {
            let background=render(n,0.)?;
            let actual=render(n,0.5)?;
            // Nearest first: plane k sits at depth (5k mod n), in front of larger depths.
            let mut order:Vec<usize>=(0..n).collect();order.sort_by_key(|&k|(k*5)%n);
            let mut expected=[0.;3];let mut transmitted=1.;
            for &k in &order {for c in 0..3 {expected[c]+=transmitted*0.5*emission(k,n)[c];}transmitted*=0.5;}
            for c in 0..3 {
                expected[c]+=transmitted*background[c];
                assert!((actual[c]-expected[c]).abs()<=1e-3*expected[c].max(1e-3),"{n} layers, channel {c}: {} against {}",actual[c],expected[c]);
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn transparent_receiver_keeps_partial_weights_across_composition_window() -> Result<()> {
        use serde_json::json;
        let r = crate::test_renderer()?;
        let mut document = json!({
            "version":2,
            "render":{"resolution":[16,16],"settings":{"integrator":"raster","samples":8,"reflections":"ray","fast_gi":null}},
            "buffers":{
                "back":{"type":"vec3","data":[[-5,-5,0],[5,-5,0],[0,6,0]]},
                "front":{"type":"vec3","data":[[-5,-5,0],[0.0625,-5,0],[0.0625,5,0],[-5,5,0]]},
                "indices":{"type":"u32","data":[0,1,2,0,2,3]}
            },
            "geometry":{"back":{"attributes":{"POSITION":"back"}},
                "front":{"attributes":{"POSITION":"front"},"indices":"indices"}},
            "materials":{
                "mirror":{"opacity":"transmittance","inputs":{"base_color":[0.9,0.9,0.9],"base_metalness":1,
                    "specular_roughness":0.2,"geometry_opacity":0.5}},
                "blocker":{"opacity":"transmittance","inputs":{"base_weight":0,"specular_weight":0}}
            },
            "nodes":[{"type":"camera","translation":[0,0,5],"material":{"program":"std/camera",
                "inputs":{"projection":"ortho","ortho_scale":2}}},
                {"type":"mesh","geometry":"back","materials":["mirror"]},
                {"type":"light","shape":"environment","energy":1}]
        });
        let render = |doc: serde_json::Value| -> Result<Vec<f32>> {
            let mut s = r.install(vork_scene::v2::from_test_value(doc)?, std::path::Path::new("."))?;
            let mut frame = s.create_frame_slot(&r, crate::ReadbackPrecision::Float)?;
            s.render_frame(&r, &mut frame, 0.)?;
            let view = frame.view.decoupled.as_ref().unwrap();
            assert!(s.plan.transparent && s.plan.effects.reflections);
            let guide = &view.reflection_guides;
            let staging = r.device.create_buffer(&wgpu::BufferDescriptor {label:Some("reflection coverage readback"),
                size:guide.size(), usage:wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation:false});
            let mut encoder = r.device.create_command_encoder(&Default::default());
            encoder.copy_buffer_to_buffer(guide, 0, &staging, 0, guide.size());
            let submission = r.queue.submit([encoder.finish()]);
            let (send, ready) = std::sync::mpsc::channel();
            staging.map_async(wgpu::MapMode::Read, .., move |result| { let _ = send.send(result); });
            r.device.poll(wgpu::PollType::Wait {submission_index:Some(submission),timeout:None})?;
            ready.recv()??;
            let mapped = staging.get_mapped_range(..);
            let class_count = vork_slang::registry::REFLECTION_CLASSES as usize;
            Ok(bytemuck::cast_slice::<u8, f32>(&mapped).chunks_exact(class_count)
                .map(|pixel| pixel.iter().sum()).collect())
        };
        let base = document["nodes"].clone();
        let mut coverage = Vec::new();
        for blockers in [2,8] {
            document["materials"]["blocker"]["inputs"]["geometry_opacity"] =
                json!(1. - 0.5_f32.powf(1. / blockers as f32));
            document["nodes"] = base.clone();
            for index in 1..=blockers {
                document["nodes"].as_array_mut().unwrap().push(json!({"type":"mesh","geometry":"front",
                    "materials":["blocker"],"translation":[0,0,index as f32 * 0.25]}));
            }
            let weights = render(document.clone())?;
            let row = &weights[8*16..9*16];
            assert!((row[4]-0.25).abs()<1e-4 && (row[12]-0.5).abs()<1e-4, "{row:?}");
            assert!(row[8]>0.26 && row[8]<0.49, "the edge must cover a strict subset of samples: {row:?}");
            coverage.push(weights);
        }
        assert!(coverage[0].iter().zip(&coverage[1]).all(|(a,b)| (a-b).abs()<1e-4));
        Ok(())
    }

    #[test]
    fn composition_budget_counts_only_live_scratch_words() {
        let plain = ViewShape {mesh_corners:None,transparent:true,diffusion:false,reflections:false,screen_refraction:false,
            table_only:true,boundaries:0,reserved:0};
        assert_eq!(plain.composition_bytes(), 12);
        assert_eq!(ViewShape {reflections:true,..plain}.composition_bytes(), 20);
        assert_eq!(ViewShape {diffusion:true,..plain}.composition_bytes(), 20);
        assert_eq!(ViewShape {diffusion:true,screen_refraction:true,..plain}.composition_bytes(), 12);
        assert_eq!(ViewShape {transparent:false,reflections:true,..plain}.composition_bytes(), 0);
    }

    #[test]
    fn packet_budget_includes_indirect_work_and_balances_the_tail() -> Result<()> {
        let limits=wgpu::Limits {max_storage_buffer_binding_size:2<<30,max_buffer_size:16<<30,..Default::default()};
        let shape=ViewShape {mesh_corners:None,transparent:false,diffusion:false,reflections:true,screen_refraction:false,table_only:false,boundaries:0,reserved:0};
        assert!(!packet_eligible(shape,8,false));
        let table = ViewShape { table_only:true, ..shape };
        assert!(packet_eligible(table,8,false));
        assert!(!packet_eligible(table,8,true));
        assert!(!packet_eligible(table,MERGE_BATCH+1,false));
        let opaque = ViewShape { reflections:false, ..shape };
        assert!(packet_eligible(opaque,8,false));
        let rows=camera_packet_rows(&limits,shape,[1080,1920],8,19,8<<30,3,24,0,u32::MAX)?.unwrap();
        let pixels=1080*u64::from(rows);
        let fields=view_bindings_with_pool(shape,[1080,rows],8,pixels*4);
        let bytes=fields[0].1+fields[1].1+fields[2].1+fields[3].1*u64::from(VISIBILITY_REFLECTION_WORDS)
            +pixels*8*(304+16+96)+3*CAMERA_BIN_BYTES+u64::from(vork_slang::registry::CAMERA_INDIRECT_HEADER_WORDS)*4;
        assert!(bytes<=2<<30,"camera packet owns {bytes} bytes");
        let packets=1920u32.div_ceil(rows);
        assert_eq!(rows,1920u32.div_ceil(TILE).div_ceil(packets)*TILE);
        assert!(!packet_eligible(ViewShape {transparent:true,..opaque},8,false));
        assert!(!packet_eligible(ViewShape {diffusion:true,..opaque},8,false));
        assert!(!packet_eligible(ViewShape {screen_refraction:true,..opaque},8,false));
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn opaque_program_packets_preserve_absolute_samples_and_last_partial_row() -> Result<()> {
        let mut r = crate::test_renderer()?;
        let scene:Scene=vork_scene::v2::from_test_value(serde_json::json!({"version":2,
            "composition":{"space":"3d","view":{"program":"std/standard","inputs":{}}},"render":{"dither":false,"resolution":[96,73],"settings":{"integrator":"raster","samples":8,"reflections":"environment","denoiser":null,"fast_gi":null}},
            "buffers":{"p":{"type":"vec3","data":[[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0]]},"i":{"type":"u32","data":[0,1,2,0,2,3]}},
            "geometry":{"quad":{"attributes":{"POSITION":"p"},"indices":"i"}},
            "programs":{"rings":{"source":"struct Inputs {}; Closure surface(ShadingContext ctx,Inputs inputs) { Closure c={}; c.base_color=float3(frac(length(ctx.POSITION.xy)*8.),0.3,0.7); c.specular_roughness=0.3; return c; }"}},
            "materials":{"rings":{"program":"rings"}},
            "nodes":[{"type":"camera","translation":[0,0,4],"material":{"program":"std/camera","inputs":{"projection":"ortho","ortho_scale":2.5}}},
                {"type":"mesh","geometry":"quad","materials":["rings"]},
                {"type":"light","shape":"sun","energy":3},
                {"type":"light","shape":"environment","color":[0.2,0.3,0.4],"energy":1}]}))?;
        let render=|r:&Renderer,packets:bool|->Result<Vec<[f32;4]>> {
            let mut installed=r.install(scene.clone(),std::path::Path::new("."))?;
            assert!(installed.decoupled.as_ref().unwrap().materials>2);
            let mut frame=installed.create_frame_slot(r,crate::ReadbackPrecision::Float)?;
            let view=frame.view.decoupled.as_ref().unwrap();
            assert_eq!(view.packets,packets);
            if packets {assert!(view.bands>1);assert_ne!(73%view.band_rows,0);}
            let first=installed.render_frame(r,&mut frame,0.)?.linear_rgba.unwrap();
            let warm=installed.render_frame(r,&mut frame,0.)?.linear_rgba.unwrap();
            assert_eq!(bytemuck::cast_slice::<_,u32>(&first),bytemuck::cast_slice::<_,u32>(&warm));
            Ok(first)
        };
        r.camera_memory=u64::MAX;
        let expected=render(&r,false)?;
        r.camera_memory=8<<20;
        let actual=render(&r,true)?;
        assert_eq!(bytemuck::cast_slice::<_,u32>(&expected),bytemuck::cast_slice::<_,u32>(&actual));
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn incident_lighting_keeps_support_across_camera_packets() -> Result<()> {
        let mut renderer = crate::test_renderer()?;
        let mut document: serde_json::Value = serde_json::from_str(include_str!(
            "../../tests/fixtures/shadow-filter/near-blocker.json"
        ))?;
        document["render"]["resolution"] = serde_json::json!([96, 97]);
        document["render"]["settings"] = serde_json::json!({
            "integrator":"raster", "samples":8, "reflections":"environment",
            "shadow_method":"ray", "denoiser":{}, "filtering":"spatial_gather", "fast_gi":{"method":"ray"}
        });
        let scene = crate::test_scene(document, Path::new("."))?;
        let render = |renderer: &Renderer, packets: bool, split: bool| -> Result<Vec<[f32; 4]>> {
            let mut installed = renderer.install(scene.clone(), Path::new("."))?;
            let mut frame = installed.create_frame_slot(renderer, crate::ReadbackPrecision::Float)?;
            let view = frame.view.decoupled.as_ref().context("camera view")?;
            assert!(view.spatial_lighting);
            assert!(installed.plan.effects.ray_indirect);
            assert!(!installed.plan.effects.reflections);
            assert_eq!(view.packets, packets);
            assert_eq!(view.bands > 1, split);
            let rows = view.band_rows;
            let output = installed.render_frame(renderer, &mut frame, 0.)?;
            if let Some(dir) = std::env::var_os("VORK_TEST_OUTPUT") {
                let path = Path::new(&dir).join(format!("incident-{rows}-rows.png"));
                image::save_buffer(path, &output.rgba, 96, 97, image::ColorType::Rgba8)?;
            }
            output.linear_rgba.context("float incident readback")
        };
        renderer.camera_memory = u64::MAX;
        let whole = render(&renderer, false, false)?;
        renderer.evaluation_memory = Some(16 << 20);
        let shading = render(&renderer, false, true)?;
        crate::test_linear::assert_linear_eq(&whole, &shading);
        renderer.evaluation_memory = None;
        renderer.camera_memory = 8 << 20;
        let packets = render(&renderer, true, true)?;
        crate::test_linear::assert_linear_eq(&whole, &packets);
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn raster_tile_at_native_binding_edge_still_renders() -> Result<()> {
        let renderer=crate::test_renderer()?;
        let mut document:serde_json::Value=serde_json::from_str(include_str!("../../tests/fixtures/shadow-filter/near-blocker.json"))?;
        document["render"]["resolution"]=serde_json::json!([96,97]);
        document["render"]["settings"]=serde_json::json!({"integrator":"raster","samples":8,
            "reflections":"environment","shadow_method":"ray","denoiser":{}, "filtering":"spatial_gather","fast_gi":{"method":"ray"}});
        let scene=crate::test_scene(document,Path::new("."))?;
        let mut installed=renderer.install(scene,Path::new("."))?;
        // 512 KiB accepts one 8-row packet but excludes the 32-row filtered tile.
        CAMERA_BINDING_LIMIT.set(512<<10);
        let frame=installed.create_frame_slot(&renderer,crate::ReadbackPrecision::Float);
        CAMERA_BINDING_LIMIT.set(u64::MAX);
        let mut frame=frame?;
        let view=frame.view.decoupled.as_ref().context("camera view")?;
        assert!(view.packets && !view.spatial_lighting);
        let pixels=installed.render_frame(&renderer,&mut frame,0.)?.linear_rgba.context("float readback")?;
        assert_eq!(pixels.len(),96*97);
        assert!(pixels.iter().any(|p|p[0]>0.));
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn unfiltered_reflections_install_at_packet_binding_limit() -> Result<()> {
        reflection_packet_render(serde_json::Value::Null, 1 << 20)
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn denoised_reflections_packetize_when_metadata_exceeds_limit() -> Result<()> {
        reflection_packet_render(serde_json::json!({}), 2 << 20)
    }

    fn reflection_packet_render(denoiser: serde_json::Value, limit: u64) -> Result<()> {
        let renderer = crate::test_renderer()?;
        let mut document: serde_json::Value = serde_json::from_str(include_str!(
            "../../tests/fixtures/shadow-filter/near-blocker.json"
        ))?;
        document["render"]["resolution"] = serde_json::json!([96, 257]);
        document["render"]["settings"] = serde_json::json!({
            "integrator":"raster", "samples":8, "reflections":"ray",
            "shadow_method":"ray", "denoiser":denoiser, "filtering":"spatial_gather", "fast_gi":null
        });
        let scene = crate::test_scene(document, Path::new("."))?;
        CAMERA_BINDING_LIMIT.set(limit);
        let result = (|| -> Result<()> {
            let mut installed = renderer.install(scene, Path::new("."))?;
            let shape = installed.decoupled.as_ref().context("decoupled install")?
                .view_shape(&installed.plan, installed.reservations.visibility_pool);
            let limits = camera_limits(renderer.device.limits());
            assert!(shape.table_only && shape.reflections);
            assert!(check_view(&limits, [96, 257], 8, shape).is_err());
            check_packet_minimum(&limits, [96, 257], 8, shape)?;
            let mut frame = installed.create_frame_slot(&renderer, crate::ReadbackPrecision::Float)?;
            let view = frame.view.decoupled.as_ref().context("camera view")?;
            assert!(view.packets && !view.spatial_lighting);
            let output = installed.render_frame(&renderer, &mut frame, 0.)?;
            assert!(output.linear_rgba.context("float readback")?.iter().any(|p| p[0] > 0.));
            Ok(())
        })();
        CAMERA_BINDING_LIMIT.set(u64::MAX);
        result
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn spatial_reflections_require_completed_camera_rows() -> Result<()> {
        let mut r = crate::test_renderer()?;
        let temp = tempfile::tempdir()?;
        // A varying World is the only source. The black rough dielectric
        // suppresses diffuse lighting and keeps the reflection gather active.
        image::RgbImage::from_fn(128, 64, |x, y| {
            let bright = (x / 8 + y / 4) % 3 == 0;
            image::Rgb(if bright { [250, 180, 90] } else { [8, 16, 32] })
        }).save(temp.path().join("sky.png"))?;
        let scene = crate::test_scene(serde_json::json!({
            "version": 2,
            "composition": {"space":"3d", "view":{"program":"std/standard","inputs":{}}},
            "render": {"resolution":[96,97], "dither":false, "settings":{
                "integrator":"raster", "samples":8, "reflections":"ray", "denoiser":{}, "filtering":"spatial_gather", "fast_gi":null
            }},
            "materials": {"floor":{"inputs":{"base_color":[0,0,0],"specular_roughness":0.23}}},
            "images": {"sky":{"file":"sky.png","wrap_t":"clamp_to_edge"}},
            "nodes": [
                {"type":"camera","translation":[0,5,2],"target":[0,0,0]},
                {"type":"mesh","materials":["floor"],"geometry":{
                    "attributes":{"POSITION":{"type":"vec3","data":[[-3,0,-3],[3,0,-3],[-3,0,3],[3,0,3]]}},
                    "indices":{"type":"u32","data":[0,2,1,1,2,3]}
                }},
                {"type":"light","shape":"environment","visible_camera":false,
                    "material":{"program":"std/environment_image","inputs":{"image":{"image":"sky"}}}}
            ]
        }), temp.path())?;
        let render = |r: &Renderer, budget: &str| -> Result<Vec<[f32; 4]>> {
            let mut installed = r.install(scene.clone(), temp.path())?;
            let mut frame = installed.create_frame_slot(r, crate::ReadbackPrecision::Float)?;
            let view = frame.view.decoupled.as_ref().context("camera view")?;
            assert!(view.spatial_lighting, "fixture must run the spatial reflection gather");
            assert!(!view.packets, "reflectors may read any camera row");
            let output = installed.render_frame(r, &mut frame, 0.)?;
            if let Some(dir) = std::env::var_os("VORK_TEST_OUTPUT") {
                let path = Path::new(&dir).join(format!("rough-reflection-{budget}.png"));
                image::save_buffer(path, &output.rgba, 96, 97, image::ColorType::Rgba8)?;
            }
            output.linear_rgba.context("float reflection readback")
        };
        r.camera_memory = u64::MAX;
        let whole = render(&r, "full")?;
        r.camera_memory = 8 << 20;
        let packeted = render(&r, "small")?;
        let mut squared = 0.;
        let mut maximum = 0_f64;
        let mut energy = [0.; 2];
        for (whole, packeted) in whole.iter().zip(&packeted) {
            for channel in 0..3 {
                let a = f64::from(whole[channel]);
                let b = f64::from(packeted[channel]);
                let error = (a - b).abs();
                squared += error * error;
                maximum = maximum.max(error);
                energy[0] += a;
                energy[1] += b;
            }
        }
        assert!(energy[0] > 1., "fixture must have visible reflections");
        let rmse = (squared / (3 * whole.len()) as f64).sqrt();
        eprintln!("scene-linear RGB full vs small camera budget: RMSE {rmse:.9e}, max-abs {maximum:.9e}, RGB sums {energy:?}");
        crate::test_linear::assert_linear_eq(&whole, &packeted);
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn opaque_view_ignores_impossible_prior_overflow_and_preserves_frames() -> Result<()> {
        let mut r = crate::test_renderer()?;
        r.camera_memory=128<<20;
        let scene:Scene=vork_scene::v2::from_test_value(serde_json::json!({"version":2,
            "buffers":{"p":{"type":"vec3","data":[[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0]]},"i":{"type":"u32","data":[0,1,2,0,2,3]}},
            "geometry":{"quad":{"topology":"triangles","attributes":{"POSITION":"p"},"indices":"i"}},
            "materials":{"glow":{"inputs":{"base_weight":0.,"specular_weight":0.2,"emission_luminance":1.,"emission_color":[0.25,0.5,0.75]}}},
            "nodes":[{"type":"camera","translation":[0,0,5],"material":{"program":"std/camera","inputs":{"projection":"ortho","fit":"horizontal","ortho_scale":2.}}},{"type":"mesh","geometry":"quad","materials":["glow"]}],
            "composition":{"space":"3d","view":{"program":"std/standard","inputs":{}}},"render":{"dither":false,"resolution":[96,64],"settings":{"integrator":"raster","samples":8,"reflections":"environment","denoiser":null,"fast_gi":null}}
        }))?;
        let render=|reserved:u32|->Result<Vec<[f32;4]>> {
            let options=crate::InstallOptions {reservations:crate::Reservations {visibility_pool:reserved,..Default::default()},..Default::default()};
            let mut installed=r.install_with_options(scene.clone(),std::path::Path::new("."),options)?;
            let mut frame=installed.create_frame_slot(&r,crate::ReadbackPrecision::Float)?;
            let view=frame.view.decoupled.as_ref().unwrap();
            assert!(!view.packets);assert_eq!(view.bands,1);
            let first=installed.render_frame(&r,&mut frame,0.)?.linear_rgba.unwrap();
            crate::test_linear::assert_linear_eq(&first,&installed.render_frame(&r,&mut frame,0.)?.linear_rgba.unwrap());
            Ok(first)
        };
        crate::test_linear::assert_linear_eq(&render(0)?,&render(u32::MAX)?);
        Ok(())
    }

    #[test]
    fn glass_transport_parts_bound_samples_per_invocation_on_metal() {
        use wgpu::Backend::{Metal,Vulkan};
        for (samples,parts) in [(1,1),(2,2),(4,4),(16,4),(64,8)] {assert_eq!(super::transport_parts(samples,Metal),parts,"{samples}");}
        assert_eq!(super::transport_parts(64,Vulkan),1);
    }
    #[test]
    fn fragment_planes_follow_visibility_consumers() {
        let pixels=1920*1080;
        for samples in [1,8,64] {
            assert_eq!(super::fragment_list_bytes(pixels,samples,false,false),0);
            assert_eq!(super::fragment_list_bytes(pixels,samples,false,true),0);
            let heads=u64::from(samples.min(super::MERGE_BATCH))*pixels*4;
            assert_eq!(super::fragment_list_bytes(pixels,samples,true,false),heads);
            assert_eq!(super::fragment_list_bytes(pixels,samples,true,true),heads*2);
        }
    }

    use super::*;
    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn indirect_arguments_follow_live_requests_and_bound_each_dispatch()->Result<()> {
        let r = crate::test_renderer()?;
        let d=&r.device;let pipeline=indirect_arguments_pipeline(&r);
        let block=vork_slang::registry::CAMERA_INDIRECT_BLOCK;
        let group=vork_slang::registry::CAMERA_INDIRECT_GROUP;
        // Pure single-sample connections pack a word's worth of records; late
        // authored hooks retain the original per-record invocation bound.
        for sampled_block in [vork_slang::registry::CAMERA_INDIRECT_SAMPLE_BLOCK,block] {
            let centroid_capacity=2*block+17;let sampled_capacity=2*sampled_block+17;
            let capacity=centroid_capacity+sampled_capacity-1;
            let centroids=centroid_capacity.div_ceil(block);
            let blocks=centroids+sampled_capacity.div_ceil(sampled_block);let bytes=u64::from(blocks)*12;
            let mut header=[0u32;vork_slang::registry::CAMERA_INDIRECT_HEADER_WORDS as usize];header[vork_slang::registry::CAMERA_EVALUATION_CAPACITY as usize]=capacity;
            let allocator=gpu_memory::buffer_init(d,"argument-test allocator",bytemuck::cast_slice(&header),wgpu::BufferUsages::STORAGE|wgpu::BufferUsages::COPY_DST);
            let arguments=gpu_memory::buffer(d,&wgpu::BufferDescriptor {label:None,size:bytes,usage:wgpu::BufferUsages::STORAGE|wgpu::BufferUsages::COPY_SRC,mapped_at_creation:false});
            let read=gpu_memory::buffer(d,&wgpu::BufferDescriptor {label:None,size:bytes+4,usage:wgpu::BufferUsages::MAP_READ|wgpu::BufferUsages::COPY_DST,mapped_at_creation:false});
            let params=gpu_memory::buffer_init(d,"argument-test capacity",bytemuck::cast_slice(&[centroid_capacity,sampled_capacity,centroids,sampled_block]),wgpu::BufferUsages::UNIFORM);
            let errors=gpu_memory::buffer_init(d,"argument-test errors",bytemuck::cast_slice(&[0u32;4]),wgpu::BufferUsages::STORAGE|wgpu::BufferUsages::COPY_SRC|wgpu::BufferUsages::COPY_DST);
            let bind=d.create_bind_group(&wgpu::BindGroupDescriptor {label:None,layout:&pipeline.get_bind_group_layout(0),entries:&[entry(0,allocator.as_entire_binding()),entry(1,arguments.as_entire_binding()),entry(2,params.as_entire_binding()),entry(3,errors.as_entire_binding())]});
            // Include empty reuse, partial tails, each launch shortage, and a
            // combined storage shortage whose separate queues both fit.
            for centroid_count in [centroid_capacity+1,centroid_capacity,block+1,block,1,0] {
            for sampled_count in [sampled_capacity+1,sampled_capacity,sampled_block+1,sampled_block,1,0] {
                for (word, count) in [(vork_slang::registry::CAMERA_CENTROID_COUNT, centroid_count),
                    (vork_slang::registry::CAMERA_SAMPLED_COUNT, sampled_count)] {
                    r.queue.write_buffer(&allocator, 4 * u64::from(word), bytemuck::bytes_of(&count));
                }
                r.queue.write_buffer(&errors,12,bytemuck::bytes_of(&0u32));
                let mut encoder=d.create_command_encoder(&Default::default());
                {let mut pass=encoder.begin_compute_pass(&Default::default());pass.set_pipeline(pipeline);pass.set_bind_group(0,&bind,&[]);pass.dispatch_workgroups(blocks.div_ceil(group),1,1);}
                encoder.copy_buffer_to_buffer(&arguments,0,&read,0,bytes);
                encoder.copy_buffer_to_buffer(&errors,12,&read,bytes,4);
                let submission=r.queue.submit([encoder.finish()]);
                let(tx,rx)=std::sync::mpsc::channel();read.map_async(wgpu::MapMode::Read,..,move|v|{let _=tx.send(v);});r.wait(Some(submission))?;rx.recv()??;
                let mapped=read.get_mapped_range(..);let values:&[u32]=bytemuck::cast_slice(&mapped);
                let storage_short=centroid_count+sampled_count>capacity;
                let incomplete=storage_short || centroid_count>centroid_capacity || sampled_count>sampled_capacity;
                let mut covered=[0u32;2];
                for i in 0..blocks {
                    let sampled=i>=centroids;let lane=usize::from(sampled);
                    let width=if sampled {sampled_block} else {block};
                    let first=if sampled {i-centroids} else {i};
                    let count=if incomplete {0} else if sampled {sampled_count} else {centroid_count};
                    let records=count.saturating_sub(first*width).min(width);
                    assert_eq!(&values[(i*3) as usize..(i*3+3) as usize],&[records.div_ceil(group),1,1]);
                    assert!(values[(i*3) as usize]*group<=width);
                    covered[lane]+=records;
                }
                assert_eq!(covered,if incomplete {[0,0]} else {[centroid_count,sampled_count]});
                let demand=if !incomplete {0} else if storage_short {centroid_count+sampled_count} else {centroid_count.max(sampled_count)};
                assert_eq!(values[blocks as usize*3],demand);
                drop(mapped);read.unmap();
            }
            }
        }
        r.errors.check()?;Ok(())
    }

    #[test]
    fn receiver_diffusion_fits_independent_storage_bindings() {
        let limits=wgpu::Limits {max_storage_buffer_binding_size:(1<<31)-4,max_buffer_size:1<<31,..Default::default()};
        let shape=ViewShape {mesh_corners:None,transparent:true,diffusion:true,reflections:false,screen_refraction:true,boundaries:0,table_only:true,reserved:0};
        let bytes=check_view(&limits,[3840,2160],1,shape).unwrap()[2];
        assert!(bytes*2>limits.max_storage_buffer_binding_size);
    }
    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn invisible_textured_front_preserves_rear_sample_evaluation() -> Result<()> {
        let r = crate::test_renderer()?;
        let temp=std::env::temp_dir().join(format!("vork-zero-front-{}",std::process::id()));
        std::fs::create_dir_all(&temp)?;
        image::RgbaImage::from_fn(64,64,|x,y| {
            let n=(x+y*64).wrapping_mul(1664525).wrapping_add(1013904223);
            image::Rgba([(n>>24) as u8,(n>>16) as u8,(n>>8) as u8,255])
        }).save(temp.join("noise.png"))?;
        for (name,alpha) in [("zero",0),("one",255)] {
            image::RgbaImage::from_pixel(8,8,image::Rgba([255,255,255,alpha])).save(temp.join(format!("{name}.png")))?;
        }
        let mut value=serde_json::json!({"version":2,
            "render":{"resolution":[64,64],"settings":{"integrator":"raster","samples":8}},
            "buffers":{"p":{"type":"vec3","data":[[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0]]},
                "uv":{"type":"vec2","data":[[0.013,0.023],[1.013,0.023],[1.013,1.023],[0.013,1.023]]},
                "i":{"type":"u32","data":[0,1,2,0,2,3]}},
            "geometry":{"quad":{"topology":"triangles","attributes":{"POSITION":"p","TEXCOORD_0":"uv"},"indices":"i"}},
            "images":{"noise":{"file":"noise.png"},"zero":{"file":"zero.png","color_space":"Non-Color"},"one":{"file":"one.png","color_space":"Non-Color"}},
            "programs":{"textured":{"source":"import vork; import std.texture; struct Inputs {Image alpha; Image emission_color; float geometry_opacity=1.;float base_weight=0.;float specular_weight=0.;float emission_luminance=0.;}; Closure surface(ShadingContext ctx,Inputs p) {let f=texture_footprint(ctx.TEXCOORD_0,ctx.duv_dx[0],ctx.duv_dy[0],ctx);Closure c={};c.base_weight=p.base_weight;c.specular_weight=p.specular_weight;c.emission_luminance=p.emission_luminance;c.emission_color=texture_sample(p.emission_color,f,ctx).rgb;c.geometry_opacity=p.geometry_opacity*texture_sample(p.alpha,f,ctx).a;return c;}"}},
            "materials":{"rear":{"program":"textured","inputs":{"base_weight":0,"specular_weight":0,"emission_luminance":1,"emission_color":{"image":"noise"}}},
                "front":{"program":"textured","opacity":"transmittance","inputs":{"alpha":{"image":"zero"}}}},
            "nodes":[{"type":"camera","translation":[0,0,3],"material":{"program":"std/camera","inputs":{"projection":"ortho","ortho_scale":2}}},
                {"type":"mesh","geometry":"quad","materials":["rear"]},
                {"type":"mesh","geometry":"quad","materials":["front"],"translation":[0,0,0.1]}]});
        let render=|value:serde_json::Value| -> Result<Vec<[f32;4]>> {
            let mut installed=r.install(vork_scene::v2::from_test_value(value)?,&temp)?;
            let mut frame=installed.create_frame_slot(&r,crate::ReadbackPrecision::Float)?;
            Ok(installed.render_frame(&r,&mut frame,0.)?.linear_rgba.unwrap())
        };
        // A rejected rear must not change the foreground's texture footprint
        // or switch it from centroid filtering to sample shading.
        let mut behind=value.clone();
        behind["materials"]["rear"]["opacity"]=serde_json::json!("transmittance");
        behind["materials"]["rear"]["inputs"]["geometry_opacity"]=serde_json::json!(0.5);
        behind["nodes"][2]["translation"]=serde_json::json!([0,0,-0.1]);
        let with_invisible_rear=render(behind.clone())?;
        behind["nodes"].as_array_mut().unwrap().pop();
        crate::test_linear::assert_linear_eq(&with_invisible_rear,&render(behind)?);
        for zero_first in [false,true] {
            let mut coplanar=value.clone();
            coplanar["nodes"][2]["translation"]=serde_json::json!([0,0,0]);
            coplanar["materials"]["rear"]["opacity"]=serde_json::json!("transmittance");
            coplanar["materials"]["rear"]["inputs"]["geometry_opacity"]=serde_json::json!(0.5);
            if zero_first {coplanar["nodes"].as_array_mut().unwrap().swap(1,2);}
            let actual=render(coplanar.clone())?;
            coplanar["nodes"].as_array_mut().unwrap().remove(if zero_first {1} else {2});
            if zero_first {
                // An alpha-one map forces sample shading independently of the
                // discarded coplanar front, while preserving 0.5 coverage.
                coplanar["materials"]["rear"]["inputs"]["alpha"]=serde_json::json!({"image":"one"});
            }
            crate::test_linear::assert_linear_eq(&actual,&render(coplanar)?);
        }
        let rejected=render(value.clone())?;
        // An alpha-one textured rear independently forces the same per-sample
        // evaluations, without relying on the invisible front's metadata.
        value["nodes"].as_array_mut().unwrap().pop();
        value["materials"]["rear"]["opacity"]=serde_json::json!("transmittance");
        value["materials"]["rear"]["inputs"]["alpha"]=serde_json::json!({"image":"one"});
        let reference=render(value)?;
        std::fs::remove_dir_all(&temp)?;
        crate::test_linear::assert_linear_eq(&rejected,&reference);
        Ok(())
    }
    #[test]
    fn reflection_fields_split_at_the_allocation_limit() {
        let field=132_710_400;
        let per=reflection_fields_per_buffer(field,2_147_483_647);
        assert_eq!(per,16);
        assert!(field*u64::from(per)<=2_147_483_647);
        assert_eq!(VISIBILITY_REFLECTION_WORDS.div_ceil(per),2);
        assert_eq!(reflection_fields_per_buffer(field,200<<20),1);
    }

    #[test]
    fn reflection_allocation_limit_explains_recovery() {
        let limits=wgpu::Limits {max_storage_buffer_binding_size:1<<30,max_buffer_size:1<<30,..Default::default()};
        let shape=ViewShape {mesh_corners:None,transparent:true,diffusion:false,reflections:true,screen_refraction:true,boundaries:0,table_only:true,reserved:0};
        assert!(!packet_eligible(shape,32,false));
        let fields=check_view(&limits,[2000,1333],32,shape).unwrap();
        assert!(fields[3]*u64::from(VISIBILITY_REFLECTION_WORDS)>limits.max_buffer_size);
        let per=reflection_fields_per_buffer(fields[3],limits.max_buffer_size);
        assert!(fields[3]*u64::from(per)<=limits.max_buffer_size);
        // Separate allocations cannot rescue an individual oversized field.
        let direct=ViewShape {transparent:false,screen_refraction:false,..shape};
        let small=wgpu::Limits {max_buffer_size:16<<20,..limits};
        let error=check_view(&small,[3840,2160],1,direct).unwrap_err().to_string();
        for text in ["reflection record field","33177600 bytes","16777216 bytes","reduce the rendered resolution"] {
            assert!(error.contains(text),"missing {text:?}: {error}");
        }
        check_view(&small,[320,240],1,direct).unwrap();
    }

    #[test]
    fn overflow_estimate_fits_all_bindings_and_measured_demand_is_mandatory() {
        let limits = wgpu::Limits {max_storage_buffer_binding_size:1<<29,max_buffer_size:1<<40,..Default::default()};
        let extent = [1920,1080];
        let shape = ViewShape {mesh_corners:None,transparent:false,diffusion:false,reflections:false,screen_refraction:false,boundaries:0,table_only:true,reserved:0};
        let simple = ViewShape {mesh_corners:Some(6),..shape};
        assert!(visibility_pool(&limits, simple, extent, 8) < 64);
        assert_eq!(visibility_pool(&limits, ViewShape {reserved:1024,..simple}, extent, 8), 1024);
        let prior = ViewShape {reserved:u32::MAX,..shape};
        assert_eq!(visibility_pool(&limits, prior, extent, VISIBILITY_SLOTS), 0);
        assert_eq!(visibility_pool(&limits, prior, extent, VISIBILITY_SLOTS + 1), 1920*1080);
        let pool = visibility_pool(&limits, shape, extent, 64);
        assert!(pool >= 1920*1080);
        assert!(pool < 5*1920*1080);
        assert!(check_view(&limits, extent, 64, shape).unwrap()[1] <= 1<<29);
        let wide = [32,32];
        assert!(visibility_pool(&limits, shape, wide, 64) >= 1088);
        // A measured demand larger than the hint still fits on a generous device.
        let generous = wgpu::Limits {max_storage_buffer_binding_size:1<<31,max_buffer_size:1<<40,..Default::default()};
        let measured = ViewShape {reserved:6*1920*1080,..shape};
        assert_eq!(visibility_pool(&generous, measured, extent, 64),u64::from(measured.reserved).next_power_of_two());
        check_view(&generous, extent, 64, measured).unwrap();
        // max_buffer_size constrains the same calculation as the binding limit.
        let buffer_limited = wgpu::Limits {max_storage_buffer_binding_size:1<<31,max_buffer_size:1<<29,..Default::default()};
        assert_eq!(check_view(&limits, extent, 64, shape).unwrap(),check_view(&buffer_limited, extent, 64, shape).unwrap());
        // Reflection records are field bindings, so their combined allocation
        // may exceed one binding without refusing the view.
        let reflected = ViewShape {reflections:true,..shape};
        let fields=check_view(&limits, [3840,2160], 1, reflected).unwrap();
        assert!(fields[3]*u64::from(VISIBILITY_REFLECTION_WORDS)>limits.max_storage_buffer_binding_size);
        assert!(fields[3]<=limits.max_storage_buffer_binding_size);
        let l4=wgpu::Limits {max_storage_buffer_binding_size:(1<<31)-4,..limits.clone()};
        check_view(&l4,[3840,2160],64,reflected).unwrap();
        for shape in [shape, ViewShape {diffusion:true,screen_refraction:true,..shape}, ViewShape {reflections:true,..shape}] {
            let extent = [1280,720];
            let pool = visibility_pool(&limits, shape, extent, 64);
            assert!(pool > 0);
            check_view(&limits, extent, 64, shape).unwrap();
            let demand = ViewShape {reserved:pool as u32 + 1,..shape};
            if pool < 5*1280*720 {
                assert!(check_view(&limits, extent, 64, demand).is_err());
            }
            let demand = ViewShape {reserved:20_000_000,..shape};
            assert_eq!(visibility_pool(&limits, demand, extent, 64),20_000_000);
            assert!(check_view(&limits, extent, 64, demand).is_err());
        }
    }
    #[test]
    fn oversized_frames_fail_at_install_with_the_limit_and_what_fits() {
        // Junk Shop at 4K/64 on an L4: transparent per-sample metadata needed 3.36 GB
        // against the 2 GiB storage binding, found only when the first frame was created.
        let limits=wgpu::Limits {max_storage_buffer_binding_size:(1<<31)-4,max_buffer_size:1<<40,..Default::default()};
        let shape=ViewShape {mesh_corners:None,transparent:true,diffusion:false,reflections:false,screen_refraction:false,boundaries:0,table_only:true,reserved:0};
        let check=|extent,samples| check_view(&limits,extent,samples,shape);
        let error=check([3840,2160],64).unwrap_err().to_string();
        assert!(error.contains("camera evaluation metadata") && error.contains("requested ")
            && error.contains("vork help limits") && error.contains("3840x2160 with 64 samples")
            && error.contains("max_storage_buffer_binding_size=2147483644"),"{error}");
        let samples:u32=error.split("camera budget ceiling at this extent=").nth(1).unwrap().split(' ').next().unwrap().parse().unwrap();
        let [w,h]:[u32;2]=error.split("resolution to ").nth(1).unwrap().split(' ').next().unwrap()
            .split('x').map(|n|n.parse().unwrap()).collect::<Vec<_>>().try_into().unwrap();
        assert!(!error.contains("settings.samples") && error.contains("request at most"), "{error}");
        let draft = vork_scene::Profile::load("std/draft").unwrap().resolve(&Default::default()).unwrap();
        check([3840,2160], draft.samples).unwrap();
        // The internal ceiling and advised resolution fit; one more sample does not.
        check([3840,2160],samples).unwrap();
        assert!(check([3840,2160],samples+1).is_err());
        check([w,h],64).unwrap();
        assert!(w<3840 && h<2160 && (w*2160).abs_diff(h*3840)<=3840);
        check([1920,1080],64).unwrap();
        // Remedies hold for every binding: with a 512 MiB limit the slots fail
        // first, and the advised resolution must also fit the larger metadata.
        let small=wgpu::Limits {max_storage_buffer_binding_size:1<<29,max_buffer_size:1<<40,..Default::default()};
        let error=check_view(&small,[3840,2160],64,shape).unwrap_err().to_string();
        let [w,h]:[u32;2]=error.split("resolution to ").nth(1).unwrap().split(' ').next().unwrap()
            .split('x').map(|n|n.parse().unwrap()).collect::<Vec<_>>().try_into().unwrap();
        check_view(&small,[w,h],64,shape).unwrap();
        // Compact one-sample program metadata fits 4K, but remains bounded by the binding limit.
        let programs=ViewShape {mesh_corners:None,transparent:false,diffusion:false,reflections:false,screen_refraction:false,boundaries:0,table_only:false,reserved:0};
        check_view(&small,[3840,2160],1,programs).unwrap();
        check_view(&small,[7680,4320],1,programs).unwrap();
        assert!(check_view(&small,[15360,8640],1,programs).unwrap_err().to_string().contains("camera evaluation metadata"));
        check_view(&small,[3840,2160],1,ViewShape {table_only:true,..programs}).unwrap();
    }
    #[test]
    fn transparent_single_sample_camera_fits_lavapipe_at_1080p() {
        let limits = wgpu::Limits { max_storage_buffer_binding_size: 128 << 20, ..Default::default() };
        let shape = ViewShape { mesh_corners: None, transparent: true, diffusion: false,
            reflections: false, screen_refraction: true, boundaries: 2, table_only: false, reserved: 0 };
        check_view(&limits, [1920, 1080], 1, shape).unwrap();
    }
    #[test]
    fn evaluation_budget_is_the_band_target_within_device_limits() {
        // Metal: 4 GiB bindings and a 96 GiB working set; L4: 2 GiB bindings, 23 GiB.
        let metal=wgpu::Limits {max_storage_buffer_binding_size:(1<<32)-4,max_buffer_size:1<<40,..Default::default()};
        let l4=wgpu::Limits {max_storage_buffer_binding_size:(1<<31)-1,max_buffer_size:1<<40,..Default::default()};
        for (limits,memory) in [(&metal,96u64<<30),(&l4,23<<30)] {
            assert_eq!(evaluation_budget(limits,memory,2,0),EVALUATION_BAND_RECORDS,"the target, not the device, sizes a band");
        }
        // One binding of 128-byte records, and a small GPU's memory share, bound it.
        let gib=wgpu::Limits {max_storage_buffer_binding_size:1<<30,..l4.clone()};
        assert_eq!(evaluation_budget(&gib,23<<30,8,0),(1u64<<30)/128);
        assert_eq!(evaluation_budget(&l4,4<<30,8,0),(4u64<<30)/EVALUATION_MEMORY_SHARE/128);
    }
    #[test]
    fn per_sample_evaluations_start_within_the_band_budget() {
        // L4, 1080p, 64 samples, transparent per-sample content, 128 B/record.
        let limits=wgpu::Limits {max_storage_buffer_binding_size:(1<<31)-1,max_buffer_size:1<<40,..Default::default()};
        let budget=evaluation_budget(&limits,23<<30,8,0);
        let pixels=1920u64*1080;
        let slots=pixels*u64::from(VISIBILITY_SLOTS)+pixels;
        let estimate=per_sample_evaluation_estimate(pixels,64,true);
        assert!(estimate >= pixels*64*2, "a sampled front and its sampled receiver");
        assert!(per_sample_evaluation_estimate(pixels,64,false) < pixels*64*2);
        // Bands split the content with headroom; a full band's share fits the budget.
        let (bands,rows)=shading_bands(estimate,budget,1080);
        let share=(estimate*u64::from(rows)).div_ceil(1080);
        assert!(share<=budget,"{bands} bands of {rows} rows");
        assert_eq!(evaluation_capacity(slots,share,0,budget),slots.max(share));
        // Reported demand is always reserved; power-of-two headroom only within the budget.
        assert_eq!(evaluation_capacity(slots,0,budget+1,budget),budget+1);
        assert_eq!(evaluation_capacity(0,0,1000,budget),1024);
        assert_eq!(evaluation_capacity(slots,0,0,budget),slots);
    }
    #[test]
    fn shading_bands_split_records_beyond_the_budget_into_tile_rows() {
        assert_eq!(shading_bands(100,1000,1080),(1,1080));
        // The ocean at 64 samples: 155M records over a 16.7M-record binding.
        let (bands,rows)=shading_bands(155_271_662,((1u64<<31)-1)/128,1080);
        assert_eq!((bands,rows),(11,104));
        // A full band's share of the records stays within the budget, and the
        // bands tile the rows.
        for height in [1080,25,7] {
            for wanted in 1..=height/TILE {
                let (bands,rows)=shading_bands(u64::from(wanted)*1000,1000,height);
                assert!(rows*wanted<=height && (rows%TILE==0 || rows==height) && (bands-1)*rows<height && bands*rows>=height,"{height} {wanted}");
            }
        }
        assert_eq!(shading_bands(2000,1000,25),(4,8),"a 25-row view splits below 16-row bands");
        // Demand beyond one record per tile row still ends at one tile row per band.
        assert_eq!(shading_bands(u64::MAX,1,20),(3,8));
    }
    #[test]
    fn dielectric_occupancy_sizes_bands_independently_of_evaluations()->Result<()> {
        let metal=wgpu::Limits {max_storage_buffer_binding_size:(1<<32)-4,max_buffer_size:1<<40,..Default::default()};
        let extent=[1920,1080];let samples=64;
        // Constant table glass needs no per-sample evaluation bands. Even a
        // single active solid's full-frame containment exceeds Metal's binding.
        let shape=ViewShape {mesh_corners:None,transparent:true,diffusion:false,reflections:false,screen_refraction:false,table_only:true,boundaries:1,reserved:0};
        for limits in [metal.clone(),wgpu::Limits {max_buffer_size:1<<31,..metal}] {
            let row=occupancy_row_bytes(extent[0],samples,shape.boundaries);
            let sizes=check_view(&limits,extent,samples,shape)?;
            let metadata=sizes[1]-row*u64::from(TILE);
            let limit=limits.max_storage_buffer_binding_size.min(limits.max_buffer_size);
            assert!(metadata+row*u64::from(extent[1])>limit);
            let (bands,rows)=occupancy_bands(&limits,96<<30,metadata,row,extent[1],extent[1])?;
            assert!(bands>1 && rows%TILE==0);
            assert!(metadata+row*u64::from(rows)<=limit);
            assert!((bands-1)*rows<extent[1] && bands*rows>=extent[1]);
            // An already smaller evaluation band is preserved.
            assert_eq!(occupancy_bands(&limits,96<<30,metadata,row,1080,8)?,(135,8));
        }
        let limits=wgpu::Limits {max_storage_buffer_binding_size:1024,max_buffer_size:1024,..Default::default()};
        assert_eq!(occupancy_bands(&limits,u64::MAX,512,64,25,25)?,(4,8));
        assert_eq!(occupancy_bands(&limits,0,512,64,7,7)?,(1,7));
        assert!(occupancy_bands(&limits,u64::MAX,513,64,25,25).unwrap_err().to_string().contains("one tile row"));
        assert_eq!(occupancy_bands(&limits,0,512,0,25,25)?,(1,25));
        Ok(())
    }
    #[test]
    fn dielectric_occupancy_allocation_matches_the_retained_kernel_capacity() {
        let inline=crate::passes::path::INLINE_BOUNDARIES;
        for boundaries in [0,1,inline,inline+1,32,u32::MAX] {
            assert_eq!(occupancy_row_bytes(640,16,boundaries),occupancy_row_bytes(640,16,crate::passes::path::kernel_boundaries(boundaries)));
        }
    }
    #[test]
    fn dielectric_occupancy_keeps_room_beside_the_visibility_pool()->Result<()> {
        let limits=wgpu::Limits {max_storage_buffer_binding_size:128<<20,max_buffer_size:128<<20,..Default::default()};
        let shape=ViewShape {mesh_corners:None,transparent:true,diffusion:false,reflections:false,screen_refraction:false,table_only:true,boundaries:32,reserved:0};
        let extent=[640,360];let samples=16;
        let pool=visibility_pool(&limits,shape,extent,samples);
        let sizes=check_view(&limits,extent,samples,shape)?;
        let row=occupancy_row_bytes(extent[0],samples,shape.boundaries);
        let metadata=sizes[1]-row*u64::from(TILE);
        let (_,rows)=occupancy_bands(&limits,u64::MAX,metadata,row,extent[1],extent[1])?;
        assert!(metadata+row*u64::from(rows)<=limits.max_storage_buffer_binding_size);
        let bare=ViewShape {boundaries:0,..shape};
        assert!(pool<=visibility_pool(&limits,bare,extent,samples));
        // Eight retained descriptors fit the generous fixture without reducing
        // its pool. Also test actual pressure: permit exactly the bare view's
        // full metadata binding, so occupancy must reclaim speculative space.
        let tight_bytes=check_view(&limits,extent,samples,bare)?[1];
        let tight=wgpu::Limits {max_storage_buffer_binding_size:tight_bytes,max_buffer_size:tight_bytes,..limits};
        let tight_pool=visibility_pool(&tight,shape,extent,samples);
        assert!(tight_pool<visibility_pool(&tight,bare,extent,samples));
        let tight_sizes=check_view(&tight,extent,samples,shape)?;
        let tight_metadata=tight_sizes[1]-row*u64::from(TILE);
        let (_,tight_rows)=occupancy_bands(&tight,u64::MAX,tight_metadata,row,extent[1],extent[1])?;
        assert!(tight_metadata+row*u64::from(tight_rows)<=tight_bytes);
        Ok(())
    }
    /// Force containment alone to split table-glass shading; compare all rows,
    /// including a short final band and camera origins inside a tinted solid.
    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn dielectric_occupancy_bands_preserve_camera_transport()->Result<()> {
        let mut r = crate::test_renderer()?;
        if !r.device.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY) {return Ok(());}
        let root=std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
        let mut input=vork_scene::v2::with_test_settings(include_str!("../../tests/fixtures/analytic.json"),include_str!("../../tests/presets/analytic-7fefd52a.json"))?;
        input["animation"]=serde_json::json!([]);
        input["render"]=serde_json::json!({"resolution":[24,25],"background":"environment","settings":{
            "integrator":"raster","refraction":"ray","reflections":"environment","samples":4,"denoiser":null}});
        input["materials"]=serde_json::json!({"glass":{"inputs":{"transmission_weight":1,"specular_weight":0,"specular_ior":1,
            "specular_roughness":0,"transmission_color":[0.25,0.5,1],"transmission_depth":1}}});
        input["nodes"]=serde_json::json!([
            {"type":"camera","translation":[0,0,0],"material":{"program":"std/camera","inputs":{"projection":"ortho","ortho_scale":0.2,"clip_start":0.2}}},
            {"type":"mesh","geometry":"shape_box","materials":["glass"]},
            {"type":"light","shape":"environment","color":[1,1,1],"energy":1}]);
        let scene:Scene=vork_scene::v2::from_test_value(input)?;
        let render=|r:&Renderer|->Result<(u32,Vec<[f32;4]>)> {
            let mut installed=r.install(scene.clone(),&root)?;
            let mut frame=installed.create_frame_slot(r,crate::ReadbackPrecision::Float)?;
            let output=installed.render_frame(r,&mut frame,0.)?;
            Ok((frame.view.decoupled.as_ref().unwrap().bands,output.linear_rgba.unwrap()))
        };
        let (one,expected)=render(&r)?;assert_eq!(one,1);
        assert!(expected.iter().all(|p|p[0]>0. && p[0]<p[1] && p[1]<p[2]),"camera containment must tint every row");
        r.evaluation_memory=Some(occupancy_row_bytes(24,4,1)*u64::from(TILE)*EVALUATION_MEMORY_SHARE);
        let (bands,actual)=render(&r)?;
        assert_eq!(bands,4);crate::test_linear::assert_linear_eq(&actual,&expected);
        Ok(())
    }
    #[cfg(all(test, vork_private_tests))]
    include!("decoupled_dielectric_occupancy_bands_preserve_mixed_glass_scene_private.rs");
    /// Per-sample program and blended shading at 96x64, 8 samples.
    #[cfg(vork_private_tests)]
    fn program_transparency() -> Result<(Scene,std::path::PathBuf)> {
        let root=std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples");
        let mut scene=crate::load_test_fixture(&root.join("program-transparency.json"), include_str!("../../tests/presets/program-transparency-874d5753.json"))?;
        scene.render.resolution=[96,64];scene.render.settings.samples=8;
        Ok((scene,root))
    }
    /// Per-sample program and blended shading split into bands reproduces the
    /// one-band linear image within float noise: each band classifies, evaluates and composes its rows.
    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    #[cfg(vork_private_tests)]
    fn shading_bands_reproduce_the_single_band_image() -> Result<()> {
        let mut r = crate::test_renderer()?;
        let (scene,root)=program_transparency()?;
        let render=|r:&Renderer| -> Result<(u32,Vec<[f32;4]>)> {
            let mut installed=r.install(scene.clone(),&root)?;
            let mut frame=installed.create_frame_slot(r,crate::ReadbackPrecision::Float)?;
            let output=installed.render_frame(r,&mut frame,0.5)?;
            Ok((frame.view.decoupled.as_ref().unwrap().bands,output.linear_rgba.unwrap()))
        };
        let (one,expected)=render(&r)?;
        assert_eq!(one,1);
        // A device budget of a quarter of the per-sample records (128 B each).
        r.evaluation_memory=Some(96*64*8/4*128*EVALUATION_MEMORY_SHARE);
        let (bands,banded)=render(&r)?;
        assert!(bands>=3,"{bands} bands");
        crate::test_linear::assert_linear_eq(&expected,&banded);
        Ok(())
    }
    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn sampled_transparent_front_and_receiver_fit_the_first_submission() -> Result<()> {
        let r = crate::test_renderer()?;
        let scene = vork_scene::v2::from_test_value(serde_json::json!({
            "version":2, "render":{"resolution":[32,32],"settings":{"integrator":"raster","samples":8,"fast_gi":null}},
            "buffers":{"p":{"type":"vec3","data":[[-8,-8,0],[8,-8,0],[0,8,0]]}},
            "geometry":{"face":{"attributes":{"POSITION":"p"}}},
            "programs":{"paint":{"source":"struct Inputs {float opacity = 1.;}; Closure surface(ShadingContext ctx, Inputs i) { Closure c={}; c.base_color=float3(.5); c.geometry_opacity=i.opacity; return c; }"}},
            "materials":{"rear":{"program":"paint"},"front":{"program":"paint","opacity":"transmittance","inputs":{"opacity":0.5}}},
            "nodes":[{"type":"camera","translation":[0,0,4],"material":{"program":"std/camera","inputs":{"projection":"ortho","ortho_scale":2}}},
                     {"type":"mesh","geometry":"face","materials":["rear"]},
                     {"type":"mesh","geometry":"face","materials":["front"],"translation":[0,0,1]}]
        }))?;
        let mut installed = r.install(scene, std::path::Path::new("."))?;
        // Isolate evaluation capacity from the independent fragment-list reservation.
        installed.reservations.transparent_fragments = 32 * 32 * 8;
        let mut frame = installed.create_frame_slot(&r, crate::ReadbackPrecision::Float)?;
        frame.submit(&installed, &r, 0.)?;
        frame.collect(&r)?;
        Ok(())
    }
    /// Constant table glass has visibility-dependent per-sample work even when
    /// refraction uses rays. Its first submission must already budget that work.
    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn table_transparency_reserves_samples_before_first_submission() -> Result<()> {
        let mut r = crate::test_renderer()?;
        let scene:Scene=vork_scene::v2::from_test_value(serde_json::json!({"version":2,
            "render":{"resolution":[96,64],"settings":{"integrator":"raster","samples":32,"refraction":"ray",
                "probes":{"gi_diffuse_bounces":1,"volume":{"resolution_x":1,"resolution_y":1,"resolution_z":1,"rays_per_probe":32}}}},
            "buffers":{"p":{"type":"vec3","data":[[-1,-1,0],[1,-1,0],[0,1,0]]}},
            "geometry":{"triangle":{"attributes":{"POSITION":"p"}}},
            "materials":{"glass":{"inputs":{"transmission_weight":1,"geometry_thin_walled":true,"specular_roughness":0.1}}},
            "nodes":[{"type":"camera","translation":[0,0,4],"material":{"program":"std/camera","inputs":{"projection":"ortho","ortho_scale":1.5}}},
                {"type":"mesh","geometry":"triangle","materials":["glass"]},
                {"type":"mesh","geometry":"triangle","translation":[0,0,-1],"scale":[2,2,1]},
                {"type":"light","shape":"sun","energy":3}]}))?;
        let render=|r:&Renderer|->Result<(u32,Vec<[f32;4]>)> {
            let installed=r.install(scene.clone(),std::path::Path::new("."))?;
            assert_eq!(installed.decoupled.as_ref().unwrap().materials,2,"table materials only");
            assert!(installed.decoupled.as_ref().unwrap().per_sample);
            let mut frame=installed.create_frame_slot(r,crate::ReadbackPrecision::Float)?;
            let view=frame.view.decoupled.as_ref().unwrap();
            let bands=view.bands;
            frame.submit(&installed,r,0.)?;
            Ok((bands,frame.collect(r)?.linear_rgba.unwrap()))
        };
        let (one,expected)=render(&r)?;
        assert_eq!(one,1);
        r.evaluation_memory=Some(96*64*32/4*128*EVALUATION_MEMORY_SHARE);
        let (bands,actual)=render(&r)?;
        assert!(bands>1,"sample capacity must split table glass into bands");
        crate::test_linear::assert_linear_eq(&expected,&actual);
        Ok(())
    }
    /// A frame whose evaluations overflow the view's estimate redoes with the
    /// reported demand, destroys the outgrown storage, and keeps its pixels.
    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    #[cfg(vork_private_tests)]
    fn evaluation_overflow_redoes_and_destroys_the_outgrown_storage() -> Result<()> {
        let mut r = crate::test_renderer()?;
        let (scene,root)=program_transparency()?;
        let expected={
            let mut installed=r.install(scene.clone(),&root)?;
            let mut frame=installed.create_frame_slot(&r,crate::ReadbackPrecision::Float)?;
            installed.render_frame(&r,&mut frame,0.5)?.linear_rgba.unwrap()
        };
        // An estimate of one evaluation reserves only the slots; the per-sample
        // evaluations of 8 samples overflow them.
        r.evaluation_estimate=Some(1);
        let mut installed=r.install(scene,&root)?;
        let mut frame=installed.create_frame_slot(&r,crate::ReadbackPrecision::Float)?;
        let error=frame.submit(&installed,&r,0.5).and_then(|()|frame.collect(&r)).err().context("the estimate must overflow")?;
        let demand=error.downcast_ref::<crate::FrameRedo>().context("an overflow redoes the frame")?.0;
        assert!(demand.shading_evaluations>0);
        let replaced=frame.view.decoupled.as_ref().context("decoupled view")?.evaluation_bins.clone();
        assert_eq!(installed.redo_frame(&r,std::slice::from_mut(&mut frame),demand,0)?,1);
        // The replaced generation's storage was destroyed, not left to its last handle.
        let scope=r.device.push_error_scope(wgpu::ErrorFilter::Validation);
        r.queue.write_buffer(&replaced,0,&[0;4]);
        r.queue.submit([]);
        assert!(pollster::block_on(scope.pop()).is_some(),"the replaced material bins are still allocated");
        let output=installed.render_frame(&r,&mut frame,0.5)?;
        crate::test_linear::assert_linear_eq(output.linear_rgba.as_ref().unwrap(),&expected);
        Ok(())
    }
    /// Recovery preserves an accepted successor's pixels and GPU-only fence,
    /// but releases the saved result when a different request uses that slot.
    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    #[cfg(vork_private_tests)]
    fn recovery_retains_an_accepted_queued_exposure() -> Result<()> {
        let mut r = crate::test_renderer()?;
        let (scene, root) = program_transparency()?;
        let mut installed = r.install(scene, &root)?;
        let good = installed.create_frame_slot(&r, crate::ReadbackPrecision::Float)?;
        r.evaluation_estimate = Some(1);
        let bad = installed.create_frame_slot(&r, crate::ReadbackPrecision::Float)?;
        let mut slots = [bad, good];
        slots[0].submit(&installed, &r, 0.5)?;
        slots[1].submit(&installed, &r, 0.75)?;
        let error = slots[0].collect(&r).err().context("undersized slot must reject")?;
        let demand = error.downcast_ref::<crate::FrameRedo>().context("capacity retry")?.0;
        installed.redo_frame(&r, &mut slots, demand, 2)?;
        assert!(slots[1].completed.is_some(), "accepted successor must survive storage growth");
        assert!(slots[0].completed.is_none());
        let first = installed.render_frame(&r, &mut slots[0], 0.5)?;
        // The mapped output lease is still held: an actual resubmission would
        // deadlock on its credit. Recollection must consume the saved result.
        slots[1].submit(&installed, &r, 0.75)?;
        assert!(slots[1].completed.is_some());
        let retained = slots[1].collect(&r)?;
        assert!(slots[1].completed.is_none());
        let expected = installed.render_frame(&r, &mut slots[1], 0.75)?;
        crate::test_linear::assert_linear_eq((retained).linear_rgba.as_ref().expect("linear readback"), (expected).linear_rgba.as_ref().expect("linear readback"));
        crate::test_linear::assert_depth_eq(retained.depth_f32.as_ref().expect("float depth readback"), expected.depth_f32.as_ref().expect("float depth readback"));
        assert!(!first.rgba.is_empty());
        // A different request must release the saved lease and render normally.
        slots[1].submit(&installed, &r, 0.75)?;
        slots[1].collect_for_redo(&r, true)?;
        slots[1].submit_gpu(&installed, &r, 1.)?;
        assert!(slots[1].completed.is_none());
        assert!(slots[1].collect(&r)?.rgba.is_empty());
        slots[1].write_color = true;
        slots[1].submit_gpu(&installed, &r, 1.)?;
        slots[1].collect_for_redo(&r, true)?;
        slots[1].submit_gpu(&installed, &r, 1.)?;
        assert!(slots[1].completed.is_some(), "GPU-only outputs retain their completion fence too");
        assert!(slots[1].collect(&r)?.rgba.is_empty());
        r.errors.check()
    }

    /// A scene whose per-sample evaluations exceed what one material-bin binding
    /// addresses renders in bands within the device limits.
    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn per_sample_records_beyond_one_binding_render_in_bands() -> Result<()> {
        let r = crate::test_renderer()?;
        let limits=r.device.limits();
        let records=limits.max_storage_buffer_binding_size.min(limits.max_buffer_size)/16;
        let samples=64u32;
        let side=((records as f64*1.25/f64::from(samples)).sqrt().ceil() as u32).next_multiple_of(8);
        let scene:Scene=vork_scene::v2::from_test_value(serde_json::json!({"version":2,
            "render":{"resolution":[side,side],"settings":{"integrator":"raster","samples":samples}},
            "buffers":{"p":{"type":"vec3","data":[[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0]]},"i":{"type":"u32","data":[0,1,2,0,2,3]}},
            "geometry":{"quad":{"attributes":{"POSITION":"p"},"indices":"i"}},
            "programs":{"rings":{"source":"struct Inputs {}; Closure surface(ShadingContext ctx,Inputs inputs) { Closure c={}; c.base_color=float3(frac(length(ctx.POSITION.xy)*8.)); return c; }"}},
            "materials":{"rings":{"program":"rings"}},
            "nodes":[{"type":"camera","name":"camera","translation":[0,0,4],"material":{"program":"std/camera","inputs":{"projection":"ortho","ortho_scale":1.5}}},
                {"type":"mesh","name":"quad","geometry":"quad","materials":["rings"]},
                {"type":"light","name":"sun","shape":"sun","energy":3}]}))?;
        let mut installed=r.install(scene,std::path::Path::new("."))?;
        let mut frame=installed.create_frame_slot(&r,crate::ReadbackPrecision::Float)?;
        let output=installed.render_frame(&r,&mut frame,0.)?;
        let v=frame.view.decoupled.as_ref().unwrap();
        assert!(u64::from(side)*u64::from(side)*u64::from(samples)>records);
        assert!(v.bands>1,"one band");
        // Every band composed its rows: no unshaded (background-black) band.
        let row_bytes=side as usize*4;
        for (band,rows) in output.rgba.chunks(row_bytes*v.band_rows as usize).enumerate() {
            assert!(rows.chunks(4).any(|p|p[0]>32),"band {band} is empty");
        }
        Ok(())
    }
    #[test]
    fn merge_batches_cover_every_pass_within_one_mask_word() {
        for passes in [1, 5, 8, 12, 64, 100] {
            let batch = MERGE_BATCH.min(passes);
            let batches: Vec<_> = merge_batches(passes, batch).collect();
            let mut next = 0;
            for &(first, count) in &batches {
                assert_eq!(first, next);
                assert!(count >= 1 && count <= batch);
                assert!(first % 32 + count <= 32, "{passes} passes: batch ({first}, {count}) crosses a mask word");
                next = first + count;
            }
            assert_eq!(next, passes);
        }
    }
    // Empty SIMD lanes must never reach descriptor loads in either the direct
    // opaque walk or the grouped one-sample transparent walk.
    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    #[cfg(vork_private_tests)]
    fn single_sample_shading_preserves_sparse_pixel_execution() -> Result<()> {
        let r = crate::test_renderer()?;
        let root=std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples");
        let mut scene=crate::load_test_fixture(&root.join("jitter-aa.json"), include_str!("../../tests/presets/jitter-aa-f8d98a5b.json"))?;
        scene.render.resolution=[64,64];scene.render.settings.samples=1;
        let render=|scene:Scene,direct:bool| -> Result<Vec<[f32;4]>> {
            let mut installed=r.install(scene,&root)?;
            let mut frame=installed.create_frame_slot(&r,crate::ReadbackPrecision::Float)?;
            assert_eq!(frame.view.decoupled.as_ref().unwrap().direct_keys,direct);
            // Direct work skips classification; timestamp readback must never resolve
            // its unwritten timestamp pair (a driver query wait can hang).
            Ok(installed.render_frame(&r, &mut frame, 0.)?.linear_rgba.unwrap())
        };
        // The authored transmissive sphere exercises the original grouped crash.
        render(scene.clone(),false)?;
        for material in scene.materials.values_mut().filter(|m|m.program=="std/openpbr") {
            material.inputs.insert("transmission_weight".into(),vork_scene::Input::Number(0.));
            material.inputs.insert("geometry_opacity".into(),vork_scene::Input::Number(1.));
        }
        let direct=render(scene.clone(),true)?;
        let mut diffusion=scene.clone();
        for material in diffusion.materials.values_mut().filter(|m|m.program=="std/openpbr") {
            material.inputs.insert("subsurface_weight".into(),vork_scene::Input::Number(1.));
            material.inputs.insert("subsurface_radius".into(),vork_scene::Input::Number(2.));
        }
        let diffused=render(diffusion.clone(),false)?;
        // Keep the local SSS lobe identical; only a resolved diffusion radius
        // can distinguish these images (the tiny radius is below its cutoff).
        let mut tiny_radius=diffusion.clone();
        for material in tiny_radius.materials.values_mut().filter(|m|m.program=="std/openpbr") {
            material.inputs.insert("subsurface_radius".into(),vork_scene::Input::Number(0.001));
        }
        assert_ne!(diffused,render(tiny_radius,false)?,"diffusion must affect visible pixels");
        // An invisible-to-lighting off-screen blend switches grouping on without
        // changing any camera pixel. Both routes must preserve the linear image within float noise.
        scene.materials.insert("offscreen-blend".into(),vork_scene::v2::from_test_value(serde_json::json!({
            "opacity":"transmittance","inputs":{"geometry_opacity":0.5}}))?);
        scene.nodes.push(vork_scene::v2::from_test_value(serde_json::json!({"type":"mesh","name":"offscreen-blend","geometry":"unit_box","materials":["offscreen-blend"],"visible_shadow":false,"visible_diffuse":false,"visible_glossy":false,"translation":[10000,0,0]}))?);
        crate::test_linear::assert_linear_eq(&direct,&render(scene.clone(),false)?);
        diffusion.materials.insert("offscreen-blend".into(),scene.materials["offscreen-blend"].clone());
        diffusion.nodes.push(scene.nodes.last().unwrap().clone());
        crate::test_linear::assert_linear_eq(&diffused,&render(diffusion,false)?);
        Ok(())
    }
    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn opaque_slot_results_preserve_multiple_pixels_with_overflow() -> Result<()> {
        let mut r = crate::test_renderer()?;
        // Force opaque compact results through multiple bands, including a
        // measured overflow pool larger than the retained evaluation store.
        r.evaluation_memory=Some(8*37*4*32*EVALUATION_MEMORY_SHARE);
        let mut nodes=vec![serde_json::json!({"type":"camera","translation":[0,0,5],"material":{"program":"std/camera","inputs":{"projection":"ortho","fit":"horizontal","ortho_scale":2.}}})];
        let mut materials=serde_json::Map::new();
        for band in 0..8 {
            let name=format!("band{band}");
            materials.insert(name.clone(),serde_json::json!({"inputs":{"base_weight":0.,"specular_weight":0.,"emission_luminance":1.,"emission_color":[band as f32/7.,0.25,1.-band as f32/7.]}}));
            nodes.push(serde_json::json!({"type":"mesh","geometry":"quad","materials":[name],"translation":[-1.+(band as f32+0.5)*0.25,0,0],"scale":[0.125,1,1]}));
        }
        let scene:Scene=vork_scene::v2::from_test_value(serde_json::json!({"version":2,
            "buffers":{"p":{"type":"vec3","data":[[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0]]},"i":{"type":"u32","data":[0,1,2,0,2,3]}},
            "geometry":{"quad":{"topology":"triangles","attributes":{"POSITION":"p"},"indices":"i"}},
            "materials":materials,
            "nodes":nodes,
            "composition":{"space":"3d","view":{"program":"std/standard","inputs":{}}},"render":{"dither":false,"resolution":[2,2],"settings":{"integrator":"raster","samples":64,"reflections":"environment","fast_gi":null}}
        }))?;
        let render=|scene:Scene,indexed:bool|->Result<Vec<[f32;4]>> {
            let require_overflow=scene.render.resolution[0]==2;
            let options=crate::InstallOptions {reservations:crate::Reservations {visibility_pool:4096,..Default::default()},..Default::default()};
            let mut installed=r.install_with_options(scene,std::path::Path::new("."),options)?;
            let mut frame=installed.create_frame_slot(&r,crate::ReadbackPrecision::Float)?;
            assert_eq!(frame.view.decoupled.as_ref().unwrap().evaluation.classification.as_ref().map(Vec::len),Some(if indexed {2} else {3}));
            if indexed && installed.render.resolution[1]>8 {
                assert!(frame.view.decoupled.as_ref().unwrap().bands>1);
            }
            let pixels=installed.render_frame(&r, &mut frame, 0.)?.linear_rgba.unwrap();
            if !require_overflow || !indexed {return Ok(pixels);}
            let readback=r.device.create_buffer(&wgpu::BufferDescriptor {label:Some("overflow allocation proof"),size:4,usage:wgpu::BufferUsages::COPY_DST|wgpu::BufferUsages::MAP_READ,mapped_at_creation:false});
            let mut encoder=r.device.create_command_encoder(&Default::default());
            encoder.copy_buffer_to_buffer(&frame.view.decoupled.as_ref().unwrap().overflow,0,&readback,0,4);
            let submission=r.queue.submit([encoder.finish()]);let (tx,rx)=std::sync::mpsc::channel();
            readback.map_async(wgpu::MapMode::Read,..,move|result|{let _=tx.send(result);});
            r.device.poll(wgpu::PollType::Wait {submission_index:Some(submission),timeout:None})?;rx.recv()??;
            let data=readback.get_mapped_range(..);let allocated=u32::from_le_bytes(data[..4].try_into().unwrap());
            if require_overflow {assert!(allocated>0,"the scene must exercise pooled visibility slots");}
            drop(data);readback.unmap();Ok(pixels)
        };
        for resolution in [[2,2],[2,19],[37,19]] {
            let mut scene=scene.clone();scene.render.resolution=resolution;
            if resolution==[2,19] {
                // Keep all eight bands across the narrow image (horizontal fit)
                // and stretch them over three tile rows.
                for node in &mut scene.nodes[1..] {node.transform.scale[1]=9.5;}
            }
            let indexed=render(scene.clone(),true)?;
            assert!(indexed.iter().any(|p|p[..3]!=indexed[0][..3]),"different camera pixels must retain different bands");
            scene.materials.insert("offscreen-blend".into(),vork_scene::v2::from_test_value(serde_json::json!({"opacity":"transmittance","inputs":{"geometry_opacity":0.5}}))?);
            scene.nodes.push(vork_scene::v2::from_test_value(serde_json::json!({"type":"mesh","geometry":"quad","materials":["offscreen-blend"],"visible_shadow":false,"visible_diffuse":false,"visible_glossy":false,"translation":[10000,0,0]}))?);
            crate::test_linear::assert_linear_eq(&indexed,&render(scene,false)?);
        }
        Ok(())
    }

    // Sparse pixels make neighbouring SIMD lanes finish their gathered-key walks
    // at different times; nested early returns crash llvmpipe here.
    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn merge_sparse_keys_preserves_dense_overflow_and_mask_words() -> Result<()> {
        let r = crate::test_renderer()?;
        let d = &r.device;
        let (w, h, layers, samples) = (8u32, 8u32, MERGE_BATCH, 64u32);
        let mut keys = vec![[0u32; 2]; (w*h*layers) as usize];
        let mut expected = vec![Vec::<([u32; 2], u64)>::new(); (w*h) as usize];
        let mut add_expected = |pixel: u32, key: [u32; 2], layer: u32| {
            let mask = (1u64 << layer) | (1u64 << (32+layer));
            let entries = &mut expected[pixel as usize];
            if let Some((_, old)) = entries.iter_mut().find(|(k, _)| *k == key) {
                *old |= mask;
            } else {
                entries.push((key, mask));
            }
        };
        for layer in 0..layers {
            // Pixel 2 fills the dense slots with opaque keys and creates
            // overflow keys out of order before any fragment run.
            for (pixel, key) in [(1, [1, 0]), (2, [12, layers-layer]), (3, [3, layer%3])] {
                keys[(layer*w*h+pixel) as usize] = key;
                add_expected(pixel,key,layer);
            }
        }
        let texture = d.create_texture(&wgpu::TextureDescriptor {
            label: Some("sparse merge keys"), size: wgpu::Extent3d {width:w,height:h,depth_or_array_layers:layers},
            mip_level_count:1, sample_count:1, dimension:wgpu::TextureDimension::D2, format:KEY_FORMAT,
            usage:wgpu::TextureUsages::TEXTURE_BINDING|wgpu::TextureUsages::COPY_DST, view_formats:&[],
        });
        r.queue.write_texture(texture.as_image_copy(), bytemuck::cast_slice(&keys),
            wgpu::TexelCopyBufferLayout {offset:0,bytes_per_row:Some(w*8),rows_per_image:Some(h)}, texture.size());
        let stride = VISIBILITY_KEY_WORDS+samples.div_ceil(32);
        let dense = w*h*VISIBILITY_SLOTS*stride;
        let pool = w*h;
        let words = dense+w*h+1+pool*(1+stride)+w*h+pool;
        let slots = gpu_memory::buffer_init(d,"test slots",bytemuck::cast_slice(&vec![0u32;words as usize]),wgpu::BufferUsages::STORAGE|wgpu::BufferUsages::COPY_SRC);
        let overflow = gpu_memory::buffer_init(d,"test overflow",bytemuck::cast_slice(&[0u32,0,pool]),wgpu::BufferUsages::STORAGE|wgpu::BufferUsages::COPY_SRC);
        let header=vork_slang::registry::FRAGMENT_HEADER_WORDS;
        let record=vork_slang::registry::FRAGMENT_RECORD_WORDS;
        let runs: [(u32, u32, &[u32]); 7] = [
            (2, 0, &[9, 6, 1, 5]),
            (4, 0, &[5, 1, 4, 0, 3, 2]),
            (5, 0, &[3, 4, 0, 2, 1, 5]),
            (6, 0, &[1, 0]),
            (7, 0, &[0, 1]),
            (2, 1, &[13, 8, 1, 5, 8]),
            (4, 2, &[6, 2, 5]),
        ];
        let capacity = runs.iter().map(|(_, _, order)| order.len() as u32).sum::<u32>();
        let heads = header + capacity * record;
        let mut fragment_words = vec![0u32; (heads + layers * w * h) as usize];
        let region = FragmentRegion { node: 0, origin: [0, 0], extent: [w, h], capacity };
        fragment_words[0] = capacity;
        let metadata = region.metadata([w, h]);
        let metadata_start = FRAGMENT_METADATA_OFFSET as usize / size_of::<u32>();
        fragment_words[metadata_start..][..metadata.len()].copy_from_slice(&metadata);
        assert_eq!(
            bytemuck::cast_slice::<u32, u8>(&fragment_words[..10]),
            bytemuck::cast_slice::<u32, u8>(&[capacity, 0, capacity, w, h, 0, 0, w, h, 0])
        );
        let mut used = 0;
        for (pixel, layer, order) in runs {
            let key = |primitive| [10 + primitive / 2, primitive % 2];
            let mut sorted = order.to_vec();
            sorted.sort_unstable();
            for primitive in sorted {
                add_expected(pixel,key(primitive),layer);
            }
            fragment_words[(heads + layer*w*h + pixel) as usize] = used + 1;
            for (index, &primitive) in order.iter().enumerate() {
                let key = key(primitive);
                let next = if index + 1 == order.len() { 0 } else { used + 2 };
                let at = (header + used * record) as usize;
                fragment_words[at..at + record as usize].copy_from_slice(&[next, key[0], key[1], 1 << layer]);
                used += 1;
            }
        }
        let fragment_input = gpu_memory::buffer_init(d, "fragment list input", bytemuck::cast_slice(&fragment_words), wgpu::BufferUsages::COPY_SRC);
        let fragments = gpu_memory::buffer(d, &wgpu::BufferDescriptor {
            label: Some("test fragment lists"), size: fragment_input.size(),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        });
        let sampling = Sampling::new(d,[w,h],samples);
        let group = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {label:None,entries:&merge_entries()});
        let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {label:None,bind_group_layouts:&[Some(&group)],immediate_size:0});
        let pipeline = compute_pipeline(&r,"test merge",&layout,&native::DECOUPLED_MERGE_MERGE);
        let view = texture.create_view(&Default::default());
        let errors = init(d, "visibility merge diagnostics", bytemuck::cast_slice(&crate::materials::SHADER_DIAGNOSTICS_INIT), wgpu::BufferUsages::STORAGE);
        let bind = d.create_bind_group(&wgpu::BindGroupDescriptor {label:None,layout:&group,entries:&[
            entry(0,wgpu::BindingResource::TextureView(&view)),entry(1,slots.as_entire_binding()),
            entry(2,overflow.as_entire_binding()),entry(3,fragments.as_entire_binding()),
            entry(4,wgpu::BindingResource::Buffer(wgpu::BufferBinding {buffer:&sampling.merges,offset:0,size:std::num::NonZeroU64::new(PARAMETERS)})),
            entry(5,errors.as_entire_binding()),
        ]});
        let readback = gpu_memory::buffer(d,&wgpu::BufferDescriptor {label:None,size:u64::from(words+3)*4,
            usage:wgpu::BufferUsages::COPY_DST|wgpu::BufferUsages::MAP_READ,mapped_at_creation:false});
        let mut encoder = d.create_command_encoder(&Default::default());
        for batch in [0,32/MERGE_BATCH] {
            encoder.copy_buffer_to_buffer(&fragment_input, 0, &fragments, 0, fragment_input.size());
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);pass.set_bind_group(0,&bind,&[batch*sampling.stride]);pass.dispatch_workgroups(1,1,1);
        }
        encoder.copy_buffer_to_buffer(&slots,0,&readback,0,u64::from(words)*4);
        encoder.copy_buffer_to_buffer(&overflow,0,&readback,u64::from(words)*4,12);
        let submission = r.queue.submit([encoder.finish()]);
        let (tx,rx) = std::sync::mpsc::channel();
        readback.map_async(wgpu::MapMode::Read,..,move|result| {let _=tx.send(result);});
        d.poll(wgpu::PollType::Wait {submission_index:Some(submission),timeout:None})?;rx.recv()??;
        let mapped = readback.get_mapped_range(..);
        let data: &[u32] = bytemuck::cast_slice(&mapped);
        let allocated = expected.iter().map(|keys| (keys.len() as u32).saturating_sub(VISIBILITY_SLOTS)).sum::<u32>();
        assert_eq!(&data[words as usize..(words+3) as usize], &[allocated,0,pool], "coverage must deduplicate across mask words");
        for (pixel, mut canonical) in (0..w*h).zip(expected) {
            let mut actual = Vec::new();
            let mut add = |at:u32| {
                let at=at as usize;
                if data[at]!=0 {
                    let key = [data[at], data[at+1]];
                    actual.push((key, u64::from(data[at+2]) | (u64::from(data[at+3]) << 32)));
                }
            };
            for slot in 0..VISIBILITY_SLOTS {add((pixel*VISIBILITY_SLOTS+slot)*stride);}
            let mut next=data[(dense+pixel) as usize];let mut visited=0;
            while next!=0 {
                assert!(next<=pool && visited<pool,"invalid overflow list");visited+=1;
                let at=dense+w*h+1+(next-1)*(1+stride);add(at+1);next=data[at as usize];
            }
            let dense_count = canonical.len().min(VISIBILITY_SLOTS as usize);
            // The composition list prepends each newly allocated overflow slot.
            canonical[dense_count..].reverse();
            assert_eq!(actual,canonical,"pixel {pixel}");
        }
        drop(mapped);readback.unmap();
        Ok(())
    }

}

#[cfg(test)]
mod transport_feature_tests {
    use super::*;
    use crate::forward_variant::*;


    #[cfg(vork_private_tests)]
    #[test]
    #[ignore = "requires supported GPU and pinned Slang"]
    fn pane_over_hook_preserves_refraction_boundaries() -> anyhow::Result<()> {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
        let renderer = crate::test_renderer()?;
        let mut scene = vork_scene::v2::Scene::load(&root.join("pane-over-hook.json"))?;
        scene.render.settings = vork_scene::Profile::load("std/final")?.resolve(&Default::default())?;
        scene.render.settings.integrator.raster_mut().unwrap().refraction = vork_scene::Refraction::Ray;
        let installed = renderer.install_with_options(scene, &root, crate::InstallOptions {
            variants: crate::pipelines::VariantCompile::Setup, ..Default::default()
        })?;
        let kernels = installed.pipelines.camera_evaluations.lock().unwrap();
        let capacities: std::collections::BTreeMap<_, _> = kernels.keys().filter_map(|kernel| match kernel {
            crate::pipelines::ProgramKernel::Decoupled {stage: ShadeStage::EvaluateProgram(id), boundaries, ..} => Some((*id, *boundaries)),
            _ => None,
        }).collect();
        assert_eq!(capacities.len(), 2);
        assert!(capacities.values().any(|&capacity| capacity == 0));
        assert!(capacities.values().any(|&capacity| capacity > 0));
        Ok(())
    }

    #[test]
    fn refraction_entries_keep_off_bin_solid_materials() {
        let thin=FEATURE_SPECIALIZED|FEATURE_TRANSMISSION|FEATURE_GLTF_TINT;
        let solid=FEATURE_SPECIALIZED|FEATURE_TRANSMISSION|FEATURE_SOLID_TRANSMISSION;
        let camera=FEATURE_CAMERA_RECEIVERS|FEATURE_REFLECTIONS|FEATURE_INDIRECT_CONTROLS;
        let scene=thin|solid|camera;
        // A thin primary program can refract onto another program or table bin.
        for stage in [ShadeStage::Evaluate,ShadeStage::EvaluateProgram(1),ShadeStage::EvaluateProgram(2),ShadeStage::Occupancy] {
            assert_eq!(camera_stage_features(stage,scene),scene);
        }
        let opaque=camera_stage_features(ShadeStage::EvaluateOpaque,scene);
        assert_eq!(opaque & (FEATURE_TRANSMISSION|FEATURE_SOLID_TRANSMISSION),0,"opaque evaluation has no transport entry");
        assert_eq!(opaque & camera,camera);
        // Generic/fallback policies keep every capability, so an absent literal
        // bit cannot accidentally prune their possible solid receivers.
        let generic=camera_stage_features(ShadeStage::EvaluateProgram(1),0);
        assert_eq!(variant_capabilities(generic,false,false,false).into_iter().find(|(name,_)|*name=="has_solid_transmission").unwrap().1,Capability::Bool(true));
    }

    #[test]
    fn prepared_camera_lobes_rejects_unbounded_and_oversized_blends() {
        let record_vec4s = (crate::programs::abi().closure_vec4s() + 1) as u32;
        assert_eq!(prepared_camera_lobes(None, record_vec4s, 0), None);
        assert_eq!(prepared_camera_lobes(Some(1), record_vec4s, 0), Some(1));
        assert_eq!(prepared_camera_lobes(Some(8), record_vec4s, 4), Some(8));
        let max_fitting = crate::camera_native::TRANSFER_CAPACITY_VEC4S / CAMERA_BIN_GROUP_WIDTH / record_vec4s;
        assert_eq!(prepared_camera_lobes(Some(max_fitting), record_vec4s, 0), Some(max_fitting));
        assert_eq!(prepared_camera_lobes(Some(max_fitting + 1), record_vec4s, 0), None);
        assert_eq!(prepared_camera_lobes(Some(u32::MAX), record_vec4s, 0), None);
    }
}

#[cfg(test)]
mod warm_key_tests {
    use super::*;
    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn generated_camera_recipe_keeps_its_key_without_a_disk_receipt() -> Result<()> {
        let mut r = crate::test_renderer()?;
        let root = tempfile::tempdir()?;
        let unwritable = root.path().join("blocked");
        std::fs::write(&unwritable, b"no receipt or artifact can be created here")?;
        r.disk_cache = crate::disk_cache::Store::for_test(unwritable);
        let kernel = pipelines::ProgramKernel::Decoupled {
            stage: ShadeStage::Compose, features: 0, subsurface: false, emitter_profiles: false, boundaries: 0,
        };
        let (registry, captured) = r.program_pipelines(1, false, crate::slang_forward::SlangScene {
            aov_count: 3, ..Default::default()
        }, &Default::default(), &[kernel])?;
        let recipe = registry.compute_pipeline(kernel);
        assert!(recipe.key(true).is_err(), "the store should remain unable to save a receipt");
        let planned = recipe.key_for_input(captured[&kernel]);
        let layout = registry.compute_layout(&r.device, kernel, "decoupled shade");
        let known = pipelines::Known::load(root.path().join("keys.entry"), false);
        let compiler = r.compiler.with_known(known);
        recipe.build(&compiler, &layout, "generated camera recipe", None)?;
        r.errors.check()?;
        #[cfg(target_os = "macos")]
        compiler.save()?;
        assert!(compiler.is_known(&planned), "archive admission must use the captured input identity");
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn direct_camera_constructors_remember_their_complete_kernel() -> Result<()> {
        let mut r = crate::test_renderer()?;
        if !r.device.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY) {return Ok(());}
        let (p, captured) = r.program_pipelines(1,true,crate::slang_forward::SlangScene {
            probes:true,ray_refraction:true,..Default::default()
        },&Default::default(),&[pipelines::ProgramKernel::Decoupled {stage:ShadeStage::Indirect,features:0,subsurface:false,emitter_profiles:false,boundaries:0},pipelines::ProgramKernel::Decoupled {stage:ShadeStage::Occupancy,features:0,subsurface:false,emitter_profiles:false,boundaries:1}])?;
        let root=std::env::temp_dir().join(format!("vork-camera-known-{}",std::process::id()));
        let known=pipelines::Known::load(root.join("keys.entry"),false);
        r.compiler = r.compiler.with_known(known);
        for stage in [ShadeStage::Indirect,ShadeStage::Occupancy] {
            let boundaries=if stage==ShadeStage::Occupancy {1} else {0};
            let different=pipelines::ProgramKernel::Decoupled {stage,features:0,subsurface:false,emitter_profiles:false,boundaries};
            let kernel=different.superset().expect("specialized camera stage");
            let layout = p.compute_layout(&r.device, kernel, "decoupled shade");
            assert!(!r.compiler.is_known_input(p.kernel_content_key(kernel)));
            p.build_kernel(&r.compiler, kernel, &layout, &kernel.camera_label().unwrap(), None)?;
            #[cfg(target_os = "macos")]
            r.compiler.save()?;
            assert!(r.compiler.is_known_input(p.kernel_content_key(kernel)));
            assert!(!r.compiler.is_known_input(p.kernel_content_key(different)),"publication must retain the complete feature key");
            let selected = p.select_kernel(&r, different.choices(), &p.compute_groups(different), &captured,
                &pipelines::VariantCompile::Fallback, |kernel, _| kernel);
            assert_eq!(selected, kernel);
        }
        r.errors.check()
    }
}
