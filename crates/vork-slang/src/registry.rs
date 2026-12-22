//! Numeric CPU/shader ABI registry. Values are evaluated by Rust for both shader languages.
pub use std::f32::consts::{PI, TAU};

#[derive(Clone, Copy)]
enum RegistryValue {
    F32(f32),
    U32(u32),
}

macro_rules! registry_value {
    (f32, $name:ident) => {
        RegistryValue::F32($name as f32)
    };
    (u32, $name:ident) => {
        RegistryValue::U32($name as u32)
    };
}

macro_rules! registry {
    ($( $(#[$meta:meta])* $name:ident : $rust:ty => $shader:ident, $wgsl:literal = $value:expr; )*) => {
        $( $(#[$meta])* pub const $name: $rust = $value;)*
        // Keep generated formatting in a loop over a static table rather than unrolling
        // hundreds of format! temporaries onto one unoptimized stack frame.
        const REGISTRY_ENTRIES: &[(&str, &str, RegistryValue)] = &[
            $((stringify!($name), $wgsl, registry_value!($shader, $name)),)*
        ];
        pub fn wgsl() -> String {
            use std::fmt::Write;
            let mut output = String::from("// Generated from vork-slang/src/registry.rs.\n");
            for &(_, wgsl_name, value) in REGISTRY_ENTRIES {
                match value {
                    RegistryValue::F32(v) => writeln!(output, "const {wgsl_name}:f32={v:?};").unwrap(),
                    RegistryValue::U32(v) => writeln!(output, "const {wgsl_name}:u32={v}u;").unwrap(),
                }
            }
            output
        }
        pub fn slang() -> String {
            use std::fmt::Write;
            let mut output = String::from("// Generated from vork-slang/src/registry.rs.\n");
            for &(rust_name, wgsl_name, value) in REGISTRY_ENTRIES {
                let ty = match value {
                    RegistryValue::F32(v) => {
                        writeln!(output, "public static const float {wgsl_name}={v:?};").unwrap();
                        "float"
                    }
                    RegistryValue::U32(v) => {
                        writeln!(output, "public static const uint {wgsl_name}={v}u;").unwrap();
                        "uint"
                    }
                };
                if wgsl_name != rust_name {
                    writeln!(output, "public static const {ty} {rust_name}={wgsl_name};").unwrap();
                }
            }
            output.push_str(&optical_slang());
            let knots = COATED_FILM_IOR_KNOTS.iter()
                .map(|&knot| format!("{:?}", knot as f32)).collect::<Vec<_>>().join(", ");
            writeln!(
                output,
                "public static const float REG_COATED_FILM_IOR_KNOTS[{}] = {{{knots}}};",
                COATED_FILM_IOR_HALF,
            ).unwrap();
            output
        }
    };
}
// One layout drives closure packing, the CPU shadow proof and Slang offsets.
// All fields have word alignment, including the three adjacent color channels.
macro_rules! optical_layout {
    ($($field:ident [$width:literal] => $offset:ident),+ $(,)?) => {
        #[repr(C)]
        struct OpticalLayout { $($field: [u32; $width]),+ }
        pub const OPTICAL_WORDS: usize = size_of::<OpticalLayout>() / size_of::<u32>();
        $(pub const $offset: usize = std::mem::offset_of!(OpticalLayout, $field) / size_of::<u32>();)+

        pub(crate) fn pack_optical(mut read: impl FnMut(&str, usize) -> Option<f32>)
            -> Option<[u32; OPTICAL_WORDS]>
        {
            let mut words = [0; OPTICAL_WORDS];
            $(for channel in 0..$width {
                words[$offset + channel] = read(stringify!($field), channel)?.to_bits();
            })+
            Some(words)
        }

        fn optical_slang() -> String {
            let mut out = format!("public static const uint OPTICAL_WORDS={OPTICAL_WORDS}u;\n");
            $(out.push_str(&format!("public static const uint {}={}u;\n", stringify!($offset), $offset));)+
            out
        }
    };
}

optical_layout! {
    specular_ior [1] => OPTICAL_IOR,
    specular_weight [1] => OPTICAL_SPECULAR_WEIGHT,
    transmission_dispersion_scale [1] => OPTICAL_DISPERSION_SCALE,
    transmission_dispersion_abbe_number [1] => OPTICAL_DISPERSION_ABBE,
    transmission_color [3] => OPTICAL_TRANSMISSION_COLOR,
    transmission_depth [1] => OPTICAL_TRANSMISSION_DEPTH,
}

pub fn pack_surface_bucket(bucket: u32, subsurface: bool) -> f32 {
    let flag = if subsurface { MATERIAL_SUBSURFACE_BIT } else { 0 };
    f32::from_bits((bucket << MATERIAL_SURFACE_BUCKET_SHIFT) | flag)
}

pub fn optical_blocks_straight_crossing(words: &[u32; OPTICAL_WORDS]) -> bool {
    let ior = f32::from_bits(words[OPTICAL_IOR]);
    ior > 0. && ior != 1. && f32::from_bits(words[OPTICAL_SPECULAR_WEIGHT]) == 1.
        && f32::from_bits(words[OPTICAL_DISPERSION_SCALE]) == 0.
}

#[cfg(test)]
#[test]
fn packed_optical_fields_control_straight_crossing() {
    for (ior, weight, dispersion, blocks) in [
        (1.45, 1., 0., true), (1., 1., 0., false),
        (1.45, 0.5, 0., false), (1.45, 1., 0.25, false),
    ] {
        let words = pack_optical(|field, channel| Some(match field {
            "specular_ior" => ior,
            "specular_weight" => weight,
            "transmission_dispersion_scale" => dispersion,
            "transmission_dispersion_abbe_number" => 57.,
            "transmission_color" => 0.2 + channel as f32 * 0.1,
            "transmission_depth" => 4.,
            _ => return None,
        })).unwrap();
        assert_eq!(optical_blocks_straight_crossing(&words), blocks);
    }
}

/// Checked world-space domain for interval evaluation of path material inputs.
/// Its square fits f32 so ordinary squared distances can retain finite bounds.
pub const SURFACE_PROOF_POSITION_LIMIT: f32 = (1u64 << 60) as f32;

// Keep the conservative shadow domain covered by the precomputed permutation.
pub const MAX_PRECOMPUTED_SHADOW_SAMPLES: usize = 4 * vork_limits::MAX_RENDER_SAMPLES as usize;

const _: () = {
    let count = MAX_PRECOMPUTED_SHADOW_SAMPLES as u64;
    assert!(count > 0 && count <= SAMPLE_PERMUTATION_CHOICES as u64);
    // The coprime search begins at most at count and stops by count+1.
    // Include the largest possible affine offset in the uint product check.
    assert!((count - 1) * (count + 1) + (count - 1) <= u32::MAX as u64,
        "render sample limit exceeds the Slang precomputed permutation's uint arithmetic");
};

const fn census_slots() -> u32 {
    let mut highest = 0;
    let mut i = 0;
    while i < LOOP_SITES.len() {
        if LOOP_SITES[i].site > highest { highest = LOOP_SITES[i].site; }
        i += 1;
    }
    highest + 1
}

pub const LOOP_CENSUS_SLOTS: u32 = census_slots();

// Compactified IOR knots through unity (q = 0.5). Reflect the lower half
// about 0.5 to cover the reciprocal IORs without repeating the centre.
const COATED_FILM_IOR_KNOTS: &[f64] = &[
    0., 0.1, 0.18, 0.24, 0.28, 0.32, 0.35, 0.375, 0.4, 0.425, 0.45, 0.47, 0.485, 0.495, 0.5,
];

registry! {
    // Sparse pointer: tag, then the payload length word's offset from the tag in u32 words.
    SPARSE_GRID_POINTER_TAG: u32 => u32, "SPARSE_GRID_POINTER_TAG" = u32::MAX - 2;
    SPARSE_GRID_POINTER_OFFSET: usize => u32, "SPARSE_GRID_POINTER_OFFSET" = 1;
    SPARSE_GRID_POINTER_WORDS: usize => u32, "SPARSE_GRID_POINTER_WORDS" = SPARSE_GRID_POINTER_OFFSET + 1;
    TEMPORAL_GRID_TAG: u32 => u32, "TEMPORAL_GRID_TAG" = u32::MAX - 1;
    TEMPORAL_GRID_LEFT: usize => u32, "TEMPORAL_GRID_LEFT" = 1;
    TEMPORAL_GRID_RIGHT: usize => u32, "TEMPORAL_GRID_RIGHT" = 2;
    TEMPORAL_GRID_PARAMS: usize => u32, "TEMPORAL_GRID_PARAMS" = 3;
    TEMPORAL_PARAMS_ELAPSED: usize => u32, "TEMPORAL_PARAMS_ELAPSED" = 0;
    TEMPORAL_PARAMS_DURATION: usize => u32, "TEMPORAL_PARAMS_DURATION" = 1;
    TEMPORAL_PARAMS_LEFT_VELOCITY: usize => u32, "TEMPORAL_PARAMS_LEFT_VELOCITY" = 2;
    TEMPORAL_PARAMS_RIGHT_VELOCITY: usize => u32, "TEMPORAL_PARAMS_RIGHT_VELOCITY" = 3;
    TEMPORAL_GRID_WORDS: usize => u32, "TEMPORAL_GRID_WORDS" = 4;
    TEMPORAL_PARAMS_VELOCITY_SCALE: usize => u32, "TEMPORAL_PARAMS_VELOCITY_SCALE" = 4;
    TEMPORAL_PARAMS_WORDS: usize => u32, "TEMPORAL_PARAMS_WORDS" = TEMPORAL_PARAMS_VELOCITY_SCALE + 3;
    // Object material-table header: bounds, then one instance attribute pointer.
    OBJECT_ATTRIBUTE_ROW_WORD: usize => u32, "REG_OBJECT_ATTRIBUTE_ROW_WORD" = 13;
    OBJECT_HEADER_WORDS: usize => u32, "REG_OBJECT_HEADER_WORDS" = OBJECT_ATTRIBUTE_ROW_WORD + 1;
    // Object.padding.x selects how to recover an authored primitive ID.
    PRIMITIVE_ID_EXPLICIT: u32 => u32, "REG_PRIMITIVE_ID_EXPLICIT" = 0;
    PRIMITIVE_ID_LOCAL: u32 => u32, "REG_PRIMITIVE_ID_LOCAL" = 1;
    PRIMITIVE_ID_AFFINE: u32 => u32, "REG_PRIMITIVE_ID_AFFINE" = 2;
    PRIMITIVE_ID_POINT: u32 => u32, "REG_PRIMITIVE_ID_POINT" = 3;
    PRIMITIVE_ID_STRAND: u32 => u32, "REG_PRIMITIVE_ID_STRAND" = u32::MAX;
    // White-preserving XYZ basis for OIDN: inverse of vork_spectrum.slang's
    // calibrated spectral matching matrix, with rows normalized to unit white.
    // OIDN clamps negative HDR input; this basis preserves signed spectral RGB.
    DENOISE_TO_XYZ_00: f32 => f32, "DENOISE_TO_XYZ_00" = 0.4432179067;
    DENOISE_TO_XYZ_01: f32 => f32, "DENOISE_TO_XYZ_01" = 0.3639035846;
    DENOISE_TO_XYZ_02: f32 => f32, "DENOISE_TO_XYZ_02" = 0.1928785087;
    DENOISE_TO_XYZ_10: f32 => f32, "DENOISE_TO_XYZ_10" = 0.2210817506;
    DENOISE_TO_XYZ_11: f32 => f32, "DENOISE_TO_XYZ_11" = 0.7042597945;
    DENOISE_TO_XYZ_12: f32 => f32, "DENOISE_TO_XYZ_12" = 0.0746584549;
    DENOISE_TO_XYZ_20: f32 => f32, "DENOISE_TO_XYZ_20" = 0.0179135722;
    DENOISE_TO_XYZ_21: f32 => f32, "DENOISE_TO_XYZ_21" = 0.1047636634;
    DENOISE_TO_XYZ_22: f32 => f32, "DENOISE_TO_XYZ_22" = 0.8773227644;
    DENOISE_FROM_XYZ_00: f32 => f32, "DENOISE_FROM_XYZ_00" = 3.0152417703;
    DENOISE_FROM_XYZ_01: f32 => f32, "DENOISE_FROM_XYZ_01" = -1.4781299363;
    DENOISE_FROM_XYZ_02: f32 => f32, "DENOISE_FROM_XYZ_02" = -0.5371118340;
    DENOISE_FROM_XYZ_10: f32 => f32, "DENOISE_FROM_XYZ_10" = -0.9520724740;
    DENOISE_FROM_XYZ_11: f32 => f32, "DENOISE_FROM_XYZ_11" = 1.9048602038;
    DENOISE_FROM_XYZ_12: f32 => f32, "DENOISE_FROM_XYZ_12" = 0.0472122702;
    DENOISE_FROM_XYZ_20: f32 => f32, "DENOISE_FROM_XYZ_20" = 0.0521231760;
    DENOISE_FROM_XYZ_21: f32 => f32, "DENOISE_FROM_XYZ_21" = -0.1972837737;
    DENOISE_FROM_XYZ_22: f32 => f32, "DENOISE_FROM_XYZ_22" = 1.1451605977;
    /// Match the reflected response LUT grazing floor for transmitted guide albedo.
    DENOISE_GUIDE_COSINE_MIN: f32 => f32, "DENOISE_GUIDE_COSINE_MIN" = 0.0001;
    DENOISE_GROUP: u32 => u32, "DENOISE_GROUP" = 64;
    // Compiler effect-output slots for per-closure dispersion and wavelength
    // dependency proofs, independent of selected-lobe storage.
    // Surface emission alone defines sampled source support. Lit is authored response.
    // Nonzero scattering weights, independent of opacity and emission.
    EFFECT_SURFACE_SPECULAR_WEIGHT: u32 => u32, "REG_EFFECT_SURFACE_SPECULAR_WEIGHT" = 37;
    EFFECT_SURFACE_BASE_WEIGHT: u32 => u32, "REG_EFFECT_SURFACE_BASE_WEIGHT" = 36;
    EFFECT_SURFACE_TRANSMISSION_DEPTH: u32 => u32, "REG_EFFECT_SURFACE_TRANSMISSION_DEPTH" = 35;
    EFFECT_SURFACE_METAL: u32 => u32, "REG_EFFECT_SURFACE_METAL" = 34;
    EFFECT_SURFACE_OPACITY: u32 => u32, "REG_EFFECT_SURFACE_OPACITY" = 33;
    EFFECT_SURFACE_SCATTERING: u32 => u32, "REG_EFFECT_SURFACE_SCATTERING" = 28u32;
    EFFECT_SURFACE_WEIGHTED_IOR: u32 => u32, "REG_EFFECT_SURFACE_WEIGHTED_IOR" = 26u32;
    EFFECT_LIT_WEIGHTED_IOR: u32 => u32, "REG_EFFECT_LIT_WEIGHTED_IOR" = 27u32;
    EFFECT_EMISSION_RGB: u32 => u32, "REG_EFFECT_EMISSION_RGB" = 29u32;
    EFFECT_SURFACE_EMISSION: u32 => u32, "REG_EFFECT_SURFACE_EMISSION" = 23u32;
    EFFECT_SURFACE_COAT_ANISOTROPY: u32 => u32, "REG_EFFECT_SURFACE_COAT_ANISOTROPY" = 24u32;
    EFFECT_LIT_COAT_ANISOTROPY: u32 => u32, "REG_EFFECT_LIT_COAT_ANISOTROPY" = 25u32;
    EFFECT_SURFACE_DISPERSION: u32 => u32, "REG_EFFECT_SURFACE_DISPERSION" = 19u32;
    EFFECT_LIT_DISPERSION: u32 => u32, "REG_EFFECT_LIT_DISPERSION" = 20u32;
    EFFECT_SURFACE_WAVELENGTH: u32 => u32, "REG_EFFECT_SURFACE_WAVELENGTH" = 21u32;
    EFFECT_LIT_WAVELENGTH: u32 => u32, "REG_EFFECT_LIT_WAVELENGTH" = 22u32;
    /// Frame.temporal.w: path transport owns the accumulated denoising guides.
    DENOISE_GUIDES_PATH: u32 => u32, "REG_DENOISE_GUIDES_PATH" = 2;
    INDIRECT_ID_MASK: u32 => u32, "REG_INDIRECT_ID_MASK" = 65535u32;
    /// Defensive mesh-source mixture: equal budget for the emission guide and
    /// radiance-independent source support. This controls variance, not energy.
    MESH_SOURCE_UNIFORM_MIX: f32 => f32, "REG_MESH_SOURCE_UNIFORM_MIX" = 0.5;
    EXR_BACKGROUND_DEPTH: f32 => f32, "REG_EXR_BACKGROUND_DEPTH" = 1e10;
    // Diagnostics word 0 enables checking; low/high pairs count bad output evaluations.
    NONFINITE_WORDS: usize => u32, "REG_NONFINITE_WORDS" = 5;
    NONFINITE_SHADE: usize => u32, "REG_NONFINITE_SHADE" = 1;
    NONFINITE_RESOLVE: usize => u32, "REG_NONFINITE_RESOLVE" = 3;
    // Exposure counter slots for the 8-bit display image. Each slot is a low/high word pair.
    EXPOSURE_CLIPPED_SLOT: usize => u32, "REG_EXPOSURE_CLIPPED_SLOT" = 0;
    EXPOSURE_NEAR_BLACK_SLOT: usize => u32, "REG_EXPOSURE_NEAR_BLACK_SLOT" = 1;
    EXPOSURE_LUMA_SLOT: usize => u32, "REG_EXPOSURE_LUMA_SLOT" = 2;
    EXPOSURE_COVERAGE_SLOT: usize => u32, "REG_EXPOSURE_COVERAGE_SLOT" = 3;
    EXPOSURE_PROCESSED_SLOT: usize => u32, "REG_EXPOSURE_PROCESSED_SLOT" = 4;
    EXPOSURE_UNCOVERED_SLOT: usize => u32, "REG_EXPOSURE_UNCOVERED_SLOT" = 5;
    EXPOSURE_SLOTS: usize => u32, "REG_EXPOSURE_SLOTS" = EXPOSURE_UNCOVERED_SLOT + 1;
    EXPOSURE_WORDS_PER_SLOT: usize => u32, "REG_EXPOSURE_WORDS_PER_SLOT" = 2;
    EXPOSURE_WORDS: usize => u32, "REG_EXPOSURE_WORDS" = EXPOSURE_SLOTS * EXPOSURE_WORDS_PER_SLOT;
    EXPOSURE_LUMA_SCALE: f32 => f32, "REG_EXPOSURE_LUMA_SCALE" = 65535.;
    // ARRI false-colour bands: white clipping 99-100% (here: any display channel),
    // black clipping 0-2.5% (display Rec.709 luma).
    EXPOSURE_CLIPPED: f32 => f32, "REG_EXPOSURE_CLIPPED" = 0.99;
    EXPOSURE_NEAR_BLACK: f32 => f32, "REG_EXPOSURE_NEAR_BLACK" = 0.025;
    // Forward error for seven floating-point affine operations.
    FP32_GAMMA7: f32 => f32, "REG_FP32_GAMMA7" = (7. * (f32::EPSILON * 0.5)) / (1. - 7. * (f32::EPSILON * 0.5));
    // Full filtered-shutter quadrature, shared by host sequence setup and shader.
    MOTION_TAPS: u32 => u32, "REG_MOTION_TAPS" = 16;
    // Four cumulative crossing counts packed in one RGBA transport target.
    FIBRE_LAYERS: usize => u32, "REG_FIBRE_LAYERS" = 4;
    // Exit bounds and leaf ranges occupy two uint4s; triangle attributes are separate.
    EXIT_NODE_VEC4S: usize => u32, "REG_EXIT_NODE_VEC4S" = 2;
    EXIT_TRIANGLE_VEC4S: usize => u32, "REG_EXIT_TRIANGLE_VEC4S" = 3;
    // Cell roots: bracket width <= 2^-32 cell segments, or float midpoint stalls.
    IMPLICIT_BLOCK: u32 => u32, "REG_IMPLICIT_BLOCK" = 8;
    /// Two derivative zeros split a cubic into at most three monotone intervals.
    IMPLICIT_CELL_INTERVALS: u32 => u32, "REG_IMPLICIT_CELL_INTERVALS" = 3;
    IMPLICIT_ROOT_BISECTIONS: u32 => u32, "REG_IMPLICIT_ROOT_BISECTIONS" = 32;
    // Camera compaction: one bit per lane, encoded in two uint4 masks per block.
    CAMERA_CULL_GROUP: u32 => u32, "REG_CAMERA_CULL_GROUP" = 256;
    // Range header plus two mask vectors; draw range plus live-count metadata.
    CAMERA_CULL_BLOCK_VEC4S: usize => u32, "REG_CAMERA_CULL_BLOCK_VEC4S" = 3;
    CAMERA_CULL_DRAW_VEC4S: usize => u32, "REG_CAMERA_CULL_DRAW_VEC4S" = 2;
    // Conservative roundoff margin shared by CPU singleton and GPU interval tests.
    CAMERA_CULL_ERROR: f32 => f32, "REG_CAMERA_CULL_ERROR" = 0.00001;
    // One original-object index beyond the complete mesh attribute locations 0..16 (including the endpoint position).
    CAMERA_INSTANCE_LOCATION: u32 => u32, "REG_CAMERA_INSTANCE_LOCATION" = 17;
    // A decoupled visibility pass's parameter block, one constant per draw (passes/decoupled.rs).
    VISIBILITY_LENS_LOCATION: u32 => u32, "REG_VISIBILITY_LENS_LOCATION" = 19;
    VISIBILITY_PASS_LOCATION: u32 => u32, "REG_VISIBILITY_PASS_LOCATION" = 18;
    // The transparent fragment lists' header and one record (decoupled_slots.slang FragmentLayout).
    FRAGMENT_HEADER_WORDS: u32 => u32, "REG_FRAGMENT_HEADER_WORDS" = 75;
    // Full-roughness screen refraction footprint in pixels: the opaque image
    // pyramid's levels reach it (passes/decoupled.rs refraction_levels).
    TRANSMISSION_BLUR_DIAMETER: f32 => f32, "REG_TRANSMISSION_BLUR_DIAMETER" = 48.;
    FRAGMENT_RECORD_WORDS: u32 => u32, "REG_FRAGMENT_RECORD_WORDS" = 4;
    // Visibility passes per merge, a divisor of 32: a batch's samples share one
    // coverage mask word (passes/decoupled.rs).
    MERGE_BATCH: u32 => u32, "REG_MERGE_BATCH" = 8;
    // Match REG_DEFORM_GROUP: one thread per vertex and two pose rows per dispatch.
    DEFORM_GROUP: u32 => u32, "REG_DEFORM_GROUP" = 64;
    // Position, normal and tangent XYZ deltas per morph vertex; matches REG_MORPH_FLOATS.
    MORPH_FLOATS: usize => u32, "REG_MORPH_FLOATS" = 9;
    // GPU dispatch ABI: must match REG_CLUSTER_GROUP in constants.wgsl.
    CLUSTER_GROUP: u32 => u32, "REG_CLUSTER_GROUP" = 4;
    // Froxel scan dispatch ABI: adjacent columns and ordered depth blocks per group.
    // Froxel storage ABI: aligned float4 source and transmission plane elements.
    /// Compactified world lattice for per-light medium visibility.
    // GPU ABI: render reflection technique codes, matching constants.wgsl.
    REFLECTIONS_OFF: f32 => f32, "REG_REFLECTIONS_OFF" = 0.;
    REFLECTIONS_RAY: f32 => f32, "REG_REFLECTIONS_RAY" = 2.;
    // Resolution of the published Heitz GGX LTC fit and horizon-clipping tables.
    LTC_SIZE: u32 => f32, "REG_LTC_SIZE" = 64;
    // Camera coverage storage, in u32 words. Node child links are adjacent.
    COV_HEADER_RANKS: usize => u32, "COV_HEADER_RANKS" = 0;
    COV_HEADER_HEADS: usize => u32, "COV_HEADER_HEADS" = 1;
    COV_HEADER_ALLOCATOR: usize => u32, "COV_HEADER_ALLOCATOR" = 2;
    COV_HEADER_NODES: usize => u32, "COV_HEADER_NODES" = 3;
    COV_HEADER_CAPACITY: usize => u32, "COV_HEADER_CAPACITY" = 4;
    COV_HEADER_MASKS: usize => u32, "COV_HEADER_MASKS" = 5;
    COV_HEADER_SCALE: usize => u32, "COV_HEADER_SCALE" = 6;
    COV_HEADER_WORDS: usize => u32, "COV_HEADER_WORDS" = 7;
    COV_MASK_SUM: usize => u32, "COV_MASK_SUM" = 0;
    COV_MASK_AOV: usize => u32, "COV_MASK_AOV" = 1;
    COV_MASK_IDS: usize => u32, "COV_MASK_IDS" = 2;
    COV_MASK_ID_WORDS: usize => u32, "COV_MASK_ID_WORDS" = 3;
    COV_MASK_WORDS: usize => u32, "COV_MASK_WORDS" = 4;
    COV_NODE_ID: usize => u32, "COV_NODE_ID" = 0;
    COV_NODE_WEIGHT: usize => u32, "COV_NODE_WEIGHT" = 1;
    COV_NODE_CHILDREN: usize => u32, "COV_NODE_CHILDREN" = 2;
    COV_NODE_WORDS: usize => u32, "COV_NODE_WORDS" = 4;
    COV_PAIR_ID: usize => u32, "COV_PAIR_ID" = 0;
    COV_PAIR_WEIGHT: usize => u32, "COV_PAIR_WEIGHT" = 1;
    COV_PAIR_WORDS: usize => u32, "COV_PAIR_WORDS" = 2;
    COV_RANKS: usize => u32, "COV_RANKS" = 4;
    // GPU-published view capacity feedback in the existing shader diagnostics binding.
    CAMERA_VISIBILITY_OVERFLOW_WORD: u32 => u32, "REG_CAMERA_VISIBILITY_OVERFLOW_WORD" = 4;
    CAMERA_FRAGMENT_OVERFLOW_WORD: u32 => u32, "REG_CAMERA_FRAGMENT_OVERFLOW_WORD" = 5;
    TRACE_RAYS_WORD: u32 => u32, "REG_TRACE_RAYS_WORD" = 6;
    DROPPED_LIGHT_SAMPLES_WORD: u32 => u32, "REG_DROPPED_LIGHT_SAMPLES_WORD" = 8;
    DROPPED_PATH_SAMPLES_WORD: u32 => u32, "REG_DROPPED_PATH_SAMPLES_WORD" = 10;
    // The widest staged interior row a path found full (atomic max; 0: none).
    PATH_INTERIOR_ROW_FULL_WORD: u32 => u32, "REG_PATH_INTERIOR_ROW_FULL_WORD" = 21;
    // RGBA8, low byte first: the visible marker for missing images and invalid samples.
    DIAGNOSTIC_MAGENTA_RGBA: u32 => u32, "REG_DIAGNOSTIC_MAGENTA_RGBA" = 0xffff00ff;
    TERMINATED_MEDIUM_PATHS_WORD: u32 => u32, "REG_TERMINATED_MEDIUM_PATHS_WORD" = 12;
    // Sum of absolute accumulated camera-path RGB radiance discarded by fog watchdogs.
    DISCARDED_MEDIUM_RADIANCE_WORD: u32 => u32, "REG_DISCARDED_MEDIUM_RADIANCE_WORD" = 14;
    // Shared photon hash table, caster AABB table, fast-skip metadata header, and packed deposit layout (32-bit words).
    // Meta header layout: [0]=has_deposits, [1..4]=aabb_min_ordered, [4..7]=aabb_max_ordered, [7..39]=1024-bit object bloom filter.
    PHOTON_IDS: u32 => u32, "REG_PHOTON_IDS" = 524288;
    PHOTON_BUCKETS: u32 => u32, "REG_PHOTON_BUCKETS" = 262144;
    PHOTON_MAX_CASTERS: u32 => u32, "REG_PHOTON_MAX_CASTERS" = 32;
    PHOTON_CASTER_STRIDE: u32 => u32, "REG_PHOTON_CASTER_STRIDE" = 7;
    // 1 header + 32 * 7 caster records (225) + 95 causal pass-to-pass feedback words.
    PHOTON_CASTER_TABLE_WORDS: u32 => u32, "REG_PHOTON_CASTER_TABLE_WORDS" = 320;
    PHOTON_META_WORDS: u32 => u32, "REG_PHOTON_META_WORDS" = 40;
    PHOTON_FLUX: u32 => u32, "REG_PHOTON_FLUX" = 0;
    PHOTON_INCOMING: u32 => u32, "REG_PHOTON_INCOMING" = 3;
    PHOTON_COUNTS: u32 => u32, "REG_PHOTON_COUNTS" = 6;
    PHOTON_WAVELENGTH: u32 => u32, "REG_PHOTON_WAVELENGTH" = 7;
    PHOTON_SPECTRAL_FLUX: u32 => u32, "REG_PHOTON_SPECTRAL_FLUX" = 8;
    // Both grid walks read object, position and next before accepting a photon.
    // Keep those five words together so rejected links touch fewer cache lines.
    PHOTON_OBJECT: u32 => u32, "REG_PHOTON_OBJECT" = 9;
    PHOTON_POSITION: u32 => u32, "REG_PHOTON_POSITION" = 10;
    PHOTON_NEXT: u32 => u32, "REG_PHOTON_NEXT" = 13;
    PHOTON_RECORD_WORDS: u32 => u32, "REG_PHOTON_RECORD_WORDS" = 14;
    // Dielectric interior arena geometry (materials::BoundaryArena encodes it on
    // the host): HEADER_WORDS (group count, allocation cursor), one bitmap word
    // per group of GROUP_NODES descriptors, then the descriptors. A descriptor:
    // next, nine boundary words, transaction tag, exit distance, two IOR words.
    PATH_BOUNDARY_NODE_WORDS: u32 => u32, "REG_PATH_BOUNDARY_NODE_WORDS" = 14;
    PATH_BOUNDARY_GROUP_NODES: u32 => u32, "REG_PATH_BOUNDARY_GROUP_NODES" = 32;
    PATH_BOUNDARY_HEADER_WORDS: u32 => u32, "REG_PATH_BOUNDARY_HEADER_WORDS" = 2;
    // Low/high word pairs for the path walk diagnostic on Vulkan and Metal.
    SUBSURFACE_WALKS_WORD: u32 => u32, "REG_SUBSURFACE_WALKS_WORD" = 44;
    SUBSURFACE_CAPPED_WORD: u32 => u32, "REG_SUBSURFACE_CAPPED_WORD" = 46;
    // Word offset of the frame-local object bitmap in the diagnostics binding (zero disables it).
    AUTHORED_NORMAL_BITMAP_WORD: u32 => u32, "REG_AUTHORED_NORMAL_BITMAP_WORD" = 50;
    MEDIUM_VIOLATION_WORD: u32 => u32, "REG_MEDIUM_VIOLATION_WORD" = 48;
    /// Diagnostics word holding `object + 1` when secondary-hit reflection wavefront
    /// null-connection continuation exhausts `REFLECTION_WAVEFRONT_CONTINUE_ROUNDS`;
    /// 0 means no reflection ray had remaining straight-transmitting work past the limit.
    REFLECTION_CONTINUATION_OBJECT_WORD: u32 => u32, "REG_REFLECTION_CONTINUATION_OBJECT_WORD" = 24;
    TRANSPARENT_CROSSING_OBJECT_WORD: u32 => u32, "REG_TRANSPARENT_CROSSING_OBJECT_WORD" = 51;
    SURFACE_CENSUS_ENABLED: u32 => u32, "REG_SURFACE_CENSUS_ENABLED" = match option_env!("VORK_BUILD_SURFACE_CENSUS") { None => 0, Some(value) => match value.as_bytes() { b"1" => 1, _ => panic!("VORK_BUILD_SURFACE_CENSUS must be unset or 1") } };
    SURFACE_PREPARED_WORD: u32 => u32, "REG_SURFACE_PREPARED_WORD" = 52;
    SURFACE_ACCEPTED_WORD: u32 => u32, "REG_SURFACE_ACCEPTED_WORD" = 54;
    SURFACE_CUTOUT_WORD: u32 => u32, "REG_SURFACE_CUTOUT_WORD" = 56;
    SURFACE_LIT_RESUME_WORD: u32 => u32, "REG_SURFACE_LIT_RESUME_WORD" = 58;
    SURFACE_WALK_EXIT_WORD: u32 => u32, "REG_SURFACE_WALK_EXIT_WORD" = 60;
    SURFACE_ENDPOINT_WORD: u32 => u32, "REG_SURFACE_ENDPOINT_WORD" = 62;
    SURFACE_QUEUE_PEAK_WORD: u32 => u32, "REG_SURFACE_QUEUE_PEAK_WORD" = 64;
    LOOP_CENSUS_BASE: u32 => u32, "REG_LOOP_CENSUS_BASE" = 52 + 14 * SURFACE_CENSUS_ENABLED;
    LOOP_CENSUS_ENABLED: u32 => u32, "REG_LOOP_CENSUS_ENABLED" = match option_env!("VORK_BUILD_LOOP_CENSUS") { None => 0, Some(value) => match value.as_bytes() { b"1" => 1, _ => panic!("VORK_BUILD_LOOP_CENSUS must be unset or 1") } };
    SHADER_DIAGNOSTICS_WORDS: u32 => u32, "REG_SHADER_DIAGNOSTICS_WORDS" = LOOP_CENSUS_BASE + LOOP_CENSUS_ENABLED * 2 * LOOP_CENSUS_SLOTS;
    // Requested output stores in the frame projection's reserved mask component.
    OUTPUT_GPU_COLOR: u32 => u32, "REG_OUTPUT_GPU_COLOR" = 1;
    OUTPUT_COLOR_PLANE: u32 => u32, "REG_OUTPUT_COLOR_PLANE" = 2;
    OUTPUT_DEPTH_IDS: u32 => u32, "REG_OUTPUT_DEPTH_IDS" = 4;
    OUTPUT_NORMALS: u32 => u32, "REG_OUTPUT_NORMALS" = 8;
    OUTPUT_MOTION: u32 => u32, "REG_OUTPUT_MOTION" = 16;
    // One count precedes each compact cluster list; paired with REG_CLUSTER_LIST_HEADER.
    CLUSTER_LIST_HEADER: u32 => u32, "REG_CLUSTER_LIST_HEADER" = 1;
    // Contribution and caster links, ray permissions, volume slot and alignment.
    LIGHT_SHADOW_OFFSET_WORDS: usize => u32, "REG_LIGHT_SHADOW_OFFSET_WORDS" = 8;
    // Packed volume visibility slot, installed fibre map index, and path light-group slot.
    LIGHT_VOLUME_SLOT_WORD: usize => u32, "REG_LIGHT_VOLUME_SLOT_WORD" = 4;
    LIGHT_FIBRE_SLOT_WORD: usize => u32, "REG_LIGHT_FIBRE_SLOT_WORD" = 5;
    LIGHT_GROUP_WORD: usize => u32, "REG_LIGHT_GROUP_WORD" = 6;
    LIGHT_PROFILE_GUIDE_WORD: usize => u32, "REG_LIGHT_PROFILE_GUIDE_WORD" = 7;
    // Enable unquantized pre-exposure colour and geometric control stores.
    OUTPUT_FLOAT_COLOR: u32 => u32, "REG_OUTPUT_FLOAT_COLOR" = 32;
    OUTPUT_FLOAT_DEPTH: u32 => u32, "REG_OUTPUT_FLOAT_DEPTH" = 64;
    OUTPUT_FLOAT_NORMALS: u32 => u32, "REG_OUTPUT_FLOAT_NORMALS" = 128;
    OUTPUT_FLOAT_MOTION: u32 => u32, "REG_OUTPUT_FLOAT_MOTION" = 256;
    // Producer requirements for declared compositor inputs; allocate no output planes.
    COMPOSITOR_IDS: u32 => u32, "REG_COMPOSITOR_IDS" = 512;
    COMPOSITOR_MOTION: u32 => u32, "REG_COMPOSITOR_MOTION" = 1024;
    // Display stage also stores its 16-bit RGBA packing in the display staging planes.
    OUTPUT_COLOR_PLANE16: u32 => u32, "REG_OUTPUT_COLOR_PLANE16" = 2048;
    // A compositor reads the visible surface's depth or view normal.
    COMPOSITOR_SURFACE: u32 => u32, "REG_COMPOSITOR_SURFACE" = 4096;
    OUTPUT_STUDIO_VISIBILITY_CONTROLS: u32 => u32, "REG_OUTPUT_STUDIO_VISIBILITY_CONTROLS" = 8192;
    OUTPUT_CLAMP_SPECTRAL_BEAUTY: u32 => u32, "REG_OUTPUT_CLAMP_SPECTRAL_BEAUTY" = 16384;
    OUTPUT_FLOAT_NOISY: u32 => u32, "REG_OUTPUT_FLOAT_NOISY" = 32768;
    OUTPUT_VECTOR_PREVIOUS: u32 => u32, "REG_OUTPUT_VECTOR_PREVIOUS" = 65536;
    OUTPUT_VECTOR_NEXT: u32 => u32, "REG_OUTPUT_VECTOR_NEXT" = 131072;
    FLOAT_COLOR_PLANE: usize => u32, "REG_FLOAT_COLOR_PLANE" = 4;
    FLOAT_DEPTH_PLANE: usize => u32, "REG_FLOAT_DEPTH_PLANE" = 8;
    FLOAT_NORMAL_PLANE: usize => u32, "REG_FLOAT_NORMAL_PLANE" = 9;
    FLOAT_MOTION_PLANE: usize => u32, "REG_FLOAT_MOTION_PLANE" = 12;
    // Object ray visibility, matching the six v2 node visibility fields.
    // Attribute taps index the named source; product taps also carry its channel.
    MATERIAL_ATTRIBUTE_SLOT_SHIFT: u32 => u32, "REG_MATERIAL_ATTRIBUTE_SLOT_SHIFT" = 8;
    MATERIAL_ATTRIBUTE_SLOT_MASK: u32 => u32, "REG_MATERIAL_ATTRIBUTE_SLOT_MASK" = 0xff;
    MATERIAL_PRODUCT_CHANNEL_SHIFT: u32 => u32, "REG_MATERIAL_PRODUCT_CHANNEL_SHIFT" = 16;
    MATERIAL_PRODUCT_CHANNEL_MASK: u32 => u32, "REG_MATERIAL_PRODUCT_CHANNEL_MASK" = 0x7;
    MATERIAL_PRODUCT_FLAG: u32 => u32, "REG_MATERIAL_PRODUCT_FLAG" = 1 << 30;
    MATERIAL_ATTRIBUTE_FLAG: u32 => u32, "REG_MATERIAL_ATTRIBUTE_FLAG" = 1 << 31;
    // High object visibility bits stay outside the TLAS's eight-bit ray mask.
    OBJECT_HOLDOUT: u32 => u32, "REG_OBJECT_HOLDOUT" = 256;
    /// Camera carrier depth is synthetic; only the exact field root supplies depth.
    OBJECT_IMPLICIT: u32 => u32, "REG_OBJECT_IMPLICIT" = 1024;
    OBJECT_CATCHER: u32 => u32, "REG_OBJECT_CATCHER" = 512;
    RAY_CAMERA: u32 => u32, "REG_RAY_CAMERA" = 1;
    RAY_SHADOW: u32 => u32, "REG_RAY_SHADOW" = 2;
    RAY_DIFFUSE: u32 => u32, "REG_RAY_DIFFUSE" = 4;
    RAY_SPECULAR: u32 => u32, "REG_RAY_SPECULAR" = 8;
    RAY_TRANSMISSION: u32 => u32, "REG_RAY_TRANSMISSION" = 16;
    RAY_VOLUME: u32 => u32, "REG_RAY_VOLUME" = 32;
    // TLAS-only instance mask bit: diffuse-visible surfaces that are neither blended nor
    // transmissive, the occluders and bounce sources of ray GI (as the screen hemisphere sees
    // opaque depth only). Above the visibility bits.
    // TLAS-only mask for solid-shadow containment discovery.
    RAY_SHADOW_SOLID: u32 => u32, "REG_RAY_SHADOW_SOLID" = 64;
    RAY_GI_OCCLUDER: u32 => u32, "REG_RAY_GI_OCCLUDER" = 128;
    // Ray table words per TLAS instance: alpha corner start or sentinel,
    // material record, hit record, optional shadow table in the first slot.
    RAY_SLOT_WORDS: usize => u32, "REG_RAY_SLOT_WORDS" = 4;
    // Scalar coverage is stored in the material record and needs no corners.
    RAY_MATERIAL_ALPHA: u32 => u32, "REG_RAY_MATERIAL_ALPHA" = 0xfffffffe;
    // Coverage corners are read from the frame slot’s evaluated hit geometry.
    RAY_EVALUATED_ALPHA: u32 => u32, "REG_RAY_EVALUATED_ALPHA" = 0xfffffffd;
    // Fourth TLAS header word: optional absorbing-solid table, or NO_ALPHA.
    RAY_SHADOW_TABLE_WORD: usize => u32, "REG_RAY_SHADOW_TABLE_WORD" = 3;
    // A nontransmitting material group owned by a possible dielectric solid.
    // Real solid IDs fit the 24-bit instance budget; this is not a boundary ID.
    RAY_OPAQUE_SOLID_OWNER: u32 => u32, "REG_RAY_OPAQUE_SOLID_OWNER" = 0xfffffffe;
    // Unbounded count, solid bounds, instance identities, index buffer slot/node count; then unbounded IDs.
    RAY_SHADOW_TABLE_HEADER_WORDS: usize => u32, "REG_RAY_SHADOW_TABLE_HEADER_WORDS" = 6;
    /// Threaded bounds node: min/escape, max/solid, local-record range.
    SHADOW_BOUND_NODE_WORDS: usize => u32, "REG_SHADOW_BOUND_NODE_WORDS" = 10;
    // Words per ray-hit record (rt::hit_record): position, index and attribute
    // buffers with their bases and strides, and the layout's field offsets.
    RAY_HIT_RECORD_WORDS: usize => u32, "REG_RAY_HIT_RECORD_WORDS" = 11;
    MEDIUM_SPHERE_CARRIER: u32 => u32, "REG_MEDIUM_SPHERE_CARRIER" = 0xffffffff;
    HIT_POINT_POSE: usize => u32, "REG_HIT_POINT_POSE" = 0;
    HIT_POINT_BASE: usize => u32, "REG_HIT_POINT_BASE" = 1;
    HIT_POINT_STRIDE: usize => u32, "REG_HIT_POINT_STRIDE" = 2;
    HIT_POINT_OFFSETS: usize => u32, "REG_HIT_POINT_OFFSETS" = 3;
    HIT_POINT_CHANNELS: usize => u32, "REG_HIT_POINT_CHANNELS" = 4;
    HIT_POINT_ATTRIBUTES: usize => u32, "REG_HIT_POINT_ATTRIBUTES" = 5;
    HIT_POINT_ATTRIBUTE_BASE: usize => u32, "REG_HIT_POINT_ATTRIBUTE_BASE" = 6;
    HIT_POINT_ATTRIBUTE_STRIDE: usize => u32, "REG_HIT_POINT_ATTRIBUTE_STRIDE" = 7;
    HIT_GEOMETRY_KIND: usize => u32, "REG_HIT_GEOMETRY_KIND" = 8;
    HIT_POINT_REST: usize => u32, "REG_HIT_POINT_REST" = 9;
    HIT_PRIMITIVE_START: usize => u32, "REG_HIT_PRIMITIVE_START" = 10;
    HIT_CURVE_CONTROLS: usize => u32, "REG_HIT_CURVE_CONTROLS" = 0;
    HIT_CURVE_SPANS: usize => u32, "REG_HIT_CURVE_SPANS" = 1;
    HIT_CURVE_CONES: usize => u32, "REG_HIT_CURVE_CONES" = 2;
    HIT_CURVE_ATTRIBUTES: usize => u32, "REG_HIT_CURVE_ATTRIBUTES" = 3;
    HIT_CURVE_STRIDE: usize => u32, "REG_HIT_CURVE_STRIDE" = 4;
    HIT_CURVE_HISTORY: usize => u32, "REG_HIT_CURVE_HISTORY" = 5;
    HIT_CURVE_REST: usize => u32, "REG_HIT_CURVE_REST" = 6;
    HIT_CURVE_COMPUTED: usize => u32, "REG_HIT_CURVE_COMPUTED" = 7;
    HIT_KIND_MASK: u32 => u32, "REG_HIT_KIND_MASK" = 0x38000000;
    HIT_KIND_GAUSSIAN: u32 => u32, "REG_HIT_KIND_GAUSSIAN" = 0x08000000;
    HIT_KIND_SPHERE: u32 => u32, "REG_HIT_KIND_SPHERE" = 0x18000000;
    // A `point_shape: disc` row; its authored record holds the unit normal (point_disc.slang).
    HIT_KIND_DISC: u32 => u32, "REG_HIT_KIND_DISC" = 0x10000000;
    HIT_KIND_CURVE: u32 => u32, "REG_HIT_KIND_CURVE" = 0x20000000;
    // A triangle record has zero kind bits. Its HIT_GEOMETRY_KIND word holds the
    // normal, tangent and rest byte offsets in bits 0-23, then these fields.
    HIT_TRIANGLE_DEFORMED: u32 => u32, "REG_HIT_TRIANGLE_DEFORMED" = 0x01000000;
    // The record addresses one point row's TLAS instance: word 1 is that row's
    // pose and HIT_PRIMITIVE_START its first primitive.
    HIT_TRIANGLE_POINT_ROW: u32 => u32, "REG_HIT_TRIANGLE_POINT_ROW" = 0x02000000;
    // The query transform also contains the row's disc frame. The decoded
    // corners already contain that frame in draw object space.
    HIT_TRIANGLE_DISC_FRAME: u32 => u32, "REG_HIT_TRIANGLE_DISC_FRAME" = 0x04000000;
    // How the record addresses vertices; HIT_TRIANGLE_ADDRESS means:
    HIT_TRIANGLE_POINTS_MASK: u32 => u32, "REG_HIT_TRIANGLE_POINTS_MASK" = 0xc0000000;
    // indexed vertices: the vertex stride in words.
    HIT_TRIANGLE_POINTS_NONE: u32 => u32, "REG_HIT_TRIANGLE_POINTS_NONE" = 0;
    // compact point rows (count, shape size, poses, shape) with one index copy
    // per row: unused for a whole draw; a row record's shape address.
    HIT_TRIANGLE_POINTS_COMPACT: u32 => u32, "REG_HIT_TRIANGLE_POINTS_COMPACT" = 0x40000000;
    // compact point rows drawn with one shape's connectivity: that index count
    // for a whole draw; a row record's shape address.
    HIT_TRIANGLE_POINTS_SHARED: u32 => u32, "REG_HIT_TRIANGLE_POINTS_SHARED" = 0x80000000;
    HIT_TRIANGLE_ADDRESS: usize => u32, "REG_HIT_TRIANGLE_ADDRESS" = 2;
    // Hit buffer array size: geometry pages, per-draw streams and deformed
    // ranges a scene's ray hits read (partially bound).
    RAY_HIT_BUFFERS: u32 => u32, "REG_RAY_HIT_BUFFERS" = 4096;
    // Decoupled visibility slots per pixel (passes/decoupled.rs): distinct triangles
    // a pixel keeps densely; further keys go to its overflow list (decoupled_slots.slang).
    /// Centroid connections retain one coverage word per record and dispatch.
    CAMERA_INDIRECT_BLOCK: u32 => u32, "REG_CAMERA_INDIRECT_BLOCK" = 4096;
    /// Single-sample records use the same connection budget as full 32-bit words.
    CAMERA_INDIRECT_SAMPLE_BLOCK: u32 => u32, "REG_CAMERA_INDIRECT_SAMPLE_BLOCK" = CAMERA_INDIRECT_BLOCK * 32;
    /// Evaluation count/capacity, centroid count, connection count, sampled count;
    /// pad the shared queue header to two uint4s before its work records.
    CAMERA_BIN_WORDS: u32 => u32, "REG_CAMERA_BIN_WORDS" = 6;
    CAMERA_BIN_DISPATCH_X: u32 => u32, "REG_CAMERA_BIN_DISPATCH_X" = 0;
    CAMERA_BIN_DISPATCH_Y: u32 => u32, "REG_CAMERA_BIN_DISPATCH_Y" = 1;
    CAMERA_BIN_DISPATCH_Z: u32 => u32, "REG_CAMERA_BIN_DISPATCH_Z" = 2;
    CAMERA_BIN_COUNT: u32 => u32, "REG_CAMERA_BIN_COUNT" = 3;
    CAMERA_BIN_BASE: u32 => u32, "REG_CAMERA_BIN_BASE" = 4;
    CAMERA_BIN_CURSOR: u32 => u32, "REG_CAMERA_BIN_CURSOR" = 5;
    CAMERA_BIN_GROUP_WIDTH: u32 => u32, "REG_CAMERA_BIN_GROUP_WIDTH" = 64;
    CAMERA_BIN_DISPATCH_LIMIT: u32 => u32, "REG_CAMERA_BIN_DISPATCH_LIMIT" = 65535;
    CAMERA_EVALUATION_COUNT: u32 => u32, "REG_CAMERA_EVALUATION_COUNT" = 0;
    CAMERA_EVALUATION_CAPACITY: u32 => u32, "REG_CAMERA_EVALUATION_CAPACITY" = 1;
    CAMERA_CENTROID_COUNT: u32 => u32, "REG_CAMERA_CENTROID_COUNT" = 2;
    CAMERA_COVERED_SAMPLES: u32 => u32, "REG_CAMERA_COVERED_SAMPLES" = 3;
    CAMERA_SAMPLED_COUNT: u32 => u32, "REG_CAMERA_SAMPLED_COUNT" = 4;
    CAMERA_INDIRECT_HEADER_WORDS: u32 => u32, "REG_CAMERA_INDIRECT_HEADER_WORDS" = 8;
    /// Existing camera indirect kernel workgroup width, also used by its argument writer.
    CAMERA_INDIRECT_GROUP: u32 => u32, "REG_CAMERA_INDIRECT_GROUP" = 64;
    VISIBILITY_SLOTS: u32 => u32, "REG_VISIBILITY_SLOTS" = 4;
    // Key words per visibility slot: draw + 1, object, primitive.
    VISIBILITY_KEY_WORDS: u32 => u32, "REG_VISIBILITY_KEY_WORDS" = 2;
    // Camera bin metadata: first result, sampled flag, count, centroid/lens sums and footprint.
    CAMERA_SINGLE_METADATA_WORDS: u32 => u32, "REG_CAMERA_SINGLE_METADATA_WORDS" = 3;
    CAMERA_EVALUATION_METADATA_WORDS: u32 => u32, "REG_CAMERA_EVALUATION_METADATA_WORDS" = 10;
    // Opaque table work maps source visibility records to compact band-local results.
    CAMERA_IMPLICIT_SLOTS: u32 => u32, "REG_CAMERA_IMPLICIT_SLOTS" = 64;
    CAMERA_PROBE_WORK: u32 => u32, "REG_CAMERA_PROBE_WORK" = 128;
    CAMERA_PROBE_LIT: u32 => u32, "REG_CAMERA_PROBE_LIT" = 256;
    /// This dispatch reads single-sample requests from the queue's high end.
    CAMERA_INDIRECT_SAMPLED: u32 => u32, "REG_CAMERA_INDIRECT_SAMPLED" = 512;
    CAMERA_SPATIAL_INCIDENT: u32 => u32, "REG_CAMERA_SPATIAL_INCIDENT" = 1024;
    CAMERA_INDIRECT_PER_SLOT: u32 => u32, "REG_CAMERA_INDIRECT_PER_SLOT" = 2;
    CAMERA_HEMISPHERE_WORDS: u32 => u32, "REG_CAMERA_HEMISPHERE_WORDS" = 11;
    CAMERA_SLOT_HEMISPHERE: u32 => u32, "REG_CAMERA_SLOT_HEMISPHERE" = 2048;
    CAMERA_EMPTY_REFRACTION_RECEIVERS: u32 => u32, "REG_CAMERA_EMPTY_REFRACTION_RECEIVERS" = 4096;
    CAMERA_INCIDENT_WORDS: u32 => u32, "REG_CAMERA_INCIDENT_WORDS" = 8;
    /// Per-spatial-light FP32 direct scale and shadowed radiance (2x float3).
    CAMERA_INCIDENT_LIGHT_WORDS: u32 => u32, "REG_CAMERA_INCIDENT_LIGHT_WORDS" = 6;
    // Slot diffusion: FP32 light/view position/coverage, FP16 radius/albedo and RGB9E5 ambient.
    VISIBILITY_DIFFUSION_WORDS: u32 => u32, "REG_VISIBILITY_DIFFUSION_WORDS" = 12;
    // Slot reflection receiver: full-precision eye-relative plane, shading normal and raster payload.
    // Twelve float4s retain both GGX lobes, sheet response, composition weighting
    // and prepared conductor compensation. Reflection records pack the live
    // components into half2 words; receiver planes stay FP32.
    // Store each word as its own slot-indexed field binding, so full-resolution
    // records do not require their combined allocation in one storage binding.
    REFLECTION_BSDF_VECTORS: u32 => u32, "REG_REFLECTION_BSDF_VECTORS" = 12;
    // Evaluation storage uses spare FP32 components in the reflected/normal
    // headers and BSDF vectors 9/10 to retain the last logical vector losslessly.
    REFLECTION_EVALUATION_VECTORS: u32 => u32, "REG_REFLECTION_EVALUATION_VECTORS" = 11;
    // Words 6..28 pack the live BSDF half components; words 29..31 retain
    // the slot's exact FP32 environment baseline so subtraction matches HDR colour.
    VISIBILITY_REFLECTION_WORDS: u32 => u32, "REG_VISIBILITY_REFLECTION_WORDS" = 32;
    // Maximum row distance read by incident reconstruction and its blocker probe.
    INCIDENT_GATHER_RADIUS: u32 => u32, "REG_INCIDENT_GATHER_RADIUS" = 12;
    // World-specular receiving is a Boolean; each class reconstructs independently.
    REFLECTION_GATHER_RADIUS: u32 => u32, "REG_REFLECTION_GATHER_RADIUS" = 16;
    REFLECTION_CLASSES: u32 => u32, "REG_REFLECTION_CLASSES" = 2;
    /// Bound full hit-shader scratch and work independently of image size.
    REFLECTION_DISPATCH_PIXELS: u32 => u32, "REG_REFLECTION_DISPATCH_PIXELS" = 16384;
    /// One u32 visibility mask word per pixel invocation.
    REFLECTION_BATCH_SAMPLES: u32 => u32, "REG_REFLECTION_BATCH_SAMPLES" = 32;
    /// Maximum straight-transmitting null-connection continuation rounds for
    /// secondary-hit reflection wavefronts (handles up to 8 straight-transmitting
    /// crossings followed by a 9th surface or sky; further crossings record
    /// `REFLECTION_CONTINUATION_OBJECT_WORD` and emit `reflection_continuation_limit`).
    REFLECTION_WAVEFRONT_CONTINUE_ROUNDS: u32 => u32, "REG_REFLECTION_WAVEFRONT_CONTINUE_ROUNDS" = 8;
    /// Diffuse GI retains all samples across bounded invocations, with or without media.
    GI_RAY_BATCH: u32 => u32, "REG_GI_RAY_BATCH" = 16;
    /// Bound the reconstruction footprint as a fraction of the view extent.
    GI_FILTER_MAX_STEP: u32 => u32, "REG_GI_FILTER_MAX_STEP" = 16;
    GI_FILTER_EXTENT_PER_STEP: u32 => u32, "REG_GI_FILTER_EXTENT_PER_STEP" = 64;
    MEDIUM_REFLECTION_RAY_BATCH: u32 => u32, "REG_MEDIUM_REFLECTION_RAY_BATCH" = 1;
    /// Retain boundary cursors only across a short primary-lighting depth batch.
    /// High bit of reflection dispatch pixel offset: merged slots exist even at one sample.
    REFLECTION_MERGED_SLOTS: u32 => u32, "REG_REFLECTION_MERGED_SLOTS" = 1 << 31;
    // Material-error buffer sentinels: larger than any supported Blend lobe count.
    PATH_BOUNDARY_OVERFLOW: u32 => u32, "REG_PATH_BOUNDARY_OVERFLOW" = u32::MAX;
    PATH_BOUNDARY_AMBIGUOUS: u32 => u32, "REG_PATH_BOUNDARY_AMBIGUOUS" = u32::MAX - 1;
    PATH_MEDIUM_MAJORANT: u32 => u32, "REG_PATH_MEDIUM_MAJORANT" = u32::MAX - 3;
    PATH_MEDIUM_WORK: u32 => u32, "REG_PATH_MEDIUM_WORK" = u32::MAX - 10;
    PATH_MEDIUM_INVALID: u32 => u32, "REG_PATH_MEDIUM_INVALID" = u32::MAX - 4;
    PATH_MEDIUM_DISTANCE: u32 => u32, "REG_PATH_MEDIUM_DISTANCE" = u32::MAX - 12;
    // InterlockedMax retains the highest diagnostic. Nonfinite output from an
    // incomplete reservation may be retried, so both output diagnostics must
    // rank below every independent failure that must refuse the attempt.
    /// Grow the ranked coverage pool before judging its provisional output.
    COVERAGE_ID_POOL_EXHAUSTED: u32 => u32, "REG_COVERAGE_ID_POOL_EXHAUSTED" = u32::MAX - 16;
    /// An inline ray query consumed its per-submission candidate budget;
    /// RAY_QUERY_BUDGET_SITE_WORD names the site so the host can grow the budget
    /// up to RAY_QUERY_MAX_CANDIDATE_ALLOWANCE and replay instead of refusing
    /// valid deep or repeated procedural geometry.
    RAY_QUERY_BUDGET_EXHAUSTED: u32 => u32, "REG_RAY_QUERY_BUDGET_EXHAUSTED" = u32::MAX - 17;
    /// Invalid scene-linear radiance refuses the exposure before publication.
    RADIANCE_NONFINITE: u32 => u32, "REG_RADIANCE_NONFINITE" = u32::MAX - 18;
    PATH_LAYOUT_INVALID: u32 => u32, "REG_PATH_LAYOUT_INVALID" = u32::MAX - 15;
    DISPLAY_NONFINITE: u32 => u32, "REG_DISPLAY_NONFINITE" = u32::MAX - 19;
    /// A view returned code values for a display other than the stage's destination: an independent failure.
    VIEW_DESTINATION: u32 => u32, "REG_VIEW_DESTINATION" = u32::MAX - 13;
    /// Invalid environment source radiance is independent of provisional output.
    ENVIRONMENT_INVALID: u32 => u32, "REG_ENVIRONMENT_INVALID" = u32::MAX - 14;
    /// Invalid generated camera ray or visibility interval.
    CAMERA_RAY_INVALID: u32 => u32, "REG_CAMERA_RAY_INVALID" = u32::MAX - 8;
    /// Invalid numeric output from an authored propagation segment.
    PATH_PROPAGATION_ERROR: u32 => u32, "REG_PATH_PROPAGATION_ERROR" = u32::MAX - 7;
    PATH_MEDIUM_DIVERGENT: u32 => u32, "REG_PATH_MEDIUM_DIVERGENT" = u32::MAX - 2;
    /// Cached opaque slot counts must fit the camera visibility budget.
    CAMERA_COVERAGE_INVALID: u32 => u32, "REG_CAMERA_COVERAGE_INVALID" = u32::MAX - 6;
    // Low 28 bits address a tap; high bits carry channel/normal metadata.
    MATERIAL_TAP_INDEX_MASK: u32 => u32, "REG_MATERIAL_TAP_INDEX_MASK" = 0x0fff_ffff;
    /// Invalid implicit scalar publication.
    IMPLICIT_INVALID: u32 => u32, "REG_IMPLICIT_INVALID" = u32::MAX - 5;
    /// A stateless geometry prefix produced nonfinite positions or frames.
    GEOMETRY_NONFINITE: u32 => u32, "REG_GEOMETRY_NONFINITE" = u32::MAX - 9;
    /// A bounded kernel loop reached its trip limit; LOOP_SITE_WORD names the loop.
    LOOP_EXHAUSTED: u32 => u32, "REG_LOOP_EXHAUSTED" = u32::MAX - 11;
    /// Diagnostics word holding the largest exhausted loop site; 0 is none.
    LOOP_SITE_WORD: u32 => u32, "REG_LOOP_SITE_WORD" = 20;
    /// Diagnostics word holding the largest ray-query site that consumed its
    /// per-submission candidate budget; 0 is none.
    RAY_QUERY_BUDGET_SITE_WORD: u32 => u32, "REG_RAY_QUERY_BUDGET_SITE_WORD" = 22;
    /// Diagnostic-only word holding the largest exhausted ray-query site whose
    /// final 64-candidate hash window observed low distinct candidate diversity;
    /// 0 is none. Never gates bounded replay: low suffix diversity does not
    /// prove non-termination, nor does high diversity prove termination.
    RAY_QUERY_LOW_DIVERSITY_SITE_WORD: u32 => u32, "REG_RAY_QUERY_LOW_DIVERSITY_SITE_WORD" = 23;
    /// Initial per-submission hang watchdog for inline ray-query candidate walks.
    /// AS-phase queries that consume this budget report RAY_QUERY_BUDGET_EXHAUSTED
    /// and grow Reservations::ray_query_candidates across submissions up to the
    /// explicit ceiling RAY_QUERY_MAX_CANDIDATE_ALLOWANCE instead of relying on
    /// an unprovable fixed primitive multiplier or suffix diversity heuristic.
    RAY_QUERY_CANDIDATE_ALLOWANCE: u32 => u32, "REG_RAY_QUERY_CANDIDATE_ALLOWANCE" = 65536;
    /// Hard safety ceiling for adaptive per-submission ray-query candidate growth
    /// (doubled crossing allowance stays well below u32::MAX with field headroom).
    RAY_QUERY_MAX_CANDIDATE_ALLOWANCE: u32 => u32, "REG_RAY_QUERY_MAX_CANDIDATE_ALLOWANCE" = 1 << 26;
    /// Each AS candidate may leave one deferred far crossing of a round cone.
    RAY_QUERY_CROSSING_ALLOWANCE: u32 => u32, "REG_RAY_QUERY_CROSSING_ALLOWANCE" = RAY_QUERY_CANDIDATE_ALLOWANCE * 2;
    /// Halving a nonempty 32-bit index range takes at most one comparison per bit.
    U32_SEARCH_STEPS: u32 => u32, "REG_U32_SEARCH_STEPS" = u32::BITS;
    /// One finite/infinite split, then median splits of at most a u32 count of
    /// units, then of at most a u32 count of sources inside one coincident run.
    LIGHT_TREE_MAX_DEPTH: u32 => u32, "REG_LIGHT_TREE_MAX_DEPTH" = 2 * u32::BITS + 1;
    /// A uniform rank among a coincident lamp run's members redraws a 32-bit
    /// word with probability below members / 2^32 <= 2^-9 (at most 2^23 lamps),
    /// so eight words all fail with probability below 2^-72.
    LAMP_RUN_RANK_DRAWS: u32 => u32, "REG_LAMP_RUN_RANK_DRAWS" = 8;
    /// Coverage/material and segment/scatter each have two distinct evaluation phases.
    PATH_TWO_PHASE_STEPS: u32 => u32, "REG_PATH_TWO_PHASE_STEPS" = 2;
    /// Dispatch allowance used by the Schwarzschild propagation oracle (propagation.rs).
    FLIGHT_DISPATCH_STEPS: u32 => u32, "REG_FLIGHT_DISPATCH_STEPS" = 200_000;
    /// The staged emission machine has six evaluation phases per authored segment.
    FLIGHT_EMISSION_WORK: u32 => u32, "REG_FLIGHT_EMISSION_WORK" = 6 * FLIGHT_DISPATCH_STEPS;
    /// Existing homogeneous random-walk work limit, including propagated segments.
    SUBSURFACE_WALK_ALLOWANCE: u32 => u32, "REG_SUBSURFACE_WALK_ALLOWANCE" = 4096;
    /// Bounded loop sites; names, limits and fixes are in LOOP_SITES.
    LOOP_SITE_GI_CANDIDATES: u32 => u32, "REG_LOOP_SITE_GI_CANDIDATES" = 1;
    LOOP_SITE_DIFFUSE_CANDIDATES: u32 => u32, "REG_LOOP_SITE_DIFFUSE_CANDIDATES" = 2;
    LOOP_SITE_SUBSURFACE_NEAREST: u32 => u32, "REG_LOOP_SITE_SUBSURFACE_NEAREST" = 109;
    LOOP_SITE_SUBSURFACE_QUERY: u32 => u32, "REG_LOOP_SITE_SUBSURFACE_QUERY" = 110;
    LOOP_SITE_GEOMETRIC_TRACE: u32 => u32, "REG_LOOP_SITE_GEOMETRIC_TRACE" = 5;
    LOOP_SITE_OPAQUE_SHADOW: u32 => u32, "REG_LOOP_SITE_OPAQUE_SHADOW" = 6;
    LOOP_SITE_RASTER_SUBSURFACE: u32 => u32, "REG_LOOP_SITE_RASTER_SUBSURFACE" = 7;
    LOOP_SITE_PROBE_BOUNDARY: u32 => u32, "REG_LOOP_SITE_PROBE_BOUNDARY" = 8;
    LOOP_SITE_CAMERA_GI: u32 => u32, "REG_LOOP_SITE_CAMERA_GI" = 9;
    LOOP_SITE_CURVE_ORIGIN: u32 => u32, "REG_LOOP_SITE_CURVE_ORIGIN" = 10;
    LOOP_SITE_REFLECTION_CROSSING: u32 => u32, "REG_LOOP_SITE_REFLECTION_CROSSING" = 11;
    LOOP_SITE_REFLECTION_TRIANGLE: u32 => u32, "REG_LOOP_SITE_REFLECTION_TRIANGLE" = 12;
    LOOP_SITE_SURFACE_SHADOW: u32 => u32, "REG_LOOP_SITE_SURFACE_SHADOW" = 14;
    LOOP_SITE_FIBRE_CANDIDATE: u32 => u32, "REG_LOOP_SITE_FIBRE_CANDIDATE" = 15;
    LOOP_SITE_SHADOW_CHORD: u32 => u32, "REG_LOOP_SITE_SHADOW_CHORD" = 16;
    LOOP_SITE_SHADOW_CONTAINMENT: u32 => u32, "REG_LOOP_SITE_SHADOW_CONTAINMENT" = 17;
    LOOP_SITE_DIELECTRIC_CURVE: u32 => u32, "REG_LOOP_SITE_DIELECTRIC_CURVE" = 18;
    LOOP_SITE_DIELECTRIC_CONTACT: u32 => u32, "REG_LOOP_SITE_DIELECTRIC_CONTACT" = 19;
    LOOP_SITE_DIELECTRIC_INTERIOR: u32 => u32, "REG_LOOP_SITE_DIELECTRIC_INTERIOR" = 20;
    LOOP_SITE_MEDIUM_CARRIER: u32 => u32, "REG_LOOP_SITE_MEDIUM_CARRIER" = 21;
    LOOP_SITE_CAMERA_FIELD: u32 => u32, "REG_LOOP_SITE_CAMERA_FIELD" = 22;
    LOOP_SITE_TRANSPARENT_FIELD: u32 => u32, "REG_LOOP_SITE_TRANSPARENT_FIELD" = 23;
    LOOP_SITE_DIFFUSE_FIELD: u32 => u32, "REG_LOOP_SITE_DIFFUSE_FIELD" = 24;
    LOOP_SITE_SHADOW_FIELD: u32 => u32, "REG_LOOP_SITE_SHADOW_FIELD" = 25;
    LOOP_SITE_EMITTER_FIELD: u32 => u32, "REG_LOOP_SITE_EMITTER_FIELD" = 26;
    LOOP_SITE_BLOCKER_FIELD: u32 => u32, "REG_LOOP_SITE_BLOCKER_FIELD" = 27;
    LOOP_SITE_MESH_EXIT: u32 => u32, "REG_LOOP_SITE_MESH_EXIT" = 28;
    LOOP_SITE_SOLID_IDENTITY: u32 => u32, "REG_LOOP_SITE_SOLID_IDENTITY" = 29;
    LOOP_SITE_CELL_INTERVAL: u32 => u32, "REG_LOOP_SITE_CELL_INTERVAL" = 30;
    LOOP_SITE_FIELD_DESCRIPTOR: u32 => u32, "REG_LOOP_SITE_FIELD_DESCRIPTOR" = 31;
    LOOP_SITE_MERGE_FIELD: u32 => u32, "REG_LOOP_SITE_MERGE_FIELD" = 32;
    LOOP_SITE_STAGED_CLOSEST: u32 => u32, "REG_LOOP_SITE_STAGED_CLOSEST" = 35;
    LOOP_SITE_FLIGHT_TRIANGLE: u32 => u32, "REG_LOOP_SITE_FLIGHT_TRIANGLE" = 36;
    LOOP_SITE_PATH_BLOCKERS: u32 => u32, "REG_LOOP_SITE_PATH_BLOCKERS" = 37;
    LOOP_SITE_SCREEN_DDA: u32 => u32, "REG_LOOP_SITE_SCREEN_DDA" = 38;
    LOOP_SITE_MEDIUM_BVH: u32 => u32, "REG_LOOP_SITE_MEDIUM_BVH" = 39;
    LOOP_SITE_EMITTER_TRIANGLE_SEARCH: u32 => u32, "REG_LOOP_SITE_EMITTER_TRIANGLE_SEARCH" = 41;
    LOOP_SITE_PROBE_BRICK_SEARCH: u32 => u32, "REG_LOOP_SITE_PROBE_BRICK_SEARCH" = 44;
    LOOP_SITE_FILTER_SEARCH: u32 => u32, "REG_LOOP_SITE_FILTER_SEARCH" = 45;
    LOOP_SITE_LAMP_SEARCH: u32 => u32, "REG_LOOP_SITE_LAMP_SEARCH" = 46;
    LOOP_SITE_LIGHT_PARENTS: u32 => u32, "REG_LOOP_SITE_LIGHT_PARENTS" = 47;
    LOOP_SITE_LIGHT_CHILDREN: u32 => u32, "REG_LOOP_SITE_LIGHT_CHILDREN" = 48;
    LOOP_SITE_BLOCKER_PHASE: u32 => u32, "REG_LOOP_SITE_BLOCKER_PHASE" = 49;
    LOOP_SITE_MEDIUM_SOURCE_PHASE: u32 => u32, "REG_LOOP_SITE_MEDIUM_SOURCE_PHASE" = 50;
    LOOP_SITE_ANALYTIC_LIGHTS: u32 => u32, "REG_LOOP_SITE_ANALYTIC_LIGHTS" = 52;
    LOOP_SITE_LAMP_COUNT: u32 => u32, "REG_LOOP_SITE_LAMP_COUNT" = 53;
    LOOP_SITE_LAMP_HITS: u32 => u32, "REG_LOOP_SITE_LAMP_HITS" = 111;
    LOOP_SITE_LAMP_RUN_ROOT: u32 => u32, "REG_LOOP_SITE_LAMP_RUN_ROOT" = 112;
    LOOP_SITE_LAMP_RUN_RANK: u32 => u32, "REG_LOOP_SITE_LAMP_RUN_RANK" = 113;
    LOOP_SITE_LAMP_PICK: u32 => u32, "REG_LOOP_SITE_LAMP_PICK" = 54;
    LOOP_SITE_SHADOW_BATCH: u32 => u32, "REG_LOOP_SITE_SHADOW_BATCH" = 55;
    LOOP_SITE_SHADOW_DOMAIN: u32 => u32, "REG_LOOP_SITE_SHADOW_DOMAIN" = 56;
    LOOP_SITE_MERGE_SORTED_INSERT: u32 => u32, "REG_LOOP_SITE_MERGE_SORTED_INSERT" = 57;
    LOOP_SITE_MERGE_INSERT: u32 => u32, "REG_LOOP_SITE_MERGE_INSERT" = 58;
    LOOP_SITE_MERGE_PASSES: u32 => u32, "REG_LOOP_SITE_MERGE_PASSES" = 59;
    LOOP_SITE_MERGE_RUNS: u32 => u32, "REG_LOOP_SITE_MERGE_RUNS" = 60;
    LOOP_SITE_MERGE_SPLIT: u32 => u32, "REG_LOOP_SITE_MERGE_SPLIT" = 61;
    LOOP_SITE_MERGE_NODES: u32 => u32, "REG_LOOP_SITE_MERGE_NODES" = 62;
    LOOP_SITE_MERGE_OUTPUT: u32 => u32, "REG_LOOP_SITE_MERGE_OUTPUT" = 63;
    LOOP_SITE_TRANSPARENT_FRAGMENT: u32 => u32, "REG_LOOP_SITE_TRANSPARENT_FRAGMENT" = 64;
    LOOP_SITE_BOUNDARY_INSERT: u32 => u32, "REG_LOOP_SITE_BOUNDARY_INSERT" = 65;
    LOOP_SITE_BOUNDARY_CLEAR: u32 => u32, "REG_LOOP_SITE_BOUNDARY_CLEAR" = 66;
    LOOP_SITE_BLOCKER_INSERT: u32 => u32, "REG_LOOP_SITE_BLOCKER_INSERT" = 67;
    LOOP_SITE_FLIGHT_BLOCKER_BATCH: u32 => u32, "REG_LOOP_SITE_FLIGHT_BLOCKER_BATCH" = 68;
    LOOP_SITE_SHADE_BLOCKER_BATCH: u32 => u32, "REG_LOOP_SITE_SHADE_BLOCKER_BATCH" = 69;
    LOOP_SITE_CAMERA_METADATA_SLOTS: u32 => u32, "REG_LOOP_SITE_CAMERA_METADATA_SLOTS" = 70;
    LOOP_SITE_CAMERA_INDIRECT_RECEIVER_SLOTS: u32 => u32, "REG_LOOP_SITE_CAMERA_INDIRECT_RECEIVER_SLOTS" = 71;
    LOOP_SITE_CAMERA_VISIT_SLOTS: u32 => u32, "REG_LOOP_SITE_CAMERA_VISIT_SLOTS" = 72;
    LOOP_SITE_INCIDENT_NEIGHBOR_SLOTS: u32 => u32, "REG_LOOP_SITE_INCIDENT_NEIGHBOR_SLOTS" = 73;
    LOOP_SITE_INCIDENT_SOURCE_SLOTS: u32 => u32, "REG_LOOP_SITE_INCIDENT_SOURCE_SLOTS" = 74;
    LOOP_SITE_REFLECTION_NEIGHBOR_SLOTS: u32 => u32, "REG_LOOP_SITE_REFLECTION_NEIGHBOR_SLOTS" = 75;
    LOOP_SITE_DIFFUSION_RECEIVERS: u32 => u32, "REG_LOOP_SITE_DIFFUSION_RECEIVERS" = 76;
    LOOP_SITE_DIFFUSION_TAPS: u32 => u32, "REG_LOOP_SITE_DIFFUSION_TAPS" = 77;
    LOOP_SITE_COMPOSITION_PASSES: u32 => u32, "REG_LOOP_SITE_COMPOSITION_PASSES" = 78;
    LOOP_SITE_COMPOSITION_RUNS: u32 => u32, "REG_LOOP_SITE_COMPOSITION_RUNS" = 79;
    LOOP_SITE_COMPOSITION_SPLIT: u32 => u32, "REG_LOOP_SITE_COMPOSITION_SPLIT" = 80;
    LOOP_SITE_COMPOSITION_NODES: u32 => u32, "REG_LOOP_SITE_COMPOSITION_NODES" = 81;
    LOOP_SITE_COMPOSITION_OUTPUT: u32 => u32, "REG_LOOP_SITE_COMPOSITION_OUTPUT" = 82;
    LOOP_SITE_REFLECTION_SLOT_SCAN: u32 => u32, "REG_LOOP_SITE_REFLECTION_SLOT_SCAN" = 83;
    LOOP_SITE_REFLECTION_TRACE_SAMPLES: u32 => u32, "REG_LOOP_SITE_REFLECTION_TRACE_SAMPLES" = 85;
    LOOP_SITE_REFLECTION_GATHER_SAMPLES: u32 => u32, "REG_LOOP_SITE_REFLECTION_GATHER_SAMPLES" = 86;
    LOOP_SITE_REFLECTION_RESOLVE: u32 => u32, "REG_LOOP_SITE_REFLECTION_RESOLVE" = 114;
    LOOP_SITE_ANALYTIC_FLIGHT: u32 => u32, "REG_LOOP_SITE_ANALYTIC_FLIGHT" = 88;
    LOOP_SITE_PROPAGATED_SHADOW: u32 => u32, "REG_LOOP_SITE_PROPAGATED_SHADOW" = 90;
    LOOP_SITE_CLOSEST_FLIGHT: u32 => u32, "REG_LOOP_SITE_CLOSEST_FLIGHT" = 91;
    LOOP_SITE_EMISSION_FLIGHT: u32 => u32, "REG_LOOP_SITE_EMISSION_FLIGHT" = 92;
    LOOP_SITE_FIBRE_RETRACE: u32 => u32, "REG_LOOP_SITE_FIBRE_RETRACE" = 93;
    LOOP_SITE_PENDING_CAMERA: u32 => u32, "REG_LOOP_SITE_PENDING_CAMERA" = 94;
    LOOP_SITE_MEDIUM_RADIANCE_SUM: u32 => u32, "REG_LOOP_SITE_MEDIUM_RADIANCE_SUM" = 95;
    LOOP_SITE_RATIO_PROPOSALS: u32 => u32, "REG_LOOP_SITE_RATIO_PROPOSALS" = 96;
    LOOP_SITE_STRAIGHT_TRANSMISSION: u32 => u32, "REG_LOOP_SITE_STRAIGHT_TRANSMISSION" = 97;
    LOOP_SITE_MEDIUM_INTERVALS: u32 => u32, "REG_LOOP_SITE_MEDIUM_INTERVALS" = 98;
    LOOP_SITE_MEDIUM_REQUESTS: u32 => u32, "REG_LOOP_SITE_MEDIUM_REQUESTS" = 99;
    LOOP_SITE_MEDIUM_COLLISIONS: u32 => u32, "REG_LOOP_SITE_MEDIUM_COLLISIONS" = 100;
    LOOP_SITE_SHADOW_INTERVALS: u32 => u32, "REG_LOOP_SITE_SHADOW_INTERVALS" = 101;
    LOOP_SITE_BOUNDARY_BITMAP: u32 => u32, "REG_LOOP_SITE_BOUNDARY_BITMAP" = 102;
    LOOP_SITE_REFRACTION_QUERY: u32 => u32, "REG_LOOP_SITE_REFRACTION_QUERY" = 103;
    LOOP_SITE_PANE_QUERY: u32 => u32, "REG_LOOP_SITE_PANE_QUERY" = 104;
    LOOP_SITE_MESH_TREE_DESCENT: u32 => u32, "REG_LOOP_SITE_MESH_TREE_DESCENT" = 105;
    /// Contention work budget, allowing 16 retries for every lane of 1024 full 64-lane groups contending on one word.
    SIM_ATOMIC_ATTEMPTS: u32 => u32, "REG_SIM_ATOMIC_ATTEMPTS" = 1048576;
    LOOP_SITE_SIM_COMPARE: u32 => u32, "REG_LOOP_SITE_SIM_COMPARE" = 107;
    LOOP_SITE_SIM_FLOAT_ADD: u32 => u32, "REG_LOOP_SITE_SIM_FLOAT_ADD" = 108;
    LOOP_SITE_PILOT_DOUBLING: u32 => u32, "REG_LOOP_SITE_PILOT_DOUBLING" = 106;
    // Camera refraction continuation work allowance, counting every interface
    // event and every skipped (opacity-rejected) hit. Roulette has no maximum
    // event count and a lossless trapped path keeps survival at one, so this
    // is a named work limit, not a geometric one; real shots use tens.
    REFRACTION_WALK_STEPS: u32 => u32, "REG_REFRACTION_WALK_STEPS" = 4096;
    LOOP_SITE_REFRACTION_WALK: u32 => u32, "REG_LOOP_SITE_REFRACTION_WALK" = 3;
    LOOP_SITE_FIELD_MARCH: u32 => u32, "REG_LOOP_SITE_FIELD_MARCH" = 4;
    // GPU ABI: words per texture tap in the material word buffer (table word, flags, a 2x2
    // UV matrix and offset). Matches REG_MATERIAL_TAP_WORDS.
    MATERIAL_TAP_WORDS: usize => u32, "REG_MATERIAL_TAP_WORDS" = 9;
    // Irradiance volume probe record (probes.rs): per colour channel the mean
    // radiance and twice the cosine-weighted direction moment (L1 SH as E/pi = a + b.n),
    // then (front-facing hit ratio, -, -, -).
    PROBE_VEC4S: usize => u32, "REG_PROBE_VEC4S" = 4;
    // Octahedral depth-moment texels per side and probe (Chebyshev visibility).
    PROBE_VISIBILITY_SIDE: usize => u32, "REG_PROBE_VISIBILITY_SIDE" = 8;
    // Directional-provider atlas: 8/4/2/1 levels, RGB + World visibility and
    // first/second distance moments (three float2 pairs per texel).
    PROBE_RADIANCE_SIDE: u32 => u32, "REG_PROBE_RADIANCE_SIDE" = 8;
    PROBE_RADIANCE_TEXELS: u32 => u32, "REG_PROBE_RADIANCE_TEXELS" = 85;
    PROBE_RADIANCE_PAIRS: u32 => u32, "REG_PROBE_RADIANCE_PAIRS" = 3;
    PROBE_RADIANCE_SH_PAIRS: u32 => u32, "REG_PROBE_RADIANCE_SH_PAIRS" = 6;
    // Probe update threads per workgroup, and workgroups per dispatch row.
    PROBE_GROUP: u32 => u32, "REG_PROBE_GROUP" = 64;
    PROBE_DISPATCH_WIDTH: u32 => u32, "REG_PROBE_DISPATCH_WIDTH" = 4096;
    // Existing light ABI padding carries the inherited ray-contribution mask.
    LIGHT_CONTRIBUTION_WORD: usize => u32, "REG_LIGHT_CONTRIBUTION_WORD" = 0;
    // Path consumers retain ray permissions independently of map faces. Keep the
    // ray words independent, with the complete scalar block aligned to float4.
    LIGHT_RAY_WORD: usize => u32, "REG_LIGHT_RAY_WORD" = 2;
    LIGHT_RAY_LINK_WORD: usize => u32, "REG_LIGHT_RAY_LINK_WORD" = 3;
    EMITTER_OUTWARD_SPHERE: f32 => f32, "REG_EMITTER_OUTWARD_SPHERE" = 1.;
    EMITTER_TWO_SIDED_SPHERE: f32 => f32, "REG_EMITTER_TWO_SIDED_SPHERE" = 2.;
    EMITTER_RECEIVER_DISK: f32 => f32, "REG_EMITTER_RECEIVER_DISK" = 3.;
    LIGHT_RAY_SHADOWED: u32 => u32, "REG_LIGHT_RAY_SHADOWED" = 1;
    LIGHT_RAY_SHADOWED_BY_ALL: u32 => u32, "REG_LIGHT_RAY_SHADOWED_BY_ALL" = 2;
    // Installed caster topology: no draw needs a candidate opacity test.
    LIGHT_RAY_OPAQUE: u32 => u32, "REG_LIGHT_RAY_OPAQUE" = 8;
    LIGHT_RAY_PHOTON: u32 => u32, "REG_LIGHT_RAY_PHOTON" = 16;
    LIGHT_RAY_PHOTON_CANDIDATE: u32 => u32, "REG_LIGHT_RAY_PHOTON_CANDIDATE" = 32;
    // Frame.integrator.w retains transport flags below its camera-budget ray sequence offset.
    EMITTER_WEIGHT_GROUP: u32 => u32, "REG_EMITTER_WEIGHT_GROUP" = 64;
    INTEGRATOR_SUBSURFACE_THICKNESS: u32 => u32, "REG_INTEGRATOR_SUBSURFACE_THICKNESS" = 1;
    // Blocking uses deterministic central emitter quadrature, avoiding low-budget light noise.
    INTEGRATOR_STUDIO_CONTACT: u32 => u32, "REG_INTEGRATOR_STUDIO_CONTACT" = 32;
    INTEGRATOR_STUDIO_CLAY: u32 => u32, "REG_INTEGRATOR_STUDIO_CLAY" = 16;
    INTEGRATOR_OBJECT_GREY: u32 => u32, "REG_INTEGRATOR_OBJECT_GREY" = 8;
    INTEGRATOR_BASE_COLOR_EMISSION: u32 => u32, "REG_INTEGRATOR_BASE_COLOR_EMISSION" = 4;
    INTEGRATOR_PREVIS_CENTER: u32 => u32, "REG_INTEGRATOR_PREVIS_CENTER" = 2;
    // Reciprocal golden ratio seeds a coprime rank-one lattice with one sample per row/column.
    SAMPLE_LATTICE_RATIO: f32 => f32, "REG_SAMPLE_LATTICE_RATIO" = 0.618_034;
    // Last scalar light padding word contains the illuminates group mask.
    LIGHT_LINK_WORD: usize => u32, "REG_LIGHT_LINK_WORD" = 1;
    // Separate wildcard bit: explicit all 32 groups must still exclude ungrouped objects.
    LIGHT_LINK_ALL: u32 => u32, "REG_LIGHT_LINK_ALL" = 64;
    // Packed mesh-medium descriptor: object, BVH root/end, program/input base.
    MEDIUM_BOUND_WORDS: usize => u32, "REG_MEDIUM_BOUND_WORDS" = 6;
    // Spatial medium table columns shared by installation, diagnostics and transport.
    SPATIAL_KIND: usize => u32, "REG_SPATIAL_KIND" = 0;
    SPATIAL_DIMS: usize => u32, "REG_SPATIAL_DIMS" = SPATIAL_KIND + 1;
    SPATIAL_LOW: usize => u32, "REG_SPATIAL_LOW" = SPATIAL_DIMS + 3;
    SPATIAL_HIGH: usize => u32, "REG_SPATIAL_HIGH" = SPATIAL_LOW + 3;
    SPATIAL_DATA: usize => u32, "REG_SPATIAL_DATA" = SPATIAL_HIGH + 3;
    SPATIAL_SIDE: usize => u32, "REG_SPATIAL_SIDE" = 4;
    SPATIAL_CELLS: usize => u32, "REG_SPATIAL_CELLS" = SPATIAL_SIDE.pow(3);
    SPATIAL_KNOT_WORDS: usize => u32, "REG_SPATIAL_KNOT_WORDS" = 2;
    SPATIAL_TABLE_WORDS: usize => u32, "REG_SPATIAL_TABLE_WORDS" = SPATIAL_DATA + SPATIAL_KNOT_WORDS * SPATIAL_CELLS;
    // Declared-ceiling flag in the table header.
    MEDIUM_INTERVAL_LIMIT: usize => u32, "REG_MEDIUM_INTERVAL_LIMIT" = 19;
    MEDIUM_CEILING_FLAG: usize => u32, "REG_MEDIUM_CEILING_FLAG" = 18;
    // Light-link groups of the environment light carrying the world medium.
    MEDIUM_WORLD_GROUPS: usize => u32, "REG_MEDIUM_WORLD_GROUPS" = 6;
    // Record offsets counted backwards from the first material input.
    MEDIUM_SPATIAL_DIRECTORY_BACK: usize => u32, "REG_MEDIUM_SPATIAL_DIRECTORY_BACK" = 6;
    MEDIUM_CEILING_BINDING_BACK: usize => u32, "REG_MEDIUM_CEILING_BINDING_BACK" = 3;
    MEDIUM_CEILING_VALUE_BACK: usize => u32, "REG_MEDIUM_CEILING_VALUE_BACK" = 2;
    MEDIUM_TRACKING_BOUND_BACK: usize => u32, "REG_MEDIUM_TRACKING_BOUND_BACK" = 1;
    MEDIUM_VACUUM_END_BACK: usize => u32, "REG_MEDIUM_VACUUM_END_BACK" = 4;
    MEDIUM_VACUUM_START_BACK: usize => u32, "REG_MEDIUM_VACUUM_START_BACK" = 5;
    // Threaded boundary node: min.xyz/escape, max.xyz/leaf triangle count.
    MEDIUM_BVH_WORDS: usize => u32, "REG_MEDIUM_BVH_WORDS" = 8;
    // Per path solid: object-space bounds lo.xyz, hi.xyz, then the object row placing them.
    /// Linear inverse-CDF intervals for the fixed Cycles Blackman–Harris film.
    PATH_FILTER_INTERVALS: usize => u32, "REG_PATH_FILTER_INTERVALS" = 1024;
    PATH_SOLID_WORDS: usize => u32, "REG_PATH_SOLID_WORDS" = 7;
    // MaterialRecord.extra.w stores the subsurface flag below the surface bucket.
    MATERIAL_SUBSURFACE_BIT: u32 => u32, "REG_MATERIAL_SUBSURFACE_BIT" = 1;
    MATERIAL_SURFACE_BUCKET_SHIFT: u32 => u32, "REG_MATERIAL_SURFACE_BUCKET_SHIFT" = 1;
    // glTF COLOR_0 multiplies baseColor; authored OpenPBR does not consume vertex colour.
    // Null interface retained solely to bound participating coefficients.
    FLAG_INTERIOR_MEDIUM: u32 => u32, "REG_FLAG_INTERIOR_MEDIUM" = 1 << 22;
    FLAG_MEDIUM_BOUNDARY: u32 => u32, "REG_FLAG_MEDIUM_BOUNDARY" = 32;
    // Imported unlit base colour becomes emission after texture and vertex decoding.
    // Stable descriptor layout for ordinary imports and setup; larger tables grow normally.
    MATERIAL_TEXTURE_LUMA: u32 => u32, "REG_MATERIAL_TEXTURE_LUMA" = 1 << 30;
    MATERIAL_TEXTURE_LUMA_ALPHA: u32 => u32, "REG_MATERIAL_TEXTURE_LUMA_ALPHA" = 1 << 31;
    MATERIAL_TEXTURE_CAPACITY: u32 => u32, "REG_MATERIAL_TEXTURE_CAPACITY" = 64;
    MATERIAL_SAMPLER_CAPACITY: u32 => u32, "REG_MATERIAL_SAMPLER_CAPACITY" = 16;
    // Imported textured materials retain covered-sample evaluation on the shared table path.
    FLAG_SAMPLE_MATERIAL: u32 => u32, "REG_FLAG_SAMPLE_MATERIAL" = 128;
    // A full packed surface precedes the two callable slots and input words.
    FLAG_SURFACE_DIFFERENTIALS: u32 => u32, "REG_FLAG_SURFACE_DIFFERENTIALS" = 4096;
    FLAG_CONSTANT_SURFACE: u32 => u32, "REG_FLAG_CONSTANT_SURFACE" = 1 << 18;
    FLAG_NO_SURFACE_SCATTER: u32 => u32, "REG_FLAG_NO_SURFACE_SCATTER" = 1 << 16;
    FLAG_LIT_HOOK: u32 => u32, "REG_FLAG_LIT_HOOK" = 1 << 17;
    FLAG_LIT_READS_DIRECTION: u32 => u32, "REG_FLAG_LIT_READS_DIRECTION" = 1 << 23;
    FLAG_LIT_IGNORES_RGB: u32 => u32, "REG_FLAG_LIT_IGNORES_RGB" = 1 << 19;
    FLAG_FRACTIONAL_COVERAGE: u32 => u32, "REG_FLAG_FRACTIONAL_COVERAGE" = 1 << 21;
    FLAG_TERMINAL_LIT: u32 => u32, "REG_FLAG_TERMINAL_LIT" = 1 << 20;
    // A covered point may pass a straight path connection (a thin sheet, or a
    // solid whose relative IOR can be one): materials::PendingMaterial::null_connection.
    FLAG_NO_PROGRAM_EMISSION: u32 => u32, "REG_FLAG_NO_PROGRAM_EMISSION" = 2048;
    FLAG_CONSTANT_PROGRAM_EMISSION: u32 => u32, "REG_FLAG_CONSTANT_PROGRAM_EMISSION" = 1024;
    FLAG_NO_FRONT_EMISSION: u32 => u32, "REG_FLAG_NO_FRONT_EMISSION" = 1 << 28;
    FLAG_NO_BACK_EMISSION: u32 => u32, "REG_FLAG_NO_BACK_EMISSION" = 1 << 29;
    FLAG_OPAQUE_BLOCKER: u32 => u32, "REG_FLAG_OPAQUE_BLOCKER" = 512;
    FLAG_RASTER_OPAQUE_BLOCKER: u32 => u32, "REG_FLAG_RASTER_OPAQUE_BLOCKER" = 1 << 30;
    FLAG_DARK_SOURCE: u32 => u32, "REG_FLAG_DARK_SOURCE" = 8192;
    FLAG_NO_SOLID_BOUNDARY: u32 => u32, "REG_FLAG_NO_SOLID_BOUNDARY" = 16384;
    FLAG_CONSTANT_BOUNDARY: u32 => u32, "REG_FLAG_CONSTANT_BOUNDARY" = 32768;
    // Matched-interior surface eligibility proven from the material closure.
    FLAG_BOUNDARY_MATCH_KNOWN: u32 => u32, "REG_FLAG_BOUNDARY_MATCH_KNOWN" = 16;
    FLAG_BOUNDARY_MATCH_SURFACE: u32 => u32, "REG_FLAG_BOUNDARY_MATCH_SURFACE" = 1 << 31;
    FLAG_NULL_CONNECTION: u32 => u32, "REG_FLAG_NULL_CONNECTION" = 256;
    FLAG_GLTF_DIELECTRIC_SPECULAR: u32 => u32, "REG_FLAG_GLTF_DIELECTRIC_SPECULAR" = 1 << 24;
    // Material coverage is provably unit opacity everywhere (no discard, cutout,
    // vertex alpha, texture alpha or fractional program opacity).
    FLAG_FULL_COVERAGE: u32 => u32, "REG_FLAG_FULL_COVERAGE" = 1 << 25;
    // Material can cast refractive photon caustics (Materials::caustic_caster).
    FLAG_CAUSTIC_CASTER: u32 => u32, "REG_FLAG_CAUSTIC_CASTER" = 1 << 26;
    // Material can receive photon caustics (Materials::photon_receiver).
    FLAG_PHOTON_RECEIVER: u32 => u32, "REG_FLAG_PHOTON_RECEIVER" = 1 << 27;
    FLAG_GLTF_UNLIT: u32 => u32, "REG_FLAG_GLTF_UNLIT" = 64;
    FLAG_VERTEX_COLOR: u32 => u32, "REG_FLAG_VERTEX_COLOR" = 8;
    // One fractional crossing per tap, plus the two endpoints.
    // math: pi, retaining the environment convolution literal.
    // MaterialRecord tag.z bits and texture-tap flags share this registry.
    FLAG_DOUBLE_SIDED: u32 => u32, "REG_FLAG_DOUBLE_SIDED" = 2;
    FLAG_VERTEX_ALPHA: u32 => u32, "REG_FLAG_VERTEX_ALPHA" = 4;
    FLAG_UV_SECOND: u32 => u32, "REG_FLAG_UV_SECOND" = 1;
    FLAG_UV_BASIS: u32 => u32, "REG_FLAG_UV_BASIS" = 2;
    // Device-owned BRDF atlas, shared by every scene and evaluator.
    BRDF_SIZE: u32 => u32, "REG_BRDF_SIZE" = 128;
    BRDF_ALBEDO_SIZE: u32 => u32, "REG_BRDF_ALBEDO_SIZE" = 64;
    BRDF_IOR_STEPS: u32 => u32, "REG_BRDF_IOR_STEPS" = 64;
    BRDF_HEIGHT: u32 => u32, "REG_BRDF_HEIGHT" = BRDF_SIZE + ((BRDF_IOR_STEPS + 2) / 2) * BRDF_ALBEDO_SIZE;
    FILM_LUT_ROWS: u32 => u32, "REG_FILM_LUT_ROWS" = 512;
    // Matched-film atlas coordinates. The offline bake reads these literals.
    FILM_LUT_ZERO_ROW: u32 => u32, "REG_FILM_LUT_ZERO_ROW" = 64;
    FILM_LUT_REFERENCE_NM: f32 => f32, "REG_FILM_LUT_REFERENCE_NM" = 550.0;
    FILM_LUT_EVANESCENT_LIMIT_NM: f32 => f32, "REG_FILM_LUT_EVANESCENT_LIMIT_NM" = 550.0;
    FILM_LUT_PROPAGATING_LIMIT_NM: f32 => f32, "REG_FILM_LUT_PROPAGATING_LIMIT_NM" = 3300.0;
    // Allocate the finest path steps while the first Airy zero crosses the observer.
    FILM_LUT_BLUE_NM: f32 => f32, "REG_FILM_LUT_BLUE_NM" = 390.0;
    FILM_LUT_RED_NM: f32 => f32, "REG_FILM_LUT_RED_NM" = 770.0;
    FILM_LUT_BLUE_ROW: u32 => u32, "REG_FILM_LUT_BLUE_ROW" = 124;
    FILM_LUT_RED_ROW: u32 => u32, "REG_FILM_LUT_RED_ROW" = 225;
    FILM_LUT_SINHC_QUADRATIC: f32 => f32, "REG_FILM_LUT_SINHC_QUADRATIC" = 0.16666666666666667;
    FILM_LUT_SINHC_QUARTIC: f32 => f32, "REG_FILM_LUT_SINHC_QUARTIC" = 0.008333333333333333;
    BRDF_ATLAS_HEIGHT: u32 => u32, "REG_BRDF_ATLAS_HEIGHT" = BRDF_HEIGHT + FILM_LUT_ROWS;

    // Coated dielectric directional and mean fits, packed after the base slabs.
    COATED_FILM_MU: u32 => u32, "REG_COATED_FILM_MU" = 25;
    COATED_FILM_MU_MEASURE_POWER: u32 => u32, "REG_COATED_FILM_MU_MEASURE_POWER" = 3;
    COATED_FILM_TAIL_PLANE: u32 => u32, "REG_COATED_FILM_TAIL_PLANE" = 1;
    COATED_FILM_ROUGHNESS: u32 => u32, "REG_COATED_FILM_ROUGHNESS" = 21;
    COATED_FILM_ANISOTROPY: u32 => u32, "REG_COATED_FILM_ANISOTROPY" = 11;
    // Adjacent cubic azimuth spans share one endpoint.
    COATED_FILM_AZIMUTH_SPANS: u32 => u32, "REG_COATED_FILM_AZIMUTH_SPANS" = 2;
    COATED_FILM_AZIMUTH: u32 => u32, "REG_COATED_FILM_AZIMUTH" = 3 * COATED_FILM_AZIMUTH_SPANS + 1;
    COATED_FILM_IOR_HALF: u32 => u32, "REG_COATED_FILM_IOR_HALF" = COATED_FILM_IOR_KNOTS.len() as u32;
    COATED_FILM_IOR: u32 => u32, "REG_COATED_FILM_IOR" = 2 * COATED_FILM_IOR_HALF - 1;
    COATED_FILM_GROUPS: u32 => u32, "REG_COATED_FILM_GROUPS" = 4;
    COATED_FILM_COLUMNS: u32 => u32, "REG_COATED_FILM_COLUMNS" = 9;
    COATED_FILM_ROWS: u32 => u32, "REG_COATED_FILM_ROWS" = 11;
    SCATTERING_FIT_BASE_DEPTH: u32 => u32, "REG_SCATTERING_FIT_BASE_DEPTH" = 46;
    COATED_FILM_GRAZING_END_ROW: u32 => u32, "REG_COATED_FILM_GRAZING_END_ROW" = 4;
    COATED_FILM_GRAZING_LIMIT: u32 => u32, "REG_COATED_FILM_GRAZING_LIMIT" = 25;
    COATED_FILM_GRAZING_SCALE: u32 => u32, "REG_COATED_FILM_GRAZING_SCALE" = 3;
    COATED_FILM_TILE_WIDTH: u32 => u32, "REG_COATED_FILM_TILE_WIDTH" = COATED_FILM_MU + 1;
    COATED_FILM_TILES_PER_SLAB: u32 => u32, "REG_COATED_FILM_TILES_PER_SLAB" = COATED_FILM_COLUMNS * COATED_FILM_ROWS;
    COATED_FILM_WIDTH: u32 => u32, "REG_COATED_FILM_WIDTH" = COATED_FILM_COLUMNS * COATED_FILM_TILE_WIDTH;
    COATED_FILM_HEIGHT: u32 => u32, "REG_COATED_FILM_HEIGHT" = COATED_FILM_ROWS * COATED_FILM_ROUGHNESS;
    COATED_FILM_DEPTH: u32 => u32, "REG_COATED_FILM_DEPTH" =
        ((COATED_FILM_ANISOTROPY * COATED_FILM_IOR * COATED_FILM_GROUPS + COATED_FILM_TILES_PER_SLAB - 1) / COATED_FILM_TILES_PER_SLAB) * COATED_FILM_AZIMUTH;

    // Quadrature budget for the same dielectric integral without a bound LUT.
    DIELECTRIC_ALBEDO_SAMPLES: u32 => u32, "REG_DIELECTRIC_ALBEDO_SAMPLES" = 512;
    REG_PI: f32 => f32, "REG_PI" = PI;
    REG_TAU: f32 => f32, "REG_TAU" = TAU;
    // numerical safety epsilon: prevents singular zero-roughness GGX sampling.
    MIN_ALPHA: f32 => f32, "REG_GGX_ALPHA_MIN" = 0.0001;
    UINT_SCALE: f32 => f32, "REG_UINT_SCALE" = 0.000000059604644775390625;
    COSINE_MIN: f32 => f32, "REG_COSINE_MIN" = 1e-7;
    RNG_MIX_A: u32 => u32, "REG_RNG_MIX_A" = 0x7feb352d;
    RNG_MIX_B: u32 => u32, "REG_RNG_MIX_B" = 0x846ca68b;
    SAMPLE_PERMUTATION_BITS: u32 => u32, "REG_SAMPLE_PERMUTATION_BITS" = 16;
    SAMPLE_PERMUTATION_CHOICES: u32 => u32, "REG_SAMPLE_PERMUTATION_CHOICES" = 1 << SAMPLE_PERMUTATION_BITS;
    SAMPLE_PERMUTATION_MASK: u32 => u32, "REG_SAMPLE_PERMUTATION_MASK" = SAMPLE_PERMUTATION_CHOICES - 1;
    SAMPLE_HASH_MIX: u32 => u32, "REG_SAMPLE_HASH_MIX" = 0x45d9f3b;
    // Golden-ratio word step decorrelates streams and keeps dither independent of image width.
    RNG_PIXEL_MIX: u32 => u32, "REG_PIXEL_HASH_STREAM_STEP" = 0x9e3779b9;
    RNG_SAMPLE_MIX: u32 => u32, "REG_RNG_SAMPLE_MIX" = 0x85ebca6b;
}

/// A bounded kernel loop: what the host names when its site is reported.
pub enum LoopLimit { Fixed(u32), Installed(&'static str) }

impl std::fmt::Display for LoopLimit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Fixed(value) => write!(f, "{value} iterations"),
            Self::Installed(source) => f.write_str(source),
        }
    }
}

pub struct LoopSite { pub site: u32, pub name: &'static str, pub limit: LoopLimit, pub fix: &'static str }
/// Adaptive per-submission candidate budget for inline ray-query walks
/// (frame.integrator.y, grown across submissions on advancing budget exhaustion).
const ADAPTIVE_CANDIDATE_ALLOWANCE: &str = "the per-submission ray-query candidate budget (starts at 65,536 and grows for advancing traversals)";
const ADAPTIVE_CROSSING_ALLOWANCE: &str = "twice the per-submission ray-query candidate budget (with saturation for deferred curve crossings)";
/// Every site a kernel reports through `loop_exhausted` or `ray_query_exhausted` (loop_bound.slang).
pub const LOOP_SITES: &[LoopSite] = &[
    LoopSite { site: LOOP_SITE_GI_CANDIDATES, name: "GI ray candidate walk (gi_ray.slang gi_pixel)",
        limit: LoopLimit::Installed(ADAPTIVE_CANDIDATE_ALLOWANCE), fix: "reduce stacked cutout or blended geometry along diffuse rays" },
    LoopSite { site: LOOP_SITE_DIFFUSE_CANDIDATES, name: "diffuse visibility candidate walk (ray_coverage.slang diffuse_ray_occluded)",
        limit: LoopLimit::Installed(ADAPTIVE_CROSSING_ALLOWANCE), fix: "reduce stacked cutout or blended geometry along diffuse rays" },
    LoopSite { site: LOOP_SITE_SUBSURFACE_NEAREST, name: "path subsurface nearest boundary candidates (path_subsurface.slang subsurface_boundary)",
        limit: LoopLimit::Fixed(RAY_QUERY_CANDIDATE_ALLOWANCE), fix: "reduce overlapping geometry along subsurface flights" },
    LoopSite { site: LOOP_SITE_SUBSURFACE_QUERY, name: "path subsurface identity-filtered boundary candidates (path_subsurface.slang subsurface_boundary)",
        limit: LoopLimit::Fixed(RAY_QUERY_CANDIDATE_ALLOWANCE), fix: "reduce overlapping geometry along subsurface flights" },
    LoopSite { site: LOOP_SITE_GEOMETRIC_TRACE, name: "geometric_trace.slang geometric_trace candidate walk",
        limit: LoopLimit::Installed(ADAPTIVE_CANDIDATE_ALLOWANCE), fix: "reduce overlapping geometry along geometric query rays" },
    LoopSite { site: LOOP_SITE_OPAQUE_SHADOW, name: "vork_ray_visibility.slang opaque_shadow_distance candidate walk",
        limit: LoopLimit::Fixed(RAY_QUERY_CANDIDATE_ALLOWANCE), fix: "reduce procedural geometry along opaque shadow rays" },
    LoopSite { site: LOOP_SITE_RASTER_SUBSURFACE, name: "subsurface_transport.slang subsurface_exit candidate walk",
        limit: LoopLimit::Fixed(RAY_QUERY_CANDIDATE_ALLOWANCE), fix: "reduce overlapping geometry along subsurface exit rays" },
    LoopSite { site: LOOP_SITE_PROBE_BOUNDARY, name: "probe_update.slang probe_surface_hit candidate walk",
        limit: LoopLimit::Installed(ADAPTIVE_CANDIDATE_ALLOWANCE), fix: "reduce overlapping surfaces along probe rays" },
    LoopSite { site: LOOP_SITE_CAMERA_GI, name: "decoupled.slang indirect_connection candidate walk",
        limit: LoopLimit::Installed(ADAPTIVE_CANDIDATE_ALLOWANCE), fix: "reduce overlapping surfaces along camera GI rays" },
    LoopSite { site: LOOP_SITE_CURVE_ORIGIN, name: "curve_geometry.slang curve_strand_origin candidate walk",
        limit: LoopLimit::Fixed(RAY_QUERY_CANDIDATE_ALLOWANCE), fix: "reduce overlapping geometry along the ray" },
    LoopSite { site: LOOP_SITE_REFLECTION_CROSSING, name: "reflections_hits.slang scan_reflection_candidates candidate walk",
        limit: LoopLimit::Installed(ADAPTIVE_CROSSING_ALLOWANCE), fix: "reduce overlapping geometry along the ray" },
    LoopSite { site: LOOP_SITE_REFLECTION_TRIANGLE, name: "reflections_hits.slang sample_screen_reflection candidate walk",
        limit: LoopLimit::Installed(ADAPTIVE_CANDIDATE_ALLOWANCE), fix: "reduce overlapping geometry along the ray" },
    LoopSite { site: LOOP_SITE_SURFACE_SHADOW, name: "vork_shadow_ray.slang shadow_connection_transmittance candidate walk",
        limit: LoopLimit::Installed(ADAPTIVE_CROSSING_ALLOWANCE), fix: "reduce overlapping geometry along the ray" },
    LoopSite { site: LOOP_SITE_FIBRE_CANDIDATE, name: "vork_fibre_ray.slang fibre_ray_visibility candidate walk",
        limit: LoopLimit::Fixed(RAY_QUERY_CANDIDATE_ALLOWANCE), fix: "reduce overlapping geometry along the ray" },
    LoopSite { site: LOOP_SITE_SHADOW_CHORD, name: "shadow_coverage.slang shadow_candidate_transmittance candidate walk",
        limit: LoopLimit::Installed(ADAPTIVE_CROSSING_ALLOWANCE), fix: "reduce overlapping geometry along the ray" },
    LoopSite { site: LOOP_SITE_SHADOW_CONTAINMENT, name: "shadow_coverage.slang shadow_contained_transmittance candidate walk",
        limit: LoopLimit::Installed(ADAPTIVE_CANDIDATE_ALLOWANCE), fix: "reduce overlapping geometry along the ray" },
    LoopSite { site: LOOP_SITE_DIELECTRIC_CURVE, name: "dielectric_scene.slang merge_curve_hits candidate walk",
        limit: LoopLimit::Installed(ADAPTIVE_CROSSING_ALLOWANCE), fix: "reduce overlapping geometry along the ray" },
    LoopSite { site: LOOP_SITE_DIELECTRIC_CONTACT, name: "dielectric_scene.slang boundary_event candidate walk",
        limit: LoopLimit::Installed(ADAPTIVE_CANDIDATE_ALLOWANCE), fix: "reduce overlapping geometry along the ray" },
    LoopSite { site: LOOP_SITE_DIELECTRIC_INTERIOR, name: "dielectric_scene.slang camera_occupancy candidate walk",
        limit: LoopLimit::Installed(ADAPTIVE_CANDIDATE_ALLOWANCE), fix: "reduce overlapping geometry along the camera's +X containment ray" },
    LoopSite { site: LOOP_SITE_MEDIUM_CARRIER, name: "staged_medium.slang path_carrier_crossings candidate walk",
        limit: LoopLimit::Installed(ADAPTIVE_CANDIDATE_ALLOWANCE), fix: "reduce overlapping geometry along the ray" },
    LoopSite { site: LOOP_SITE_CAMERA_FIELD, name: "implicit_camera.slang accepted_camera_field field root walk",
        limit: LoopLimit::Installed("four roots per crossed grid cell plus both box boundaries"), fix: "check the implicit grid and its ray crossing progression" },
    LoopSite { site: LOOP_SITE_TRANSPARENT_FIELD, name: "decoupled_visibility.slang transparent_fragments_fs field root walk",
        limit: LoopLimit::Installed("four roots per crossed grid cell plus both box boundaries"), fix: "check the implicit grid and its ray crossing progression" },
    LoopSite { site: LOOP_SITE_DIFFUSE_FIELD, name: "ray_coverage.slang diffuse_ray_occluded field root walk",
        limit: LoopLimit::Installed("four roots per crossed grid cell plus both box boundaries"), fix: "check the implicit grid and its ray crossing progression" },
    LoopSite { site: LOOP_SITE_SHADOW_FIELD, name: "shadow_coverage.slang field_shadow_transmittance field root walk",
        limit: LoopLimit::Installed("four roots per crossed grid cell plus both box boundaries"), fix: "check the implicit grid and its ray crossing progression" },
    LoopSite { site: LOOP_SITE_EMITTER_FIELD, name: "implicit emitter field root walk (staged light or diffuse GI)",
        limit: LoopLimit::Installed("four roots per crossed grid cell plus both box boundaries"), fix: "check the implicit grid and its ray crossing progression" },
    LoopSite { site: LOOP_SITE_BLOCKER_FIELD, name: "path_stages.slang collect_field_blockers field root walk",
        limit: LoopLimit::Installed("four roots per crossed grid cell plus both box boundaries"), fix: "check the implicit grid and its ray crossing progression" },
    LoopSite { site: LOOP_SITE_MESH_EXIT, name: "mesh_exit.slang mesh_exit BVH walk",
        limit: LoopLimit::Installed("the installed exit tree node count"), fix: "check the mesh exit tree escape links" },
    LoopSite { site: LOOP_SITE_SOLID_IDENTITY, name: "dielectric_scene.slang camera_occupancy solid identity walk",
        limit: LoopLimit::Installed("the installed solid identity count"), fix: "check the camera containment identity table" },
    LoopSite { site: LOOP_SITE_CELL_INTERVAL, name: "implicit_cell.slang implicit_cell_next interval walk",
        limit: LoopLimit::Fixed(IMPLICIT_CELL_INTERVALS), fix: "check the trilinear stationary-point partition" },
    LoopSite { site: LOOP_SITE_FIELD_DESCRIPTOR, name: "dielectric_scene.slang next_field_root descriptor scan",
        limit: LoopLimit::Installed("the installed field descriptor count"), fix: "check field descriptor traversal" },
    LoopSite { site: LOOP_SITE_MERGE_FIELD, name: "dielectric_scene.slang field merge",
        limit: LoopLimit::Installed("the sum of the installed field crossing allowances"), fix: "check implicit-field crossing progression" },
    LoopSite { site: LOOP_SITE_STAGED_CLOSEST, name: "path_stages.slang combined AS and field candidate walk",
        limit: LoopLimit::Installed("the AS crossing allowance plus installed field visits and both phase transitions"), fix: "reduce overlapping geometry or check the field descriptors" },
    LoopSite { site: LOOP_SITE_FLIGHT_TRIANGLE, name: "path_stages.slang flight_triangle_hit candidate walk",
        limit: LoopLimit::Installed(ADAPTIVE_CANDIDATE_ALLOWANCE), fix: "reduce overlapping flight geometry" },
    LoopSite { site: LOOP_SITE_PATH_BLOCKERS, name: "path_stages.slang collect_blockers candidate walk",
        limit: LoopLimit::Installed(ADAPTIVE_CROSSING_ALLOWANCE), fix: "reduce overlapping shadow geometry" },
    LoopSite { site: LOOP_SITE_SCREEN_DDA, name: "transmission.slang transmission_hit pixel DDA",
        limit: LoopLimit::Installed("the sum of the screen width and height"), fix: "check the projected ray and receiver dimensions" },
    LoopSite { site: LOOP_SITE_MEDIUM_BVH, name: "vork_medium_domain.slang volume_interval_boundary BVH traversal",
        limit: LoopLimit::Installed("the packed BVH span divided by its minimum node size"), fix: "check the medium BVH bounds and escape links" },
    LoopSite { site: LOOP_SITE_EMITTER_TRIANGLE_SEARCH, name: "emitter_mesh_proposal.slang emitter_mesh_triangle binary search",
        limit: LoopLimit::Fixed(U32_SEARCH_STEPS), fix: "check the sorted lookup range" },
    LoopSite { site: LOOP_SITE_PROBE_BRICK_SEARCH, name: "probes.slang probe_brick binary search",
        limit: LoopLimit::Fixed(U32_SEARCH_STEPS), fix: "check the sorted lookup range" },
    LoopSite { site: LOOP_SITE_FILTER_SEARCH, name: "staged_camera.slang path_filter_quantile binary search",
        limit: LoopLimit::Fixed(U32_SEARCH_STEPS), fix: "check the sorted lookup range" },
    LoopSite { site: LOOP_SITE_LAMP_SEARCH, name: "path_stages.slang receiver_lamp binary search",
        limit: LoopLimit::Fixed(U32_SEARCH_STEPS), fix: "check the sorted lookup range" },
    LoopSite { site: LOOP_SITE_LIGHT_PARENTS, name: "light_tree.slang light_tree_probability parent walk",
        limit: LoopLimit::Fixed(LIGHT_TREE_MAX_DEPTH), fix: "check light tree topology" },
    LoopSite { site: LOOP_SITE_LIGHT_CHILDREN, name: "light_tree.slang light_tree_pick child walk",
        limit: LoopLimit::Fixed(LIGHT_TREE_MAX_DEPTH), fix: "check light tree topology" },
    LoopSite { site: LOOP_SITE_BLOCKER_PHASE, name: "path_stages.slang connection blocker coverage and material",
        limit: LoopLimit::Fixed(PATH_TWO_PHASE_STEPS), fix: "check the path stage phase transition" },
    LoopSite { site: LOOP_SITE_MEDIUM_SOURCE_PHASE, name: "path_stages.slang medium_light_sources segment and scatter",
        limit: LoopLimit::Fixed(PATH_TWO_PHASE_STEPS), fix: "check the path stage phase transition" },
    LoopSite { site: LOOP_SITE_ANALYTIC_LIGHTS, name: "surface_lighting.slang analytic_radiance_at visible lights",
        limit: LoopLimit::Installed("the visible light record or sampled tap count"), fix: "check the visible light list and integration sample count" },
    LoopSite { site: LOOP_SITE_LAMP_COUNT, name: "path_stages.slang receiver_lamp group count",
        limit: LoopLimit::Installed("the installed light record count"), fix: "check the installed light group end offsets" },
    LoopSite { site: LOOP_SITE_LAMP_HITS, name: "path_stages.slang collect_lamp_hits preorder traversal",
        limit: LoopLimit::Installed("the active analytic light tree node count"), fix: "check the light tree subtree sizes" },
    LoopSite { site: LOOP_SITE_LAMP_RUN_ROOT, name: "path_stages.slang collect_lamp_hits run subtree root walk",
        limit: LoopLimit::Fixed(LIGHT_TREE_MAX_DEPTH), fix: "check that each coincident lamp run is one light tree subtree" },
    LoopSite { site: LOOP_SITE_LAMP_RUN_RANK, name: "path_stages.slang collect_lamp_hits run member rank draw",
        limit: LoopLimit::Fixed(LAMP_RUN_RANK_DRAWS), fix: "check the random word source" },
    LoopSite { site: LOOP_SITE_LAMP_PICK, name: "path_stages.slang receiver_lamp group selection",
        limit: LoopLimit::Installed("the installed light record count"), fix: "check the installed light group end offsets" },
    LoopSite { site: LOOP_SITE_SHADOW_BATCH, name: "shadow_coverage.slang shadow_contained_transmittance batch walk",
        limit: LoopLimit::Installed("the packed unbounded identity and bounds-node count"), fix: "check the shadow containment table" },
    LoopSite { site: LOOP_SITE_SHADOW_DOMAIN, name: "shadow_coverage.slang shadow_contained_transmittance domain walk",
        limit: LoopLimit::Installed("the packed unbounded identity and bounds-node count"), fix: "check the shadow bounds escape links" },
    LoopSite { site: LOOP_SITE_MERGE_SORTED_INSERT, name: "decoupled_merge.slang insert sorted overflow walk",
        limit: LoopLimit::Installed("the allocated visibility overflow count"), fix: "check the camera visibility list links and their allocated pool" },
    LoopSite { site: LOOP_SITE_MERGE_INSERT, name: "decoupled_merge.slang insert overflow walk",
        limit: LoopLimit::Installed("the allocated visibility overflow count"), fix: "check the camera visibility list links and their allocated pool" },
    LoopSite { site: LOOP_SITE_MERGE_PASSES, name: "decoupled_merge.slang sort_fragments merge passes",
        limit: LoopLimit::Installed("one pass per bit in the allocated fragment count"), fix: "check the camera visibility list links and their allocated pool" },
    LoopSite { site: LOOP_SITE_MERGE_RUNS, name: "decoupled_merge.slang sort_fragments merge runs",
        limit: LoopLimit::Installed("the allocated fragment record count"), fix: "check the camera visibility list links and their allocated pool" },
    LoopSite { site: LOOP_SITE_MERGE_SPLIT, name: "decoupled_merge.slang sort_fragments split scan",
        limit: LoopLimit::Installed("the allocated fragment record count"), fix: "check the camera visibility list links and their allocated pool" },
    LoopSite { site: LOOP_SITE_MERGE_NODES, name: "decoupled_merge.slang sort_fragments consume nodes",
        limit: LoopLimit::Installed("the allocated fragment record count"), fix: "check the camera visibility list links and their allocated pool" },
    LoopSite { site: LOOP_SITE_MERGE_OUTPUT, name: "decoupled_merge.slang merge sorted fragments",
        limit: LoopLimit::Installed("the allocated fragment record count"), fix: "check the camera visibility list links and their allocated pool" },
    LoopSite { site: LOOP_SITE_TRANSPARENT_FRAGMENT, name: "decoupled_visibility.slang record_transparent fragment search",
        limit: LoopLimit::Installed("the fragment pool capacity"), fix: "check the per-pixel transparent fragment links" },
    LoopSite { site: LOOP_SITE_BOUNDARY_INSERT, name: "path_boundary.slang insert_boundary priority walk",
        limit: LoopLimit::Installed("the existing entries in the occupancy list"), fix: "check the boundary occupancy count and priority order" },
    LoopSite { site: LOOP_SITE_BOUNDARY_CLEAR, name: "path_boundary.slang clear spill pages",
        limit: LoopLimit::Installed("the occupied boundary entries rounded up to whole spill pages"), fix: "check the occupancy spill links and page counts" },
    LoopSite { site: LOOP_SITE_BLOCKER_INSERT, name: "path_stages.slang retain_blocker sorted insertion",
        limit: LoopLimit::Installed("the local blocker batch capacity"), fix: "check the blocker batch count" },
    LoopSite { site: LOOP_SITE_FLIGHT_BLOCKER_BATCH, name: "path_stages.slang trace_flight_blockers blocker batches",
        limit: LoopLimit::Installed("the AS crossing and installed field-root allowances in batches of four, plus the initial batch"), fix: "check the ordered blocker cursor and the field descriptors" },
    LoopSite { site: LOOP_SITE_SHADE_BLOCKER_BATCH, name: "path_stages.slang shade_blocker_chain blocker batches",
        limit: LoopLimit::Installed("the AS crossing and installed field-root allowances in batches of four, plus the initial batch"), fix: "check the ordered blocker cursor and the field descriptors" },
    LoopSite { site: LOOP_SITE_CAMERA_METADATA_SLOTS, name: "decoupled.slang camera metadata slot walk",
        limit: LoopLimit::Installed("the dense slots per pixel plus the allocated overflow pool"), fix: "check the visibility pool links" },
    LoopSite { site: LOOP_SITE_CAMERA_INDIRECT_RECEIVER_SLOTS, name: "decoupled.slang camera indirect receiver slot walk",
        limit: LoopLimit::Installed("the dense slots per pixel plus the allocated overflow pool"), fix: "check the visibility pool links" },
    LoopSite { site: LOOP_SITE_CAMERA_VISIT_SLOTS, name: "decoupled.slang visit_slots overflow walk",
        limit: LoopLimit::Installed("the allocated visibility overflow pool"), fix: "check the visibility pool links" },
    LoopSite { site: LOOP_SITE_INCIDENT_NEIGHBOR_SLOTS, name: "incident_gather.slangh incident neighbor slot walk",
        limit: LoopLimit::Installed("the dense slots per pixel plus the allocated overflow pool"), fix: "check the visibility pool links" },
    LoopSite { site: LOOP_SITE_INCIDENT_SOURCE_SLOTS, name: "incident_gather.slangh incident source slot walk",
        limit: LoopLimit::Installed("the dense slots per pixel plus the allocated overflow pool"), fix: "check the visibility pool links" },
    LoopSite { site: LOOP_SITE_REFLECTION_NEIGHBOR_SLOTS, name: "reflections_hits.slang reflection neighbor slot walk",
        limit: LoopLimit::Installed("the dense slots per pixel plus the allocated overflow pool"), fix: "check the visibility pool links" },
    LoopSite { site: LOOP_SITE_DIFFUSION_RECEIVERS, name: "subsurface.slang subsurface_diffuse slot walk",
        limit: LoopLimit::Installed("the dense slots per pixel plus the allocated overflow pool"), fix: "check the diffusion receiver visibility list" },
    LoopSite { site: LOOP_SITE_DIFFUSION_TAPS, name: "subsurface_capture.slang diffusion_tap slot walk",
        limit: LoopLimit::Installed("the dense slots per pixel plus the allocated overflow pool"), fix: "check the diffusion receiver visibility list" },
    LoopSite { site: LOOP_SITE_COMPOSITION_PASSES, name: "decoupled.slang sort_composition merge passes",
        limit: LoopLimit::Installed("one pass per bit in the evaluation capacity"), fix: "check the per-sample composition order links" },
    LoopSite { site: LOOP_SITE_COMPOSITION_RUNS, name: "decoupled.slang sort_composition merge runs",
        limit: LoopLimit::Installed("the installed evaluation record capacity"), fix: "check the per-sample composition order links" },
    LoopSite { site: LOOP_SITE_COMPOSITION_SPLIT, name: "decoupled.slang sort_composition split scan",
        limit: LoopLimit::Installed("the installed evaluation record capacity"), fix: "check the per-sample composition order links" },
    LoopSite { site: LOOP_SITE_COMPOSITION_NODES, name: "decoupled.slang sort_composition consume nodes",
        limit: LoopLimit::Installed("the installed evaluation record capacity"), fix: "check the per-sample composition order links" },
    LoopSite { site: LOOP_SITE_COMPOSITION_OUTPUT, name: "decoupled.slang blend_transparent sorted layer walk",
        limit: LoopLimit::Installed("the installed evaluation record capacity"), fix: "check the per-sample composition order links" },
    LoopSite { site: LOOP_SITE_REFLECTION_SLOT_SCAN, name: "reflection_receiver.slang ReflectionSlots.next receiver walk",
        limit: LoopLimit::Installed("the dense slots and allocated visibility pool"), fix: "check the reflection receiver cursor and overflow links" },
    LoopSite { site: LOOP_SITE_REFLECTION_TRACE_SAMPLES, name: "reflections_hits.slang trace_reflection_slots covered sample batches",
        limit: LoopLimit::Installed("one batch of up to 32 samples per dense or allocated overflow slot"), fix: "check the reflection sample range and receiver cursor" },
    LoopSite { site: LOOP_SITE_REFLECTION_GATHER_SAMPLES, name: "reflections_hits.slang gather_reflection_slots covered sample batches",
        limit: LoopLimit::Installed("one batch of up to 32 samples per dense or allocated overflow slot"), fix: "check the reflection sample range and receiver cursor" },
    LoopSite { site: LOOP_SITE_REFLECTION_RESOLVE, name: "hit_eval_refl_resolve.slang reflections_resolve pending list walk",
        limit: LoopLimit::Installed("the installed secondary-hit wavefront capacity (hit_eval_config.y)"), fix: "check the secondary-hit reflection pending list links and capacity" },
    LoopSite { site: LOOP_SITE_ANALYTIC_FLIGHT, name: "path_stages.slang segment_analytic propagation walk",
        limit: LoopLimit::Fixed(FLIGHT_DISPATCH_STEPS), fix: "check authored propagation distances and progress along the ray" },
    LoopSite { site: LOOP_SITE_PROPAGATED_SHADOW, name: "path_stages.slang propagated_shadow propagation walk",
        limit: LoopLimit::Fixed(FLIGHT_DISPATCH_STEPS), fix: "check authored propagation distances and progress along the ray" },
    LoopSite { site: LOOP_SITE_CLOSEST_FLIGHT, name: "path_stages.slang closest_hit propagation walk",
        limit: LoopLimit::Fixed(FLIGHT_DISPATCH_STEPS), fix: "check authored propagation distances and progress along the ray" },
    LoopSite { site: LOOP_SITE_EMISSION_FLIGHT, name: "path_stages.slang staged_emission propagation walk",
        limit: LoopLimit::Fixed(FLIGHT_EMISSION_WORK), fix: "check authored propagation distances and progress along the ray" },
    LoopSite { site: LOOP_SITE_FIBRE_RETRACE, name: "vork_fibre_ray.slang fibre_ray_visibility transmitted crossings",
        limit: LoopLimit::Installed("the remaining representable ray distances up to the AS crossing work allowance"), fix: "check nearly coincident fibre crossings and progress along the shadow ray" },
    LoopSite { site: LOOP_SITE_PENDING_CAMERA, name: "path_stages.slang first_hit_outputs pending camera surface walk",
        limit: LoopLimit::Installed("two phases for each remaining transparent crossing, plus terminal hit, preparation and output"), fix: "check pending camera crossings and transparent bounce settings" },
    LoopSite { site: LOOP_SITE_MEDIUM_RADIANCE_SUM, name: "staged_medium.slang record_medium_discarded_radiance accumulation",
        limit: LoopLimit::Installed("the remaining nonnegative finite float bit patterns, plus the successful exchange"), fix: "check competing writes to the discarded medium radiance diagnostic" },
    LoopSite { site: LOOP_SITE_RATIO_PROPOSALS, name: "path_interval_transmittance.slang ratio tracking proposals",
        limit: LoopLimit::Installed("one proposal per representable segment distance including one zero-majorant validation"), fix: "check medium interval endpoints, proposal progress and density requests" },
    LoopSite { site: LOOP_SITE_STRAIGHT_TRANSMISSION, name: "staged_medium.slang straight_participating_transmittance intervals and proposals",
        limit: LoopLimit::Installed("one advancing sample or interval per representable ray distance plus one initial or validation phase per interval"), fix: "check medium interval endpoints, proposal progress and density requests" },
    LoopSite { site: LOOP_SITE_MEDIUM_INTERVALS, name: "staged_medium.slang advance_medium carrier intervals",
        limit: LoopLimit::Installed("installed carrier surface crossings plus the bounded-domain and world endpoints"), fix: "check medium interval endpoints, proposal progress and density requests" },
    LoopSite { site: LOOP_SITE_MEDIUM_REQUESTS, name: "staged_medium.slang advance_medium density requests",
        limit: LoopLimit::Installed("two advancing proposal sequences through the interval plus initial, guide and guide-point phases"), fix: "check medium interval endpoints, proposal progress and density requests" },
    LoopSite { site: LOOP_SITE_MEDIUM_COLLISIONS, name: "staged_medium.slang advance_medium collision proposals",
        limit: LoopLimit::Installed("one advancing proposal per representable interval distance or a single emission-only sample"), fix: "check medium interval endpoints, proposal progress and density requests" },
    LoopSite { site: LOOP_SITE_SHADOW_INTERVALS, name: "path_stages.slang shadow medium intervals",
        limit: LoopLimit::Installed("installed carrier surface crossings plus the bounded-domain and world endpoints"), fix: "check medium interval endpoints, proposal progress and density requests" },
    LoopSite { site: LOOP_SITE_BOUNDARY_BITMAP, name: "path_boundary.slang boundary_allocate bitmap candidates",
        limit: LoopLimit::Installed("32 bits per word divided by the aligned allocation width"), fix: "check dielectric occupancy bitmap candidate selection" },
    LoopSite { site: LOOP_SITE_REFRACTION_QUERY, name: "refraction_transport.slang refraction_boundary AS candidates",
        limit: LoopLimit::Installed(ADAPTIVE_CANDIDATE_ALLOWANCE), fix: "inspect nearly coincident triangles, overlapping instances and ray visibility masks" },
    LoopSite { site: LOOP_SITE_PANE_QUERY, name: "pane_connection.slang pane_first_hit AS candidates",
        limit: LoopLimit::Fixed(RAY_QUERY_CANDIDATE_ALLOWANCE), fix: "inspect nearly coincident triangles, overlapping instances and ray visibility masks" },
    LoopSite { site: LOOP_SITE_MESH_TREE_DESCENT, name: "emitter_mesh_proposal.slang mesh_descend tree levels",
        limit: LoopLimit::Installed("log2 of the padded binary-tree leaf count"), fix: "check the installed emitter sampling tree and leaf count" },
    LoopSite { site: LOOP_SITE_PILOT_DOUBLING, name: "path_stages.slang adaptive camera pilot doubling",
        limit: LoopLimit::Installed("one doubling per bit between the positive pilot and the frame sample cap"), fix: "check the adaptive pilot count and the sample cap" },
    LoopSite { site: LOOP_SITE_SIM_COMPARE, name: "simulation weak compare-exchange retry",
        limit: LoopLimit::Fixed(SIM_ATOMIC_ATTEMPTS), fix: "reduce competing writes to the same simulation word or inspect repeated spurious CAS failures" },
    LoopSite { site: LOOP_SITE_SIM_FLOAT_ADD, name: "simulation float-add contention retry",
        limit: LoopLimit::Fixed(SIM_ATOMIC_ATTEMPTS), fix: "reduce competing floating-point additions to the same simulation word" },
    // Interface events and opacity-skipped hits share one work allowance.
    LoopSite { site: LOOP_SITE_REFRACTION_WALK, name: "camera refraction walk (refraction_transport.slang)",
        limit: LoopLimit::Fixed(REFRACTION_WALK_STEPS), fix: "reduce stacked refracting or cutout surfaces seen through glass or water" },
    // Each visit that does not return advances one axis one way through cells -1..dims-1.
    LoopSite { site: LOOP_SITE_FIELD_MARCH, name: "implicit field grid march (implicit_grid.slang)",
        limit: LoopLimit::Installed("the grid's cells along x, y and z plus 2 visits"), fix: "report it with the scene: a valid field march cannot reach this limit" },
];
/// The refusal for an exhausted loop site read back from LOOP_SITE_WORD.
pub fn loop_exhausted_message(site: u32) -> String {
    match LOOP_SITES.iter().find(|s| s.site == site) {
        Some(s) => format!("{} exceeded its limit of {}; frame refused; {}", s.name, s.limit, s.fix),
        None => format!("bounded kernel loop with unknown site {site} exceeded its limit; frame refused"),
    }
}

/// The refusal for a ray-query traversal whose work budget reached its replay
/// ceiling, read back from RAY_QUERY_BUDGET_SITE_WORD. `low_diversity` carries
/// diagnostic-only evidence from the final 64-candidate hash window
/// (RAY_QUERY_LOW_DIVERSITY_SITE_WORD) without claiming proof of a stall or of
/// forward progress.
pub fn ray_query_budget_exhausted_message(site: u32, allowance: u32, low_diversity: bool) -> String {
    let evidence = if low_diversity {
        " (low candidate diversity observed in the final 64-candidate window)"
    } else {
        ""
    };
    match LOOP_SITES.iter().find(|s| s.site == site) {
        Some(s) => format!(
            "{} exhausted the ray-query traversal work budget of {allowance} candidates{evidence}; frame refused; {}",
            s.name, s.fix
        ),
        None => format!(
            "ray-query traversal with unknown site {site} exhausted its work budget of {allowance} candidates{evidence}; frame refused"
        ),
    }
}

#[cfg(test)]
mod diagnostic_tests {
    use super::*;
    #[test]
    fn loop_sites_are_distinct_and_named() {
        for (i, a) in LOOP_SITES.iter().enumerate() {
            assert_ne!(a.site, 0, "site 0 means no loop was exhausted");
            assert!(!matches!(a.limit, LoopLimit::Fixed(0) | LoopLimit::Installed("")) && !a.name.is_empty() && !a.fix.is_empty());
            for b in &LOOP_SITES[i + 1..] { assert_ne!(a.site, b.site, "{} and {} share a site", a.name, b.name); }
            let message = loop_exhausted_message(a.site);
            assert!(message.contains(a.name) && message.contains(&a.limit.to_string()), "{message}");
        }
        assert!(loop_exhausted_message(u32::MAX).contains("unknown site"));
        // The site word sits inside the reserved diagnostics, clear of every other reserved word.
        assert!(LOOP_SITE_WORD < SHADER_DIAGNOSTICS_WORDS);
        assert!(RAY_QUERY_BUDGET_SITE_WORD < SHADER_DIAGNOSTICS_WORDS);
        assert!(RAY_QUERY_LOW_DIVERSITY_SITE_WORD < SHADER_DIAGNOSTICS_WORDS);
        // Words 0-3 carry the code, object and camera exhaustion; 16-19 the dielectric overflow detail.
        for site_word in [LOOP_SITE_WORD, RAY_QUERY_BUDGET_SITE_WORD, RAY_QUERY_LOW_DIVERSITY_SITE_WORD, REFLECTION_CONTINUATION_OBJECT_WORD] {
            assert!(!(0..4).contains(&site_word) && !(16..20).contains(&site_word));
            assert!(site_word < SHADER_DIAGNOSTICS_WORDS);
        }
        assert!(REFLECTION_WAVEFRONT_CONTINUE_ROUNDS <= u8::MAX as u32,
            "reflection wavefront crossing counter is packed into 8 bits");
        assert_ne!(LOOP_SITE_WORD, RAY_QUERY_BUDGET_SITE_WORD);
        assert_ne!(LOOP_SITE_WORD, RAY_QUERY_LOW_DIVERSITY_SITE_WORD);
        assert_ne!(RAY_QUERY_BUDGET_SITE_WORD, RAY_QUERY_LOW_DIVERSITY_SITE_WORD);
        assert_ne!(REFLECTION_CONTINUATION_OBJECT_WORD, LOOP_SITE_WORD);
        assert_ne!(REFLECTION_CONTINUATION_OBJECT_WORD, RAY_QUERY_BUDGET_SITE_WORD);
        assert_ne!(REFLECTION_CONTINUATION_OBJECT_WORD, RAY_QUERY_LOW_DIVERSITY_SITE_WORD);
        for word in [CAMERA_VISIBILITY_OVERFLOW_WORD, CAMERA_FRAGMENT_OVERFLOW_WORD, TRACE_RAYS_WORD, TRACE_RAYS_WORD + 1,
            DROPPED_LIGHT_SAMPLES_WORD, DROPPED_LIGHT_SAMPLES_WORD + 1, DROPPED_PATH_SAMPLES_WORD, DROPPED_PATH_SAMPLES_WORD + 1,
            TERMINATED_MEDIUM_PATHS_WORD, TERMINATED_MEDIUM_PATHS_WORD + 1, DISCARDED_MEDIUM_RADIANCE_WORD, DISCARDED_MEDIUM_RADIANCE_WORD + 1,
            SUBSURFACE_WALKS_WORD, SUBSURFACE_WALKS_WORD + 1, SUBSURFACE_CAPPED_WORD, SUBSURFACE_CAPPED_WORD + 1,
            PATH_INTERIOR_ROW_FULL_WORD, TRANSPARENT_CROSSING_OBJECT_WORD, AUTHORED_NORMAL_BITMAP_WORD, MEDIUM_VIOLATION_WORD, MEDIUM_VIOLATION_WORD + 1] {
            assert_ne!(word, LOOP_SITE_WORD);
            assert_ne!(word, RAY_QUERY_BUDGET_SITE_WORD);
            assert_ne!(word, RAY_QUERY_LOW_DIVERSITY_SITE_WORD);
            assert_ne!(word, REFLECTION_CONTINUATION_OBJECT_WORD);
        }
        assert!(!(0..20).contains(&PATH_INTERIOR_ROW_FULL_WORD) && PATH_INTERIOR_ROW_FULL_WORD < SUBSURFACE_WALKS_WORD);
        let budget = ray_query_budget_exhausted_message(LOOP_SITE_GI_CANDIDATES, 65536, false);
        assert!(budget.contains("work budget") && !budget.contains("low candidate diversity") && !budget.contains("still advancing"), "{budget}");
        let low = ray_query_budget_exhausted_message(LOOP_SITE_GI_CANDIDATES, 65536, true);
        assert!(low.contains("work budget") && low.contains("low candidate diversity"), "{low}");
    }
}

#[cfg(test)]
mod diagnostic_order_tests {
    use super::*;
    #[test]
    fn coverage_growth_outranks_provisional_output() {
        for output in [RADIANCE_NONFINITE, DISPLAY_NONFINITE] {
            assert!(COVERAGE_ID_POOL_EXHAUSTED > output);
            assert!(RAY_QUERY_BUDGET_EXHAUSTED > output);
        }
    }

    #[test]
    fn independent_failures_outrank_coverage_growth() {
        let independent = [PATH_LAYOUT_INVALID,  PATH_MEDIUM_DISTANCE, PATH_MEDIUM_INVALID,
            PATH_MEDIUM_WORK, PATH_BOUNDARY_OVERFLOW, PATH_BOUNDARY_AMBIGUOUS,
            PATH_MEDIUM_MAJORANT, PATH_PROPAGATION_ERROR, CAMERA_RAY_INVALID,
            PATH_MEDIUM_DIVERGENT, CAMERA_COVERAGE_INVALID, IMPLICIT_INVALID,
            GEOMETRY_NONFINITE, ENVIRONMENT_INVALID, VIEW_DESTINATION, LOOP_EXHAUSTED];
        for code in independent {
            assert!(code > COVERAGE_ID_POOL_EXHAUSTED,
                "independent diagnostic {code} must survive concurrent coverage overflow");
            assert!(code > RAY_QUERY_BUDGET_EXHAUSTED,
                "independent diagnostic {code} must survive concurrent ray-query budget exhaustion");
        }
    }
}

// Every MaterialRecord.tag[2] FLAG_* entry in REGISTRY_ENTRIES must be a single distinct power of two
// so adding a flag to registry! can never silently alias another proof or transport bit.
const _: () = {
    const fn bytes_eq(a: &[u8], b: &[u8]) -> bool {
        if a.len() != b.len() {
            return false;
        }
        let mut i = 0;
        while i < a.len() {
            if a[i] != b[i] {
                return false;
            }
            i += 1;
        }
        true
    }
    const fn starts_with(haystack: &[u8], prefix: &[u8]) -> bool {
        if haystack.len() < prefix.len() {
            return false;
        }
        let mut i = 0;
        while i < prefix.len() {
            if haystack[i] != prefix[i] {
                return false;
            }
            i += 1;
        }
        true
    }
    let mut seen: u32 = 0;
    let mut count: u32 = 0;
    let mut i = 0;
    while i < REGISTRY_ENTRIES.len() {
        let (name, _, value) = REGISTRY_ENTRIES[i];
        let bytes = name.as_bytes();
        // Texture-tap flags live in tap words rather than MaterialRecord.tag[2].
        if starts_with(bytes, b"FLAG_")
            && !bytes_eq(bytes, b"FLAG_UV_SECOND")
            && !bytes_eq(bytes, b"FLAG_UV_BASIS")
        {
            match value {
                RegistryValue::U32(bit) => {
                    assert!(bit.is_power_of_two(), "MaterialRecord.tag[2] FLAG_* must be a single bit");
                    assert!(seen & bit == 0, "MaterialRecord.tag[2] FLAG_* bit collision");
                    seen |= bit;
                    count += 1;
                }
                RegistryValue::F32(_) => panic!("MaterialRecord.tag[2] FLAG_* must be u32"),
            }
        }
        i += 1;
    }
    assert!(seen.count_ones() == count && count > 0);
    assert!((FLAG_UV_SECOND | FLAG_UV_BASIS).count_ones() == 2);
};

#[cfg(test)]
mod material_flag_tests {
    use super::*;

    #[test]
    fn material_tag_flags_are_disjoint_powers_of_two() {
        let mut owners: std::collections::BTreeMap<u32, &str> = std::collections::BTreeMap::new();
        for &(name, _, value) in REGISTRY_ENTRIES {
            if !name.starts_with("FLAG_") || matches!(name, "FLAG_UV_SECOND" | "FLAG_UV_BASIS") {
                continue;
            }
            let RegistryValue::U32(bit) = value else {
                panic!("{name} must be a u32 bit flag");
            };
            assert!(bit.is_power_of_two(), "{name} = {bit:#x} must be a single power-of-two bit");
            if let Some(prev) = owners.insert(bit, name) {
                panic!("MaterialRecord.tag[2] flag collision on bit {} ({bit:#x}): {prev} and {name}", bit.trailing_zeros());
            }
        }
        // Protect the emission and blocker flags whose collisions broke std/final and std/path.
        let critical = [
            FLAG_OPAQUE_BLOCKER,
            FLAG_FULL_COVERAGE,
            FLAG_NO_FRONT_EMISSION,
            FLAG_NO_BACK_EMISSION,
            FLAG_RASTER_OPAQUE_BLOCKER,
        ];
        let combined = critical.into_iter().fold(0u32, |acc, b| acc | b);
        assert_eq!(combined.count_ones() as usize, critical.len());
        let slang_text = slang();
        let wgsl_text = wgsl();
        for (name, bit) in [
            ("REG_FLAG_NO_FRONT_EMISSION", FLAG_NO_FRONT_EMISSION),
            ("REG_FLAG_NO_BACK_EMISSION", FLAG_NO_BACK_EMISSION),
            ("REG_FLAG_RASTER_OPAQUE_BLOCKER", FLAG_RASTER_OPAQUE_BLOCKER),
        ] {
            assert!(slang_text.contains(&format!("public static const uint {name}={bit}u;")), "slang missing {name}");
            assert!(wgsl_text.contains(&format!("const {name}:u32={bit}u;")), "wgsl missing {name}");
        }
    }
}
