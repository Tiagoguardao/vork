//! Fixed public input and output bounds shared by admission, schemas and help.
//! Device-dependent bounds come from the selected device at runtime.

pub mod host;
pub mod shader_proof;
pub mod test_heap;

/// Bounds incident-edge scans per candidate and greedy joint solver colours (at most 2D-1).
pub const MAX_RIGID_JOINTS_PER_BODY: usize = 32;

/// Maximum subdivisions around one bevel arc.
pub const MAX_BEVEL_SEGMENTS: u32 = 256;

pub fn check_bevel_segments(segments: u32) -> Result<(), String> {
    if segments > MAX_BEVEL_SEGMENTS {
        return Err(format!("bevel requests {segments} segments; use at most {MAX_BEVEL_SEGMENTS} segments"));
    }
    Ok(())
}

/// Smallest camera budget accepted by profiles, render-call overrides and the renderer.
pub const MIN_RENDER_SAMPLES: u32 = 1;
/// Offline camera accumulation budget. The precomputed Slang permutations must
/// fit 32-bit arithmetic for this budget, including the shadow sampling domain.
pub const MAX_RENDER_SAMPLES: u32 = 4096;

/// Maximum bytes in a buffer that must be bound whole as storage. A device
/// can allow a larger buffer allocation than a single storage binding.
#[inline]
pub fn storage_binding_bytes(max_buffer_bytes: u64, max_storage_binding_bytes: u64) -> u64 {
    max_buffer_bytes.min(max_storage_binding_bytes)
}

/// Depth of node hierarchy promised to load and draw. This sizes the JSON
/// envelope and its diagnostic. Scene admission counts JSON containers.
pub const MAX_NODE_DEPTH: usize = 1000;
/// Scene byte and expanded-value admission bounds recursive reads and walks.
/// A child contributes its object and its parent's children array, with 127
/// additional levels for the rest of the document. Session requests add an
/// envelope. Recheck the scene worker's stack reservation if this grows.
pub const MAX_JSON_DEPTH: usize = 2 * MAX_NODE_DEPTH + 127;

/// The audio mixer allocates the entire requested window of stereo frames.
pub const MAX_AUDIO_WINDOW_HOURS: i64 = 1;
pub const MAX_AUDIO_WINDOW_SECONDS: i64 = MAX_AUDIO_WINDOW_HOURS * 60 * 60;

/// Radix-2 FFT window accepted by audio spectrum queries and the FFT itself.
pub const MIN_SPECTRUM_SAMPLES: usize = 4;
pub const MAX_SPECTRUM_SAMPLES: usize = 65_536;

pub mod session;
pub mod soft;

/// Scalar values one ask batch may read back from GPU-written buffers.
pub const MAX_ASK_BUFFER_VALUES: u64 = 262_144;
/// Values a count answer (`{count,capacity}`) is charged against that limit.
pub const ASK_COUNT_VALUES: u64 = 2;

/// Inclusive source frame count allowed for animated glTF export.
pub const MAX_EXPORT_ANIMATION_SAMPLES: u32 = 100_001;
/// Bounds export's animation work and track storage after dependency expansion
/// and again after inserting off-frame authored keys.
pub const MAX_EXPORT_NODE_SAMPLES: u64 = 1_000_000;

/// Maximum download size for the release checksum manifest used by setup.
pub const MAX_SETUP_CHECKSUM_BYTES: u64 = 1 << 20;

/// Maximum printf field width for footage sequences. Frame numbers are u64.
pub const MAX_SEQUENCE_FIELD_DIGITS: usize = 20;

pub mod media;

/// Object IDs reserve zero for background and round-trip through a 16-bit channel.
pub const MIN_OBJECT_ID: u32 = 1;
pub const MAX_OBJECT_ID: u32 = u16::MAX as u32;

/// Rec.2100 output peak in cd/m². This is the destination admission bound.
/// PQ's transfer-function normalization is defined independently by ST 2084.
pub const MAX_HDR_PEAK_LUMINANCE: f32 = 10_000.;

/// Numeric CSS font weights admitted for scene text and its styled runs.
pub const MIN_FONT_WEIGHT: f32 = 1.;
pub const MAX_FONT_WEIGHT: f32 = 1000.;

pub mod encode;

/// FFmpeg's stream-copy MP4 path timestamps frames on a microsecond clock.
pub const MAX_MP4_STREAM_COPY_FPS: u128 = 1_000_000;

/// Minimum number of sides used for a tessellated round cross-section.
pub const MIN_RADIAL_SIDES: usize = 8;

/// Screen-space chord sagitta budget used to choose the radial side count.
pub const RADIAL_TESSELLATION_ERROR_PIXELS: f32 = 0.125;

/// Conservative bound on point sphere expansion before tessellation.
pub const MAX_INSTALL_POINT_TRIANGLE_INSTANCES: u64 = u32::MAX as u64;

/// Candidate slots the compute storage planner may examine after it starts
/// backtracking. The initial descent to a complete placement is exempt.
pub const MAX_STORAGE_PLAN_BACKTRACK_ATTEMPTS: usize = 100_000;

/// Maximum path occurrences in one packed canvas draw range.
pub const MAX_CANVAS_PACKED_PATHS: usize = 1 << 20;
/// Maximum number of unique mesh vertices in the shared canvas draw range.
pub const MAX_CANVAS_PACKED_VERTICES: usize = 1 << 20;

/// glTF binary headers store total GLB length in an unsigned 32-bit field.
pub const MAX_GLB_BYTES: usize = u32::MAX as usize;

/// Smallest buffer payload written to a sidecar by default by scene and builder writers.
pub const MIN_SCENE_BUFFER_SIDECAR_BYTES: usize = 4096;

pub mod update_notice;

macro_rules! frame_field {
    ($width:literal) => {
        /// Minimum output frame digits for PNG directories and EXR sequences.
        /// Image writing, sidecar naming and output ownership use this width.
        pub const OUTPUT_FRAME_DIGITS: usize = $width;

        /// Required field in an EXR output filename, including for stills.
        pub const EXR_FRAME_FIELD: &str = concat!("%0", stringify!($width), "d");
    };
}
frame_field!(6);

pub mod compiler;

/// Default setup budget and per-stage budget for required checks.
pub const SETUP_STAGE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(300);

/// Seedless exhaustive compilation can exceed 30 minutes on L4.
/// Use the installation runner's allowance for exhaustive and CPU warmup.
pub const SETUP_EXTENDED_WARMUP: std::time::Duration = std::time::Duration::from_secs(5400);

/// Interval at which the setup supervisor observes worker exits and stages.
pub const SETUP_SUPERVISOR_POLL: std::time::Duration = std::time::Duration::from_millis(100);
