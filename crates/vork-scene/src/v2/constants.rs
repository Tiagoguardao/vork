//! Versioned authoring-contract registry and every scene default.
//! Precedence: the area's standard, else Blender 5.2.1, else glTF 2.0, else a vork
//! choice recorded in docs/DEFAULTS.md. Identity transforms and white are neutral values.
use super::{OpenPbrKind, OpenPbrParam};
/// Blender 5.2.1 EEVEE offline render accumulation samples.
pub const RENDER_SAMPLES: u32 = 64;
/// Default Cryptomatte rank count per pixel (Cryptomatte 1.2.0 / Blender default: 6 ranks = 3 RGBA layers).
pub const CRYPTOMATTE_LEVELS: u32 = 6;
/// Valid even range for `render.cryptomatte_levels`.
pub const CRYPTOMATTE_LEVELS_MIN: u32 = 2;
pub const CRYPTOMATTE_LEVELS_MAX: u32 = 16;
/// Built-in `--channels` output tokens in default order (the renderer parses
/// exactly these). EXR layers use the same names (`object_index.X`) and an AOV
/// writes `<name>.*`, so AOVs may not take these names.
pub const OUTPUT_CHANNELS: &[&str] = &["color", "depth", "object_index", "view_normal", "motion", "camera", "shadow_catcher"];
/// Standard `std/path` EXR-only lighting layer, variance, and denoising guide channel tokens.
pub const PATH_PASS_CHANNELS: &[&str] = &[
    "diffuse",
    "diffuse_direct",
    "diffuse_indirect",
    "glossy",
    "glossy_direct",
    "glossy_indirect",
    "transmission",
    "transmission_direct",
    "transmission_indirect",
    "volume",
    "volume_direct",
    "volume_indirect",
    "emission",
    "environment",
    "normal",
    "position",
    "vector",
    "uv",
    "ao",
    "material_index",
    "sample_count",
    "mist",
    "diffuse_color",
    "glossy_color",
    "transmission_color",
    "variance",
    "denoising_albedo",
    "denoising_normal",
    "roughness",
    "specular_hit_distance",
    "bounce_albedo",
    "bounce_normal",
    "bounce_count",
    "mask_caustic",
    "mask_volume",
    "mask_hair",
];
/// Reserved light group name for sources without an authored `lightgroup`.
pub const LIGHTGROUP_UNGROUPED: &str = "ungrouped";
/// Valid authored or requested light group name (`[A-Za-z_][A-Za-z0-9_]*`).
pub fn is_valid_lightgroup_name(name: &str) -> bool {
    let mut bytes = name.bytes();
    bytes.next().is_some_and(|b| b.is_ascii_alphabetic() || b == b'_')
        && bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_')
}
/// EXR layer names and prefixes reserved for built-in channels, light groups, path passes, and Cryptomatte.
pub fn is_reserved_aov_name(name: &str) -> bool {
    OUTPUT_CHANNELS.contains(&name)
        // New optional passes check authored layer collisions after output selection.
        || (PATH_PASS_CHANNELS.contains(&name) && !matches!(name, "normal" | "position" | "vector" | "uv" | "ao" | "mist" | "sample_count" | "material_index" | "diffuse_color" | "glossy_color" | "transmission_color"))
        || matches!(name, "noisy_image" | "crypto_object" | "crypto_material" | "crypto_asset")
        || name.starts_with("lightgroup_")
        || name.starts_with("CryptoObject")
        || name.starts_with("CryptoMaterial")
        || name.starts_with("CryptoAsset")
}
/// OpenPBR Surface 1.1.1 parameters, generated from `openpbr-params.md` (the spec's reference table).
pub const OPENPBR: &[OpenPbrParam] = include!(concat!(env!("OUT_DIR"), "/openpbr.rs"));
/// Inputs consumed by the GPU table. Approximation-only metadata cannot change
/// material layouts, shader identities or installed transport capabilities.
pub const OPENPBR_TABLE: &[OpenPbrParam] = include!(concat!(env!("OUT_DIR"), "/openpbr_table.rs"));

/// Blender 5.2.1 render defaults: 1920 x 1080 at 24 fps.
pub(super) const RESOLUTION: [u32; 2] = [1920, 1080];
pub(super) const FPS: crate::Time = crate::Time::integer(24);
/// Blender 5.2.1 motion blur: half-frame shutter (180 degrees).
pub const MOTION_BLUR_SHUTTER: f32 = 0.5;

/// vork: screen AO radius and strength.
/// Blender 5.2.1 spot: 45 degree cone (22.5 degree half angle), blend 0.15.
pub(super) const SPOT_BLEND: f32 = 0.15;
/// Blender 5.2.1 SpotLight.spot_size default, 45 degrees (full cone angle).
pub(super) const SPOT_SIZE: f32 = std::f32::consts::FRAC_PI_4;
/// Blender 5.2.1 Add Light colour; also an environment image's multiplier.
pub(super) const WHITE: [f32; 3] = [1.; 3];
/// Rejects zero-length rotations; zero scale is valid and hides geometry.
pub(super) const NONDEGENERATE_EPSILON: f32 = 1e-8;

/// Blender factory scene frame range 1..250 at 24 fps, expressed as seconds.
pub(super) const DURATION_SECONDS: &str = "125/12";
/// Blender area-light dimensions, metres; point source radius remains zero.
pub(super) const AREA_DIMENSION_M: f32 = 1.;
pub(super) fn area_dimension() -> f32 {
    AREA_DIMENSION_M
}

/// Blender 5.2.1 Add Light operators: sun irradiance 1 W/m², local power 10 W.
pub(super) const SUN_INTENSITY: f32 = 1.;
pub(super) const LOCAL_INTENSITY: f32 = 10.;

/// Avoid misleading spelling suggestions when every candidate is unrelated.
pub(super) const SUGGESTION_MIN_DISTANCE: usize = 1;
/// Allow proportionally more typos in longer identifiers.
pub(super) const SUGGESTION_LENGTH_DIVISOR: usize = 3;

/// Keep large node tables from turning one error into thousands of candidate names.
pub(super) const SUGGESTION_DISPLAY_LIMIT: usize = 5;
/// Blender 5.2.1 Background shader strength.
pub(super) const ENVIRONMENT_INTENSITY: f32 = 1.;

/// Blender factory World Background colour, scene linear.
pub const ENVIRONMENT_COLOR: [f32; 3] = [0.05; 3];
/// Blender 5.2.1 Light.temperature hard range in kelvin.
pub const LIGHT_TEMPERATURE_MIN: f32 = 800.;
pub const LIGHT_TEMPERATURE_MAX: f32 = 20000.;
/// vork: peak source radiance kept in the filtered environment when extracting a sun.

/// Unmodified animation layers use full weight and real-time speed.
const LAYER_UNIT: f32 = 1.;
pub(super) fn layer_unit() -> f32 {
    LAYER_UNIT
}
/// Node clock defaults: local time begins at content second 0, at real-time speed.
pub(super) fn clock_zero() -> vork_time::Clock { vork_time::Clock::from(0.) }
pub(super) fn clock_one() -> vork_time::Clock { vork_time::Clock::from(1.) }

/// Blender 5.2.1 sun full angular diameter, radians (0.526 degrees).
pub(super) fn sun_angle() -> f32 {
    0.526_f32.to_radians()
}

/// Blender 5.2.1 Subdivision Surface render defaults.
pub(super) fn subdivision_render_levels() -> u32 { 2 }
pub(super) fn subdivision_limit() -> bool { true }


pub(super) fn area_spread() -> f32 { std::f32::consts::PI }
pub(super) fn spot_blend() -> f32 { SPOT_BLEND }
pub(super) fn spot_size() -> f32 { SPOT_SIZE }

/// The geometry chain default; absence preserves existing scene behavior.
pub fn geometry_stages()->Vec<super::GeometryStage> {super::GeometryStage::DEFAULT.to_vec()}
/// SVG 2 stroke-width initial value.
pub(super) fn stroke_width() -> f32 { 1. }
/// SVG 2 stroke-miterlimit initial value.
pub(super) fn miter_limit() -> f32 { 4. }
