//! Render profiles: named, versioned data files of settings-tier values.
//!
//! A profile never holds scene content. The render call picks one (default
//! `std/final`) and may add explicit values; precedence is built-in defaults <
//! profile < explicit values. Provider admission follows scene effects.
use super::*;

/// The default profile when a render call names none.
pub const DEFAULT_PROFILE: &str = "std/final";

/// Denoising mode for a render call: off, per-frame OIDN, or cross-frame sequence denoising.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum DenoiseMode {
    Enabled(bool),
    Named(DenoisePreset),
}
impl Default for DenoiseMode {
    fn default() -> Self { Self::Enabled(false) }
}
impl From<bool> for DenoiseMode {
    fn from(value: bool) -> Self { Self::Enabled(value) }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DenoisePreset {
    Sequence,
}

/// User intent. Technique controls belong to the renderer.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
#[schemars(rename = "Settings")]
pub struct RenderSettings {
    /// Deterministic sampling seed, independent of the selected technique.
    #[schemars(extend("x-source" = "vork", "x-help-path" = "settings.seed", "x-help" = "u32; deterministic sampling seed"))]
    pub seed: u32,
    /// Override the profile sample budget; more samples means cleaner and slower.
    #[schemars(range(min = MIN_RENDER_SAMPLES, max = MAX_RENDER_SAMPLES), extend("x-source" = "vork", "x-help-path" = "settings.samples", "x-help" = format!("u32; {MIN_RENDER_SAMPLES}..{MAX_RENDER_SAMPLES}; more samples means cleaner and slower")))]
    #[serde(deserialize_with = "deserialize_samples", skip_serializing_if = "Option::is_none")]
    #[schemars(with = "u32")]
    pub samples: Option<std::num::NonZeroU32>,
    /// Enable optional scene-linear OIDN (`true`), cross-frame sequence denoising (`"sequence"`), or disable (`false`).
    #[schemars(extend("x-source" = "vork", "x-help-path" = "settings.denoise", "x-help" = "bool|\"sequence\"; optional OIDN on/off or cross-frame sequence denoising; off retains profile reconstruction"))]
    pub denoise: DenoiseMode,
}

fn deserialize_samples<'de, D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Option<std::num::NonZeroU32>, D::Error> {
    let samples = std::num::NonZeroU32::deserialize(d)?;
    if !(MIN_RENDER_SAMPLES..=MAX_RENDER_SAMPLES).contains(&samples.get()) {
        return Err(serde::de::Error::custom(format_args!("samples must be an integer in {MIN_RENDER_SAMPLES}..={MAX_RENDER_SAMPLES}")));
    }
    Ok(Some(samples))
}

/// Camera-relative diffuse lighting and finite screen-space contact shadows.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StudioRig {
    pub key_direction: [f32; 3],
    pub fill_direction: [f32; 3],
    pub key_weight: f32,
    pub fill_weight: f32,
    pub ambient: f32,
    pub background: [f32; 3],
    /// Reach as a fraction of the vertical field at the receiver.
    pub contact_radius: f32,
    pub contact_strength: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PathPicks {
    #[serde(flatten)]
    pub quality: PathQuality,
    pub subsurface: SubsurfaceMethod,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PathQuality {
    pub bounces: PathBounces,
    pub sample_clamp: SampleClamp,
    pub caustics: Caustics,
    pub adaptive: AdaptiveSampling,
    #[serde(deserialize_with = "super::numeric")]
    #[schemars(range(min = 0.0))]
    pub light_sampling_threshold: f32,
    /// Supply camera pixel footprints to authored triangle materials at primary hits.
    pub specular_antialiasing: bool,
    pub animated_seed: bool,
    pub film_filter: PathFilmFilter,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PathBounces {
    #[schemars(range(max = 255))]
    pub total: u32,
    #[schemars(range(max = 255))]
    pub diffuse: u32,
    #[schemars(range(max = 255))]
    pub glossy: u32,
    #[schemars(range(max = 255))]
    pub transmission: u32,
    #[schemars(range(max = 255))]
    pub volume: u32,
    #[schemars(range(max = 255))]
    pub transparent: u32,
}

impl PathBounces {
    /// Internal per-path safety bound for transparent crossings (cutouts, thin
    /// transparent sheets, and submerged lower-priority dielectric boundaries).
    pub const TRANSPARENT_CROSSING_LIMIT: u32 = 64;
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SampleClamp {
    #[serde(deserialize_with = "super::numeric")]
    #[schemars(range(min = 0.0))]
    pub direct: f32,
    #[serde(deserialize_with = "super::numeric")]
    #[schemars(range(min = 0.0))]
    pub indirect: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Caustics {
    pub reflective: bool,
    pub refractive: bool,
    #[serde(default)]
    pub photon: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AdaptiveSampling {
    pub enabled: bool,
    #[serde(deserialize_with = "super::numeric")]
    #[schemars(range(min = 0.0))]
    pub noise_threshold: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PathFilmFilter {
    pub method: PathFilmMethod,
    #[serde(deserialize_with = "super::numeric")]
    #[schemars(extend("exclusiveMinimum" = 0))]
    pub width: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PathFilmMethod { BlackmanHarris }

/// Filter used when a fast denoiser is admitted.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RasterFiltering {
    /// Gather lighting on eligible views, using whole-image OIDN on other views.
    SpatialGather,
    /// Apply whole-image OIDN, with film reconstruction when OIDN is unavailable.
    WholeImageOidn,
}

mod recipe;
pub use recipe::*;
#[cfg(test)]
use recipe::overlay;

/// The complete render-call field whitelist. Scene documents and tracks are
/// decoded without these values and are never rewritten by an override walker.
#[derive(Debug, Default, Serialize)]
pub struct CallOverrides {
    pub settings: serde_json::Map<String, serde_json::Value>,
    pub resolution: Option<[u32;2]>,
    pub fps: Option<crate::Time>,
    pub camera: Option<String>,
}
/// Output fields omitted from the admitted scene document.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeliveryOmissions {
    pub resolution: bool,
    pub fps: bool,
}

/// The bundled delivery budget used for fields the scene and call omit.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
pub struct DeliveryDefaults {
    pub resolution: Option<[u32; 2]>,
    pub fps: Option<crate::Time>,
}

impl DeliveryDefaults {
    pub fn resolve(self, call: &CallOverrides, omitted: DeliveryOmissions) -> Self {
        Self {
            resolution: call.resolution.or(self.resolution.filter(|_| omitted.resolution)),
            fps: call.fps.or(self.fps.filter(|_| omitted.fps)),
        }
    }
}

/// One render-call field, read straight into its type. A value of any other
/// shape is refused as it is read, before anything is built from it: a JSON
/// value parsed from a `--set` string can hold many times the string's bytes.
enum Field { Seed, Samples, Denoise, Resolution([u32; 2]), Camera(String), Fps(crate::Time) }

const RESOLUTION: &str = "--set resolution: expected [width,height] or WxH";

impl Field {
    fn read<'de, D: serde::Deserializer<'de, Error = serde_json::Error>>(key: &str, value: D) -> Result<Self> {
        Ok(match key {
            "seed" => { u32::deserialize(value).context("--set seed: expected u32")?; Self::Seed }
            "samples" => {
                let expected = || format!("--set samples: expected integer in {MIN_RENDER_SAMPLES}..={MAX_RENDER_SAMPLES}");
                let samples = u32::deserialize(value).with_context(expected)?;
                ensure!((MIN_RENDER_SAMPLES..=MAX_RENDER_SAMPLES).contains(&samples), "{}", expected());
                Self::Samples
            }
            "denoise" => { DenoiseMode::deserialize(value).context("--set denoise: expected bool or \"sequence\"")?; Self::Denoise }
            "resolution" => Self::resolution(<[u32; 2]>::deserialize(value).context(RESOLUTION)?)?,
            "camera" => Self::Camera(String::deserialize(value).context("--set camera: expected a camera name")?),
            "fps" => {
                let fps = crate::Time::deserialize(value).context("--set fps: expected positive number or rational string")?;
                ensure!(fps > crate::Time::ZERO && fps.as_f32().is_finite(), "--set fps: must be positive and finite");
                Self::Fps(fps)
            }
            _ => anyhow::bail!("--set {key}: allowed fields: {}; scene fields belong in the scene; quality uses --profile std/previs, std/final or std/path", CallOverrides::KEYS.join(", ")),
        })
    }

    fn resolution(size: [u32; 2]) -> Result<Self> {
        ensure!(size.iter().all(|v| *v > 0), "--set resolution: dimensions must be positive");
        Ok(Self::Resolution(size))
    }
}

impl CallOverrides {
    pub const KEYS: &'static [&'static str] = &["resolution", "fps", "seed", "samples", "denoise", "camera"];
    pub fn parse(text:&str)->Result<(String,serde_json::Value)> {
        let (key,text)=text.split_once('=').context("expected KEY=VALUE")?;
        Ok((key.to_owned(), Self::parse_value(key, text)?))
    }
    /// The value of `--set KEY=VALUE` for `key`: JSON, a bare camera name, or
    /// a resolution as WxH or W,H. Its shape is checked while it is read, so a
    /// value is built only once it is known to be one scalar, string or pair.
    pub fn parse_value(key:&str, text:&str)->Result<serde_json::Value> {
        if key == "camera" && !text.starts_with('"') {
            return Ok(serde_json::Value::String(text.to_owned()));
        }
        if key == "denoise" && text == "sequence" {
            return Ok(serde_json::Value::String("sequence".to_owned()));
        }
        if key == "resolution" && !text.starts_with('[') {
            let mut sizes = text.split(['x', ',']).map(|v| v.trim().parse::<u32>());
            let (Some(Ok(width)), Some(Ok(height)), None) = (sizes.next(), sizes.next(), sizes.next()) else { anyhow::bail!(RESOLUTION) };
            Field::resolution([width, height])?;
            return Ok(serde_json::json!([width, height]));
        }
        let mut reader = serde_json::Deserializer::from_str(text);
        Field::read(key, &mut reader)?;
        reader.end().with_context(|| format!("--set {key}: expected one JSON value"))?;
        Ok(serde_json::from_str(text)?)
    }
    pub fn resolve(values:impl IntoIterator<Item=(String,serde_json::Value)>)->Result<Self> {
        let mut result=Self::default();
        for (key,value) in values {
            match Field::read(&key, &value)? {
                Field::Seed | Field::Samples | Field::Denoise => { result.settings.insert(key, value); }
                Field::Resolution(size) => result.resolution = Some(size),
                Field::Camera(name) => result.camera = Some(name),
                Field::Fps(fps) => result.fps = Some(fps),
            }
        }
        Ok(result)
    }
}

#[cfg(any(test, feature = "test-support"))]
#[path = "../../../test_scene_fixtures.rs"]
mod test_scene_fixtures;

/// Internal test fixtures force providers without making them authoring settings.
#[cfg(any(test, feature = "test-support"))]
pub fn with_test_settings(scene: &str, settings: &str) -> serde_json::Result<serde_json::Value> {
    test_scene_fixtures::with_test_settings(scene, settings)
}

/// Resolve internal overrides for diagnostics compiled only with test support.
#[cfg(any(test, feature = "test-support"))]
pub fn test_settings(base: &Settings, overrides: &serde_json::Map<String, serde_json::Value>) -> Result<Settings> {
    if overrides.is_empty() {
        return Ok(base.clone());
    }
    let mut value = if let Some(integrator) = overrides.get("integrator") {
        serde_json::to_value(Settings::with_integrator(serde_json::from_value(serde_json::json!({"integrator":integrator}))?))?
    } else { serde_json::to_value(base)? };
    value.as_object_mut().unwrap().extend(overrides.clone());
    let mut settings: Settings = serde_json::from_value(value)?;
    settings.fallback = base.fallback;
    if overrides.contains_key("samples") && let Some(fallback) = &mut settings.fallback {
        fallback.keep_samples = true;
    }
    // A provider override on the same integrator retains its profile's internal policy.
    if !overrides.contains_key("integrator") {
        settings.approximate_field_boundaries = base.approximate_field_boundaries;
        settings.studio_clay = base.studio_clay;
        settings.clay_albedo = base.clay_albedo;
    }
    if !overrides.contains_key("denoiser") {settings.explicit_denoise=base.explicit_denoise;}
    Ok(settings)
}

/// Testing aid: write a scene document holding preset `render.settings` as the
/// repo's convention, a scene file plus its sibling `X.profile.json`; returns that profile.
#[cfg(any(test, feature = "test-support"))]
pub fn write_authored(path: &Path, scene: &serde_json::Value) -> Result<Option<Profile>> {
    test_scene_fixtures::write_authored_with(path, scene, Profile::parse)
}

/// Testing aid: replace a scene document's integrator settings, keeping its
/// sample budgets (as an integrator switch did before settings left the scene).
#[cfg(any(test, feature = "test-support"))]
pub fn replace_integrator(scene: &mut serde_json::Value, integrator: serde_json::Value) {
    test_scene_fixtures::replace_integrator(scene, integrator);
}

impl Scene {
    /// The scene file's content: everything but the resolved render settings.
    pub fn content_json(&self) -> serde_json::Result<serde_json::Value> {
        let mut value = serde_json::to_value(self)?;
        value["render"].as_object_mut().map(|render| render.remove("settings"));
        Ok(value)
    }
    /// Apply resolved settings and check the scene's requirements against them.
    pub fn apply_settings(&mut self, settings: Settings) -> Result<()> {
        self.render_mut().settings = settings;
        self.validate()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn duplicate_profile_fields_name_the_conflict_before_inheritance() {
        for (document, key) in [
            (br#"{"version":1,"base":"std/path","base":"std/final"}"#.as_slice(), "base"),
            (br#"{"version":1,"base":"std/final","sampling":{"samples":8,"samples":16}}"#, "samples"),
            (br#"{"version":1,"base":"std/path","secondary":{"diffuse":{"bounces":1,"bounces":2}}}"#, "bounces"),
        ] {
            let error = Profile::parse("custom.json", document).unwrap_err();
            assert!(error.to_string().contains("profile custom.json"), "{error}");
            assert!(error.to_string().contains(&format!("duplicate field `{key}`")), "{error}");
        }
    }

    #[test]
    fn public_sample_limits_match_schema_help_and_admission() {
        let schema = super::super::schema().to_value();
        let samples = &schema["$defs"]["Settings"]["properties"]["samples"];
        assert_eq!(samples["minimum"], MIN_RENDER_SAMPLES);
        assert_eq!(samples["maximum"], MAX_RENDER_SAMPLES);
        let help_range = format!("{MIN_RENDER_SAMPLES}..{MAX_RENDER_SAMPLES}");
        assert!(samples["x-help"].as_str().unwrap().contains(&help_range));
        assert!(include_str!("../../../../docs/help/profiles.md").contains(&help_range));
        assert_eq!(schema["x-max-json-depth"], MAX_JSON_DEPTH);
        assert_eq!(schema["x-supported-node-depth"], MAX_NODE_DEPTH);

        for (budget, accepted) in [
            (MIN_RENDER_SAMPLES - 1, false),
            (MIN_RENDER_SAMPLES, true),
            (MAX_RENDER_SAMPLES, true),
            (MAX_RENDER_SAMPLES + 1, false),
        ] {
            let value = serde_json::json!(budget);
            let profile = serde_json::json!({"version": 1, "base": "std/path", "sampling": {"samples": value}});
            assert_eq!(Profile::parse("boundary", &serde_json::to_vec(&profile).unwrap()).is_ok(), accepted);
            assert_eq!(CallOverrides::parse(&format!("samples={budget}")).is_ok(), accepted);
            let mut scene = Scene::from_json(br#"{"version":2,"nodes":[{"type":"camera"}]}"#).unwrap();
            let mut settings = scene.render.settings.clone();
            settings.samples = budget;
            assert_eq!(scene.apply_settings(settings).is_ok(), accepted);
        }
    }

    #[test]
    fn settings_constructors_use_the_shipping_raster_filter() {
        let base = Settings::default();
        let overrides = serde_json::json!({"integrator": "raster"});
        let forced = test_settings(&base, overrides.as_object().unwrap()).unwrap();
        let parsed: Settings = serde_json::from_str("{}").unwrap();
        let shipping = Profile::load("std/final").unwrap().resolve(&Default::default()).unwrap();
        assert_eq!(forced.filtering, shipping.filtering);
        assert_eq!(base.filtering, shipping.filtering);
        assert_eq!(parsed.filtering, shipping.filtering);

        let explicit: Settings = serde_json::from_str(r#"{"filtering":"spatial_gather"}"#).unwrap();
        assert_eq!(explicit.filtering, RasterFiltering::SpatialGather);
    }

    #[test]
    fn test_techniques_keep_explicit_samples_on_denoiser_fallback() {
        let base = Profile::load("std/final").unwrap().resolve(&Default::default()).unwrap();
        for (overrides, expected) in [
            (serde_json::json!({"samples": 2}), 2),
            (serde_json::json!({"seed": 1}), base.undenoised_samples()),
        ] {
            let mut settings = test_settings(&base, overrides.as_object().unwrap()).unwrap();
            settings.without_fast_denoiser();
            assert_eq!(settings.samples, expected);
        }
    }

    #[test]
    fn test_techniques_preserve_the_resolved_clay_look() {
        let mut base = Profile::load("std/previs").unwrap().resolve(&Default::default()).unwrap();
        base.clay_albedo = 0.37;
        assert_eq!(test_settings(&base, &Default::default()).unwrap(), base);
        let overrides = serde_json::from_value(serde_json::json!({"samples": 8})).unwrap();
        let actual = test_settings(&base, &overrides).unwrap();
        base.samples = 8;
        assert_eq!(actual, base);
    }

    #[test]
    fn delivery_overrides_belong_to_the_render_call() {
        let defaults = CallOverrides::resolve([]).unwrap();
        assert_eq!(defaults.resolution, None);
        assert_eq!(defaults.fps, None);
        let call = CallOverrides::resolve([
            ("resolution".into(), serde_json::json!([1080, 1920])),
            ("fps".into(), serde_json::json!(30)),
        ]).unwrap();
        assert_eq!(call.resolution, Some([1080, 1920]));
        assert_eq!(call.fps, Some(crate::Time::integer(30)));
    }

    #[test]
    fn numeric_levels_are_refused_with_their_replacements() {
        for (level, replacement) in [(0, "std/final"), (1, "std/final"), (2, "std/path"), (3, "std/previs")] {
            for mut document in [serde_json::json!({"version": 1}), serde_json::json!({"version":1, "base":"std/path"})] {
                document["level"] = level.into();
                let error = Profile::parse("custom.json", &serde_json::to_vec(&document).unwrap()).unwrap_err();
                let mut expected = format!(
                    r#"profile custom.json: replace profile.level = {level} with "base": "{replacement}""#
                );
                if level == 0 {
                    expected.push_str(". If sampling.samples is absent, set it to 4 to keep the old budget");
                }
                assert_eq!(error.to_string(), expected);
                document.as_object_mut().unwrap().remove("level");
                document["base"] = replacement.into();
                if level == 0 { document["sampling"] = serde_json::json!({"samples":4}); }
                Profile::parse("custom.json", &serde_json::to_vec(&document).unwrap()).unwrap();
            }
        }
        for document in [
            serde_json::json!({"version": 1, "level": 4}),
            serde_json::json!({"version": 1, "base": 2}),
            serde_json::json!({"version": 1, "base": "std/unknown"}),
            serde_json::json!({"version": 1}),
        ] {
            assert!(Profile::parse("custom.json", &serde_json::to_vec(&document).unwrap()).is_err());
        }
    }

    #[test]
    fn strategy_is_refused_as_a_profile_field() {
        for document in [
            br#"{"version":1,"strategy":"std/path"}"#.as_slice(),
            br#"{"version":1,"base":"std/path","strategy":"std/path"}"#.as_slice(),
        ] {
            let error = Profile::parse("custom.json", document).unwrap_err();
            assert!(error.to_string().contains("unknown field strategy"), "{error}");
        }
    }

    #[test]
    fn profile_files_refuse_retired_keys_and_aliases() {
        for (field, value, replacement) in [
            ("path", serde_json::json!({"bounces":{"total":2}}), "secondary.bounces"),
            ("settings", serde_json::json!({"denoise":false}), "reconstruct"),
            ("raster", serde_json::json!({"filtering":"whole_image_oidn"}), "reconstruct=auto"),
            ("clay", serde_json::json!({"lighting":{"studio":{"ambient":0.2}}}), "fragment=std/studio"),
            ("resolution", serde_json::json!([16,16]), "render.resolution"),
        ] {
            let mut file = serde_json::json!({"version":1,"base":"std/final"});
            file[field]=value;
            let error = Profile::parse("custom", &serde_json::to_vec(&file).unwrap()).unwrap_err();
            assert!(error.to_string().contains(replacement), "{error}");
        }
    }

    #[test]
    fn profile_files_point_call_override_keys_to_their_destinations() {
        for &key in CallOverrides::KEYS {
            let (value, expected): (serde_json::Value, &[&str]) = match key {
                "resolution" => (serde_json::json!([1920, 1080]), &["render.resolution", "--set resolution"]),
                "fps" => (serde_json::json!(24), &["render.fps", "--set fps"]),
                "camera" => (serde_json::json!("main"), &["render.camera", "--set camera"]),
                "samples" => (serde_json::json!(16), &["sampling.samples", "--set samples"]),
                "seed" => (serde_json::json!(42), &["sampling.seed", "--set seed"]),
                "denoise" => (serde_json::json!("sequence"), &["reconstruct", "sequence", "--set denoise"]),
                other => panic!("unexpected CallOverrides key {other}"),
            };
            let mut file = serde_json::json!({"version": 1, "base": "std/final"});
            file[key] = value;
            let error = Profile::parse("custom", &serde_json::to_vec(&file).unwrap())
                .unwrap_err()
                .to_string();
            assert!(!error.contains("remove this field"), "{key}: {error}");
            for needle in expected {
                assert!(error.contains(needle), "{key}: missing {needle:?} in {error}");
            }
        }
        for file in [
            serde_json::json!({"version": 1, "base": "std/final", "denoise": {"sequence": true}}),
            serde_json::json!({"version": 1, "base": "std/final", "sampling": {"denoise": "sequence"}}),
            serde_json::json!({"version": 1, "base": "std/final", "settings": {"denoise": false}}),
        ] {
            let error = Profile::parse("custom", &serde_json::to_vec(&file).unwrap())
                .unwrap_err()
                .to_string();
            assert!(error.contains("reconstruct") && error.contains("sequence"), "{error}");
        }
    }

    #[test]
    fn named_bases_preserve_legacy_techniques_and_capture_policy() {
        // Levels 1, 2 and 3 selected final, path and previs. Draft (0) now uses final's policy.
        for (name, is_path, is_previs, budget, fallback) in [
            ("std/final", false, false, 8, None),
            ("std/path", true, false, 64, None),
            ("std/previs", false, true, 1, None),
        ] {
            let bytes = serde_json::to_vec(&serde_json::json!({
                "version": 7, "description": "custom", "base": name, "sampling": {"seed": 11, "samples": budget}, "reconstruct": if !is_path && !is_previs {"film"} else {"none"}
            })).unwrap();
            let profile = Profile::parse("custom.json", &bytes).unwrap();
            let base = profile.resolve(&Default::default()).unwrap();
            assert_eq!(profile.blocks.version, 7);
            assert_eq!(profile.blocks.description, "custom");
            assert_eq!(base.samples, budget);
            assert_eq!(base.fallback, fallback);
            assert_eq!(base.integrator.is_path(), is_path);
            assert_eq!(base.approximate_field_boundaries, !is_path);
            assert_eq!(base.reconstruct, !is_path && !is_previs);
            assert_eq!(base.center_lighting, is_previs);
            assert_eq!(base.approximate_path_looks, !is_path);
            assert_eq!(base.direct_only, is_previs);
            if let Some(raster) = base.integrator.raster() {
                assert_eq!(raster.fast_gi.as_ref().map(|gi| gi.method), (!is_previs).then_some(FastGiMethod::Auto));
                assert_eq!(raster.reflections, if is_previs { Reflections::Environment } else { Reflections::Auto });
                assert_eq!(raster.refraction, if is_previs { Refraction::Environment } else { Refraction::Screen });
                assert_eq!(raster.shadow_method, ShadowMethod::Auto);
                assert!(raster.probes.is_none());
            }
            assert_eq!(base.seed, 11);
            assert_eq!(base.explicit_denoise, Some(false));

            let call = CallOverrides::resolve([
                ("samples".into(), 17.into()), ("seed".into(), 29.into()), ("denoise".into(), true.into()),
            ]).unwrap();
            let settings = profile.resolve(&call.settings).unwrap();
            assert_eq!((settings.samples, settings.seed, settings.explicit_denoise), (17, 29, Some(true)));
            assert!(settings.integrator.denoiser().is_some());
            assert_eq!(settings.fallback, None);
            let mut scene = Scene::from_json(br#"{"version":2,"nodes":[{"type":"camera"}]}"#).unwrap();
            scene.apply_settings(settings.clone()).unwrap();
            let capture: Image = serde_json::from_value(serde_json::json!({"render":{"resolution":[16,16]}})).unwrap();
            assert_eq!(capture.resolved_render(&scene.render).unwrap().settings, settings);
            let mut fallback_settings = settings;
            fallback_settings.without_fast_denoiser();
            assert_eq!(fallback_settings.approximate_field_boundaries, !is_path);
            assert_eq!(fallback_settings.approximate_path_looks, !is_path);
        }
    }

    #[test]
    fn provider_overrides_retain_the_raster_profile_policy() {
        let forced = serde_json::json!({"fast_gi": null, "reflections": "environment"});
        for name in ["std/draft", "std/final"] {
            let base = Profile::load(name).unwrap().resolve(&Default::default()).unwrap();
            let settings = test_settings(&base, forced.as_object().unwrap()).unwrap();
            let raster = settings.integrator.raster().unwrap();
            assert!(raster.fast_gi.is_none());
            assert_eq!(raster.reflections, Reflections::Environment);
            assert_eq!(settings.approximate_field_boundaries, base.approximate_field_boundaries);
            assert_eq!(settings.samples, base.samples);
        }
    }

    #[test]
    fn overlays_inherit_the_entire_bundled_recipe() {
        for base in ["std/path", "std/final", "std/previs"] {
            let original = Profile::load(base).unwrap().resolve(&Default::default()).unwrap();
            let overlay = serde_json::json!({"version":1,"base":base});
            let inherited = Profile::parse("local", &serde_json::to_vec(&overlay).unwrap()).unwrap();
            assert_eq!(original, inherited.resolve(&Default::default()).unwrap());
        }
    }

    #[test]
    fn profiles_record_explicit_denoise_intent() {
        for profile in ["std/previs", "std/draft", "std/final", "std/path"] {
            let profile=Profile::load(profile).unwrap();
            let default=profile.resolve(&Default::default()).unwrap();
            assert_eq!(default.explicit_denoise.unwrap_or(true), profile.name != "std/previs");
            for intent in [false,true] {
                let settings=profile.resolve(&serde_json::from_value(serde_json::json!({"denoise":intent})).unwrap()).unwrap();
                assert_eq!(settings.explicit_denoise,Some(intent));
            }
        }
        let profile=Profile::parse("custom.json",br#"{"version":1,"base":"std/final","reconstruct":"none"}"#).unwrap();
        assert_eq!(profile.resolve(&Default::default()).unwrap().explicit_denoise,Some(false));
    }

    #[test]
    fn previs_is_a_separate_look_with_inherited_capture_policy() {
        let profile = Profile::load("std/previs").unwrap();
        assert_eq!(profile.blocks.shading, Shading::Clay);
        let settings = profile.resolve(&Default::default()).unwrap();
        let raster=settings.integrator.raster().unwrap();
        assert!(settings.center_lighting);
        assert!(settings.approximate_path_looks && settings.direct_only);
        assert!(raster.fast_gi.is_none() && raster.probes.is_none() && raster.denoiser.is_none());
        assert_eq!(raster.reflections, Reflections::Environment);
        assert_eq!(raster.refraction, Refraction::Environment);
        assert_eq!(settings.samples, 1);
        assert!(settings.object_grey && settings.pinhole_instant);
        assert!(settings.studio_clay.is_some());
        assert_eq!(settings.max_direct_lights, Some(0));
        let denoise_off = CallOverrides::resolve([("denoise".into(), serde_json::json!(false))]).unwrap();
        assert_eq!(profile.resolve(&denoise_off.settings).unwrap(), settings);
        let mut scene=Scene::from_json(br#"{"version":2,"nodes":[{"type":"camera"}]}"#).unwrap();
        scene.apply_settings(settings.clone()).unwrap();
        let capture:Image=serde_json::from_value(serde_json::json!({"render":{"resolution":[16,16]}})).unwrap();
        assert_eq!(capture.resolved_render(&scene.render).unwrap().settings, settings);
        let overrides=CallOverrides::resolve([("denoise".into(),serde_json::json!(true))]).unwrap();
        assert!(Profile::load("std/previs").unwrap().resolve(&overrides.settings).unwrap().integrator.denoiser().is_some());
    }

    #[test]
    fn final_oidn_default_and_reconstruction_opt_out_preserve_transport() {
        let profile=Profile::load(DEFAULT_PROFILE).unwrap();
        let default=profile.resolve(&Default::default()).unwrap();
        assert!(!default.reconstruct);
        assert!(default.integrator.denoiser().is_some());
        assert_eq!(default.samples, 8);
        let raw=profile.resolve(&serde_json::from_value(serde_json::json!({"denoise":false})).unwrap()).unwrap();
        assert!(raw.integrator.denoiser().is_none());
        assert!(raw.reconstruct);
        assert_eq!(raw.samples,default.samples);
        let clean=profile.resolve(&serde_json::from_value(serde_json::json!({"denoise":true})).unwrap()).unwrap();
        assert!(clean.integrator.denoiser().is_some());
        assert!(!clean.reconstruct);
        assert_eq!(clean.samples,default.samples);
        let mut scene=Scene::from_json(br#"{"version":2,"nodes":[{"type":"camera"}]}"#).unwrap();
        scene.apply_settings(default.clone()).unwrap();
        let capture:Image=serde_json::from_value(serde_json::json!({"render":{"resolution":[16,16]}})).unwrap();
        assert_eq!(capture.resolved_render(&scene.render).unwrap().settings, default);
    }

    #[test]
    fn no_fast_denoiser_trades_oidn_for_samples_and_keeps_authored_budgets() {
        for name in ["std/draft", "std/final"] {
            let profile = Profile::load(name).unwrap();
            let mut settings = profile.resolve(&Default::default()).unwrap();
            assert_eq!(settings.fallback, Some(DenoiseFallback { samples: 32, keep_samples: false }));
            settings.without_fast_denoiser();
            assert!(settings.integrator.denoiser().is_none() && settings.reconstruct);
            assert_eq!(settings.samples, 32);
            let call = CallOverrides::resolve([("samples".into(), serde_json::json!(5))]).unwrap();
            let mut settings = profile.resolve(&call.settings).unwrap();
            assert_eq!(settings.fallback, Some(DenoiseFallback { samples: 32, keep_samples: true }));
            settings.without_fast_denoiser();
            assert!(settings.integrator.denoiser().is_none());
            assert_eq!(settings.samples, 5);
        }
    }

    #[test]
    fn path_recipe_resolves_the_original_transport_words() {
        let profile = Profile::load("std/path").unwrap();
        let settings = profile.resolve(&Default::default()).unwrap();
        let path = settings.integrator.path().unwrap();
        let q = path.quality;
        assert!(q.caustics.photon);
        let b = q.bounces;
        assert_eq!(
            [b.total, b.diffuse, b.glossy, b.transmission, b.volume, b.transparent],
            [12, 4, 4, 12, 12, PathBounces::TRANSPARENT_CROSSING_LIMIT],
        );
        assert_eq!([q.sample_clamp.direct.to_bits(),q.sample_clamp.indirect.to_bits()], [0,0x41200000]);
        assert_eq!([q.adaptive.noise_threshold.to_bits(),q.light_sampling_threshold.to_bits()], [0x3c23d70a;2]);
        assert!(q.caustics.reflective && q.caustics.refractive && q.adaptive.enabled);
        assert!(q.specular_antialiasing);
        assert!(!q.animated_seed);
        assert_eq!(q.film_filter.width.to_bits(), 0x3fc00000);
        assert_eq!(path.subsurface_method, Some(SubsurfaceMethod::RandomWalk));
        let local = Profile::parse("local", br#"{"version":2,"base":"std/path","reconstruct":"auto"}"#).unwrap();
        assert_eq!(settings, local.resolve(&Default::default()).unwrap());
    }

    #[test]
    fn path_profile_with_explicit_oidn_requires_denoising() {
        let file = br#"{"version":1,"base":"std/path","reconstruct":"oidn"}"#;
        let profile = Profile::parse("explicit-oidn", file).unwrap();
        let call = CallOverrides::default();
        let settings = profile.resolve(&call.settings).unwrap();
        assert!(settings.integrator.denoiser().is_some());
        assert!(settings.fallback.is_none());
    }

    #[test]
    fn unimplemented_lobe_fields_are_absent_from_schema_and_rejected() {
        let schema = crate::v2::schema().to_value();
        let properties = schema["$defs"]["Lobe"]["properties"].as_object().unwrap();
        for (field, value) in [
            ("resolution_scale", serde_json::json!(0.5)),
            ("resolution_scale", serde_json::json!("auto")),
            ("rays_per_pixel", serde_json::json!(1)),
            ("rays_per_pixel", serde_json::json!(0)),
        ] {
            assert!(!properties.contains_key(field), "{field} is published");
            for base in ["std/path", "std/final"] {
                for lobe in ["diffuse", "glossy", "transmission"] {
                    let file = serde_json::json!({
                        "version": 5, "base": base, "secondary": { (lobe): { (field): value } }
                    });
                    let error = Profile::parse("custom", &serde_json::to_vec(&file).unwrap())
                        .unwrap_err().to_string();
                    assert!(error.contains(&format!("secondary.{lobe}.{field}")), "{error}");
                }
            }
        }
    }

    #[test]
    fn every_shipped_profile_file_parses() {
        let profiles = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../libraries/std/profiles");
        for entry in std::fs::read_dir(profiles).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().is_some_and(|ext| ext == "json") {
                Profile::parse(&path.to_string_lossy(), &std::fs::read(&path).unwrap())
                    .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
            }
        }
    }

    #[test]
    fn raster_transmission_obeys_total_and_lobe_depths() {
        for depth in 0..=12 {
            for (total, transmission) in [(12, depth), (depth, 12)] {
                let file = serde_json::json!({
                    "version": 5, "base": "std/final",
                    "secondary": {"bounces": total, "transmission": {"bounces": transmission}}
                });
                let profile = Profile::parse("custom", &serde_json::to_vec(&file).unwrap()).unwrap();
                let settings = profile.resolve(&Default::default()).unwrap();
                let raster = settings.integrator.raster().unwrap();
                assert_eq!(raster.transmission_bounces, depth);
                assert_eq!(raster.refraction, Refraction::Screen);
            }
        }
    }

    #[test]
    fn legacy_raster_providers_refuse_unimplemented_bounce_limits() {
        for (secondary, field) in [
            (serde_json::json!({"bounces": 13}), "bounces"),
            (serde_json::json!({"diffuse": {"bounces": 2}}), "diffuse.bounces"),
            (serde_json::json!({"glossy": {"bounces": 2}}), "glossy.bounces"),
            (serde_json::json!({"transmission": {"bounces": 13}}), "transmission.bounces"),
        ] {
            let bytes = serde_json::to_vec(&serde_json::json!({
                "version": 1, "base": "std/final", "secondary": secondary
            })).unwrap();
            let error = Profile::parse("custom", &bytes).unwrap_err().to_string();
            assert!(error.starts_with(&format!("secondary.{field}:")), "{error}");
        }
    }

    #[test]
    fn automatic_sample_budgets_come_from_the_recipe() {
        let profile = Profile::parse("custom", br#"{
            "version": 1, "base": "std/final",
            "sampling": {"auto_samples": 3, "fallback_samples": 11}
        }"#).unwrap();
        let mut settings = profile.resolve(&Default::default()).unwrap();
        assert_eq!(settings.samples, 3);
        settings.without_fast_denoiser();
        assert_eq!(settings.samples, 11);
        let call = CallOverrides::resolve([CallOverrides::parse("samples=5").unwrap()]).unwrap();
        let mut settings = profile.resolve(&call.settings).unwrap();
        settings.without_fast_denoiser();
        assert_eq!(settings.samples, 5);

        for sampling in [
            serde_json::json!({"samples":"auto"}),
            serde_json::json!({"samples":"auto","auto_samples":0,"fallback_samples":32}),
            serde_json::json!({"samples":"auto","auto_samples":8,"fallback_samples":4097}),
        ] {
            let bytes = serde_json::to_vec(&serde_json::json!({
                "version": 1, "primary": "ray", "sampling": sampling
            })).unwrap();
            let error = Profile::parse("custom", &bytes).unwrap_err().to_string();
            assert!(error.contains("sampling."), "{error}");
        }
    }

    #[test]
    fn nested_fields_refuse_invalid_values_before_install() {
        for patch in [
            serde_json::json!({"secondary":{"bounces":256}}),
            serde_json::json!({"secondary":{"indirect_clamp":-1}}),
            serde_json::json!({"secondary":{"diffuse":{"resolution_scale":0.5}}}),
            serde_json::json!({"secondary":{"glossy":{"rays_per_pixel":1}}}),
            serde_json::json!({"sampling":{"noise_target":0}}),
            serde_json::json!({"sampling":{"budget_ms":null}}),
            serde_json::json!({"sampling":{"ray_budget":0}}),
        ] {
            let mut file = serde_json::json!({"version":1,"base":"std/path"});
            overlay(&mut file,patch);
            assert!(Profile::parse("custom",&serde_json::to_vec(&file).unwrap()).is_err());
        }
    }

    #[test]
    fn relative_bases_merge_lobes_and_report_cycles() {
        let root = r#"{"version":1,"base":"std/path","secondary":{"diffuse":{"bounces":2}}}"#;
        let child = r#"{"version":2,"base":"root.json","secondary":{"glossy":{"bounces":1}}}"#;
        let load = |base: &str| Profile::load_with("dir/child.json", |path| {
            let bytes = match path.to_str() {
                Some("dir/root.json") => base,
                Some("dir/child.json") => child,
                _ => return std::fs::read(path).map(std::sync::Arc::from),
            };
            Ok(std::sync::Arc::from(bytes.as_bytes()))
        });
        let profile = load(root).unwrap();
        let secondary = &profile.blocks.secondary;
        assert_eq!((secondary.bounces, secondary.diffuse.bounces, secondary.glossy.bounces),(12,Some(2),Some(1)));
        let error = load(r#"{"version":1,"base":"child.json"}"#).unwrap_err().to_string();
        assert!(error.contains("cycle") && error.contains("root.json") && error.contains("child.json"));
    }

    #[test]
    fn shipped_budgets_and_sample_overrides() {
        for (name, budget) in [("std/draft",8),("std/final",8),("std/previs",1),("std/path",64)] {
            let profile = Profile::load(name).unwrap();
            let default = profile.resolve(&Default::default()).unwrap();
            assert_eq!(default.samples, budget);
            assert_eq!(default.integrator.denoiser().is_some(), name != "std/previs");
            let undenoised = profile.resolve(serde_json::json!({"denoise":false}).as_object().unwrap()).unwrap();
            assert_eq!(undenoised.samples, budget);
            assert_eq!(undenoised.reconstruct, matches!(name, "std/draft" | "std/final"));
            assert!(undenoised.integrator.denoiser().is_none());
            if name == "std/path" {
                assert!(default.fallback.is_none());
                assert_eq!(default.explicit_denoise, Some(true));
            }
            for samples in [1, 7, 4096] {
                let call = CallOverrides::resolve([("samples".into(), serde_json::json!(samples))]).unwrap();
                let mut expected = default.clone();
                expected.samples = samples;
                // A call's budget survives a denoiser fallback.
                if let Some(fallback) = &mut expected.fallback { fallback.keep_samples = true; }
                assert_eq!(profile.resolve(&call.settings).unwrap(), expected);
            }
        }
        for denoise in [false, true] {
            let bytes = serde_json::to_vec(&serde_json::json!({"version":1,"base":"std/path","reconstruct":if denoise {"auto"} else {"none"}})).unwrap();
            let custom = Profile::parse("custom", &bytes).unwrap();
            assert_eq!(custom.resolve(&Default::default()).unwrap().samples, 64);
        }
        let profile = Profile::parse("custom", br#"{"version":1,"base":"std/final","sampling":{"samples":13}}"#).unwrap();
        assert_eq!(profile.resolve(&Default::default()).unwrap().samples, 13);
        let call = CallOverrides::resolve([("samples".into(), serde_json::json!(5))]).unwrap();
        assert_eq!(profile.resolve(&call.settings).unwrap().samples, 5);
        for value in [serde_json::json!(0), serde_json::json!(4097), serde_json::json!(null), serde_json::json!(1.5)] {
            let bytes = serde_json::to_vec(&serde_json::json!({"version":1,"base":"std/final","sampling":{"samples":value}})).unwrap();
            assert!(Profile::parse("bad", &bytes).is_err());
        }
    }

    #[test]
    fn explicit_denoise_false_returns_raw_ray_samples_with_authored_film() {
        let profile = Profile::parse("film", br#"{"version":1,"base":"std/path","reconstruct":"film"}"#).unwrap();
        assert!(profile.resolve(&Default::default()).unwrap().reconstruct);
        let call = CallOverrides::resolve([("denoise".into(), serde_json::json!(false))]).unwrap();
        let resolved = profile.resolve(&call.settings).unwrap();
        assert!(!resolved.reconstruct);
        assert!(resolved.integrator.denoiser().is_none());
    }

    #[test]
    fn auto_sample_budget_follows_resolved_reconstruction() {
        for (base, reconstruct, budget) in [("std/path", "none", 16), ("std/final", "film", 2)] {
            let bytes = serde_json::to_vec(&serde_json::json!({
                "version": 1, "base": base, "reconstruct": reconstruct,
                "sampling": {"samples": "auto", "auto_samples": 2, "fallback_samples": 16}
            })).unwrap();
            let profile = Profile::parse("custom", &bytes).unwrap();
            let default = profile.resolve(&Default::default()).unwrap();
            assert_eq!(default.samples, budget);
            let restated = CallOverrides::resolve([("denoise".into(), serde_json::json!(false))]).unwrap();
            assert_eq!(profile.resolve(&restated.settings).unwrap(), default);
            let explicit = serde_json::json!({"denoise": false, "samples": 7});
            assert_eq!(profile.resolve(explicit.as_object().unwrap()).unwrap().samples, 7);
        }
    }

    #[test]
    fn call_fields_are_explicit_and_typed() {
        for input in ["resolution=64x32","resolution=[64,32]","fps=24","seed=9","samples=1","samples=4096","denoise=true","camera=wide"] {CallOverrides::parse(input).unwrap();}
        for input in ["resolution=0x32","resolution=[1,2,3]","fps=0","samples=0","samples=-1","samples=1.5","samples=4097","samples=4294967296","samples=null","samples=true","seed=-1","denoise=1","frame_start=-1","frame_start=2","frame_end=8","render.resolution=[1,2]","settings.seed=2","compositor=[]","exposure=2"] {assert!(CallOverrides::parse(input).is_err(),"{input}");}
    }
    #[test]
    fn profile_names_are_provenance_and_default_resolution_is_explicit() {
        assert_eq!(DEFAULT_PROFILE, "std/final");
        let empty = CallOverrides::resolve([]).unwrap().settings;
        for name in crate::libraries::profile_names().unwrap() {
            let original = Profile::load(&name).unwrap();
            let bytes = std::fs::read(crate::libraries::StdJson::Profile.path(
                &crate::libraries::std_json_root().unwrap(), &name).unwrap()).unwrap();
            let renamed = Profile::parse("arbitrary-renamed-profile.json", &bytes).unwrap();
            assert_ne!(original.name, renamed.name);
            assert_eq!(original.resolve(&empty).unwrap(), renamed.resolve(&empty).unwrap());
            for key in ["seed"] {
                let overrides = CallOverrides::resolve([(key.into(), serde_json::json!(7))]).unwrap();
                let resolved = original.resolve(&overrides.settings).unwrap();
                assert_eq!(resolved.seed, 7);
                assert_eq!(resolved, renamed.resolve(&overrides.settings).unwrap());
            }
        }
        let resolved = Profile::load(DEFAULT_PROFILE).unwrap().resolve(&empty).unwrap();
        let explicit_final = Profile::load("std/final").unwrap().resolve(&empty).unwrap();
        assert_eq!(resolved, explicit_final);
        // Bare Rust defaults are a separate API contract, not the default profile.
        assert_eq!(Settings::default().integrator.raster().unwrap().refraction, Refraction::Environment);
        assert_eq!(resolved.integrator.raster().unwrap().refraction, Refraction::Screen);
        let bare=Settings::default();
        assert!(!bare.approximate_field_boundaries);
        assert!(bare.integrator.raster().unwrap().fast_gi.is_none());
        assert_eq!(bare.integrator.reflections(),Some(Reflections::Environment));
        for name in ["std/draft","std/final"] {
            let resolved=Profile::load(name).unwrap().resolve(&empty).unwrap();
            let raster=resolved.integrator.raster().unwrap();
            assert_eq!(raster.reflections,Reflections::Auto);
            assert_eq!(raster.fast_gi.as_ref().unwrap().method,FastGiMethod::Auto);
            assert!(raster.probes.is_none());
        }
    }

    #[test]
    fn draft_alias_resolves_to_final() {
        let draft = Profile::load("std/draft").unwrap();
        let final_profile = Profile::load("std/final").unwrap();
        assert_eq!(draft.name, final_profile.name);
        assert_eq!(draft.resolve(&Default::default()).unwrap(), final_profile.resolve(&Default::default()).unwrap());
    }

    #[test]
    fn intent_overrides_and_requirements() {
        let draft = Profile::load("std/draft").unwrap();
        let intent = CallOverrides::resolve([("seed".into(),serde_json::json!(42)),("denoise".into(),serde_json::json!(true))]).unwrap();
        let settings = draft.resolve(&intent.settings).unwrap();
        assert_eq!(settings.seed,42);
        assert!(settings.integrator.raster().unwrap().denoiser.is_some());
        let mut scene = Scene::from_json(br#"{"version":2,"nodes":[{"type":"camera"}]}"#).unwrap();
        scene.apply_settings(settings).unwrap();
        let path = Profile::load("std/path").unwrap();
        scene.apply_settings(path.resolve(&intent.settings).unwrap()).unwrap();
        assert_eq!(scene.render.settings.seed,42);
    }
    #[test]
    fn denoise_sequence_setting_resolves_for_call_and_profile() {
        for input in ["denoise=sequence", r#"denoise="sequence""#] {
            let (k, v) = CallOverrides::parse(input).unwrap();
            assert_eq!((k.as_str(), v), ("denoise", serde_json::json!("sequence")));
        }
        assert!(CallOverrides::parse("denoise=temporal").is_err());
        let call = CallOverrides::resolve([("denoise".into(), serde_json::json!("sequence"))]).unwrap();
        for name in ["std/path", "std/final"] {
            let settings = Profile::load(name).unwrap().resolve(&call.settings).unwrap();
            assert_eq!(settings.integrator.denoiser(), Some(&Denoiser { sequence: true }), "{name}");
            assert_eq!(settings.explicit_denoise, Some(true), "{name}");
            assert_eq!(settings.fallback, None, "{name}");
        }
        let profile = Profile::parse("seq.json", br#"{"version":1,"base":"std/path","reconstruct":"sequence"}"#).unwrap();
        let settings = profile.resolve(&Default::default()).unwrap();
        assert_eq!(settings.integrator.denoiser(), Some(&Denoiser { sequence: true }));
    }

    #[test]
    fn non_object_secondary_lobes_report_expected_bounces_shape() {
        for lobe in ["diffuse", "glossy", "transmission"] {
            let bytes = serde_json::to_vec(&serde_json::json!({
                "version": 1,
                "base": "std/path",
                "secondary": { (lobe): 4 }
            }))
            .unwrap();
            let error = Profile::parse("custom", &bytes).unwrap_err().to_string();
            assert!(
                error.contains(&format!("secondary.{lobe} must be an object"))
                    && error.contains(r#"{"bounces": 4}"#),
                "{error}"
            );
        }
    }

    #[test]
    fn scene_files_carry_no_settings() {
        for text in [r#"{"version":2,"nodes":[{"type":"camera"}],"render":{"settings":{"seed":4}}}"#,
            r#"{"version":2,"nodes":[{"type":"camera"}],"render":{"samples":4}}"#] {
            let error = Scene::from_json(text.as_bytes()).unwrap_err().to_string();
            assert!(error.contains("--profile"), "{error}");
        }
    }
}

/// Normalize inline resource declarations without reading assets or validating a
/// complete scene, for CPU-only code-generation corpus tests.
#[cfg(any(test, feature = "test-support"))]
pub fn lower_inline_resources_for_test(value: &mut serde_json::Value) {
    super::inline::lower(value);
}

/// Test equivalent of the public scene reader's inline-resource lowering, with
/// internal render settings retained for provider-specific assertions.
#[cfg(any(test, feature = "test-support"))]
pub fn from_test_value<T: serde::de::DeserializeOwned>(mut value: serde_json::Value) -> serde_json::Result<T> {
    if std::any::type_name::<T>() == std::any::type_name::<super::Scene>() {
        super::inline::lower(&mut value);
    }
    serde_json::from_value(value)
}
#[cfg(any(test, feature = "test-support"))]
pub fn from_test_str<T: serde::de::DeserializeOwned>(value: &str) -> serde_json::Result<T> {
    from_test_value(serde_json::from_str(value)?)
}
