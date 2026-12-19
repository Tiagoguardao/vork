use super::*;
use crate::libraries::{StdJson, std_json_root};
use serde::de::{DeserializeSeed, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, Value};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Primary {
    Raster,
    Ray,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Shading {
    #[default]
    Material,
    Clay,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Reconstruction {
    Auto,
    Oidn,
    Sequence,
    Film,
    #[default]
    None,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Auto {
    Auto,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum Choice<T> {
    Fixed(T),
    Auto(Auto),
}
impl<T> Default for Choice<T> {
    fn default() -> Self {
        Self::Auto(Auto::Auto)
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct Lobe {
    #[schemars(with = "u8")]
    pub bounces: Option<u8>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct Secondary {
    pub bounces: u8,
    pub diffuse: Lobe,
    pub glossy: Lobe,
    pub transmission: Lobe,
    pub indirect_clamp: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct Sampling {
    pub samples: Choice<u32>,
    /// Budget for automatic sampling with the preferred reconstruction.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 1, max = 4096), with = "u32")]
    pub auto_samples: Option<u32>,
    /// Automatic budget with native reconstruction when fast denoising is unavailable.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 1, max = 4096), with = "u32")]
    pub fallback_samples: Option<u32>,
    pub noise_target: Option<f32>,
    pub seed: u32,
}
impl Default for Sampling {
    fn default() -> Self {
        Self {
            samples: Choice::Fixed(1),
            auto_samples: None,
            fallback_samples: None,
            noise_target: None,
            seed: 0,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProfileFile {
    pub version: u32,
    #[serde(default)]
    pub description: String,
    /// Library name or file relative to this file. Objects merge before defaults.
    #[schemars(with = "String", extend("x-help-path"="profile.base","x-help"="library name or relative file path"))]
    pub base: Option<String>,
    /// Render defaults for delivery fields omitted by the scene and call.
    pub delivery: Option<String>,
    /// Replacement lighting layer evaluated relative to the shot camera.
    pub fragment: Option<String>,
    /// Source of primary hits. Required after base inheritance.
    pub primary: Primary,
    #[serde(default)]
    /// Surface evaluation for primary hits.
    pub shading: Shading,
    #[serde(default)]
    /// Total and per-lobe bounds on transport after primary visibility.
    pub secondary: Secondary,
    #[serde(default)]
    /// Camera sample cap, optional relative noise target and deterministic seed.
    pub sampling: Sampling,
    #[serde(default)]
    /// Scene-linear reconstruction. Auto selects fast OIDN or native fallback.
    pub reconstruct: Reconstruction,
}

impl Secondary {
    pub(crate) fn path_picks(&self, noise_target: Option<f32>) -> PathPicks {
        let secondary = self;
        let total = secondary.bounces.into();
        let limit = |lobe: &Lobe| lobe.bounces.map(u32::from).unwrap_or(total);
        PathPicks {
            subsurface: SubsurfaceMethod::RandomWalk,
            quality: PathQuality {
                bounces: PathBounces {
                    total,
                    diffuse: limit(&secondary.diffuse),
                    glossy: limit(&secondary.glossy),
                    transmission: limit(&secondary.transmission),
                    volume: total,
                    transparent: PathBounces::TRANSPARENT_CROSSING_LIMIT,
                },
                sample_clamp: SampleClamp {
                    direct: 0.,
                    indirect: secondary.indirect_clamp,
                },
                caustics: Caustics {
                    reflective: true,
                    refractive: true,
                    photon: true,
                },
                adaptive: AdaptiveSampling {
                    enabled: noise_target.is_some(),
                    noise_threshold: noise_target.unwrap_or(0.),
                },
                light_sampling_threshold: 0.01,
                specular_antialiasing: true,
                animated_seed: false,
                film_filter: PathFilmFilter {
                    method: PathFilmMethod::BlackmanHarris,
                    width: 1.5,
                },
            },
        }
    }
}

#[derive(Clone, Debug)]
pub struct Profile {
    pub name: String,
    pub blocks: ProfileFile,
    rig: Option<StudioRig>,
    delivery: DeliveryDefaults,
}
type ProfileReader<'a> = &'a dyn Fn(&Path) -> std::io::Result<std::sync::Arc<[u8]>>;

fn read_profile(path: &Path) -> std::io::Result<std::sync::Arc<[u8]>> {
    std::fs::read(path).map(std::sync::Arc::from)
}

fn library_bytes(
    root: &Path,
    kind: StdJson,
    name: &str,
    path: &Path,
    read: ProfileReader<'_>,
) -> Result<std::sync::Arc<[u8]>> {
    match read(path) {
        Ok(bytes) => Ok(bytes),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Err(kind.unknown(root, name)?),
        Err(error) => Err(error).with_context(|| format!("read {}", path.display())),
    }
}

fn library_value<T: serde::de::DeserializeOwned>(
    root: &Path,
    kind: StdJson,
    name: &str,
    read: ProfileReader<'_>,
) -> Result<T> {
    let path = kind.path(root, name)?;
    let bytes = library_bytes(root, kind, name, &path, read)?;
    serde_json::from_slice(&bytes).with_context(|| format!("parse {name} ({})", path.display()))
}

pub(super) fn overlay(base: &mut serde_json::Value, patch: serde_json::Value) {
    match (base, patch) {
        (serde_json::Value::Object(base), serde_json::Value::Object(patch)) => {
            for (key, value) in patch {
                overlay(base.entry(key).or_insert(serde_json::Value::Null), value);
            }
        }
        (base, value) => *base = value,
    }
}

fn retired_repair(path: &str) -> Option<&'static str> {
    Some(match path {
        "samples" | "settings.samples" => "use sampling.samples in profile files or --set samples",
        "seed" | "settings.seed" => "use sampling.seed in profile files or --set seed",
        "denoise" | "settings.denoise" | "sampling.denoise" => {
            "use reconstruct in profile files (auto for preferred OIDN, oidn for required denoising, sequence for cross-frame denoising, film for native raster, none for raw samples); --set denoise is CLI-only"
        }
        "raster.filtering" => "use reconstruct=auto; the installer selects spatial gathering",
        "raster.fallback_samples" => "use sampling.samples=auto",
        "raster.diffuse_gi" => "use secondary.diffuse.bounces",
        "raster.reflections" => "use secondary.glossy.bounces",
        "raster.refraction" => "use secondary.transmission.bounces",
        "raster.shadows" => "remove the field; direct lighting selects its visibility provider",
        "raster.pinhole_instant" => "use primary=raster",
        "raster.base_color_emission" => "use shading=clay for a neutral surface",
        "raster.max_direct_lights"
        | "raster.emissive_ray_lighting"
        | "raster.scalar_coverage_only" => {
            "remove the field; the installer selects lighting and coverage techniques"
        }
        "clay.albedo" => "use shading=clay for fixed grey or a material for custom albedo",
        "clay.lighting.scene" => "set fragment to null for scene lighting",
        "clay.lighting.studio" => "use fragment=std/studio",
        "path.bounces.total" | "path.bounces.volume" => "use secondary.bounces",
        "path.bounces.diffuse" => "use secondary.diffuse.bounces",
        "path.bounces.glossy" => "use secondary.glossy.bounces",
        "path.bounces.transmission" => "use secondary.transmission.bounces",
        "path.bounces.transparent" => {
            "remove the field; transparent crossings have an internal safety limit"
        }
        "path.sample_clamp.indirect" => "use secondary.indirect_clamp",
        "path.sample_clamp.direct" => "remove the field; direct lighting stays unclamped",
        "path.caustics.reflective" | "path.caustics.refractive" => "use secondary bounce limits",
        "path.caustics.photon" => "remove the field; photon estimator selection is diagnostic",
        "path.adaptive.enabled" | "path.adaptive.noise_threshold" => {
            "use sampling.noise_target (null for fixed sampling)"
        }
        "path.animated_seed" => "use sampling.seed per render",
        "path.light_sampling_threshold" | "path.specular_antialiasing" | "path.subsurface" => {
            "remove the field; the installer selects the technique"
        }
        "path.film_filter.method" | "path.film_filter.width" | "path.film_filter.radius_px" => {
            "remove the field; the camera filter uses Blackman-Harris radius 1.5"
        }
        "resolution" => "use render.resolution or --set resolution",
        "fps" => "use render.fps or --set fps",
        "camera" => "use render.camera or --set camera",
        "clay" => "use shading=clay and fragment=std/studio",
        "settings" => "use sampling and reconstruct",
        "path" | "raster" => "use primary and secondary",
        _ => return None,
    })
}

fn find_retired_repair(path: &str, field: &serde_json::Value) -> Option<(String, &'static str)> {
    if let Some(fields) = field.as_object() {
        for (key, child) in fields {
            if let Some(found) = find_retired_repair(&format!("{path}.{key}"), child) {
                return Some(found);
            }
        }
    }
    retired_repair(path).map(|repair| (path.to_owned(), repair))
}

fn reject_field(path: &str, field: &serde_json::Value) -> Result<()> {
    let (target, repair) = find_retired_repair(path, field)
        .unwrap_or_else(|| (path.to_owned(), "remove this field"));
    anyhow::bail!("unknown field {target}: {repair}");
}

fn validate_fields(value: &serde_json::Value, parent: &str) -> Result<()> {
    let allowed = match parent {
        "" => {
            "version description base delivery fragment primary shading secondary sampling reconstruct"
        }
        "secondary" => "bounces indirect_clamp diffuse glossy transmission",
        "secondary.diffuse" | "secondary.glossy" | "secondary.transmission" => "bounces",
        "sampling" => "samples auto_samples fallback_samples noise_target seed",
        _ => return Ok(()),
    };
    for (key, field) in value.as_object().with_context(|| match parent {
        "" => "profile must be an object".to_owned(),
        "secondary.diffuse" | "secondary.glossy" | "secondary.transmission" => {
            format!(r#"{parent} must be an object, e.g. {{"bounces": 4}}"#)
        }
        _ => format!("{parent} must be an object"),
    })? {
        let path = if parent.is_empty() {
            key.clone()
        } else {
            format!("{parent}.{key}")
        };
        if matches!(path.as_str(), "sampling.budget_ms" | "sampling.ray_budget") {
            anyhow::bail!("remove {path}: reserved until real-time ships");
        }
        if !allowed.split_whitespace().any(|s| s == key) {
            return reject_field(&path, field);
        }
        ensure!(
            !field.is_null()
                || matches!(
                    path.as_str(),
                    "delivery" | "fragment" | "sampling.noise_target"
                ),
            "{path} does not accept null"
        );
        validate_fields(field, &path)?;
    }
    Ok(())
}

fn profile_document(bytes: &[u8]) -> Result<Value> {
    let bytes = diagnostics::without_bom(bytes);
    let mut deserializer = serde_json::Deserializer::from_slice(bytes);
    let value = ProfileValue(&mut TokenCursor(bytes)).deserialize(&mut deserializer)?;
    deserializer.end()?;
    Ok(value)
}

// serde_json validates the grammar and decodes every value. This cursor only
// identifies token boundaries so we can request a typed map or sequence before
// deserialization. In particular, an exact number stays on the scalar path
// regardless of how serde_json presents it to a generic visitor.
struct TokenCursor<'a>(&'a [u8]);

impl TokenCursor<'_> {
    fn next(&mut self) -> Option<u8> {
        fn skipped(byte: u8) -> bool {
            matches!(byte, b' ' | b'\t' | b'\r' | b'\n' | b',' | b':')
        }

        let start = self.0.iter().position(|&byte| !skipped(byte))?;
        let (first, rest) = self.0[start..].split_first()?;
        let length = match first {
            b'{' | b'}' | b'[' | b']' => 0,
            b'"' => {
                let mut escaped = false;
                rest.iter()
                    .position(|&byte| {
                        let closing = byte == b'"' && !escaped;
                        escaped = byte == b'\\' && !escaped;
                        closing
                    })
                    .map_or(rest.len(), |index| index + 1)
            }
            _ => rest
                .iter()
                .position(|&byte| skipped(byte) || matches!(byte, b'{' | b'}' | b'[' | b']' | b'"'))
                .unwrap_or(rest.len()),
        };
        self.0 = &rest[length..];
        Some(*first)
    }
}

struct ProfileValue<'a, 'input>(&'a mut TokenCursor<'input>);

impl<'de> DeserializeSeed<'de> for ProfileValue<'_, '_> {
    type Value = Value;

    fn deserialize<D: serde::Deserializer<'de>>(self, deserializer: D) -> Result<Value, D::Error> {
        match self.0.next() {
            Some(b'{') => deserializer.deserialize_map(self),
            Some(b'[') => deserializer.deserialize_seq(self),
            _ => Value::deserialize(deserializer),
        }
    }
}

impl<'de> Visitor<'de> for ProfileValue<'_, '_> {
    type Value = Value;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("a JSON object or array")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Value, A::Error> {
        let mut fields = Map::new();
        while let Some(key) = map.next_key::<String>()? {
            self.0.next(); // Advance past the key decoded by MapAccess.
            match fields.entry(key) {
                serde_json::map::Entry::Vacant(entry) => {
                    entry.insert(map.next_value_seed(ProfileValue(self.0))?);
                }
                serde_json::map::Entry::Occupied(entry) => {
                    // Going through MapAccess lets serde_json check the colon
                    // before returning the duplicate-key error.
                    return map.next_value_seed(DuplicateField(entry.key()));
                }
            }
        }
        self.0.next(); // Advance past the closing delimiter.
        Ok(Value::Object(fields))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Value, A::Error> {
        let mut values = Vec::new();
        while let Some(value) = seq.next_element_seed(ProfileValue(self.0))? {
            values.push(value);
        }
        self.0.next(); // Advance past the closing delimiter.
        Ok(Value::Array(values))
    }
}

struct DuplicateField<'a>(&'a str);

impl<'de> DeserializeSeed<'de> for DuplicateField<'_> {
    type Value = Value;

    fn deserialize<D: serde::Deserializer<'de>>(self, _: D) -> Result<Value, D::Error> {
        Err(serde::de::Error::custom(format_args!(
            "duplicate field `{}`",
            self.0
        )))
    }
}

#[cfg(test)]
#[test]
fn profile_document_reports_json_errors_at_the_original_source_position() {
    for document in [
        br#"{
    "sampling": {"samples": 1.}
}"#
        .as_slice(),
        br#"{
    "description": "\q"
}"#,
    ] {
        let expected = serde_json::from_slice::<serde_json::Value>(document)
            .unwrap_err()
            .to_string();
        let actual = profile_document(document).unwrap_err().to_string();
        assert_eq!(actual, expected);
    }
}

#[cfg(test)]
#[test]
fn profile_document_requires_a_member_separator_before_reporting_a_duplicate() {
    let error = profile_document(br#"{"base":"std/path","base" "std/final"}"#)
        .unwrap_err()
        .to_string();
    assert!(error.contains("expected `:`"), "{error}");
}

#[cfg(test)]
#[test]
fn profile_document_checks_keys_per_object_inside_arrays() {
    let document = br#"[{"label":"[,}:"},{"label":[]},{"label":{}}]"#;
    assert_eq!(
        profile_document(document).unwrap(),
        serde_json::from_slice::<serde_json::Value>(document).unwrap()
    );

    for (document, key) in [
        (r#"[{"label":1,"\u006cabel":2}]"#, "label"),
        (
            r#"{"metadata":[{"é":{"text":"quote: \" and slash: \\"},"\u00e9":1.2300}]}"#,
            "é",
        ),
        (r#"[1.2300,{"😀":0,"\ud83d\ude00":1}]"#, "😀"),
    ] {
        let error = profile_document(document.as_bytes())
            .unwrap_err()
            .to_string();
        assert!(
            error.contains(&format!("duplicate field `{key}`")),
            "{error}"
        );
    }
}

#[cfg(test)]
#[test]
fn profile_document_rejects_invalid_structure_and_limits_nesting() {
    for document in [
        br#"{"a":1,}"#.as_slice(),
        br#"[1,]"#,
        br#"[1 2]"#,
        br#"[1}"#,
        br#"{"a":1 "b":2}"#,
        br#"{} []"#,
        b"[1,\x0c2]",
    ] {
        assert!(profile_document(document).is_err(), "{document:?}");
    }
    for depth in [127, 128] {
        let document = format!("{}0{}", "[".repeat(depth), "]".repeat(depth));
        assert_eq!(
            profile_document(document.as_bytes()).is_ok(),
            serde_json::from_str::<serde_json::Value>(&document).is_ok(),
            "depth {depth}"
        );
    }
}

#[cfg(test)]
#[test]
fn profile_document_keeps_json_objects_and_exact_numbers() {
    use serde_json::{Number, Value};

    let document = profile_document(
        b"\xef\xbb\xbf{
            \"$serde_json::private::Number\": \"2.500\",
            \"values\": [null, true, -2, 3, 1.2300, 123456789012345678901234567890]
        }",
    )
    .unwrap();
    assert_eq!(document["$serde_json::private::Number"], "2.500");
    let marker_only = profile_document(br#"{"$serde_json::private::Number":"2.500"}"#).unwrap();
    assert_eq!(marker_only["$serde_json::private::Number"], "2.500");
    assert_eq!(
        document["values"],
        Value::Array(vec![
            Value::Null,
            Value::Bool(true),
            Value::from(-2),
            Value::from(3),
            Value::Number("1.2300".parse::<Number>().unwrap()),
            Value::Number("123456789012345678901234567890".parse::<Number>().unwrap()),
        ]),
    );
}

impl Profile {
    pub fn load(spec: &str) -> Result<Self> {
        Self::load_with(spec, read_profile)
    }

    pub fn load_with(
        spec: &str,
        read: impl Fn(&Path) -> std::io::Result<std::sync::Arc<[u8]>>,
    ) -> Result<Self> {
        Self::from_source(crate::libraries::profile_name(spec), None, &read)
    }
    pub fn parse(name: &str, bytes: &[u8]) -> Result<Self> {
        Self::from_source(name, Some(bytes), &read_profile)
    }

    fn from_source(name: &str, bytes: Option<&[u8]>, read: ProfileReader<'_>) -> Result<Self> {
        let root = std_json_root()?;
        let mut seen = std::collections::HashSet::new();
        let mut chain = Vec::new();
        let mut layers = Vec::new();
        let mut current = name.to_owned();
        let mut supplied = bytes;
        loop {
            let named = supplied.is_none() && current.starts_with("std/");
            let location = if named {
                StdJson::Profile.path(&root, &current)?
            } else {
                std::path::PathBuf::from(&current)
            };
            let path = location.as_path();
            let identity = path.canonicalize().unwrap_or_else(|_| path.to_owned());
            chain.push(current.clone());
            ensure!(
                supplied.is_some() || seen.insert(identity),
                "profile base cycle: {}",
                chain.join(" -> ")
            );
            let source;
            let bytes = if let Some(bytes) = supplied.take() {
                bytes
            } else {
                source = if named {
                    library_bytes(&root, StdJson::Profile, &current, path, read)?
                } else {
                    read(path).with_context(|| {
                        let chain = chain.join(" -> ");
                        if path.is_relative()
                            && let Ok(root) = std::env::current_dir()
                        {
                            format!(
                                "read profile {chain} (relative to working directory {})",
                                root.display()
                            )
                        } else {
                            format!("read profile {chain}")
                        }
                    })?
                };
                &source
            };
            let layer = profile_document(bytes)
                .map_err(|error| anyhow::anyhow!("profile {current}: {error:#}"))?;
            if layer.get("level").is_some() || layer["base"] == "std/draft" {
                let old = serde_json::from_value::<ProfileFile>(layer.clone())
                    .err()
                    .unwrap_or_else(|| {
                        <serde_json::Error as serde::de::Error>::custom("retired profile field")
                    });
                anyhow::bail!(
                    "profile {current}: {}",
                    diagnostics::profile_error(bytes, old)
                );
            }
            validate_fields(&layer, "")?;
            ensure!(
                layer["version"]
                    .as_u64()
                    .is_some_and(|n| n <= u32::MAX.into()),
                "profile {current}: version must be a u32"
            );
            let next = layer
                .get("base")
                .map(|v| -> Result<String> {
                    let base = v
                        .as_str()
                        .context("base must be a library name or file path")?;
                    Ok(if base.starts_with("std/") {
                        base.to_owned()
                    } else {
                        path.parent()
                            .unwrap_or(Path::new(""))
                            .join(base)
                            .to_string_lossy()
                            .into_owned()
                    })
                })
                .transpose()?;
            if next.is_none() {
                ensure!(
                    layer.get("primary").is_some(),
                    "profile {current}: root file requires primary"
                );
            }
            layers.push(layer);
            match next {
                Some(base) => current = base,
                None => break,
            }
        }
        let mut merged = serde_json::Value::Null;
        for layer in layers.into_iter().rev() {
            overlay(&mut merged, layer);
        }
        let mut blocks: ProfileFile = serde_json::from_value(merged.clone()).map_err(|e| {
            anyhow::anyhow!(
                "profile {name}: {}",
                diagnostics::profile_error(&serde_json::to_vec(&merged).unwrap(), e)
            )
        })?;
        let secondary = &mut blocks.secondary;
        ensure!(
            secondary.indirect_clamp.is_finite() && secondary.indirect_clamp >= 0.,
            "secondary.indirect_clamp must be finite and nonnegative"
        );
        let raster = blocks.primary == Primary::Raster;
        let max_transmission = RasterIntegrator::MAX_TRANSMISSION_BOUNCES;
        ensure!(
            !raster || secondary.bounces <= max_transmission,
            "secondary.bounces: raster supports 0..={max_transmission}; use primary=ray for other limits"
        );
        ensure!(
            !raster || secondary.indirect_clamp == 0.,
            "secondary.indirect_clamp requires primary=ray; use 0 for raster"
        );
        for (name, lobe, raster_limit) in [
            ("diffuse", &mut secondary.diffuse, 1),
            ("glossy", &mut secondary.glossy, 1),
            ("transmission", &mut secondary.transmission, max_transmission),
        ] {
            let inherited = if raster { secondary.bounces.min(raster_limit) } else { secondary.bounces };
            let count = *lobe.bounces.get_or_insert(inherited);
            ensure!(
                !raster || count <= raster_limit,
                "secondary.{name}.bounces: raster supports 0..={raster_limit}; use primary=ray for other limits"
            );
        }
        let sampling = &blocks.sampling;
        let fixed = match sampling.samples {
            Choice::Fixed(count) => Some(count),
            Choice::Auto(_) => {
                ensure!(
                    sampling.auto_samples.is_some() && sampling.fallback_samples.is_some(),
                    "sampling.samples=auto requires sampling.auto_samples and sampling.fallback_samples"
                );
                None
            }
        };
        for (field, count) in [
            ("samples", fixed),
            ("auto_samples", sampling.auto_samples),
            ("fallback_samples", sampling.fallback_samples),
        ] {
            ensure!(
                count.is_none_or(|count| (1..=4096).contains(&count)),
                "sampling.{field} must be in 1..=4096"
            );
        }
        ensure!(
            blocks
                .sampling
                .noise_target
                .is_none_or(|n| n.is_finite() && n > 0.),
            "sampling.noise_target must be positive and finite"
        );
        let rig: Option<StudioRig> = blocks.fragment.as_deref()
            .map(|name| library_value(&root, StdJson::Fragment, name, read))
            .transpose()?;
        if let Some(rig) = rig {
            ensure!(
                [rig.key_direction, rig.fill_direction].iter().all(|dir| {
                    let length = dir.iter().map(|v| v * v).sum::<f32>();
                    length.is_finite() && length > 0.
                }),
                "fragment lighting directions must be finite and nonzero"
            );
            ensure!(
                rig.background.iter().all(|v| (0. ..=1.).contains(v))
                    && rig.contact_radius >= 0.
                    && (0. ..1.).contains(&rig.contact_strength)
                    && rig.key_weight >= 0.
                    && rig.fill_weight >= 0.
                    && rig.ambient >= 0.,
                "invalid fragment lighting weights, background or contact shadows"
            );
        }
        let delivery = blocks.delivery.as_deref()
            .map(|name| library_value(&root, StdJson::Delivery, name, read))
            .transpose()?
            .unwrap_or_default();
        Ok(Self {
            name: name.into(),
            blocks,
            rig,
            delivery,
        })
    }

    pub fn delivery_defaults(&self) -> DeliveryDefaults {
        self.delivery
    }
    pub fn resolve(
        &self,
        explicit: &serde_json::Map<String, serde_json::Value>,
    ) -> Result<Settings> {
        let blocks = &self.blocks;
        let call = RenderSettings::deserialize(serde_json::Value::Object(explicit.clone()))?;
        let raster = blocks.primary == Primary::Raster;
        let clay = blocks.shading == Shading::Clay;
        ensure!(
            !raster || blocks.sampling.noise_target.is_none(),
            "sampling.noise_target currently requires primary=ray; select fixed sampling with null"
        );
        ensure!(
            raster || !clay,
            "shading=clay currently requires primary=raster"
        );
        ensure!(
            raster || self.rig.is_none(),
            "fragment currently requires primary=raster"
        );
        let reconstruction = match explicit.get("denoise") {
            Some(v) => match DenoiseMode::deserialize(v)? {
                DenoiseMode::Enabled(true) => Reconstruction::Oidn,
                DenoiseMode::Named(DenoisePreset::Sequence) => Reconstruction::Sequence,
                DenoiseMode::Enabled(false) if raster && blocks.reconstruct != Reconstruction::None => {
                    Reconstruction::Film
                }
                DenoiseMode::Enabled(false) => Reconstruction::None,
            },
            None if !raster && blocks.reconstruct == Reconstruction::Auto => Reconstruction::Oidn,
            None => blocks.reconstruct,
        };
        let denoise = matches!(
            reconstruction,
            Reconstruction::Auto | Reconstruction::Oidn | Reconstruction::Sequence
        );
        let sequence = reconstruction == Reconstruction::Sequence;
        let sampling = &blocks.sampling;
        let profile_samples = match sampling.samples {
            Choice::Fixed(n) => n,
            Choice::Auto(_) => {
                match reconstruction {
                    Reconstruction::None => sampling.fallback_samples,
                    Reconstruction::Auto | Reconstruction::Oidn | Reconstruction::Sequence | Reconstruction::Film => sampling.auto_samples,
                }
                    .context("sampling.samples=auto requires sampling.auto_samples and sampling.fallback_samples")?
            }
        };
        let samples = call.samples.map_or(profile_samples, |n| n.get());
        let mut settings = if raster {
            let active = blocks.secondary.bounces > 0;
            Settings {
                approximate_path_looks: true,
                approximate_field_boundaries: true,
                direct_only: !active,
                center_lighting: clay,
                object_grey: clay,
                base_color_emission: clay,
                clay_albedo: 0.5,
                studio_clay: self.rig,
                max_direct_lights: self.rig.map(|_| 0),
                pinhole_instant: clay,
                filtering: RasterFiltering::WholeImageOidn,
                ..Settings::with_integrator(Integrator::Raster(RasterIntegrator {
                    fast_gi: (active && blocks.secondary.diffuse.bounces != Some(0))
                    .then_some(FastGi {
                        method: FastGiMethod::Auto,
                    }),
                    reflections: if active && blocks.secondary.glossy.bounces != Some(0) {
                        Reflections::Auto
                    } else {
                        Reflections::Environment
                    },
                    transmission_bounces: blocks.secondary.transmission.bounces.unwrap_or(blocks.secondary.bounces).min(blocks.secondary.bounces),
                    // A thin sheet can transmit the visible receiver without a secondary bounce.
                    refraction: if !clay || (active && blocks.secondary.transmission.bounces != Some(0)) {
                        Refraction::Screen
                    } else {
                        Refraction::Environment
                    },
                    shadow_method: ShadowMethod::Auto,
                    probes: None,
                    subsurface_method: None,
                    denoiser: denoise.then_some(Denoiser { sequence }),
                }))
            }
        } else {
            let picks = blocks.secondary.path_picks(blocks.sampling.noise_target);
            Settings::with_integrator(Integrator::Path(PathIntegrator {
                quality: picks.quality,
                subsurface_method: picks.subsurface.transport(),
                denoiser: denoise.then_some(Denoiser { sequence }),
            }))
        };
        settings.samples = samples;
        settings.seed = if explicit.contains_key("seed") {
            call.seed
        } else {
            blocks.sampling.seed
        };
        settings.explicit_denoise = match reconstruction {
            Reconstruction::Auto => None,
            _ => Some(denoise),
        };
        settings.fallback = (reconstruction == Reconstruction::Auto).then(|| DenoiseFallback {
            samples: sampling.fallback_samples.unwrap_or(profile_samples),
            keep_samples: matches!(blocks.sampling.samples, Choice::Fixed(_))
                || explicit.contains_key("samples"),
        });
        settings.reconstruct = reconstruction == Reconstruction::Film;
        Ok(settings)
    }
}

impl Settings {
    /// Select ray visibility while retaining the request's secondary and sampling budget.
    pub fn use_primary_rays(&mut self, secondary: &Secondary) {
        let picks = secondary.path_picks(None);
        self.integrator = Integrator::Path(PathIntegrator {
            quality: picks.quality,
            subsurface_method: picks.subsurface.transport(),
            denoiser: self.integrator.denoiser().cloned(),
        });
    }
}

#[cfg(any(test, feature = "test-support"))]
impl Settings {
    pub fn for_test_profile(name: &str, intent: RenderSettings) -> Self {
        let profile = Profile::load(name).unwrap();
        let values = serde_json::to_value(intent).unwrap();
        profile.resolve(values.as_object().unwrap()).unwrap()
    }
}
