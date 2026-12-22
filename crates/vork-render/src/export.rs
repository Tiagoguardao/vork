//! Offline glTF snapshots and native clips use the renderer's loader;
//! stages requiring a GPU publication are refused before any asset is published.
use crate::*;
mod character;
mod snapshot;
use vork_limits::{MAX_EXPORT_ANIMATION_SAMPLES, MAX_EXPORT_NODE_SAMPLES, MAX_GLB_BYTES};
use serde_json::{Value, json};
use std::collections::{btree_map::Entry, BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use vork_scene::v2::{self, Input};

/// One evaluated snapshot or inclusive frame-range clip. Loss permission names a diagnostic code.
#[derive(Default)]
pub struct Export {
    pub scene: PathBuf,
    pub out: PathBuf,
    pub root: Option<String>,
    pub at: Option<vork_time::Clock>,
    pub frame_start: Option<u32>,
    pub frame_end: Option<u32>,
    pub allow_losses: Vec<String>,
    /// Executable provenance supplied by the CLI; crate version for internal callers.
    pub vork_version: String,
}
const ACCESSOR_VIEWS: [&str; 3] = ["/bufferView", "/sparse/indices/bufferView", "/sparse/values/bufferView"];

// gltf-json 1.4 serializes an absent TextureTransform::tex_coord as null.
// Only its typed texture infos need correction. Other extension data and extras
// are already carried as JSON and must pass through verbatim.
fn source_document(doc: &gltf::Document) -> Result<Value> {
    let mut json = serde_json::to_value(doc.as_json())?;
    for material in json.get_mut("materials").and_then(Value::as_array_mut).into_iter().flatten() {
        for pointer in [
            "/pbrMetallicRoughness/baseColorTexture",
            "/pbrMetallicRoughness/metallicRoughnessTexture",
            "/emissiveTexture",
            "/extensions/KHR_materials_transmission/transmissionTexture",
            "/extensions/KHR_materials_volume/thicknessTexture",
        ] {
            if let Some(transform) = material.pointer_mut(pointer)
                .and_then(|info| info.pointer_mut("/extensions/KHR_texture_transform"))
                .and_then(Value::as_object_mut)
                && transform.get("texCoord") == Some(&Value::Null)
            {
                transform.remove("texCoord");
            }
        }
    }
    Ok(json)
}

struct ExportTime {
    first: vork_time::Request,
    seconds: f32,
    frames: Option<(u32, u32)>,
}

#[derive(Default)]
struct Writer {
    input_hash: blake3::Hasher,
    vertex_count: u64,
    triangle_count: u64,
    bin: Binary,
    views: Vec<Value>,
    accessors: Vec<Value>,
    meshes: Vec<Value>,
    materials: Vec<Value>,
    images: Vec<Value>,
    textures: Vec<Value>,
    samplers: Vec<Value>,
    cameras: Vec<Value>,
    lights: Vec<Value>,
    required_extensions: BTreeSet<String>,
    optional_extensions: BTreeSet<String>,
    issues: Vec<Value>,
    node_issues: BTreeSet<(&'static str, usize)>,
    dispositions: Vec<Value>,
}
#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct MeshBinding<'a> {
    geometry: &'a str,
    materials: Vec<usize>,
    joint_count: Option<usize>,
}

/// References into this export's binary buffer, before a node binds its materials.
struct EncodedGeometry {
    attributes: Value,
    ranges: Vec<EncodedRange>,
    vertex_count: u64,
    triangle_count: u64,
}

struct EncodedRange {
    material_slot: usize,
    index_accessor: usize,
}

/// glTF needs the BIN length before its header can be written. Spool the
/// payload while building accessors, then copy it into the published asset.
#[derive(Default)]
struct Binary {
    file: Option<BufWriter<File>>,
    len: usize,
}

impl Binary {
    fn append(
        &mut self,
        len: usize,
        write: impl FnOnce(&mut BufWriter<File>) -> Result<()>,
    ) -> Result<usize> {
        if self.file.is_none() {
            self.file = Some(BufWriter::with_capacity(64 * 1024, tempfile::tempfile()?));
        }
        let file = self.file.as_mut().unwrap();
        let offset = self.len.next_multiple_of(4);
        file.write_all(&[0; 3][..offset - self.len])?;
        write(file)?;
        self.len = offset + len;
        Ok(offset)
    }

    /// Used once encoding is complete. Readers may visit ranges out of order.
    fn copy_range(&mut self, offset: usize, len: usize, out: &mut impl Write) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let file = self.file.as_mut().context("missing export buffer")?;
        file.flush()?;
        let file = file.get_mut();
        file.seek(SeekFrom::Start(offset as u64))?;
        let copied = io::copy(&mut file.take(len as u64), out)?;
        ensure!(copied == len as u64, "export buffer is truncated");
        Ok(())
    }

    fn hash_range(&mut self, offset: usize, len: usize) -> Result<blake3::Hash> {
        let mut hasher = blake3::Hasher::new();
        self.copy_range(offset, len, &mut hasher)?;
        Ok(hasher.finalize())
    }
}

// Every mesh attribute is encoded as tightly packed f32 values.
fn mesh_attributes(
    source: &v2::Geometry,
    uv_sets: u8,
    write_normals: bool,
) -> impl Iterator<Item = (&'static str, usize, &'static str)> {
    [
        ("POSITION", 3, "VEC3"),
        ("NORMAL", 3, "VEC3"),
        ("TANGENT", 4, "VEC4"),
        ("TEXCOORD_0", 2, "VEC2"),
        ("TEXCOORD_1", 2, "VEC2"),
    ]
    .into_iter()
    .filter(move |&(name, _, _)| match name {
        // glTF readers generate flat face normals when NORMAL is absent.
        "NORMAL" => write_normals,
        "TANGENT" => source.attributes.contains_key("TANGENT"),
        "TEXCOORD_0" => uv_sets & 1 != 0,
        "TEXCOORD_1" => uv_sets & 2 != 0,
        _ => true,
    })
}

impl Writer {
    fn hash_scene_buffers(&mut self, buffers: &buffers::SceneBuffers) {
        for (name, data) in &buffers.data {
            self.input_hash.update(name.as_bytes());
            for word in data.words.iter() {
                self.input_hash.update(&word.to_le_bytes());
            }
        }
    }

    fn curve_mesh_end(&self, source: &v2::Geometry, vertices: u64, indices: u64) -> u64 {
        let components: usize = mesh_attributes(source, crate::curves::EXPORT_UV_SETS, true)
            .map(|(_, width, _)| width)
            .sum();
        self.bin.len.next_multiple_of(4) as u64
            + vertices * (components * size_of::<f32>()) as u64
            + indices * size_of::<u32>() as u64
    }

    fn issue(
        &mut self,
        code: &str,
        source: &str,
        requested: &str,
        delivered: &str,
        fix: &str,
        refused: bool,
    ) {
        self.issues.push(json!({"code":code,"source":source,"stage":"export","severity":if refused {"error"} else {"warning"},"requested":requested,"dropped":delivered,"remediation":fix}));
    }
    fn write_view(
        &mut self,
        len: usize,
        target: Option<u32>,
        write: impl FnOnce(&mut BufWriter<File>) -> Result<()>,
    ) -> Result<usize> {
        let offset = self.bin.append(len, write)?;
        let id = self.views.len();
        let mut view = json!({"buffer":0,"byteOffset":offset,"byteLength":len});
        if let Some(target) = target {
            view["target"] = target.into();
        }
        self.views.push(view);
        Ok(id)
    }
    fn view(&mut self, bytes: &[u8], target: Option<u32>) -> Result<usize> {
        self.write_view(bytes.len(), target, |file| Ok(file.write_all(bytes)?))
    }
    fn floats(&mut self, data: &[Vec<f32>], kind: &str, bounds: bool) -> Result<usize> {
        let width = data.first().map_or(0, Vec::len);
        self.float_rows(data.iter().map(Vec::as_slice), width, kind, bounds)
    }
    fn float_rows<'a>(
        &mut self,
        rows: impl ExactSizeIterator<Item = &'a [f32]>,
        width: usize,
        kind: &str,
        bounds: bool,
    ) -> Result<usize> {
        ensure!(rows.len() != 0 && width != 0, "export attribute is empty");
        let scalars = rows.len().checked_mul(width).context("export attribute element count overflow")?;
        let len = scalars.checked_mul(size_of::<f32>()).context("export attribute byte length overflow")?;
        // A frame's morph weights are one row of consecutive SCALAR elements.
        let (count, components) = if kind == "SCALAR" { (scalars, 1) } else { (rows.len(), width) };
        let mut min = vec![f32::INFINITY; components];
        let mut max = vec![f32::NEG_INFINITY; components];
        let view = self.write_view(len, Some(34962), |file| {
            for row in rows {
                ensure!(row.len() == width, "invalid export attribute width");
                for (i, &value) in row.iter().enumerate() {
                    ensure!(value.is_finite(), "export attribute is nonfinite");
                    if bounds {
                        let component = if components == 1 { 0 } else { i };
                        min[component] = min[component].min(value);
                        max[component] = max[component].max(value);
                    }
                    file.write_all(&value.to_le_bytes())?;
                }
            }
            Ok(())
        })?;
        let id = self.accessors.len();
        let mut a = json!({"bufferView":view,"componentType":5126,"count":count,"type":kind});
        if bounds {
            a["min"] = json!(min);
            a["max"] = json!(max);
        }
        self.accessors.push(a);
        Ok(id)
    }
    fn indices(&mut self, data: &[u32]) -> Result<usize> {
        let view = self.write_view(size_of_val(data), Some(34963), |file| {
            for index in data {
                file.write_all(&index.to_le_bytes())?;
            }
            Ok(())
        })?;
        let id = self.accessors.len();
        self.accessors.push(
            json!({"bufferView":view,"componentType":5125,"count":data.len(),"type":"SCALAR"}),
        );
        Ok(id)
    }
    fn encode_geometry(
        &mut self,
        source: &v2::Geometry,
        geometry: &geometry::Geometry,
        write_normals: bool,
    ) -> Result<EncodedGeometry> {
        let vertices = &geometry.vertices;
        ensure!(
            !vertices.is_empty() && !geometry.indices.is_empty(),
            "cannot export an empty mesh"
        );
        ensure!(
            geometry
                .indices
                .iter()
                .all(|&i| (i as usize) < vertices.len()),
            "export index outside vertex range"
        );
        let mut attributes = json!({});
        for (name, width, kind) in mesh_attributes(source, geometry.uv_sets, write_normals) {
            let rows = vertices.iter().map(|v| match name {
                "POSITION" => v.POSITION.as_slice(),
                "NORMAL" => v.NORMAL.as_slice(),
                "TANGENT" => v.TANGENT.as_slice(),
                "TEXCOORD_0" => v.TEXCOORD_0.as_slice(),
                _ => v.TEXCOORD_1.as_slice(),
            });
            attributes[name] = self.float_rows(rows, width, kind, name == "POSITION")?.into();
        }
        if vertices.iter().any(|v| v.COLOR_0 != [1.; 4]) {
            attributes["_VORK_COLOR_0"] = self
                .float_rows(
                    vertices.iter().map(|v| v.COLOR_0.as_slice()),
                    4,
                    "VEC4",
                    false,
                )?
                .into();
            self.dispositions.push(json!({"kind":"attribute","source":"COLOR_0","disposition":"preserved","meaning":"retained as _VORK_COLOR_0; native OpenPBR has no implicit vertex-color multiplication"}));
        }
        let valid_normals = if write_normals {
            vertices.iter().all(|v| (Vec3::from_array(v.NORMAL).length_squared() - 1.).abs() < 1e-4)
        } else {
            geometry.indices.as_chunks::<3>().0.iter().all(|face| {
                let [a, b, c] = face.map(|i| Vec3::from_array(vertices[i as usize].POSITION));
                let normal = (b - a).cross(c - a).normalize_or_zero();
                (normal.length_squared() - 1.).abs() < 1e-4
            })
        };
        ensure!(
            valid_normals,
            "mesh contains degenerate normals; remove zero-area triangles and supply unit normals"
        );
        if source.attributes.contains_key("TANGENT") {
            ensure!(
                vertices
                    .iter()
                    .all(|v| (Vec3::new(v.TANGENT[0], v.TANGENT[1], v.TANGENT[2])
                        .length_squared()
                        - 1.)
                        .abs()
                        < 1e-4
                        && v.TANGENT[3].abs() == 1.
                        && Vec3::new(v.TANGENT[0], v.TANGENT[1], v.TANGENT[2])
                            .dot(Vec3::from_array(v.NORMAL))
                            .abs()
                            < 1e-4),
                "mesh tangents must be unit XYZ orthogonal to NORMAL with handedness +1 or -1"
            );
        }
        let mut ranges = Vec::new();
        for (range, material_slot) in buffers::groups(source, geometry.indices.len())? {
            if !range.is_empty() {
                ranges.push(EncodedRange {
                    material_slot,
                    index_accessor: self.indices(&geometry.indices[range])?,
                });
            }
        }
        Ok(EncodedGeometry {
            attributes,
            ranges,
            vertex_count: vertices.len() as u64,
            triangle_count: (geometry.indices.len() / 3) as u64,
        })
    }

    fn bind_mesh(&mut self, geometry: &EncodedGeometry, slots: &[usize], use_default: bool) -> Result<usize> {
        let mut primitives = Vec::with_capacity(geometry.ranges.len());
        for range in &geometry.ranges {
            let material = slots
                .get(if use_default { 0 } else { range.material_slot })
                .context("geometry material range references a missing material slot")?;
            primitives.push(json!({
                "attributes": geometry.attributes,
                "indices": range.index_accessor,
                "material": material,
                "mode": 4,
            }));
        }
        // The report counts vertices and triangles per glTF mesh definition.
        self.vertex_count += geometry.vertex_count;
        self.triangle_count += geometry.triangle_count;
        let id = self.meshes.len();
        self.meshes.push(json!({"primitives":primitives}));
        Ok(id)
    }
    fn texture(&mut self, scene: &Scene, base: &Path, name: &str, srgb: bool) -> Result<usize> {
        let image = &scene.images[name];
        ensure!(
            image.render.is_none() && image.time.is_none(),
            "image {name}: export requires a still image file; replace rendered/animated input with a still PNG"
        );
        ensure!(
            image.is_srgb() == srgb,
            "image {name}: color space does not match the glTF channel; supply {} data",
            if srgb { "sRGB" } else { "Non-Color" }
        );
        let path = base.join(image.file.as_ref().context("image has no file")?);
        ensure!(
            !path.to_string_lossy().contains('%'),
            "image {name}: freeze the sequence to one PNG before exporting"
        );
        let bytes = std::fs::read(&path)
            .with_context(|| format!("read export image {}", path.display()))?;
        self.input_hash.update(name.as_bytes());
        self.input_hash.update(&bytes);
        // Precision is the file's own; colour conversion works in float and is judged by its range instead.
        let (image_data, stored) = crate::texture_source::decode_color_stored(&path,&bytes,u32::MAX,image.color_space,crate::texture_source::upload(srgb))
            .map_err(|error| crate::texture_source::for_image(error, name))?;
        ensure!(
            stored.bits_per_pixel() / u16::from(stored.channel_count())
                <= 8,
            "image {name}: higher precision textures are not admitted; explicitly prepare an 8-bit PNG"
        );
        // Reject HDR rather than silently clamp it to a PNG.
        ensure!(
            !matches!(stored, image::ColorType::Rgb32F | image::ColorType::Rgba32F),
            "image {name}: HDR texture requires factor extraction; supply a bounded PNG and an emission factor"
        );
        ensure!(
            !matches!(image_data, image::DynamicImage::ImageRgb32F(_) | image::DynamicImage::ImageRgba32F(_))
                || image_data.to_rgb32f().pixels().all(|pixel| pixel.0.iter().all(|value| (-0.5 / 255. ..=1. + 0.5 / 255.).contains(value))),
            "image {name}: its colours fall outside the exported 8-bit range after colour conversion; convert it to sRGB before exporting"
        );
        let mut encoded = std::io::Cursor::new(Vec::new());
        image::DynamicImage::ImageRgb8(image_data.to_rgb8())
            .write_to(&mut encoded, image::ImageFormat::Png)?;
        let view = self.view(encoded.get_ref(), None)?;
        let image_id = self.images.len();
        self.images
            .push(json!({"name":name,"bufferView":view,"mimeType":"image/png"}));
        let (s, t, min, mag) = image.sampler().gltf_codes();
        let sampler = self.samplers.len();
        self.samplers
            .push(json!({"wrapS":s,"wrapT":t,"minFilter":min,"magFilter":mag}));
        let id = self.textures.len();
        self.textures
            .push(json!({"source":image_id,"sampler":sampler}));
        Ok(id)
    }
    fn metallic_roughness_texture(
        &mut self,
        scene: &Scene,
        base: &Path,
        material: &v2::Material,
    ) -> Result<Option<usize>> {
        let mut inputs = Vec::new();
        for (key, channel) in [("specular_roughness", 1usize), ("base_metalness", 2usize)] {
            let Some(Input::Texture(binding)) = material.inputs.get(key) else {
                continue;
            };
            let definition = &scene.images[&binding.image];
            ensure!(
                definition.render.is_none() && definition.time.is_none() && !definition.is_srgb(),
                "image {}: metallic/roughness needs a still Non-Color image",
                binding.image
            );
            let file = definition
                .file
                .as_ref()
                .context("metallic/roughness image has no file")?;
            ensure!(
                !file.contains('%'),
                "image {}: freeze the sequence to a still PNG",
                binding.image
            );
            let bytes = std::fs::read(base.join(file))?;
            self.input_hash.update(&bytes);
            // Precision is the file's own; colour conversion works in float.
            let (image, stored) = crate::texture_source::decode_color_stored(&base.join(file),&bytes,u32::MAX,definition.color_space,crate::texture_source::upload(false))
                .map_err(|error| crate::texture_source::for_image(error, &binding.image))?;
            ensure!(
                stored.bits_per_pixel() / u16::from(stored.channel_count()) <= 8,
                "image {}: prepare an 8-bit Non-Color PNG before packing",
                binding.image
            );
            let source_channel = match binding.channel {
                None | Some(v2::Channel::R) => 0,
                Some(v2::Channel::G) => 1,
                Some(v2::Channel::B) => 2,
                Some(v2::Channel::A) => 3,
                Some(v2::Channel::Rgb) => bail!("material {key}: a scalar channel is required"),
            };
            inputs.push((image.to_rgba8(), source_channel, channel, definition.sampler()));
        }
        let Some((first, _, _, sampler)) = inputs.first() else {
            return Ok(None);
        };
        let sampler = *sampler;
        let dimensions = first.dimensions();
        ensure!(
            inputs
                .iter()
                .all(|(image, _, _, s)| image.dimensions() == dimensions && *s == sampler),
            "metallic/roughness textures require matching dimensions and samplers; repack them consistently before exporting"
        );
        let mut packed =
            image::RgbImage::from_pixel(dimensions.0, dimensions.1, image::Rgb([255, 255, 255]));
        for (source, source_channel, channel, _) in inputs {
            for (target, pixel) in packed.pixels_mut().zip(source.pixels()) {
                target[channel] = pixel[source_channel];
            }
        }
        let mut encoded = std::io::Cursor::new(Vec::new());
        image::DynamicImage::ImageRgb8(packed).write_to(&mut encoded, image::ImageFormat::Png)?;
        let view = self.view(encoded.get_ref(), None)?;
        let image = self.images.len();
        self.images
            .push(json!({"bufferView":view,"mimeType":"image/png"}));
        let (s, t, min, mag) = sampler.gltf_codes();
        let sid = self.samplers.len();
        self.samplers
            .push(json!({"wrapS":s,"wrapT":t,"minFilter":min,"magFilter":mag}));
        let id = self.textures.len();
        self.textures.push(json!({"source":image,"sampler":sid}));
        Ok(Some(id))
    }
    fn material(&mut self, scene: &Scene, base: &Path, name: Option<&str>) -> Result<usize> {
        let default: v2::Material = serde_json::from_value(json!({}))?;
        let material = name.map_or(&default, |n| &scene.materials[n]);
        let address = name.unwrap_or("<default>");
        if material.implementation() != vork_scene::v2::MaterialImplementation::OpenPbr {
            self.issue(
                "material_program",
                address,
                "compiled surface closure",
                "refused; no qualified UV closure baker",
                "replace with std/openpbr numeric inputs or bake PBR maps in the authoring tool",
                true,
            );
            return Ok(0);
        }
        let supported = [
            "base_color",
            "base_metalness",
            "specular_roughness",
            "emission_color",
            "emission_luminance",
            "geometry_opacity",
            "geometry_normal",
            "coat_weight",
            "coat_roughness",
            "coat_ior",
        ];
        for (key, value) in &material.inputs {
            if let Input::Texture(binding) = value {
                ensure!(binding.attribute.is_none(), "material {address}.{key}: bake the image and attribute product before GLB export");
                if matches!(key.as_str(), "base_color" | "emission_color") {
                    ensure!(matches!(binding.channel, None | Some(v2::Channel::Rgb)),
                        "material {address}.{key}: bake the selected image channel into RGB before GLB export");
                }
            }
            if supported.contains(&key.as_str()) {
                continue;
            }
            let equal = v2::OpenPbrParam::find(key).is_some_and(|p| match value {
                Input::Number(v) => p.default == [*v],
                Input::Vector(v) => p.default == v.as_slice(),
                Input::Bool(v) => p.default == [if *v { 1. } else { 0. }],
                _ => false,
            });
            if !equal {
                self.issue(
                    "material_parameter",
                    &format!("{address}.inputs.{key}"),
                    "OpenPBR parameter",
                    "refused; no qualified glTF conversion",
                    "remove this input or supply directly representable PBR parameters",
                    true,
                );
            }
        }
        if material.opacity == Some(v2::Opacity::Transmittance) {
            self.issue(
                "material_transmittance",
                address,
                "physical transmittance",
                "refused; glTF alpha is coverage",
                "use an opaque material or coverage opacity",
                true,
            );
        }
        let scalar = |key: &str| -> Result<f32> {
            match material.inputs.get(key) {
                Some(Input::Number(v)) => {
                    ensure!(
                        v2::OpenPbrParam::find(key).is_some_and(|p| p.allows(*v)),
                        "material {address}.{key}: sampled value is outside the parameter range; adjust animation keys/tangents or the numeric input"
                    );
                    Ok(*v)
                }
                Some(Input::Texture(binding))
                    if matches!(key, "base_metalness" | "specular_roughness") =>
                {
                    match binding.factor {
                        Some(v2::Factor::Number(x)) => Ok(x),
                        None => Ok(1.),
                        _ => bail!("material {address}.{key}: expected a scalar factor"),
                    }
                }
                None => Ok(v2::OpenPbrParam::find(key)
                    .context("unknown OpenPBR input")?
                    .default[0]),
                _ => bail!(
                    "material {address}.{key}: requires a numeric factor; supply numeric coverage/coat/emission values"
                ),
            }
        };
        let mut out = json!({"name":address,"doubleSided":material.double_sided,"pbrMetallicRoughness":{"metallicFactor":scalar("base_metalness")?,"roughnessFactor":scalar("specular_roughness")?}});
        if let Some(texture) = self.metallic_roughness_texture(scene, base, material)? {
            out["pbrMetallicRoughness"]["metallicRoughnessTexture"] = json!({"index":texture});
        }
        for (key, factor, texture) in [
            ("base_color", "baseColorFactor", "baseColorTexture"),
            ("emission_color", "emissiveFactor", "emissiveTexture"),
        ] {
            let input = material.inputs.get(key);
            let mut color = match input {
                Some(Input::Vector(v)) => v.clone(),
                None => v2::OpenPbrParam::find(key).unwrap().default.to_vec(),
                Some(Input::Texture(binding)) => match &binding.factor {
                    Some(v2::Factor::Vector(rgb)) => rgb.clone(),
                    None => vec![1.; 3],
                    _ => bail!("material {address}.{key}: expected an RGB factor"),
                },
                _ => bail!("material {address}.{key}: requires RGB or a still image"),
            };
            ensure!(
                color
                    .iter()
                    .all(|v| v.is_finite() && *v >= 0. && (key != "base_color" || *v <= 1.)),
                "material {address}.{key}: sampled color is outside glTF's range; adjust animation keys/tangents or prepare bounded color data"
            );
            let tex = if let Some(Input::Texture(binding)) = input {
                Some(self.texture(scene, base, &binding.image, true)?)
            } else {
                None
            };
            if key == "base_color" {
                color.push(scalar("geometry_opacity")?);
                out["pbrMetallicRoughness"][factor] = json!(color);
                if let Some(id) = tex {
                    out["pbrMetallicRoughness"][texture] = json!({"index":id});
                }
            } else {
                // Match the renderer's admitted glTF/OpenPBR emission convention.
                let scale = scalar("emission_luminance")?;
                for v in &mut color {
                    *v *= scale;
                }
                ensure!(
                    color.iter().all(|v| v.is_finite()),
                    "material {address}: emission exceeds finite delivery range; lower emission_luminance or emission_color"
                );
                let strength = color.iter().copied().fold(1., f32::max);
                out[factor] = json!(color.iter().map(|v| v / strength).collect::<Vec<_>>());
                if strength > 1. {
                    self.optional_extensions
                        .insert("KHR_materials_emissive_strength".into());
                    out["extensions"] =
                        json!({"KHR_materials_emissive_strength":{"emissiveStrength":strength}});
                }
                if let Some(id) = tex {
                    out[texture] = json!({"index":id});
                }
            }
        }
        if let Some(normal) = material.inputs.get("geometry_normal") {
            if let Input::Texture(binding) = normal {
                let texture = self.texture(scene, base, &binding.image, false)?;
                out["normalTexture"] = json!({"index":texture});
            } else {
                self.issue(
                    "material_normal",
                    address,
                    "authored normal input",
                    "refused; only tangent-space normal images admitted",
                    "supply a Non-Color normal PNG and authored mesh tangents",
                    true,
                );
            }
        }
        if scalar("coat_weight")? > 0. {
            if scalar("coat_ior")? != 1.5 {
                self.issue(
                    "clearcoat_ior",
                    address,
                    "OpenPBR coat IOR",
                    "glTF clearcoat uses fixed IOR 1.5",
                    "set coat_ior to 1.5 or acknowledge clearcoat_ior",
                    false,
                );
            }
            self.optional_extensions.insert("KHR_materials_clearcoat".into());
            out["extensions"]["KHR_materials_clearcoat"] = json!({"clearcoatFactor":scalar("coat_weight")?,"clearcoatRoughnessFactor":scalar("coat_roughness")?});
        }
        out["alphaMode"] = json!(if scalar("geometry_opacity")? < 1. {
            "BLEND"
        } else {
            "OPAQUE"
        });
        self.dispositions.push(json!({"source":address,"kind":"material","disposition":"approximated","meaning":"OpenPBR factors mapped to glTF metallic/roughness; BRDF highlights may differ"}));
        let id = self.materials.len();
        self.materials.push(out);
        Ok(id)
    }
}

#[derive(Debug)]
struct Refused;
impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("asset export refused")
    }
}
impl std::error::Error for Refused {}

impl Export {
    pub fn run(&self) -> Result<Value> {
        if !matches!(
            self.out.extension().and_then(|e| e.to_str()),
            Some("glb" | "gltf")
        ) {
            return Err(anyhow::anyhow!("export --out requires .glb or .gltf")
                .context(failure::FailureKind::Usage));
        }
        // Until admission has checked every destination against the files the scene
        // reads, a failure is returned to the caller and nothing is written: the report
        // path may be the scene itself (`shot.export.json` for `--out shot.glb`).
        let (w, scene) = self.admit().map_err(failure::scene)?;
        let result = self.write(w, scene);
        if let Err(error) = &result {
            if error.downcast_ref::<Refused>().is_none() {
                let report = json!({"version":1,"status":"failed","source":self.scene,"selection":{"root":self.root},"issues":[{"code":"export_input","source":self.scene,"stage":"export","severity":"error","requested":"evaluated asset","dropped":"refused; no new asset published","remediation":format!("{error:#}"),"acknowledged":false}]});
                // Preserve the original failure category if its destination is unwritable.
                let _ = publish(
                    &self.out.with_extension("export.json"),
                    &serde_json::to_vec_pretty(&report)?,
                );
            }
        }
        // Export reads and converts the document on the CPU: no device is opened.
        result.map_err(failure::scene)
    }

    /// Read the scene and check that neither the asset nor its report replaces a file
    /// it reads. The document itself is protected before it is parsed, so a scene
    /// that fails to parse or expand cannot be overwritten either. Returns the scene
    /// with a writer holding the document's identity.
    fn admit(&self) -> Result<(Writer, Scene)> {
        use crate::output_run::Inputs;
        let destinations = [self.out.clone(), self.out.with_extension("export.json")];
        Inputs::of([(self.scene.clone(), vork_scene::v2::ResourceRead::File)])?.refuse(&destinations)?;
        let bytes = std::fs::read(&self.scene)?;
        let mut document = v2::diagnostics::read_document(&bytes)?;
        let mut w = Writer::default();
        serde_json::value_to_writer(&mut w.input_hash, &document)?;
        let base = self.scene.parent().unwrap_or(Path::new("."));
        let expansion_files = expand_geometry(&mut document, base, GeometryExpansion::Complete, None)?.files;
        let mut scene = Scene::from_json_for_export(
            &serde_json::to_vec(&document)?,
            &bytes,
            Some(&self.scene),
        )?;
        scene.expansion_files = expansion_files;
        let dependencies = crate::import::scene_dependencies(&scene, base)?;
        Inputs::of_scene(&scene, &self.scene, dependencies.iter().map(PathBuf::as_path), &Default::default())?
            .refuse(&destinations)?;
        Ok((w, scene))
    }

    /// Export the admitted `scene` with `w`, its admission's writer.
    fn write(&self, mut w: Writer, mut scene: Scene) -> Result<Value> {
        let base = self.scene.parent().unwrap_or(Path::new("."));
        let extension = self.out.extension().and_then(|e| e.to_str()).unwrap_or("");
        let animated = self.frame_start.is_some() || self.frame_end.is_some();
        ensure!(
            !animated || self.at.is_none(),
            "--at conflicts with animation frame ranges"
        );
        let start = self.frame_start.unwrap_or(0);
        let end = if !animated {
            0
        } else if let Some(end) = self.frame_end {
            end
        } else {
            let count = scene.render.duration.exact()
                * vork_time::exact::decimal(&scene.render.fps.to_string())?;
            let count: u32 = count
                .ceil()
                .to_integer()
                .try_into()
                .context("animation frame count exceeds u32; supply --frame-end")?;
            count
                .checked_sub(1)
                .context("animation requires a positive scene duration")?
        };
        ensure!(
            !animated || end >= start,
            "--frame-end must be at least --frame-start"
        );
        ensure!(
            !animated || end - start < MAX_EXPORT_ANIMATION_SAMPLES,
            "animation exceeds {MAX_EXPORT_ANIMATION_SAMPLES} samples; export a shorter range"
        );
        let first = if animated {
            vork_time::Request::Frame(start, scene.render.fps)
        } else {
            (&self.at.clone().unwrap_or_else(|| vork_time::Clock::from(0.0))).into()
        };
        let timing = ExportTime {
            seconds: first.numeric()?,
            first,
            frames: animated.then_some((start, end)),
        };
        let request = &timing.first;
        let time = timing.seconds;
        if self.root.is_none() && scene.propagation.is_some() {
            w.issue(
                "propagation",
                "scene.propagation",
                "curved transport",
                "omitted",
                "remove propagation for asset export",
                false,
            );
        }
        if self.root.is_none() && !scene.compositor().is_empty() {
            w.issue(
                "compositor",
                "composition.compositor",
                "image compositing",
                "omitted",
                "export without the compositor or acknowledge compositor",
                false,
            );
        }
        let mut nodes = Vec::<EvalNode>::new();
        fn flatten(input: &[Node], parent: Option<usize>, out: &mut Vec<EvalNode>) {
            for n in input {
                let id = out.len();
                let world = parent.map_or(Mat4::IDENTITY, |p| out[p].world) * n.transform.matrix();
                out.push(EvalNode {
                    node: n.without_children(),
                    parent,
                    world,
                    dynamic: true,
                    camera: None,
                    embedded: None,
                });
                flatten(&n.children, Some(id), out);
            }
        }
        flatten(&scene.nodes, None, &mut nodes);
        let root = self
            .root
            .as_ref()
            .map(|name| {
                nodes
                    .iter()
                    .position(|n| &n.node.name == name)
                    .with_context(|| format!("export root {name:?}: use an existing node name"))
            })
            .transpose()?;
        let mut selected = selected_subtree(&nodes, root);
        let payload: BTreeSet<_> = selected.iter().copied().collect();
        if let Some(root) = root
            && let Some((frame, _, _)) = buffers::subtree_placement(&nodes, root)
        {
            // Keep the placement frame and the path from it to the selection.
            // The other children of these ancestors lie outside the selection.
            selected.extend(std::iter::successors(nodes[root].parent, |&i| {
                (i != frame).then(|| nodes[i].parent).flatten()
            }));
            selected.sort_unstable();
        }
        let mut placement_frames = selected.iter().copied().filter(|&i| {
            matches!(nodes[i].node.kind, NodeKind::Node { instances: Some(_) })
        }).collect::<Vec<_>>();
        ensure!(placement_frames.is_empty() || !animated,
            "export instanced subtrees at a still time; glTF animation export for placements is not built yet");
        if self.root.is_none()
            && !nodes.iter().any(|n| {
                matches!(
                    n.node.kind,
                    NodeKind::Light {
                        shape: vork_scene::LightShape::Environment,
                        ..
                    }
                )
            })
        {
            w.issue(
                "environment_lighting",
                "scene",
                "default environment illumination",
                "omitted; glTF has no environment light",
                "add environment lighting in the consumer or acknowledge environment_lighting",
                false,
            );
        }
        let simulated_visuals = crate::admit_solvers(&scene, base)?.simulated_visuals;
        if let Some(index) = root
            && !simulated_visuals.contains_key(&nodes[index].node.name)
            && matches!(nodes[index].node.kind, NodeKind::Asset { .. })
            && (!nodes[index].node.rig.is_empty()
                || scene
                    .animation
                    .iter()
                    .filter_map(|l| l.clip.as_ref())
                    .chain(
                        nodes
                            .iter()
                            .flat_map(|n| n.node.animation.iter().filter_map(|l| l.clip.as_ref())),
                    )
                    .any(|clip| clip.target == nodes[index].node.name))
        {
            return character::bake(self, w, scene, base, index, &timing);
        }
        let buffers = buffers::SceneBuffers::decode(&scene, base)?;
        w.hash_scene_buffers(&buffers);
        let opened = crate::footage::Opened::default();
        let mut plan = animation::Plan::compile_in(&scene, base, Some(&buffers.data), &opened)?;
        let material_keys = plan.material_inputs();
        for (slot, (material, input)) in material_keys.iter().enumerate() {
            let default = match scene.materials[material].inputs.get(input) {
                Some(Input::Number(v)) => animation::Sample::numeric(vec![*v]),
                Some(Input::Vector(v)) => animation::Sample::numeric(v.clone()),
                Some(Input::Bool(v)) => animation::Sample::Bool(*v),
                None => {
                    let p = v2::OpenPbrParam::find(input).with_context(|| {
                        format!(
                            "material {material}.{input}: author a numeric base value before export"
                        )
                    })?;
                    animation::Sample::numeric(vec![0.; p.default.len().max(1)])
                }
                _ => bail!(
                    "material {material}.{input}: freeze resource/enum animation to a numeric value before exporting"
                ),
            };
            plan.bind_material(
                &(material.clone(), input.clone()),
                vec![animation::MaterialBinding {
                    slot,
                    parameter: slot,
                    storage: None,
                    enum_tokens: None,
                    default,
                    offset: 0.,
                }],
            )?;
        }
        plan.mark_nodes(&mut nodes, 0)?;
        if !placement_frames.is_empty() {
            buffers::validate_subtree_placement_tracks(&nodes, &plan)?;
        }
        let targets = targets::Plan::compile(&mut nodes)?;
        let mut bind_nodes = Vec::new();
        flatten(&scene.nodes, None, &mut bind_nodes);
        plan.mark_nodes(&mut bind_nodes, 0)?;
        let mut samples = plan.samples();
        plan.sample_request_into(time, request, &mut samples)?;
        if !animated {
            // Scatter prototypes can live under an inactive authoring node.
            // Their placed copies have their own clocks in the evaluated hierarchy.
            selected.retain(|&i| !plan.absent(&samples, i));
            placement_frames.retain(|&i| !plan.absent(&samples, i));
        }
        for (binding, value) in plan.material_values(&samples, 0.) {
            let (material, input) = &material_keys[binding.parameter];
            let value = match value {
                animation::Sample::Numeric(v) if v.len() == 1 => Input::Number(v[0]),
                animation::Sample::Numeric(v) => Input::Vector(v.to_vec()),
                animation::Sample::Bool(v) => Input::Bool(*v),
                animation::Sample::Style(_) => unreachable!("CSS/SVG channels do not bind material inputs"),
                animation::Sample::String(_) => bail!("export does not admit animated enum inputs"),
            };
            scene
                .materials
                .get_mut(material)
                .unwrap()
                .inputs
                .insert(input.clone(), value);
        }
        let mut sampled = values::sample_storage(&nodes);
        let mut worlds: Vec<_> = nodes.iter().map(|n| n.world).collect();
        values::apply_pose_samples(
            &nodes,
            &[],
            &plan,
            &targets,
            time,
            &samples,
            &mut sampled,
            &mut worlds,
        )?;
        for (n, value) in nodes.iter_mut().zip(sampled) {
            if let Some(value) = value {
                *n = value;
            }
        }
        if animated {
            // A skin may reference joints outside the selected subtree. Include
            // their ancestors, keeping one hierarchy and their evaluated placement.
            let mut dependencies = BTreeSet::new();
            for &i in &selected {
                if let NodeKind::Mesh {
                    skin: Some(skin), ..
                } = &nodes[i].node.kind
                {
                    for name in &skin.joints {
                        let matches: Vec<_> = nodes
                            .iter()
                            .enumerate()
                            .filter(|(_, n)| &n.node.name == name)
                            .map(|(i, _)| i)
                            .collect();
                        ensure!(
                            matches.len() == 1,
                            "skin joint {name:?} must name exactly one node"
                        );
                        let mut p = Some(matches[0]);
                        while let Some(i) = p {
                            dependencies.insert(i);
                            p = nodes[i].parent;
                        }
                    }
                }
            }
            for &i in &dependencies {
                if !selected.contains(&i) {
                    w.dispositions.push(json!({"source":nodes[i].node.name,"disposition":"preserved","meaning":"external skin joint/ancestor dependency"}));
                }
            }
            selected.extend(dependencies);
            selected.sort_unstable();
            selected.dedup();
        }
        ensure!(
            !selected.is_empty(),
            "export selection is empty; select a scene node"
        );
        ensure!(
            !animated || (selected.len() as u64) * (u64::from(end - start) + 1) <= MAX_EXPORT_NODE_SAMPLES,
            "animation exceeds {MAX_EXPORT_NODE_SAMPLES} node samples; select a smaller subtree or shorter range"
        );
        let mut map = BTreeMap::new();
        let mut output = Vec::<Value>::new();
        let mut roots = Vec::new();
        let mut material_ids = BTreeMap::new();
        let mut mesh_ids = BTreeMap::new();
        let mut imported = BTreeMap::new();
        let mut unskinned_geometry = BTreeMap::new();
        let mut skins = Vec::new();
        let media = scene.media_readers();
        for &i in &selected {
            let n = &nodes[i].node;
            let address = node_address(&nodes[i], i);
            let mut has_sound = n.audio.is_some();
            let mut movie_material = false;
            if payload.contains(&i) {
                for name in media.node_media_at(i, n) {
                    let path = base.join(scene.images[&name].file.as_ref().unwrap());
                    if crate::footage::is_sequence(&path) { continue; }
                    movie_material = true;
                    has_sound = has_sound || opened.optional_audio(&path)?.is_some();
                }
                qualify_node(&mut w, &nodes, i, has_sound);
            }
            let parent = nodes[i].parent.and_then(|p| map.get(&p).copied());
            let local = if parent.is_some() {
                worlds[nodes[i].parent.unwrap()].inverse() * worlds[i]
            } else {
                worlds[i]
            };
            let (scale, rotation, translation) = local.to_scale_rotation_translation();
            ensure!(
                local.is_finite()
                    && local.abs_diff_eq(
                        Mat4::from_scale_rotation_translation(scale, rotation, translation),
                        1e-4
                    ),
                "node {address}: singular transform or shear; bake the transform into geometry before exporting"
            );
            let mut node = json!({"name":address,"translation":translation.to_array(),"rotation":rotation.to_array(),"scale":scale.to_array(),"extras":{"vork_source":address}});
            // External skin dependencies contribute transforms, not unrelated
            // camera/light/mesh payloads (which may themselves need other joints).
            let kind = if payload.contains(&i) {
                &n.kind
            } else {
                &NodeKind::Node { instances: None }
            };
            match kind {
                NodeKind::Node { .. } => {}
                // glTF represents an empty surface by a transform-only node.
                NodeKind::Mesh { geometry, .. } if scene.empty_triangle_mesh(&scene.geometry[geometry]) => {}
                // A 2D canvas's text has no glTF counterpart.
                NodeKind::Text { .. } => {
                    w.issue("canvas_text", &address, "2D text", "omitted; glTF has no 2D text", "export a 3D scene", false);
                }
                // A 2D canvas's path has no glTF counterpart.
                NodeKind::Path { .. } => {
                    w.issue("canvas_path", &address, "2D path", "omitted; glTF has no 2D path", "export a 3D scene", false);
                }
                NodeKind::Mesh {
                    geometry,
                    materials,
                    instances,
                    skin,
                    morph_weights,
                } => {
                    let source = &scene.geometry[geometry];
                    let curves = matches!(source.topology, v2::Topology::Curves);
                    let unsupported = !matches!(source.topology, v2::Topology::Triangles | v2::Topology::Curves)
                        || (skin.is_some() && (!animated || curves))
                        || !morph_weights.is_empty()
                        || !source.morphs.is_empty()
                        || source
                            .subdivision
                            .as_ref()
                            .is_some_and(|s| s.render_levels > 0)
                        || source.face_vertex_counts.is_some()
                        || computed_geometry::dynamic(&scene, source)
                        || simulated_visuals.get(&n.name).is_some_and(|v| v.contains_key(""));
                    if movie_material {
                        w.issue("material_parameter", &address, "movie texture", "refused; glTF needs a still texture",
                            "freeze the movie to a still PNG before exporting", true);
                    } else if unsupported {
                        w.issue("geometry_stage",&address,"final evaluated surface","refused; this stage needs a qualified final snapshot","supply static triangle or curve buffers; snapshot skin, morph, subdivision, compute-written streams and other topologies are not admitted yet",true);
                    } else {
                        if curves {
                            w.issue(
                                "curve_tessellation",
                                &address,
                                "native curve surface",
                                "approximated by a triangle mesh using the authored basis and widths",
                                "acknowledge curve_tessellation to export the approximation",
                                false,
                            );
                        }
                        let mut slots = Vec::new();
                        for name in if materials.is_empty() {
                            vec![None]
                        } else {
                            materials.iter().map(|n| Some(n.as_str())).collect()
                        } {
                            let key = name.unwrap_or("").to_owned();
                            let id = if let Some(&id) = material_ids.get(&key) {
                                id
                            } else {
                                let id = w.material(&scene, base, name)?;
                                material_ids.insert(key, id);
                                id
                            };
                            slots.push(id);
                        }
                        ensure!(
                            curves || source.attributes.contains_key("TEXCOORD_0")
                                || !materials.iter().any(|n| scene.materials[n]
                                    .inputs
                                    .values()
                                    .any(|v| matches!(v, Input::Texture(_)))),
                            "node {address}: textured materials require TEXCOORD_0; author UVs before exporting"
                        );
                        ensure!(
                            source.attributes.contains_key("TANGENT")
                                || !materials.iter().any(|n| scene.materials[n]
                                    .inputs
                                    .contains_key("geometry_normal")),
                            "node {address}: a normal map requires authored unit tangents; generate them in the authoring tool before export"
                        );
                        if let Some(skin) = skin {
                            ensure!(
                                skin.joints.iter().collect::<BTreeSet<_>>().len()
                                    == skin.joints.len(),
                                "node {address}: glTF skin joints must be unique; combine duplicate joint influences before export"
                            );
                            ensure!(
                                source.attributes.contains_key("NORMAL")
                                    || !source.attributes.contains_key("TANGENT"),
                                "node {address}: a flat skinned mesh cannot retain rest-pose tangents; author normals with tangents or remove the tangent/normal-map input"
                            );
                            ensure!(
                                !skin.joints.is_empty() && instances.is_none(),
                                "node {address}: skin needs joints and cannot use instances; expand skinned instances into separate meshes"
                            );
                        }
                        let binding = MeshBinding {
                            geometry,
                            materials: slots,
                            joint_count: skin.as_ref().map(|s| s.joints.len()),
                        };
                        let mesh = if let Some(&mesh) = mesh_ids.get(&binding) {
                            mesh
                        } else {
                            let slots = &binding.materials;
                            let write_normals = curves || source.attributes.contains_key("NORMAL")
                                || source.attributes.contains_key("TANGENT");
                            let decode = |w: &Writer| {
                                if curves {
                                    crate::curves::export_mesh(
                                        &scene,
                                        geometry,
                                        &buffers,
                                        |vertices, indices| {
                                            // Header and chunk headers add 28 bytes before the JSON payload.
                                            ensure!(
                                                w.curve_mesh_end(source, vertices, indices) + 28
                                                    <= MAX_GLB_BYTES as u64,
                                                "curve mesh exceeds the glTF binary size limit; select a smaller subtree"
                                            );
                                            Ok(())
                                        },
                                    )
                                } else {
                                    let room = vork_limits::host::Budget::new(usize::MAX);
                                    buffers::triangle_geometry(&scene, geometry, &buffers, &[], write_normals, &room)
                                        .map(|(geometry, _)| geometry)
                                }
                            };
                            let mesh = if let Some(skin) = skin {
                                let g = decode(&w)?;
                                let encoded = w.encode_geometry(source, &g, write_normals)?;
                                let mesh = w.bind_mesh(&encoded, slots, materials.is_empty())?;
                                ensure!(
                                    instances.is_none(),
                                    "node {address}: skinned instances are not qualified; expand into individual meshes"
                                );
                                ensure!(
                                    !source.attributes.keys().any(|k| (k.starts_with("JOINTS_")
                                        || k.starts_with("WEIGHTS_"))
                                        && !k.ends_with("_0")),
                                    "node {address}: additional skin influence sets are not supported; explicitly reduce authored influences with measured error or use another exporter; no influences were truncated"
                                );
                                let joints = &buffers.data[source
                                    .attributes
                                    .get("JOINTS_0")
                                    .context("skin requires JOINTS_0")?];
                                let weights = buffers.data[source
                                    .attributes
                                    .get("WEIGHTS_0")
                                    .context("skin requires WEIGHTS_0")?]
                                .floats::<4>()?;
                                let count = buffers.data[&source.attributes["POSITION"]].count();
                                ensure!(
                                    joints.count() == count && weights.len() == count,
                                    "skin attributes must match POSITION count"
                                );
                                let joint_rows = joints.words.as_chunks::<4>().0;
                                ensure!(
                                    joint_rows.len() == count
                                        && joint_rows
                                            .iter()
                                            .flat_map(|row| row.iter())
                                            .all(|&j| (j as usize) < skin.joints.len()
                                                && j <= u16::MAX as u32),
                                    "joint index outside skin or glTF u16 range"
                                );
                                ensure!(
                                    weights
                                        .iter()
                                        .all(|row| row.iter().all(|x| x.is_finite() && *x >= 0.)
                                            && (row.iter().sum::<f32>() - 1.).abs() < 1e-5),
                                    "skin weights must be finite, nonnegative and sum to one; normalize the authored WEIGHTS_0 values"
                                );
                                let vertex_count = g.vertices.len();
                                let ids = || {
                                    (0..vertex_count).map(|i| {
                                        g.vertex_ids.get(i).map_or(i, |&id| id as usize)
                                    })
                                };
                                let view = w.write_view(vertex_count * 4 * size_of::<u16>(), Some(34962), |file| {
                                    for i in ids() {
                                        for x in joint_rows[i] {
                                            file.write_all(&(x as u16).to_le_bytes())?;
                                        }
                                    }
                                    Ok(())
                                })?;
                                let ja = w.accessors.len();
                                w.accessors.push(json!({"bufferView":view,"componentType":5123,"count":vertex_count,"type":"VEC4"}));
                                let wa = w.float_rows(
                                    ids().map(|i| weights[i].as_slice()),
                                    4,
                                    "VEC4",
                                    false,
                                )?;
                                for primitive in
                                    w.meshes[mesh]["primitives"].as_array_mut().unwrap()
                                {
                                    primitive["attributes"]["JOINTS_0"] = ja.into();
                                    primitive["attributes"]["WEIGHTS_0"] = wa.into();
                                }
                                mesh
                            } else {
                                let encoded = match unskinned_geometry.entry(geometry.as_str()) {
                                    Entry::Occupied(entry) => entry.into_mut(),
                                    Entry::Vacant(entry) => {
                                        let g = decode(&w)?;
                                        entry.insert(w.encode_geometry(
                                            source,
                                            &g,
                                            write_normals,
                                        )?)
                                    }
                                };
                                w.bind_mesh(encoded, slots, materials.is_empty())?
                            };
                            mesh_ids.insert(binding, mesh);
                            mesh
                        };
                        if let Some(instances) = instances {
                            ensure!(
                                !instances.attributes.contains_key("time_offset")
                                    && instances.count.is_none()
                                    && !instances
                                        .attributes
                                        .values()
                                        .any(|name| scene.writes_buffer(name)),
                                "node {address}: live, compute-written or time-offset instances are not qualified; supply static TRS columns without count or time_offset"
                            );
                            for transform in buffers::instance_transforms(instances, &buffers)? {
                                // Native instance visibility hides any zero scale axis.
                                // Such a matrix cannot be decomposed into a unit quaternion.
                                if !visible_placement(&transform) {
                                    continue;
                                }
                                let (s, r, t) = transform.to_scale_rotation_translation();
                                let child = output.len();
                                output.push(json!({"mesh":mesh,"translation":t.to_array(),"rotation":r.to_array(),"scale":s.to_array()}));
                                node["children"]
                                    .as_array_mut()
                                    .map(|a| a.push(child.into()))
                                    .unwrap_or_else(|| {
                                        node["children"] = json!([child]);
                                    });
                            }
                        } else {
                            node["mesh"] = mesh.into();
                            if skin.is_some() {
                                node["skin"] = skins.len().into();
                                skins.push(i);
                            }
                        }
                    }
                }
                NodeKind::Asset { .. } if simulated_visuals.contains_key(&n.name) => w.issue(
                    "imported_asset",
                    &address,
                    "simulated imported surface",
                    "refused; export cannot snapshot soft-body deformation",
                    "supply baked triangle buffers for the requested time",
                    true,
                ),
                NodeKind::Asset { file, materials, nodes: overrides }
                    if !animated && materials.is_empty() && overrides.is_empty()
                        && n.rig.is_empty() && plan.clips_for_asset(&n.name).next().is_none()
                        && !plan.targets().any(|target| matches!(target,
                            v2::TrackTarget::Imported { asset, .. } if asset == &n.name)) =>
                {
                    let prototype = match imported.entry(file) {
                        Entry::Occupied(entry) => entry.into_mut(),
                        Entry::Vacant(entry) => entry.insert(snapshot::Prototype::load(
                            &mut w, &base.join(file),
                        ).with_context(|| format!("export imported asset {address}"))?),
                    };
                    prototype.place(&mut output, &mut node)?;
                }
                NodeKind::Asset { .. } => w.issue(
                    "imported_asset",
                    &address,
                    "evaluated imported asset",
                    "refused; imported snapshot not qualified",
                    "expand the imported asset into native static triangle buffers",
                    true,
                ),
                NodeKind::Camera { material, .. } => {
                    let default: v2::Material =
                        serde_json::from_value(json!({"program":"std/camera"}))?;
                    let m = material
                        .as_ref()
                        .map_or(&default, |name| &scene.materials[name]);
                    if m.program != "std/camera" {
                        w.issue(
                            "camera_program",
                            &address,
                            "custom camera rays",
                            "refused",
                            "use std/camera with symmetric projective optics",
                            true,
                        );
                    } else {
                        let compiler = vork_slang::Compiler::discover();
                        let abi = programs::abi();
                        let program = compiler.compile_camera(
                            &abi,
                            vork_slang::module_source("std/camera").unwrap(),
                            Path::new("std/camera.slang"),
                            "exportcamera",
                        )?;
                        let inputs = m
                            .inputs
                            .iter()
                            .map(|(k, v)| Ok((k.clone(), serde_json::to_value(v)?)))
                            .collect::<Result<BTreeMap<_, _>>>()?;
                        let words = program.inputs.pack(&inputs, |name, _| {
                            bail!("camera {address}.{name}: numeric inputs required")
                        })?;
                        let aspect =
                            scene.render.resolution[0] as f32 / scene.render.resolution[1] as f32;
                        let state = camera_program::State {
                            raster: None, node: n.name.as_str().into(),
                            program: std::sync::Arc::new(program),
                            standard_camera: true,
                            words,
                            offset: 0,
                            focus: -1.,
                            time: Some(time),
                            evaluated: Default::default(),
                        };
                        let c = state
                            .calibration(aspect)?
                            .context("camera has no projective calibration")?;
                        if c[0][2] != 0. || c[0][3] != 0. {
                            w.issue(
                                "camera_shift",
                                &address,
                                "shifted view plane",
                                "refused",
                                "set camera shift to [0,0]",
                                true,
                            );
                        }
                        if c[2][0] > 0. {
                            w.issue(
                                "camera_dof",
                                &address,
                                "depth of field",
                                "omitted; pinhole projection",
                                "disable use_dof or acknowledge camera_dof",
                                false,
                            );
                        }
                        let projection = if c[1][2] == 1. {
                            ensure!(
                                (1. / c[0][0]).is_finite() && (1. / c[0][1]).is_finite(),
                                "camera {address}: orthographic extent exceeds finite delivery range; adjust ortho_scale"
                            );
                            json!({"type":"orthographic","orthographic":{"xmag":1./c[0][0],"ymag":1./c[0][1],"znear":c[1][0],"zfar":c[1][1]}})
                        } else {
                            let yfov = 2. * (1. / c[0][1]).atan();
                            ensure!(
                                yfov > 0. && yfov < std::f32::consts::PI,
                                "camera {address}: field of view is outside glTF's open (0, pi) range; adjust lens/sensor inputs"
                            );
                            json!({"type":"perspective","perspective":{"yfov":yfov,"aspectRatio":aspect,"znear":c[1][0],"zfar":c[1][1]}})
                        };
                        node["camera"] = w.cameras.len().into();
                        w.cameras.push(projection);
                    }
                }
                NodeKind::Light {
                    shape,
                    color,
                    temperature,
                    energy,
                    angle,
                    radius,
                    spot_size,
                    spot_blend,
                    falloff_smooth,
                    illuminates,
                    shadowed_by,
                    image,
                    medium,
                    ..
                } => {
                    if let Some(image) = image {
                        w.issue("light_profile",&address,&format!("IES image {image}"),"IES angular distribution and absolute modulation omitted; plain punctual energy used","remove light.image or acknowledge light_profile after reviewing the lighting change",false);
                    }
                    if medium.is_some() {
                        w.issue(
                            "medium",
                            &address,
                            "participating medium",
                            "refused; glTF has no equivalent transport",
                            "remove the medium or select an ordinary mesh subtree",
                            true,
                        );
                    }

                    if illuminates.is_some() || shadowed_by.is_some() {
                        w.issue(
                            "light_links",
                            &address,
                            "light links",
                            "omitted",
                            "remove illuminates/shadowed_by or acknowledge light_links",
                            false,
                        );
                    }
                    let kind = match shape {
                        vork_scene::LightShape::Sun => Some("directional"),
                        vork_scene::LightShape::Point => Some("point"),
                        vork_scene::LightShape::Spot => Some("spot"),
                        _ => None,
                    };
                    if let Some(kind) = kind {
                        if temperature.is_some() {
                            w.issue(
                                "light_temperature",
                                &address,
                                "blackbody tint",
                                "refused",
                                "replace temperature with evaluated RGB color",
                                true,
                            );
                        }
                        if *falloff_smooth > 0. {
                            w.issue(
                                "light_falloff",
                                &address,
                                "distance smoothing",
                                "punctual emitter uses inverse-square falloff at every distance",
                                "set falloff_smooth to zero or acknowledge light_falloff",
                                false,
                            );
                        }
                        if (*angle > 0. && kind == "directional") || *radius > 0. {
                            w.issue(
                                "light_extent",
                                &address,
                                "finite emitter extent",
                                "punctual emitter; shadow softness and directly visible emitter geometry are lost",
                                "set angle/radius to zero or acknowledge light_extent",
                                false,
                            );
                        }
                        let energy = energy.unwrap_or(shape.default_energy());
                        let intensity = energy * constants::LUMENS_PER_WATT
                            / if kind == "directional" {
                                1.
                            } else {
                                4. * std::f32::consts::PI
                            };
                        ensure!(
                            angle.is_finite()
                                && *angle >= 0.
                                && radius.is_finite()
                                && *radius >= 0.,
                            "light {address}: sampled extent must be finite and nonnegative; adjust angle/radius keys and tangents"
                        );
                        let color = color.unwrap_or(shape.default_color(false));
                        ensure!(
                            color
                                .iter()
                                .all(|v| v.is_finite() && (0.0..=1.0).contains(v))
                                && intensity.is_finite()
                                && intensity >= 0.,
                            "light {address}: sampled color/intensity is outside glTF's range; adjust keys/tangents or normalize color into energy"
                        );
                        let mut light =
                            json!({"name":address,"type":kind,"color":color,"intensity":intensity});
                        if kind == "spot" {
                            let inner = vork_scene::spot_inner_angle(*spot_size, *spot_blend);
                            let outer =
                                (f64::from(*spot_size) * 0.5).min(std::f64::consts::FRAC_PI_2);
                            ensure!(
                                inner.is_finite()
                                    && inner >= 0.
                                    && f64::from(inner) < outer
                                    && *spot_size > 0.
                                    && *spot_size <= std::f32::consts::PI,
                                "light {address}: sampled spot cone is outside glTF's range; adjust spot_size/spot_blend keys and tangents"
                            );
                            light["spot"] = json!({"innerConeAngle":inner,"outerConeAngle":outer});
                        }
                        node["extensions"] =
                            json!({"KHR_lights_punctual":{"light":w.lights.len()}});
                        w.lights.push(light);
                        w.optional_extensions.insert("KHR_lights_punctual".into());
                    } else {
                        w.issue("light_representation",&address,"area/environment illumination","omitted","replace with punctual lights or select an asset subtree; acknowledge light_representation to omit",false);
                    }
                }
            }
            let id = output.len();
            map.insert(i, id);
            output.push(node);
            if let Some(parent) = parent {
                let p: &mut Value = &mut output[parent];
                if p.get("children").is_none() {
                    p["children"] = json!([]);
                }
                p["children"].as_array_mut().unwrap().push(id.into());
            } else {
                roots.push(id);
            }
            w.dispositions.push(
                json!({"source":address,"kind":"object","disposition":"evaluated","source_node":i}),
            );
        }
        for i in placement_frames {
            let NodeKind::Node { instances: Some(instances) } = &nodes[i].node.kind else {
                unreachable!("placement frame")
            };
            let placements = buffers::instance_transforms(instances, &buffers)
                .with_context(|| format!("node {}, subtree instances", node_address(&nodes[i], i)))?;
            instantiate_subtree(&mut output, map[&i], placements)?;
        }
        let mut skin_output = Vec::new();
        let names = nodes
            .iter()
            .enumerate()
            .map(|(i, n)| (n.node.name.clone(), i))
            .collect();
        for i in skins {
            let binding = buffers::native_binding(&scene, &nodes, &names, i, &buffers)?;
            let matrices = binding
                .joints
                .iter()
                .map(|(_, m)| m.to_cols_array().to_vec())
                .collect::<Vec<_>>();
            let accessor = w.floats(&matrices, "MAT4", false)?;
            let view = w.accessors[accessor]["bufferView"].as_u64().unwrap() as usize;
            w.views[view].as_object_mut().unwrap().remove("target");
            skin_output.push(json!({"joints":binding.joints.iter().map(|(j, _)| map[j]).collect::<Vec<_>>(),"inverseBindMatrices":accessor}));
        }
        let mut animations = Vec::new();
        if animated {
            // Core glTF admits node TRS only. Never freeze other keyed values in a clip.
            for layer in &scene.animation {
                ensure!(
                    layer.clip.is_none(),
                    "imported clips require native expanded nodes before animation export"
                );
                for track in layer.tracks.iter().flatten() {
                    let trs = matches!(track.path.as_slice(), [root, _, field] if root == "nodes" && ["translation", "rotation", "scale"].contains(&field.as_str()));
                    let weight = matches!(track.path.as_slice(), [root, _, field] if root == "animation" && field == "weight");
                    ensure!(
                        trs || weight
                            || matches!(track.path.as_slice(),[root,_,rig,_,field] if root=="nodes" && rig=="rig" && field=="weight"),
                        "animation {:?}: core glTF cannot animate this property; remove the track or export a snapshot",
                        track.path
                    );
                }
            }
            let mut modes = BTreeMap::new();
            let mut key_times = Vec::new();
            let mut equivalent = self.root.is_none()
                && targets.order.is_empty()
                && scene.animation.len() <= 1
                && bind_nodes
                    .iter()
                    .all(|n| n.node.transform.scale.iter().all(|s| *s > 0.));
            for layer in &scene.animation {
                equivalent &= layer.weight == 1.
                    && matches!(layer.blend, v2::Blend::Replace)
                    && layer.offset == 0.
                    && layer.speed == 1.
                    && !layer.looping;
                for track in layer.tracks.iter().flatten() {
                    let [root, name, field] = track.path.as_slice() else {
                        equivalent = false;
                        continue;
                    };
                    if root != "nodes" {
                        equivalent = false;
                        continue;
                    }
                    let mode = match track.interpolation {
                        v2::Interpolation::Step => "STEP",
                        v2::Interpolation::Linear => "LINEAR",
                        _ => {
                            equivalent = false;
                            "LINEAR"
                        }
                    };
                    if modes.insert((name.clone(), field.clone()), mode).is_some() {
                        equivalent = false;
                    }
                    match &track.values {
                        v2::Values::Inline(values) => {
                            if field == "rotation"
                                && values.iter().any(|v| v.is_object())
                                && mode != "STEP"
                            {
                                equivalent = false;
                            }
                            if field == "scale"
                                && values.iter().any(|v| {
                                    v.as_array().is_none_or(|v| {
                                        v.iter().any(|x| x.as_f64().is_none_or(|x| x <= 0.))
                                    })
                                })
                            {
                                equivalent = false;
                            }
                        }
                        _ => equivalent = false,
                    }
                    match &track.keys {
                        v2::Keys::Inline(keys) => {
                            for key in keys {
                                key_times.push((
                                    serde_json::from_value::<vork_time::Clock>(key[0].clone())?,
                                    mode == "STEP",
                                ));
                            }
                        }
                        _ => equivalent = false,
                    }
                }
            }
            if !equivalent {
                resampling_issue(&mut w);
            }
            let origin = vork_time::Request::Frame(start, scene.render.fps)
                .exact()?
                .value()
                .clone();
            let last = vork_time::Request::Frame(end, scene.render.fps)
                .exact()?
                .value()
                .clone();
            let mut quantization_max = 0_f32;
            let mut requests: Vec<_> = (start..=end)
                .map(|frame| {
                    (
                        ((frame - start) as f64 / scene.render.fps.as_f64()) as f32,
                        vork_time::Request::Frame(frame, scene.render.fps),
                    )
                })
                .collect();
            if equivalent {
                let mut authored_times = BTreeMap::new();
                for (clock, step) in key_times {
                    let source = clock.exact();
                    if source > origin && source < last {
                        let relative = source - &origin;
                        let local: vork_time::Clock = relative.to_string().parse()?;
                        let mut t = local.as_f32();
                        // STEP must already have advanced at the authored boundary.
                        // Round toward the earlier representable timestamp rather
                        // than delaying a jump by a fraction of a float ULP.
                        if step && vork_time::exact::ieee(t)? > relative {
                            t = t.next_down();
                        }
                        let delta = relative - vork_time::exact::ieee(t)?;
                        let error: vork_time::Clock = delta.to_string().parse()?;
                        quantization_max = quantization_max.max(error.as_f32().abs());
                        if let Some(previous) = authored_times.insert(t.to_bits(), clock.exact()) {
                            ensure!(
                                previous == clock.exact(),
                                "distinct authored key times collide in glTF float seconds; shorten the range or retime the keys"
                            );
                        }
                        requests.push((t, (&clock).into()));
                    }
                }
                requests.sort_by(|a, b| {
                    a.0.total_cmp(&b.0).then_with(|| {
                        matches!(a.1, vork_time::Request::Frame(..))
                            .cmp(&matches!(b.1, vork_time::Request::Frame(..)))
                    })
                });
                requests.dedup_by(|a, b| a.0 == b.0);
            }
            ensure!(
                (requests.len() as u64) * selected.len() as u64 <= MAX_EXPORT_NODE_SAMPLES,
                "animation exceeds {MAX_EXPORT_NODE_SAMPLES} node samples; shorten the range"
            );
            let mut channels = Vec::new();
            let mut samplers = Vec::new();
            let mut tracks: BTreeMap<usize, [Vec<Vec<f32>>; 3]> =
                selected.iter().map(|&i| (i, Default::default())).collect();
            let mut times = Vec::new();
            for (clip_time, request) in requests {
                plan.sample_request_into(request.numeric()?, &request, &mut samples)?;
                let mut values = values::sample_storage(&bind_nodes);
                let mut world: Vec<_> = bind_nodes.iter().map(|n| n.world).collect();
                values::apply_pose_samples(
                    &bind_nodes,
                    &[],
                    &plan,
                    &targets,
                    request.numeric()?,
                    &samples,
                    &mut values,
                    &mut world,
                )?;
                let current: Vec<_> = values
                    .into_iter()
                    .zip(&bind_nodes)
                    .map(|(v, n)| {
                        v.unwrap_or_else(|| EvalNode {
                            node: n.node.clone(),
                            parent: n.parent,
                            world: n.world,
                            dynamic: n.dynamic,
                            camera: None,
                            embedded: None,
                        })
                    })
                    .collect();
                let t = clip_time;
                ensure!(
                    times.last().is_none_or(|last: &Vec<f32>| t > last[0]),
                    "clip times collide in glTF float seconds; shorten the range"
                );
                times.push(vec![t]);
                for &i in &payload {
                    qualify_node(&mut w, &current, i, false);
                }
                for (&i, rows) in &mut tracks {
                    let local = current[i]
                        .parent
                        .filter(|p| map.contains_key(p))
                        .map_or(world[i], |p| world[p].inverse() * world[i]);
                    let (s, mut r, t) = if equivalent {
                        let transform = &current[i].node.transform;
                        (
                            Vec3::from_array(transform.scale),
                            glam::Quat::from_array(transform.resolved_rotation()),
                            Vec3::from_array(transform.translation),
                        )
                    } else {
                        local.to_scale_rotation_translation()
                    };
                    ensure!(
                        local.is_finite()
                            && local
                                .abs_diff_eq(Mat4::from_scale_rotation_translation(s, r, t), 1e-4),
                        "node {} at clip time {clip_time}: animated shear/singular transform cannot be exported",
                        current[i].node.name
                    );
                    if rows[1].last().is_some_and(|last| {
                        r.to_array()
                            .iter()
                            .zip(last)
                            .map(|(a, b)| a * b)
                            .sum::<f32>()
                            < 0.
                    }) {
                        r = -r;
                    }
                    rows[0].push(t.to_array().to_vec());
                    rows[1].push(r.to_array().to_vec());
                    rows[2].push(s.to_array().to_vec());
                }
            }
            let input = w.floats(&times, "SCALAR", true)?;
            let view = w.accessors[input]["bufferView"].as_u64().unwrap() as usize;
            w.views[view].as_object_mut().unwrap().remove("target");
            for (i, rows) in tracks {
                for ((path, kind), data) in [
                    ("translation", "VEC3"),
                    ("rotation", "VEC4"),
                    ("scale", "VEC3"),
                ]
                .into_iter()
                .zip(rows)
                {
                    if data.iter().all(|v| v == &data[0]) {
                        continue;
                    }
                    let output = w.floats(&data, kind, false)?;
                    let view = w.accessors[output]["bufferView"].as_u64().unwrap() as usize;
                    w.views[view].as_object_mut().unwrap().remove("target");
                    channels.push(
                        json!({"sampler":samplers.len(),"target":{"node":map[&i],"path":path}}),
                    );
                    let mode = if equivalent {
                        modes
                            .get(&(nodes[i].node.name.clone(), path.to_owned()))
                            .copied()
                            .unwrap_or("LINEAR")
                    } else {
                        "LINEAR"
                    };
                    samplers.push(json!({"input":input,"output":output,"interpolation":mode}));
                }
            }
            if !channels.is_empty() {
                animations.push(json!({"name":"Scene","channels":channels,"samplers":samplers}));
            }
            w.dispositions.push(json!({"source":"animation","disposition":if equivalent {"evaluated"} else {"approximated"},"interpolation_equivalent":equivalent,"key_time_quantization_max_seconds":quantization_max,"step_time_rounding":"toward earlier float to retain authored-boundary advancement","frame_start":start,"frame_end":end,"sample_rate":scene.render.fps,"clip_time_origin":0,"meaning":if equivalent {"composed TRS at source frames and authored breakpoints; source interpolation retained within float timestamp precision"} else {"composed TRS sampled at inclusive source frames; runtime layers and between-frame curves are not reconstructed"}}));
        }
        if !animated && !scene.animation.is_empty() {
            w.dispositions.push(json!({"source":"animation","disposition":"evaluated","meaning":"frozen static snapshot; no animation clip delivered"}));
        }
        let mut document = json!({"asset":{"version":"2.0","generator":"vork export"},"scene":0,"scenes":[{"nodes":roots}],"nodes":output});
        for (key, items) in [
            ("animations", animations),
            ("skins", skin_output),
            ("meshes", std::mem::take(&mut w.meshes)),
            ("materials", std::mem::take(&mut w.materials)),
            ("images", std::mem::take(&mut w.images)),
            ("textures", std::mem::take(&mut w.textures)),
            ("samplers", std::mem::take(&mut w.samplers)),
            ("cameras", std::mem::take(&mut w.cameras)),
            ("bufferViews", std::mem::take(&mut w.views)),
            ("accessors", std::mem::take(&mut w.accessors)),
        ] {
            if !items.is_empty() {
                document[key] = Value::Array(items);
            }
        }
        if !w.required_extensions.is_empty() || !w.optional_extensions.is_empty() {
            document["extensionsUsed"] = json!(w.required_extensions.union(&w.optional_extensions).collect::<Vec<_>>());
        }
        if !w.required_extensions.is_empty() {
            document["extensionsRequired"] = json!(w.required_extensions);
        }
        if !w.lights.is_empty() {
            document["extensions"] = json!({"KHR_lights_punctual":{"lights":w.lights}});
        }
        let report = self.report(&mut w, &scene, &timing, &document, true)?;
        publish_export(
            &self.out,
            &self.out.with_extension("export.json"),
            extension,
            document,
            w.bin,
            report,
            true,
        )
    }
}

impl Export {
    fn report(
        &self,
        w: &mut Writer,
        scene: &Scene,
        timing: &ExportTime,
        document: &Value,
        native_geometry_counts: bool,
    ) -> Result<Value> {
        let failed = self.qualify(w, scene);
        let array = |key: &str| document[key].as_array().map_or(&[][..], Vec::as_slice);
        let mut counts = json!({
            "nodes": array("nodes").len(),
            "meshes": array("meshes").len(),
            "materials": array("materials").len(),
            "images": array("images").len(),
            "skins": array("skins").len(),
            "joints": array("skins").iter().filter_map(|s| s["joints"].as_array()).map(Vec::len).sum::<usize>(),
            "animations": array("animations").len(),
            "cameras": array("cameras").len(),
            "lights": document["extensions"]["KHR_lights_punctual"]["lights"].as_array().map_or(0, Vec::len),
            "buffer_bytes": w.bin.len,
        });
        if native_geometry_counts {
            counts["vertices"] = w.vertex_count.into();
            counts["triangles"] = w.triangle_count.into();
        }
        let report = json!({
            "version": 1,
            "status": if failed { "failed" } else { "complete" },
            "vork_version": if self.vork_version.is_empty() { env!("CARGO_PKG_VERSION") } else { self.vork_version.as_str() },
            "source": self.scene,
            "source_hash": w.input_hash.finalize().to_hex().to_string(),
            "selection": {"root": self.root},
            "time": timing.seconds,
            "source_clock": self.at,
            "fps": scene.render.fps,
            "target": {
                "specification": "glTF 2.0",
                "extensions_used": array("extensionsUsed"),
                "extensions_required": array("extensionsRequired"),
            },
            "animation_range": timing.frames.map(|(start, end)| json!({
                "frame_start": start, "frame_end": end, "clip_time_origin": 0
            })),
            "counts": counts,
            "issues": w.issues,
            "dispositions": w.dispositions,
            "dependency_scope": "selected subtree; full scene transform dependencies evaluated",
            "bake": null,
        });
        if failed {
            return Err(self.refuse(w, &report)?);
        }
        Ok(report)
    }

    /// Acknowledgement, source locations and the refusal decision, shared by
    /// both writers. `true` when the export must be refused.
    fn qualify(&self, w: &mut Writer, scene: &Scene) -> bool {
        for issue in &mut w.issues {
            if let Some(source) = issue["source"].as_str() {
                let mut locations = Vec::new();
                for (name, origins) in &scene.origins {
                    let direct = name
                        .strip_prefix("materials.")
                        .or_else(|| name.strip_prefix("nodes."));
                    if direct.is_some_and(|name| {
                        source == name
                            || source
                                .strip_prefix(name)
                                .is_some_and(|rest| rest.starts_with(".inputs."))
                    }) {
                        locations.extend(origins.iter().cloned());
                    }
                }
                if !locations.is_empty() {
                    issue["source_locations"] = json!(locations);
                }
            }

            issue["acknowledged"] =
                json!(self.allow_losses.iter().any(|code| issue["code"] == *code));
        }
        w.issues
            .iter()
            .any(|i| i["severity"] == "error" || i["acknowledged"] != true)
    }

    /// Publish a failed report, never an asset, and name every blocking issue.
    fn refuse(&self, w: &Writer, report: &Value) -> Result<anyhow::Error> {
        let report_path = self.out.with_extension("export.json");
        publish(&report_path, &serde_json::to_vec_pretty(report)?)?;
        Ok(anyhow::anyhow!(
            "export refused: {}; fix the named sources in {}",
            w.issues
                .iter()
                .filter(|i| i["severity"] == "error" || i["acknowledged"] != true)
                .map(|i| format!("{} at {}: {}", i["code"], i["source"], i["remediation"]))
                .collect::<Vec<_>>()
                .join("; "),
            report_path.display()
        )
        .context(Refused))
    }
}

/// Evaluated nodes are parent-first. Retain the payload beneath the selected
/// root, before adding any transform-only dependencies.
fn selected_subtree(nodes: &[EvalNode], root: Option<usize>) -> Vec<usize> {
    let Some(root) = root else {
        return (0..nodes.len()).collect();
    };
    let mut inside = vec![false; nodes.len()];
    let mut selected = Vec::new();
    for (i, node) in nodes.iter().enumerate().skip(root) {
        inside[i] = i == root || node.parent.is_some_and(|parent| inside[parent]);
        if inside[i] {
            selected.push(i);
        }
    }
    selected
}

/// Repeat the exported node hierarchy under the placement frame. glTF nodes
/// have one parent, while meshes and their buffer views can be shared.
fn instantiate_subtree(
    output: &mut Vec<Value>,
    frame: usize,
    mut placements: Vec<Mat4>,
) -> Result<()> {
    let children = output[frame].as_object_mut().unwrap().remove("children");
    let Some(Value::Array(children)) = children else { return Ok(()) };
    let mut subtree = Vec::new();
    let mut pending = children.clone();
    while let Some(node) = pending.pop() {
        let node = node.as_u64().unwrap() as usize;
        subtree.push(node);
        if let Some(children) = output[node]["children"].as_array() {
            pending.extend(children.iter().cloned());
        }
    }

    placements.retain(visible_placement);
    let copies = placements.len().saturating_sub(1).checked_mul(subtree.len())
        .and_then(|copies| copies.checked_add(placements.len()))
        .context("too many placed glTF nodes; select a smaller subtree")?;
    let total = output.len().checked_add(copies).context("glTF node count overflow")?;
    ensure!(
        total <= MAX_EXPORT_NODE_SAMPLES as usize,
        "export exceeds {MAX_EXPORT_NODE_SAMPLES} placed glTF nodes; select a smaller subtree"
    );
    output.try_reserve_exact(copies)?;
    let offsets: BTreeMap<_, _> = subtree.iter().enumerate()
        .map(|(offset, &node)| (node, offset)).collect();
    let mut instance_nodes = Vec::new();
    instance_nodes.try_reserve_exact(placements.len())?;
    for placement in placements {
        let children = if instance_nodes.is_empty() {
            children.clone()
        } else {
            let start = output.len();
            let copy_children = |children: &[Value]| -> Vec<Value> {
                children.iter().map(|child| (start + offsets[&(child.as_u64().unwrap() as usize)]).into()).collect()
            };
            for &source in &subtree {
                let mut node = output[source].clone();
                if let Some(children) = node.get_mut("children").and_then(Value::as_array_mut) {
                    *children = copy_children(children);
                }
                output.push(node);
            }
            copy_children(&children)
        };
        let (scale, rotation, translation) = placement.to_scale_rotation_translation();
        instance_nodes.push(output.len());
        output.push(json!({
            "translation":translation.to_array(), "rotation":rotation.to_array(),
            "scale":scale.to_array(), "children":children,
        }));
    }
    if !instance_nodes.is_empty() {
        output[frame]["children"] = json!(instance_nodes);
    }
    Ok(())
}

fn visible_placement(matrix: &Mat4) -> bool {
    [matrix.x_axis, matrix.y_axis, matrix.z_axis].iter().all(|axis| axis.truncate() != Vec3::ZERO)
}

fn node_address(node: &EvalNode, index: usize) -> String {
    if node.node.name.is_empty() {
        format!("nodes[{index}]")
    } else {
        node.node.name.clone()
    }
}

/// Losses one selected node carries regardless of which writer encodes it.
/// Visibility and matte flags are inherited from every ancestor.
fn qualify_node<N>(w: &mut Writer, nodes: &N, i: usize, has_sound: bool)
where
    N: std::ops::Index<usize, Output = EvalNode> + ?Sized,
{
    let address = || node_address(&nodes[i], i);
    if has_sound && w.node_issues.insert(("audio", i)) {
        w.issue("audio", &address(), "node sound", "omitted; glTF sound export is not built yet",
            "export a picture-only subtree or acknowledge audio", false);
    }
    // glTF lights have no directly visible emitter. The light conversion
    // accounts for the loss of the emitter's finite extent separately.
    let relevant_rays = if matches!(nodes[i].node.kind, NodeKind::Light { .. }) {
        constants::RAY_VISIBILITY_ALL & !constants::RAY_CAMERA
    } else {
        constants::RAY_VISIBILITY_ALL
    };
    if (buffers::node_visibility_mask(nodes, i) & relevant_rays != relevant_rays
        || buffers::node_matte_flags(nodes, i) != 0)
        && w.node_issues.insert(("visibility", i))
    {
        w.issue(
            "visibility",
            &address(),
            "renderer visibility/matte controls",
            "refused; glTF has no equivalent visibility masks",
            "remove visibility masks and matte flags, or select a visible subtree",
            true,
        );
    }
    if !nodes[i].node.light_link_tags.is_empty() && w.node_issues.insert(("light_links", i)) {
        w.issue(
            "light_links",
            &address(),
            "light receiver links",
            "omitted",
            "remove links or acknowledge light_links",
            false,
        );
    }
}

fn resampling_issue(w: &mut Writer) {
    w.issue("animation_resampling", "animation", "continuous composed animation",
        "LINEAR TRS keys at source frames; between-frame curves may differ",
        "acknowledge animation_resampling after checking playback, or export a snapshot", false);
}

fn publish_export(
    out: &Path,
    report_path: &Path,
    extension: &str,
    mut document: Value,
    mut bin: Binary,
    mut report: Value,
    separate_images: bool,
) -> Result<Value> {
    let embedded = extension == "glb";
    let image_bytes = if !embedded && separate_images {
        externalize_images(&mut document, &mut bin, out)?
    } else {
        0
    };
    if bin.len != 0 {
        document["buffers"] = json!([{"byteLength":bin.len}]);
        if !embedded {
            let digest = bin.hash_range(0, bin.len)?;
            let name = format!("{}.bin", digest.to_hex());
            output_run::publish_immutable_with(&out.with_file_name(&name), bin.len as u64, digest, |file| {
                bin.copy_range(0, bin.len, file)
            })?;
            document["buffers"][0]["uri"] = name.into();
        }
    }
    let text = if embedded {
        serde_json::to_vec(&document)?
    } else {
        serde_json::to_vec_pretty(&document)?
    };
    // The importer checks references and accessor/view bounds against the
    // declared buffer length. The streamed copy checks the actual byte count.
    import::from_slice(&text).context("export generated invalid glTF")?;
    let asset_bytes = if embedded {
        glb_size(text.len(), bin.len)? as usize
    } else {
        text.len()
    };
    report["asset_bytes"] = asset_bytes.into();
    report["bytes"] = (asset_bytes + if embedded { 0 } else { bin.len + image_bytes }).into();
    report["counts"]["buffer_bytes"] = bin.len.into();
    publish(report_path, &serde_json::to_vec_pretty(&report)?)?;
    if embedded {
        publish_with(out, |file| write_glb(file, &text, &mut bin, asset_bytes as u32))?;
    } else {
        publish(out, &text)?;
    }
    Ok(report)
}
/// External glTF uses relative image files. GLB keeps the encoded images in bufferViews.
fn externalize_images(document: &mut Value, bin: &mut Binary, out: &Path) -> Result<usize> {
    if document["images"].as_array().is_none_or(Vec::is_empty) {
        return Ok(0);
    }
    let accessor_views: BTreeSet<_> = document["accessors"].as_array().into_iter().flatten()
        .flat_map(|a| ACCESSOR_VIEWS.iter().filter_map(move |p| a.pointer(p).and_then(Value::as_u64)))
        .collect();
    let mut removed = BTreeSet::new();
    let mut resources = 0;
    let views = document["bufferViews"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    if let Some(images) = document.get_mut("images").and_then(Value::as_array_mut) {
        for image in images {
            let view = image["bufferView"]
                .as_u64()
                .context("export image has no view")? as usize;
            let offset = views[view]["byteOffset"].as_u64().unwrap_or(0) as usize;
            let length = views[view]["byteLength"].as_u64().unwrap() as usize;
            let digest = bin.hash_range(offset, length)?;
            let suffix = match image["mimeType"].as_str() {
                Some("image/png") => "png",
                Some("image/jpeg") => "jpg",
                other => bail!("cannot externalize image of type {other:?}"),
            };
            let name = format!("{}.{suffix}", digest.to_hex());
            output_run::publish_immutable_with(&out.with_file_name(&name), length as u64, digest, |file| {
                bin.copy_range(offset, length, file)
            })?;
            resources += length;
            image.as_object_mut().unwrap().remove("bufferView");
            image["uri"] = name.into();
            if !accessor_views.contains(&(view as u64)) {
                removed.insert(view);
            }
        }
    }
    if removed.is_empty() {
        return Ok(resources);
    }
    let mut packed = Binary::default();
    let mut retained = Vec::new();
    let mut remap = BTreeMap::new();
    for (index, mut view) in views.into_iter().enumerate() {
        if removed.contains(&index) {
            continue;
        }
        let offset = view["byteOffset"].as_u64().unwrap_or(0) as usize;
        let length = view["byteLength"].as_u64().unwrap() as usize;
        view["byteOffset"] = packed.append(length, |file| bin.copy_range(offset, length, file))?.into();
        remap.insert(index, retained.len());
        retained.push(view);
    }
    if let Some(accessors) = document.get_mut("accessors").and_then(Value::as_array_mut) {
        for accessor in accessors {
            for pointer in ACCESSOR_VIEWS {
                if let Some(index) = accessor.pointer_mut(pointer) {
                    let old = index.as_u64().context("invalid accessor bufferView")? as usize;
                    *index = remap[&old].into();
                }
            }
        }
    }
    if retained.is_empty() {
        document.as_object_mut().unwrap().remove("bufferViews");
    } else {
        document["bufferViews"] = retained.into();
    }
    *bin = packed;
    Ok(resources)
}

fn glb_size(json_len: usize, bin_len: usize) -> Result<u32> {
    let size = 20 + json_len.next_multiple_of(4)
        + if bin_len == 0 { 0 } else { 8 + bin_len.next_multiple_of(4) };
    u32::try_from(size).with_context(|| {
        format!("GLB exceeds the {} GiB format limit; select a smaller subtree", MAX_GLB_BYTES.div_ceil(1 << 30))
    })
}

fn write_glb(file: &mut File, text: &[u8], bin: &mut Binary, size: u32) -> Result<()> {
    let text_len = text.len().next_multiple_of(4);
    for word in [0x46546c67, 2, size, text_len as u32, 0x4e4f534a] {
        file.write_all(&word.to_le_bytes())?;
    }
    file.write_all(text)?;
    file.write_all(&[b' '; 3][..text_len - text.len()])?;
    if bin.len != 0 {
        let bin_len = bin.len.next_multiple_of(4);
        file.write_all(&(bin_len as u32).to_le_bytes())?;
        file.write_all(&0x004e4942u32.to_le_bytes())?;
        bin.copy_range(0, bin.len, file)?;
        file.write_all(&[0; 3][..bin_len - bin.len])?;
    }
    Ok(())
}

fn publish(path: &Path, bytes: &[u8]) -> Result<()> {
    publish_with(path, |file| Ok(file.write_all(bytes)?))
}

fn publish_with(path: &Path, write: impl FnOnce(&mut File) -> Result<()>) -> Result<()> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    std::fs::create_dir_all(parent)?;
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let temp = path.with_extension(format!(
        "export-{}-{}.tmp",
        std::process::id(),
        NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temp)?;
    let result = (|| {
        write(&mut file)?;
        file.sync_all()?;
        Ok(std::fs::rename(&temp, path)?)
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&temp);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    struct Case(PathBuf);
    impl Case {
        fn new() -> Self {
            static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let path = std::env::temp_dir().join(format!(
                "vork-export-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            ));
            std::fs::create_dir_all(&path).unwrap();
            Self(path)
        }
        fn export(&self, scene: Value, root: Option<&str>, out: &str) -> Export {
            let file = self.0.join("scene.json");
            std::fs::write(&file, serde_json::to_vec(&scene).unwrap()).unwrap();
            Export {
                scene: file,
                out: self.0.join(out),
                root: root.map(str::to_owned),
                allow_losses: vec!["environment_lighting".into()],
                ..Default::default()
            }
        }
    }
    impl Drop for Case {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    #[test]
    fn source_texture_transforms_preserve_inherited_and_explicit_uv_sets() -> Result<()> {
        let inherited = json!({"index":0, "texCoord":1, "extensions":{
            "KHR_texture_transform":{"rotation":0.25}}});
        let mut explicit = inherited.clone();
        explicit["extensions"]["KHR_texture_transform"]["texCoord"] = json!(0);
        let source = json!({"asset":{"version":"2.0"}, "images":[{"uri":"image.png"}],
            "textures":[{"source":0}], "materials":[{"pbrMetallicRoughness":{
                "baseColorTexture":inherited, "metallicRoughnessTexture":explicit}}]});
        let doc = gltf::Gltf::from_slice(&serde_json::to_vec(&source)?)?.document;
        let exported = source_document(&doc)?;
        let pbr = &exported["materials"][0]["pbrMetallicRoughness"];
        for (name, expected) in [("baseColorTexture", None), ("metallicRoughnessTexture", Some(json!(0)))] {
            let info = &pbr[name];
            assert_eq!(info["texCoord"], 1);
            let transform = &info["extensions"]["KHR_texture_transform"];
            assert_eq!(transform["rotation"], 0.25);
            assert_eq!(transform.get("texCoord"), expected.as_ref());
        }
        Ok(())
    }

    #[test]
    fn native_chain_reaches_a_goal_parented_to_its_character() -> Result<()> {
        let c = Case::new();
        let scene = json!({"version":2,"nodes":[{"name":"actor","translation":[1,0,0],
            "children":[{"name":"hip","children":[{"name":"knee","translation":[1,0,0],
                "children":[{"name":"foot","translation":[1,0,0]}]}]},
                {"name":"mark","translation":[1,1,0]}],
            "rig":[{"ik":["hip","knee","foot"],"target":"mark"}]}]});
        let export = c.export(scene, Some("actor"), "plant.glb");
        export.run()?;
        let asset = import::open(&export.out)?;
        fn world(node: gltf::Node<'_>, parent: Mat4, name: &str) -> Option<Mat4> {
            let current = parent * Mat4::from_cols_array_2d(&node.transform().matrix());
            if node.name() == Some(name) { return Some(current); }
            node.children().find_map(|child| world(child, current, name))
        }
        let root = asset.document.scenes().next().unwrap().nodes().next().unwrap();
        let tip = world(root, Mat4::IDENTITY, "foot").context("missing exported foot")?;
        assert!(tip.w_axis.truncate().distance(Vec3::new(2.,1.,0.)) < 1e-4);
        Ok(())
    }

    fn triangle() -> Value {
        json!({"version":2,"nodes":[{"name":"parent","translation":[2,0,0],"children":[{"name":"mesh","type":"mesh","geometry":"g","translation":[0,3,0]}]}],"geometry":{"g":{"attributes":{"POSITION":"p"}}},"buffers":{"p":{"type":"vec3","data":[[0,0,0],[1,0,0],[0,1,0]]}}})
    }

    #[test]
    fn export_preserves_instanced_subtree_placements_and_shared_meshes() -> Result<()> {
        let case = Case::new();
        let mut scene = triangle();
        let mesh = scene["nodes"][0]["children"][0].take();
        scene["nodes"][0]["children"] = json!([{"name":"wrapper","children":[mesh]}]);
        scene["nodes"][0]["instances"] = json!({"attributes":{"TRANSLATION":"placements","SCALE":"scales"}});
        scene["buffers"]["placements"] = json!({"type":"vec3","data":[[10,0,0],[20,0,0],[30,0,0]]});
        scene["buffers"]["scales"] = json!({"type":"vec3","data":[[1,1,1],[1,1,1],[0,1,1]]});
        scene["nodes"].as_array_mut().unwrap().push(
            json!({"name":"independent","type":"mesh","geometry":"g"}),
        );
        fn collect(node: gltf::Node<'_>, parent: Mat4, placements: &mut Vec<[f32; 3]>) {
            let world = parent * Mat4::from_cols_array_2d(&node.transform().matrix());
            if let Some(mesh) = node.mesh() {
                assert_eq!(mesh.index(), 0);
                placements.push(world.w_axis.truncate().to_array());
            }
            for child in node.children() {
                collect(child, world, placements);
            }
        }
        for (index, root) in [Some("mesh"), Some("parent"), None].into_iter().enumerate() {
            let export = case.export(scene.clone(), root, &format!("placed-{index}.glb"));
            export.run()?;
            let asset = import::open(&export.out)?;
            assert_eq!(asset.meshes().len(), 1);
            let mut placements = Vec::new();
            for node in asset.default_scene().unwrap().nodes() {
                collect(node, Mat4::IDENTITY, &mut placements);
            }
            let mut expected = vec![[12., 3., 0.], [22., 3., 0.]];
            if root.is_none() {
                expected.push([0.; 3]);
            }
            assert_eq!(placements, expected);
        }
        case.export(scene, Some("independent"), "independent.glb").run()?;
        Ok(())
    }

    #[test]
    fn imported_scatter_reuses_meshes_and_preserves_nested_worlds() -> Result<()> {
        let case = Case::new();
        let mut prototype = triangle();
        prototype["buffers"]["p"]["data"][1] = json!([4,0,0]);
        case.export(prototype, Some("parent"), "prototype.glb").run()?;
        let mut scene = triangle();
        scene["buffers"]["placements"] = json!({"type":"vec3","data":[[10,0,0],[20,0,0]]});
        scene["nodes"].as_array_mut().unwrap().extend([
            json!({"name":"scatter","instances":{"attributes":{"TRANSLATION":"placements"}},
                "children":[{"type":"asset","name":"placed","file":"prototype.glb"}]}),
            json!({"name":"prototypes","active":false,"children":[{"type":"asset","name":"source","file":"prototype.glb"}]}),
            json!({"type":"asset","name":"single","translation":[30,0,0],"file":"prototype.glb"}),
        ]);
        let export = case.export(scene, None, "landscape.glb");
        export.run()?;
        let (doc, buffers, _) = gltf::import(&export.out)?;
        assert_eq!(doc.meshes().len(), 2);
        let mut pending: Vec<_> = doc.default_scene().unwrap().nodes().map(|n| (n, Mat4::IDENTITY)).collect();
        let mut positions = Vec::new();
        while let Some((node, parent)) = pending.pop() {
            let world = parent * Mat4::from_cols_array_2d(&node.transform().matrix());
            if let Some(mesh) = node.mesh() {
                let primitive = mesh.primitives().next().unwrap();
                let reader = primitive.reader(|b| Some(&buffers[b.index()]));
                let width = if mesh.index() == 0 { 1. } else { 4. };
                assert_eq!(reader.read_positions().unwrap().nth(1), Some([width, 0., 0.]));
                assert_eq!(primitive.material().index(), Some(mesh.index()));
                positions.push((mesh.index(), world.w_axis.truncate().to_array()));
            }
            pending.extend(node.children().map(|child| (child, world)));
        }
        positions.sort_by(|a,b| a.1[0].total_cmp(&b.1[0]));
        assert_eq!(positions, [(0,[2.,3.,0.]), (1,[12.,3.,0.]), (1,[22.,3.,0.]), (1,[32.,3.,0.])]);
        Ok(())
    }

    #[test]
    fn imported_sources_keep_their_own_textures_in_external_gltf() -> Result<()> {
        let case = Case::new();
        let mut source = triangle();
        source["buffers"]["uv"] = json!({"type":"vec2","data":[[0,0],[1,0],[0,1]]});
        source["geometry"]["g"]["attributes"]["TEXCOORD_0"] = json!("uv");
        let template = case.export(source, Some("mesh"), "template.gltf");
        template.run()?;
        let mut asset: Value = serde_json::from_slice(&std::fs::read(template.out)?)?;
        asset["textures"] = json!([{"source":0,"sampler":0}]);
        asset["samplers"] = json!([{"magFilter":9728}]);
        asset["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"] = json!({"index":0});
        let mut nodes = Vec::new();
        for (name, color) in [("red", [225u8, 0, 0]), ("green", [0, 225, 0])] {
            let image = format!("{name}.jpg");
            image::RgbImage::from_pixel(2, 2, image::Rgb(color)).save(case.0.join(&image))?;
            asset["images"] = json!([{"uri":image}]);
            let file = format!("{name}.gltf");
            std::fs::write(case.0.join(&file), serde_json::to_vec(&asset)?)?;
            nodes.push(json!({"type":"asset","name":name,"file":file}));
        }
        let export = case.export(json!({"version":2,"nodes":nodes}), None, "mixed.gltf");
        export.run()?;
        let (doc, _, images) = gltf::import(&export.out)?;
        for (channel, mesh) in doc.meshes().enumerate() {
            let texture = mesh.primitives().next().unwrap().material().pbr_metallic_roughness()
                .base_color_texture().unwrap().texture();
            assert_eq!(texture.sampler().index(), Some(channel));
            let image = texture.source();
            assert!(matches!(image.source(), gltf::image::Source::Uri { uri, .. } if uri.ends_with(".jpg")));
            assert!(images[image.index()].pixels[channel] > 220);
        }
        assert_eq!(doc.meshes().len(), 2);

        std::fs::remove_file(case.0.join("green.jpg"))?;
        let error = export.run().unwrap_err();
        assert!(format!("{error:#}").contains("green.jpg"), "{error:#}");
        Ok(())
    }

    #[test]
    fn export_checks_glb_node_budget_before_expanding_placements() {
        let child_count = 512;
        let mut nodes = vec![json!({"children": (1..=child_count).collect::<Vec<_>>()})];
        nodes.resize(child_count + 1, json!({}));
        let count = MAX_EXPORT_NODE_SAMPLES as usize / child_count + 1;
        let error = instantiate_subtree(&mut nodes, 0, vec![Mat4::IDENTITY; count])
            .expect_err("excess node count must be refused before cloning nodes");
        assert!(error.to_string().contains("select a smaller subtree"));
        assert_eq!(nodes.len(), child_count + 1);
    }

    #[test]
    fn export_source_hash_ignores_unicode_escape_spelling() -> Result<()> {
        let case = Case::new();
        let mut scene = triangle();
        scene["nodes"][0]["children"][0]["name"] = json!("café 😀");
        let export = case.export(scene.clone(), Some("café 😀"), "mesh.gltf");
        let escaped = std::fs::read(&export.scene)?;
        assert!(escaped.is_ascii());
        let escaped_hash = export.run()?["source_hash"].clone();
        // The canonical authored JSON comes first, followed by the named
        // decoded POSITION buffer in little-endian words.
        let mut expected = blake3::Hasher::new();
        expected.update(&serde_json::to_vec(&scene)?);
        expected.update(b"p");
        for value in [0f32, 0., 0., 1., 0., 0., 0., 1., 0.] {
            expected.update(&value.to_le_bytes());
        }
        assert_eq!(escaped_hash, expected.finalize().to_hex().as_str());

        let utf8 = scene.to_string();
        assert!(utf8.contains("café 😀"));
        std::fs::write(&export.scene, utf8)?;
        assert_eq!(export.run()?["source_hash"], escaped_hash);

        scene["nodes"][0]["translation"] = json!([3, 0, 0]);
        std::fs::write(&export.scene, serde_json::value_to_vec(&scene)?)?;
        assert_ne!(export.run()?["source_hash"], escaped_hash);
        Ok(())
    }

    #[test]
    fn flat_indexed_mesh_omits_implicit_white_colors() -> Result<()> {
        let c = Case::new();
        let mut scene = triangle();
        scene["geometry"]["g"]["indices"] = json!("i");
        scene["buffers"]["i"] = json!({"type":"u32","data":[0,1,2,1,3,2]});
        scene["buffers"]["p"]["data"] = json!([[0,0,0],[1,0,0],[0,1,0],[1,1,1]]);
        let e = c.export(scene, Some("mesh"), "flat.glb");
        let report = e.run()?;
        let doc = import::open(&e.out)?;
        let primitive = doc.meshes().next().unwrap().primitives().next().unwrap();
        let reader = primitive.reader(|_| doc.blob.as_deref());
        assert!(reader.read_normals().is_none());
        assert!(reader.read_colors(0).is_none());
        assert_eq!(reader.read_positions().unwrap().count(), 4);
        assert_eq!(reader.read_indices().unwrap().into_u32().collect::<Vec<_>>(), [0,1,2,1,3,2]);
        assert_eq!(report["counts"]["buffer_bytes"], 4 * 12 + 6 * 4);
        assert_eq!(report["asset_bytes"].as_u64(), Some(std::fs::metadata(&e.out)?.len()));
        Ok(())
    }

    #[test]
    fn shared_indices_and_uv_and_normal_seams_round_trip() -> Result<()> {
        let c = Case::new();
        let mut scene = triangle();
        let positions = [[0.,0.,0.], [1.,0.,0.], [0.,1.,0.], [1.,1.,0.], [0.,0.,0.]];
        let normals = [[0.,0.,1.], [0.,0.,1.], [0.,0.,1.], [0.,0.,1.], [0.,1.,0.]];
        let uvs = [[0.,0.], [1.,0.], [0.,1.], [1.,1.], [0.5,0.5]];
        let indices = [0,1,2, 1,3,2, 4,2,1];
        scene["geometry"]["g"]["indices"] = json!("i");
        scene["geometry"]["g"]["attributes"]["NORMAL"] = json!("n");
        scene["geometry"]["g"]["attributes"]["TEXCOORD_0"] = json!("uv");
        scene["buffers"]["p"]["data"] = json!(positions);
        scene["buffers"]["i"] = json!({"type":"u32","data":indices});
        scene["buffers"]["n"] = json!({"type":"vec3","data":normals});
        scene["buffers"]["uv"] = json!({"type":"vec2","data":uvs});
        let export = c.export(scene, Some("mesh"), "seams.glb");
        export.run()?;
        let doc = import::open(&export.out)?;
        let primitive = doc.meshes().next().unwrap().primitives().next().unwrap();
        let reader = primitive.reader(|_| doc.blob.as_deref());
        assert_eq!(reader.read_indices().unwrap().into_u32().collect::<Vec<_>>(), indices);
        assert_eq!(reader.read_positions().unwrap().collect::<Vec<_>>(), positions);
        assert_eq!(reader.read_normals().unwrap().collect::<Vec<_>>(), normals);
        assert_eq!(reader.read_tex_coords(0).unwrap().into_f32().collect::<Vec<_>>(), uvs);
        Ok(())
    }

    #[test]
    fn smooth_indexed_mesh_omits_explicit_white_and_keeps_nonwhite_colors() -> Result<()> {
        let c = Case::new();
        let mut scene = triangle();
        scene["geometry"]["g"]["indices"] = json!("i");
        scene["geometry"]["g"]["attributes"]["NORMAL"] = json!("n");
        scene["geometry"]["g"]["attributes"]["COLOR_0"] = json!("c");
        scene["buffers"]["i"] = json!({"type":"u32","data":[0,1,2,1,3,2]});
        scene["buffers"]["p"]["data"] = json!([[0,0,0],[1,0,0],[0,1,0],[1,1,0]]);
        scene["buffers"]["n"] = json!({"type":"vec3","data":vec![[0,0,1];4]});
        scene["buffers"]["c"] = json!({"type":"vec4","data":vec![[1,1,1,1];4]});
        let white = c.export(scene.clone(), Some("mesh"), "white.gltf");
        let white_report = white.run()?;
        let doc = import::open(&white.out)?;
        let primitive = doc.meshes().next().unwrap().primitives().next().unwrap();
        assert_eq!(primitive.attributes().count(), 2);
        assert_eq!(primitive.get(&gltf::Semantic::Positions).unwrap().count(), 4);
        assert_eq!(white_report["counts"]["buffer_bytes"], 4 * (12 + 12) + 6 * 4);
        let bin = import::buffers(&doc.document, white.out.parent(), doc.blob.clone())?;
        let reader = primitive.reader(|b| Some(&bin[b.index()]));
        assert_eq!(reader.read_indices().unwrap().into_u32().collect::<Vec<_>>(), [0,1,2,1,3,2]);

        scene["buffers"]["c"]["data"][3] = json!([1,1,1,0.5]);
        let tinted = c.export(scene, Some("mesh"), "tinted.glb");
        let tinted_report = tinted.run()?;
        let doc = import::open(&tinted.out)?;
        let primitive = doc.meshes().next().unwrap().primitives().next().unwrap();
        assert!(primitive.get(&gltf::Semantic::Colors(0)).is_none());
        let (_, color) = primitive.attributes()
            .find(|(semantic, _)| *semantic == gltf::Semantic::Extras("VORK_COLOR_0".into()))
            .context("missing nonwhite native color")?;
        let bin = doc.blob.as_deref().unwrap();
        let values = gltf::accessor::Iter::<[f32; 4]>::new(color, |_| Some(bin)).unwrap();
        assert_eq!(values.collect::<Vec<_>>(), [[1.; 4], [1.; 4], [1.; 4], [1.,1.,1.,0.5]]);
        assert_eq!(tinted_report["counts"]["buffer_bytes"], 4 * (12 + 12 + 16) + 6 * 4);
        Ok(())
    }
    #[test]
    fn curve_export_preserves_straight_and_smooth_spans() {
        let c = Case::new();
        let scene = json!({
            "version": 2,
            "nodes": [{"name":"strand","type":"mesh","geometry":"g"}],
            "geometry": {"g":{"topology":"curves","attributes":{"POSITION":"p"},
                "curve_vertex_counts":"c","widths":"w"}},
            "buffers": {
                "p":{"type":"vec3","data":[[0,0,0],[1,0,0],[1,1,0]]},
                "c":{"type":"u32","data":[3]},
                "w":{"type":"f32","data":[0.02,0.02,0.02]}
            }
        });
        let refused = c.export(scene.clone(), Some("strand"), "refused.glb");
        let error = refused.run().unwrap_err();
        assert!(format!("{error:#}").contains("curve_tessellation"), "{error:#}");
        assert!(!refused.out.exists());

        let export_curve = |basis| {
            let mut scene = scene.clone();
            if let Some(basis) = basis {
                scene["geometry"]["g"]["basis"] = json!(basis);
            }
            let mut e = c.export(scene, Some("strand"), "curve.glb");
            e.allow_losses.push("curve_tessellation".into());
            e.run().unwrap();
            let doc = import::open(&e.out).unwrap();
            let data = import::buffers(&doc.document, None, doc.blob.clone()).unwrap();
            let primitive = doc.meshes().next().unwrap().primitives().next().unwrap();
            let reader = primitive.reader(|b| Some(&data[b.index()]));
            (
                reader.read_positions().unwrap().collect::<Vec<_>>(),
                reader.read_indices().unwrap().into_u32().collect::<Vec<_>>(),
            )
        };
        let smooth = export_curve(Some("centripetal")).0;
        assert_eq!(export_curve(None).0, smooth);
        assert!(smooth.iter().any(|p| p[1] < -0.05));
        assert!(smooth.iter().any(|p| p[0] > 1.05));

        let (straight, indices) = export_curve(Some("linear"));
        assert!(straight.iter().any(|p| (p[0] - 0.5).abs() < 0.02));
        assert!(straight.iter().any(|p| (p[1] - 0.5).abs() < 0.02));
        assert!(straight.iter().all(|p| p[1] >= -0.011 && p[0] <= 1.011));

        // Weld coincident seam and cap vertices before counting incident faces.
        let points: Vec<_> = straight
            .iter()
            .map(|p| p.map(|x| (x * 1e6).round() as i32))
            .collect();
        let mut edges = BTreeMap::new();
        for triangle in indices.chunks_exact(3) {
            for (a, b) in [(0, 1), (1, 2), (2, 0)] {
                let mut edge = [points[triangle[a] as usize], points[triangle[b] as usize]];
                edge.sort();
                *edges.entry(edge).or_insert(0) += 1;
            }
        }
        let open_edges = edges.values().filter(|&&faces| faces == 1).count();
        assert_eq!(open_edges, 0, "linear elbow has boundary edges");
        assert_eq!(straight.len(), 173, "both spans must share the elbow ring");
    }

    #[test]
    fn linear_curve_export_shares_the_bend_ring() {
        let c = Case::new();
        let scene = json!({
            "version":2, "nodes":[{"name":"strand","type":"mesh","geometry":"g"}],
            "geometry":{"g":{"topology":"curves","basis":"linear","attributes":{"POSITION":"p"},
                             "curve_vertex_counts":"c","widths":"w"}},
            "buffers":{"p":{"type":"vec3","data":[[0,0,0],[1,0,0],[1,1,0]]},
                       "c":{"type":"u32","data":[3]}, "w":{"type":"f32","data":[0.2,0.2,0.2]}}
        });
        let mesh = |scene, name| {
            let mut export = c.export(scene, Some("strand"), name);
            export.allow_losses.push("curve_tessellation".into());
            export.run().unwrap();
            let doc = import::open(&export.out).unwrap();
            let data = import::buffers(&doc.document, None, doc.blob.clone()).unwrap();
            let primitive = doc.meshes().next().unwrap().primitives().next().unwrap();
            let reader = primitive.reader(|b| Some(&data[b.index()]));
            (
                reader.read_positions().unwrap().collect::<Vec<_>>(),
                reader.read_normals().unwrap().collect::<Vec<_>>(),
                reader.read_tex_coords(0).unwrap().into_f32().collect::<Vec<_>>(),
                reader.read_indices().unwrap().into_u32().collect::<Vec<_>>(),
            )
        };
        let (positions, normals, uvs, indices) = mesh(scene.clone(), "bend.glb");
        let mut edges = std::collections::BTreeMap::new();
        for face in indices.chunks_exact(3) {
            for (a, b) in [(face[0], face[1]), (face[1], face[2]), (face[2], face[0])] {
                if uvs[a as usize][1] == 0.5 && uvs[b as usize][1] == 0.5 {
                    *edges.entry((a.min(b), a.max(b))).or_insert(0) += 1;
                }
            }
        }
        assert_eq!(edges.len(), 8, "the bend must have one ring: {edges:?}");
        assert!(edges.values().all(|&faces| faces == 2), "{edges:?}");
        for ((position, normal), uv) in positions.into_iter().zip(normals).zip(uvs) {
            if uv[1] == 0.5 {
                assert!((position[0] - 1. + position[1]).abs() < 1e-6, "{position:?}");
                assert!((normal[0] + normal[1]).abs() < 1e-6, "{normal:?}");
            }
        }

        let mut straight = scene;
        straight["buffers"]["p"]["data"][2] = json!([2, 0, 0]);
        let (positions, normals, uvs, indices) = mesh(straight.clone(), "straight.glb");
        // Analytic straight cylinder, with 16 longitudinal steps, eight sides
        // and two end disks. UVs determine where each triangle corner belongs.
        assert_eq!(indices.len() / 3, 16 * 8 * 2 + 2 * 8);
        for i in indices {
            let i = i as usize;
            let [angle, along] = uvs[i];
            let (sine, cosine) = ((angle % 1.) * std::f32::consts::TAU).sin_cos();
            let radial = Vec3::new(0., cosine, sine);
            let center = Vec3::new(2. * along, 0., 0.);
            let p = Vec3::from_array(positions[i]);
            let n = Vec3::from_array(normals[i]);
            if n.x.abs() > 0.5 {
                assert_eq!(n, if along == 0. { Vec3::NEG_X } else { Vec3::X });
                assert!(p.distance(center) < 1e-6 || p.distance(center + 0.1 * radial) < 1e-6);
            } else {
                assert!(p.distance(center + 0.1 * radial) < 1e-6 && n.distance(radial) < 1e-6);
            }
        }

        straight["buffers"]["p"]["data"] = json!([[8388608, 0, 0], [8388609, 0, 0], [8388610, 0, 0]]);
        let (_, normals, uvs, _) = mesh(straight, "rounded-handles.glb");
        let joint: Vec<_> = normals.iter().zip(uvs).filter(|(_, uv)| uv[1] == 0.5).collect();
        assert_eq!(joint.len(), 9);
        for (normal, _) in joint {
            assert!(normal[0].abs() < 1e-6, "{normal:?}");
        }
    }

    fn moving_skin() -> Value {
        let mut scene = triangle();
        scene["render"] = json!({"fps":"24000/1001","duration":2});
        scene["nodes"]
            .as_array_mut()
            .unwrap()
            .push(json!({"name":"joint","translation":[0,0,0]}));
        scene["nodes"][0]["children"][0]["skin"] =
            json!({"joints":["joint"],"inverse_bind_matrices":"ibm"});
        scene["buffers"]["ibm"] = json!({"type":"mat4","data":[[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]]});
        scene["buffers"]["j"] = json!({"type":"uvec4","data":[[0,0,0,0],[0,0,0,0],[0,0,0,0]]});
        scene["buffers"]["w"] = json!({"type":"vec4","data":[[1,0,0,0],[1,0,0,0],[1,0,0,0]]});
        scene["geometry"]["g"]["attributes"]["JOINTS_0"] = json!("j");
        scene["geometry"]["g"]["attributes"]["WEIGHTS_0"] = json!("w");
        scene["animation"] = json!([{"tracks":[{"path":["nodes","joint","translation"],"keys":[[0,[0,0,0]],[2,[2,0,0]]]}]}]);
        scene
    }
    #[test]
    fn curve_size_preflight_counts_encoded_attributes_and_prior_bytes() {
        let scene: Scene = v2::from_test_value(triangle()).unwrap();
        let source = &scene.geometry["g"];
        // White contributes no color stream. The curve mesh writes position,
        // normal and two UV sets, plus a separate stream of u32 indices.
        let vertex_bytes = (3 + 3 + 2 + 2) * size_of::<f32>() as u64;
        let limit = MAX_GLB_BYTES as u64;
        for (prefix, indices) in [(5_usize, vec![0, 1, 2]), (139, vec![0, 1, 2, 2, 1, 0])] {
            let mut writer = Writer::default();
            writer.view(&vec![0; prefix], None).unwrap();
            let index_count = indices.len() as u64;
            let index_bytes = index_count * size_of::<u32>() as u64;
            let geometry = geometry::Geometry::new(
                vec![
                    Vertex {
                        NORMAL: [0., 0., 1.],
                        COLOR_0: [1.; 4],
                        ..Vertex::zeroed()
                    };
                    3
                ],
                indices,
                crate::curves::EXPORT_UV_SETS,
            );
            let predicted = writer.curve_mesh_end(source, 3, index_count);
            writer.encode_geometry(source, &geometry, true).unwrap();
            assert_eq!(predicted, writer.bin.len as u64);
            assert_eq!(predicted, prefix.next_multiple_of(4) as u64 + 3 * vertex_bytes + index_bytes);

            // The next mesh has to fit after the existing payload and with its indices.
            let remaining = limit - writer.bin.len as u64 - index_bytes;
            let fits = remaining / vertex_bytes;
            assert!(writer.curve_mesh_end(source, fits, index_count) <= limit);
            assert!(writer.curve_mesh_end(source, fits + 1, index_count) > limit);
        }
    }

    #[test]
    fn skin_clip_keeps_rest_vertices_bindings_and_external_joint() {
        let c = Case::new();
        let mut e = c.export(moving_skin(), Some("mesh"), "skin.glb");
        e.frame_start = Some(12);
        e.frame_end = Some(24);
        e.allow_losses.push("animation_resampling".into());
        e.run().unwrap();
        let file = import::open(&e.out).unwrap();
        let data = import::buffers(&file.document, e.out.parent(), file.blob.clone()).unwrap();
        let skin = file.skins().next().unwrap();
        assert_eq!(
            skin.joints().map(|j| j.name().unwrap()).collect::<Vec<_>>(),
            ["joint"]
        );
        assert_eq!(
            skin.reader(|b| Some(&data[b.index()]))
                .read_inverse_bind_matrices()
                .unwrap()
                .next()
                .unwrap(),
            Mat4::IDENTITY.to_cols_array_2d()
        );
        let primitive = file.meshes().next().unwrap().primitives().next().unwrap();
        let reader = primitive.reader(|b| Some(&data[b.index()]));
        assert_eq!(
            reader.read_positions().unwrap().collect::<Vec<_>>(),
            [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]
        );
        assert_eq!(
            reader
                .read_weights(0)
                .unwrap()
                .into_f32()
                .collect::<Vec<_>>(),
            vec![[1., 0., 0., 0.]; 3]
        );
        let channel = file.animations().next().unwrap().channels().next().unwrap();
        let reader = channel.reader(|b| Some(&data[b.index()]));
        let times: Vec<_> = reader.read_inputs().unwrap().collect();
        assert_eq!(times.len(), 13);
        assert_eq!(times[0], 0.);
        assert!((times[12] - 0.5005).abs() < 1e-6);
        let gltf::animation::util::ReadOutputs::Translations(values) =
            reader.read_outputs().unwrap()
        else {
            panic!()
        };
        let values: Vec<_> = values.collect();
        assert!((values[0][0] - 0.5005).abs() < 1e-6);
        assert!((values[12][0] - 1.001).abs() < 1e-6);
    }
    #[test]
    fn native_skin_clip_qualifies_payload_and_keeps_hidden_dependency_tracks() {
        for hidden_ancestor in [false, true] {
            let c = Case::new();
            let mut scene = moving_skin();
            let joint = &mut scene["nodes"][1];
            if hidden_ancestor {
                let joint = joint.take();
                scene["nodes"][1] = json!({"name":"rig","visible":false,"children":[joint]});
            } else {
                joint["animation"] = json!([{"tracks":[
                    {"path":["visible"],"keys":[[0,true],[1,false]]}
                ]}]);
            }
            let mut e = c.export(scene, Some("mesh"), "skin.glb");
            e.frame_end = Some(36);
            e.allow_losses.push("animation_resampling".into());
            let report = e.run().unwrap();
            assert_eq!(report["counts"]["meshes"], 1);
            let file = import::open(&e.out).unwrap();
            let joint = file.skins().next().unwrap().joints().next().unwrap();
            assert_eq!(joint.name(), Some("joint"));
            let channel = file
                .animations()
                .next()
                .unwrap()
                .channels()
                .find(|channel| {
                    channel.target().node().index() == joint.index()
                        && channel.target().property() == gltf::animation::Property::Translation
                })
                .unwrap();
            let data = import::buffers(&file.document, e.out.parent(), file.blob.clone()).unwrap();
            let reader = channel.reader(|b| Some(&data[b.index()]));
            let gltf::animation::util::ReadOutputs::Translations(values) =
                reader.read_outputs().unwrap()
            else {
                panic!("joint translation channel has the wrong output");
            };
            let values: Vec<_> = values.collect();
            assert_eq!(values.len(), 37);
            assert_eq!(values[0], [0., 0., 0.]);
            assert!((values[36][0] - 1.5015).abs() < 1e-6);

            e.root = Some("joint".into());
            if !hidden_ancestor {
                e.out = c.0.join("visible-joint.glb");
                e.frame_end = Some(12);
                e.run().unwrap();
                e.frame_end = Some(36);
            }
            e.out = c.0.join("hidden-joint.glb");
            let error = e.run().unwrap_err();
            let report: Value =
                serde_json::from_slice(&std::fs::read(e.out.with_extension("export.json")).unwrap())
                    .unwrap();
            assert!(
                report["issues"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|issue| issue["code"] == "visibility" && issue["source"] == "joint"),
                "{error:#}"
            );
        }
    }

    #[test]
    fn external_skin_ancestors_contribute_only_transforms() {
        let c = Case::new();
        let mut scene = moving_skin();
        // The mesh's parent is also a joint ancestor. Its separate geometry is
        // outside the selected subtree, and must not be exported or evaluated.
        scene["nodes"][0]["type"] = json!("mesh");
        scene["nodes"][0]["geometry"] = json!("unrelated");
        scene["geometry"]["unrelated"] =
            json!({"topology":"points","attributes":{"POSITION":"p"},"widths":"widths"});
        scene["buffers"]["widths"] = json!({"type":"f32","data":[0.1,0.1,0.1]});
        let joint = scene["nodes"].as_array_mut().unwrap().pop().unwrap();
        scene["nodes"][0]["children"]
            .as_array_mut()
            .unwrap()
            .push(joint);
        let mut e = c.export(scene, Some("mesh"), "skin.glb");
        e.frame_end = Some(24);
        e.allow_losses.push("animation_resampling".into());
        let report = e.run().unwrap();
        assert_eq!(report["counts"]["meshes"], 1);
        let file = import::open(&e.out).unwrap();
        let parent = file.nodes().find(|n| n.name() == Some("parent")).unwrap();
        assert!(parent.mesh().is_none());
        assert_eq!(parent.transform().decomposed().0, [2., 0., 0.]);
        assert_eq!(
            file.skins().next().unwrap().joints().next().unwrap().name(),
            Some("joint")
        );
    }
    #[test]
    fn zero_scale_instances_remain_hidden_and_meshes_remain_shared() {
        let c = Case::new();
        let mut scene = triangle();
        scene["nodes"][0]["children"][0]["instances"] = json!({"attributes":{"SCALE":"scales"}});
        scene["buffers"]["scales"] = json!({"type":"vec3","data":[[1,1,1],[0,1,1],[-1,2,1]]});
        let e = c.export(scene, None, "instances.glb");
        e.run().unwrap();
        let file = import::open(&e.out).unwrap();
        assert_eq!(file.meshes().len(), 1);
        let nodes: Vec<_> = file.nodes().filter(|n| n.mesh().is_some()).collect();
        assert_eq!(nodes.len(), 2);
        assert_eq!(nodes[0].transform().decomposed().2, [1., 1., 1.]);
        assert_eq!(nodes[1].transform().decomposed().2, [-1., 2., 1.]);
    }
    #[test]
    fn skinned_flat_shading_does_not_freeze_rest_pose_normals() {
        let c = Case::new();
        let mut e = c.export(moving_skin(), None, "flat.glb");
        e.frame_end = Some(24);
        e.run().unwrap();
        let file = import::open(&e.out).unwrap();
        let primitive = file.meshes().next().unwrap().primitives().next().unwrap();
        assert!(primitive.get(&gltf::Semantic::Normals).is_none());
        assert!(primitive.get(&gltf::Semantic::Joints(0)).is_some());
    }
    #[test]
    fn step_clip_retains_off_frame_jump_and_needs_no_approximation_permission() {
        let c = Case::new();
        let mut scene = triangle();
        scene["animation"] = json!([{"tracks":[{"path":["nodes","mesh","translation"],"interpolation":"STEP","keys":[[0,[0,0,0]],[0.37,[2,0,0]],[1,[3,0,0]]]}]}]);
        let mut e = c.export(scene, None, "step.glb");
        e.frame_end = Some(24);
        let report = e.run().unwrap();
        assert!(
            !report["issues"]
                .as_array()
                .unwrap()
                .iter()
                .any(|i| i["code"] == "animation_resampling")
        );
        let file = import::open(&e.out).unwrap();
        let data = import::buffers(&file.document, e.out.parent(), file.blob.clone()).unwrap();
        let channel = file.animations().next().unwrap().channels().next().unwrap();
        assert_eq!(
            channel.sampler().interpolation(),
            gltf::animation::Interpolation::Step
        );
        let reader = channel.reader(|b| Some(&data[b.index()]));
        let times: Vec<_> = reader.read_inputs().unwrap().collect();
        let gltf::animation::util::ReadOutputs::Translations(values) =
            reader.read_outputs().unwrap()
        else {
            panic!()
        };
        let values: Vec<_> = values.collect();
        let at = times
            .iter()
            .position(|t| *t == 0.37_f32.next_down())
            .unwrap();
        assert_eq!(values[at - 1], [0., 0., 0.]);
        assert_eq!(values[at], [2., 0., 0.]);
    }
    #[test]
    fn animation_range_conflicts_and_budget_fail_before_publication() {
        for (start, end, at) in [
            (5, 4, None),
            (0, 24, Some(vork_time::Clock::from(0.))),
            (0, MAX_EXPORT_ANIMATION_SAMPLES, None),
        ] {
            let c = Case::new();
            let mut e = c.export(triangle(), None, "a.glb");
            e.frame_start = Some(start);
            e.frame_end = Some(end);
            e.at = at;
            assert!(e.run().is_err());
            assert!(!e.out.exists());
        }
    }
    /// `--out` naming the asset the scene imports, by its own name or another spelling
    /// of it, refuses before anything is written; the asset and the folder are unchanged.
    #[test]
    fn export_refuses_to_replace_the_scene_s_own_asset() -> Result<()> {
        let c = Case::new();
        let box_scene = json!({"version":2,"nodes":[{"type":"mesh","name":"box","geometry":{"std":"box","size":[1,1,1]}}]});
        std::fs::create_dir_all(c.0.join("models"))?;
        c.export(box_scene.clone(), Some("box"), "models/Fox.glb").run()?;
        let fox = std::fs::read(c.0.join("models/Fox.glb"))?;
        let scene = json!({"version":2,"nodes":[
            {"type":"asset","name":"fox","file":"models/Fox.glb"},
            {"type":"mesh","name":"box","geometry":{"std":"box","size":[2,2,2]}}]});
        #[cfg(unix)]
        std::os::unix::fs::symlink(c.0.join("models/Fox.glb"), c.0.join("link.glb"))?;
        let mut outs = vec!["models/Fox.glb", "models/../models/Fox.glb"];
        if cfg!(unix) { outs.push("link.glb"); }
        let listing = || -> Vec<_> {
            let mut names: Vec<_> = [&c.0, &c.0.join("models")].into_iter()
                .flat_map(|dir| std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path())).collect();
            names.sort();
            names.into_iter().filter(|p| p.is_file()).map(|p| (std::fs::read(&p).unwrap(), p)).collect()
        };
        for out in outs {
            let before = listing();
            let error = format!("{:#}", c.export(scene.clone(), Some("box"), out).run().unwrap_err());
            assert!(error.contains("output conflict") && error.contains("that the scene reads"), "{out}: {error}");
            assert_eq!(std::fs::read(c.0.join("models/Fox.glb"))?, fox, "{out}");
            // The scene file is rewritten by the harness each time; nothing else changes.
            let unchanged = |files: Vec<(Vec<u8>, PathBuf)>| -> Vec<_> { files.into_iter().filter(|(_, p)| !p.ends_with("scene.json")).collect() };
            assert_eq!(unchanged(listing()), unchanged(before), "{out}");
        }
        Ok(())
    }
    /// Audit 391-1: a scene whose name is its export's report path
    /// (`shot.export.json` for `--out shot.glb`) is never overwritten by the failure
    /// report of an export that fails before admission: malformed JSON, a failed
    /// geometry expansion, a document that is not a scene, under other name shapes.
    /// The failure is returned and nothing is written.
    #[test]
    fn failed_export_never_writes_its_report_over_the_scene() -> Result<()> {
        let c = Case::new();
        let unexpandable = serde_json::to_vec(&json!({"version":2,"geometry":{"g":{"geo":"cube"}},
            "nodes":[{"type":"mesh","name":"m","geometry":"g"}]}))?;
        let cases: [(&str, &str, &[u8]); 3] = [
            ("shot.export.json", "shot.glb", b"{\"version\":2,\"nodes\":["),
            ("take.export.json", "take.gltf", &unexpandable),
            ("sub/v1.final.export.json", "sub/v1.final.glb", b"{}"),
        ];
        for (scene, out, bytes) in cases {
            let scene = c.0.join(scene);
            std::fs::create_dir_all(scene.parent().unwrap())?;
            std::fs::write(&scene, bytes)?;
            let export = Export { scene: scene.clone(), out: c.0.join(out), ..Default::default() };
            assert_eq!(export.out.with_extension("export.json"), scene);
            assert!(export.run().is_err(), "{out}");
            assert_eq!(std::fs::read(&scene)?, bytes, "{out}: the scene is unchanged");
            assert!(!export.out.exists(), "{out}");
        }
        // Before admission no report is written anywhere, even where it would not be
        // the scene: the destination has not been checked against the scene's inputs.
        let scene = c.0.join("broken.json");
        std::fs::write(&scene, b"not json")?;
        let export = Export { scene, out: c.0.join("broken.glb"), ..Default::default() };
        assert!(export.run().is_err());
        assert!(!export.out.with_extension("export.json").exists() && !export.out.exists());
        // A valid scene at the report path is refused as an output conflict.
        let scene = c.0.join("valid.export.json");
        let text = serde_json::to_vec(&triangle())?;
        std::fs::write(&scene, &text)?;
        let error = Export { scene: scene.clone(), out: c.0.join("valid.glb"), ..Default::default() }.run().unwrap_err();
        assert!(format!("{error:#}").contains("that the scene reads"), "{error:#}");
        assert_eq!(std::fs::read(&scene)?, text);
        Ok(())
    }

    /// Audit 391-2: a model whose literal name has a frame field (`model%d.glb`,
    /// `fox%04d.glb`) is a model, not a sequence: an export to that path is refused and
    /// the model is unchanged.
    #[test]
    fn export_refuses_to_replace_a_model_named_like_a_sequence() -> Result<()> {
        for name in ["model%d.glb", "fox%04d.glb"] {
            let c = Case::new();
            let box_scene = json!({"version":2,"nodes":[{"type":"mesh","name":"box","geometry":{"std":"box","size":[1,1,1]}}]});
            c.export(box_scene, Some("box"), name).run()?;
            let model = std::fs::read(c.0.join(name))?;
            let scene = json!({"version":2,"nodes":[
                {"type":"asset","name":"m","file":name},
                {"type":"mesh","name":"box","geometry":{"std":"box","size":[2,2,2]}}]});
            let error = format!("{:#}", c.export(scene, Some("box"), name).run().unwrap_err());
            assert!(error.contains("output conflict") && error.contains("that the scene reads"), "{name}: {error}");
            assert_eq!(std::fs::read(c.0.join(name))?, model, "{name}");
        }
        Ok(())
    }

    /// A file the scene reads only through an animation key is an input like any
    /// other: admission takes the scene's inputs from the one resource traversal
    /// (`Scene::resource_paths`), which follows keyed tracks. Here the report path
    /// (`shot.export.json`) is the actual file behind a keyed font run, a keyed font
    /// track, and a frame of an image sequence that only a keyed run fill samples. The export would fail
    /// after admission (frame end before frame start) and publish its report; it is
    /// refused as an output conflict instead, and the file is unchanged.
    #[cfg(unix)]
    #[test]
    fn failed_export_never_writes_its_report_over_a_keyed_input() -> Result<()> {
        let keyed = |track: Value| json!({"version":2,"composition":{"space":"2d"},"nodes":[
            {"type":"text","name":"label","content":"A","font":"base.ttf"}],
            "animation":[{"tracks":[track]}]});
        let run = |run: Value| keyed(json!({"path":["nodes","label","content"],"keys":[[0,"A"],[1,[run]]]}));
        let cases = [
            ("caption.ttf", run(json!({"content":"B","font":"caption.ttf"}))),
            ("title.ttf", keyed(json!({"path":["nodes","label","font"],"keys":[[0,"base.ttf"],[1,["title.ttf","base.ttf"]]]}))),
            ("tex/seq0001.png", run(json!({"content":"B","fill":{"material":{"program":"std/openpbr",
                "inputs":{"base_color":{"image":{"file":"tex/seq%04d.png"}}}}}}))),
        ];
        let mut failures = Vec::new();
        for (link, scene) in cases {
            let c = Case::new();
            let actual = c.0.join("shot.export.json");
            let bytes = b"the font or frame the scene reads";
            std::fs::write(&actual, bytes)?;
            std::fs::create_dir_all(c.0.join(link).parent().unwrap())?;
            std::os::unix::fs::symlink(&actual, c.0.join(link))?;
            let mut export = c.export(scene, None, "shot.glb");
            export.frame_start = Some(2);
            export.frame_end = Some(1);
            let error = format!("{:#}", export.run().unwrap_err());
            if std::fs::read(&actual)? != bytes { failures.push(format!("{link}: overwritten by the report ({error})")); }
            else if !(error.contains("output conflict") && error.contains("that the scene reads")) { failures.push(format!("{link}: {error}")); }
            assert!(!export.out.exists(), "{link}");
        }
        assert!(failures.is_empty(), "{failures:#?}");
        Ok(())
    }

    /// A file an imported asset reads beside itself is a scene input: a failure report
    /// is never published over a glTF's external buffer or image, under its own name,
    /// from an asset node without an extension, or through a link from the asset's
    /// directory.
    #[test]
    fn failed_export_never_writes_its_report_over_an_asset_dependency() -> Result<()> {
        let bytes = b"the buffer or image the model reads";
        #[allow(unused_mut)]
        let mut cases = vec![
            ("model.gltf", json!({"buffers":[{"uri":"shot.export.json","byteLength":bytes.len()}]}), None),
            ("model.gltf", json!({"images":[{"uri":"shot.export.json"}]}), None),
            ("model", json!({"buffers":[{"uri":"shot.export.json","byteLength":bytes.len()}]}), None),
        ];
        #[cfg(unix)]
        cases.push(("models/fox.gltf", json!({"buffers":[{"uri":"fox.bin","byteLength":bytes.len()}]}), Some("models/fox.bin")));
        let mut failures = Vec::new();
        for (model, gltf, link) in cases {
            let c = Case::new();
            let actual = c.0.join("shot.export.json");
            std::fs::write(&actual, bytes)?;
            let mut gltf = gltf;
            gltf["asset"] = json!({"version":"2.0"});
            std::fs::create_dir_all(c.0.join(model).parent().unwrap())?;
            std::fs::write(c.0.join(model), serde_json::to_vec(&gltf)?)?;
            #[cfg(unix)]
            if let Some(link) = link { std::os::unix::fs::symlink(&actual, c.0.join(link))?; }
            #[cfg(not(unix))]
            let _: Option<&str> = link;
            let scene = json!({"version":2,"nodes":[{"type":"asset","name":"fox","file":model}]});
            let mut export = c.export(scene, None, "shot.glb");
            export.frame_start = Some(2);
            export.frame_end = Some(1);
            let error = format!("{:#}", export.run().unwrap_err());
            let case = format!("{model} {gltf}");
            if std::fs::read(&actual)? != bytes { failures.push(format!("{case}: overwritten by the report ({error})")); }
            else if !(error.contains("output conflict") && error.contains("that the scene reads")) { failures.push(format!("{case}: {error}")); }
            assert!(!export.out.exists(), "{case}");
        }
        assert!(failures.is_empty(), "{failures:#?}");
        Ok(())
    }

    /// Only asset and clip slots are read as models: a raw geometry buffer named
    /// `positions.glb` exports as the buffer it is.
    #[test]
    fn a_buffer_named_like_a_model_is_not_read_as_one() -> Result<()> {
        let c = Case::new();
        let words: Vec<u8> = [0f32, 0., 0., 1., 0., 0., 0., 1., 0.].iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(c.0.join("positions.glb"), words)?;
        let mut scene = triangle();
        scene["buffers"]["p"] = json!({"type":"vec3","file":"positions.glb","count":3});
        let report = c.export(scene, Some("mesh"), "a.glb").run()?;
        assert_eq!(report["counts"]["meshes"], 1);
        Ok(())
    }

    #[test]
    fn animation_refusal_preserves_previous_asset() {
        let c = Case::new();
        let mut scene = moving_skin();
        scene["animation"][0]["tracks"]
            .as_array_mut()
            .unwrap()
            .push(json!({"path":["nodes","mesh","visible"],"keys":[[0,true],[1,false]]}));
        let mut e = c.export(scene, None, "a.glb");
        e.frame_end = Some(24);
        e.allow_losses.push("animation_resampling".into());
        std::fs::write(&e.out, b"previous").unwrap();
        assert!(format!("{:#}", e.run().unwrap_err()).contains("cannot animate"));
        assert_eq!(std::fs::read(e.out).unwrap(), b"previous");
    }
    #[test]
    fn skin_rejects_nonunit_weights_and_extra_influences() {
        for extra in [false, true] {
            let c = Case::new();
            let mut scene = moving_skin();
            if extra {
                scene["geometry"]["g"]["attributes"]["WEIGHTS_1"] = json!("w");
            } else {
                scene["buffers"]["w"]["data"][0] = json!([0.5, 0, 0, 0]);
            }
            let mut e = c.export(scene, None, "a.glb");
            e.frame_end = Some(24);
            e.allow_losses.push("animation_resampling".into());
            assert!(e.run().is_err());
            assert!(!e.out.exists());
        }
    }
    #[test]
    fn analytic_triangle_subtree_preserves_world_placement_and_flat_shading() {
        let c = Case::new();
        let e = c.export(triangle(), Some("mesh"), "a.glb");
        let report = e.run().unwrap();
        assert_eq!(report["counts"]["meshes"], 1);
        let doc = import::open(&e.out).unwrap();
        let data = import::buffers(&doc.document, None, doc.blob.clone()).unwrap();
        let node = doc.nodes().next().unwrap();
        assert_eq!(node.transform().decomposed().0, [2., 3., 0.]);
        let primitive = doc.meshes().next().unwrap().primitives().next().unwrap();
        let reader = primitive.reader(|b| Some(&data[b.index()]));
        assert_eq!(
            reader.read_positions().unwrap().collect::<Vec<_>>(),
            vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]
        );
        assert!(reader.read_normals().is_none());
        assert_eq!(
            reader
                .read_indices()
                .unwrap()
                .into_u32()
                .collect::<Vec<_>>(),
            vec![0, 1, 2]
        );
        let first = std::fs::read(&e.out).unwrap();
        e.run().unwrap();
        assert_eq!(std::fs::read(&e.out).unwrap(), first);
    }
    #[test]
    fn shared_mesh_and_mirrored_node_keep_geometry_local() {
        let c = Case::new();
        let mut scene = triangle();
        scene["nodes"][0]["children"]
            .as_array_mut()
            .unwrap()
            .push(json!({"name":"mirror","type":"mesh","geometry":"g","scale":[-1,2,1]}));
        let e = c.export(scene, None, "a.glb");
        e.run().unwrap();
        let doc = import::open(&e.out).unwrap();
        assert_eq!(doc.meshes().len(), 1);
        assert_eq!(doc.nodes().filter(|n| n.mesh().is_some()).count(), 2);
        let node = doc.nodes().find(|n| n.name() == Some("mirror")).unwrap();
        assert_eq!(node.transform().decomposed().2, [-1., 2., 1.]);
    }
    #[test]
    fn twelve_finishes_store_one_geometry_payload() {
        let c = Case::new();
        let mut scene = json!({
            "version": 2,
            "buffers": {"p":{"type":"vec3","data":[[0,0,0],[1,0,0],[0,1,0]]}},
            "geometry": {"panel":{"attributes":{"POSITION":"p"}}},
            "materials": {}, "nodes": []
        });
        for i in 0..12 {
            let name = format!("finish-{i}");
            scene["materials"][&name] = json!({"inputs":{"base_color":[i as f32 / 11.,0,1]}});
            scene["nodes"].as_array_mut().unwrap().push(json!({
                "type":"mesh","name":name,"geometry":"panel","materials":[name],"translation":[i,0,0]
            }));
        }
        let export = c.export(scene.clone(), None, "twelve.glb");
        let report = export.run().unwrap();
        scene["nodes"].as_array_mut().unwrap().truncate(1);
        let one = c.export(scene, None, "one.glb").run().unwrap();
        assert_eq!(report["counts"]["buffer_bytes"], one["counts"]["buffer_bytes"]);
        let doc = import::open(&export.out).unwrap();
        assert_eq!(doc.meshes().len(), 12);
        for node in doc.nodes().filter(|n| n.mesh().is_some()) {
            let prim = node.mesh().unwrap().primitives().next().unwrap();
            assert_eq!(prim.material().name(), node.name());
        }
    }

    #[test]
    fn material_variants_share_geometry_and_keep_each_range_binding() {
        let c = Case::new();
        let mut scene = json!({
            "version": 2,
            "buffers": {"p":{"type":"vec3","data":[
                [0,0,0],[1,0,0],[0,1,0], [1,0,0],[1,1,0],[0,1,0]
            ]}},
            "geometry": {"panel":{"attributes":{"POSITION":"p"},"material_ranges":[
                {"start":0,"count":3,"material_index":1},
                {"start":3,"count":3,"material_index":0}
            ]}},
            "materials": {"red":{"inputs":{"base_color":[1,0,0]}},
                          "blue":{"inputs":{"base_color":[0,0,1]}}},
            "nodes":[{"type":"mesh","name":"plain","geometry":"panel","materials":[]}]
        });
        let control = c.export(scene.clone(), None, "control.glb").run().unwrap();
        let nodes = scene["nodes"].as_array_mut().unwrap();
        nodes.push(
            json!({"type":"mesh","name":"striped","geometry":"panel","materials":["red","blue"]}),
        );
        nodes.push(json!({"type":"mesh","name":"repeat","geometry":"panel","materials":["red","blue"],"translation":[2,0,0]}));
        nodes.push(json!({"type":"mesh","name":"swapped","geometry":"panel","materials":["blue","red","red"]}));
        for out in ["panels.glb", "panels.gltf"] {
            let export = c.export(scene.clone(), None, out);
            let report = export.run().unwrap();
            let doc = import::open(&export.out).unwrap();
            assert_eq!(doc.meshes().len(), 3);
            let mesh = |name| {
                doc.nodes()
                    .find(|n| n.name() == Some(name))
                    .unwrap()
                    .mesh()
                    .unwrap()
            };
            assert_eq!(mesh("repeat").index(), mesh("striped").index());
            let plain = mesh("plain");
            for (name, expected) in [
                ("plain", ["<default>", "<default>"]),
                ("striped", ["blue", "red"]),
                ("swapped", ["red", "blue"]),
            ] {
                let mesh = mesh(name);
                assert_eq!(mesh.primitives().len(), 2);
                for ((p, original), material) in
                    mesh.primitives().zip(plain.primitives()).zip(expected)
                {
                    assert_eq!(p.material().name(), Some(material));
                    assert_eq!(
                        p.indices().unwrap().index(),
                        original.indices().unwrap().index()
                    );
                    assert!(
                        p.attributes()
                            .map(|(sem, a)| (sem, a.index()))
                            .eq(original.attributes().map(|(sem, a)| (sem, a.index())))
                    );
                }
            }
            assert_eq!(
                report["counts"]["buffer_bytes"],
                control["counts"]["buffer_bytes"]
            );
            assert_eq!(report["counts"]["vertices"], 18);
            assert_eq!(report["counts"]["triangles"], 6);
        }

        // The imported snapshot counts shared positions once per mesh definition too.
        let snapshot = json!({"version":2,"nodes":[{"type":"asset","name":"panels","file":"panels.glb"}]});
        let report = c.export(snapshot, Some("panels"), "snapshot.glb").run().unwrap();
        assert_eq!(report["counts"]["vertices"], 18);
        assert_eq!(report["counts"]["triangles"], 6);

        // An independent authored geometry still owns its accessors.
        scene["geometry"]["other"] = scene["geometry"]["panel"].clone();
        scene["nodes"][1]["geometry"] = json!("other");
        let export = c.export(scene, None, "independent.glb");
        export.run().unwrap();
        let doc = import::open(&export.out).unwrap();
        let position = |name| {
            doc.nodes()
                .find(|n| n.name() == Some(name))
                .unwrap()
                .mesh()
                .unwrap()
                .primitives()
                .next()
                .unwrap()
                .get(&gltf::Semantic::Positions)
                .unwrap()
                .index()
        };
        assert_ne!(position("plain"), position("striped"));
    }

    #[test]
    fn skin_attributes_follow_the_skin_on_each_material_variant() {
        let c = Case::new();
        let mut scene = moving_skin();
        scene["materials"] = json!({"other": {}});
        scene["geometry"]["rigid"] = json!({"attributes":{"POSITION":"p"}});
        let mut variant = scene["nodes"][0]["children"][0].clone();
        variant["name"] = json!("variant");
        variant["materials"] = json!(["other"]);
        scene["nodes"].as_array_mut().unwrap().extend([
            json!({"type":"mesh","name":"rigid","geometry":"rigid"}),
            variant,
        ]);
        let mut export = c.export(scene, None, "mixed.glb");
        export.frame_end = Some(2);
        export.run().unwrap();
        let doc = import::open(&export.out).unwrap();
        assert_eq!(doc.nodes().filter(|n| n.skin().is_some()).count(), 2);
        for node in doc.nodes().filter(|n| n.mesh().is_some()) {
            let primitive = node.mesh().unwrap().primitives().next().unwrap();
            assert_eq!(
                primitive.get(&gltf::Semantic::Joints(0)).is_some(),
                node.skin().is_some()
            );
            assert_eq!(
                primitive.get(&gltf::Semantic::Weights(0)).is_some(),
                node.skin().is_some()
            );
            assert!(primitive.get(&gltf::Semantic::Normals).is_none());
        }
    }

    #[test]
    fn unsupported_shader_never_overwrites_an_existing_asset() {
        let c = Case::new();
        let mut scene = triangle();
        scene["materials"] = json!({"m":{"program":"std/hair"}});
        scene["nodes"][0]["children"][0]["materials"] = json!(["m"]);
        let e = c.export(scene, None, "a.glb");
        std::fs::write(&e.out, b"previous asset").unwrap();
        assert!(e.run().is_err());
        assert_eq!(std::fs::read(&e.out).unwrap(), b"previous asset");
        let report: Value =
            serde_json::from_slice(&std::fs::read(e.out.with_extension("export.json")).unwrap())
                .unwrap();
        assert_eq!(report["status"], "failed");
        assert!(
            report["issues"]
                .as_array()
                .unwrap()
                .iter()
                .any(|i| i["code"] == "material_program")
        );
    }
    #[test]
    fn exporting_another_asset_keeps_an_edited_external_buffer() -> Result<()> {
        let case = Case::new();
        let first = case.export(triangle(), None, "first.gltf");
        first.run()?;
        let document: Value = serde_json::from_slice(&std::fs::read(&first.out)?)?;
        let buffer = case.0.join(document["buffers"][0]["uri"].as_str().unwrap());
        std::fs::write(&buffer, b"artist's edited geometry")?;

        let second = case.export(triangle(), None, "second.gltf");
        assert!(second.run().is_err());
        assert_eq!(std::fs::read(buffer)?, b"artist's edited geometry");
        assert!(!second.out.try_exists()?);
        Ok(())
    }

    #[test]
    fn gltf_sidecar_and_io_failure_categories() {
        let c = Case::new();
        let e = c.export(triangle(), None, "a.gltf");
        e.run().unwrap();
        let doc = import::open(&e.out).unwrap();
        import::buffers(&doc.document, Some(&c.0), None).unwrap();
        let mut e = c.export(triangle(), None, "blocked/a.glb");
        std::fs::write(c.0.join("blocked"), b"file").unwrap();
        let error = e.run().unwrap_err();
        assert_eq!(failure::exit_code(&error), 5);
        e.out = c.0.join("a.obj");
        assert_eq!(failure::exit_code(&e.run().unwrap_err()), 2);
    }
    #[test]
    fn emissive_hdr_and_core_factors_survive() {
        let c = Case::new();
        let mut scene = triangle();
        scene["materials"] = json!({"m":{"inputs":{"base_color":[0.2,0.4,0.6],"base_metalness":0.7,"specular_roughness":0.8,"emission_color":[1,0.5,0.25],"emission_luminance":10}}});
        scene["nodes"][0]["children"][0]["materials"] = json!(["m"]);
        let e = c.export(scene, None, "a.glb");
        e.run().unwrap();
        let doc = import::open(&e.out).unwrap();
        let m = doc.materials().next().unwrap();
        assert_eq!(m.emissive_strength(), Some(10.));
        assert_eq!(m.emissive_factor(), [1., 0.5, 0.25]);
        assert_eq!(m.pbr_metallic_roughness().metallic_factor(), 0.7);
    }
    #[test]
    fn samples_node_and_material_tracks_at_fractional_time() {
        let c = Case::new();
        let mut scene = triangle();
        scene["materials"] =
            json!({"m":{"inputs":{"base_color":[0.2,0.4,0.6],"specular_roughness":0.2}}});
        scene["nodes"][0]["children"][0]["materials"] = json!(["m"]);
        scene["animation"] = json!([{"tracks":[
            {"path":["nodes","mesh","translation"],"keys":[[0,[0,3,0]],[2,[0,7,0]]]},
            {"path":["materials","m","inputs","specular_roughness"],"keys":[[0,0.2],[2,0.8]]}
        ]}]);
        let mut e = c.export(scene, Some("mesh"), "a.glb");
        e.at = Some(vork_time::Clock::from(0.5));
        e.run().unwrap();
        let doc = import::open(&e.out).unwrap();
        assert_eq!(
            doc.nodes().next().unwrap().transform().decomposed().0,
            [2., 4., 0.]
        );
        assert!(
            (doc.materials()
                .next()
                .unwrap()
                .pbr_metallic_roughness()
                .roughness_factor()
                - 0.35)
                .abs()
                < 1e-6
        );
        assert_eq!(doc.animations().len(), 0);
    }
    #[test]
    fn embeds_srgb_png_with_sampler_and_uvs() {
        let c = Case::new();
        image::RgbImage::from_pixel(2, 2, image::Rgb([128, 64, 32]))
            .save(c.0.join("color.png"))
            .unwrap();
        let mut scene = triangle();
        scene["buffers"]["uv"] = json!({"type":"vec2","data":[[0,0],[1,0],[0,1]]});
        scene["geometry"]["g"]["attributes"]["TEXCOORD_0"] = json!("uv");
        scene["images"] =
            json!({"color":{"file":"color.png","wrap_s":"clamp_to_edge","mag_filter":"nearest"}});
        scene["materials"] = json!({"m":{"inputs":{"base_color":{"image":"color"}}}});
        scene["nodes"][0]["children"][0]["materials"] = json!(["m"]);
        let e = c.export(scene.clone(), Some("mesh"), "a.glb");
        let report = e.run().unwrap();
        assert_eq!(report["counts"]["images"], 1);
        let doc = import::open(&e.out).unwrap();
        assert!(doc.images().all(|i| matches!(
            i.source(),
            gltf::image::Source::View {
                mime_type: "image/png",
                ..
            }
        )));
        let info = doc
            .materials()
            .next()
            .unwrap()
            .pbr_metallic_roughness()
            .base_color_texture()
            .unwrap();
        assert_eq!(
            info.texture().sampler().wrap_s(),
            gltf::texture::WrappingMode::ClampToEdge
        );
        let e = c.export(scene, Some("mesh"), "b.gltf");
        let sidecars = e.run().unwrap();
        let (external, buffers, images) = gltf::import(&e.out).unwrap();
        assert_eq!(external.meshes().len(), 1);
        assert_eq!(images[0].pixels, [128, 64, 32].repeat(4));
        let primitive = external.meshes().next().unwrap().primitives().next().unwrap();
        let reader = primitive.reader(|buffer| Some(&buffers[buffer.index()]));
        assert_eq!(reader.read_positions().unwrap().collect::<Vec<_>>(), [[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]]);
        assert!(sidecars["bytes"].as_u64().unwrap() > sidecars["asset_bytes"].as_u64().unwrap());
    }
    #[test]
    fn optional_extensions_preserve_the_core_mesh() -> Result<()> {
        let c = Case::new();
        let mut scene = triangle();
        scene["materials"] = json!({"m":{"inputs":{
            "coat_weight":1, "coat_ior":1.5, "emission_color":[1,1,1], "emission_luminance":4
        }}});
        scene["nodes"][0]["children"][0]["materials"] = json!(["m"]);
        scene["nodes"].as_array_mut().unwrap().push(
            json!({"type":"light","shape":"sun","angle":0,"energy":2}),
        );
        let export = c.export(scene, None, "optional.glb");
        export.run()?;
        let doc = gltf::Gltf::open(&export.out)?;
        assert_eq!(doc.extensions_required().count(), 0);
        let used: BTreeSet<_> = doc.extensions_used().collect();
        for name in ["KHR_lights_punctual", "KHR_materials_clearcoat", "KHR_materials_emissive_strength"] {
            assert!(used.contains(name), "missing {name}");
        }
        let primitive = doc.meshes().next().unwrap().primitives().next().unwrap();
        let reader = primitive.reader(|_| doc.blob.as_deref());
        assert_eq!(reader.read_positions().unwrap().collect::<Vec<_>>(),
                   [[0.,0.,0.], [1.,0.,0.], [0.,1.,0.]]);
        Ok(())
    }

    #[test]
    fn punctual_light_units_and_spot_cones_invert_the_importer() {
        let c = Case::new();
        let mut scene = triangle();
        scene["nodes"].as_array_mut().unwrap().extend([
            json!({"type":"light","name":"sun","shape":"sun","angle":0,"energy":2}),
            json!({"type":"light","name":"point","shape":"point","energy":4}),
            json!({"type":"light","name":"spot","shape":"spot","spot_size":1.2,"spot_blend":0.4,"energy":4})]);
        let e = c.export(scene, None, "a.glb");
        e.run().unwrap();
        let doc = import::open(&e.out).unwrap();
        let lights = doc.lights().unwrap().collect::<Vec<_>>();
        assert_eq!(lights[0].intensity(), 2. * constants::LUMENS_PER_WATT);
        assert!(
            (lights[1].intensity() - constants::LUMENS_PER_WATT / std::f32::consts::PI).abs()
                < 1e-4
        );
        match lights[2].kind() {
            gltf::khr_lights_punctual::Kind::Spot {
                inner_cone_angle,
                outer_cone_angle,
            } => {
                assert!((inner_cone_angle - vork_scene::spot_inner_angle(1.2, 0.4)).abs() < 1e-6);
                assert!((outer_cone_angle - 0.6).abs() < 1e-6);
            }
            _ => panic!("spot lost"),
        }
    }

    #[test]
    fn default_sun_exports_through_the_punctual_extension() -> Result<()> {
        let c = Case::new();
        let scene = json!({"version":2,"nodes":[
            {"type":"mesh","name":"box","geometry":{"std":"box","size":[1,1,1]}},
            {"type":"light","name":"sun","shape":"sun","rotation":[-0.3,-0.2,0,0.9327379],"energy":3},
            {"type":"camera","translation":[3,2,4],"target":[0,0,0]}
        ]});
        let mut e = c.export(scene, None, "sun.glb");
        let error = e.run().unwrap_err();
        assert!(format!("{error:#}").contains("light_extent"));
        assert!(!format!("{error:#}").contains("visibility"));
        e.allow_losses.push("light_extent".into());
        e.run()?;
        let doc = import::open(&e.out)?;
        let sun = doc.nodes().find(|node| node.name() == Some("sun")).unwrap();
        let light = sun.light().unwrap();
        assert!(matches!(light.kind(), gltf::khr_lights_punctual::Kind::Directional));
        assert_eq!(light.intensity(), 3. * constants::LUMENS_PER_WATT);
        assert_eq!(doc.cameras().len(), 1);
        Ok(())
    }

    #[test]
    fn finite_spot_exports_with_camera_mask_but_refuses_disabled_light() -> Result<()> {
        let c = Case::new();
        let mut scene = triangle();
        scene["nodes"].as_array_mut().unwrap()
            .push(json!({"type":"light","name":"spot","shape":"spot","radius":0.15}));
        let mut e = c.export(scene.clone(), None, "spot.gltf");
        e.allow_losses.push("light_extent".into());
        e.run()?;
        let doc = import::open(&e.out)?;
        let spot = doc.nodes().find(|node| node.name() == Some("spot")).unwrap();
        assert!(matches!(spot.light().unwrap().kind(), gltf::khr_lights_punctual::Kind::Spot { .. }));

        scene["nodes"][1]["visible"] = json!(false);
        let mut hidden = c.export(scene, None, "hidden.gltf");
        hidden.allow_losses.push("light_extent".into());
        let error = hidden.run().unwrap_err();
        assert!(format!("{error:#}").contains("visibility"));
        assert!(!hidden.out.exists());
        Ok(())
    }
    #[test]
    fn export_validation_is_camera_independent_without_weakening_render_validation() {
        let bytes = serde_json::to_vec(&triangle()).unwrap();
        assert!(
            Scene::from_json(&bytes)
                .unwrap_err()
                .to_string()
                .contains("camera")
        );
        assert!(Scene::from_json_for_export(&bytes, &bytes, None).is_ok());
    }
    #[test]
    fn subtree_cannot_drop_external_ancestor_visibility_or_matte_flags() {
        for (field, value) in [("visible", json!(false)), ("is_holdout", json!(true))] {
            let c = Case::new();
            let mut scene = triangle();
            scene["nodes"][0][field] = value;
            let e = c.export(scene, Some("mesh"), "a.glb");
            assert!(e.run().is_err());
            assert!(!e.out.exists());
            let report: Value = serde_json::from_slice(
                &std::fs::read(e.out.with_extension("export.json")).unwrap(),
            )
            .unwrap();
            assert!(
                report["issues"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|i| i["code"] == "visibility")
            );
        }
    }
    #[test]
    fn ies_distribution_is_never_silently_exported_as_a_plain_point_light() {
        let c = Case::new();
        let mut scene = triangle();
        scene["images"] = json!({"profile":{"file":"profile.ies"}});
        scene["nodes"]
            .as_array_mut()
            .unwrap()
            .push(json!({"type":"light","name":"ies","shape":"point","image":"profile"}));
        let e = c.export(scene, None, "a.glb");
        assert!(e.run().is_err());
        assert!(!e.out.exists());
        let report: Value =
            serde_json::from_slice(&std::fs::read(e.out.with_extension("export.json")).unwrap())
                .unwrap();
        assert!(
            report["issues"]
                .as_array()
                .unwrap()
                .iter()
                .any(|i| i["code"] == "light_profile")
        );
    }
    #[test]
    fn cubic_material_overshoot_cannot_publish_an_invalid_gltf_factor() {
        let c = Case::new();
        let mut scene = triangle();
        scene["materials"] = json!({"m":{"inputs":{"geometry_opacity":0.5}}});
        scene["nodes"][0]["children"][0]["materials"] = json!(["m"]);
        scene["animation"] = json!([{"tracks":[{"path":["materials","m","inputs","geometry_opacity"],"interpolation":"CUBICSPLINE","keys":[[0,0.5,0,4],[1,0.5,-4,0]]}]}]);
        let mut e = c.export(scene, Some("mesh"), "a.glb");
        e.at = Some(vork_time::Clock::from(0.5));
        let error = e.run().unwrap_err();
        assert!(error.to_string().contains("geometry_opacity"), "{error:#}");
        assert!(!e.out.exists());
    }
    #[test]
    fn invalid_tangent_frames_and_equal_spot_cones_are_refused() {
        let c = Case::new();
        let mut scene = triangle();
        scene["buffers"]["t"] = json!({"type":"vec4","data":[[0,0,1,1],[0,0,1,1],[0,0,1,1]]});
        scene["geometry"]["g"]["attributes"]["TANGENT"] = json!("t");
        let e = c.export(scene, Some("mesh"), "tangent.glb");
        assert!(e.run().unwrap_err().to_string().contains("orthogonal"));
        assert!(!e.out.exists());
        let mut scene = triangle();
        scene["nodes"]
            .as_array_mut()
            .unwrap()
            .push(json!({"type":"light","shape":"spot","spot_size":2,"spot_blend":0}));
        let e = c.export(scene, None, "spot.glb");
        assert!(e.run().unwrap_err().to_string().contains("spot cone"));
        assert!(!e.out.exists());
    }
}
