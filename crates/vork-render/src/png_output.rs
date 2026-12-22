use crate::{FrameOutput, FrameReadback, ReadbackOutputs};
use anyhow::{Context, Result, anyhow};
use rayon::prelude::{IntoParallelRefIterator, ParallelIterator};

use std::{
    collections::BTreeMap,
    path::PathBuf,
    sync::{Arc, LazyLock, mpsc},
    thread,
};


/// Blender ImageFormatSettings.color_depth for PNG colour: 8 or 16 bits per component.
/// Both carry the same exposure and display transform; control channels keep their own depths.
#[derive(serde::Serialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PngDepth {
    #[default]
    Eight,
    Sixteen,
}
impl std::str::FromStr for PngDepth {
    type Err = String;
    fn from_str(value: &str) -> std::result::Result<Self, Self::Err> {
        match value {
            "8" => Ok(Self::Eight),
            "16" => Ok(Self::Sixteen),
            _ => Err(vork_scene::diagnostics::unknown("png_depth", value, ["8", "16"])),
        }
    }
}
#[derive(serde::Serialize, Clone, Debug, PartialEq, Eq)]
pub enum Output {
    Aov(String),
    LightGroup(String),
    NoisyImage,
    Diffuse,
    DiffuseDirect,
    DiffuseIndirect,
    Glossy,
    GlossyDirect,
    GlossyIndirect,
    Transmission,
    TransmissionDirect,
    TransmissionIndirect,
    Volume,
    VolumeDirect,
    VolumeIndirect,
    Emission,
    Environment,
    Variance,
    DenoisingAlbedo,
    DenoisingNormal,
    Roughness,
    SpecularHitDistance,
    BounceAlbedo,
    BounceNormal,
    BounceCount,
    MaskCaustic,
    MaskVolume,
    MaskHair,
    CryptoObject,
    CryptoMaterial,
    CryptoAsset,
    Color,
    Depth,
    ObjectIndex,
    Normal,
    Position,
    ViewNormal,
    Motion,
    Vector,
    Uv,
    Ao,
    MaterialIndex,
    SampleCount,
    Mist,
    DiffuseColor,
    GlossyColor,
    TransmissionColor,
    Camera,
}
impl std::str::FromStr for Output {
    type Err = String;
    fn from_str(value: &str) -> std::result::Result<Self, Self::Err> {
        if let Some(name)=value.strip_prefix("aov:") {
            // AOV layers share the EXR namespace with built-in channels.
            return if name.is_empty() || !name.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-')) {Err("AOV output requires a name using ASCII letters, digits, _ or -".into())}
            else if vork_scene::v2::is_reserved_aov_name(name) {Err(format!("AOV {name:?} collides with a built-in channel or reserved EXR layer; rename the AOV"))}
            else {Ok(Self::Aov(name.to_owned()))};
        }
        if let Some(name) = value.strip_prefix("lightgroup:") {
            return if name == vork_scene::v2::LIGHTGROUP_UNGROUPED || vork_scene::v2::is_valid_lightgroup_name(name) {
                Ok(Self::LightGroup(name.to_owned()))
            } else {
                Err(format!("lightgroup output {value:?} requires a name matching [A-Za-z_][A-Za-z0-9_]* or ungrouped"))
            };
        }
        match value {
            "noisy_image" => return Ok(Self::NoisyImage),
            "diffuse" => return Ok(Self::Diffuse),
            "diffuse_direct" => return Ok(Self::DiffuseDirect),
            "diffuse_indirect" => return Ok(Self::DiffuseIndirect),
            "glossy" => return Ok(Self::Glossy),
            "glossy_direct" => return Ok(Self::GlossyDirect),
            "glossy_indirect" => return Ok(Self::GlossyIndirect),
            "transmission" => return Ok(Self::Transmission),
            "transmission_direct" => return Ok(Self::TransmissionDirect),
            "transmission_indirect" => return Ok(Self::TransmissionIndirect),
            "volume" => return Ok(Self::Volume),
            "volume_direct" => return Ok(Self::VolumeDirect),
            "volume_indirect" => return Ok(Self::VolumeIndirect),
            "emission" => return Ok(Self::Emission),
            "environment" => return Ok(Self::Environment),
            "normal" => return Ok(Self::Normal),
            "diffuse_color" => return Ok(Self::DiffuseColor),
            "glossy_color" => return Ok(Self::GlossyColor),
            "transmission_color" => return Ok(Self::TransmissionColor),
            "material_index" => return Ok(Self::MaterialIndex),
            "sample_count" => return Ok(Self::SampleCount),
            "mist" => return Ok(Self::Mist),
            "ao" => return Ok(Self::Ao),
            "uv" => return Ok(Self::Uv),
            "vector" => return Ok(Self::Vector),
            "position" => return Ok(Self::Position),
            "variance" => return Ok(Self::Variance),
            "denoising_albedo" => return Ok(Self::DenoisingAlbedo),
            "denoising_normal" => return Ok(Self::DenoisingNormal),
            "roughness" => return Ok(Self::Roughness),
            "specular_hit_distance" => return Ok(Self::SpecularHitDistance),
            "bounce_albedo" => return Ok(Self::BounceAlbedo),
            "bounce_normal" => return Ok(Self::BounceNormal),
            "bounce_count" => return Ok(Self::BounceCount),
            "mask_caustic" => return Ok(Self::MaskCaustic),
            "mask_volume" => return Ok(Self::MaskVolume),
            "mask_hair" => return Ok(Self::MaskHair),
            "crypto_object" => return Ok(Self::CryptoObject),
            "crypto_material" => return Ok(Self::CryptoMaterial),
            "crypto_asset" => return Ok(Self::CryptoAsset),
            _ => {}
        }
        Self::builtin(value).ok_or_else(|| {
            ::vork_scene::v2::diagnostics::unknown(
                "output channel",
                value,
                vork_scene::v2::OUTPUT_CHANNELS
                    .iter()
                    .copied()
                    .chain(vork_scene::v2::PATH_PASS_CHANNELS.iter().copied())
                    .chain([
                        "noisy_image",
                        "crypto_object",
                        "crypto_material",
                        "crypto_asset",
                    ]),
            )
        })
    }
}
impl Output {
    pub fn token(&self) -> std::borrow::Cow<'static, str> {
        match self {
            Self::Color => "color".into(),
            Self::NoisyImage => "noisy_image".into(),
            Self::Diffuse => "diffuse".into(),
            Self::DiffuseDirect => "diffuse_direct".into(),
            Self::DiffuseIndirect => "diffuse_indirect".into(),
            Self::Glossy => "glossy".into(),
            Self::GlossyDirect => "glossy_direct".into(),
            Self::GlossyIndirect => "glossy_indirect".into(),
            Self::Transmission => "transmission".into(),
            Self::TransmissionDirect => "transmission_direct".into(),
            Self::TransmissionIndirect => "transmission_indirect".into(),
            Self::Volume => "volume".into(),
            Self::VolumeDirect => "volume_direct".into(),
            Self::VolumeIndirect => "volume_indirect".into(),
            Self::Emission => "emission".into(),
            Self::Environment => "environment".into(),
            Self::Normal => "normal".into(),
            Self::Position => "position".into(),
            Self::Variance => "variance".into(),
            Self::DenoisingAlbedo => "denoising_albedo".into(),
            Self::DenoisingNormal => "denoising_normal".into(),
            Self::Roughness => "roughness".into(),
            Self::SpecularHitDistance => "specular_hit_distance".into(),
            Self::BounceAlbedo => "bounce_albedo".into(),
            Self::BounceNormal => "bounce_normal".into(),
            Self::BounceCount => "bounce_count".into(),
            Self::MaskCaustic => "mask_caustic".into(),
            Self::MaskVolume => "mask_volume".into(),
            Self::MaskHair => "mask_hair".into(),
            Self::CryptoObject => "crypto_object".into(),
            Self::CryptoMaterial => "crypto_material".into(),
            Self::CryptoAsset => "crypto_asset".into(),
            Self::Depth => "depth".into(),
            Self::ObjectIndex => "object_index".into(),
            Self::ViewNormal => "view_normal".into(),
            Self::Motion => "motion".into(),
            Self::Vector => "vector".into(),
            Self::Uv => "uv".into(),
            Self::Ao => "ao".into(),
            Self::MaterialIndex => "material_index".into(),
            Self::SampleCount => "sample_count".into(),
            Self::Mist => "mist".into(),
            Self::DiffuseColor => "diffuse_color".into(),
            Self::GlossyColor => "glossy_color".into(),
            Self::TransmissionColor => "transmission_color".into(),
            Self::Camera => "camera".into(),
            Self::Aov(name) if name == "shadow_catcher" => "shadow_catcher".into(),
            Self::Aov(name) => format!("aov:{name}").into(),
            Self::LightGroup(name) => format!("lightgroup:{name}").into(),
        }
    }
    pub fn is_lighting_layer(&self) -> bool {
        matches!(
            self,
            Self::Diffuse
                | Self::DiffuseDirect
                | Self::DiffuseIndirect
                | Self::Glossy
                | Self::GlossyDirect
                | Self::GlossyIndirect
                | Self::Transmission
                | Self::TransmissionDirect
                | Self::TransmissionIndirect
                | Self::Volume
                | Self::VolumeDirect
                | Self::VolumeIndirect
                | Self::Emission
                | Self::Environment
        )
    }
    fn factor_index(&self) -> Option<usize> {
        match self {
            Self::DiffuseColor | Self::DiffuseDirect | Self::DiffuseIndirect => Some(0),
            Self::GlossyColor | Self::GlossyDirect | Self::GlossyIndirect => Some(1),
            Self::TransmissionColor | Self::TransmissionDirect | Self::TransmissionIndirect => Some(2),
            _ => None,
        }
    }
    pub fn is_denoise_guide(&self) -> bool {
        matches!(self, Self::DenoisingAlbedo | Self::DenoisingNormal)
    }
    pub fn is_extra_guide(&self) -> bool {
        matches!(
            self,
            Self::Roughness
                | Self::SpecularHitDistance
                | Self::BounceAlbedo
                | Self::BounceNormal
                | Self::BounceCount
                | Self::MaskCaustic
                | Self::MaskVolume
                | Self::MaskHair
        )
    }
    pub(crate) fn optional_layer(&self) -> Option<&'static str> {
        match self {
            Self::Normal => Some("Normal"),
            Self::Position => Some("Position"),
            Self::Vector => Some("Vector"),
            Self::Uv => Some("UV"),
            Self::Ao => Some("AO"),
            Self::MaterialIndex => Some("material_index"),
            Self::SampleCount => Some("sample_count"),
            Self::Mist => Some("Mist"),
            Self::DiffuseColor => Some("diffuse_color"),
            Self::GlossyColor => Some("glossy_color"),
            Self::TransmissionColor => Some("transmission_color"),
            _ => None,
        }
    }
    pub fn is_path_pass(&self) -> bool {
        self.is_lighting_layer() || self.factor_index().is_some() || matches!(self, Self::Normal | Self::Position | Self::Vector | Self::Uv | Self::Ao | Self::MaterialIndex | Self::Mist | Self::SampleCount | Self::Variance) || self.is_denoise_guide() || self.is_extra_guide()
    }
    pub fn crypto_type(&self) -> Option<crate::CryptoType> {
        match self {
            Self::CryptoObject => Some(crate::CryptoType::Object),
            Self::CryptoMaterial => Some(crate::CryptoType::Material),
            Self::CryptoAsset => Some(crate::CryptoType::Asset),
            _ => None,
        }
    }
    pub fn requires_exr(&self) -> bool {
        matches!(self, Self::NoisyImage | Self::LightGroup(_) | Self::CryptoObject | Self::CryptoMaterial | Self::CryptoAsset)
            || self.is_path_pass()
    }
    pub(crate) fn png_suffix(&self) -> Option<std::borrow::Cow<'static, str>> {
        Some(match self {
            Self::Color => ".png".into(),
            Self::Depth => ".depth.png".into(),
            Self::ObjectIndex => ".object_index.png".into(),
            Self::ViewNormal => ".view_normal.png".into(),
            Self::Motion => ".motion.png".into(),
            Self::Aov(name) if name == "shadow_catcher" => ".shadow_catcher.png".into(),
            Self::Aov(name) => format!(".aov.{name}.png").into(),
            Self::Camera | Self::NoisyImage | Self::LightGroup(_) | Self::CryptoObject | Self::CryptoMaterial | Self::CryptoAsset => return None,
            _ if self.is_path_pass() => return None,
            _ => unreachable!(),
        })
    }

    /// A built-in channel by its token; vork_scene::v2::OUTPUT_CHANNELS lists the tokens.
    fn builtin(name: &str) -> Option<Self> {
        Some(match name {
            "color" => Self::Color,
            "depth" => Self::Depth,
            "object_index" => Self::ObjectIndex,
            "view_normal" => Self::ViewNormal,
            "motion" => Self::Motion,
            "camera" => Self::Camera,
            "shadow_catcher" => Self::Aov("shadow_catcher".into()),
            _ => return None,
        })
    }
    /// Every built-in channel, the default selection before declared AOVs.
    pub fn builtins() -> impl Iterator<Item = Self> {
        vork_scene::v2::OUTPUT_CHANNELS.iter().map(|name| Self::builtin(name).expect("every listed channel token parses"))
    }
}
#[derive(Clone)]
pub struct Outputs(pub Vec<Output>);
impl Outputs {
    pub fn new(outputs: Vec<Output>) -> Self {
        let mut unique = Vec::new();
        for output in outputs {
            if !unique.contains(&output) {
                unique.push(output);
            }
        }
        Self(unique)
    }
    pub fn has(&self, output: Output) -> bool {
        self.0.contains(&output)
    }
    pub fn light_groups(&self) -> Vec<String> {
        self.0.iter().filter_map(|o| match o {
            Output::LightGroup(name) => Some(name.clone()),
            _ => None,
        }).collect()
    }
    pub fn cryptomatte(&self) -> Vec<crate::CryptoType> {
        let mut types: Vec<crate::CryptoType> = self.0.iter().filter_map(Output::crypto_type).collect();
        types.sort();
        types.dedup();
        types
    }
    pub fn readback(&self, packed: bool, float: bool, png_depth: PngDepth) -> ReadbackOutputs {
        let color = packed && self.has(Output::Color);
        let has_light_groups = self.0.iter().any(|o| matches!(o, Output::LightGroup(_)));
        let has_cryptomatte = self.0.iter().any(|o| o.crypto_type().is_some());
        let path_passes = crate::PathPassOutputs {
            lighting: float && self.0.iter().any(Output::is_lighting_layer),
            variance: float && self.has(Output::Variance),
            denoise_guides: float && self.0.iter().any(Output::is_denoise_guide),
            world_normal: float && self.has(Output::Normal),
            lobe_colors: float && self.0.iter().any(|output| output.factor_index().is_some()),
            material_index: float && self.has(Output::MaterialIndex),
            sample_count: float && self.has(Output::SampleCount),
            mist: float && self.has(Output::Mist),
            ao: float && self.has(Output::Ao),
            uv: float && self.has(Output::Uv),
            vector: float && self.has(Output::Vector),
            position: float && self.has(Output::Position),
            extra_guides: float && self.0.iter().any(Output::is_extra_guide),
        };
        ReadbackOutputs {
            aovs: self.0.iter().any(|o|matches!(o,Output::Aov(_))),
            light_groups: float && has_light_groups,
            cryptomatte: float && has_cryptomatte,
            path_passes,
            color: color && png_depth == PngDepth::Eight,
            color16: color && png_depth == PngDepth::Sixteen,
            depth_ids: (packed && self.has(Output::Depth)) || self.has(Output::ObjectIndex) || self.has(Output::MaterialIndex),
            normals: packed && self.has(Output::ViewNormal),
            motion: packed && self.has(Output::Motion),
            float: crate::FloatOutputs {
                color: float && self.has(Output::Color),
                noisy_image: float && self.has(Output::NoisyImage),
                depth: float && self.has(Output::Depth),
                normals: float && self.has(Output::ViewNormal),
                motion: float && self.has(Output::Motion),
            },
        }
    }
}
/// The render thread only packs the mapped rows. The first PNG worker
/// converts the owned bytes in place. Every destination reads that result.
pub(crate) struct CanvasPixels(LazyLock<Vec<u8>, Box<dyn FnOnce() -> Vec<u8> + Send + Sync>>);

impl CanvasPixels {
    /// Pack the current mapping, reusing the previous allocation once its writers have released it.
    pub(crate) fn pack(
        previous: &mut Option<Arc<Self>>,
        mapped: &[u8],
        row_bytes: usize,
        stride: usize,
        rows: usize,
        format: wgpu::TextureFormat,
    ) -> Arc<Self> {
        let mut bytes = previous
            .as_mut()
            .and_then(Arc::get_mut)
            .and_then(|pixels| LazyLock::get_mut(&mut pixels.0))
            .map(std::mem::take)
            .unwrap_or_default();

        let len = row_bytes * rows;
        bytes.clear();
        bytes.reserve_exact(len);
        if stride == row_bytes {
            bytes.extend_from_slice(&mapped[..len]);
        } else {
            for row in mapped.chunks(stride).take(rows) {
                bytes.extend_from_slice(&row[..row_bytes]);
            }
        }

        let pixels = Arc::new(Self::new(bytes, format));
        *previous = Some(pixels.clone());
        pixels
    }

    pub(crate) fn new(mut bytes: Vec<u8>, format: wgpu::TextureFormat) -> Self {
        Self(LazyLock::new(Box::new(move || {
            if format == wgpu::TextureFormat::Bgra8Unorm {
                for texel in bytes.as_chunks_mut::<4>().0 { texel.swap(0, 2); }
            }
            bytes
        })))
    }

    pub(crate) fn rgba(&self) -> &[u8] { &self.0 }
}


enum Input {
    Canvas { frame: usize, rgba: Arc<CanvasPixels>, lease: Arc<crate::ring::Lease> },
    CanvasFloat { frame: usize, rgba: Arc<Vec<[f32; 4]>>, lease: Arc<crate::ring::Lease> },
    Frame {
        frame: usize,
        pixels: FrameReadback,
    },
    Unpacked {
        frame: usize,
        pixels: Result<Arc<FrameOutput>>,
        lease: Option<Arc<crate::ring::Lease>>,
    },
    Ready {
        frame: usize,
        pixels: Arc<FrameOutput>,
    },
    /// A refused frame: its output orders complete with no files.
    Skip {
        frame: usize,
    },
    Finish,
}
enum Job {
    Canvas { order: usize, frame: usize, rgba: Arc<CanvasPixels>, lease: Arc<crate::ring::Lease> },
    CanvasFloat { order: usize, frame: usize, rgba: Arc<Vec<[f32; 4]>>, lease: Arc<crate::ring::Lease> },
    ExrDirect {
        order: usize,
        frame: usize,
        pixels: FrameReadback,
        lease: Option<Arc<crate::ring::Lease>>,
    },
    Unpack {
        frame: usize,
        pixels: FrameReadback,
    },
    Plane {
        order: usize,
        frame: usize,
        outputs: Outputs,
        exr: bool,
        pixels: Arc<FrameOutput>,
        lease: Option<Arc<crate::ring::Lease>>,
    },
}
type Files = Vec<(String, Vec<u8>)>;
/// Every PNG vork writes uses the fast setting: canvas or world, still or sequence frame, colour or control
/// channel. One policy, no split by kind: the smaller file the default setting gives costs far more time than
/// it saves bytes (about 1.8 s on a 4K still). Lossless either way.
const COMPRESSION: png::Compression = png::Compression::Fast;
fn encode_canvas(w: u32, h: u32, rgba: &[u8], display: vork_scene::v2::OutputDisplay) -> Result<Files> {
    let mut bytes = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut bytes, w, h);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_compression(COMPRESSION);
        // The picture names its display, as a world's does.
        let cicp = cicp(display);
        if cicp.is_none() { encoder.set_source_srgb(png::SrgbRenderingIntent::Perceptual); }
        let mut writer = encoder.write_header()?;
        if let Some(cicp) = cicp { writer.write_chunk(png::chunk::ChunkType(*b"cICP"), &cicp)?; }
        writer.write_image_data(rgba)?;
    }
    Ok(vec![(".png".to_owned(), bytes)])
}
/// The cICP chunk (PNG Third Edition) naming a colour picture's display: H.273 primaries and transfer, RGB,
/// full range. An sRGB picture carries the sRGB chunk instead.
fn cicp(display: vork_scene::v2::OutputDisplay) -> Option<[u8; 4]> {
    use vork_scene::v2::OutputDisplay::*;
    match display {
        Srgb => None,
        DisplayP3 => Some([12, 13, 0, 1]),
        Rec2100Pq => Some([9, 16, 0, 1]),
        Rec2100Hlg => Some([9, 18, 0, 1]),
    }
}
fn encode(w: u32, h: u32, p: &FrameOutput, outputs: &Outputs, png_depth: PngDepth, display: vork_scene::v2::OutputDisplay) -> Result<Files> {
    use png::{
        BitDepth::{Eight, Sixteen},
        ColorType::{Grayscale, Rgb, Rgba},
    };
    let mut files = Vec::new();
    let mut png = |output: &Output, color, depth, data: &[u8]| -> Result<()> {
        let mut bytes = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut bytes, w, h);
            encoder.set_color(color);
            encoder.set_depth(depth);
            encoder.set_compression(COMPRESSION);
            // The colour picture names its display; control channels are data.
            let cicp = if output == &Output::Color { cicp(display) } else { None };
            if output == &Output::Color && cicp.is_none() {encoder.set_source_srgb(png::SrgbRenderingIntent::Perceptual);}
            let mut writer = encoder.write_header()?;
            if let Some(cicp) = cicp { writer.write_chunk(png::chunk::ChunkType(*b"cICP"), &cicp)?; }
            writer.write_image_data(data)?;
        }
        files.push((output.png_suffix().expect("pixel output").into_owned(), bytes));
        Ok(())
    };
    if outputs.has(Output::Color) {
        match png_depth {
            PngDepth::Eight => png(&Output::Color, Rgba, Eight, &p.rgba)?,
            PngDepth::Sixteen => {
                let words: Vec<_> = p.rgba16.iter().map(|v| v.map(u16::to_be)).collect();
                png(&Output::Color, Rgba, Sixteen, bytemuck::cast_slice(&words))?
            }
        }
    }
    // Keep one output item per pixel. Flattening byte arrays through nested
    // iterators left a scalar Iterator::next state machine on this hot path;
    // collecting fixed-size records lets LLVM vectorize the endian conversion.
    // PNG stores 16-bit components big-endian on every host.
    if outputs.has(Output::Depth) {
        let words: Vec<_> = p.depth_u16.iter().map(|v| v.to_be()).collect();
        png(&Output::Depth, Grayscale, Sixteen, bytemuck::cast_slice(&words))?;
    }
    if outputs.has(Output::ObjectIndex) {
        let words: Vec<_> = p.ids.iter().map(|v| v.to_be()).collect();
        png(&Output::ObjectIndex, Grayscale, Sixteen, bytemuck::cast_slice(&words))?;
    }
    if outputs.has(Output::ViewNormal) {
        png(&Output::ViewNormal, Rgb, Eight, &p.normals)?;
    }
    if outputs.has(Output::Motion) {
        let words: Vec<_> = p.motion.iter().map(|v| [v[0].to_be(), v[1].to_be(), 0u16]).collect();
        png(&Output::Motion, Rgb, Sixteen, bytemuck::cast_slice(&words))?;
    }
    for output in &outputs.0 {
        anyhow::ensure!(!output.requires_exr(), "{} requires EXR output (e.g. frames/%06d.exr); PNG has no encoding for this pass", output.token());
        if let Output::Aov(name)=output {
            let aov=p.aovs.get(name).ok_or_else(||anyhow!("missing AOV {name}"))?;
            let components=if aov.kind==vork_scene::v2::AovType::Value {1} else {3};
            let bytes:Vec<_>=aov.pixels.iter().flat_map(|v|v[..components].iter().flat_map(|c|((c.clamp(0.,1.)*65535.).round() as u16).to_be_bytes())).collect();
            png(output,if components==1 {Grayscale} else {Rgb},Sixteen,&bytes)?;
        }
    }
    Ok(files)
}
fn float_channels<'a, const N: usize>(
    names: [&'a str; N],
    values: &Option<Vec<[f32; N]>>,
) -> Result<Vec<(&'a str, Vec<f32>)>> {
    let values = values
        .as_ref()
        .ok_or_else(|| anyhow!("EXR channels require float readback"))?;
    Ok(names
        .into_iter()
        .enumerate()
        .map(|(c, name)| (name, values.iter().map(|v| v[c]).collect()))
        .collect())
}

/// OpenEXR stores linear HDR and unquantized control signals; RGBA is premultiplied.
#[cfg(test)]
fn encode_exr(w: u32, h: u32, p: &FrameOutput, outputs: &Outputs, codec: crate::ExrCodec) -> Result<Files> {
    encode_exr_clock(w,h,p,outputs,codec,None,Default::default(),1,&[])
}
/// A picture's associated RGBA as the default layer's R, G, B and A channels, its colour in the storage space.
fn beauty_channels(pixels: &[[f32; 4]], color: crate::output_device::RawColor) -> Vec<(&'static str, Vec<f32>)> {
    let mut channels: [Vec<f32>; 4] = std::array::from_fn(|_| Vec::with_capacity(pixels.len()));
    for &pixel in pixels {
        for (channel, value) in channels.iter_mut().zip(color.store_associated(pixel)) { channel.push(value); }
    }
    ["R", "G", "B", "A"].into_iter().zip(channels).collect()
}
/// Borrow the frame and pack directly into the channel planes of each scanline.
#[derive(Clone, Copy)]
struct ExrBeauty<'a> {
    pixels: &'a [[f32; 4]],
    color: crate::output_device::RawColor,
}

impl<'a> exr::image::write::channels::WritableChannels<'a> for ExrBeauty<'_> {
    type Writer = Self;

    fn infer_channel_list(&self) -> exr::meta::attribute::ChannelList {
        use exr::meta::attribute::{ChannelDescription, ChannelList, SampleType};
        // EXR scanline channels are sorted by name.
        ChannelList::new(["A", "B", "G", "R"].into_iter()
            .map(|name| ChannelDescription::named(name, SampleType::F32)).collect())
    }

    fn infer_level_modes(&self) -> (exr::meta::attribute::LevelMode, exr::math::RoundingMode) {
        (exr::meta::attribute::LevelMode::Singular, exr::math::RoundingMode::Down)
    }

    fn create_writer(&'a self, _: &exr::meta::header::Header) -> Self::Writer {
        *self
    }
}

impl exr::image::write::channels::ChannelsWriter for ExrBeauty<'_> {
    fn extract_uncompressed_block(
        &self, header: &exr::meta::header::Header, block: exr::block::BlockIndex,
    ) -> Vec<u8> {
        let width = header.layer_size.0;
        let rows = block.pixel_position.1..block.pixel_position.1 + block.pixel_size.1;
        let channel_bytes = width * size_of::<f32>();
        let mut bytes = vec![0; rows.len() * channel_bytes * 4];
        for (y, line) in rows.zip(bytes.chunks_exact_mut(channel_bytes * 4)) {
            let (alpha, rgb) = line.split_at_mut(channel_bytes);
            let (blue, rg) = rgb.split_at_mut(channel_bytes);
            let (green, red) = rg.split_at_mut(channel_bytes);
            let pixels = &self.pixels[y * width..(y + 1) * width];
            for ((((a, b), g), r), &pixel) in alpha.as_chunks_mut::<4>().0.iter_mut()
                .zip(blue.as_chunks_mut::<4>().0)
                .zip(green.as_chunks_mut::<4>().0)
                .zip(red.as_chunks_mut::<4>().0)
                .zip(pixels)
            {
                let [red, green, blue, alpha] = self.color.store_associated(pixel);
                *a = alpha.to_ne_bytes();
                *b = blue.to_ne_bytes();
                *g = green.to_ne_bytes();
                *r = red.to_ne_bytes();
            }
        }
        bytes
    }
}

/// Borrow planar mapped GPU float RGBA buffers (`R, G, B, A` planes starting at
/// `FLOAT_COLOR_PLANE`) and pack directly into each EXR scanline block without an
/// intermediate interleaved `Vec<[f32; 4]>` unpack.
#[derive(Clone, Copy)]
struct ExrMappedBeauty<'a> {
    mapped: &'a [u8],
    count: usize,
    color: crate::output_device::RawColor,
}

impl<'a> exr::image::write::channels::WritableChannels<'a> for ExrMappedBeauty<'_> {
    type Writer = Self;

    fn infer_channel_list(&self) -> exr::meta::attribute::ChannelList {
        use exr::meta::attribute::{ChannelDescription, ChannelList, SampleType};
        // EXR scanline channels are sorted by name.
        ChannelList::new(["A", "B", "G", "R"].into_iter()
            .map(|name| ChannelDescription::named(name, SampleType::F32)).collect())
    }

    fn infer_level_modes(&self) -> (exr::meta::attribute::LevelMode, exr::math::RoundingMode) {
        (exr::meta::attribute::LevelMode::Singular, exr::math::RoundingMode::Down)
    }

    fn create_writer(&'a self, _: &exr::meta::header::Header) -> Self::Writer {
        *self
    }
}

impl exr::image::write::channels::ChannelsWriter for ExrMappedBeauty<'_> {
    fn extract_uncompressed_block(
        &self, header: &exr::meta::header::Header, block: exr::block::BlockIndex,
    ) -> Vec<u8> {
        let width = header.layer_size.0;
        let rows = block.pixel_position.1..block.pixel_position.1 + block.pixel_size.1;
        let channel_bytes = width * size_of::<f32>();
        let plane_bytes = self.count * size_of::<f32>();
        let plane = |offset: usize| {
            let start = (crate::constants::FLOAT_COLOR_PLANE + offset) * plane_bytes;
            &self.mapped[start..start + plane_bytes]
        };
        let (plane_r, plane_g, plane_b, plane_a) = (plane(0), plane(1), plane(2), plane(3));
        // Copy contiguous rows per plane straight from GPU readback memory.
        let mut bytes = Vec::with_capacity(rows.len() * channel_bytes * 4);
        for y in rows {
            let start = y * channel_bytes;
            let end = start + channel_bytes;
            bytes.extend_from_slice(&plane_a[start..end]);
            bytes.extend_from_slice(&plane_b[start..end]);
            bytes.extend_from_slice(&plane_g[start..end]);
            bytes.extend_from_slice(&plane_r[start..end]);
        }
        // On little-endian with identity storage colour, the copied bytes are already
        // in exact OpenEXR native-endian scanline order. Otherwise convert in place
        // from L1/L2 cache without striding across GPU memory.
        if !(cfg!(target_endian = "little") && self.color.is_identity()) {
            for line in bytes.chunks_exact_mut(channel_bytes * 4) {
                let (alpha, rgb) = line.split_at_mut(channel_bytes);
                let (blue, rg) = rgb.split_at_mut(channel_bytes);
                let (green, red) = rg.split_at_mut(channel_bytes);
                for (((a, b), g), r) in alpha.as_chunks_mut::<4>().0.iter_mut()
                    .zip(blue.as_chunks_mut::<4>().0)
                    .zip(green.as_chunks_mut::<4>().0)
                    .zip(red.as_chunks_mut::<4>().0)
                {
                    let [rv, gv, bv, av] = self.color.store_associated([
                        f32::from_le_bytes(*r),
                        f32::from_le_bytes(*g),
                        f32::from_le_bytes(*b),
                        f32::from_le_bytes(*a),
                    ]);
                    *a = av.to_ne_bytes();
                    *b = bv.to_ne_bytes();
                    *g = gv.to_ne_bytes();
                    *r = rv.to_ne_bytes();
                }
            }
        }
        bytes
    }
}

fn encode_exr_readback(
    w: u32,
    h: u32,
    pixels: &FrameReadback,
    codec: crate::ExrCodec,
    fps: Option<(i32, u32)>,
    color: crate::output_device::RawColor,
    block_batch: usize,
) -> Result<Files> {
    pixels
        .with_float_color_planes(w, h, |mapped, count| {
            write_exr(
                w,
                h,
                ExrMappedBeauty { mapped, count, color },
                codec,
                fps,
                color,
                block_batch,
                &[],
            )
        })
        .ok_or_else(|| anyhow!("EXR channels require float readback"))?
}

fn encode_exr_beauty(w: u32, h: u32, rgba: &[[f32; 4]], codec: crate::ExrCodec,
    fps: Option<(i32, u32)>, color: crate::output_device::RawColor, block_batch: usize) -> Result<Files> {
    anyhow::ensure!(rgba.len() == (w * h) as usize, "EXR channel size mismatch");
    write_exr(w, h, ExrBeauty { pixels: rgba, color }, codec, fps, color, block_batch, &[])
}
/// `color`: the storage space of the file's colour (beauty and colour AOVs), which the file names in its
/// chromaticities and `vork:color_space`. Alpha, depth, indices, normals, motion, Cryptomatte and value AOVs are not colour.
fn encode_exr_clock(w: u32, h: u32, p: &FrameOutput, outputs: &Outputs, codec: crate::ExrCodec, fps: Option<(i32,u32)>, color: crate::output_device::RawColor, block_batch: usize, exr_extra_attrs: &[(String, String)]) -> Result<Files> {
    use exr::prelude::*;
    if matches!(outputs.0.as_slice(), [Output::Color]) && exr_extra_attrs.is_empty() {
        let pixels = p.linear_rgba.as_ref().ok_or_else(|| anyhow!("EXR channels require float readback"))?;
        return encode_exr_beauty(w, h, pixels, codec, fps, color, block_batch);
    }
    let mut all_channels = smallvec::SmallVec::new();
    let count = (w * h) as usize;
    for output in &outputs.0 {
        // Plain OpenEXR: beauty R,G,B,A and depth Z in the default layer; every other
        // channel is <name>.<channel>.
        let (name, channels): (std::borrow::Cow<'_, str>, Vec<(&str, Vec<f32>)>) = match output {
            Output::Color => {
                let pixels = p.linear_rgba.as_ref().ok_or_else(|| anyhow!("EXR channels require float readback"))?;
                ("".into(), beauty_channels(pixels, color))
            },
            Output::NoisyImage => {
                let pixels = p.noisy_rgba.as_ref().ok_or_else(|| anyhow!("EXR noisy_image requires float readback"))?;
                ("noisy_image".into(), beauty_channels(pixels, color))
            },
            Output::Depth => (
                "".into(),
                vec![(
                    "Z",
                    p.depth_f32
                        .as_ref()
                        .ok_or_else(|| anyhow!("EXR depth requires float readback"))?
                        .clone(),
                )],
            ),
            Output::ObjectIndex => ("object_index".into(), vec![("X", p.ids.iter().map(|v| *v as f32).collect())]),
            Output::ViewNormal => ("view_normal".into(), float_channels(["X", "Y", "Z"], &p.normals_f32)?),
            Output::DiffuseColor | Output::GlossyColor | Output::TransmissionColor => {
                let factors = p.lobe_colors.as_ref().context("missing light pass colour factors")?;
                let mut channels: [Vec<f32>; 3] = std::array::from_fn(|_| Vec::with_capacity(count));
                for &rgb in &factors[output.factor_index().unwrap()] {
                    for (channel, value) in channels.iter_mut().zip(color.store(rgb)) { channel.push(value); }
                }
                (output.token(), ["R","G","B"].into_iter().zip(channels).collect())
            }
            Output::MaterialIndex => ("material_index".into(), vec![("X", p.material_index.as_ref().context("material index readback missing")?.clone())]),
            Output::SampleCount => ("sample_count".into(), vec![("X", p.sample_count.as_ref().context("sample count readback missing")?.clone())]),
            Output::Mist => ("Mist".into(), vec![("Z", p.mist.as_ref().context("mist readback missing")?.clone())]),
            Output::Ao => ("AO".into(), float_channels(["R", "G", "B"], &p.ao)?),
            Output::Uv => ("UV".into(), float_channels(["U", "V", "A"], &p.uv)?),
            Output::Vector => ("Vector".into(), float_channels(["X", "Y", "Z", "W"], &p.vector)?),
            Output::Motion => ("motion".into(), float_channels(["X", "Y"], &p.motion_f32)?),
            Output::Camera => continue,
            Output::Aov(name) => {
                let aov=p.aovs.get(name).ok_or_else(||anyhow!("missing AOV {name}"))?;
                let labels:&[&str]=if aov.kind==vork_scene::v2::AovType::Value {&["X"]} else {&["R","G","B"]};
                // shadow_catcher is a ratio of radiances, not a radiance: it stays in the working space.
                let stored=aov.kind==vork_scene::v2::AovType::Color && name!="shadow_catcher";
                (name.as_str().into(),labels.iter().enumerate().map(|(i,label)|(*label,aov.pixels.iter().map(|v|if stored {color.store([v[0],v[1],v[2]])[i]} else {v[i]}).collect())).collect())
            },
            Output::LightGroup(group) => {
                let pixels = p.light_groups.get(group).ok_or_else(|| anyhow!("missing lightgroup:{group}"))?;
                let mut channels: [Vec<f32>; 3] = std::array::from_fn(|_| Vec::with_capacity(pixels.len()));
                for &rgb in pixels {
                    for (channel, value) in channels.iter_mut().zip(color.store(rgb)) {
                        channel.push(value);
                    }
                }
                (format!("lightgroup_{group}").into(), ["R", "G", "B"].into_iter().zip(channels).collect())
            },
            Output::Diffuse
            | Output::DiffuseDirect
            | Output::DiffuseIndirect
            | Output::Glossy
            | Output::GlossyDirect
            | Output::GlossyIndirect
            | Output::Transmission
            | Output::TransmissionDirect
            | Output::TransmissionIndirect
            | Output::Volume
            | Output::VolumeDirect
            | Output::VolumeIndirect
            | Output::Emission
            | Output::Environment => {
                let layers = p.lighting_layers.as_ref().ok_or_else(|| anyhow!("missing {}", output.token()))?;
                let mut channels: [Vec<f32>; 3] = std::array::from_fn(|_| Vec::with_capacity(count));
                let mut push_sum = |a: &[[f32; 3]], b: Option<&[[f32; 3]]>| -> anyhow::Result<()> {
                    for i in 0..a.len() {
                        let rgb = match b {
                            Some(b) => [a[i][0] + b[i][0], a[i][1] + b[i][1], a[i][2] + b[i][2]],
                            None => a[i],
                        };
                        let mut stored = color.store(rgb);
                        if let Some(index) = output.factor_index() {
                            let factors = p.lobe_colors.as_ref().context("missing light pass colour factors")?;
                            let factor = color.store(factors[index][i]);
                            for c in 0..3 {
                                if factor[c] == 0. && stored[c] == 0. { continue; }
                                stored[c] /= factor[c];
                                anyhow::ensure!(stored[c].is_finite(), "{} has undefined colour division at pixel {i}, component {c}", output.token());
                            }
                        }
                        for (channel, value) in channels.iter_mut().zip(stored) {
                            channel.push(value);
                        }
                    }
                    Ok(())
                };
                match output {
                    Output::Diffuse => push_sum(&layers.diffuse_direct, Some(&layers.diffuse_indirect)),
                    Output::DiffuseDirect => push_sum(&layers.diffuse_direct, None),
                    Output::DiffuseIndirect => push_sum(&layers.diffuse_indirect, None),
                    Output::Glossy => push_sum(&layers.glossy_direct, Some(&layers.glossy_indirect)),
                    Output::GlossyDirect => push_sum(&layers.glossy_direct, None),
                    Output::GlossyIndirect => push_sum(&layers.glossy_indirect, None),
                    Output::Transmission => push_sum(&layers.transmission_direct, Some(&layers.transmission_indirect)),
                    Output::TransmissionDirect => push_sum(&layers.transmission_direct, None),
                    Output::TransmissionIndirect => push_sum(&layers.transmission_indirect, None),
                    Output::Volume => push_sum(&layers.volume_direct, Some(&layers.volume_indirect)),
                    Output::VolumeDirect => push_sum(&layers.volume_direct, None),
                    Output::VolumeIndirect => push_sum(&layers.volume_indirect, None),
                    Output::Emission => push_sum(&layers.emission, None),
                    Output::Environment => push_sum(&layers.environment, None),
                    _ => unreachable!(),
                }?;
                (output.token(), ["R", "G", "B"].into_iter().zip(channels).collect())
            },
            Output::Variance => {
                let pixels = p.variance.as_ref().ok_or_else(|| anyhow!("missing variance"))?;
                ("variance".into(), float_channels(["R", "G", "B"], &Some(pixels.clone()))?)
            },
            Output::Normal => (output.optional_layer().unwrap().into(), float_channels(["X", "Y", "Z"], &p.world_normal)?),
            Output::Position => (output.optional_layer().unwrap().into(), float_channels(["X", "Y", "Z"], &p.position)?),
            Output::DenoisingAlbedo => {
                let pixels = p.denoising_albedo.as_ref().ok_or_else(|| anyhow!("missing denoising_albedo"))?;
                ("denoising_albedo".into(), float_channels(["R", "G", "B"], &Some(pixels.clone()))?)
            },
            Output::DenoisingNormal => {
                let pixels = p.denoising_normal.as_ref().ok_or_else(|| anyhow!("missing denoising_normal"))?;
                ("denoising_normal".into(), float_channels(["X", "Y", "Z"], &Some(pixels.clone()))?)
            },
            Output::Roughness => {
                let pixels = p.roughness.as_ref().ok_or_else(|| anyhow!("missing roughness"))?;
                ("roughness".into(), vec![("X", pixels.clone())])
            },
            Output::SpecularHitDistance => {
                let pixels = p.specular_hit_distance.as_ref().ok_or_else(|| anyhow!("missing specular_hit_distance"))?;
                ("specular_hit_distance".into(), vec![("X", pixels.clone())])
            },
            Output::BounceAlbedo => {
                let pixels = p.bounce_albedo.as_ref().ok_or_else(|| anyhow!("missing bounce_albedo"))?;
                ("bounce_albedo".into(), float_channels(["R", "G", "B"], &Some(pixels.clone()))?)
            },
            Output::BounceNormal => {
                let pixels = p.bounce_normal.as_ref().ok_or_else(|| anyhow!("missing bounce_normal"))?;
                ("bounce_normal".into(), float_channels(["X", "Y", "Z"], &Some(pixels.clone()))?)
            },
            Output::BounceCount => {
                let pixels = p.bounce_count.as_ref().ok_or_else(|| anyhow!("missing bounce_count"))?;
                ("bounce_count".into(), vec![("X", pixels.clone())])
            },
            Output::MaskCaustic => {
                let pixels = p.mask_caustic.as_ref().ok_or_else(|| anyhow!("missing mask_caustic"))?;
                ("mask_caustic".into(), vec![("X", pixels.clone())])
            },
            Output::MaskVolume => {
                let pixels = p.mask_volume.as_ref().ok_or_else(|| anyhow!("missing mask_volume"))?;
                ("mask_volume".into(), vec![("X", pixels.clone())])
            },
            Output::MaskHair => {
                let pixels = p.mask_hair.as_ref().ok_or_else(|| anyhow!("missing mask_hair"))?;
                ("mask_hair".into(), vec![("X", pixels.clone())])
            },
            Output::CryptoObject | Output::CryptoMaterial | Output::CryptoAsset => {
                let kind = output.crypto_type().expect("crypto output");
                let layers = p.cryptomatte.get(&kind).ok_or_else(|| anyhow!("missing {}", output.token()))?;
                for (layer_idx, pixels) in layers.iter().enumerate() {
                    anyhow::ensure!(pixels.len() == count, "EXR Cryptomatte channel size mismatch");
                    let layer_name = format!("{}{:02}", kind.type_name(), layer_idx);
                    for (c, ch) in ["R", "G", "B", "A"].into_iter().enumerate() {
                        // Cryptomatte IDs are exact float32 bit patterns; never convert color space.
                        let values: Vec<f32> = pixels.iter().map(|v| v[c]).collect();
                        all_channels.push(AnyChannel::new(
                            exr::meta::attribute::Text::from_slice_unchecked(format!("{layer_name}.{ch}").as_bytes()),
                            FlatSamples::F32(values),
                        ));
                    }
                }
                continue;
            },
        };
        anyhow::ensure!(
            channels.iter().all(|(_, v)| v.len() == count),
            "EXR channel size mismatch"
        );
        all_channels.extend(channels.into_iter().map(|(channel, values)| {
            AnyChannel::new(
                exr::meta::attribute::Text::from_slice_unchecked(if name.is_empty() { channel.to_owned() } else { format!("{name}.{channel}") }.as_bytes()),
                FlatSamples::F32(values),
            )
        }));
    }
    if all_channels.is_empty() {
        return Ok(Vec::new());
    }
    write_exr(w, h, AnyChannels::sort(all_channels), codec, fps, color, block_batch, exr_extra_attrs)
}
/// The one EXR file writer: the channels as one layer, with the names of the file's colour.
fn write_exr<C>(w: u32, h: u32, channels: C, codec: crate::ExrCodec, fps: Option<(i32,u32)>,
    color: crate::output_device::RawColor, block_batch: usize, exr_extra_attrs: &[(String, String)]) -> Result<Files>
where
    C: for<'a> exr::image::write::channels::WritableChannels<'a>,
{
    use exr::prelude::*;
    let mut image = Image::from_layer(Layer::new(
        (w as usize, h as usize),
        LayerAttributes {frames_per_second:fps,..Default::default()},
        codec.encoding(),
        channels,
    ));
    // Store the primaries, white point and reference domain with the samples.
    let [red, green, blue, white] = color.storage.chromaticities().map(|[x, y]| Vec2(x, y));
    image.attributes.chromaticities = Some(exr::meta::attribute::Chromaticities { red, green, blue, white });
    image.layer_data.attributes.other.insert(Text::from("vork:color_space"), AttributeValue::Text(Text::from(color.storage.name())));
    image.layer_data.attributes.other.insert(Text::from("vork:reference_domain"), AttributeValue::Text(Text::from(color.reference_domain())));
    for (key, value) in exr_extra_attrs {
        // Preserve raw UTF-8 bytes without length truncation or Latin-1 restriction.
        image.layer_data.attributes.other.insert(
            Text::from_slice_unchecked(key.as_bytes()),
            AttributeValue::Text(Text::from_slice_unchecked(value.as_bytes())),
        );
    }
    let extra_attr_bytes: usize = exr_extra_attrs.iter().map(|(k, v)| k.len() + v.len() + 32).sum();
    let headers = image.write().infer_meta_data();
    let raw_bytes: usize = headers
        .iter()
        .map(|header| header.layer_size.area().saturating_mul(header.channels.bytes_per_pixel))
        .sum();
    let total_chunks: usize = headers.iter().map(|header| header.chunk_count).sum();
    // Reserve enough virtual capacity for a typical EXR without repeated Vec
    // growth copies; untouched tail pages stay uncommitted on demand-paged OSes.
    let initial_capacity = raw_bytes
        .min(64 * 1024 * 1024)
        .saturating_add(4096)
        .saturating_add(total_chunks.saturating_mul(16))
        .saturating_add(extra_attr_bytes);
    let mut bytes = std::io::Cursor::new(Vec::with_capacity(initial_capacity));
    if block_batch > 1 {
        write_exr_blocks(&image, headers, &mut bytes, block_batch)?;
    } else {
        image.write().non_parallel().to_buffered(&mut bytes)?;
    }
    Ok(vec![(".exr".into(), bytes.into_inner())])
}

/// Feed one EXR chunk writer in line order. A batch bounds scratch per frame.
fn write_exr_blocks<'a, L>(
    image: &'a exr::image::Image<L>,
    headers: exr::meta::Headers,
    bytes: &mut std::io::Cursor<Vec<u8>>,
    batch_size: usize,
) -> exr::error::UnitResult
where
    L: exr::image::write::layers::WritableLayers<'a>,
{
    use exr::block::{UncompressedBlock, writer::ChunksWriter};
    use exr::image::write::layers::LayersWriter;

    let layers = image.layer_data.create_writer(&headers);
    exr::block::write(bytes, headers, true, |meta, writer| {
        let headers = &meta.headers;
        let mut indices = meta.enumerate_ordered_header_block_indices();
        let mut batch = Vec::with_capacity(batch_size);
        loop {
            batch.extend(indices.by_ref().take(batch_size));
            if batch.is_empty() {
                return Ok(());
            }
            // Indexed collection keeps scanline order despite out-of-order completion.
            let chunks: Vec<_> = batch
                .par_iter()
                .map(|&(index, block)| {
                    let data = layers.extract_uncompressed_block(headers, block);
                    let chunk = UncompressedBlock { index: block, data }.compress_to_chunk(headers)?;
                    Ok::<_, exr::error::Error>((index, chunk))
                })
                .collect();
            for chunk in chunks {
                let (index, chunk) = chunk?;
                writer.write_chunk(index, chunk)?;
            }
            batch.clear();
        }
    })
}

const MAX_OUTPUT_WORKERS: usize = 16;

/// Persistent pool shared across renders so output threads, libdeflate
/// compressors, and EXR scratch buffers stay warm across session frames.
fn output_pool() -> Result<&'static rayon::ThreadPool> {
    static POOL: LazyLock<std::result::Result<rayon::ThreadPool, String>> = LazyLock::new(|| {
        let threads = thread::available_parallelism()
            .map_or(1, usize::from)
            .min(MAX_OUTPUT_WORKERS);
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|index| format!("vork-output-{index}"))
            .build()
            .map_err(|error| error.to_string())
    });
    POOL.as_ref().map_err(|error| anyhow!("create frame output thread pool: {error}"))
}

fn exr_block_batch(w: u32, h: u32, exr: bool, exr_codec: crate::ExrCodec, worker_count: usize) -> usize {
    if !exr || u64::from(w) * u64::from(h) < 128 * 1024 || worker_count <= 1 {
        return 1;
    }
    let lines_per_block = exr_codec.encoding().compression.scan_lines_per_block();
    let exr_blocks = (h as usize).div_ceil(lines_per_block);
    if exr_blocks <= 1 {
        return 1;
    }
    // Bound transient uncompressed scanline scratch per frame to ~64 MiB while
    // running typical 1080p beauty frames in a single barrier-free parallel pass.
    let bytes_per_block = (w as usize)
        .saturating_mul(lines_per_block)
        .saturating_mul(16)
        .max(1);
    let max_batch = (64 * 1024 * 1024 / bytes_per_block).max(worker_count * 2);
    exr_blocks.min(max_batch)
}

/// One core-sized pool unpacks readbacks and compresses individual planes.
/// Ring leases bound mapped pixels, unpacked pixels, and ordered results.
pub struct FrameOutputWriter {
    jobs: mpsc::Sender<Input>,
    coordinator: thread::JoinHandle<Result<()>>,
    writer: thread::JoinHandle<Result<()>>,
    pub worker_count: usize,
}
impl FrameOutputWriter {
    pub(crate) fn canvas(out: PathBuf, sink: crate::output_run::Sink, w: u32, h: u32, pending_frames: usize, first_frame: usize, display: vork_scene::v2::OutputDisplay) -> Self {
        Self::new(out, sink, w, h, Outputs(vec![Output::Color]), false, crate::ExrCodec::default(),
            PngDepth::Eight, pending_frames, first_frame, (1, 1), display, Default::default(), Vec::new())
    }
    pub(crate) fn push_canvas(&self, frame: usize, rgba: Arc<CanvasPixels>, lease: Arc<crate::ring::Lease>) -> Result<()> {
        self.jobs.send(Input::Canvas { frame, rgba, lease })
            .map_err(|_| anyhow!("frame output workers stopped"))
    }
    /// A canvas's EXR destination (`x.%06d.exr`): one file per frame, its colour stored as `raw` says.
    pub(crate) fn canvas_exr(out: PathBuf, sink: crate::output_run::Sink, w: u32, h: u32, exr_codec: crate::ExrCodec, pending_frames: usize, first_frame: usize, fps: (i32, u32),
        raw: crate::output_device::RawColor) -> Self {
        Self::new(out, sink, w, h, Outputs(vec![Output::Color]), true, exr_codec, PngDepth::Eight, pending_frames, first_frame, fps,
            vork_scene::v2::OutputDisplay::Srgb, raw, Vec::new())
    }
    /// One frame of a canvas's picture after its view: associated RGBA, sRGB code values.
    pub(crate) fn push_canvas_float(&self, frame: usize, rgba: Arc<Vec<[f32; 4]>>, lease: Arc<crate::ring::Lease>) -> Result<()> {
        self.jobs.send(Input::CanvasFloat { frame, rgba, lease })
            .map_err(|_| anyhow!("frame output workers stopped"))
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        out: PathBuf,
        // Where this destination's frames are published (`OutputRun::sink`).
        sink: crate::output_run::Sink,
        w: u32,
        h: u32,
        outputs: Outputs,
        exr: bool,
        exr_codec: crate::ExrCodec,
        png_depth: PngDepth,
        pending_frames: usize,
        // Absolute index of the first pushed frame; output order counts from it.
        first_frame: usize,
        fps: (i32,u32),
        // The display colour PNGs are encoded for, which they name.
        display: vork_scene::v2::OutputDisplay,
        // The storage space of an EXR's colour, which it names.
        raw: crate::output_device::RawColor,
        // Extra OpenEXR string header attributes (e.g. Cryptomatte 1.2.0 metadata & manifests).
        exr_extra_attrs: Vec<(String, String)>,
    ) -> Self {
        let exr_extra_attrs = Arc::new(exr_extra_attrs);
        let jpeg = crate::output_run::Destination::of(&out) == crate::output_run::Destination::Jpeg;
        let jpeg_files = move |rgba: &[u8]| -> Result<Files> {
            Ok(vec![(String::new(), crate::jpeg::encode(w, h, rgba, crate::jpeg::DEFAULT_QUALITY)?)])
        };
        let plane_count = if exr { 1 } else { outputs.0.len() };
        // Only sufficiently large EXR frames benefit from spending multiple
        // workers on one frame. Keep the batch bounded while frames overlap.
        let exr_blocks = if exr
            && u64::from(w) * u64::from(h) >= 128 * 1024
        {
            (h as usize).div_ceil(exr_codec.encoding().compression.scan_lines_per_block())
        } else {
            1
        };
        let exr_workers = exr_blocks.min(MAX_OUTPUT_WORKERS);
        let image_workers = if jpeg { crate::jpeg::MAX_BANDS } else { exr_workers };
        let pool_workers = output_pool().map_or(1, rayon::ThreadPool::current_num_threads);
        let worker_count = pool_workers
            .min((pending_frames.max(1) * plane_count.max(1)).max(image_workers));
        let block_batch = exr_block_batch(w, h, exr, exr_codec, worker_count);
        let direct_exr_beauty =
            exr && matches!(outputs.0.as_slice(), [Output::Color]) && exr_extra_attrs.is_empty();

        let (requests, input) = mpsc::channel::<Input>();
        let (done, results) = mpsc::channel();
        let run_job = {
            let requests = requests.clone();
            let done = done.clone();
            move |job| {
                match job {
                    Job::Canvas { order, frame, rgba, lease } => {
                        let started = std::time::Instant::now();
                        let files = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| if jpeg { jpeg_files(rgba.rgba()) } else { encode_canvas(w, h, rgba.rgba(), display) }))
                            .unwrap_or_else(|_| Err(anyhow!("frame compression worker panicked")));
                        crate::timing::output_interval(crate::timing::OutputStage::ImageEncode, started);
                        let _ = done.send((order, frame, files, Some(lease)));
                    }
                    Job::CanvasFloat { order, frame, rgba, lease } => {
                        let started = std::time::Instant::now();
                        let files = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| encode_exr_beauty(w, h, &rgba, exr_codec, Some(fps), raw, block_batch)))
                            .unwrap_or_else(|_| Err(anyhow!("frame compression worker panicked")));
                        crate::timing::output_interval(crate::timing::OutputStage::ImageEncode, started);
                        let _ = done.send((order, frame, files, Some(lease)));
                    }
                    Job::ExrDirect { order, frame, pixels, lease } => {
                        let started = std::time::Instant::now();
                        let files = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            encode_exr_readback(w, h, &pixels, exr_codec, Some(fps), raw, block_batch)
                        }))
                        .unwrap_or_else(|_| Err(anyhow!("frame compression worker panicked")));
                        drop(pixels);
                        crate::timing::output_interval(crate::timing::OutputStage::ImageEncode, started);
                        let _ = done.send((order, frame, files, lease));
                    }
                    Job::Unpack { frame, pixels } => {
                        let lease = pixels.credit.clone();
                        let started = std::time::Instant::now();
                        let pixels =
                            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                pixels.unpack()
                            }))
                            .map_err(|_| anyhow!("readback unpack worker panicked"))
                            .and_then(|result| result).map(Arc::new);
                        crate::timing::encoded(started);
                        let _ = requests.send(Input::Unpacked { frame, pixels, lease });
                    }
                    Job::Plane {
                        order,
                        frame,
                        outputs,
                        exr,
                        pixels,
                        lease,
                    } => {
                        let started = std::time::Instant::now();
                        let files =
                            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                if exr {
                                    encode_exr_clock(w, h, &pixels, &outputs, exr_codec,Some(fps),raw,block_batch,&exr_extra_attrs)
                                } else if jpeg {
                                    jpeg_files(&pixels.rgba)
                                } else {
                                    encode(w, h, &pixels, &outputs, png_depth, display)
                                }
                            }))
                            .unwrap_or_else(|_| {
                                Err(anyhow!("frame compression worker panicked"))
                            });
                        crate::timing::output_interval(crate::timing::OutputStage::ImageEncode, started);
                        let _ = done.send((order, frame, files, lease));
                    }
                }
            }
        };
        let coordinator = thread::spawn(move || {
            let pool = output_pool()?;
            // The coordinator waits outside the pool. Frame jobs and their
            // nested block jobs all run on the same shared workers.
            pool.in_place_scope_fifo(|scope| {
                let run_job = &run_job;
                let queue = |job| scope.spawn_fifo(move |_| run_job(job));
                let mut unpacking = 0;
                let mut finished = false;
                for request in input {
                    match request {
                        Input::Canvas { frame, rgba, lease } => {
                            queue(Job::Canvas { order: frame - first_frame, frame, rgba, lease });
                        }
                        Input::CanvasFloat { frame, rgba, lease } => {
                            queue(Job::CanvasFloat { order: frame - first_frame, frame, rgba, lease });
                        }
                        Input::Frame { frame, pixels } => {
                            if direct_exr_beauty && pixels.can_encode_beauty_exr_direct(w, h) {
                                let lease = pixels.credit.clone();
                                queue(Job::ExrDirect {
                                    order: (frame - first_frame) * plane_count,
                                    frame,
                                    pixels,
                                    lease,
                                });
                            } else {
                                unpacking += 1;
                                queue(Job::Unpack { frame, pixels });
                            }
                        }
                        Input::Unpacked {
                            frame,
                            pixels,
                            lease,
                        } => {
                            unpacking -= 1;
                            let groups = if exr {
                                vec![outputs.clone()]
                            } else {
                                outputs.0.iter().map(|o| Outputs(vec![o.clone()])).collect()
                            };
                            match pixels {
                                Ok(pixels) => {
                                    for (i, outputs) in groups.into_iter().enumerate() {
                                        queue(Job::Plane {
                                            order: (frame - first_frame) * plane_count + i,
                                            frame, outputs, exr, pixels: pixels.clone(), lease: lease.clone(),
                                        });
                                    }
                                }
                                Err(error) => {
                                    // All planes publish atomically. Carry the original error on
                                    // the first and account for the remaining orders without files.
                                    let mut failure = Some(error);
                                    for i in 0..groups.len() {
                                        let order = (frame - first_frame) * plane_count + i;
                                        done.send((order, frame, failure.take().map_or(Ok(Vec::new()), Err), lease.clone()))?;
                                    }
                                }
                            }
                        }
                        Input::Ready { frame, pixels } => {
                            let groups = if exr {
                                vec![outputs.clone()]
                            } else {
                                outputs.0.iter().map(|o| Outputs(vec![o.clone()])).collect()
                            };
                            for (i, outputs) in groups.into_iter().enumerate() {
                                let order = (frame - first_frame) * plane_count + i;
                                queue(Job::Plane {
                                    order,
                                    frame,
                                    outputs,
                                    exr,
                                    pixels: pixels.clone(),
                                    lease: None,
                                });
                            }
                        }
                        Input::Skip { frame } => {
                            for i in 0..plane_count {
                                done.send(((frame - first_frame) * plane_count + i, frame, Ok(Files::new()), None))?;
                            }
                        }
                        Input::Finish => finished = true,
                    }
                    if finished && unpacking == 0 {
                        break;
                    }
                }
                Ok(())
            })
        });
        let writer = thread::spawn(move || {
            let mut pending = BTreeMap::new();
            let mut next = 0;
            let mut error = None;
            // A frame's planes publish together, once its last plane is encoded.
            let mut set: Result<Vec<(PathBuf, Vec<u8>)>> = Ok(Vec::new());
            for (order, frame, files, lease) in results {
                pending.insert(order, (frame, files, lease));
                while let Some((frame, files, _lease)) = pending.remove(&next) {
                    let files = files.map(|files| files.into_iter().map(|(suffix, bytes)| {
                        let path = if jpeg { out.clone() } else if exr {
                            crate::output_run::exr_frame_path(&out, frame)
                        } else {
                            crate::output_run::png_frame_path(&out, frame, &suffix)
                        };
                        (path, bytes)
                    }));
                    set = set.and_then(|mut set: Vec<_>| { set.extend(files?); Ok(set) });
                    next += 1;
                    if next % plane_count.max(1) != 0 {
                        continue;
                    }
                    let started = std::time::Instant::now();
                    let written = std::mem::replace(&mut set, Ok(Vec::new())).and_then(|files| {
                        if files.is_empty() { Ok(()) } else { sink.write_frames(files) }
                    });
                    crate::timing::output_interval(crate::timing::OutputStage::ImageWrite, started);
                    if let Err(e) = written {
                        if error.is_none() {
                            error = Some(e);
                        }
                    }
                }
            }
            if !pending.is_empty() || set.as_ref().is_ok_and(|set| !set.is_empty()) {
                return Err(anyhow!("frame output worker left a gap in output order"));
            }
            error.map_or(Ok(()), Err)
        });
        Self {
            jobs: requests,
            coordinator,
            writer,
            worker_count,
        }
    }
    pub fn push(&self, frame: usize, pixels: FrameReadback) -> Result<()> {
        self.jobs
            .send(Input::Frame { frame, pixels })
            .map_err(|_| anyhow!("frame output workers stopped"))
    }
    pub fn push_output(&self, frame: usize, pixels: Arc<FrameOutput>) -> Result<()> {
        self.jobs
            .send(Input::Ready { frame, pixels })
            .map_err(|_| anyhow!("frame output workers stopped"))
    }
    /// Write nothing for a refused frame, keeping later frames in order.
    pub fn skip(&self, frame: usize) -> Result<()> {
        self.jobs
            .send(Input::Skip { frame })
            .map_err(|_| anyhow!("frame output workers stopped"))
    }
    pub fn finish(self) -> Result<()> {
        let _ = self.jobs.send(Input::Finish);
        drop(self.jobs);
        let coordinated = self
            .coordinator
            .join()
            .map_err(|_| anyhow!("frame output coordinator panicked"));
        let result = self
            .writer
            .join()
            .map_err(|_| anyhow!("frame output writer panicked"))?;
        coordinated??;
        result
    }
}

#[cfg(test)]
#[path = "png_output_exr_tests.rs"]
mod exr_tests;

#[cfg(test)]
#[path = "png_output_canvas_writer_tests.rs"]
mod canvas_writer_tests;
