//! Tagged material records and installed textures (GPU mips) and samplers.
// The installer keys authored samplers with explicit filters and imported samplers
// with optional filters. The last tuple field distinguishes these two domains.
pub(crate) const MATERIAL_SAMPLER_KEY_COUNT: u32 = {
    use gltf::json::texture::{VALID_MAG_FILTERS, VALID_MIN_FILTERS, VALID_WRAPPING_MODES};
    let wrap = VALID_WRAPPING_MODES.len() as u32;
    let min = VALID_MIN_FILTERS.len() as u32;
    let mag = VALID_MAG_FILTERS.len() as u32;
    wrap * wrap * (min * mag + (min + 1) * (mag + 1))
};

use super::*;
use ::vork_scene::v2::{OPENPBR_TABLE as OPENPBR, OpenPbrKind, OpenPbrParam};

// Fatal errors, transmission warning, evaluation demand and current-view capacity feedback.
pub(crate) const SHADER_DIAGNOSTICS_INIT: [u32; vork_slang::registry::SHADER_DIAGNOSTICS_WORDS as usize] = {
    let mut words = [0; vork_slang::registry::SHADER_DIAGNOSTICS_WORDS as usize];
    words[1] = u32::MAX;
    words[16] = u32::MAX;
    words[17] = u32::MAX;
    words[18] = u32::MAX;
    words
};
pub(crate) const SHADER_DIAGNOSTICS_BYTES: u64 = std::mem::size_of_val(&SHADER_DIAGNOSTICS_INIT) as u64;

macro_rules! material_record {
    ($(
        $(#[$doc:meta])*
        $field:ident: $scalar:ty => $vector:ident $( [ $words:expr ] )?;
    )*) => {
        /// One material: OpenPBR inputs as constants, each optionally multiplied by a channel
        /// of a texture tap. glTF materials map onto the same inputs at import.
        #[repr(C)]
        #[derive(Clone, Copy, Pod, Zeroable)]
        pub(crate) struct MaterialRecord {
            $(
                $(#[$doc])*
                pub(crate) $field: [$scalar; material_record!(@words $($words)?)],
            )*
        }

        #[cfg(test)]
        fn material_record_slang() -> String {
            use std::fmt::Write;
            let mut layout = String::from("struct MaterialRecord {");
            $(
                write!(layout, " {} {}", stringify!($vector), stringify!($field)).unwrap();
                $(write!(layout, "[{}]", $words / 4).unwrap();)?
                layout.push(';');
            )*
            layout.push_str(" };");
            layout
        }
    };
    (@words) => { 4 };
    (@words $words:expr) => { $words };
}

material_record! {
    /// x program id (0 = std/openpbr); y first tap word in the word buffer; z flags
    /// (bit 1 double-sided, bit 2 vertex alpha multiplies opacity); w first program input word.
    tag: u32 => uint4;
    /// Bitcast i32 dielectric priority, coverage integration (1 = continuous, 2 = sampled, 3 = binary), glTF occlusion strength, bitcast installed Surface bucket and fact mask.
    extra: f32 => float4;
    /// One u32 per OpenPBR input, then glTF occlusion: low 28 bits address
    /// the tap (0 = none); high bits encode the channel and normal mode.
    inputs: u32 => uint4[constants::MATERIAL_INPUT_WORDS];
    /// Each input's constant (a texture's factor), in OpenPBR table order; normals and
    /// tangents reserve XYZ, with scalar map scales in their first word.
    values: f32 => float4[VALUE_WORDS];
}
impl MaterialRecord {
    pub(crate) fn has_constant_dielectric_transmission(&self) -> bool {
        self.tag[0] == 0
            && !self.bound("transmission_weight") && self.get("transmission_weight")[0] > 0.
            && !self.bound("base_metalness") && self.get("base_metalness")[0] == 0.
    }

    pub(crate) fn has_constant_thin_scattering(&self) -> bool {
        self.tag[0] == 0
            && !self.bound("geometry_thin_walled") && self.get("geometry_thin_walled")[0] > 0.
            && !self.bound("subsurface_weight") && self.get("subsurface_weight")[0] > 0.
            && !self.bound("base_weight") && self.get("base_weight")[0] > 0.
            && !self.bound("base_metalness") && self.get("base_metalness")[0] < 1.
            && !self.bound("transmission_weight") && self.get("transmission_weight")[0] < 1.
            && !self.bound("subsurface_scatter_anisotropy") && self.get("subsurface_scatter_anisotropy")[0] > -1.
            && !self.bound("subsurface_color") && self.get("subsurface_color").iter().any(|&channel| channel > 0.)
    }

    fn get(&self, name: &str) -> &[f32] {
        let (index, p) = param(name);
        let word = value_word(index);
        &self.values[word..word + value_width(p.kind)]
    }
    fn bound(&self, name: &str) -> bool {
        let input = param(name).0;
        self.inputs[input] & constants::MATERIAL_TAP_INDEX_MASK != 0
    }
    fn constant_solid_wall(&self) -> bool {
        !self.bound("geometry_thin_walled") && self.get("geometry_thin_walled")[0] == 0.
    }
}
/// Constant words per input: three for colours/vectors, one otherwise.
const fn value_width(kind: OpenPbrKind) -> usize {
    match kind {
        OpenPbrKind::Color3 | OpenPbrKind::Vector3 => 3,
        _ => 1,
    }
}
const VALUE_COUNT: usize = {
    let mut words = 0;
    let mut i = 0;
    while i < OPENPBR.len() {
        words += value_width(OPENPBR[i].kind);
        i += 1;
    }
    words
};
/// One sampling-only value follows the OpenPBR inputs in the material record.
pub(crate) const PROGRAM_EMISSION_GUIDE_WORD: usize = VALUE_COUNT;
/// Closure constants and the guide packed into whole vec4s for GPU access.
pub(crate) const VALUE_WORDS: usize = (VALUE_COUNT + 1).next_multiple_of(4);
/// The tap byte after the OpenPBR inputs: glTF occlusion (indirect visibility).
pub(crate) const OCCLUSION_INPUT: usize = OPENPBR.len();
const _: () = assert!(OCCLUSION_INPUT < constants::MATERIAL_INPUT_WORDS * 4);
/// First constant word of OpenPBR parameter `index`.
pub(crate) fn value_word(index: usize) -> usize {
    OPENPBR[..index].iter().map(|p| value_width(p.kind)).sum()
}
/// Channel codes in an input's tap byte.
const CHANNEL_RGB: u8 = 4;
// A constant image tap uses the usual affine UV map with a zero matrix.
// The material installer uses this bit to exclude it from UV-set validation.
const CONSTANT_UV: u32 = 1 << 2;
/// Record flags (MaterialRecord::tag z).
use constants::{FLAG_DOUBLE_SIDED, FLAG_VERTEX_ALPHA};
fn param(name: &str) -> (usize, &'static OpenPbrParam) {
    let index = OPENPBR
        .iter()
        .position(|p| p.name == name)
        .expect("an OpenPBR parameter");
    (index, &OPENPBR[index])
}

/// A texture tap: one table texture with its sampler, read through an affine UV map
/// of TEXCOORD_0 or TEXCOORD_1 (glTF KHR_texture_transform order: scale, rotate, offset).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Tap {
    pub word: u64,
    pub uv: u32,
    transform: glam::Affine2,
}
impl Tap {
    fn plain(word: u64) -> Self {
        Self { word, uv: 0, transform: glam::Affine2::IDENTITY }
    }
    pub(crate) fn from_srt(word: u64, uv: u32, scale: [f32; 2], rotation: f32, offset: [f32; 2]) -> Self {
        let transform = glam::Affine2::from_scale_angle_translation(scale.into(), rotation, offset.into());
        let uv = uv | u32::from(rotation != 0.) * constants::FLAG_UV_BASIS;
        Self { word, uv, transform }
    }
    fn usd_coordinates(mut self, coordinates: crate::import::usd::Coordinates) -> Self {
        use crate::import::usd::Coordinates;
        use glam::{Affine2, Vec2};
        if let Coordinates::St { transform, .. } = coordinates {
            // Mesh UVs and image lookups both use the top-left convention.
            // Convert the input to USD space and the transformed output back.
            let flip_v = Affine2::from_cols(Vec2::X, Vec2::NEG_Y, Vec2::Y);
            self.transform = flip_v * Affine2::from_cols_array(&transform) * flip_v;
        } else if let Some([u, v]) = coordinates.constant() {
            self.uv = CONSTANT_UV;
            self.transform = Affine2::from_cols(Vec2::ZERO, Vec2::ZERO, Vec2::new(u, 1. - v));
        }
        self
    }
    /// Words in the material word buffer: table word, flags (bit 0 TEXCOORD_1, bit 1 the
    /// map turns UV axes so tangent-space normals take derivative tangents), then a
    /// column-major 2x2 matrix and the offset.
    fn words(&self) -> [u32; constants::MATERIAL_TAP_WORDS] {
        let [xx, xy, yx, yy, tx, ty] = self.transform.to_cols_array();
        // Positive repeats and offsets preserve the authored tangent axes.
        // Rotation, reflection, collapsed axes or a different UV set need the
        // transformed derivatives instead.
        let basis = self.uv != 0 || xx <= 0. || yy <= 0. || xy != 0. || yx != 0.;
        [
            self.word as u32,
            self.uv | u32::from(basis) * constants::FLAG_UV_BASIS,
            xx.to_bits(),
            xy.to_bits(),
            yx.to_bits(),
            yy.to_bits(),
            tx.to_bits(),
            ty.to_bits(),
            (self.word >> 32) as u32,
        ]
    }
}
/// A record with its taps, before the word buffer places them.
#[derive(Clone)]
pub(crate) struct RecordBuilder {
    pub(crate) record: MaterialRecord,
    pub(crate) taps: Vec<[u32; constants::MATERIAL_TAP_WORDS]>,
}
impl RecordBuilder {
    /// Every input at its OpenPBR default; single-sided, opaque, no taps.
    pub(crate) fn openpbr() -> Self {
        let mut record = MaterialRecord::zeroed();
        for (index, p) in OPENPBR.iter().enumerate() {
            let word = value_word(index);
            match p.kind {
                OpenPbrKind::Vector3 => record.values[word] = 1.,
                _ => record.values[word..word + p.default.len()].copy_from_slice(p.default),
            }
        }
        Self {
            record,
            taps: Vec::new(),
        }
    }
    pub(crate) fn set(&mut self, name: &str, values: &[f32]) {
        let (index, p) = param(name);
        let word = value_word(index);
        if p.kind == OpenPbrKind::Vector3 && values.len() == 3 {
            let marker = 1u32 << 31;
            if self.record.bound(name) && values[0] == values[1] && values[2] == 1. {
                // Preserve the scalar normal-map path when XYZ is just XY scale.
                self.record.inputs[index] &= !marker;
                self.record.values[word..word + 3].copy_from_slice(&[values[0], 0., 0.]);
                return;
            }
            if !self.record.bound(name) && values.iter().all(|v| *v == 0.) {
                self.record.inputs[index] &= !marker;
            } else {
                self.record.inputs[index] |= marker;
            }
        }
        debug_assert!(values.len() == value_width(p.kind) || (p.kind == OpenPbrKind::Vector3 && values.len() == 1));
        self.record.values[word..word + values.len()].copy_from_slice(values);
    }
    pub(crate) fn get(&self, name: &str) -> &[f32] {
        self.record.get(name)
    }
    pub(crate) fn has_explicit_vector(&self, name: &str) -> bool {
        self.record.inputs[param(name).0] & (1u32 << 31) != 0
    }
    /// Multiply input `input` (an OpenPBR index, or OCCLUSION_INPUT) by `channel` of `tap`.
    fn bind_index(&mut self, input: usize, tap: Tap, channel: u8) -> Result<()> {
        let words = tap.words();
        let index = match self.taps.iter().position(|t| *t == words) {
            Some(index) => index,
            None => {
                self.taps.push(words);
                self.taps.len() - 1
            }
        };
        self.record.inputs[input] = (index as u32 + 1) | u32::from(channel) << 28;
        Ok(())
    }
    pub(crate) fn bind(&mut self, name: &str, tap: Tap, channel: u8) -> Result<()> {
        self.bind_index(param(name).0, tap, channel)
    }
    pub(crate) fn bound(&self, name: &str) -> bool {
        self.record.bound(name)
    }
}
/// glTF material extensions mapped onto OpenPBR inputs here (assets may require them).
/// Read through `extension_value`: enabling a typed gltf feature for one of these would
/// empty that lookup.
pub(crate) const GLTF_OPENPBR_EXTENSIONS: &[&str] = &[
    "KHR_materials_unlit",
    "KHR_materials_clearcoat",
    "KHR_materials_sheen",
    "KHR_materials_specular",
];
/// The installed scene material table. Frames whose material inputs animate take a
/// private copy of the record storage ([`MaterialTable::frame_with_images`]); the rest share `bind`.
pub(crate) struct MaterialTable {
    shared: Option<FrameMaterials>,
    records: Vec<u8>,
    views: Vec<TextureSlot>,
    samplers: Vec<wgpu::Sampler>,
    layout: wgpu::BindGroupLayout,
    boundary_spill: bool,
}
/// One frame slot's material records and the group 1 binding that reads them. Frame
/// values write animated inputs at [`value_location`] through the one change tracker,
/// whose history is per buffer, so each slot's copy receives what it lacks.
pub(crate) struct FrameMaterials {
    pub(crate) shader_errors: wgpu::Buffer,
    pub(crate) authored_normal_bitmap: std::ops::Range<u64>,
    pub(crate) records: wgpu::Buffer,
    pub(crate) bind: wgpu::BindGroup,
    trace_inputs: Option<(Vec<wgpu::TextureView>, Vec<wgpu::Sampler>)>,
    /// The most interior rows per path any staged recording admitted against
    /// this arena (passes::path::record): widening stays within what they need.
    interior_copies: std::sync::atomic::AtomicU64,
}
impl FrameMaterials {
    pub(crate) fn spill_bytes(&self) -> u64 {
        self.authored_normal_bitmap.start
    }
    pub(crate) fn admit_interior_copies(&self, copies: u64) {
        self.interior_copies.fetch_max(copies, std::sync::atomic::Ordering::Relaxed);
    }
    pub(crate) fn interior_copies(&self) -> u64 {
        self.interior_copies.load(std::sync::atomic::Ordering::Relaxed).max(1)
    }
    pub(crate) fn trace_bind(&self,d:&wgpu::Device,layout:&wgpu::BindGroupLayout)->wgpu::BindGroup {
        let (textures,samplers)=self.trace_inputs.as_ref().expect("callable device material descriptors");
        #[cfg(not(target_os="macos"))]
        let binding = crate::binding_abi::staged_material_binding;
        #[cfg(target_os="macos")]
        let binding = |slot| slot;
        let views:Vec<_>=textures.iter().collect();
        let samplers:Vec<_>=samplers.iter().collect();
        d.create_bind_group(&wgpu::BindGroupDescriptor {label:Some("path trace material"),layout,entries:&[
            entry(binding(4),self.shader_errors.as_entire_binding()),entry(0,self.records.as_entire_binding()),
            entry(3,self.records.as_entire_binding()),entry(binding(1),wgpu::BindingResource::TextureViewArray(&views)),
            entry(2,wgpu::BindingResource::SamplerArray(&samplers))]})
    }
}
impl MaterialTable {
    pub(crate) fn set_program_bins(
        &mut self,
        queue: &wgpu::Queue,
        record_count: usize,
        bins: &std::collections::HashMap<u32, u32>,
    ) {
        let shared = self.shared.as_ref();
        apply_program_bins(&mut self.records, record_count, bins, |offset, bytes| {
            if let Some(shared) = shared {
                queue.write_buffer(&shared.records, offset, bytes);
            }
        });
    }

    pub(crate) fn words(&self, offset: usize, len: usize) -> Vec<u32> {
        self.records[offset * 4..(offset + len) * 4].chunks_exact(4)
            .map(|bytes| u32::from_ne_bytes(bytes.try_into().unwrap())).collect()
    }

    pub(crate) fn write_words(&mut self, uploads: &crate::upload::Uploads, offset: usize, words: &[u32]) {
        let offset = offset * 4;
        let bytes = bytemuck::cast_slice(words);
        self.records[offset..offset + bytes.len()].copy_from_slice(bytes);
        if let Some(shared) = &self.shared {
            uploads.write_buffer(&shared.records, offset as u64, bytes);
        }
    }
    pub(crate) fn write_program_emission_guide(&mut self, uploads: &crate::upload::Uploads, record: usize, guide: f32) {
        let values = (record * std::mem::size_of::<MaterialRecord>()
            + std::mem::offset_of!(MaterialRecord, values)) / 4;
        self.write_words(uploads, values + PROGRAM_EMISSION_GUIDE_WORD, &[guide.to_bits()]);
    }

    pub(crate) fn bind(&self) -> &wgpu::BindGroup {
        &self
            .shared
            .as_ref()
            .expect("render-image table needs frame views")
            .bind
    }
    /// Material records then program/medium input words, as bound in group 1.
    pub(crate) fn shared_frame(&self)->&FrameMaterials {self.shared.as_ref().expect("installed material table")}
    pub(crate) fn records(&self) -> &wgpu::Buffer {
        &self
            .shared
            .as_ref()
            .expect("render-image table needs frame views")
            .records
    }
    pub(crate) fn has_render_images(&self) -> bool {
        self.views
            .iter()
            .any(|slot| matches!(slot, TextureSlot::Render(_)))
    }
    pub(crate) fn canonical(&self,r:&Renderer)->Result<FrameMaterials> {
        // Displacement capability analysis already excludes callbacks reading
        // changing render images. Unrelated surface slots use the table's dummy
        // file view in this private geometry-only binding.
        let fallback=self.views.iter().find_map(|slot|match slot {TextureSlot::File(view)=>Some(view),_=>None})
            .context("canonical material table requires its dummy file view")?;
        let views:Vec<_>=self.views.iter().map(|slot|match slot {TextureSlot::File(view)=>view.clone(),_=>fallback.clone()}).collect();
        Ok(frame_materials(r,&self.layout,&self.records,&views,&self.samplers,false,0,false,None,0,0))
    }

    pub(crate) fn frame_with_images(
        &self,
        r: &Renderer,
        images: &[wgpu::TextureView],
        spill_reservation: u64,
        staged: bool,
        motion: Option<&crate::dense::Dense>,
        sparse_bytes: u64,
        authored_normal_bytes: u64,
    ) -> Result<FrameMaterials> {
        let views: Vec<_> = self
            .views
            .iter()
            .map(|slot| match slot {
                TextureSlot::File(view) => view.clone(),
                TextureSlot::Render(index) => images[*index].clone(),
            })
            .collect();
        let limits = r.device.limits();
        let extra = motion.map_or(0, |dense| dense.endpoint_bytes).checked_add(sparse_bytes).context("volume table size")?;
        crate::install::admit_material_table(&limits, (self.records.len() as u64).checked_add(extra).context("material table size")?, 0)?;
        ensure!(SHADER_DIAGNOSTICS_BYTES + 8 + authored_normal_bytes <= limits.max_storage_buffer_binding_size.min(limits.max_buffer_size),
            "surface normal diagnostics exceed the device storage buffer limit");
        Ok(frame_materials(r, &self.layout, &self.records, &views, &self.samplers,self.boundary_spill,
            spill_reservation,staged,motion,sparse_bytes,authored_normal_bytes))
    }
    /// Largest sparse volume region the device storage binding can hold after
    /// this table's fixed records and optional motion-blur endpoint descriptors.
    pub(crate) fn sparse_room(&self, r: &Renderer, motion: Option<&crate::dense::Dense>) -> u64 {
        let limits = r.device.limits();
        let base = (self.records.len() as u64).saturating_add(motion.map_or(0, |dense| dense.endpoint_bytes));
        let room = limits.max_storage_buffer_binding_size.min(limits.max_buffer_size).saturating_sub(base);
        #[cfg(test)]
        let room = motion.and_then(|dense| dense.sparse_available).map_or(room, |available| room.min(available));
        room & !3
    }
}
/// The dielectric interior arena behind the shader diagnostics, as
/// path_boundary.slang addresses it: a header (group count, allocation
/// cursor), one bitmap word per group, then each group's descriptors. The
/// registry constants define it once; this is the host's only encoding.
pub(crate) mod boundary_arena {
    use vork_slang::registry::{PATH_BOUNDARY_GROUP_NODES, PATH_BOUNDARY_HEADER_WORDS, PATH_BOUNDARY_NODE_WORDS};
    const _: () = assert!(PATH_BOUNDARY_GROUP_NODES == u32::BITS, "a group is one bitmap word");
    const HEADER_BYTES: u64 = 4 * PATH_BOUNDARY_HEADER_WORDS as u64;
    const GROUP_BYTES: u64 = 4 * (1 + PATH_BOUNDARY_GROUP_NODES as u64 * PATH_BOUNDARY_NODE_WORDS as u64);
    /// Bytes of a descriptor.
    pub(crate) const NODE_BYTES: u64 = 4 * PATH_BOUNDARY_NODE_WORDS as u64;
    /// The binding size that holds at least `nodes` descriptors.
    pub(crate) fn bytes(nodes: u64) -> u64 {
        super::SHADER_DIAGNOSTICS_BYTES + HEADER_BYTES + nodes.div_ceil(u64::from(PATH_BOUNDARY_GROUP_NODES)) * GROUP_BYTES
    }
    /// Whole groups a binding of `bytes` holds.
    pub(crate) fn groups(bytes: u64) -> u64 {
        bytes.saturating_sub(super::SHADER_DIAGNOSTICS_BYTES + HEADER_BYTES) / GROUP_BYTES
    }
    /// Descriptors a binding of `bytes` holds.
    pub(crate) fn nodes(bytes: u64) -> u64 {
        groups(bytes) * u64::from(PATH_BOUNDARY_GROUP_NODES)
    }
    /// The largest arena binding the device allows, including any
    /// authored-normal tail. Growth, the frame slot's allocation and the
    /// widest row all stop here (a test may lower it).
    pub(crate) fn limit(r: &crate::Renderer) -> u64 {
        let limits = r.device.limits();
        let maximum = u64::from(limits.max_storage_buffer_binding_size).min(limits.max_buffer_size) & !3;
        #[cfg(test)]
        let maximum = r.dielectric_arena_cap.map_or(maximum, |cap| cap.min(maximum));
        maximum
    }
    /// The widest interior row one live path can own, `copies` times over,
    /// in the largest arena after an authored-normal tail of `tail` bytes.
    pub(crate) fn widest_row(r: &crate::Renderer, tail: u64, copies: u64) -> u32 {
        u32::try_from(nodes(limit(r).saturating_sub(tail)) / copies.max(1)).unwrap_or(u32::MAX)
    }
    /// The header words that publish a binding of `bytes`.
    pub(crate) fn header(bytes: u64) -> [u32; 2] {
        const _: () = assert!(PATH_BOUNDARY_HEADER_WORDS == 2);
        [u32::try_from(groups(bytes)).unwrap_or(u32::MAX), 0]
    }
    /// Byte range of the group bitmap after the shader diagnostics.
    #[cfg(test)]
    pub(crate) fn bitmap(bytes: u64) -> std::ops::Range<u64> {
        let start = super::SHADER_DIAGNOSTICS_BYTES + HEADER_BYTES;
        start..start + 4 * groups(bytes)
    }
    #[cfg(test)]
    mod tests {
        use super::*;
        #[test]
        fn encoding_round_trips() {
            for nodes in [1, 31, 32, 33, 64, 1000, 1 << 24] {
                let size = bytes(nodes);
                assert!(self::nodes(size) >= nodes && self::nodes(size) < nodes + 32, "{nodes}");
                assert_eq!(groups(size), nodes.div_ceil(32));
                assert_eq!(header(size), [nodes.div_ceil(32) as u32, 0]);
                // A partial group is not addressable.
                assert_eq!(self::nodes(size + GROUP_BYTES - 4), self::nodes(size));
            }
            assert_eq!(nodes(super::super::SHADER_DIAGNOSTICS_BYTES), 0);
            // Two groups: 2 bitmap words after the header, then 64 descriptors of 14 words.
            let two = bytes(64);
            assert_eq!(bitmap(two), super::super::SHADER_DIAGNOSTICS_BYTES + 8..super::super::SHADER_DIAGNOSTICS_BYTES + 16);
            assert_eq!(two - bitmap(two).end, 64 * NODE_BYTES);
        }
    }
}

fn frame_materials(
    r: &Renderer,
    layout: &wgpu::BindGroupLayout,
    bytes: &[u8],
    views: &[wgpu::TextureView],
    samplers: &[wgpu::Sampler],
    boundary_spill: bool,
    spill_reservation: u64,
    staged: bool,
    motion: Option<&crate::dense::Dense>,
    sparse_bytes: u64,
    authored_normal_bytes: u64,
) -> FrameMaterials {
    let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
    let records = if motion.is_some() || sparse_bytes>0 {
        let records = crate::gpu_memory::buffer(&r.device, &wgpu::BufferDescriptor {
            label: Some("material records"), size: bytes.len() as u64 + motion.map_or(0,|d|d.endpoint_bytes) + sparse_bytes,
            usage, mapped_at_creation: false,
        });
        r.queue.write_buffer(&records, 0, bytes);
        if let Some(dense)=motion { dense.initialize_endpoints(&r.queue, &records); }
        records
    } else { init(&r.device, "material records", bytes, usage) };
    // Staged path admission uses the arena's actual size: the binding up to
    // any authored-normal tail. Raster starts with a small bitmap heap and
    // can request a larger reservation.
    let spill_bytes = if boundary_spill {
        let maximum = boundary_arena::limit(r).saturating_sub(authored_normal_bytes);
        let initial = if staged && spill_reservation != 0 {
            spill_reservation
        } else {
            (maximum / 1024).max(64 << 10).max(spill_reservation)
        };
        initial.min(maximum) & !3
    } else { SHADER_DIAGNOSTICS_BYTES + 8 };
    let label = "material diagnostics and dielectric spill arena";
    let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
    let initialize = |buffer: &wgpu::Buffer| {
        r.queue.write_buffer(buffer,0,bytemuck::cast_slice(&SHADER_DIAGNOSTICS_INIT));
        r.queue.write_buffer(buffer,SHADER_DIAGNOSTICS_BYTES,bytemuck::cast_slice(&boundary_arena::header(buffer.size()-authored_normal_bytes)));
    };
    let binding_bytes = spill_bytes + authored_normal_bytes;
    // A pooled buffer may be reused with its original spill-group layout. An
    // authored bitmap has its own tail and must agree with that layout.
    let shader_errors = if staged && boundary_spill && authored_normal_bytes == 0 {
        r.path_pool.initialized_buffer(&r.device,label,binding_bytes,usage,initialize)
    } else {
        let buffer=crate::gpu_memory::buffer(&r.device,&wgpu::BufferDescriptor {
            label:Some(label),size:binding_bytes,usage,mapped_at_creation:false});
        initialize(&buffer);
        buffer
    };
    let mut views: Vec<_> = views.iter().collect();
    let mut samplers: Vec<_> = samplers.iter().collect();
    views.resize(views.len().max(vork_slang::registry::MATERIAL_TEXTURE_CAPACITY as usize),views[0]);
    samplers.resize(samplers.len().max(vork_slang::registry::MATERIAL_SAMPLER_CAPACITY as usize),samplers[0]);
    let bind = r.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("material table"),
        layout,
        entries: &[
            entry(4, shader_errors.as_entire_binding()),
            entry(0, records.as_entire_binding()),
            entry(3, records.as_entire_binding()),
            entry(1, wgpu::BindingResource::TextureViewArray(&views)),
            entry(2, wgpu::BindingResource::SamplerArray(&samplers)),
        ],
    });
    let trace_inputs=(!r.noop() && r.path_unavailable.is_none() && r.device.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY)).then(||
        (views.into_iter().cloned().collect(),samplers.into_iter().cloned().collect()));
    let authored_normal_bitmap = shader_errors.size() - authored_normal_bytes..shader_errors.size();
    FrameMaterials { records, bind, shader_errors, authored_normal_bitmap, trace_inputs, interior_copies: Default::default() }
}
// The install-time capability key is defined beside the Slang variant it selects.
pub(crate) use crate::forward_variant::{
    FeatureMask, FEATURE_ANISOTROPY, FEATURE_COAT_ANISOTROPY, FEATURE_FILM, FEATURE_SUBSURFACE, FEATURE_HAIR, FEATURE_SCATTERING, FEATURE_INSTALLED, FEATURE_WEIGHTED_IOR, FEATURE_GLTF_TINT, FEATURE_COAT, FEATURE_ELLIPSE, FEATURE_FINITE, FEATURE_FUZZ, FEATURE_RECTANGLE,
    FEATURE_SHADOW_RAYS, FEATURE_TRANSMISSION, FEATURE_SOLID_TRANSMISSION, FEATURE_LIT, FEATURE_LOBES, FEATURE_MASK, FEATURE_PUNCTUAL, FEATURE_SPECIALIZED, FEATURE_TINT,
    SHADING_LAYERS, SHADING_METAL,
};
const _: () = assert!(OCCLUSION_INPUT + 1 == crate::forward_variant::TEXTURE_FEATURES);
const _: () = assert!(OCCLUSION_INPUT + 2 < 44);

/// Bound drawn (layout, capability) permutations before requesting pipelines.
/// Excess keys share their conservative union. If the mandatory layouts alone
/// exceed the budget, use generic shading for those drawn roles instead.
pub(crate) fn bound_features(
    materials: &mut [Material],
    drawn: impl Iterator<Item = (crate::geometry::VertexLayout, usize)>,
) {
    // Program controls compile distinct entry modules even for identical masks.
    // Folding masks across programs cannot make those pipelines shareable.
    let mut programs = std::collections::HashMap::<_, std::collections::HashSet<_>>::new();
    for (layout, index) in drawn {
        programs.entry(materials[index].program).or_default().insert((layout, index));
    }
    for drawn in programs.into_values() {
        let keys: std::collections::HashSet<_> = drawn
            .iter()
            .map(|&(layout, i)| (layout, materials[i].features))
            .collect();
        if keys.len() > constants::SCENE_SHADING_VARIANTS {
            let layouts: std::collections::HashSet<_> =
                drawn.iter().map(|&(layout, _)| layout).collect();
            let mut union = keys.into_iter().fold(0, |a, (_, b)| a | b);
            if layouts.len() > constants::SCENE_SHADING_VARIANTS {
                // The layouts alone exceed the budget, so use the common all-capability mask.
                union = FeatureMask::from(SHADING_LAYERS | SHADING_METAL);
            }
            for (_, i) in drawn {
                materials[i].features = union;
            }
        }
    }
}
/// The key of a kernel any installed material can reach (path transport): the
/// union of every material's key and of the material facts no single raster key
/// carries. One rule for every scene; a material that is installed but never
/// drawn still counts, so the key follows the scene and not the view.
pub(crate) fn installed_features(materials: &[Material]) -> FeatureMask {
    materials.iter().fold(FEATURE_SPECIALIZED | FEATURE_INSTALLED, |union, m| {
        union | m.features
            | if m.subsurface { FEATURE_SUBSURFACE } else { 0 }
            | if m.hair { FEATURE_HAIR } else { 0 }
            | if m.scattering { FEATURE_SCATTERING } else { 0 }
            | if m.null_connection { crate::forward_variant::FEATURE_NULL_CONNECTION } else { 0 }
            | if m.surface_coverage { crate::forward_variant::FEATURE_SURFACE_COVERAGE } else { 0 }
    })
}
/// One OpenPBR input's texture capability in the installed shading key.
pub(crate) fn texture_feature(input: &str) -> FeatureMask {
    1 << (param(input).0 + 2)
}
#[derive(PartialEq)]
pub(crate) struct Material {
    pub(crate) closest_coverage: ClosestCoverage,
    pub(crate) medium_boundary: bool,
    /// See `PendingMaterial::zero_opacity`.
    pub(crate) zero_opacity: bool,
    pub(crate) program: u32,
    /// Highest named slot read by an installed table tap, plus one.
    pub(crate) table_attribute_slots: u8,
    /// Source-domain emission may be nonzero in a sample: builtin emission or
    /// the shared surface closure evaluation.
    pub(crate) source_emission: bool,
    /// Every possible emitted point has spatially constant emission and opacity
    /// (matches `FLAG_CONSTANT_PROGRAM_EMISSION`).
    pub(crate) constant_emission: bool,
    pub(crate) hair: bool,
    /// May select physical fibre scattering; diffuse-only Hair is excluded.
    pub(crate) physical_hair: bool,
    /// A returned closure can have a subsurface lobe: the weight is nonzero,
    /// textured or tracked, or a program's proofs leave it possible.
    pub(crate) subsurface: bool,
    /// A final closure may scatter; applied only after any authored lit stage.
    pub(crate) scattering: bool,
    /// Can a sampled lighting term contribute to this camera material?
    pub(crate) receives_lighting: bool,
    pub(crate) features: FeatureMask,
    pub(crate) transparent: bool,
    /// Any possible transmission (thin or solid), independent of alpha coverage.
    pub(crate) transmissive: bool,
    /// A closure can require a solid screen-receiver query. Thin sheets only sample colour.
    pub(crate) solid_transmission: bool,
    /// Whether a single closure may use the rough, thin-film solid-glass return.
    pub(crate) coated_glass_return: bool,
    /// May absorb over a straight occupied light connection.
    pub(crate) solid_absorption: bool,
    /// May participate in the refractive photon caustic chain.
    pub(crate) caustic_caster: bool,
    /// May participate in the reflective photon caustic chain (polished metals/mirrors).
    pub(crate) reflective_caster: bool,
    /// May satisfy `photon_receiver(c)` to deposit and gather refractive photon caustics.
    pub(crate) photon_receiver: bool,
    /// May produce a thin sheet, including program or animated closures.
    pub(crate) thin_transmission: bool,
    /// See `PendingMaterial::null_connection`.
    pub(crate) null_connection: bool,
    /// Proven full-coverage opaque shadow blocker without vertex alpha.
    pub(crate) opaque_blocker: bool,
    #[cfg(test)]
    pub(crate) shadow_coverage: bool,
    /// Cutout or blended surface coverage, independently of transparent shadows.
    pub(crate) surface_coverage: bool,
    pub(crate) fractional_coverage: bool,
    pub(crate) coverage_inputs: CoverageInputs,
    pub(crate) ray_coverage_uses_corners: bool,
    /// Material coverage can change without an object transform.
    pub(crate) shadow_animated: bool,
    pub(crate) alpha_mask: bool,
    /// Camera coverage is hashed per triangle for this material.
    pub(crate) dithered: bool,
    pub(crate) double_sided: bool,
    /// Native solid material groups retain opaque exit faces. glTF uses each
    /// material's sidedness; its finite volumes are already double-sided.
    pub(crate) preserve_solid_backfaces: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CoverageInputs { Table, Attribute, Program }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ClosestCoverage { Full, Empty, Filtered }

impl Material {
    /// A light connection can pass through a geometrically full surface.
    pub(crate) fn may_filter_connection(&self) -> bool {
        self.surface_coverage || self.transmissive
    }

    pub(crate) fn camera_shadow_caster_program(&self, ray_refraction: bool) -> bool {
        self.program != 0 && if ray_refraction {
            self.may_filter_connection() || self.hair
        } else {
            // install_program_zero_coverage stores geometry_opacity = 0 for empty programs.
            self.closest_coverage != ClosestCoverage::Empty
                && (self.closest_coverage == ClosestCoverage::Filtered || self.transmissive)
        }
    }
}

// Texture installation precedes the single scene-wide material-record upload.
#[derive(Clone)]
pub(crate) struct PendingMaterial {
    pub(crate) hair: bool,
    /// May select physical fibre scattering; diffuse-only Hair is excluded.
    pub(crate) physical_hair: bool,
    pub(crate) record: MaterialRecord,
    /// Source glTF accessor sets feeding the two packed UV channels.
    pub(crate) uv_sources: [u32; 2],
    emission_animated: bool,
    pub(crate) source_emission: bool,
    /// Texture taps; install appends them to the word buffer and points tag y at them.
    pub(crate) taps: Vec<[u32; constants::MATERIAL_TAP_WORDS]>,
    alpha_mask: bool,
    double_sided: bool,
    preserve_solid_backfaces: bool,
    transparent: bool,
    pub(crate) program_coverage: Option<ClosestCoverage>,
    opacity_animated: bool,
    // Reserves shader features even when their initial weights are zero.
    shading: u8,
    response_animated: FeatureMask,
    /// Per-field animation proof for material-emitter receiver admission.
    /// Possible program responses, replaced by compiler proofs at installation.
    pub(crate) response_program: FeatureMask,
    pub(crate) zero_surface_metal: bool,
    pub(crate) zero_program_absorption_depth: bool,
    pub(crate) zero_program_base_weight: bool,
    pub(crate) program_blocks_straight_crossing: bool,
    // An animated material's name: its record must not merge with an identical static one.
    unique: Option<String>,
    // Reserves the transmission path: a nonzero weight or a track on it.
    pub(crate) transmissive: bool,
    /// A Blend program: its draws shade each lobe (FEATURE_LOBES).
    pub(crate) lobes: bool,
    /// A program with a lit stage (FEATURE_LIT).
    pub(crate) lit: bool,
}
// Records hold table indices, so record bytes identify a material.
pub(crate) type MaterialKey = Vec<u8>;

// The installer tests whether a bound input can take the required value.
// At a hit the same fields already contain their evaluated values.
macro_rules! pane_scalar_requirements {
    ($first:ident = $required:literal, $($field:ident = $value:literal),+ $(,)?) => {
        const PANE_SCALARS: &[(&str, f32)] = &[(stringify!($first), $required), $((stringify!($field), $value)),+];
        pub(crate) const PANE_SCALAR_MISMATCH: &str =
            concat!("(c.", stringify!($first), "!=", stringify!($required),
                $(" || c.", stringify!($field), "!=", stringify!($value),)+ ")");
    };
}

pane_scalar_requirements!(
    geometry_opacity = 1., transmission_weight = 1., specular_roughness = 0., base_metalness = 0.,
    coat_weight = 0., fuzz_weight = 0., thin_film_weight = 0., transmission_dispersion_scale = 0.,
);

impl PendingMaterial {
    pub(crate) fn may_sample_specular(&self) -> bool {
        self.record.tag[0] != 0 || self.unique.is_some() || self.hair ||
            ["base_metalness", "specular_weight", "coat_weight", "thin_film_weight", "transmission_weight"]
                .iter().any(|name| self.record.bound(name) || self.record.get(name)[0] != 0.)
    }

    /// Transmission, unlit emission and dielectric-only specular use glTF shading semantics.
    pub(crate) fn gltf_tint(&self) -> bool {
        self.record.tag[2] & constants::FLAG_VERTEX_COLOR != 0
            && (self.transmissive || self.record.tag[2] &
                (vork_slang::registry::FLAG_GLTF_UNLIT | vork_slang::registry::FLAG_GLTF_DIELECTRIC_SPECULAR) != 0)
    }

    /// Static unbound zero coverage needs no draw. Vertex-alpha draws retain
    /// ordinary coverage when their sampling policy could vary.
    pub(crate) fn zero_opacity(&self) -> bool {
        !crate::proofs::Group::Coverage.disabled() && self.record.tag[0] == 0 && !self.opacity_animated
            && self.record.tag[2] & constants::FLAG_VERTEX_ALPHA == 0
            && !self.record.bound("geometry_opacity") && self.record.get("geometry_opacity") == [0.]
            && !self.record.bound("alpha_cutoff") && self.record.get("alpha_cutoff") != [0.]
    }

    /// Install the same blocker proof for fixed builtin inputs. The header is
    /// part of the static edit facts, so edits that change the proof reinstall.
    fn install_builtin_blocker(&mut self) {
        if self.transmissive || self.opacity_animated || self.record.tag[2] & FLAG_VERTEX_ALPHA != 0
            || ["geometry_opacity", "alpha_cutoff", "transmission_weight"].iter().any(|name| self.record.bound(name))
        {
            return;
        }
        if self.full_constant_opacity() {
            self.record.tag[2] |= vork_slang::registry::FLAG_OPAQUE_BLOCKER;
        }
    }

    // std_opacity thresholds the product before the hit builds its closure.
    fn full_constant_opacity(&self) -> bool {
        let opacity = self.record.get("geometry_opacity")[0];
        let cutoff = self.record.get("alpha_cutoff")[0];
        if cutoff < 0. { opacity >= 1. } else { opacity >= cutoff }
    }

    /// A material program's record: OpenPBR defaults with the authored coverage.
    pub(crate) fn program(id: u32, double_sided: bool) -> Self {
        let mut record = RecordBuilder::openpbr().record;
        record.tag[0] = id;
        let mut material = Self {
            record,
            uv_sources: [0, 1],
            emission_animated: false,
            source_emission: false,
            taps: Vec::new(),
            alpha_mask: false,
            double_sided: false,
            preserve_solid_backfaces: true,
            transparent: false,
            program_coverage: None,
            opacity_animated: false,
            shading: 0,
            response_animated: 0,
            zero_surface_metal: false,
            zero_program_absorption_depth: false,
            zero_program_base_weight: false,
            program_blocks_straight_crossing: false,
            response_program: if id != 0 {FEATURE_ANISOTROPY|FEATURE_COAT_ANISOTROPY|FEATURE_FILM|FEATURE_COAT|FEATURE_FUZZ|FEATURE_TINT|FEATURE_WEIGHTED_IOR|FEATURE_SUBSURFACE|FEATURE_SCATTERING} else {0},
            unique: None,
            transmissive: false,
            lobes: false,
            lit: false,
            hair: false,
            physical_hair: false,
        };
        material.coverage(double_sided);
        material
    }
    /// A medium-only material retains its closed boundary without a visible shell.
    pub(crate) fn medium_boundary() -> Self {
        let mut material = Self::program(0, false);
        let mut builder = RecordBuilder::openpbr();
        builder.set("geometry_opacity", &[0.]);
        material.record = builder.record;
        material.record.tag[2] |= vork_slang::registry::FLAG_MEDIUM_BOUNDARY;
        material.integrate_opacity(Some(vork_scene::Opacity::Transmittance), false, false);
        material
    }
    /// Programs can vary opacity/transmission per point. Reserve their passes
    /// at install; the evaluated closure determines the contribution per sample.
    pub(crate) fn integrate_opacity(&mut self, method: Option<vork_scene::Opacity>, transmission: bool, animated: bool) {
        self.transmissive |= transmission;
        self.transparent = self.transmissive || method==Some(vork_scene::Opacity::Transmittance);
        let method=method.unwrap_or(if self.transmissive {vork_scene::Opacity::Transmittance} else {vork_scene::Opacity::Coverage});
        self.alpha_mask |= method == vork_scene::Opacity::Coverage && !self.transmissive;
        self.record.extra[1] = match method { vork_scene::Opacity::Transmittance => 1., vork_scene::Opacity::Coverage => 2. };
        self.opacity_animated |= animated;
    }
    /// Authored sidedness.
    fn coverage(&mut self, double_sided: bool) {
        self.double_sided = double_sided;
        self.record.tag[2] =
            (self.record.tag[2] & !FLAG_DOUBLE_SIDED) | u32::from(double_sided) * FLAG_DOUBLE_SIDED;
    }
    /// Bit n: a tap reads TEXCOORD_n.
    pub(crate) fn uv_sets(&self) -> u8 {
        self.taps
            .iter()
            .filter(|tap| tap[1] & constants::MATERIAL_ATTRIBUTE_FLAG == 0 || tap[1] & vork_slang::registry::MATERIAL_PRODUCT_FLAG != 0)
            .filter(|tap| tap[1] & CONSTANT_UV == 0)
            .fold(0, |sets, tap| {
                sets | 1 << (tap[1] & constants::FLAG_UV_SECOND)
            })
    }
    /// Table candidates can use the compact corner record (including imported vertex alpha)
    /// unless an opacity input reads a named attribute. Program coverage uses its shader.
    pub(crate) fn coverage_inputs(&self) -> CoverageInputs {
        if self.record.tag[0] != 0 { return CoverageInputs::Program; }
        let attribute = ["geometry_opacity", "alpha_cutoff"].iter().any(|name| {
            let tap = self.record.inputs[param(name).0] & constants::MATERIAL_TAP_INDEX_MASK;
            tap.checked_sub(1).and_then(|index| self.taps.get(index as usize))
                .is_some_and(|tap| tap[1] & constants::MATERIAL_ATTRIBUTE_FLAG != 0)
        });
        if attribute { CoverageInputs::Attribute } else { CoverageInputs::Table }
    }
    fn closest_coverage(&self) -> ClosestCoverage {
        use ClosestCoverage::*;
        if crate::proofs::Group::Coverage.disabled() { return Filtered; }
        if !self.surface_coverage() { return Full; }
        if self.record.tag[0] != 0 { return self.program_coverage.unwrap_or(Filtered); }
        if self.opacity_animated || self.record.tag[2] & FLAG_VERTEX_ALPHA != 0
            || self.record.bound("geometry_opacity") || self.record.bound("alpha_cutoff") {
            return Filtered;
        }
        let opacity = self.record.get("geometry_opacity")[0];
        let cutoff = self.record.get("alpha_cutoff")[0];
        if cutoff >= 0. {
            if opacity >= cutoff { Full } else { Empty }
        } else if opacity >= 1. { Full } else if opacity <= 0. { Empty } else { Filtered }
    }
    pub(crate) fn surface_coverage(&self) -> bool {
        self.record.extra[1] > 0.
    }
    pub(crate) fn key(&self) -> MaterialKey {
        let mut key = bytemuck::bytes_of(&self.record).to_vec();
        key.extend_from_slice(bytemuck::cast_slice(&self.taps));
        key.extend_from_slice(bytemuck::cast_slice(&self.uv_sources));
        key.push(u8::from(self.preserve_solid_backfaces));
        key.push(u8::from(self.program_blocks_straight_crossing));
        key.push(self.closest_coverage() as u8);
        if let Some(name) = &self.unique {
            key.extend_from_slice(name.as_bytes());
        }
        key
    }

    /// Shared by pre-pipeline technique selection and the final scene plan.
    /// Programs, tracks and texture-driven wall type remain conservative.
    /// Whether this built-in material has constant optical boundary parameters
    /// (allowing `optical_boundary_hit` to skip texture sampling and `HitSurface`),
    /// plus whether `matched_interior_surface` is statically known.
    pub(crate) fn builtin_constant_boundary_flags(&self, flags: u32) -> u32 {
        if self.record.tag[0] != 0
            || self.unique.is_some()
            || !self.transmissive
            || crate::proofs::Group::Constant.disabled()
        {
            return 0;
        }
        if !self.record.constant_solid_wall()
            || self.record.bound("transmission_weight")
            || !(self.record.get("transmission_weight")[0] > 0.)
            || self.record.bound("specular_ior")
            || self.record.bound("specular_weight")
            || self.record.bound("transmission_dispersion_scale")
            || self.record.bound("transmission_dispersion_abbe_number")
            || self.record.bound("transmission_color")
            || self.record.bound("transmission_depth")
        {
            return 0;
        }
        let mut out = vork_slang::registry::FLAG_CONSTANT_BOUNDARY;
        // Check matched_interior_surface(h) conditions:
        // geometry_opacity==1 && transmission_weight==1 && base_metalness==0 &&
        // coat_weight==0 && fuzz_weight==0 && thin_film_weight==0 &&
        // surface_transmission_tint(c)==float3(1.).
        let gltf_tint = flags & vork_slang::registry::FLAG_VERTEX_COLOR != 0;
        let depth = self.record.get("transmission_depth")[0];
        let trans_color = self.record.get("transmission_color");
        let tint_unit = if gltf_tint {
            None
        } else if depth > 0. {
            Some(true)
        } else {
            Some(trans_color.iter().all(|&c| c.max(0.0).sqrt() == 1.0))
        };
        let opacity_unit = if flags & constants::FLAG_VERTEX_ALPHA != 0
            || self.record.bound("geometry_opacity")
            || self.record.bound("alpha_cutoff")
        {
            None
        } else {
            let opacity = self.record.get("geometry_opacity")[0];
            let cutoff = self.record.get("alpha_cutoff")[0];
            Some(if cutoff < 0. { opacity == 1.0 } else { opacity >= cutoff })
        };
        let scalar_eq = |name: &str, target: f32| -> Option<bool> {
            (!self.record.bound(name)).then(|| self.record.get(name)[0] == target)
        };
        let checks = [
            Some(self.record.get("transmission_weight")[0] == 1.0),
            scalar_eq("base_metalness", 0.0),
            scalar_eq("coat_weight", 0.0),
            scalar_eq("fuzz_weight", 0.0),
            scalar_eq("thin_film_weight", 0.0),
            opacity_unit,
            tint_unit,
        ];
        if checks.iter().any(|&c| c == Some(false)) {
            out |= vork_slang::registry::FLAG_BOUNDARY_MATCH_KNOWN;
        } else if checks.iter().all(|&c| c == Some(true)) {
            out |= vork_slang::registry::FLAG_BOUNDARY_MATCH_KNOWN
                | vork_slang::registry::FLAG_BOUNDARY_MATCH_SURFACE;
        }
        out
    }

    pub(crate) fn solid_transmission(&self) -> bool {
        self.wall_transmission(false)
    }
    /// Unlike pass reservation, a diagnostic needs evidence of a solid wall.
    pub(crate) fn known_solid_transmission(&self) -> bool {
        self.transmissive && if self.record.tag[0] == 0 {
            self.record.constant_solid_wall()
        } else {
            self.record.tag[2] & vork_slang::registry::FLAG_CONSTANT_BOUNDARY != 0
        }
    }
    pub(crate) fn pane_candidate(&self) -> bool {
        if self.record.tag[0] != 0 || !self.solid_transmission() { return false; }
        if self.unique.is_some() { return true; }

        // The straight null connection already owns clear, index-matched interfaces.
        let fixed = |input, value| !self.record.bound(input) && self.record.get(input)[0] == value;
        let index_matched = fixed("specular_ior", 1.)
            || self.weighted_optical_ior() && fixed("specular_weight", 0.);
        if index_matched && (fixed("transmission_depth", 0.) ||
            !self.record.bound("transmission_color") && self.record.get("transmission_color") == [1.; 3]) {
            return false;
        }
        PANE_SCALARS.iter().all(|&(field, required)| {
            self.record.bound(field) || if field == "geometry_opacity" {
                self.record.bound("alpha_cutoff") || self.full_constant_opacity()
            } else { self.record.get(field)[0] == required }
        })
    }
    pub(crate) fn solid_absorption(&self) -> bool {
        self.solid_transmission() && !self.zero_program_absorption_depth && (self.record.tag[0]!=0 || self.unique.is_some()
            || (self.record.get("transmission_depth")[0]>0. || self.record.bound("transmission_depth"))
                && (self.record.get("transmission_color").iter().any(|&v|v<1.) || self.record.bound("transmission_color")))
    }
    /// Whether this material can participate in the refractive photon caustic chain.
    /// Excludes thin sheets, full metals, rough non-dispersive glass, and clear
    /// index-matched null solids (which pass straight light without focusing).
    pub(crate) fn caustic_caster(&self) -> bool {
        if !self.solid_transmission() { return false; }
        if self.record.tag[0] != 0 || self.unique.is_some() { return true; }
        if !self.record.bound("base_metalness") && self.record.get("base_metalness")[0] >= 1. {
            return false;
        }
        if !self.record.bound("specular_roughness")
            && self.record.get("specular_roughness")[0] > 0.25
            && !self.record.bound("transmission_dispersion_scale")
            && self.record.get("transmission_dispersion_scale")[0] == 0.
        {
            return false;
        }
        let fixed = |input, value| !self.record.bound(input) && self.record.get(input)[0] == value;
        let index_matched = fixed("specular_ior", 1.)
            || self.weighted_optical_ior() && fixed("specular_weight", 0.);
        if index_matched && fixed("transmission_dispersion_scale", 0.) {
            return false;
        }
        true
    }
    /// Whether this material can cast reflective photon caustics (pure polished
    /// conductors/mirrors matching `photon_reflective_caster` in path_photons.slang,
    /// disjoint from `photon_receiver`).
    pub(crate) fn reflective_caster(&self) -> bool {
        if self.hair || self.record.tag[0] != 0 || self.unique.is_some() {
            return false;
        }
        if !self.record.bound("base_weight") && self.record.get("base_weight")[0] <= 0. {
            return false;
        }
        if self.record.bound("base_metalness") || self.record.get("base_metalness")[0] < 1.0 {
            return false;
        }
        if self.record.bound("fuzz_weight") || self.record.get("fuzz_weight")[0] > 0.0 {
            return false;
        }
        if self.record.bound("specular_roughness") || self.record.get("specular_roughness")[0] > 0.15 {
            return false;
        }
        true
    }
    /// Whether this material can satisfy `photon_receiver(c)` in the photon caustic pass.
    /// Admits any non-hair surface that may produce a non-zero diffuse or fuzz lobe
    /// (`(base_weight > 0 && base_metalness < 1 && transmission_weight < 1) || fuzz_weight > 0`),
    /// while excluding pure glass, pure metals, and programs proven to produce neither.
    pub(crate) fn photon_receiver(&self) -> bool {
        if self.hair { return false; }
        if self.record.tag[0] != 0 || self.unique.is_some() {
            return !self.zero_program_base_weight || (self.response_program & FEATURE_FUZZ) != 0;
        }
        let fixed_le = |input, limit| !self.record.bound(input) && self.record.get(input)[0] <= limit;
        let fixed_ge = |input, limit| !self.record.bound(input) && self.record.get(input)[0] >= limit;
        let has_base_diffuse = !(fixed_le("base_weight", 0.)
            || fixed_ge("base_metalness", 1.)
            || fixed_ge("transmission_weight", 1.));
        let has_fuzz = !fixed_le("fuzz_weight", 0.);
        has_base_diffuse || has_fuzz
    }
    pub(crate) fn thin_receiver(&self, tracks: &std::collections::BTreeMap<String, std::collections::BTreeSet<String>>) -> bool {
        if self.record.tag[0] != 0 {
            return self.transmissive && !self.known_solid_transmission() && !self.program_blocks_straight_crossing;
        }
        let animated = self.unique.as_ref().and_then(|name| tracks.get(name))
            .is_some_and(|fields| fields.contains("geometry_thin_walled"));
        self.possible_wall(true, animated)
    }
    fn wall_transmission(&self,thin: bool) -> bool {
        self.possible_wall(thin, self.unique.is_some())
    }
    fn possible_wall(&self, thin: bool, animated: bool) -> bool {
        if !thin && self.record.tag[2] & vork_slang::registry::FLAG_NO_SOLID_BOUNDARY != 0 {
            return false;
        }
        let input=param("geometry_thin_walled").0;
        self.transmissive && (self.record.tag[0]!=0 || animated
            || (self.record.values[value_word(input)]!=0.)==thin
            || self.record.inputs[input]&constants::MATERIAL_TAP_INDEX_MASK!=0)
    }
    /// Whether a covered point of this material can pass a straight path
    /// connection: bsdf.slang `transport_null_boundary` can hold for one of its
    /// closures. That needs transmission, and then either a thin sheet (whose
    /// delta depends on roughness and the incident medium, known per crossing)
    /// or a solid whose prepared index equals one. A solid with unit specular
    /// weight, no dispersion and a constant index other than one always
    /// refracts, so it blocks. Programs, tracks and bound inputs stay possible.
    pub(crate) fn null_connection(&self) -> bool {
        if self.program_blocks_straight_crossing { return false; }
        self.wall_transmission(true) || self.transmissive && (self.weighted_optical_ior()
            || self.record.bound("specular_ior") || self.record.get("specular_ior")[0]==1.
            || self.record.bound("transmission_dispersion_scale") || self.record.get("transmission_dispersion_scale")[0]>0.)
    }
    /// Whether this built-in material can evaluate as a rough thin-walled
    /// transmitting sheet (`geometry_thin_walled`, `transmission_weight > 0`,
    /// `specular_roughness > 0`, and `dielectric_ior != 1`).
    pub(crate) fn rough_thin_transmission(&self) -> bool {
        if self.record.tag[0] != 0 || !self.wall_transmission(true) { return false; }
        if self.unique.is_some() { return true; }
        let rough = self.record.bound("specular_roughness") || self.record.get("specular_roughness")[0] > 0.;
        if !rough { return false; }
        let ior_ne_one = self.record.bound("specular_ior") || self.record.get("specular_ior")[0] != 1.
            || self.record.bound("transmission_dispersion_scale") || self.record.get("transmission_dispersion_scale")[0] > 0.;
        ior_ne_one && (self.record.bound("base_metalness") || self.record.get("base_metalness")[0] < 1.)
    }
    pub(crate) fn emits(&self) -> bool {
        if self.record.tag[0]!=0 {self.source_emission} else {
            self.emission_animated || (self.record.get("emission_luminance")[0]>0. && self.record.get("emission_color")!=[0.;3])
        }
    }
    pub(crate) fn physical_emitter(&self) -> bool {self.emits() && !self.transparent && !self.zero_opacity()}

    pub(crate) fn set_emission_guide(&mut self, luminance: f32) {
        self.record.values[PROGRAM_EMISSION_GUIDE_WORD] = luminance;
    }

    pub(crate) fn install_program_emission(&mut self, rgb: [f32; 3]) {
        if crate::proofs::Group::Constant.disabled() { return; }
        let color = value_word(param("emission_color").0);
        self.record.values[color..color+3].copy_from_slice(&rgb);
        self.record.values[value_word(param("emission_luminance").0)] = 1.;
        self.record.tag[2] |= vork_slang::registry::FLAG_CONSTANT_PROGRAM_EMISSION;
    }
    /// The program's coverage is proven zero for every evaluation. Consumers
    /// that read the table record instead of linking the program (screen
    /// shadow candidates, for one) see that proof, not the default opacity.
    pub(crate) fn install_program_zero_coverage(&mut self) {
        if crate::proofs::Group::Coverage.disabled() { return; }
        self.record.values[value_word(param("geometry_opacity").0)] = 0.;
    }
    /// Every possible source has point-independent emission and coverage.
    /// Numeric emission/opacity tracks still read the current record. Layer tracks
    /// can introduce directional attenuation, so their initial zero is no proof.
    pub(crate) fn constant_source_emission(&self) -> bool {
        if crate::proofs::Group::Constant.disabled() { return false; }
        !self.emits() || ((self.record.tag[0] == 0 || self.record.tag[2] & vork_slang::registry::FLAG_CONSTANT_PROGRAM_EMISSION != 0)
            && self.record.tag[2] & (FLAG_VERTEX_ALPHA | vork_slang::registry::FLAG_GLTF_UNLIT) == 0
            && ["emission_color", "emission_luminance", "geometry_opacity", "alpha_cutoff",
                "coat_weight", "fuzz_weight"].iter().all(|name| !self.record.bound(name))
            && self.record.get("coat_weight")[0] == 0.
            && self.record.get("fuzz_weight")[0] == 0.
            && self.response_animated & (FEATURE_COAT | FEATURE_FUZZ) == 0)
    }

    fn weighted_optical_ior(&self) -> bool {
        self.record.tag[2] & vork_slang::registry::FLAG_GLTF_DIELECTRIC_SPECULAR == 0
            && self.weighted_ior()
    }

    pub(crate) fn weighted_ior(&self) -> bool {
        (self.response_program & FEATURE_WEIGHTED_IOR != 0)
            || self.response_animated & FEATURE_WEIGHTED_IOR != 0
            || self.record.get("specular_weight")[0] != 1.
            || self.record.bound("specular_weight")
    }

    pub(crate) fn scattering(&self) -> bool {
        self.hair || if self.record.tag[0]!=0 {
            self.response_program & FEATURE_SCATTERING!=0
        } else {
            self.response_animated & FEATURE_SCATTERING!=0
                || ["base_weight","specular_weight","coat_weight","fuzz_weight","transmission_weight","subsurface_weight"]
                    .into_iter().any(|input|self.record.get(input)[0]!=0. || self.record.bound(input))
        }
    }

    pub(crate) fn finish(&self) -> Material {
        let value = |name| self.record.values[value_word(param(name).0)];
        let solid_transmission = self.solid_transmission();
        let mut features = FEATURE_SPECIALIZED;
        if self.transmissive { features |= FEATURE_TRANSMISSION; }
        if solid_transmission { features |= FEATURE_SOLID_TRANSMISSION; }
        for input in 0..=OCCLUSION_INPUT {
            if self.record.inputs[input] & (constants::MATERIAL_TAP_INDEX_MASK | (1u32 << 31)) != 0 {
                features |= 1 << (input + 2);
            }
        }
        // Tracks retain both layers; programs use their compiled response proofs.
        let dynamic_layers = self.shading & SHADING_LAYERS != 0;
        if dynamic_layers || self.response_program & FEATURE_COAT != 0 || value("coat_weight") > 0. {
            features |= FEATURE_COAT;
        }
        if dynamic_layers || self.response_program & FEATURE_FUZZ != 0 || value("fuzz_weight") > 0. {
            features |= FEATURE_FUZZ;
        }
        // Any animated material may animate specular_color. Keep F82 in that case.
        if self.unique.is_some()
            || self.response_program & FEATURE_TINT != 0
            || self.record.values[value_word(param("specular_color").0)..][..3] != [1.; 3]
            || self.record.inputs[param("specular_color").0]
                & constants::MATERIAL_TAP_INDEX_MASK
                != 0
        {
            features |= FEATURE_TINT;
        }
        // Hair programs return a separate typed closure, not arbitrary OpenPBR
        // fields. Their Chiang roughness/coat and diffuse fallback do not use
        // the ordinary surface anisotropy or thin-film response.
        let programmed_response = if self.hair {0} else {self.response_program};
        for (input, capability) in [("specular_roughness_anisotropy", FEATURE_ANISOTROPY),("coat_roughness_anisotropy",FEATURE_COAT_ANISOTROPY), ("thin_film_weight", FEATURE_FILM)] {
            let i = param(input).0;
            if (self.response_animated | programmed_response) & capability != 0 || value(input) > 0.
                || self.record.inputs[i] & constants::MATERIAL_TAP_INDEX_MASK != 0 {
                features |= capability;
            }
        }
        if features & FEATURE_COAT_ANISOTROPY != 0 {features |= FEATURE_ANISOTROPY;}
        // Only rough solid film interfaces sample the coated scattering atlas.
        // Programs and animation can change these inputs after installation.
        let coated_glass_return = solid_transmission && features & FEATURE_FILM != 0
            && (self.record.tag[0] != 0 || self.unique.is_some()
                || ((value("thin_film_thickness") > 0. || self.record.bound("thin_film_thickness"))
                    && (value("base_metalness") < 1. || self.record.bound("base_metalness"))
                    && (value("specular_roughness") != 0. || self.record.bound("specular_roughness")
                        || self.record.bound("geometry_normal"))));
        // The same three sources as the responses above. A material fact, not a
        // key bit: only a transport kernel's scene union reads it (installed_features).
        let subsurface = (self.response_animated | self.response_program) & FEATURE_SUBSURFACE != 0
            || value("subsurface_weight") > 0.
            || self.record.inputs[param("subsurface_weight").0] & constants::MATERIAL_TAP_INDEX_MASK != 0;
        if self.weighted_ior() {features |= FEATURE_WEIGHTED_IOR;}
        if self.gltf_tint() {features |= FEATURE_GLTF_TINT;}
        if self.alpha_mask {
            features |= FEATURE_MASK;
        }
        if self.lobes {
            features |= FEATURE_LOBES;
        }
        if self.lit {
            features |= FEATURE_LIT;
        }
        let shading = self.shading
            | if self.record.tag[0] != 0 {
                SHADING_LAYERS | SHADING_METAL
            } else {
                0
            }
            | if value("coat_weight") > 0. || value("fuzz_weight") > 0. {
                SHADING_LAYERS
            } else {
                0
            }
            | if value("base_metalness") > 0. {
                SHADING_METAL
            } else {
                0
            };
        let scattering=crate::proofs::Group::Response.disabled() || self.scattering();
        // A black diffuse lobe with all other scattering weights zero
        // contributes only emission. Keep every dynamic or bound input
        // conservative so a material edit cannot reuse an obsolete plan.
        let black_diffuse=!crate::proofs::Group::Response.disabled() && self.record.tag[0]==0 && self.unique.is_none() && !self.hair
            && !self.record.bound("base_color") && self.record.get("base_color")==[0.;3]
            && ["specular_weight","base_metalness","coat_weight","fuzz_weight","transmission_weight","subsurface_weight","thin_film_weight"]
                .iter().all(|name| !self.record.bound(name) && self.record.get(name)[0]==0.);
        let source_emission=self.emits();
        Material {
            closest_coverage: self.closest_coverage(),
            medium_boundary: self.record.tag[2] & vork_slang::registry::FLAG_MEDIUM_BOUNDARY != 0,
            zero_opacity: self.zero_opacity(),
            program:self.record.tag[0],
            table_attribute_slots: self.taps.iter().filter_map(|tap| {
                use vork_slang::registry::{MATERIAL_ATTRIBUTE_SLOT_MASK, MATERIAL_ATTRIBUTE_SLOT_SHIFT};
                let flags = tap[1];
                (flags & constants::MATERIAL_ATTRIBUTE_FLAG != 0).then_some(
                    (((flags >> MATERIAL_ATTRIBUTE_SLOT_SHIFT) & MATERIAL_ATTRIBUTE_SLOT_MASK) + 1) as u8)
            }).max().unwrap_or(0),
            source_emission,
            constant_emission: source_emission && self.constant_source_emission(),
            hair: self.hair,
            physical_hair: self.physical_hair,
            subsurface,
            scattering,
            receives_lighting:scattering && !black_diffuse,
            features: features | FeatureMask::from(shading),
            #[cfg(test)]
            shadow_coverage: self.surface_coverage(),
            surface_coverage: self.surface_coverage(),
            fractional_coverage: self.record.tag[2] & vork_slang::registry::FLAG_FRACTIONAL_COVERAGE != 0,
            coverage_inputs: self.coverage_inputs(),
            // The compact evaluator also serves ray variants without a program
            // or named-attribute hit evaluator. Preserve their bound inputs.
            ray_coverage_uses_corners: self.surface_coverage()
                && (self.record.tag[2] & FLAG_VERTEX_ALPHA != 0
                    || self.record.bound("geometry_opacity") || self.record.bound("alpha_cutoff")),
            shadow_animated: self.surface_coverage() && self.opacity_animated,
            alpha_mask: self.alpha_mask,
            dithered: self.record.extra[1]==2.,
            double_sided: self.double_sided,
            preserve_solid_backfaces: self.preserve_solid_backfaces,
            transparent: self.transparent,
            transmissive: self.transmissive,
            thin_transmission: self.wall_transmission(true),
            null_connection: self.null_connection(),
            opaque_blocker: !crate::proofs::Group::Coverage.disabled()
                && self.record.tag[2] & (vork_slang::registry::FLAG_OPAQUE_BLOCKER | FLAG_VERTEX_ALPHA)
                    == vork_slang::registry::FLAG_OPAQUE_BLOCKER,
            solid_transmission,
            coated_glass_return,
            solid_absorption: self.solid_absorption(),
            caustic_caster: self.caustic_caster(),
            reflective_caster: self.reflective_caster(),
            photon_receiver: self.photon_receiver(),
        }
    }
}

#[derive(Clone, PartialEq, Eq, Hash)]
pub(crate) enum TextureSlot {
    File(wgpu::TextureView),
    Render(usize),
}
impl From<wgpu::TextureView> for TextureSlot {
    fn from(view: wgpu::TextureView) -> Self {
        Self::File(view)
    }
}

pub(crate) type ResidentViews = std::collections::HashMap<(blake3::Hash, bool, bool), wgpu::TextureView>;

pub(crate) fn file_texture_channels(view: &wgpu::TextureView) -> u32 {
    use wgpu::TextureFormat::*;
    match view.texture().format() {
        R16Unorm | R16Float => vork_slang::registry::MATERIAL_TEXTURE_LUMA,
        Rg16Unorm | Rg16Float => vork_slang::registry::MATERIAL_TEXTURE_LUMA_ALPHA,
        _ => 0,
    }
}

pub(crate) struct TextureInstaller<'a> {
    pub(crate) preparation: compressed_textures::Preparation,
    pub(crate) upload_ms: std::cell::Cell<f64>,
    pub(crate) cache_hits: std::cell::Cell<usize>,
    pub(crate) r: &'a Renderer,
    pub(crate) footage: std::collections::BTreeMap<String, crate::footage::Installed>,
    /// The media sources the document open read; a standalone installer reads its own.
    pub(crate) opened: crate::footage::Opened,
    /// The pictures of canvas nodes, by image name.
    pub(crate) canvases: std::collections::BTreeMap<String, crate::canvas_world::Picture>,
    pub(crate) fps: vork_time::Time,
    pub(crate) render_images: &'a std::collections::BTreeMap<String, usize>,
    pub(crate) pipeline_ms: std::cell::Cell<f64>,
    pub(crate) resident: std::cell::RefCell<ResidentViews>,
    pub(crate) previous_views: Option<std::sync::Arc<ResidentViews>>,
    /// glTF sampler codes; the last field marks spec §2 (anisotropic) program samplers.
    samplers: std::collections::HashMap<(u32, u32, Option<u32>, Option<u32>, bool), wgpu::Sampler>,
    file_views: std::collections::HashMap<(std::path::PathBuf, bool, Option<::vork_scene::v2::ColorSpace>), wgpu::TextureView>,
    // The scene material table: one entry per distinct view and sampler.
    table: Table<TextureSlot>,
    sampler_table: Table<wgpu::Sampler>,
}
struct Table<T> {
    entries: Vec<T>,
    index: std::collections::HashMap<T, u32>,
}
impl<T: Clone + Eq + std::hash::Hash> Table<T> {
    fn new() -> Self {
        Self {
            entries: Vec::new(),
            index: Default::default(),
        }
    }
    fn insert(&mut self, value: T) -> u32 {
        *self.index.entry(value.clone()).or_insert_with(|| {
            self.entries.push(value);
            self.entries.len() as u32 - 1
        })
    }

}
/// Mip generation samples the previous level (shaders/mip.slang).
pub(crate) const MIP_LAYOUT: [wgpu::BindGroupLayoutEntry; 2] = [
    wgpu::BindGroupLayoutEntry {
        binding: 0,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    },
    wgpu::BindGroupLayoutEntry {
        binding: 1,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    },
];
/// A full-screen pipeline writing one level of `format` from the level above.
pub(crate) fn mip_resources(r: &Renderer) -> &([wgpu::RenderPipeline; 3], wgpu::Sampler) {
    r.pipelines.mips.get_or_init(|| {
        let create = |format| mip_pipeline(r,format);
        let pipelines = std::thread::scope(|scope| {
            let linear = scope.spawn(|| create(wgpu::TextureFormat::Rgba8Unorm));
            let srgb = scope.spawn(|| create(wgpu::TextureFormat::Rgba8UnormSrgb));
            let float = create(wgpu::TextureFormat::Rgba16Float);
            [
                linear.join().expect("mip compiler panicked"),
                srgb.join().expect("mip compiler panicked"),
                float,
            ]
        });
        let sampler = r.device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("trilinear"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        (pipelines, sampler)
    })
}

const HIGH_PRECISION_MIP_FORMATS: [wgpu::TextureFormat; 5] = [
    wgpu::TextureFormat::R16Float,
    wgpu::TextureFormat::Rg16Float,
    wgpu::TextureFormat::R16Unorm,
    wgpu::TextureFormat::Rg16Unorm,
    wgpu::TextureFormat::Rgba16Unorm,
];

/// Resolved 16-bit unsigned-normalized mip-target support (`R16Unorm`,
/// `Rg16Unorm`, `Rgba16Unorm`). Captured once at device open or from a target
/// capability receipt so offline setup recipe replay matches live hardware.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Unorm16MipSupport(u8);

impl Unorm16MipSupport {
    const FORMATS: [wgpu::TextureFormat; 3] = [
        wgpu::TextureFormat::R16Unorm,
        wgpu::TextureFormat::Rg16Unorm,
        wgpu::TextureFormat::Rgba16Unorm,
    ];
    const ALL_BITS: u8 = (1 << Self::FORMATS.len()) - 1;

    fn bit(format: wgpu::TextureFormat) -> Option<u8> {
        Self::FORMATS.iter().position(|&candidate| candidate == format).map(|index| 1 << index)
    }

    pub(crate) fn device_supported(features: wgpu::Features) -> bool {
        features.contains(
            wgpu::Features::TEXTURE_FORMAT_16BIT_NORM | wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES,
        )
    }

    pub(crate) fn query(adapter: &wgpu::Adapter, device: &wgpu::Device) -> Self {
        Self::from_target(device.features(), |format| adapter.get_texture_format_features(format))
    }

    pub(crate) fn from_target(
        features: wgpu::Features,
        advertised: impl Fn(wgpu::TextureFormat) -> wgpu::TextureFormatFeatures,
    ) -> Self {
        use wgpu::{TextureFormatFeatureFlags, TextureUsages};
        if !Self::device_supported(features) {
            return Self(0);
        }
        let required_usages =
            TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST | TextureUsages::RENDER_ATTACHMENT;
        let mut mask = 0;
        for (index, format) in Self::FORMATS.into_iter().enumerate() {
            let info = advertised(format);
            if info.flags.contains(TextureFormatFeatureFlags::FILTERABLE)
                && info.allowed_usages.contains(required_usages)
            {
                mask |= 1 << index;
            }
        }
        Self(mask)
    }

    pub(crate) fn from_bits(bits: u8) -> Result<Self> {
        ensure!(bits & !Self::ALL_BITS == 0, "invalid 16-bit unorm mip capability mask: {bits:#x}");
        Ok(Self(bits))
    }

    pub(crate) fn bits(self) -> u8 {
        self.0
    }

    pub(crate) fn supports(self, format: wgpu::TextureFormat) -> bool {
        Self::bit(format).is_some_and(|bit| self.0 & bit != 0)
    }
}

fn supports_unorm_mips(r: &Renderer, format: wgpu::TextureFormat) -> bool {
    r.unorm16_mips.supports(format)
}

fn high_precision_mip(r: &Renderer, format: wgpu::TextureFormat) -> &wgpu::RenderPipeline {
    let index = HIGH_PRECISION_MIP_FORMATS.iter().position(|&f| f == format)
        .expect("high precision material mip format");
    r.pipelines.high_precision_mips[index].get_or_init(|| mip_pipeline(r, format))
}

pub(crate) fn warm_high_precision_mips(r: &Renderer) {
    use wgpu::TextureFormat::*;
    for format in HIGH_PRECISION_MIP_FORMATS {
        if matches!(format, R16Float | Rg16Float) || supports_unorm_mips(r, format) {
            high_precision_mip(r, format);
        }
    }
}

/// Retained downsample steps shared by uploaded textures and published captures.
pub(crate) struct MipChain {
    pipeline: wgpu::RenderPipeline,
    steps: Vec<(wgpu::BindGroup, wgpu::TextureView)>,
}
impl MipChain {
    pub(crate) fn new(d: &wgpu::Device, texture: &wgpu::Texture, format: Option<wgpu::TextureFormat>, pipeline: &wgpu::RenderPipeline, sampler: &wgpu::Sampler) -> Self {
        let steps=(1..texture.mip_level_count()).map(|level| {
            let view=|base_mip_level| texture.create_view(&wgpu::TextureViewDescriptor {
                format, base_mip_level, mip_level_count: Some(1), ..Default::default()
            });
            let source=view(level-1);
            let target=view(level);
            let bind=d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("mip source"), layout: &pipeline.get_bind_group_layout(0),
                entries: &[entry(0,wgpu::BindingResource::TextureView(&source)),
                    entry(1,wgpu::BindingResource::Sampler(sampler))],
            });
            (bind,target)
        }).collect();
        Self {pipeline:pipeline.clone(),steps}
    }
    pub(crate) fn encode(&self, encoder: &mut wgpu::CommandEncoder, timestamps: Option<wgpu::RenderPassTimestampWrites<'_>>) {
        for (index,(bind,target)) in self.steps.iter().enumerate() {
            let attachments=[Some(color_attachment(target,wgpu::Color::BLACK))];
            let mut pass=encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label:Some("mip"), color_attachments:&attachments, depth_stencil_attachment:None,
                timestamp_writes: timestamps.as_ref().and_then(|writes| {
                    let begin = writes.beginning_of_pass_write_index.filter(|_| index==0);
                    let end = writes.end_of_pass_write_index.filter(|_| index+1==self.steps.len());
                    (begin.is_some() || end.is_some()).then_some(wgpu::RenderPassTimestampWrites {
                        query_set: writes.query_set, beginning_of_pass_write_index: begin, end_of_pass_write_index: end,
                    })
                }),
                occlusion_query_set:None,multiview_mask:None,
            });
            pass.set_pipeline(&self.pipeline);pass.set_bind_group(0,bind,&[]);pass.draw(0..3,0..1);
        }
    }
    pub(crate) fn is_empty(&self) -> bool { self.steps.is_empty() }
}

fn mip_pipeline(
    r: &Renderer,
    format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    let label=match format {
        wgpu::TextureFormat::Rgba8UnormSrgb => "sRGB material mips",
        wgpu::TextureFormat::Rgba16Float => "float mips",
        _ => "linear material mips",
    };
    let vs = native::shader_module(&r.device, &native::MIP_VS);
    let fs = native::shader_module(&r.device, &native::MIP_FS);
    let group = r
        .device
        .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &MIP_LAYOUT,
        });
    let layout = r
        .device
        .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(label),
            bind_group_layouts: &[Some(&group)],
            immediate_size: 0,
        });
    r.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &vs,
            entry_point: Some(native::MIP_VS.entry),
            buffers: &[],
            compilation_options: Default::default(),
        },
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module: &fs,
            entry_point: Some(native::MIP_FS.entry),
            targets: &[Some(format.into())],
            compilation_options: Default::default(),
        }),
        multiview_mask: None,
        cache: r.compiler.cache(),
    })
}
#[derive(Clone, Copy)]
enum TextureMipUpload {
    BaseOnly,
    MipChain,
    Integer16MipChain,
}

enum BlockProbe {
    Pending,
    Missed {
        width: u32,
        height: u32,
        plan: Option<compressed_textures::Plan>,
    },
}

impl<'a> TextureInstaller<'a> {
    pub(crate) fn new(
        r: &'a Renderer,
        render_images: &'a std::collections::BTreeMap<String, usize>,
    ) -> Self {
        Self {
            r,
            render_images,
            footage: Default::default(), opened: Default::default(), canvases: Default::default(), fps: vork_scene::v2::Render::default().fps,
            upload_ms: std::cell::Cell::new(0.),
            cache_hits: std::cell::Cell::new(0),
            pipeline_ms: std::cell::Cell::new(0.),
            preparation: Default::default(),
            resident: Default::default(),
            previous_views: None,
            samplers: Default::default(),
            file_views: Default::default(),
            table: Table::new(),
            sampler_table: Table::new(),
        }
    }
    pub(crate) fn counts(&mut self) -> Result<(u32,u32)> {
        if self.table.entries.is_empty() {
            let white = self.upload(None, false, true)?;
            let sampler = self.material_sampler(None);
            self.slot(white,sampler);
        }
        Ok((u32::try_from(self.table.entries.len())?.max(vork_slang::registry::MATERIAL_TEXTURE_CAPACITY),u32::try_from(self.sampler_table.entries.len())?.max(vork_slang::registry::MATERIAL_SAMPLER_CAPACITY)))
    }
    /// Full-width texture and sampler indices, split into two GPU words.
    pub(crate) fn slot(&mut self, view: impl Into<TextureSlot>, sampler: wgpu::Sampler) -> u64 {
        let view = view.into();
        let layout = match &view {
            TextureSlot::File(view) => file_texture_channels(view),
            TextureSlot::Render(_) => 0,
        };
        u64::from(self.table.insert(view) | layout) | u64::from(self.sampler_table.insert(sampler)) << 32
    }
    /// The scene material table: record storage (records, then program input words)
    /// plus the texture and sampler tables, bound once as material group 1.
    pub(crate) fn table(
        &mut self,
        layout: &wgpu::BindGroupLayout,
        records: Vec<u8>,
        boundary_spill: bool,
    ) -> Result<MaterialTable> {
        crate::gpu_memory::storage_binding(
            &self.r.device.limits(),
            "material table (records and program inputs)",
            records.len() as u64,
            "reduce material count or material program input sizes",
        )?;
        if self.table.entries.is_empty() {
            let white = self.upload(None, false, true)?;
            let sampler = self.material_sampler(None);
            self.slot(white, sampler);
        }
        let views: Vec<_> = self
            .table
            .entries.iter().cloned()
            .collect();
        let samplers: Vec<_> = self
            .sampler_table
            .entries.iter().cloned()
            .collect();
        let file_views: Option<Vec<_>> = views
            .iter()
            .map(|v| match v {
                TextureSlot::File(view) => Some(view.clone()),
                TextureSlot::Render(_) => None,
            })
            .collect();
        let shared =
            file_views.map(|views| frame_materials(self.r, layout, &records, &views, &samplers,false,0,false,None,0,0));
        Ok(MaterialTable {
            shared,
            records,
            views,
            samplers,
            layout: layout.clone(),
            boundary_spill,
        })
    }
    fn mip_resources(&self) -> &([wgpu::RenderPipeline; 3], wgpu::Sampler) {
        let first = self.r.pipelines.mips.get().is_none();
        let start = Instant::now();
        let resources = mip_resources(self.r);
        if first {
            self.pipeline_ms
                .set(self.pipeline_ms.get() + start.elapsed().as_secs_f64() * 1000.);
        }
        resources
    }
    /// Upload a program image file with its v2 colour space and sampler. Channels
    /// keep their file precision (see `upload`); IES retains linear half-float strength.
    #[cfg(test)]
    pub(crate) fn file_image(&mut self, path: PathBuf, srgb: bool) -> Result<wgpu::TextureView> {
        self.file_image_color(path, srgb, Some(if srgb {::vork_scene::v2::ColorSpace::Srgb} else {::vork_scene::v2::ColorSpace::NonColor}))
    }
    fn file_image_color(&mut self, path: PathBuf, srgb: bool, color_space: Option<::vork_scene::v2::ColorSpace>) -> Result<wgpu::TextureView> {
        let memo = (path.clone(), srgb, color_space);
        if let Some(view) = self.file_views.get(&memo) {
            return Ok(view.clone());
        }
        let ies = path.extension().is_some_and(|e| e.eq_ignore_ascii_case("ies"));
        let file = self.opened.files.source(&path);
        let path = file.name.clone();
        let source = match file.read() {
            Ok(source) => source,
            Err(error) if !ies && error.kind() == std::io::ErrorKind::NotFound => {
                let data = decoded_data(crate::texture_source::missing_image(&path))?;
                let view = self.upload(Some((&Image::from(data), blake3::hash(b"missing-image-magenta"))), srgb, true)?;
                self.file_views.insert(memo, view.clone());
                return Ok(view);
            }
            Err(error) => return Err(error).with_context(|| format!("read image {}; restore the file or correct its path", path.display())),
        };
        let mut key = blake3::Hasher::new();
        if ies {
            key.update(b"ies-cycles-linear-v1");
        }
        key.update(&source);
        key.update(&serde_json::to_vec(&(srgb, color_space))?);
        key.update(path.extension().unwrap_or_default().as_encoded_bytes());
        let key = key.finalize();
        // Authored images always preserve alpha. Their content key is complete
        // before opening the lossless pixel cache, including on a retained edit.
        if let Some(view) = self.resident_view(&(key, srgb, true)) {
            self.cache_hits.set(self.cache_hits.get() + 1);
            self.file_views.insert(memo, view.clone());
            return Ok(view);
        }
        // A prepared block texture is identified by the encoded source, colour
        // policy and extent. It already contains the converted texels and mips.
        let mut probe = BlockProbe::Pending;
        if !ies && let Ok(format) = image::ImageFormat::from_path(&path)
            && let Ok((width, height, color)) = crate::texture_source::header(
                format, &source, self.r.device.limits().max_texture_dimension_2d,
            )
            && matches!(color, image::ColorType::L8 | image::ColorType::La8 | image::ColorType::Rgb8 | image::ColorType::Rgba8)
        {
            let plan = compressed_textures::plan(self.r, key, srgb, true, width, height);
            if let Some(plan) = &plan && let Some(view) = self.cached_block_view((key, srgb, true), plan) {
                self.file_views.insert(memo, view.clone());
                return Ok(view);
            }
            probe = BlockProbe::Missed { width, height, plan };
        }
        let png16 = path.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("png"))
            && crate::texture_source::png16_header(&source);
        let cached_path = self.r.disk_cache.path("native-decoded-texture", if png16 { 6 } else { 5 }, key);
        let (data, prepared_half) = if let Some(data) = read_prepared_decoded(&cached_path) {
            data
        } else {
            use crate::texture_source::ColourPixels;
            let decoded = crate::texture_source::decode_material(
                &path, &source, self.r.device.limits().max_texture_dimension_2d,
                color_space, crate::texture_source::upload(srgb),
            )
            .map_err(|error| crate::texture_source::decode_context(error, "decode image", &path))?;
            let (data, prepared_half) = match decoded {
                ColourPixels::Raster(raster) => (decoded_data(raster)?, false),
                ColourPixels::MaterialHalf { width, height, pixels } => (
                    gltf::image::Data { width, height, format: gltf::image::Format::R16G16B16A16, pixels },
                    true,
                ),
            };
            let _ = write_prepared_decoded(&cached_path, &data, prepared_half);
            (data, prepared_half)
        };
        let data = Image { prepared_half, ..Image::from(data) };
        let view = if ies {
            ensure!(!srgb, "IES images require linear color space");
            self.upload_ies(&data, key)
        } else {
            self.upload_with_probe(Some((&data, key)), srgb, true, probe)
        }
        .with_context(|| format!("upload image {}", path.display()))?;
        self.file_views.insert(memo, view.clone());
        Ok(view)
    }
    pub(crate) fn scene_image(
        &mut self,
        name: &str,
        image: &::vork_scene::v2::Image,
        base: &Path,
    ) -> Result<(TextureSlot, wgpu::Sampler)> {
        let descriptor = crate::programs::Image {
            image: name.into(),
            input: String::new(),
            source: crate::texture_source::TextureSource::scene(name, image),
            srgb: image.is_srgb(),
            color_space: image.color_space,
            sampler: image.sampler(),
        };
        self.program_image(&descriptor, base)
    }
    /// The slot and sampler of a scene image a program reads. Every installer of one comes through here, so a
    /// refusal of the file's colour description names the image whoever asked.
    pub(crate) fn program_image(
        &mut self,
        image: &crate::programs::Image,
        base: &Path,
    ) -> Result<(TextureSlot, wgpu::Sampler)> {
        self.program_image_slot(image, base).map_err(|error| crate::texture_source::for_image(error, &image.image))
    }
    fn program_image_slot(
        &mut self,
        image: &crate::programs::Image,
        base: &Path,
    ) -> Result<(TextureSlot, wgpu::Sampler)> {
        use crate::constants::PROGRAM_IMAGE_ANISOTROPY;
        use ::vork_scene::v2::{MagFilter, MinFilter, Wrap};
        let view = match &image.source {
            crate::texture_source::TextureSource::File(path) => {
                self.file_image_color(base.join(path), image.srgb, image.color_space)?.into()
            }
            crate::texture_source::TextureSource::Media {name,file,time} => {
                if !self.footage.contains_key(name) {
                    let path = base.join(file);
                    let installed = crate::footage::Installed::new(self.r,name,&path,time.clone(),image.srgb,image.color_space,self.fps,&self.opened)
                        .map_err(|error| crate::source_error(error, || {
                            use vork_scene::v2::diagnostics::{file_reference, member};
                            file_reference(&format!("{}.file", member("images", name)), &file.to_string_lossy(), &path)
                        }, |error| error))?;
                    self.footage.insert(name.clone(), installed);
                }
                self.footage[name].view.clone().into()
            }
            crate::texture_source::TextureSource::Canvas(name) => {
                if !self.footage.contains_key(name) {
                    let picture = self.canvases.get(name).with_context(|| format!("image {name}: its canvas was not installed"))?.clone();
                    self.footage.insert(name.clone(), crate::footage::Installed::canvas(self.r, name, picture)?);
                }
                self.footage[name].view.clone().into()
            }
            crate::texture_source::TextureSource::Render(name) => TextureSlot::Render(
                *self
                    .render_images
                    .get(name)
                    .with_context(|| format!("uninstalled render image {name}"))?,
            ),
        };
        // glTF sampler codes, so program and glTF samplers share one map.
        let (wrap_s, wrap_t, min, mag) = image.sampler.gltf_codes();
        let device = &self.r.device;
        let sampler = self
            .samplers
            .entry((wrap_s, wrap_t, Some(min), Some(mag), true))
            .or_insert_with(|| {
                let address = |w| match w {
                    Wrap::Repeat => wgpu::AddressMode::Repeat,
                    Wrap::ClampToEdge => wgpu::AddressMode::ClampToEdge,
                    Wrap::MirroredRepeat => wgpu::AddressMode::MirrorRepeat,
                };
                let filter = |linear| {
                    if linear {
                        wgpu::FilterMode::Linear
                    } else {
                        wgpu::FilterMode::Nearest
                    }
                };
                let s = image.sampler;
                let mag_linear = s.mag_filter == MagFilter::Linear;
                let min_linear = matches!(
                    s.min_filter,
                    MinFilter::Linear | MinFilter::LinearMipmapNearest | MinFilter::LinearMipmapLinear
                );
                let trilinear = s.min_filter == MinFilter::LinearMipmapLinear;
                device.create_sampler(&wgpu::SamplerDescriptor {
                    label: Some("program image"),
                    address_mode_u: address(s.wrap_s),
                    address_mode_v: address(s.wrap_t),
                    mag_filter: filter(mag_linear),
                    min_filter: filter(min_linear),
                    mipmap_filter: if matches!(
                        s.min_filter,
                        MinFilter::NearestMipmapLinear | MinFilter::LinearMipmapLinear
                    ) {
                        wgpu::MipmapFilterMode::Linear
                    } else {
                        wgpu::MipmapFilterMode::Nearest
                    },
                    // glTF minFilter without mipmaps samples only the base level.
                    lod_max_clamp: if matches!(s.min_filter, MinFilter::Nearest | MinFilter::Linear) {
                        0.
                    } else {
                        32.
                    },
                    // Spec §2 Image: linear trilinear filtering is also anisotropic.
                    anisotropy_clamp: if trilinear && mag_linear { PROGRAM_IMAGE_ANISOTROPY } else { 1 },
                    ..Default::default()
                })
            })
            .clone();
        Ok((view, sampler))
    }
    fn material_sampler(&mut self, texture: Option<gltf::Texture<'_>>) -> wgpu::Sampler {
        use gltf::texture::WrappingMode;
        let sampler = texture.as_ref().map(|t| t.sampler());
        let key = (
            sampler
                .as_ref()
                .map_or(WrappingMode::Repeat, |s| s.wrap_s()) as u32,
            sampler
                .as_ref()
                .map_or(WrappingMode::Repeat, |s| s.wrap_t()) as u32,
            sampler
                .as_ref()
                .and_then(|s| s.min_filter())
                .map(|v| v as u32),
            sampler
                .as_ref()
                .and_then(|s| s.mag_filter())
                .map(|v| v as u32),
            false,
        );
        self.samplers
            .entry(key)
            .or_insert_with(|| material_sampler(&self.r.device, texture))
            .clone()
    }
    fn resident_view(&self, key: &(blake3::Hash, bool, bool)) -> Option<wgpu::TextureView> {
        if let Some(view) = self.resident.borrow().get(key) { return Some(view.clone()); }
        let view = self.previous_views.as_ref()?.get(key)?.clone();
        self.resident.borrow_mut().insert(*key, view.clone());
        Some(view)
    }
    fn cached_block_view(&self, key: (blake3::Hash, bool, bool), plan: &compressed_textures::Plan) -> Option<wgpu::TextureView> {
        let start = Instant::now();
        let view = compressed_textures::load_cached(self.r, plan)?;
        self.upload_ms.set(self.upload_ms.get() + start.elapsed().as_secs_f64() * 1000.);
        self.resident.borrow_mut().insert(key, view.clone());
        Some(view)
    }
    /// glTF channels declare whether alpha is sampled; authored images retain it.
    pub(crate) fn upload(
        &self,
        image: Option<(&Image, blake3::Hash)>,
        srgb: bool,
        preserve_alpha: bool,
    ) -> Result<wgpu::TextureView> {
        self.upload_with_probe(image, srgb, preserve_alpha, BlockProbe::Pending)
    }
    fn upload_with_probe(
        &self,
        image: Option<(&Image, blake3::Hash)>,
        srgb: bool,
        preserve_alpha: bool,
        probe: BlockProbe,
    ) -> Result<wgpu::TextureView> {
        use gltf::image::Format;
        let upload_start = Instant::now();
        let pipeline_ms_before = self.pipeline_ms.get();
        // Only block compression drops unsampled alpha; half-float uploads keep
        // every channel, so either request shares one resident texture.
        let preserve_alpha = preserve_alpha || image.is_some_and(|(im, _)| !eight_bit(im.format));
        let key = (
            image.map_or_else(|| blake3::hash(b"vork-white-fallback"), |(_, hash)| hash),
            srgb,
            preserve_alpha,
        );
        let image = image.map(|(image, _)| image);
        if let Some(view) = self.resident_view(&key) {
            self.cache_hits.set(self.cache_hits.get() + 1);
            self.upload_ms
                .set(self.upload_ms.get() + upload_start.elapsed().as_secs_f64() * 1000.);
            return Ok(view.clone());
        }
        // Block compression would quantize 16-bit integer and float channels.
        if let Some(im) = image.filter(|im| !eight_bit(im.format)) {
            let data = im.data()?;
            let view = if im.prepared_half {
                self.uncompressed_texture("half-float material texture", data.width, data.height,
                    wgpu::TextureFormat::Rgba16Float, &data.pixels, TextureMipUpload::Integer16MipChain)
            } else if im.float() {
                self.upload_half(data, srgb)?
            } else {
                self.upload_integer16(data, srgb)
            };
            self.resident.borrow_mut().insert(key, view.clone());
            self.upload_ms.set(
                self.upload_ms.get() + upload_start.elapsed().as_secs_f64() * 1000.
                    - (self.pipeline_ms.get() - pipeline_ms_before),
            );
            return Ok(view);
        }
        let plan = if let Some(im) = image {
            match probe {
                BlockProbe::Missed { width, height, plan } if (width, height) == (im.width, im.height) => plan,
                _ => {
                    let plan = compressed_textures::plan(self.r, key.0, srgb, preserve_alpha, im.width, im.height);
                    if let Some(plan) = &plan && let Some(view) = self.cached_block_view(key, plan) {
                        return Ok(view);
                    }
                    plan
                }
            }
        } else {
            None
        };
        let (w, h, mut pixels) = if let Some(im) = image {
            let im = im.data()?;
            let channels = match im.format {
                Format::R8 => 1,
                Format::R8G8 => 2,
                Format::R8G8B8 => 3,
                Format::R8G8B8A8 => 4,
                _ => bail!("8-bit upload received {:?} channels", im.format),
            };
            let pixels = im.pixels.as_slice();
            let mut rgba = Vec::with_capacity(im.width as usize * im.height as usize * 4);
            for p in pixels.chunks_exact(channels) {
                rgba.extend_from_slice(&match channels {
                    1 => [p[0], p[0], p[0], 255],
                    2 => [p[0], p[0], p[0], p[1]],
                    3 => [p[0], p[1], p[2], 255],
                    _ => [p[0], p[1], p[2], p[3]],
                });
            }
            (im.width, im.height, rgba)
        } else {
            (1, 1, vec![255; 4])
        };

        let plan = match (plan, image) {
            (plan, Some(im)) if (w, h) == (im.width, im.height) => plan,
            (_, Some(_)) => compressed_textures::plan(self.r, key.0, srgb, preserve_alpha, w, h),
            _ => None,
        };
        if let Some(plan) = plan {
            match compressed_textures::encode_and_store(
                self.r, &self.preparation, plan, &mut pixels,
            ) {
                Ok(view) => {
                    self.upload_ms
                        .set(self.upload_ms.get() + upload_start.elapsed().as_secs_f64() * 1000.);
                    self.resident.borrow_mut().insert(key, view.clone());
                    return Ok(view);
                }
                Err(error) => { let _ = writeln!(std::io::stderr(), "texture compression unavailable: {error:#}"); },
            }
        }
        let format = if srgb {
            wgpu::TextureFormat::Rgba8UnormSrgb
        } else {
            wgpu::TextureFormat::Rgba8Unorm
        };
        let view = self.uncompressed_texture("material texture", w, h, format, &pixels, TextureMipUpload::MipChain);
        self.upload_ms.set(
            self.upload_ms.get() + upload_start.elapsed().as_secs_f64() * 1000.
                - (self.pipeline_ms.get() - pipeline_ms_before),
        );
        self.resident.borrow_mut().insert(key, view.clone());
        Ok(view)
    }
    /// An explicit FBX declaration replaces PNG metadata. The importer already
    /// owns the decoded source bytes, so the colour conversion can use them.
    pub(crate) fn upload_declared_integer16(
        &self,
        image: &Image,
        hash: blake3::Hash,
        space: vork_scene::v2::ColorSpace,
    ) -> Result<wgpu::TextureView> {
        use vork_scene::v2::WorkingColorSpace;
        let destination = WorkingColorSpace::LinearRec709;
        let Some(source) = crate::texture_source::declared_working_space(space)
            .filter(|source| *source != destination)
        else {
            return self.upload(Some((image, hash)), false, false);
        };
        if let Some(view) = self.resident_view(&(hash, false, true)) {
            self.cache_hits.set(self.cache_hits.get() + 1);
            return Ok(view);
        }
        let converted = declared_integer16(image.data()?, source, destination)?;
        self.upload(Some((&converted, hash)), false, false)
    }

    /// Bake the USD map's affine value transform in linear space so all
    /// connections to the same map with the same transform share its mip chain.
    fn upload_usd_input(
        &self,
        image: &Image,
        hash: blake3::Hash,
        input: crate::import::usd::TextureInput,
        srgb: bool,
    ) -> Result<wgpu::TextureView> {
        if input.scale == [1.; 4] && input.bias == [0.; 4] {
            return self.upload(Some((image, hash)), srgb, input.channel == 3);
        }
        let start = Instant::now();
        let pipeline_ms_before = self.pipeline_ms.get();
        let mut digest = blake3::Hasher::new();
        digest
            .update(b"usd-scalar-map")
            .update(hash.as_bytes())
            .update(&[u8::from(srgb)]);
        for value in input.scale.into_iter().chain(input.bias) {
            digest.update(&value.to_le_bytes());
        }
        let key = (digest.finalize(), false, true);
        let view = if let Some(view) = self.resident_view(&key) {
            self.cache_hits.set(self.cache_hits.get() + 1);
            view
        } else {
            let im = image.data()?;
            let texels = half_texels_with(im, srgb, |channel, value| {
                value.mul_add(input.scale[channel], input.bias[channel])
            })?;
            let view = self.uncompressed_texture(
                "USD scalar material texture",
                im.width,
                im.height,
                wgpu::TextureFormat::Rgba16Float,
                bytemuck::cast_slice(&texels),
                if eight_bit(im.format) || image.float() {
                    TextureMipUpload::MipChain
                } else {
                    TextureMipUpload::Integer16MipChain
                },
            );
            self.resident.borrow_mut().insert(key, view.clone());
            view
        };
        self.upload_ms.set(self.upload_ms.get() + start.elapsed().as_secs_f64() * 1000.
            - (self.pipeline_ms.get() - pipeline_ms_before));
        Ok(view)
    }

    /// IES angular strength: one linear half-float level (no mips), with any
    /// intensity beyond half-float range rejected rather than clamped.
    fn upload_ies(&self, image: &Image, hash: blake3::Hash) -> Result<wgpu::TextureView> {
        let key = (hash, false, true);
        if let Some(view) = self.resident_view(&key) {
            self.cache_hits.set(self.cache_hits.get() + 1);
            return Ok(view.clone());
        }
        let upload_start = Instant::now();
        let im = image.data()?;
        ensure!(
            im.pixels.chunks_exact(4).all(|v| half::f16::from_f32(f32::from_ne_bytes([v[0], v[1], v[2], v[3]])).is_finite()),
            "IES intensity exceeds half-float texture range"
        );
        let texels = half_texels(im, false)?;
        let view = self.uncompressed_texture("IES angular image", im.width, im.height,
            wgpu::TextureFormat::Rgba16Float, bytemuck::cast_slice(&texels), TextureMipUpload::BaseOnly);
        self.resident.borrow_mut().insert(key, view.clone());
        self.upload_ms.set(self.upload_ms.get() + upload_start.elapsed().as_secs_f64() * 1000.);
        Ok(view)
    }
    /// Linear 16-bit integer data can be sampled at its full precision when both
    /// filtering and render-target mip generation are available. sRGB needs half
    /// float to preserve the old linear values near black.
    fn upload_integer16(&self, im: &gltf::image::Data, srgb: bool) -> wgpu::TextureView {
        use gltf::image::Format::*;
        use wgpu::TextureFormat::*;
        let (normalized, half) = match im.format {
            R16 => (R16Unorm, R16Float),
            R16G16 => (Rg16Unorm, Rg16Float),
            R16G16B16 | R16G16B16A16 => (Rgba16Unorm, Rgba16Float),
            _ => unreachable!("integer16 upload requires 16-bit channels"),
        };
        let use_unorm = !srgb && supports_unorm_mips(self.r, normalized);
        let format = if use_unorm { normalized } else { half };
        let texels = integer16_texels(im, use_unorm, srgb);
        self.uncompressed_texture("16-bit material texture", im.width, im.height, format, &texels, TextureMipUpload::Integer16MipChain)
    }

    /// Float source channels keep the existing RGBA16F upload and mip chain.
    fn upload_half(&self, im: &gltf::image::Data, srgb: bool) -> Result<wgpu::TextureView> {
        let texels = half_texels(im, srgb)?;
        Ok(self.uncompressed_texture("half-float material texture", im.width, im.height,
            wgpu::TextureFormat::Rgba16Float, bytemuck::cast_slice(&texels), TextureMipUpload::MipChain))
    }
    /// An RGBA texture from tightly packed texels, with a full mip chain from
    /// mip.slang. Large integer16 images can use an individual allocation.
    fn uncompressed_texture(&self, label: &str, w: u32, h: u32, format: wgpu::TextureFormat, texels: &[u8], upload: TextureMipUpload) -> wgpu::TextureView {
        let levels = if matches!(upload, TextureMipUpload::BaseOnly) { 1 } else { 32 - w.max(h).leading_zeros() };
        let mut usage = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST;
        if levels > 1 {
            usage |= wgpu::TextureUsages::RENDER_ATTACHMENT;
        }
        let texture = crate::gpu_memory::texture_with_memory(&self.r.device, &wgpu::TextureDescriptor {
            label: Some(label),
            size: extent(w, h),
            mip_level_count: levels,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        }, matches!(upload, TextureMipUpload::Integer16MipChain));
        self.r.uploads.write_texture(
            texture.as_image_copy(),
            texels,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * format.block_copy_size(None).unwrap()),
                rows_per_image: Some(h),
            },
            extent(w, h),
        );
        if levels > 1 {
            let (pipelines, sampler) = self.mip_resources();
            let mut encoder = self.r.device.create_command_encoder(&Default::default());
            let pipeline = match format {
                wgpu::TextureFormat::Rgba8Unorm => &pipelines[0],
                wgpu::TextureFormat::Rgba8UnormSrgb => &pipelines[1],
                wgpu::TextureFormat::Rgba16Float => &pipelines[2],
                _ => high_precision_mip(self.r, format),
            };
            MipChain::new(&self.r.device, &texture, None, pipeline, sampler).encode(&mut encoder, None);
            crate::command_finish::Segments::submit(&self.r.queue, encoder);
        }
        texture.create_view(&Default::default())
    }
}

pub(crate) fn eight_bit(format: gltf::image::Format) -> bool {
    use gltf::image::Format::*;
    matches!(format, R8 | R8G8 | R8G8B8 | R8G8B8A8)
}

fn declared_integer16(
    image: &gltf::image::Data,
    source: vork_scene::v2::WorkingColorSpace,
    destination: vork_scene::v2::WorkingColorSpace,
) -> Result<Image> {
    use gltf::image::Format::*;
    let channels = match image.format {
        R16 => 1,
        R16G16 => 2,
        R16G16B16 => 3,
        R16G16B16A16 => 4,
        _ => unreachable!("integer16 colour conversion requires 16-bit channels"),
    };
    let rgba = image.pixels.chunks_exact(channels * 2).map(|pixel| {
        let channel = |i: usize| {
            f32::from(u16::from_ne_bytes([pixel[i * 2], pixel[i * 2 + 1]])) / 65535.
        };
        let first = channel(0);
        match channels {
            1 => [first, first, first, 1.],
            2 => [first, first, first, channel(1)],
            3 => [first, channel(1), channel(2), 1.],
            _ => [first, channel(1), channel(2), channel(3)],
        }
    });
    let conversion = source.conversion(destination);
    let (width, height) = (image.width, image.height);
    let pixels = crate::texture_source::pack_material_half(width, height, rgba, false, |rgb| conversion.apply(rgb))?;
    Ok(Image {
        prepared_half: true,
        ..Image::from(gltf::image::Data { width, height, format: R16G16B16A16, pixels })
    })
}

#[test]
fn imported_integer16_declaration_matches_the_float_colour_path() -> Result<()> {
    use vork_scene::v2::WorkingColorSpace::{DisplayP3, LinearRec709};
    let rgba = image::ImageBuffer::from_pixel(2, 1, image::Rgba([65535u16, 14361, 4124, 32768]));
    let image = image::DynamicImage::ImageRgba16(rgba);
    let converted = crate::texture_source::convert_image(image.clone(), DisplayP3, LinearRec709);
    let expected = half_texels(&decoded_data(converted)?, false)?;
    let packed = declared_integer16(&decoded_data(image)?, DisplayP3, LinearRec709)?;
    assert!(packed.prepared_half);
    assert_eq!(packed.data()?.pixels, bytemuck::cast_slice::<u16, u8>(&expected));
    Ok(())
}

/// Convert each possible source code once. Alpha has the linear transfer even
/// when the image uses sRGB, and must round exactly as in the float upload.
fn integer16_half_lut(srgb: bool) -> &'static [u16] {
    static LINEAR: std::sync::OnceLock<Vec<u16>> = std::sync::OnceLock::new();
    static SRGB: std::sync::OnceLock<Vec<u16>> = std::sync::OnceLock::new();
    let table = if srgb { &SRGB } else { &LINEAR };
    table.get_or_init(|| (0..=u16::MAX).map(|sample| {
        let value = f32::from(sample) / 65535.;
        let value = if srgb { crate::texture_source::decode_srgb(value) } else { value };
        half::f16::from_f32(value).to_bits()
    }).collect())
}

fn integer16_texels(
    im: &gltf::image::Data,
    unorm: bool,
    srgb: bool,
) -> std::borrow::Cow<'_, [u8]> {
    use gltf::image::Format::*;
    let channels = match im.format {
        R16 => 1,
        R16G16 => 2,
        R16G16B16 => 3,
        R16G16B16A16 => 4,
        _ => unreachable!("integer16 upload requires 16-bit channels"),
    };
    if unorm && channels != 3 {
        return std::borrow::Cow::Borrowed(&im.pixels);
    }
    let output_channels = if channels == 3 { 4 } else { channels };
    let mut texels = Vec::with_capacity(im.width as usize * im.height as usize * output_channels * 2);
    if unorm {
        for rgb in im.pixels.chunks_exact(6) {
            texels.extend_from_slice(rgb);
            texels.extend_from_slice(&u16::MAX.to_ne_bytes());
        }
    } else {
        let colour = integer16_half_lut(srgb);
        let linear = integer16_half_lut(false);
        let sample = |pair: &[u8]| usize::from(u16::from_ne_bytes([pair[0], pair[1]]));
        let mut push = |value: u16| texels.extend_from_slice(&value.to_ne_bytes());
        match channels {
            1 => {
                for luma in im.pixels.chunks_exact(2) {
                    push(colour[sample(luma)]);
                }
            }
            2 => {
                for pixel in im.pixels.chunks_exact(4) {
                    push(colour[sample(pixel)]);
                    push(linear[sample(&pixel[2..])]);
                }
            }
            3 => {
                for rgb in im.pixels.chunks_exact(6) {
                    push(colour[sample(rgb)]);
                    push(colour[sample(&rgb[2..])]);
                    push(colour[sample(&rgb[4..])]);
                    push(half::f16::ONE.to_bits());
                }
            }
            _ => {
                for rgba in im.pixels.chunks_exact(8) {
                    push(colour[sample(rgba)]);
                    push(colour[sample(&rgba[2..])]);
                    push(colour[sample(&rgba[4..])]);
                    push(linear[sample(&rgba[6..])]);
                }
            }
        }
    }
    std::borrow::Cow::Owned(texels)
}

#[test]
fn integer16_layouts_keep_source_codes_and_half_rounding() -> Result<()> {
    use gltf::image::{Data, Format::*};
    for (format, codes, expand) in [
        (R16, &[2659u16][..], [0, 0, 0, 4]),
        (R16G16, &[2659, 31337][..], [0, 0, 0, 1]),
        (R16G16B16, &[2650, 10000, 37584][..], [0, 1, 2, 3]),
        (R16G16B16A16, &[2650, 10000, 37584, 31337][..], [0, 1, 2, 3]),
    ] {
        let data = Data {
            width: 1,
            height: 1,
            format,
            pixels: codes.iter().flat_map(|code| code.to_ne_bytes()).collect(),
        };
        let unorm = integer16_texels(&data, true, false);
        if format == R16G16B16 {
            assert_eq!(&unorm[..6], data.pixels);
            assert_eq!(&unorm[6..], &u16::MAX.to_ne_bytes());
        } else {
            assert!(matches!(&unorm, std::borrow::Cow::Borrowed(_)));
            assert_eq!(unorm.as_ref(), data.pixels);
        }
        for srgb in [false, true] {
            let half = integer16_texels(&data, false, srgb);
            let words: Vec<_> = half.chunks_exact(2)
                .map(|bytes| u16::from_ne_bytes([bytes[0], bytes[1]])).collect();
            let expanded = expand.map(|index| words.get(index).copied().unwrap_or(half::f16::ONE.to_bits()));
            assert_eq!(expanded, half_texels(&data, srgb)?.as_slice());
        }
    }
    Ok(())
}

/// Linear RGBA half-float texels from 16-bit integer or 32-bit float channels,
/// expanded like 8-bit images (grey to RGB, missing alpha opaque). Values above
/// 1 and below 0 survive; magnitudes beyond half-float range clamp to +-65504,
/// as for environment radiance. Non-finite texels are an error.
pub(crate) fn half_texels(im: &gltf::image::Data, srgb: bool) -> Result<Vec<u16>> {
    half_texels_with(im, srgb, |_, value| value)
}

/// How a material texture's stored values become linear.
#[derive(Clone, Copy)]
enum Transfer {
    /// Data: normals, roughness, masks.
    Linear,
    /// A colour map: the sRGB transfer, unless the image holds float
    /// (OpenEXR) values, which are linear.
    Colour,
}

fn half_texels_with(
    im: &gltf::image::Data,
    srgb: bool,
    map: impl Fn(usize, f32) -> f32,
) -> Result<Vec<u16>> {
    use gltf::image::Format::*;
    let (channels, size) = match im.format {
        R8 => (1, 1),
        R8G8 => (2, 1),
        R8G8B8 => (3, 1),
        R8G8B8A8 => (4, 1),
        R16 => (1, 2),
        R16G16 => (2, 2),
        R16G16B16 => (3, 2),
        R16G16B16A16 => (4, 2),
        R32G32B32FLOAT => (3, 4),
        R32G32B32A32FLOAT => (4, 4),
    };
    // image::DynamicImage exposes u16 and f32 samples in native endian.
    let sample = |v: &[u8]| match size {
        1 => f32::from(v[0]) / 255.,
        2 => f32::from(u16::from_ne_bytes([v[0], v[1]])) / 65535.,
        _ => f32::from_ne_bytes([v[0], v[1], v[2], v[3]]),
    };
    let max = crate::constants::HALF_FLOAT_MAX;
    let mut texels = Vec::with_capacity(im.width as usize * im.height as usize * 4);
    for p in im.pixels.chunks_exact(channels * size) {
        let c = |i: usize| sample(&p[i * size..]);
        let rgba = match channels {
            1 => [c(0), c(0), c(0), 1.],
            2 => [c(0), c(0), c(0), c(1)],
            3 => [c(0), c(1), c(2), 1.],
            _ => [c(0), c(1), c(2), c(3)],
        };
        for (i, mut v) in rgba.into_iter().enumerate() {
            ensure!(v.is_finite(), "image texels must be finite");
            if srgb && i < 3 {
                v = crate::texture_source::decode_srgb(v);
            }
            texels.push(half::f16::from_f32(map(i, v).clamp(-max, max)).to_bits());
        }
    }
    Ok(texels)
}

/// Source UV indices are accessor names, not GPU channel indices. Resolve only
/// the sets the material reads; unused UV layers need no packed vertex storage.
#[derive(Default)]
pub(crate) struct GltfUvSources([Option<u32>; 2]);
impl GltfUvSources {
    pub(crate) fn bind(&mut self, source: u32) -> Result<u32> {
        let slot = if let Some(slot) = self.0.iter().position(|v| *v == Some(source)) {
            slot
        } else {
            let preferred = (source < 2).then_some(source as usize)
                .filter(|slot| self.0[*slot].is_none());
            let slot = preferred.or_else(|| self.0.iter().position(Option::is_none))
                .context("glTF material reads more than two distinct UV sets")?;
            self.0[slot] = Some(source);
            slot
        };
        // Authored glTF tangents describe source UV0. Every other source needs
        // derivative tangents, even when installed into packed channel zero.
        Ok(slot as u32 | if source != 0 { constants::FLAG_UV_BASIS } else { 0 })
    }
    fn sources(&self) -> [u32; 2] {
        [self.0[0].unwrap_or(0), self.0[1].unwrap_or(1)]
    }
}

/// A glTF textureInfo's coordinates: its set and KHR_texture_transform (scale, rotate, offset).
fn gltf_uv(
    tex_coord: u32,
    transform: Option<&serde_json::Value>,
) -> Result<(u32, [f32; 2], f32, [f32; 2])> {
    let pair = |key: &str, default: [f32; 2]| -> Result<[f32; 2]> {
        transform
            .and_then(|t| t.get(key))
            .map_or(Ok(default), |v| Ok(serde_json::from_value(v.clone())?))
    };
    let set = transform
        .and_then(|t| t.get("texCoord")?.as_u64())
        .map_or(tex_coord, |v| v as u32);
    let rotation = transform
        .and_then(|t| t.get("rotation")?.as_f64())
        .unwrap_or(0.) as f32;
    let (scale, offset) = (pair("scale", [1.; 2])?, pair("offset", [0.; 2])?);
    ensure!(
        scale.iter().chain(&offset).all(|v| v.is_finite()) && rotation.is_finite(),
        "texture transform must be finite"
    );
    Ok((set, scale, rotation, offset))
}

/// glTF material import: one mapping of glTF 2.0 and its KHR material extensions onto
/// OpenPBR inputs (OpenPBR's glTF mapping), sharing the record and taps of authored materials.
#[cfg(test)]
pub(crate) fn install_gltf(
    t: &mut TextureInstaller,
    doc: &gltf::Document,
    mat: Option<&gltf::Material>,
    images: &ImportedImages,
) -> Result<PendingMaterial> {
    install_gltf_surface(t, doc, mat, images, false, None, false).map(|(surface, _)| surface)
}

pub(crate) fn install_gltf_surface(
    t: &mut TextureInstaller,
    doc: &gltf::Document,
    mat: Option<&gltf::Material>,
    images: &ImportedImages,
    clay: bool,
    fbx: Option<(&Path, &[gltf::buffer::Data])>,
    usd: bool,
) -> Result<(PendingMaterial, bool)> {
    use gltf::material::AlphaMode;
    let mut b = RecordBuilder::openpbr();
    // glTF's own defaults where it has them (OpenPBR's differ): white base, metal 1,
    // roughness 1, IOR 1.5, emission off, single-sided even without an assigned material.
    let pbr = mat.map(|m| m.pbr_metallic_roughness());
    let base = pbr.as_ref().map_or([1.; 4], |p| p.base_color_factor());
    let unlit = mat.is_some_and(|m| m.extension_value("KHR_materials_unlit").is_some());
    let alpha_mode = mat.map_or(AlphaMode::Opaque, |m| m.alpha_mode());
    b.set("base_color", &base[..3]);
    b.set(
        "base_metalness",
        &[pbr.as_ref().map_or(1., |p| p.metallic_factor())],
    );
    b.set(
        "specular_roughness",
        &[pbr.as_ref().map_or(1., |p| p.roughness_factor())],
    );
    let ior = mat.and_then(|m| m.ior()).unwrap_or(1.5);
    // KHR_materials_ior reserves zero for positive infinity; it is not a
    // physical zero index and must never reach Fresnel or relative-IOR math.
    ensure!(ior >= 1., "KHR_materials_ior: infinite or sub-unit IOR is unsupported; use a finite ior of at least 1; see vork help upgrade");
    b.set("specular_ior", &[ior]);
    b.set(
        "emission_color",
        &mat.map_or([0.; 3], |m| m.emissive_factor()),
    );
    b.set(
        "emission_luminance",
        &[mat.and_then(|m| m.emissive_strength()).unwrap_or(1.)],
    );
    // Opaque glTF ignores alpha; otherwise base colour alpha (and vertex alpha) is opacity.
    let alpha = alpha_mode != AlphaMode::Opaque;
    let usd_inputs = mat.filter(|_| usd).map(crate::import::usd::texture_inputs).transpose()?.unwrap_or_default();
    b.set("geometry_opacity", &[if alpha { base[3] } else { 1. }]);
    let mut uv_sources = GltfUvSources::default();
    let mut tap = |texture: gltf::Texture<'_>,
                   tex_coord: u32,
                   transform: Option<&serde_json::Value>,
                   transfer: Transfer,
                   preserve_alpha: bool|
     -> Result<Tap> {
        let (image, key) = images.get(texture.source().index())?;
        let srgb = match transfer {
            Transfer::Linear => false,
            Transfer::Colour => !image.float(),
        };
        let view = t.upload(
            Some((image, key)), srgb, preserve_alpha,
        )?;
        let sampler = t.material_sampler(Some(texture));
        let (source_uv, scale, rotation, offset) = gltf_uv(tex_coord, transform)?;
        let uv = uv_sources.bind(source_uv)?;
        Ok(Tap::from_srt(t.slot(view, sampler), uv, scale, rotation, offset))
    };
    // This extension is typed by the gltf crate, so it is absent from
    // extension_value (unlike normal/occlusion textureInfo extensions).
    let info_transform = |info: &gltf::texture::Info<'_>| {
        info.texture_transform().map(|transform| {
            let mut value = serde_json::json!({"offset":transform.offset(),
                "scale":transform.scale(),"rotation":transform.rotation()});
            if let Some(uv) = transform.tex_coord() { value["texCoord"] = uv.into(); }
            value
        })
    };
    // USD binds its diffuse texture below, with the node's value transform.
    if let Some(info) = pbr.as_ref().and_then(|p| p.base_color_texture()).filter(|_| !usd && (!clay || alpha)) {
        let base_tap = tap(
            info.texture(),
            info.tex_coord(),
            info_transform(&info).as_ref(),
            Transfer::Colour,
            alpha,
        )?;
        if !clay { b.bind("base_color", base_tap, CHANNEL_RGB)?; }
        if alpha {
            b.bind("geometry_opacity", base_tap, 3)?;
        }
    }
    let mut extra = [0.; 4];
    let transmission = mat.and_then(|m| m.transmission());
    let weight = transmission.as_ref().map_or(0., |t| t.transmission_factor());
    let volume = mat.and_then(|m| m.volume());
    // glTF surfaces are thin unless KHR_materials_volume gives them thickness.
    let thin = volume.as_ref().is_none_or(|v| v.thickness_factor() <= 0.);
    b.set("transmission_weight", &[weight]);
    b.set("geometry_thin_walled", &[f32::from(u8::from(thin))]);
    if !clay && !unlit {
        if let Some(info) = pbr.as_ref().and_then(|p| p.metallic_roughness_texture()) {
            let mr = tap(
                info.texture(),
                info.tex_coord(),
                info_transform(&info).as_ref(),
                Transfer::Linear,
                false,
            )?;
            b.bind("specular_roughness", mr, 1)?;
            b.bind("base_metalness", mr, 2)?;
        }
        if let Some(info) = mat.and_then(|m| m.emissive_texture()).filter(|_| !usd) {
            let emission = tap(
                info.texture(),
                info.tex_coord(),
                info_transform(&info).as_ref(),
                Transfer::Colour,
                false,
            )?;
            b.bind("emission_color", emission, CHANNEL_RGB)?;
        }
        if let Some(normal) = mat.and_then(|m| m.normal_texture()).filter(|_| !usd) {
            let normal_tap = tap(
                normal.texture(),
                normal.tex_coord(),
                normal.extension_value("KHR_texture_transform"),
                Transfer::Linear,
                false,
            )?;
            b.bind("geometry_normal", normal_tap, CHANNEL_RGB)?;
            b.set("geometry_normal", &[normal.scale()]);
        }
        if let Some(occlusion) = mat.and_then(|m| m.occlusion_texture()) {
            let occlusion_tap = tap(
                occlusion.texture(),
                occlusion.tex_coord(),
                occlusion.extension_value("KHR_texture_transform"),
                Transfer::Linear,
                false,
            )?;
            b.bind_index(OCCLUSION_INPUT, occlusion_tap, 0)?;
            extra[2] = occlusion.strength();
        }
        // glTF base colour tints each surface crossing after texture/vertex evaluation.
        // Keep the independent volume attenuation in the transmission colour/depth slots.
        if let Some(info) = transmission.as_ref().and_then(|t| t.transmission_texture()) {
            let transmission_tap = tap(
                info.texture(),
                info.tex_coord(),
                info_transform(&info).as_ref(),
                Transfer::Linear,
                false,
            )?;
            b.bind("transmission_weight", transmission_tap, 0)?;
        }
        let attenuation = volume
            .as_ref()
            .filter(|v| v.attenuation_distance().is_finite())
            .map(|v| (v.attenuation_color(), v.attenuation_distance()));
        if let Some((color, distance)) = attenuation {
            b.set("transmission_color", &color);
            b.set("transmission_depth", &[distance]);
        }
        // KHR clearcoat, sheen and specular, read from their JSON (typed features would hide them).
        let extension = |name: &str| mat.and_then(|m| m.extension_value(name));
        let number = |e: Option<&serde_json::Value>, key: &str| {
            e.and_then(|e| e.get(key)?.as_f64()).map(|v| v as f32)
        };
        let color = |e: Option<&serde_json::Value>, key: &str| {
            e.and_then(|e| serde_json::from_value::<[f32; 3]>(e.get(key)?.clone()).ok())
        };
        let mut json_tap =
            |e: Option<&serde_json::Value>, key: &str, srgb: bool| -> Result<Option<Tap>> {
                let Some(info) = e.and_then(|e| e.get(key)) else {
                    return Ok(None);
                };
                let index = info
                    .get("index")
                    .and_then(|v| v.as_u64())
                    .context("glTF extension texture needs an index")? as usize;
                let texture = doc
                    .textures()
                    .nth(index)
                    .context("glTF extension texture index out of range")?;
                let tex_coord = info.get("texCoord").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
                let transform = info.pointer("/extensions/KHR_texture_transform");
                let transfer = if srgb { Transfer::Colour } else { Transfer::Linear };
                Ok(Some(tap(texture, tex_coord, transform, transfer, true)?))
            };
        if let Some(coat) = extension("KHR_materials_clearcoat") {
            // Khronos clearcoat has no OpenPBR substrate darkening.
            b.set("coat_darkening", &[0.]);
            b.set(
                "coat_weight",
                &[number(Some(coat), "clearcoatFactor").unwrap_or(0.)],
            );
            b.set(
                "coat_roughness",
                &[number(Some(coat), "clearcoatRoughnessFactor").unwrap_or(0.)],
            );
            b.set("coat_ior", &[constants::GLTF_CLEARCOAT_IOR]);
            if let Some(coat_tap) = json_tap(Some(coat), "clearcoatTexture", false)? {
                b.bind("coat_weight", coat_tap, 0)?;
            }
            if let Some(roughness) = json_tap(Some(coat), "clearcoatRoughnessTexture", false)? {
                b.bind("coat_roughness", roughness, 1)?;
            }
        }
        if let Some(sheen) = extension("KHR_materials_sheen") {
            // glTF sheen has no weight: the colour carries the strength, so the weight is the
            // colour's maximum and the fuzz colour its normalised hue (same throughput as KHR).
            let sheen_color = color(Some(sheen), "sheenColorFactor").unwrap_or([0.; 3]);
            let fuzz = sheen_color.into_iter().fold(0., f32::max);
            b.set("fuzz_weight", &[fuzz]);
            if fuzz > 0. {
                b.set("fuzz_color", &sheen_color.map(|c| c / fuzz));
            }
            b.set(
                "fuzz_roughness",
                &[number(Some(sheen), "sheenRoughnessFactor").unwrap_or(0.)],
            );
            if let Some(color_tap) = json_tap(Some(sheen), "sheenColorTexture", true)? {
                b.bind("fuzz_color", color_tap, CHANNEL_RGB)?;
            }
            if let Some(roughness) = json_tap(Some(sheen), "sheenRoughnessTexture", false)? {
                b.bind("fuzz_roughness", roughness, 3)?;
            }
        }
        if let Some(specular) = extension("KHR_materials_specular") {
            b.set(
                "specular_weight",
                &[number(Some(specular), "specularFactor").unwrap_or(1.)],
            );
            b.set(
                "specular_color",
                &color(Some(specular), "specularColorFactor").unwrap_or([1.; 3]),
            );
            if let Some(weight) = json_tap(Some(specular), "specularTexture", false)? {
                b.bind("specular_weight", weight, 3)?;
            }
            if let Some(tint) = json_tap(Some(specular), "specularColorTexture", true)? {
                b.bind("specular_color", tint, CHANNEL_RGB)?;
            }
        }
    }
    // USD texture inputs: colour inputs read rgb. `auto` follows OpenUSD's
    // file hints on every input (8-bit RGB(A) without metadata is sRGB; PNG
    // gamma, sRGB and ICC metadata, 16-bit, grey and float are read as stored).
    for (name, input, colour) in [
        ("base_color", usd_inputs.base_color.filter(|_| !clay), true),
        ("emission_color", usd_inputs.emission_color.filter(|_| !clay && !unlit), true),
        ("geometry_opacity", usd_inputs.geometry_opacity.filter(|_| alpha), false),
        ("specular_roughness", usd_inputs.specular_roughness.filter(|_| !clay && !unlit), false),
        ("base_metalness", usd_inputs.base_metalness.filter(|_| !clay && !unlit), false),
    ] {
        if let Some(input) = input {
            use crate::import::usd::SourceColorSpace;
            let texture = doc.textures().nth(input.texture).context("missing USD input texture")?;
            let (image, key) = images.get(texture.source().index())?;
            let srgb = match input.color_space {
                SourceColorSpace::Auto => image.usd_auto_srgb,
                SourceColorSpace::Raw => false,
                SourceColorSpace::Srgb => true,
            };
            let view = t.upload_usd_input(image, key, input, srgb)?;
            let sampler = t.material_sampler(Some(texture));
            let sample = Tap::plain(t.slot(view, sampler)).usd_coordinates(input.coordinates);
            b.bind(name, sample, if colour { CHANNEL_RGB } else { input.channel })?;
        }
    }
    if !clay && !unlit
        && let Some(coordinates) = usd_inputs.normal_coordinates
        && let Some(normal) = mat.and_then(|m| m.normal_texture())
    {
        let texture = normal.texture();
        let (image, key) = images.get(texture.source().index())?;
        let view = t.upload(Some((image, key)), false, false)?;
        let sampler = t.material_sampler(Some(texture));
        let sample = Tap::plain(t.slot(view, sampler)).usd_coordinates(coordinates);
        b.bind("geometry_normal", sample, CHANNEL_RGB)?;
        b.set("geometry_normal", &[normal.scale()]);
    }
    if let (Some((file, buffers)), Some(source)) = (fbx, mat) {
        crate::import::fbx::bind_surface(t, doc, source, images, buffers, file, clay, &mut b, &mut uv_sources)?;
    }
    // Read the same lowered optics that shading uses, before clay drops them.
    let source_transmission = !unlit && b.get("transmission_weight")[0] > 0.;
    let source_solid_transmission = source_transmission && b.record.constant_solid_wall();
    if clay || unlit {
        for name in ["transmission_weight", "geometry_thin_walled"] {
            b.set(name, param(name).1.default);
        }
    }
    // Unlit uses the existing emission primitive. The shared surface evaluator
    // transfers the sampled, vertex-coloured base to emission after decoding.
    if unlit {
        for name in ["base_weight", "specular_weight", "coat_weight", "fuzz_weight",
                     "transmission_weight", "subsurface_weight"] {
            b.set(name, &[0.]);
        }
        b.set("emission_color", &base[..3]);
        b.set("emission_luminance", &[1.]);
        extra[2] = 0.;
    }
    let cutoff = (alpha_mode == AlphaMode::Mask)
        .then(|| mat.and_then(|m| m.alpha_cutoff()).unwrap_or(0.5))
        .unwrap_or(-1.);
    let blend = alpha_mode == AlphaMode::Blend;
    // KHR_materials_volume boundaries ignore doubleSided, even at zero transmission.
    let volume_boundary = !unlit && !thin;
    let double_sided = volume_boundary || mat.is_some_and(|m| m.double_sided());
    b.set("alpha_cutoff", &[cutoff]);
    b.record.extra = extra;
    let dielectric_specular = !clay && !unlit && fbx.is_none() && !usd
        && (b.record.get("specular_weight")[0] != 1.
            || b.record.get("specular_color")[..3] != [1.; 3]
            || b.record.bound("specular_weight")
            || b.record.bound("specular_color"));
    // FBX exports the color layer as mesh data. Its supported material channels
    // do not implicitly bind that layer to diffuse color or coverage.
    let vertex_color = fbx.is_none();
    b.record.tag[2] = u32::from(dielectric_specular) * vork_slang::registry::FLAG_GLTF_DIELECTRIC_SPECULAR
        | u32::from(double_sided) * FLAG_DOUBLE_SIDED
        | u32::from(alpha && vertex_color) * FLAG_VERTEX_ALPHA
        | u32::from(vertex_color) * constants::FLAG_VERTEX_COLOR
        | if unlit { vork_slang::registry::FLAG_GLTF_UNLIT } else { 0 };
    // An occlusion-only texture varies across covered samples too.
    if b.record.inputs[..=OCCLUSION_INPUT].iter().any(|v| v & constants::MATERIAL_TAP_INDEX_MASK != 0) {
        b.record.tag[2] |= vork_slang::registry::FLAG_SAMPLE_MATERIAL;
    }
    let transmissive = !unlit && (!clay || alpha)
        && if clay { weight > 0. } else { source_transmission };
    let mut pending = PendingMaterial {
        record: b.record,
        uv_sources: uv_sources.sources(),
        emission_animated: false,
        source_emission: false,
        taps: b.taps,
        alpha_mask: alpha_mode == AlphaMode::Mask,
        shading: 0,
        response_animated: 0,
        zero_surface_metal: false,
        zero_program_absorption_depth: false,
        zero_program_base_weight: false,
        program_blocks_straight_crossing: false,
        response_program: 0,
        unique: None,
        double_sided,
        preserve_solid_backfaces: false,
        transparent: transmissive,
        program_coverage: None,
        opacity_animated: false,
        transmissive,
        lobes: false,
        lit: false,
        hair: false,
        physical_hair: false,
    };
    if blend || alpha_mode == AlphaMode::Mask {pending.integrate_opacity(None,pending.transmissive,false);}
    if alpha_mode == AlphaMode::Mask && !pending.transmissive {pending.record.extra[1]=3.;}
    pending.install_builtin_blocker();
    Ok((pending, source_solid_transmission))
}

pub(crate) fn material_sampler(
    d: &wgpu::Device,
    texture: Option<gltf::Texture<'_>>,
) -> wgpu::Sampler {
    use gltf::texture::{MagFilter, MinFilter, WrappingMode};
    let sampler = texture.map(|t| t.sampler());
    let wrap = |mode| match mode {
        WrappingMode::ClampToEdge => wgpu::AddressMode::ClampToEdge,
        WrappingMode::MirroredRepeat => wgpu::AddressMode::MirrorRepeat,
        WrappingMode::Repeat => wgpu::AddressMode::Repeat,
    };
    let min = sampler
        .as_ref()
        .and_then(|s| s.min_filter())
        .unwrap_or(MinFilter::LinearMipmapLinear);
    let mag = sampler
        .as_ref()
        .and_then(|s| s.mag_filter())
        .unwrap_or(MagFilter::Linear);
    d.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("glTF sampler"),
        address_mode_u: wrap(
            sampler
                .as_ref()
                .map_or(WrappingMode::Repeat, |s| s.wrap_s()),
        ),
        address_mode_v: wrap(
            sampler
                .as_ref()
                .map_or(WrappingMode::Repeat, |s| s.wrap_t()),
        ),
        mag_filter: if mag == MagFilter::Nearest {
            wgpu::FilterMode::Nearest
        } else {
            wgpu::FilterMode::Linear
        },
        min_filter: if matches!(
            min,
            MinFilter::Nearest | MinFilter::NearestMipmapNearest | MinFilter::NearestMipmapLinear
        ) {
            wgpu::FilterMode::Nearest
        } else {
            wgpu::FilterMode::Linear
        },
        mipmap_filter: if matches!(
            min,
            MinFilter::NearestMipmapLinear | MinFilter::LinearMipmapLinear
        ) {
            wgpu::MipmapFilterMode::Linear
        } else {
            wgpu::MipmapFilterMode::Nearest
        },
        lod_max_clamp: if matches!(min, MinFilter::Nearest | MinFilter::Linear) {
            0.
        } else {
            32.
        },
        ..Default::default()
    })
}

type Imported = (
    std::sync::Arc<gltf::Document>,
    std::sync::Arc<Vec<gltf::buffer::Data>>,
    ImportedImages,
);

#[derive(Default)]
pub(crate) struct ImportedImages {
    indices: import::ImageIndices,
    entries: Vec<(Image, blake3::Hash)>,
}

impl ImportedImages {
    pub(crate) fn get(&self, document_index: usize) -> Result<(&Image, blake3::Hash)> {
        let slot = self.indices.slot(document_index)
            .with_context(|| format!("missing glTF image {document_index}"))?;
        let (image, key) = &self.entries[slot];
        Ok((image, *key))
    }
}

struct ImageSource {
    inputs: crate::asset_revision::SourceFiles,
    document: std::sync::Arc<gltf::Document>,
    buffers: std::sync::Arc<Vec<gltf::buffer::Data>>,
    base: PathBuf,
    /// The device's texture side (`texture_source::decode_format`).
    max_side: u32,
}
impl ImageSource {
    /// Decode image `index` from `encoded`, or from its source when not given.
    fn decode(&self, index: usize, encoded: Option<&[u8]>) -> Result<gltf::image::Data> {
        let image = self.document.images().nth(index).context("missing glTF image")?;
        let read;
        let encoded = match encoded {
            Some(encoded) => encoded,
            None => {
                read = encoded_image_in(
                    &image, &self.buffers, Some(self.base.as_path()), &self.inputs,
                    import::identity::usd_document(&self.document),
                )?.0;
                &read
            }
        };
        decode_image_bytes(&image.source(), encoded, self.max_side)
    }
}

/// One install retains the existing decoder budget across imported assets.
/// Starting another source joins the previous group while GPU preparation continues.
#[derive(Default)]
pub(crate) struct ImageDecoders {
    handles: Vec<std::thread::JoinHandle<Result<()>>>,
}
impl ImageDecoders {
    pub(crate) fn finish(&mut self) -> Result<()> {
        let mut failures = Vec::new();
        for handle in std::mem::take(&mut self.handles) {
            let result = handle
                .join()
                .unwrap_or_else(|panic| Err(crate::failure::panicked("image decoder worker", panic)));
            if let Err(error) = result {
                failures.push(error);
            }
        }
        vork_scene::v2::diagnostics::joined(failures)
    }
}
impl Drop for ImageDecoders {
    fn drop(&mut self) {
        let _ = self.finish();
    }
}

/// Metadata is enough for an existing GPU mip payload. Expand lossless pixels
/// only when an upload actually needs them, retaining the original decoder for
/// unsupported compressed formats, cold preparation and damaged cache entries.
pub(crate) struct Image {
    width: u32,
    height: u32,
    format: gltf::image::Format,
    usd_auto_srgb: bool,
    /// Authored PNG colour conversion already produced linear RGBA half words.
    prepared_half: bool,
    data: std::cell::OnceCell<gltf::image::Data>,
    source: Option<(std::sync::Arc<ImageSource>, usize, PathBuf)>,
    pending: Option<std::sync::mpsc::Receiver<Result<gltf::image::Data>>>,
}
impl From<gltf::image::Data> for Image {
    fn from(data: gltf::image::Data) -> Self {
        Self {
            width: data.width,
            height: data.height,
            format: data.format,
            usd_auto_srgb: false,
            prepared_half: false,
            data: std::cell::OnceCell::from(data),
            source: None,
            pending: None,
        }
    }
}
impl Image {
    /// Float channels (OpenEXR) hold linear values; the sRGB transfer of a
    /// colour texture applies to integer encodings.
    pub(crate) fn float(&self) -> bool {
        matches!(self.format, gltf::image::Format::R32G32B32FLOAT | gltf::image::Format::R32G32B32A32FLOAT)
    }
    pub(crate) fn integer16(&self) -> bool {
        !eight_bit(self.format) && !self.float()
    }

    fn data(&self) -> Result<&gltf::image::Data> {
        if self.data.get().is_none() {
            let data = if let Some(pending) = &self.pending {
                pending.recv().context("image decoder worker panicked")??
            } else {
                let (source, index, path) = self.source.as_ref().context("missing image source")?;
                if let Some(data) = read_decoded(path) {
                    data
                } else {
                    let data = source.decode(*index, None)?;
                    let _ = write_decoded(path, &data);
                    data
                }
            };
            let _ = self.data.set(data);
        }
        Ok(self.data.get().unwrap())
    }
}

/// Read only the encoded source headers already in memory. Ready GPU mips do
/// not need the much larger lossless pixel cache to be read, hashed or expanded.
pub(crate) fn image_metadata(
    source: &gltf::image::Source<'_>,
    encoded: &[u8],
    max_side: u32,
) -> Result<(u32, u32, gltf::image::Format)> {
    let (width, height, color) = crate::texture_source::header(image_format(source)?, encoded, max_side)?;
    Ok((width, height, image_channel_format(color)?))
}

fn image_channel_format(color: image::ColorType) -> Result<gltf::image::Format> {
    Ok(match color {
        image::ColorType::L8 => gltf::image::Format::R8,
        image::ColorType::La8 => gltf::image::Format::R8G8,
        image::ColorType::Rgb8 => gltf::image::Format::R8G8B8,
        image::ColorType::Rgba8 => gltf::image::Format::R8G8B8A8,
        image::ColorType::L16 => gltf::image::Format::R16,
        image::ColorType::La16 => gltf::image::Format::R16G16,
        image::ColorType::Rgb16 => gltf::image::Format::R16G16B16,
        image::ColorType::Rgba16 => gltf::image::Format::R16G16B16A16,
        image::ColorType::Rgb32F => gltf::image::Format::R32G32B32FLOAT,
        image::ColorType::Rgba32F => gltf::image::Format::R32G32B32A32FLOAT,
        _ => bail!("unsupported image channel format"),
    })
}

/// The decoder for a glTF image: glTF owns URI reading; its MIME/data-URI/suffix
/// precedence is preserved here.
fn image_format(source: &gltf::image::Source<'_>) -> Result<image::ImageFormat> {
    let mime = match source {
        gltf::image::Source::View { mime_type, .. } => Some(*mime_type),
        gltf::image::Source::Uri { uri, mime_type } => uri
            .strip_prefix("data:")
            .and_then(|rest| rest.split_once(";base64,").map(|(mime, _)| mime))
            .or(*mime_type),
    };
    let refused = |what: &str| anyhow::anyhow!("{what} is not a PNG, JPEG or OpenEXR image");
    Ok(match (mime, source) {
        (Some("image/png"), _) => image::ImageFormat::Png,
        (Some("image/jpeg"), _) => image::ImageFormat::Jpeg,
        (Some("image/x-exr"), _) => image::ImageFormat::OpenExr,
        (None, gltf::image::Source::Uri { uri, .. }) => {
            match uri.rsplit('.').next().map(str::to_ascii_lowercase).as_deref() {
                Some("png") => image::ImageFormat::Png,
                Some("jpg" | "jpeg") => image::ImageFormat::Jpeg,
                Some("exr") => image::ImageFormat::OpenExr,
                _ => return Err(refused(&format!("{:?}", image_name(source)))),
            }
        }
        (Some(mime), _) => return Err(refused(&format!("MIME type {mime}"))),
        (None, _) => return Err(refused("an image without a MIME type")),
    })
}

/// An image as a person finds it: the file a URI names, never a data URI's payload.
fn image_name(source: &gltf::image::Source<'_>) -> String {
    match source {
        gltf::image::Source::Uri { uri, .. } if uri.starts_with("data:") => "an embedded data URI".into(),
        gltf::image::Source::Uri { uri, .. } => {
            let uri = uri.strip_prefix("file:").unwrap_or(uri);
            urlencoding::decode(uri).map_or_else(|_| uri.to_string(), |uri| uri.into_owned())
        }
        gltf::image::Source::View { view, .. } => format!("the image in bufferView {}", view.index()),
    }
}

/// Decode the same PNG/JPEG bytes used for content identity, without asking
/// glTF's source decoder to read or base64-decode those bytes again.
pub(crate) fn decode_image_bytes(
    source: &gltf::image::Source<'_>,
    encoded: &[u8],
    max_side: u32,
) -> Result<gltf::image::Data> {
    let format = image_format(source)?;
    if format == image::ImageFormat::Png
        && let Some((width, height, color, pixels)) = crate::texture_source::decode_png16_bytes(encoded, max_side)?
    {
        return Ok(gltf::image::Data { width, height, format: image_channel_format(color)?, pixels });
    }
    decoded_data(crate::texture_source::decode_format(format, encoded, max_side)?)
}

/// Decoded channels at their native type and precision.
pub(crate) fn decoded_data(decoded: image::DynamicImage) -> Result<gltf::image::Data> {
    Ok(gltf::image::Data {
        width: decoded.width(),
        height: decoded.height(),
        format: image_channel_format(decoded.color())?,
        pixels: decoded.into_bytes(),
    })
}

/// One diagnostic per unsupported extension per imported document, independent of
/// primitive reuse and of whether an authored material replaces an imported slot.
fn gltf_extension_warnings(document: &gltf::Document) -> Vec<String> {
    let mut counts = std::collections::BTreeMap::<String, (usize, usize)>::new();
    for material in document.materials() {
        // Typed supported extensions are consumed by gltf and absent here.
        for extension in material.extensions().into_iter().flat_map(|e| e.keys()) {
            if !GLTF_OPENPBR_EXTENSIONS.contains(&extension.as_str()) {
                counts.entry(extension.clone()).or_default().0 += 1;
            }
        }
        if material.extension_value("KHR_materials_clearcoat")
            .is_some_and(|e| e.get("clearcoatNormalTexture").is_some())
        {
            counts.entry("KHR_materials_clearcoat".into()).or_default().0 += 1;
        }
    }
    for mesh in document.meshes() {
        for primitive in mesh.primitives() {
            if primitive.extension_value("KHR_materials_variants").is_some() {
                counts.entry("KHR_materials_variants".into()).or_default().1 += 1;
            }
        }
    }
    counts.into_iter().map(|(extension, (materials, primitives))| {
        let detail = match extension.as_str() {
            "KHR_materials_variants" => "not applied yet; using primitive materials",
            "KHR_materials_clearcoat" => "clearcoatNormalTexture is not applied yet (coat normals are not shaded)",
            _ => "not applied yet",
        };
        format!("{extension}: {detail} ({materials} materials, {primitives} primitives affected)")
    }).collect()
}

pub(crate) fn warn_gltf_extensions(document: &gltf::Document, path: &Path) {
    for warning in gltf_extension_warnings(document) {
        crate::warnings::dropped("gltf_extension", serde_json::json!({"file":crate::warnings::source_name(path),"extension":warning.split(':').next(),"materials":document.materials().filter_map(|m| m.extensions().map(|e|serde_json::json!({"index":m.index(),"name":m.name(),"extensions":e}))).collect::<Vec<_>>(),"primitive_variants":document.meshes().flat_map(|m|m.primitives()).filter_map(|p|p.extension_value("KHR_materials_variants").cloned()).collect::<Vec<_>>()}), warning);
    }
}

#[cfg(test)]
pub(crate) fn load_cached(
    path: &Path,
    cache: &disk_cache::Store,
    decoders: &mut ImageDecoders,
    max_side: u32,
) -> Result<Imported> {
    load_cached_selected(path, cache, decoders, max_side, None, true, None, |_| Ok(None))
}

pub(crate) fn load_cached_selected(
    path: &Path,
    cache: &disk_cache::Store,
    decoders: &mut ImageDecoders,
    max_side: u32,
    files: Option<&crate::asset_revision::SourceFiles>,
    animation: bool,
    simulated_visuals: Option<&import::SimulatedVisuals>,
    select: impl FnOnce(&gltf::Document) -> Result<Option<std::collections::BTreeSet<usize>>>,
) -> Result<Imported> {
    decoders.finish()?;
    let inputs = files.cloned().unwrap_or_default();
    let gltf::Gltf { document, blob } = import::open_with_simulated_visuals(path, files, animation, simulated_visuals)?;
    warn_gltf_extensions(&document, path);
    let base = path.parent().unwrap_or(Path::new("./"));
    let buffers = std::sync::Arc::new(import::buffers_in(&document, Some(base), blob, &inputs)?);
    let document = std::sync::Arc::new(document);
    let source = std::sync::Arc::new(ImageSource {
        inputs,
        document: document.clone(),
        buffers: buffers.clone(),
        base: base.to_owned(),
        max_side,
    });
    let mut indices = import::ImageIndices::for_document(&document, import::ImageUse::Render);
    if let Some(selected) = select(&document)? { indices = indices.select(selected); }
    let count = indices.len();
    // Retain the existing decoder budget. Publish source identities/headers before
    // pixel work so installation can feed the existing GPU preparation queue.
    let workers = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(8)
        .min(count);
    let (ready, batches) = std::sync::mpsc::channel();
    for worker in 0..workers {
        let warnings = crate::warnings::Collector::current();
        let indices = indices.clone();
        let source = source.clone();
        let cache = cache.clone();
        let ready = ready.clone();
        let path = path.to_owned();
        let handle = std::thread::spawn(move || -> Result<()> {
            let _scope = warnings.as_ref().map(|collector| collector.enter());
            let prepared = (worker..count).step_by(workers)
                .map(|slot| source.document.images().nth(indices.document_index(slot)).unwrap())
                .map(|image| {
                    let index = image.index();
                    let name = image_name(&image.source());
                    let (result, notices) = crate::warnings::Notices::defer(|| {
                        prepare_cached(image, &source, &cache)
                            .map(|prepared| (index, prepared))
                            .with_context(|| format!("load {} image {index} ({name}); restore a valid image or re-export the asset", path.display()))
                    });
                    (index, result, notices)
                })
                .collect::<Vec<_>>();
            let mut errors = Vec::new();
            let mut notices = Vec::new();
            let prepared = prepared.into_iter().filter_map(|(index, result, image_notices)| {
                if !image_notices.is_empty() { notices.push((index, image_notices)); }
                match result {
                    Ok(prepared) => Some(prepared),
                    Err(error) => {errors.push(error); None}
                }
            }).collect::<Vec<_>>();
            if let Err(error) = vork_scene::v2::diagnostics::joined(errors) {
                let _ = ready.send((Err(error), notices));
                return Ok(());
            }
            let mut metadata = Vec::with_capacity(prepared.len());
            let mut tasks = Vec::new();
            for (index, (image, key, task)) in prepared {
                let pixels = task.map(|(pixels, task)| {
                    tasks.push(task);
                    pixels
                });
                metadata.push((index, image, key, pixels));
            }
            let _ = ready.send((Ok(metadata), notices));
            drop(ready);
            let mut failures = Vec::new();
            for task in tasks {
                let result = source
                    .decode(task.index, Some(&task.encoded))
                    .with_context(|| {
                        let name = source.document.images().nth(task.index).map(|image| image_name(&image.source())).unwrap_or_default();
                        format!("load {} image {} ({name}); restore a valid image or re-export the asset", path.display(), task.index)
                    });
                drop(task.encoded);
                match result {
                    Ok(data) => {
                        let _ = write_decoded(&task.path, &data);
                        let _ = task.pixels.send(Ok(data));
                    }
                    Err(error) => {
                        let _ = task.pixels.send(Err(anyhow::anyhow!("{error:#}")));
                        failures.push(error);
                    }
                }
            }
            vork_scene::v2::diagnostics::joined(failures)
        });
        decoders.handles.push(handle);
    }
    drop(ready);
    let mut images = Vec::with_capacity(count);
    let mut errors = Vec::new();
    let mut notices = Vec::new();
    for _ in 0..workers {
        let (batch, image_notices) = match batches.recv() {
            Ok(batch) => batch,
            Err(_) => {
                decoders.finish()?;
                bail!("image decoder returned no metadata");
            }
        };
        notices.extend(image_notices);
        let batch = match batch {
            Ok(batch) => batch,
            Err(error) => { errors.push(error); continue; }
        };
        for (index, mut image, key, pixels) in batch {
            image.pending = pixels;
            images.push((index, (image, key)));
        }
    }
    notices.sort_unstable_by_key(|(index, _)| *index);
    for (_, notices) in notices { notices.replay(); }
    if !errors.is_empty() {
        if let Err(error) = decoders.finish() {errors.push(error);}
        vork_scene::v2::diagnostics::joined(errors)?;
    }
    images.sort_unstable_by_key(|(index, _)| *index);
    let entries = images.into_iter().map(|(_, entry)| entry).collect();
    Ok((document, buffers, ImportedImages { indices, entries }))
}

const DECODED_FORMATS: [gltf::image::Format; 10] = {
    use gltf::image::Format::*;
    [
        R8,
        R8G8,
        R8G8B8,
        R8G8B8A8,
        R16,
        R16G16,
        R16G16B16,
        R16G16B16A16,
        R32G32B32FLOAT,
        R32G32B32A32FLOAT,
    ]
};

struct DecodeTask<'a> {
    index: usize,
    encoded: std::borrow::Cow<'a, [u8]>,
    path: PathBuf,
    pixels: std::sync::mpsc::Sender<Result<gltf::image::Data>>,
}
type PreparedImage<'a> = (
    Image,
    blake3::Hash,
    Option<(
        std::sync::mpsc::Receiver<Result<gltf::image::Data>>,
        DecodeTask<'a>,
    )>,
);

/// An image's encoded bytes and the source settings that select its decoder.
/// glTF's URI reader gives the same percent-decoding, file and data URI
/// semantics; without a base, external URIs are refused.
pub(crate) fn encoded_image<'a>(
    image: &gltf::Image<'_>,
    buffers: &'a [gltf::buffer::Data],
    base: Option<&Path>,
) -> Result<(std::borrow::Cow<'a, [u8]>, String)> {
    encoded_image_in(image, buffers, base, &Default::default(), false)
}

fn encoded_image_in<'a>(image: &gltf::Image<'_>, buffers: &'a [gltf::buffer::Data],
    base: Option<&Path>, inputs: &crate::asset_revision::SourceFiles, usd: bool,
) -> Result<(std::borrow::Cow<'a, [u8]>, String)> {
    use std::borrow::Cow;
    Ok(match &image.source() {
        gltf::image::Source::View { view, mime_type } => {
            (Cow::Borrowed(import::view_bytes(buffers, view)?), mime_type.to_string())
        }
        gltf::image::Source::Uri { uri, mime_type } => {
            let data = crate::failure::contain("the glTF image reader", || {
                // USD keeps authored image paths while composing captured layers.
                if !uri.starts_with("data:") {
                    return import::external_data(uri, base, |path| {
                        if inputs.export.is_some() || (usd && inputs.is_published()) {
                            inputs.source(path).read()
                        } else {
                            std::fs::read(path)
                        }
                    });
                }
                Ok(gltf::buffer::Data::from_source(gltf::buffer::Source::Uri(uri), base)?)
            })?;
            // The image decoder's format selection uses MIME, data URI MIME or file suffix.
            let setting = if uri.starts_with("data:") {
                uri.split(";base64,").next().unwrap_or(uri).to_string()
            } else {
                format!("{mime_type:?}:{}", uri.rsplit('.').next().unwrap_or(""))
            };
            (Cow::Owned(data.0), setting)
        }
    })
}

/// Keep CPU inspection and texture installation on the same missing-image fallback.
pub(crate) fn gltf_image_source<'a>(
    image: &gltf::Image<'_>,
    buffers: &'a [gltf::buffer::Data],
    base: &Path,
    display_base: &Path,
    inputs: &crate::asset_revision::SourceFiles,
    usd: bool,
) -> Result<Option<(std::borrow::Cow<'a, [u8]>, String)>> {
    match encoded_image_in(image, buffers, Some(base), inputs, usd) {
        Ok(encoded) => Ok(Some(encoded)),
        Err(error) if error.chain().any(|cause|
            cause.downcast_ref::<std::io::Error>().is_some_and(|error| error.kind() == std::io::ErrorKind::NotFound)
            || cause.downcast_ref::<gltf::Error>().is_some_and(|error|
                matches!(error, gltf::Error::Io(error) if error.kind() == std::io::ErrorKind::NotFound))) => {
            image_format(&image.source())?;
            let gltf::image::Source::Uri { uri, .. } = image.source() else { return Err(error) };
            let Some(path) = import::external(uri, display_base)? else { return Err(error) };
            crate::texture_source::warn_missing_image(&inputs.authored_name(&path));
            Ok(None)
        }
        Err(error) => Err(error).context("restore the image or correct its path"),
    }
}

fn prepare_cached<'a>(
    image: gltf::Image<'_>,
    context: &'a std::sync::Arc<ImageSource>,
    cache: &disk_cache::Store,
) -> Result<PreparedImage<'a>> {
    let usd = import::identity::usd_document(&context.document);
    let Some((encoded, settings)) = gltf_image_source(
        &image, &context.buffers, &context.base, &context.base, &context.inputs,
        usd,
    )? else {
        let data = decoded_data(crate::texture_source::magenta_image())?;
        return Ok((Image::from(data), blake3::hash(b"missing-image-magenta"), None));
    };
    let mut key = blake3::Hasher::new();
    // The store supplies format identity. Keep source settings and encoded
    // content at the existing granularity; never rehash decoded pixels.

    key.update(settings.as_bytes());
    key.update(&[0]);
    key.update(&encoded);
    let key = key.finalize();
    let path = cache.path("decoded-texture", 3, key);
    let (width, height, format) = image_metadata(&image.source(), &encoded, context.max_side)?;
    let usd_auto_srgb = usd && crate::texture_source::usd_auto_srgb(image_format(&image.source())?, &encoded)?;
    let task = if path.is_file() {
        None
    } else {
        let (pixels, receiver) = std::sync::mpsc::channel();
        Some((
            receiver,
            DecodeTask {
                index: image.index(),
                encoded,
                path: path.clone(),
                pixels,
            },
        ))
    };
    Ok((
        Image {
            width,
            height,
            format,
            usd_auto_srgb,
            prepared_half: false,
            data: std::cell::OnceCell::new(),
            source: Some((context.clone(), image.index(), path)),
            pending: None,
        },
        key,
        task,
    ))
}

const DECODED_HALF_FLAG: u32 = 1 << 31;

fn read_decoded(path: &Path) -> Option<gltf::image::Data> {
    let (data, prepared_half) = read_prepared_decoded(path)?;
    (!prepared_half).then_some(data)
}

fn read_prepared_decoded(path: &Path) -> Option<(gltf::image::Data, bool)> {
    let encoded = disk_cache::read_mapped(path)?;
    let header = encoded.get(..16)?;
    let width = u32::from_le_bytes(header[..4].try_into().ok()?);
    let height = u32::from_le_bytes(header[4..8].try_into().ok()?);
    let format_word = u32::from_le_bytes(header[8..12].try_into().ok()?);
    let prepared_half = format_word & DECODED_HALF_FLAG != 0;
    let index = (format_word & !DECODED_HALF_FLAG) as usize;
    let format = *DECODED_FORMATS.get(index)?;
    if prepared_half && format != gltf::image::Format::R16G16B16A16 {
        return None;
    }
    let bytes_per_pixel = [1u64, 2, 3, 4, 2, 4, 6, 8, 12, 16][index];
    let expected = u64::from(width)
        .checked_mul(u64::from(height))?
        .checked_mul(bytes_per_pixel)?;
    let length = u32::from_le_bytes(header[12..16].try_into().ok()?);
    if width == 0 || height == 0 || expected != u64::from(length) {
        return None;
    }
    let pixels = lz4_flex::decompress_size_prepended(&encoded[12..]).ok()?;
    if pixels.len() as u64 != expected {
        return None;
    }
    Some((gltf::image::Data { pixels, format, width, height }, prepared_half))
}
#[cfg(test)]
#[test]
fn compact_decoded_roundtrip() {
    for (index, format) in DECODED_FORMATS.iter().enumerate() {
        let bytes_per_pixel = [1, 2, 3, 4, 2, 4, 6, 8, 12, 16][index];
        let data = gltf::image::Data {
            width: 16,
            height: 8,
            format: *format,
            pixels: (0..16 * 8 * bytes_per_pixel)
                .map(|i| (i % 251) as u8)
                .collect(),
        };
        let path =
            std::env::temp_dir().join(format!("vork-decoded-{}-{index}.entry", std::process::id()));
        write_decoded(&path, &data).unwrap();
        let decoded = read_decoded(&path).unwrap();
        assert_eq!(
            (decoded.width, decoded.height, decoded.format),
            (data.width, data.height, data.format)
        );
        assert_eq!(decoded.pixels, data.pixels);
        std::fs::remove_file(path).unwrap();
    }
}

#[cfg(test)]
#[test]
fn missing_sampled_images_substitute_but_corrupt_images_and_ies_refuse() -> Result<()> {
    let renderer = pollster::block_on(Renderer::create(crate::DeviceNeeds::ALL, crate::DeviceMode::Noop(crate::NoopWork::Compile)))?;
    let root = std::env::temp_dir().join(format!("vork-missing-images-{}", std::process::id()));
    std::fs::create_dir_all(&root)?;
    let collector = crate::warnings::Collector::default();
    let _scope = collector.enter();
    let slots = Default::default();
    let mut installer = TextureInstaller::new(&renderer, &slots);
    for name in ["missing.png", "another.jpg"] {
        let view = installer.file_image(root.join(name), true)?;
        assert_eq!((view.texture().width(), view.texture().height()), (1, 1));
    }
    assert!(installer.file_image(root.join("missing.ies"), false).is_err());
    std::fs::write(root.join("corrupt.png"), b"not an image")?;
    assert!(installer.file_image(root.join("corrupt.png"), true).is_err());
    std::fs::write(root.join("mesh.gltf"), br#"{"asset":{"version":"2.0"},"images":[{"uri":"imported.png"}]}"#)?;
    let cache = disk_cache::Store::for_test(root.join("cache"));
    let mut decoders = ImageDecoders::default();
    let (_, _, images) = load_cached(&root.join("mesh.gltf"), &cache, &mut decoders, 1024)?;
    decoders.finish()?;
    assert_eq!(images.get(0)?.0.data()?.pixels, [255, 0, 255, 255]);
    assert_eq!(collector.snapshot().iter().filter(|warning| warning.code == "missing_image").count(), 3);
    std::fs::remove_dir_all(root)?;
    Ok(())
}

#[cfg(test)]
#[test]
fn all_imported_image_errors_are_collected() -> Result<()> {
    let root = std::env::temp_dir().join(format!("vork-image-errors-{}", std::process::id()));
    std::fs::create_dir_all(&root)?;
    let mut images = Vec::new();
    for index in 0..9 {
        let name = format!("broken-{index}.png");
        std::fs::write(root.join(&name), b"not a png")?;
        images.push(serde_json::json!({"uri":name}));
    }
    let path = root.join("asset.gltf");
    std::fs::write(&path, serde_json::to_vec(&serde_json::json!({"asset":{"version":"2.0"},"images":images}))?)?;
    let cache = disk_cache::Store::for_test(root.join("cache"));
    let mut decoders = ImageDecoders::default();
    let error = match load_cached(&path, &cache, &mut decoders, 1024) {
        Ok(_) => anyhow::bail!("corrupt images were admitted"), Err(error) => format!("{error:#}"),
    };
    for index in 0..9 {assert!(error.contains(&format!("image {index}")), "{error}");}
    std::fs::remove_dir_all(root)?;
    Ok(())
}

#[cfg(test)]
#[test]
fn encoded_decode_matches_gltf_source_channels_and_mime() -> Result<()> {
    let root = std::env::temp_dir().join(format!("vork-encoded-source-{}", std::process::id()));
    std::fs::create_dir_all(&root)?;
    for (name, image, encoding) in [
        (
            "sixteen bit.png",
            image::DynamicImage::ImageRgba16(image::ImageBuffer::from_pixel(
                2,
                1,
                image::Rgba([17, 256, 65000, 32768]),
            )),
            image::ImageFormat::Png,
        ),
        (
            "rgb.jpg",
            image::DynamicImage::ImageRgb8(image::ImageBuffer::from_pixel(
                2,
                1,
                image::Rgb([17, 42, 93]),
            )),
            image::ImageFormat::Jpeg,
        ),
    ] {
        let mut encoded = std::io::Cursor::new(Vec::new());
        image.write_to(&mut encoded, encoding)?;
        let bytes = encoded.into_inner();
        std::fs::write(root.join(name), &bytes)?;
        let uri = name.replace(' ', "%20");
        let source = gltf::image::Source::Uri {
            uri: &uri,
            mime_type: None,
        };
        let expected = gltf::image::Data::from_source(source.clone(), Some(&root), &[])?;
        // The URI reader used for identity pads buffers to four-byte alignment.
        let padded = gltf::buffer::Data::from_source(gltf::buffer::Source::Uri(&uri), Some(&root))?;
        let decoded = decode_image_bytes(&source, &padded.0, crate::fuzz::MAX_SIDE)?;
        assert_eq!(
            (decoded.width, decoded.height, decoded.format),
            (expected.width, expected.height, expected.format)
        );
        assert_eq!(decoded.pixels, expected.pixels);
        let mime = if encoding == image::ImageFormat::Png {
            "image/png"
        } else {
            "image/jpeg"
        };
        let document = gltf::Gltf::from_slice(&serde_json::to_vec(&serde_json::json!({
            "asset":{"version":"2.0"}, "buffers":[{"byteLength":bytes.len()}],
            "bufferViews":[{"buffer":0,"byteLength":bytes.len()}],
            "images":[{"bufferView":0,"mimeType":mime}]
        }))?)?
        .document;
        let source = document.images().next().unwrap().source();
        let expected = gltf::image::Data::from_source(
            source.clone(),
            Some(&root),
            &[gltf::buffer::Data(bytes.clone())],
        )?;
        assert_eq!(decode_image_bytes(&source, &bytes, crate::fuzz::MAX_SIDE)?.pixels, expected.pixels);
        let source = gltf::image::Source::Uri {
            uri: "data:image/png;base64,ignored",
            mime_type: Some("image/jpeg"),
        };
        if encoding == image::ImageFormat::Png {
            assert_eq!(decode_image_bytes(&source, &bytes, crate::fuzz::MAX_SIDE)?.pixels, expected.pixels);
        }
        let invalid = gltf::image::Source::Uri {
            uri: &uri,
            mime_type: Some("png"),
        };
        assert!(decode_image_bytes(&invalid, &bytes, crate::fuzz::MAX_SIDE).is_err());
    }
    std::fs::remove_dir_all(root)?;
    Ok(())
}

/// USD and glTF asset textures decode OpenEXR (Poly Haven ships DWAA, one-channel
/// maps); a refused encoding names the file.
#[cfg(test)]
#[test]
fn asset_images_read_openexr_and_refusals_name_the_file() -> Result<()> {
    use gltf::image::Source;
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/exr-textures/rough-y-dwaa.exr");
    let bytes = std::fs::read(&path)?;
    let uri = format!("file:{}", path.display());
    let source = Source::Uri { uri: &uri, mime_type: None };
    assert_eq!(image_metadata(&source, &bytes, crate::fuzz::MAX_SIDE)?, (64, 40, gltf::image::Format::R32G32B32FLOAT));
    let decoded = decode_image_bytes(&source, &bytes, crate::fuzz::MAX_SIDE)?;
    assert_eq!((decoded.width, decoded.height, decoded.format), (64, 40, gltf::image::Format::R32G32B32FLOAT));
    assert!(Image::from(decoded).float());
    assert_eq!(image_format(&Source::Uri { uri: "file:/maps/ROUGH.EXR", mime_type: None })?, image::ImageFormat::OpenExr);
    assert_eq!(image_format(&Source::Uri { uri: "data:image/x-exr;base64,", mime_type: None })?, image::ImageFormat::OpenExr);
    let error = image_format(&Source::Uri { uri: "file:/maps/rough%20map.tga", mime_type: None }).unwrap_err();
    assert_eq!(error.to_string(), "\"/maps/rough map.tga\" is not a PNG, JPEG or OpenEXR image");
    Ok(())
}

#[cfg(test)]
#[test]
fn decoded_header_rejects_short_pixel_block() -> Result<()> {
    let path = std::env::temp_dir().join(format!("vork-decoded-short-{}.entry", std::process::id()));
    let mut header = [0u8; 12];
    header[..4].copy_from_slice(&2u32.to_le_bytes());
    header[4..8].copy_from_slice(&1u32.to_le_bytes());
    header[8..].copy_from_slice(&3u32.to_le_bytes());
    let mut pixels = lz4_flex::compress_prepend_size(&[0, 1, 2, 3]);
    pixels[..4].copy_from_slice(&8u32.to_le_bytes());
    disk_cache::write_parts(&path, &[&header, &pixels])?;
    assert!(read_decoded(&path).is_none());
    std::fs::remove_file(path)?;
    Ok(())
}

#[cfg(test)]
#[test]
fn cached_image_defers_pixels_and_repairs_corrupt_entries() -> Result<()> {
    let root = std::env::temp_dir().join(format!("vork-lazy-image-{}", std::process::id()));
    std::fs::create_dir_all(&root)?;
    let path = root.join("pixels.entry");
    let pixels = vec![17, 42, 93, 255, 255, 0, 81, 128];
    image::save_buffer(
        root.join("source.png"),
        &pixels,
        2,
        1,
        image::ColorType::Rgba8,
    )?;
    let document =
        gltf::Gltf::from_slice(br#"{"asset":{"version":"2.0"},"images":[{"uri":"source.png"}]}"#)?
            .document;
    let source = std::sync::Arc::new(ImageSource {
        inputs: Default::default(),
        document: std::sync::Arc::new(document),
        buffers: std::sync::Arc::new(vec![]),
        base: root.clone(),
        max_side: crate::fuzz::MAX_SIDE,
    });
    let data = gltf::image::Data {
        pixels: pixels.clone(),
        width: 2,
        height: 1,
        format: gltf::image::Format::R8G8B8A8,
    };
    write_decoded(&path, &data)?;
    let make_image = || -> Result<Image> {
        let png = gltf::image::Source::Uri { uri: "source.png", mime_type: None };
        let (width, height, format) =
            image_metadata(&png, &std::fs::read(root.join("source.png"))?, crate::fuzz::MAX_SIDE)?;
        Ok(Image {
            width,
            height,
            format,
            usd_auto_srgb: false,
            prepared_half: false,
            data: std::cell::OnceCell::new(),
            source: Some((source.clone(), 0, path.clone())),
            pending: None,
        })
    };
    let image = make_image()?;
    assert_eq!(
        (image.width, image.height, image.format),
        (2, 1, data.format)
    );
    assert!(image.data.get().is_none());
    assert_eq!(image.data()?.pixels, pixels);
    assert!(std::ptr::eq(image.data()?, image.data()?));
    drop(image);
    // A damaged unused decoded entry does not prevent a ready GPU mip hit.
    // When pixels are requested, the ordinary integrity check must miss and
    // the original glTF decoder must repair the entry.
    std::fs::write(&path, b"damaged decoded cache")?;
    let repaired = make_image()?;
    assert!(repaired.data.get().is_none());
    assert_eq!(repaired.data()?.pixels, pixels);
    assert_eq!(
        read_decoded(&path).context("repaired cache")?.pixels,
        pixels
    );
    drop(repaired);
    std::fs::remove_dir_all(root)?;
    Ok(())
}

fn write_decoded(path: &Path, data: &gltf::image::Data) -> std::io::Result<()> {
    write_prepared_decoded(path, data, false)
}

fn write_prepared_decoded(path: &Path, data: &gltf::image::Data, prepared_half: bool) -> std::io::Result<()> {
    let mut format = DECODED_FORMATS
        .iter()
        .position(|f| *f == data.format)
        .unwrap() as u32;
    if prepared_half {
        format |= DECODED_HALF_FLAG;
    }
    // Keep the small metadata separate: appending it to a cloned pixel Vec
    // would allocate/copy the entire image and can grow that allocation again.
    let mut header = [0u8; 12];
    header[..4].copy_from_slice(&data.width.to_le_bytes());
    header[4..8].copy_from_slice(&data.height.to_le_bytes());
    header[8..].copy_from_slice(&format.to_le_bytes());
    let pixels = lz4_flex::compress_prepend_size(&data.pixels);
    disk_cache::write_parts(path, &[&header, &pixels])
}

/// Byte offset of OpenPBR parameter `parameter` (index into `v2::OPENPBR_TABLE`) of material
/// record `slot` in the record storage, and its width in f32 words.
pub(crate) fn value_location(slot: usize, parameter: usize) -> Option<(u64, usize)> {
    let p = OPENPBR.get(parameter)?;
    Some({
        (
            (slot * std::mem::size_of::<MaterialRecord>()
                + std::mem::offset_of!(MaterialRecord, values)
                + value_word(parameter) * 4) as u64,
            value_width(p.kind),
        )
    })
}

/// Targets of one material-input track, read from the install-time record storage.
pub(crate) fn track_targets(
    (name, input): (&str, &str),
    slots: &[usize],
    records: &[u8],
) -> Result<Vec<(usize, usize, Vec<f32>)>> {
    let path = format!("[\"materials\",{name:?},\"inputs\",{input:?}]");
    let p = ::vork_scene::v2::validate_openpbr_input(input)
        .with_context(|| format!("track {path}"))?;
    // The track is valid authoring data; the retained approximation is inert.
    if p.approximated { return Ok(Vec::new()); }
    let parameter = OPENPBR.iter().position(|q| q.name == p.name).unwrap();
    ensure!(
        !matches!(
            OPENPBR[parameter].kind,
            OpenPbrKind::Bool
        ),
        "track {path}: {input} is structural (thin versus solid transport)"
    );
    slots
        .iter()
        .map(|&slot| {
            let (offset, width) = value_location(slot, parameter).unwrap();
            let bytes = records
                .get(offset as usize..offset as usize + width * 4)
                .with_context(|| format!("track {path}: record {slot} is not installed"))?;
            Ok((
                slot,
                parameter,
                bytemuck::pod_collect_to_vec::<u8, f32>(bytes),
            ))
        })
        .collect()
}

/// Materials whose inputs a track animates, with those inputs. Their records must stay
/// distinct (never deduplicated) so per-frame writes reach only them.
pub(crate) fn animated_inputs(
    scene: &::vork_scene::v2::Scene,
) -> Result<std::collections::BTreeMap<String, std::collections::BTreeSet<String>>> {
    let mut out = std::collections::BTreeMap::<String, std::collections::BTreeSet<String>>::new();
    for target in scene.track_targets()?.into_iter().flatten() {
        if let ::vork_scene::TrackTarget::Material { material, input } = target {
            out.entry(material).or_default().insert(input);
        }
    }
    Ok(out)
}

fn positive_transmission_input(value: &::vork_scene::v2::Input) -> bool {
    use vork_scene::v2::{Factor, Input};
    match value {
        Input::Number(weight) => *weight > 0.,
        Input::Texture(binding) => !matches!(binding.factor, Some(Factor::Number(f)) if f <= 0.),
        Input::Attribute(binding) => !matches!(binding.factor, Some(Factor::Number(f)) if f <= 0.),
        _ => false,
    }
}

/// Clay strips the optical response from its material records. Validate the
/// authored OpenPBR inputs even in that profile.
pub(crate) fn authored_solid_transmission(material: &vork_scene::v2::Material, animated: bool) -> bool {
    material.program == "std/openpbr"
        && !matches!(material.inputs.get("geometry_thin_walled"), Some(vork_scene::v2::Input::Bool(true)))
        && (animated || material.inputs.get("transmission_weight").is_some_and(positive_transmission_input))
}

/// A std/openpbr material as a record, checked against what this renderer applies, with
/// the image each texture tap reads. Pure: images resolve to table words in
/// [`install_openpbr`] through `word`.
pub(crate) struct OpenPbrRecord {
    pub(crate) capabilities: vork_slang::ProgramCapabilities,
    pub(crate) builder: RecordBuilder,
    pub(crate) has_opacity: bool,
    pub(crate) transmissive: bool,
    pub(crate) shading: u8,
}
impl OpenPbrRecord {
    pub(crate) fn spatial_subsurface(&self) -> bool {
        self.capabilities.spatial_subsurface
    }
}
fn attribute_tap_flags(slot: usize) -> Result<u32> {
    use vork_slang::registry::{MATERIAL_ATTRIBUTE_SLOT_MASK, MATERIAL_ATTRIBUTE_SLOT_SHIFT};
    ensure!(slot <= MATERIAL_ATTRIBUTE_SLOT_MASK as usize,
        "material attribute slot {slot} exceeds the encoded slot range");
    Ok(constants::MATERIAL_ATTRIBUTE_FLAG | (slot as u32) << MATERIAL_ATTRIBUTE_SLOT_SHIFT)
}

pub(crate) fn openpbr_texture_channel(
    kind: OpenPbrKind, binding: &vork_scene::v2::TextureBinding,
) -> vork_scene::v2::Channel {
    use vork_scene::v2::Channel;
    binding.channel.clone().unwrap_or(if value_width(kind) == 1 { Channel::R } else { Channel::Rgb })
}

pub(crate) fn openpbr_input_in_clay(input: &str) -> bool {
    matches!(input, "geometry_opacity" | "alpha_cutoff")
}

/// Inspect or validate a material without assigning scene attribute slots.
pub(crate) fn openpbr_values(
    scene: &vork_scene::v2::Scene,
    name: Option<&str>,
    animated: &std::collections::BTreeSet<String>,
    word: impl FnMut(&str) -> Result<u64>,
) -> Result<OpenPbrRecord> {
    pack_openpbr_values(scene, name, animated, None, word)
}

fn pack_openpbr_values(
    scene: &::vork_scene::v2::Scene,
    name: Option<&str>,
    animated: &std::collections::BTreeSet<String>,
    attribute_names: Option<&[String]>,
    mut word: impl FnMut(&str) -> Result<u64>,
) -> Result<OpenPbrRecord> {
    use ::vork_scene::v2::{Channel, Factor, Input};
    let mut b = RecordBuilder::openpbr();
    let default_material = ::vork_scene::v2::Material {
        program: "std/openpbr".into(),
        inputs: Default::default(),
        double_sided: true,
        priority: 0,
        extinction_majorant: None,
        opacity: None,
        graph: None, pass_index: None, lightgroup: None,
    };
    let material = match name {
        None => &default_material,
        Some(name) => scene.materials.get(name)
            .with_context(|| format!("unknown material {name}"))?,
    };
    b.record.extra[0] = f32::from_bits(material.priority as u32);
    let name = name.unwrap_or("default OpenPBR");
    ensure!(
        material.implementation() == ::vork_scene::v2::MaterialImplementation::OpenPbr,
        "material {name}: install program materials through programs.rs"
    );
    let attribute_slot = |attribute: &str| -> Result<usize> {
        match attribute_names {
            Some(names) => names.binary_search_by(|name| name.as_str().cmp(attribute))
                .map_err(|_| anyhow::anyhow!("material {name}: unknown attribute {attribute}")),
            None => Ok(0),
        }
    };
    for input in animated.iter().filter(|input| !OpenPbrParam::find(input).is_some_and(|p| p.approximated)) {
        let (index, p) = param(input);
        if p.kind == OpenPbrKind::Vector3 {
            b.record.inputs[index] |= 1u32 << 31;
            if !material.inputs.contains_key(input) {
                b.record.values[value_word(index)..value_word(index) + 3].fill(0.);
            }
        }
    }
    let mut clay_transmission = false;
    for (input, value) in &material.inputs {
        let p = ::vork_scene::v2::validate_openpbr_input(input).with_context(|| format!("material {name}"))?;
        if p.approximated { continue; }
        if scene.render.settings.object_grey && !openpbr_input_in_clay(input) {
            if input == "transmission_weight" {
                // Transmission selects the default opacity integration method even
                // when clay does not need the transmission texture or dielectric.
                clay_transmission = positive_transmission_input(value);
            }
            continue;
        }
        let image = match value {
            Input::Number(x) => {
                b.set(input, &[*x]);
                continue;
            }
            Input::Vector(v) => {
                b.set(input, v);
                continue;
            }
            Input::Bool(on) => {
                b.set(input, &[f32::from(u8::from(*on))]);
                continue;
            }
            Input::Attribute(binding) => {
                ensure!(
                    matches!(p.kind, OpenPbrKind::Float | OpenPbrKind::Color3),
                    "material {name}: {input} attribute sources are not implemented for this input"
                );
                let slot = attribute_slot(&binding.attribute)?;
                let channel = match (&binding.channel, p.kind) {
                    (Some(Channel::R), _) | (None, OpenPbrKind::Float) => 0,
                    (Some(Channel::G), _) => 1,
                    (Some(Channel::B), _) => 2,
                    (Some(Channel::A), _) => 3,
                    (Some(Channel::Rgb) | None, OpenPbrKind::Color3) => CHANNEL_RGB,
                    _ => anyhow::bail!(
                        "material {name}: {input}: scalar attributes require r, g, b or a"
                    ),
                };
                let mut tap = Tap::plain(0);
                tap.uv = attribute_tap_flags(slot)?;
                b.bind(input, tap, channel)?;
                match &binding.factor {
                    Some(Factor::Number(x)) => b.set(input, &[*x]),
                    Some(Factor::Vector(v)) => b.set(input, v),
                    None => b.set(input, &vec![1.; value_width(p.kind)]),
                }
                continue;
            }
            Input::Texture(binding) => binding,
            other => anyhow::bail!("material {name}: {input}: std/openpbr does not take {}", serde_json::to_string(other)?),
        };
        ensure!(
            p.kind != OpenPbrKind::Bool,
            "material {name}: {input} textures are not implemented yet"
        );
        let binding = image;
        let image = &binding.image;
        let image_def = scene
            .images
            .get(image)
            .with_context(|| format!("material {name}: unknown image {image}"))?;
        ensure!(
            p.kind == OpenPbrKind::Color3 || image_def.supports_data_read(binding.channel.as_ref()),
            "material {name}: {input} reads data, so image {image} needs color_space \"Non-Color\""
        );
        let width = value_width(p.kind);
        let default_channel = if width == 1 { 0 } else { CHANNEL_RGB };
        let mut tap = Tap::plain(word(image)?);
        let image_channel = match openpbr_texture_channel(p.kind, binding) {
            Channel::R => 0, Channel::G => 1, Channel::B => 2,
            Channel::A => 3, Channel::Rgb => CHANNEL_RGB,
        };
        let channel = if let Some(attribute) = &binding.attribute {
            let slot = attribute_slot(attribute)?;
            use vork_slang::registry::{MATERIAL_PRODUCT_CHANNEL_SHIFT, MATERIAL_PRODUCT_FLAG};
            tap.uv = attribute_tap_flags(slot)? | MATERIAL_PRODUCT_FLAG | u32::from(image_channel) << MATERIAL_PRODUCT_CHANNEL_SHIFT;
            default_channel
        } else {
            image_channel
        };
        b.bind(input, tap, channel).with_context(|| format!("material {name}"))?;
        match &binding.factor {
            Some(Factor::Number(x)) => b.set(input, &[*x]),
            Some(Factor::Vector(v)) => b.set(input, v),
            None if p.kind == OpenPbrKind::Vector3 => b.set(input, &[1.]),
            None => b.set(input, &vec![1.; width]),
        }

    }
    // Normal/tangent tracks store ordinary tangent-space XYZ values.
    for input in animated.iter().filter(|input| !OpenPbrParam::find(input).is_some_and(|p| p.approximated)) {
        let (index, p) = param(input);
        if p.kind == OpenPbrKind::Vector3 {
            b.record.inputs[index] |= 1u32 << 31;
        }
    }
    let tracked = |input: &str| animated.contains(input);
    let opacity = b.get("geometry_opacity")[0];
    let has_opacity = opacity < 1.
        || b.bound("geometry_opacity")
        || b.bound("alpha_cutoff") || tracked("alpha_cutoff") || b.get("alpha_cutoff")[0] >= 0.
        || tracked("geometry_opacity");
    let value = |name| b.get(name)[0];
    let transmission = value("transmission_weight") > 0. || tracked("transmission_weight") || (has_opacity && clay_transmission);
    let active_subsurface = value("subsurface_weight") > 0. || b.bound("subsurface_weight") || tracked("subsurface_weight");
    let capabilities = vork_slang::ProgramCapabilities { subsurface: active_subsurface, spatial_subsurface: active_subsurface && (value("geometry_thin_walled")<0.5 || b.bound("geometry_thin_walled") || tracked("geometry_thin_walled")), ..Default::default() };
    Ok(OpenPbrRecord {
        capabilities,
        has_opacity,
        transmissive: transmission,
        shading: (if tracked("coat_weight") || tracked("fuzz_weight") {
            SHADING_LAYERS
        } else {
            0
        }) | (if tracked("base_metalness") {
            SHADING_METAL
        } else {
            0
        }),
        builder: b,
    })
}

/// An authored or default std/openpbr material as a record with its textures in the scene
/// table. No per-object override carries any of it. `animated` names the inputs tracks
/// write: they reserve blending, transmission or shader features, and keep the record distinct.
/// Facts consulted before the material table exists, alongside the final draw features.
#[derive(PartialEq)]
pub(crate) struct OpenPbrFacts {
    pane_candidate: bool,
    material: Material,
    constant_emission: bool,
    spatial_subsurface: bool,
    spectral: bool,
    header: [u32; 4],
    extra: [u32; 4],
    input_modes: [u32; constants::MATERIAL_INPUT_WORDS],
}

pub(crate) enum BindingSignature {
    OpenPbr(Box<OpenPbrFacts>),
    Program(std::sync::Arc<vork_slang::Program>, crate::programs::ProgramFacts, Vec<usize>),
}

type InputValues = std::collections::BTreeMap<String, serde_json::Value>;

pub(crate) struct BindingEdit {
    pub(crate) words: Vec<u32>,
    pub(crate) program_facts: Option<crate::programs::ProgramFacts>,
}

impl BindingSignature {
    pub(crate) fn edit(&self, before: &vork_scene::v2::Material, next: &vork_scene::v2::Scene, settings: &vork_scene::Settings, name: &str, installed_words: impl FnOnce(usize) -> Vec<u32>) -> Result<Option<BindingEdit>> {
        match self {
            Self::OpenPbr(installed) => {
                // A private binding was installed without a carrier. Activating one changes scene topology.
                let after = &next.materials[name];
                if settings.integrator.is_path() && crate::programs::openpbr_interior(after, None) {
                    return Ok(None);
                }
                // Clay can keep the same GPU record when an authored glass
                // binding changes. Reinstall to refresh its topology warning.
                if settings.object_grey
                    && authored_solid_transmission(before, false) != authored_solid_transmission(after, false)
                {
                    return Ok(None);
                }
                let (facts, words) = static_openpbr(next, name)?;
                Ok((**installed == facts).then_some(BindingEdit { words, program_facts: None }))
            }
            Self::Program(program, installed, unit_alpha_words) => {
                if let (Some(old), Some(new)) = (&before.graph, &next.materials[name].graph) {
                    let path = format!("materials.{name}.graph");
                    let old = old.lower(&path, &next.images).map_err(anyhow::Error::msg)?;
                    let new = new.lower(&path, &next.images).map_err(anyhow::Error::msg)?;
                    // Preserve the installed resource directory and every descriptor following it.
                    // The stream can change shape if it fits the identical prefix exactly.
                    let facts = crate::programs::ProgramFacts::from_graph(&new, program.capabilities);
                    if !installed.same_transport(facts) || installed.emission_guide() != facts.emission_guide()
                        || old.resources != new.resources || old.words.len() != new.words.len()
                    {
                        return Ok(None);
                    }
                    let mut words = installed_words(1 + old.words.len());
                    if words.get(1..) != Some(old.words.as_slice()) { return Ok(None); }
                    words[1..].copy_from_slice(&new.words);
                    return Ok(Some(BindingEdit { words, program_facts: Some(facts) }));
                }
                // The caller verified resource selections. Buffer descriptors follow the
                // reflected input prefix, so this write leaves their installed words intact.
                let values = crate::programs::input_values(&next.materials[name])?;
                let words = program.inputs.effect_words(&values, &Default::default())?;
                let facts = crate::programs::ProgramFacts::from_probe(program.effect_probe_shared()?.as_ref(), &words, unit_alpha_words);
                if !installed.same_transport(facts) { return Ok(None); }
                let pack = |values: &InputValues| program.inputs.pack(values, |_,_| Ok(0));
                let mut words = installed_words(program.inputs.words);
                // Preserve installed resource addresses outside the changed numeric inputs.
                for ((word, old), new) in words.iter_mut().zip(pack(&crate::programs::input_values(before)?)?).zip(pack(&values)?) {
                    if old != new { *word = new; }
                }
                Ok(Some(BindingEdit { words, program_facts: Some(facts) }))
            }
        }
    }
}

fn static_openpbr(scene: &vork_scene::v2::Scene, name: &str) -> Result<(OpenPbrFacts, Vec<u32>)> {
    let tracks = Default::default();
    // The caller has compared the resource bindings. No image decoding or
    // descriptor lookup is needed to evaluate constant input words.
    let attribute_names = crate::attributes::names(scene)?;
    let values = pack_openpbr_values(scene, Some(name), &tracks, Some(&attribute_names), |_| Ok(0))?;
    let spatial_subsurface = values.spatial_subsurface();
    let pending = openpbr_pending_unreported(scene, Some(name), &tracks, values);
    let record = pending.record;
    let facts = openpbr_facts(&pending, spatial_subsurface, openpbr_spectral(&scene.materials[name], &tracks));
    // A value edit owns only OpenPBR inputs. The installer owns the trailing emission sampling guide.
    Ok((facts, record.values[..VALUE_COUNT].iter().map(|v| v.to_bits()).collect()))
}

pub(crate) fn openpbr_spectral(material: &vork_scene::v2::Material, varying: &std::collections::BTreeSet<String>) -> bool {
    let active = |field: &str| varying.contains(field) || match material.inputs.get(field) {
        None => false, Some(vork_scene::v2::Input::Number(v)) => *v != 0., _ => true,
    };
    active("transmission_weight") && active("transmission_dispersion_scale")
}

fn openpbr_facts(pending: &PendingMaterial, spatial_subsurface: bool, spectral: bool) -> OpenPbrFacts {
    let record = &pending.record;
    OpenPbrFacts {
        pane_candidate: pending.pane_candidate(),
        constant_emission: pending.constant_source_emission(),
        spectral,
        spatial_subsurface,
        header: record.tag, extra: record.extra.map(f32::to_bits), input_modes: record.inputs.map(|word| {
            // Different images can share a tap in the descriptor-free edit probe.
            // The authored resource comparison already proves the actual binding.
            let mask = constants::MATERIAL_TAP_INDEX_MASK;
            (word & !mask) | u32::from(word & mask != 0)
        }),
        material: pending.finish(),
    }
}

pub(crate) fn install_openpbr(
    t: &mut TextureInstaller,
    scene: &::vork_scene::v2::Scene,
    name: Option<&str>,
    base: &Path,
    animated: &std::collections::BTreeSet<String>,
    attribute_names: &[String],
    editable: bool,
) -> Result<(PendingMaterial, Option<BindingSignature>)> {
    let values = pack_openpbr_values(scene, name, animated, Some(attribute_names), |image| {
        let image_def = &scene.images[image];
        let (view, sampler) = t.scene_image(image, image_def, base)?;
        Ok(t.slot(view, sampler))
    })?;
    let spatial_subsurface = values.spatial_subsurface();
    let pending = openpbr_pending(scene, name, animated, values);
    let signature = name.filter(|_| editable).map(|name| BindingSignature::OpenPbr(Box::new(openpbr_facts(
        &pending, spatial_subsurface, openpbr_spectral(&scene.materials[name], animated),
    ))));
    Ok((pending, signature))
}

pub(crate) fn openpbr_warnings(
    scene: &::vork_scene::v2::Scene,
    name: &str,
    animated: &std::collections::BTreeSet<String>,
    is_path: bool,
) -> Vec<crate::warnings::RenderWarning> {
    // Approximation-only inputs never reach the GPU table or change its layout.
    // Conservatively warn for varying values; a zero attribute factor is neutral.
    let material = scene.materials.get(name);
    let nonzero = |input: &::vork_scene::v2::Input| match input {
        ::vork_scene::v2::Input::Number(x) => *x != 0.,
        ::vork_scene::v2::Input::Vector(v) => v.iter().any(|x| *x != 0.),
        ::vork_scene::v2::Input::Attribute(b) => match &b.factor {
            Some(::vork_scene::v2::Factor::Number(x)) => *x != 0.,
            Some(::vork_scene::v2::Factor::Vector(v)) => v.iter().any(|x| *x != 0.),
            None => true,
        },
        _ => true,
    };
    let approximated: Vec<_> = ::vork_scene::v2::OPENPBR.iter().filter(|p| p.approximated)
        .filter(|p| !is_path || p.name == "base_diffuse_roughness")
        .filter(|p| animated.contains(p.name)
            || material.and_then(|m| m.inputs.get(p.name)).is_some_and(nonzero))
        .map(|p| p.name).collect();
    if approximated.is_empty() {
        return Vec::new();
    }
    vec![crate::warnings::RenderWarning {
        code: "openpbr_approximation",
        requested: serde_json::json!({"material":name,"inputs":approximated}),
        dropped: if is_path {
            format!("material {name}: base_diffuse_roughness uses Lambert diffuse")
        } else {
            format!("material {name}: OpenPBR approximation for {}; using Lambert diffuse and Beer-only transmission without interior scattering", approximated.join(", "))
        },
    }]
}

pub(crate) fn openpbr_pending(
    scene: &::vork_scene::v2::Scene,
    name: Option<&str>,
    animated: &std::collections::BTreeSet<String>,
    values: OpenPbrRecord,
) -> PendingMaterial {
    if let Some(name) = name {
        crate::warnings::refreshable(crate::warnings::WarningSource::OpenPbr(name.to_owned()),
            openpbr_warnings(scene, name, animated, scene.render.settings.integrator.is_path()));
    }
    openpbr_pending_unreported(scene, name, animated, values)
}

fn openpbr_pending_unreported(
    scene: &::vork_scene::v2::Scene,
    name: Option<&str>,
    animated: &std::collections::BTreeSet<String>,
    values: OpenPbrRecord,
) -> PendingMaterial {
    let material = name.and_then(|name| scene.materials.get(name));
    let record = values.builder.record;
    let mut pending = PendingMaterial {
        uv_sources: [0, 1],
        emission_animated: animated.contains("emission_luminance") || animated.contains("emission_color"),
        source_emission: false,
        record,
        taps: values.builder.taps,
        alpha_mask: false,
        double_sided: false,
        preserve_solid_backfaces: true,
        transparent: values.transmissive,
        program_coverage: None,
        opacity_animated: animated.contains("geometry_opacity") || animated.contains("alpha_cutoff"),
        transmissive: values.transmissive,
        lobes: false,
        lit: false,
        hair: false,
        physical_hair: false,
        shading: values.shading,
        zero_surface_metal: false,
        zero_program_absorption_depth: false,
        zero_program_base_weight: false,
        program_blocks_straight_crossing: false,
        response_program: 0,
        response_animated: if animated.contains("specular_roughness_anisotropy") {FEATURE_ANISOTROPY} else {0}
            | if animated.contains("coat_roughness_anisotropy") {FEATURE_COAT_ANISOTROPY} else {0}
            | if animated.contains("thin_film_weight") {FEATURE_FILM} else {0}
            | if animated.contains("subsurface_weight") {FEATURE_SUBSURFACE} else {0}
            | if animated.contains("specular_weight") {FEATURE_WEIGHTED_IOR} else {0}
            | if ["base_weight","specular_weight","coat_weight","fuzz_weight","transmission_weight","subsurface_weight"]
                .into_iter().any(|name|animated.contains(name)) {FEATURE_SCATTERING} else {0},
        unique: name.filter(|_| !animated.is_empty()).map(str::to_owned),
    };
    pending.coverage(
        material.is_none_or(|m| m.double_sided),
    );
    if values.has_opacity {
        pending.integrate_opacity(material.and_then(|m|m.opacity), values.transmissive, false);
    }
    if pending.record.tag[0]==0 && pending.record.get("alpha_cutoff")[0]>=0. && !pending.record.bound("alpha_cutoff") && !animated.contains("alpha_cutoff") && !pending.transmissive {pending.record.extra[1]=3.;}
    pending.install_builtin_blocker();
    pending
}

/// The same record layout and closure evaluation as Slang modules, checked in as
/// shaders/generated/{material_layout,openpbr_inputs}.slang (the build compiles
/// them; `generated_slang_modules_are_current` keeps them equal to this).
#[cfg(test)]
pub(crate) fn input_slang() -> [(&'static str, String); 2] {
    use std::fmt::Write;
    let index = |name| param(name).0;
    let word = |name| value_word(index(name));
    let mut layout = format!(
        "// Generated by materials.rs input_slang(): the material record and the inputs shading reads directly.\n\
         import vork_constants;\n\
         {}\n\
         static const uint MATERIAL_OPACITY={}u;static const uint MATERIAL_OPACITY_WORD={}u;\n\
         static const uint MATERIAL_CUTOFF={}u;static const uint MATERIAL_CUTOFF_WORD={}u;\n\
         static const uint MATERIAL_THIN={}u;static const uint MATERIAL_THIN_WORD={}u;static const uint MATERIAL_TRANSMISSION={}u;static const uint MATERIAL_TRANSMISSION_WORD={}u;\n\
         static const uint MATERIAL_COAT_NORMAL={}u;static const uint MATERIAL_COAT_NORMAL_WORD={}u;static const uint MATERIAL_NORMAL={}u;static const uint MATERIAL_NORMAL_WORD={}u;static const uint MATERIAL_TANGENT={}u;static const uint MATERIAL_TANGENT_WORD={}u;static const uint MATERIAL_COAT_TANGENT={}u;static const uint MATERIAL_COAT_TANGENT_WORD={}u;static const uint MATERIAL_OCCLUSION={}u;\n",
        material_record_slang(),
        index("geometry_opacity"),
        word("geometry_opacity"),
        index("alpha_cutoff"), word("alpha_cutoff"),
        index("geometry_thin_walled"),
        word("geometry_thin_walled"),
        index("transmission_weight"),
        word("transmission_weight"),
        index("geometry_coat_normal"),
        word("geometry_coat_normal"),
        index("geometry_normal"),
        word("geometry_normal"),
        index("geometry_tangent"),
        word("geometry_tangent"),
        index("geometry_coat_tangent"),word("geometry_coat_tangent"),
        OCCLUSION_INPUT
    );
    for name in [
        "emission_color", "emission_luminance",
        "specular_weight", "specular_ior", "transmission_color", "transmission_depth",
        "transmission_dispersion_scale", "transmission_dispersion_abbe_number",
    ] {
        writeln!(layout, "static const uint MATERIAL_{}_WORD={}u;", name.to_uppercase(), word(name)).unwrap();
    }
    let mut s = String::from(
        "// Generated by materials.rs input_slang(): every OpenPBR input from its record word or texture tap.\n\
         import vork_constants;\nimport closure;\nimport vork_material_table;\nimport material_layout;\nimport variant;\n\
         Closure material_closure<V:IVariant>(uint r, MaterialUv m, float3 normal, float3 tangent) {\n    var c=closure_defaults(normal,tangent);\n",
    );
    let mut boundary = String::from("Closure material_boundary_inputs<V:IVariant>(uint r, MaterialUv m) {\n    Closure c={};\n");
    for (i, p) in OPENPBR.iter().enumerate().filter(|(_,p)| p.closure) {
        let w = value_word(i);
        let line = match p.kind {
            OpenPbrKind::Vector3 => continue,
            OpenPbrKind::Bool => format!("material_value(r,{w}u)>.5"),
            OpenPbrKind::Float => format!("material_float<V>(r,{i}u,{w}u,m)"),
            OpenPbrKind::Color3 => format!("material_color<V>(r,{i}u,{w}u,m)"),
        };
        let line = match p.name {
            "specular_roughness_anisotropy" => format!("V.has_anisotropy ? {line} : 0."),
            "coat_roughness_anisotropy" => format!("V.has_coat_anisotropy ? {line} : 0."),
            "thin_film_weight" => format!("V.has_film ? {line} : 0."),
            _ => line,
        };
        writeln!(s, "    c.{}={line};", p.name).unwrap();
        // Fields consumed by path_boundary and matched_interior. Coverage has
        // its own table evaluator because it includes vertex alpha and cutoff.
        if matches!(p.name, "base_color" | "base_metalness" | "specular_weight" | "specular_ior"
            | "transmission_weight" | "transmission_color" | "transmission_depth"
            | "coat_weight" | "fuzz_weight" | "thin_film_weight" | "geometry_thin_walled"
            | "transmission_dispersion_scale" | "transmission_dispersion_abbe_number") {
            writeln!(boundary, "    c.{}={line};", p.name).unwrap();
        }
    }
    s.push_str("    return c;\n}\n");
    boundary.push_str("    return c;\n}\n");
    let split=s.find("Closure material_closure").unwrap();
    let (imports,body)=s.split_at(split);
    let mut camera=String::from("#if (defined(VORK_SURFACE_SLANG_OUTLINE) && (defined(VORK_NO_IMPLICIT) || !defined(VORK_CAMERA_SPLIT))) || defined(VORK_PATH_SURFACE_SLANG_OUTLINE)\n[noinline]\n#endif\nClosure material_closure<V:IVariant>(uint r, MaterialUv m, float3 normal, float3 tangent) {\n    var c=closure_defaults(normal,tangent);\n");
    for p in OPENPBR.iter().filter(|p| p.closure) {
        let w=word(p.name);
        let value=match p.kind {
            OpenPbrKind::Vector3=>continue,
            OpenPbrKind::Bool=>format!("material_value(r,{w}u)>.5"),
            OpenPbrKind::Float=>format!("material_value(r,{w}u)"),
            OpenPbrKind::Color3=>format!("material_constant_color(r,{w}u)"),
        };
        let value=match p.name {
            "specular_roughness_anisotropy"=>format!("V.has_anisotropy ? {value} : 0."),
            "coat_roughness_anisotropy"=>format!("V.has_coat_anisotropy ? {value} : 0."),
            "thin_film_weight"=>format!("V.has_film ? {value} : 0."),_=>value,
        };
        writeln!(camera,"    c.{}={value};",p.name).unwrap();
    }
    let last_tap = OPENPBR.iter().rposition(|p| p.closure && matches!(p.kind, OpenPbrKind::Float | OpenPbrKind::Color3)).unwrap();
    writeln!(camera,"    // Runtime sockets share one texture evaluator; no per-input lighting or shader variants.\n    [loop] for(uint input=0u;input<={last_tap}u;input++) {{\n        let b=material_byte<V>(r,input);if((b&REG_MATERIAL_TAP_INDEX_MASK)==0u) {{continue;}}\n        if((input=={}u && !V.has_anisotropy) || (input=={}u && !V.has_coat_anisotropy) || (input=={}u && !V.has_film)) {{continue;}}\n        let texel=material_sample(material_tap(r,b&REG_MATERIAL_TAP_INDEX_MASK,m));\n        let scalar=texel[min(b>>28u,3u)];let color=select((b>>28u)==4u,texel.rgb,float3(scalar));\n        switch(input) {{",index("specular_roughness_anisotropy"),index("coat_roughness_anisotropy"),index("thin_film_weight")).unwrap();
    for (i,p) in OPENPBR.iter().enumerate().filter(|(_,p)| p.closure) {
        let multiplier=match p.kind {OpenPbrKind::Float=>"scalar",OpenPbrKind::Color3=>"color",_=>continue};
        writeln!(camera,"        case {i}u:c.{}*={multiplier};break;",p.name).unwrap();
    }
    camera.push_str("        }\n    }\n    return c;\n}\n");
    let s=format!("{imports}#if defined(VORK_CAMERA_SPLIT) || defined(VORK_QUEUED_PATH) || defined(VORK_SURFACE_SLANG_OUTLINE)\n{camera}#else\n{body}#endif\n{boundary}");
    [("material_layout", layout), ("openpbr_inputs", s)]
}
#[cfg(test)]
#[path = "materials_tests.rs"]
mod tests;

#[cfg(test)]
#[test]
fn background_image_decode_preserves_pixels_cache_and_warm_laziness() -> Result<()> {
    let root = std::env::temp_dir().join(format!("vork-background-images-{}", std::process::id()));
    std::fs::create_dir_all(&root)?;
    let store = disk_cache::Store::for_test(root.join("cache"));
    let mut expected = Vec::new();
    let mut images = Vec::new();
    for index in 0..12 {
        let image = if index % 2 == 0 {
            image::DynamicImage::ImageRgb16(image::ImageBuffer::from_pixel(
                19,
                7,
                image::Rgb([17 + index, 32768, 65000]),
            ))
        } else {
            image::DynamicImage::ImageRgba8(image::ImageBuffer::from_pixel(
                19,
                7,
                image::Rgba([17 + index as u8, 42, 93, 128]),
            ))
        };
        let name = format!("{index}.png");
        image.save(root.join(&name))?;
        images.push(serde_json::json!({"uri": name}));
        expected.push((
            image.width(),
            image.height(),
            image_channel_format(image.color())?,
            image.into_bytes(),
        ));
    }
    let path = root.join("source.gltf");
    std::fs::write(
        &path,
        serde_json::to_vec(&serde_json::json!({
            "asset": {"version": "2.0"}, "images": images,
        }))?,
    )?;
    let mut decoders = ImageDecoders::default();
    let (_, _, images) = load_cached(&path, &store, &mut decoders, crate::fuzz::MAX_SIDE)?;
    // Request one image; leave the others unused, as an imported material can.
    assert_eq!(images.get(3)?.0.data()?.pixels, expected[3].3);
    drop(decoders); // Drop must join unused work and finish its cache publication.
    for (index, (_, key)) in images.entries.iter().enumerate() {
        let data = read_decoded(&store.path("decoded-texture", 3, *key))
            .context("unfinished decoded cache")?;
        assert_eq!(
            (data.width, data.height, data.format),
            (expected[index].0, expected[index].1, expected[index].2)
        );
        assert_eq!(data.pixels, expected[index].3);
    }
    drop(images);
    let mut decoders = ImageDecoders::default();
    let (_, _, images) = load_cached(&path, &store, &mut decoders, crate::fuzz::MAX_SIDE)?;
    decoders.finish()?;
    assert!(
        images.entries
            .iter()
            .all(|(image, _)| image.pending.is_none() && image.data.get().is_none())
    );
    drop(images);
    std::fs::remove_dir_all(root)?;
    Ok(())
}

#[cfg(test)]
#[test]
fn background_image_decode_reports_unused_source_errors_at_install_barrier() -> Result<()> {
    let root =
        std::env::temp_dir().join(format!("vork-background-image-error-{}", std::process::id()));
    std::fs::create_dir_all(&root)?;
    let store = disk_cache::Store::for_test(root.join("cache"));
    let source = root.join("broken.png");
    image::save_buffer(&source, &[17; 32 * 32 * 4], 32, 32, image::ColorType::Rgba8)?;
    let mut encoded = std::fs::read(&source)?;
    let idat = encoded
        .windows(4)
        .position(|bytes| bytes == b"IDAT")
        .unwrap();
    encoded[idat + 6] ^= 255;
    let png = gltf::image::Source::Uri { uri: "broken.png", mime_type: None };
    assert!(image_metadata(&png, &encoded, crate::fuzz::MAX_SIDE).is_ok());
    std::fs::write(&source, encoded)?;
    let path = root.join("unused.gltf");
    std::fs::write(
        &path,
        br#"{"asset":{"version":"2.0"},"images":[{"uri":"broken.png"}]}"#,
    )?;
    let mut decoders = ImageDecoders::default();
    let (_, _, images) = load_cached(&path, &store, &mut decoders, crate::fuzz::MAX_SIDE)?;
    assert!(images.get(0)?.0.data.get().is_none()); // No material ever asks for these pixels.
    let error = decoders.finish().unwrap_err().to_string();
    assert!(
        error.contains("unused.gltf") && error.contains("image 0"),
        "{error}"
    );
    drop(images);
    std::fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn unsupported_gltf_extensions_are_summarised_per_document() {
    let document = gltf::Gltf::from_slice(br#"{
        "asset":{"version":"2.0"},
        "materials":[
            {"extensions":{"KHR_materials_iridescence":{}}},
            {"extensions":{"KHR_materials_iridescence":{}}}
        ],
        "buffers":[{"byteLength":36,"uri":"positions.bin"}],
        "bufferViews":[{"buffer":0,"byteLength":36}],
        "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]}],
        "meshes":[{"primitives":[
            {"attributes":{"POSITION":0},"extensions":{"KHR_materials_variants":{}}},
            {"attributes":{"POSITION":0},"extensions":{"KHR_materials_variants":{}}}
        ]}]
    }"#).unwrap().document;
    let warnings = gltf_extension_warnings(&document);
    assert_eq!(warnings, [
        "KHR_materials_iridescence: not applied yet (2 materials, 0 primitives affected)",
        "KHR_materials_variants: not applied yet; using primitive materials (0 materials, 2 primitives affected)",
    ]);
    let supported = gltf::Gltf::from_slice(br#"{"asset":{"version":"2.0"},
        "materials":[{"extensions":{"KHR_materials_clearcoat":{"clearcoatFactor":1}}}]}
    "#).unwrap().document;
    assert!(gltf_extension_warnings(&supported).is_empty());
    let coat_normals = gltf::Gltf::from_slice(br#"{"asset":{"version":"2.0"},
        "materials":[
            {"extensions":{"KHR_materials_clearcoat":{"clearcoatNormalTexture":{"index":0}}}},
            {"extensions":{"KHR_materials_clearcoat":{"clearcoatNormalTexture":{"index":0}}}}
        ]}
    "#).unwrap().document;
    assert_eq!(gltf_extension_warnings(&coat_normals), [
        "KHR_materials_clearcoat: clearcoatNormalTexture is not applied yet (coat normals are not shaded) (2 materials, 0 primitives affected)"
    ]);
}

#[cfg(test)]
#[path = "materials_source_capacity_tests.rs"]
mod source_capacity_tests;

#[cfg(test)]
#[path = "materials_descriptor_capacity_tests.rs"]
mod descriptor_capacity_tests;

#[cfg(test)]
#[test]
#[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
fn dielectric_spills_preserve_records_and_return_every_slot() -> Result<()> {
    let r = crate::test_renderer()?;
    let images=Default::default();
    let mut installer=TextureInstaller::new(&r,&images);
    let material_layout=r.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {label:None,entries:&crate::pipelines::material_entries(false)});
    let table=installer.table(&material_layout,vec![0;16],true)?;
    let materials=table.frame_with_images(&r,&[],0,false,None,0,0)?;
    let output_layout=r.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {label:None,entries:&[crate::pipelines::buffer_entry(0,wgpu::ShaderStages::COMPUTE,wgpu::BufferBindingType::Storage {read_only:false})]});
    let buffer=|label,size,usage|crate::gpu_memory::buffer(&r.device,&wgpu::BufferDescriptor {label:Some(label),size,usage,mapped_at_creation:false});
    let output=buffer("interior test results",128,wgpu::BufferUsages::STORAGE|wgpu::BufferUsages::COPY_SRC);
    let readback=buffer("interior test readback",128+materials.shader_errors.size(),wgpu::BufferUsages::COPY_DST|wgpu::BufferUsages::MAP_READ);
    let bind=r.device.create_bind_group(&wgpu::BindGroupDescriptor {label:None,layout:&output_layout,entries:&[entry(0,output.as_entire_binding())]});
    let layout=r.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {label:None,bind_group_layouts:&[Some(&output_layout),Some(&material_layout)],immediate_size:0});
    let source=r#"import vork_constants;
import path_boundary;
[[vk::binding(0,0)]] RWStructuredBuffer<uint> results : register(u0);
[shader("compute")][numthreads(32,1,1)] void interior_test(uint3 id:SV_DispatchThreadID) {
    PathOccupancy<REG_PATH_BOUNDED_BOUNDARIES+1u> state={};uint good=1u;let count=17u+id.x;
    for(uint repeat=0u;repeat<4u;repeat++) {
        for(uint i=0u;i<count;i++) {
            var b=path_air();b.object=id.x*64u+i;b.ior=1.+float(i)/64.;b.reference_ior=b.ior;
            if(!state.cross<EqualBoundaryPriority>(b,true)) {good=0u;break;}
        }
        if(state.count==count) {
            // Remove below the owner, forcing inline/spill moves in both directions.
            let removed=count/2u;
            for(uint i=0u;i<removed;i++) state.remove(0u);
            for(uint i=0u;i<count-removed;i++) {
                let b=state.at(i);
                if(b.object!=id.x*64u+removed+i || b.ior!=1.+float(removed+i)/64.) good=0u;
            }
            // Alternate popping all entries and clearing a live spill chain.
            if((repeat&1u)==0u) {
                while(state.count>0u) state.remove(state.count-1u);
            }
        }
        state.clear();
        if(state.count!=0u || state.spill!=0u) good=0u;
    }
    results[id.x]=good;
}"#;
    let mut modules=crate::native::SOURCES.to_vec();modules.push(("interior_test",source));
    let metal=r.adapter_info.backend==wgpu::Backend::Metal;
    let (_,target,flags)=if metal {crate::forward_variant::METAL_TARGET} else {crate::forward_variant::SPIRV_TARGET};
    let registers=crate::binding_abi::material_registers(1);
    let args:Vec<_>=["-target",target].into_iter().chain(flags.iter().copied()).chain(registers.iter().map(String::as_str)).collect();
    let code=vork_slang::Compiler::discover().compile_modules(&modules,"interior_test",&[("interior_test","compute")],&args)?;
    let math_mode=wgpu::ShaderMathMode::from_safe(vork_slang::metal_source::requests_safe_math(&args));
    let shader=if metal {crate::native::module(&r.device,"interior test",None,Some(&String::from_utf8(code)?),(32,1,1),math_mode)}
        else {crate::native::module(&r.device,"interior test",Some(&code),None,(32,1,1),wgpu::ShaderMathMode::Fast)};
    let pipeline=r.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {label:None,layout:Some(&layout),module:&shader,entry_point:Some("interior_test"),compilation_options:Default::default(),cache:None});
    let mut encoder=r.device.create_command_encoder(&Default::default());
    for _ in 0..3 {
        let mut pass=encoder.begin_compute_pass(&Default::default());pass.set_pipeline(&pipeline);pass.set_bind_group(0,&bind,&[]);pass.set_bind_group(1,&materials.bind,&[]);pass.dispatch_workgroups(1,1,1);
    }
    encoder.copy_buffer_to_buffer(&output,0,&readback,0,128);
    encoder.copy_buffer_to_buffer(&materials.shader_errors,0,&readback,128,materials.shader_errors.size());
    let submission=crate::command_finish::Segments::submit(&r.queue,encoder);
    let (tx,rx)=std::sync::mpsc::channel();readback.map_async(wgpu::MapMode::Read,..,move |value|{let _=tx.send(value);});
    r.wait(Some(submission))?;rx.recv()??;
    let mapped=readback.get_mapped_range(..);let words:&[u32]=bytemuck::cast_slice(&mapped);
    assert!(words[..32].iter().all(|&word|word==1),"interior records were corrupted or allocation failed");
    let bitmap=boundary_arena::bitmap(materials.shader_errors.size());
    assert_eq!(words[32+vork_slang::registry::SHADER_DIAGNOSTICS_WORDS as usize],boundary_arena::header(materials.shader_errors.size())[0]);
    assert!(words[32+bitmap.start as usize/4..32+bitmap.end as usize/4].iter().all(|&word|word==0),"completed invocations leaked interior slots");
    Ok(())
}

#[cfg(test)]
#[test]
#[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
fn phased_programs_keep_their_material_prefix() -> Result<()> {
    let renderer = crate::test_renderer()?;
    let fixture = include_str!("../tests/fixtures/phased-grouping.json");
    let surface = "struct Inputs {float3 base_color;}; Closure surface(ShadingContext ctx, Inputs i) {Closure c={}; c.base_color=i.base_color;";
    for (body, flag, prefix) in [
        ("return c;} Closure lit(ShadingContext ctx, Inputs i, Lighting l) {return unlit(i.base_color);}",
            vork_slang::registry::FLAG_LIT_HOOK, 3),
        ("c.transmission_weight=1.; c.specular_ior=1.62; return c;}",
            vork_slang::registry::FLAG_CONSTANT_BOUNDARY, 10),
    ] {
        let mut document: serde_json::Value = serde_json::from_str(fixture)?;
        document["programs"] = serde_json::json!({"paint":{"source":format!("{surface}{body}")}});
        document["materials"]["cards_surface"]["program"] = "paint".into();
        let scene = crate::test_scene(document, Path::new("."))?;
        let installed = renderer.install(scene, Path::new("."))?;
        let table = &installed.material_table.records;
        let words: &[u32] = bytemuck::cast_slice(table);
        let block = |object: usize| {
            let slot = installed.objects[object].material_index[0] as usize;
            let start = slot * std::mem::size_of::<MaterialRecord>();
            let record: MaterialRecord = bytemuck::pod_read_unaligned(
                &table[start..start + std::mem::size_of::<MaterialRecord>()]);
            assert_ne!(record.tag[2] & flag, 0);
            let inputs = record.tag[3] as usize;
            (inputs, &words[inputs - prefix..inputs + 3])
        };
        let (ordinary, expected) = block(0);
        for object in [1, 2] {
            let (phased, actual) = block(object);
            assert_ne!(ordinary, phased);
            assert_eq!(actual, expected, "material prefix and inputs for object {object}");
        }
    }
    Ok(())
}

/// Writes program bin representatives (`tag[1]`) across only the `record_count`
/// `MaterialRecord` entries at the start of `records`, leaving the trailing
/// `material_words` region (program inputs, tables) untouched.
fn apply_program_bins(
    records: &mut [u8],
    record_count: usize,
    bins: &std::collections::HashMap<u32, u32>,
    mut on_write: impl FnMut(u64, &[u8; 4]),
) {
    if bins.is_empty() {
        return;
    }
    let stride = std::mem::size_of::<MaterialRecord>();
    let count = record_count.min(records.len() / stride);
    let tag_offset = std::mem::offset_of!(MaterialRecord, tag);
    for i in 0..count {
        let base = i * stride + tag_offset;
        let tag0 = u32::from_ne_bytes(records[base..base + 4].try_into().unwrap());
        if let Some(&rep) = bins.get(&tag0) {
            let bytes = rep.to_ne_bytes();
            records[base + 4..base + 8].copy_from_slice(&bytes);
            on_write((base + 4) as u64, &bytes);
        }
    }
}

#[cfg(test)]
#[test]
fn set_program_bins_only_updates_material_records_prefix() {
    let stride = std::mem::size_of::<MaterialRecord>();
    let tag_offset = std::mem::offset_of!(MaterialRecord, tag);
    let mut rec0 = MaterialRecord::zeroed();
    rec0.tag[0] = 8;
    let mut rec1 = MaterialRecord::zeroed();
    rec1.tag[0] = 3;
    let mut bytes = bytemuck::cast_slice(&[rec0, rec1]).to_vec();
    let tail_start = bytes.len();
    // Append a `material_words` tail whose word at a
    // MaterialRecord-stride boundary matches a program tag in `bins`.
    let mut tail = vec![0xdead_beef_u32; stride / 4 * 2];
    let trap_word = tag_offset / 4;
    tail[trap_word] = 8;
    tail[trap_word + 1] = 0x00f7_0101;
    bytes.extend_from_slice(bytemuck::cast_slice(&tail));

    let bins = std::collections::HashMap::from([(8u32, 7u32)]);
    let mut writes = Vec::new();
    apply_program_bins(&mut bytes, 2, &bins, |off, val| writes.push((off, *val)));

    assert_eq!(writes, vec![((tag_offset + 4) as u64, 7u32.to_ne_bytes())]);
    let out0: MaterialRecord = bytemuck::pod_read_unaligned(&bytes[0..stride]);
    let out1: MaterialRecord = bytemuck::pod_read_unaligned(&bytes[stride..2 * stride]);
    assert_eq!(out0.tag[1], 7, "record 0 bin rep updated");
    assert_eq!(out1.tag[1], 0, "record 1 untouched");
    assert_eq!(
        &bytes[tail_start..],
        bytemuck::cast_slice::<u32, u8>(&tail),
        "material_words tail must never be mutated by set_program_bins"
    );
}
