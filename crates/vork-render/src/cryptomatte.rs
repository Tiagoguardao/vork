//! Cryptomatte 1.2.0 identity hashing, canonical scene naming, manifest
//! generation, and unbounded per-pixel GPU coverage aggregation & ranking.
use crate::*;
use std::collections::{BTreeMap, HashMap};

/// Supported Cryptomatte matte categories on `std/path`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize)]
pub enum CryptoType {
    Object,
    Material,
    Asset,
}

impl CryptoType {
    pub const ALL: [Self; 3] = [Self::Object, Self::Material, Self::Asset];

    pub const fn channel_name(self) -> &'static str {
        match self {
            Self::Object => "crypto_object",
            Self::Material => "crypto_material",
            Self::Asset => "crypto_asset",
        }
    }

    pub const fn type_name(self) -> &'static str {
        match self {
            Self::Object => "CryptoObject",
            Self::Material => "CryptoMaterial",
            Self::Asset => "CryptoAsset",
        }
    }

    /// First 7 lowercase hex digits of unsigned `MurmurHash3_x86_32(type_name, 0)`.
    pub fn metadata_key(self) -> String {
        metadata_key(self.type_name())
    }
}

/// Exact MurmurHash3_x86_32 (seed 0 for Cryptomatte 1.2.0) over raw UTF-8 bytes.
pub fn murmur3_32(data: &[u8], seed: u32) -> u32 {
    const C1: u32 = 0xcc9e_2d51;
    const C2: u32 = 0x1b87_3593;
    let mut h = seed;
    let chunks = data.chunks_exact(4);
    let rem = chunks.remainder();
    for chunk in chunks {
        let mut k = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        k = k.wrapping_mul(C1);
        k = k.rotate_left(15);
        k = k.wrapping_mul(C2);
        h ^= k;
        h = h.rotate_left(13);
        h = h.wrapping_mul(5).wrapping_add(0xe654_6b64);
    }
    if !rem.is_empty() {
        let mut k1 = 0u32;
        for (i, &b) in rem.iter().enumerate() {
            k1 |= u32::from(b) << (i * 8);
        }
        k1 = k1.wrapping_mul(C1);
        k1 = k1.rotate_left(15);
        k1 = k1.wrapping_mul(C2);
        h ^= k1;
    }
    h ^= data.len() as u32;
    h ^= h >> 16;
    h = h.wrapping_mul(0x85eb_ca6b);
    h ^= h >> 13;
    h = h.wrapping_mul(0xc2b2_ae35);
    h ^= h >> 16;
    h
}

/// Cryptomatte 1.2.0 `uint32_to_float32` bit-pattern conversion:
/// examine exponent bits 23..30; if exponent is 0 (zero/subnormal) or 255
/// (Inf/NaN), flip bit 23 so the resulting IEEE 754 float32 is always normal
/// and never equals background `0.0` (`0x0000_0000`).
pub const fn hash_to_float_bits(hash: u32) -> u32 {
    let exp = (hash >> 23) & 0xFF;
    if exp == 0 || exp == 255 {
        hash ^ (1 << 23)
    } else {
        hash
    }
}

/// Converted IEEE 754 float32 bit pattern for a Cryptomatte name.
pub fn id_float_bits(name: &str) -> u32 {
    hash_to_float_bits(murmur3_32(name.as_bytes(), 0))
}

/// Eight lowercase hex digits of the converted float32 bit pattern (manifest value).
pub fn manifest_hex(bits: u32) -> String {
    format!("{bits:08x}")
}

/// Cryptomatte 1.2.0 metadata `<key>`: first 7 lowercase hex digits of the
/// unsigned `MurmurHash3_x86_32` of the layer/type name.
pub fn metadata_key(type_name: &str) -> String {
    format!("{:08x}", murmur3_32(type_name.as_bytes(), 0))[..7].to_owned()
}

/// Escape one canonical path segment with JSON Pointer (`~` -> `~0`, `/` -> `~1`).
pub fn escape_pointer_segment(segment: &str) -> String {
    if !segment.contains('~') && !segment.contains('/') {
        return segment.to_owned();
    }
    let mut out = String::with_capacity(segment.len() + 4);
    for ch in segment.chars() {
        match ch {
            '~' => out.push_str("~0"),
            '/' => out.push_str("~1"),
            _ => out.push(ch),
        }
    }
    out
}

/// One Cryptomatte category's manifest and EXR header identity.
#[derive(Clone, Debug)]
pub struct CryptoManifest {
    pub kind: CryptoType,
    pub key: String,
    pub entries: BTreeMap<String, String>,
    pub json: String,
}

/// Installed Cryptomatte metadata and GPU ID lookup tables (one entry per object slot).
#[derive(Clone, Debug)]
pub struct InstalledCryptomatte {
    pub types: Vec<CryptoType>,
    pub levels: u32,
    pub object_stride: u32,
    pub type_offsets: [u32; 4],
    pub id_tables: Vec<u32>,
    pub manifests: Vec<CryptoManifest>,
}

impl InstalledCryptomatte {
    /// EXR header string attributes per Cryptomatte 1.2.0 (`cryptomatte/<key>/*`).
    pub fn exr_attributes(&self) -> Vec<(String, String)> {
        let mut out = Vec::with_capacity(self.manifests.len() * 4);
        for m in &self.manifests {
            let prefix = format!("cryptomatte/{}", m.key);
            out.push((format!("{prefix}/name"), m.kind.type_name().to_owned()));
            out.push((format!("{prefix}/hash"), "MurmurHash3_32".to_owned()));
            out.push((format!("{prefix}/conversion"), "uint32_to_float32".to_owned()));
            out.push((format!("{prefix}/manifest"), m.json.clone()));
        }
        out
    }

    /// Build canonical object, material, and asset identities and check collisions.
    pub(crate) fn build(
        types: &[CryptoType],
        levels: u32,
        scene: &vork_scene::v2::Scene,
        nodes: &[crate::install::EvalNode],
        roots: &[crate::install::MeshRoot],
        draws: &[crate::install::Draw],
        material_slot_names: &[Option<String>],
        world_root: Option<usize>,
        mut material_addresses: Option<(&mut [Option<(String, Option<u16>)>], &HashMap<usize, std::sync::Arc<crate::import::bindings::MaterialSlots>>)>,
    ) -> Result<Self> {
        let mut active: Vec<CryptoType> = types.to_vec();
        active.sort();
        active.dedup();
        if active.is_empty() && material_addresses.is_none() {
            return Ok(Self {
                types: Vec::new(),
                levels,
                object_stride: 1,
                type_offsets: [0; 4],
                id_tables: Vec::new(),
                manifests: Vec::new(),
            });
        }

        // Check metadata key collisions among selected types.
        let mut seen_keys: HashMap<String, CryptoType> = HashMap::new();
        for &kind in &active {
            let key = kind.metadata_key();
            if let Some(prev) = seen_keys.insert(key.clone(), kind) {
                anyhow::bail!(
                    "cryptomatte metadata key collision {key:?} between {} and {}",
                    prev.type_name(),
                    kind.type_name()
                );
            }
        }

        // Precompute sibling ordinal within each parent for stable unnamed-node addresses.
        let mut child_counts: HashMap<Option<usize>, usize> = HashMap::new();
        let mut sibling_index = vec![0usize; nodes.len()];
        for (i, node) in nodes.iter().enumerate() {
            let ord = child_counts.entry(node.parent).or_insert(0);
            sibling_index[i] = *ord;
            *ord += 1;
        }

        let node_segment = |idx: usize| -> String {
            let name = &nodes[idx].node.name;
            if !name.is_empty() {
                escape_pointer_segment(name)
            } else {
                format!("node_{}", sibling_index[idx])
            }
        };

        let node_canonical_path = |leaf: usize| -> String {
            let mut chain = Vec::new();
            let mut cur = Some(leaf);
            while let Some(idx) = cur {
                if Some(idx) == world_root {
                    break;
                }
                chain.push(node_segment(idx));
                cur = nodes[idx].parent;
            }
            chain.reverse();
            format!("/{}", chain.join("/"))
        };

        // Highest ancestor beneath the selected world root (excluding the world root itself).
        let asset_root_node = |leaf: usize| -> usize {
            let mut cur = leaf;
            while let Some(parent) = nodes[cur].parent {
                if Some(parent) == world_root {
                    break;
                }
                cur = parent;
            }
            cur
        };

        let object_count = roots.len();
        let object_stride = u32::try_from(object_count + 1).context("cryptomatte object count overflow")?;
        let mut id_tables = vec![0u32; active.len() * (object_count + 1)];
        let mut type_offsets = [0u32; 4];
        for (t, _) in active.iter().enumerate() {
            type_offsets[t] = (t * (object_count + 1)) as u32;
        }

        let mut seen_hashes: Vec<HashMap<u32, String>> = vec![HashMap::new(); active.len()];
        let mut manifest_maps: Vec<BTreeMap<String, String>> = vec![BTreeMap::new(); active.len()];

        // Track material slot ordinal per (node, gltf_path) for inline material identity.
        let mut node_draw_slot: HashMap<(usize, usize), usize> = HashMap::new();
        let mut draw_material_slot = vec![0usize; draws.len()];
        for (di, draw) in draws.iter().enumerate() {
            if draw.instances.is_empty() {
                continue;
            }
            let node_idx = roots[draw.instances.start as usize].node;
            let slot = node_draw_slot.entry((node_idx, draw.gltf_path.identity())).or_insert(0);
            draw_material_slot[di] = *slot;
            *slot += 1;
        }

        let register_id = |t: usize,
                           kind: CryptoType,
                           name: String,
                           seen: &mut [HashMap<u32, String>],
                           manifests: &mut [BTreeMap<String, String>]|
         -> Result<u32> {
            let bits = id_float_bits(&name);
            if let Some(existing) = seen[t].get(&bits) {
                anyhow::ensure!(
                    existing == &name,
                    "cryptomatte {} hash collision ({:08x}): {:?} and {:?} map to the same float32 ID; rename one of them",
                    kind.type_name(),
                    bits,
                    existing,
                    name
                );
            } else {
                seen[t].insert(bits, name.clone());
                manifests[t].insert(name, manifest_hex(bits));
            }
            Ok(bits)
        };

        for (di, draw) in draws.iter().enumerate() {
            let mat_slot = draw_material_slot[di];
            let named_mat = material_slot_names.get(draw.material).and_then(|n| n.as_deref());
            let imported_suffix = if draw.gltf_path.len() == 0 {
                String::new()
            } else {
                let mut s = String::new();
                for (gltf_idx, gltf_name) in draw.gltf_path.nodes() {
                    s.push('/');
                    if !gltf_name.is_empty() {
                        s.push_str(&escape_pointer_segment(gltf_name));
                    } else {
                        s.push_str(&format!("#{gltf_idx}"));
                    }
                }
                s
            };

            for object in draw.instances.clone() {
                let root = &roots[object as usize];
                let base_path = node_canonical_path(root.node);
                let mut object_name = if imported_suffix.is_empty() {
                    base_path.clone()
                } else {
                    format!("{base_path}{imported_suffix}")
                };
                if let Some((_, row)) = root.subtree_placement {
                    object_name.push_str(&format!("/instance/{row}"));
                } else if let Some(idx) = root.instance_index {
                    object_name.push_str(&format!("/instance/{idx}"));
                }

                let material_address = |binding: Option<&str>, slot: Option<usize>, hierarchy: &str, namespace: &str| match binding.filter(|name| !name.starts_with('~')) {
                    Some(n) => n.to_owned(),
                    None => match slot {
                        Some(index) => format!("{base_path}{hierarchy}#{namespace}[{index}]"),
                        None => format!("{base_path}{hierarchy}#{namespace}[default]"),
                    },
                };
                if let Some((addresses, bindings)) = material_addresses.as_mut() {
                    let source = bindings.get(&root.node);
                    let binding = source.and_then(|source| source.on_node(draw.gltf_node.0, draw.material_slot));
                    let source_slot = draw.material_slot.map(|i| source.map_or(i, |s| s.source_slot(i)));
                    let address = source.and_then(|source| source.inline_address(draw.gltf_node.0, draw.material_slot))
                        .map(|suffix| format!("{base_path}{suffix}"))
                        .unwrap_or_else(|| material_address(binding, source_slot, "", if matches!(nodes[root.node].node.kind, vork_scene::NodeKind::Asset { .. }) { "source_material" } else { "material" }));
                    addresses[object as usize] = Some((address, binding
                        .and_then(|name| scene.materials.get(name)).and_then(|material| material.pass_index)));
                }
                for (t, &kind) in active.iter().enumerate() {
                    let name = match kind {
                        CryptoType::Object => object_name.clone(),
                        CryptoType::Material => material_address(named_mat, Some(mat_slot), &imported_suffix, "material"),
                        CryptoType::Asset => {
                            let top = asset_root_node(root.node);
                            let mut asset_name = format!("/{}", node_segment(top));
                            if let Some((frame, row)) = root.subtree_placement {
                                if frame == top || asset_root_node(frame) == top {
                                    asset_name.push_str(&format!("/instance/{row}"));
                                }
                            } else if top == root.node
                                && let Some(idx) = root.instance_index
                            {
                                asset_name.push_str(&format!("/instance/{idx}"));
                            }
                            asset_name
                        }
                    };
                    let bits = register_id(t, kind, name, &mut seen_hashes, &mut manifest_maps)?;
                    id_tables[type_offsets[t] as usize + (object as usize + 1)] = bits;
                }
            }
        }

        let manifests = active
            .iter()
            .zip(manifest_maps)
            .map(|(&kind, entries)| {
                let json = serde_json::to_string(&entries).context("serialize cryptomatte manifest")?;
                Ok(CryptoManifest {
                    kind,
                    key: kind.metadata_key(),
                    entries,
                    json,
                })
            })
            .collect::<Result<Vec<_>>>()?;

        Ok(Self {
            types: active,
            levels,
            object_stride,
            type_offsets,
            id_tables,
            manifests,
        })
    }
}

/// GPU stats read back from `crypto_resolve` after the final sample.
#[derive(Clone, Copy, Debug, Default)]
pub struct CryptoFrameStats {
    pub allocated_nodes: u32,
    pub pool_capacity: u32,
    pub pool_exhausted: bool,
    pub truncated_pixels: u32,
    pub max_discarded_coverage: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CryptoParams {
    size: [u32; 2],
    sample_plane: u32,
    output_plane: u32,
    type_count: u32,
    levels: u32,
    object_stride: u32,
    pool_capacity: u32,
    type_offsets: [u32; 4],
}

/// Per-view Cryptomatte GPU accumulation & ranking pass.
pub(crate) struct CryptoPass {
    accumulate: wgpu::ComputePipeline,
    resolve: wgpu::ComputePipeline,
    bind: wgpu::BindGroup,
    heads: wgpu::Buffer,
    stats: wgpu::Buffer,
    pub(crate) stats_readback: wgpu::Buffer,
    size: [u32; 2],
    pub(crate) pool_capacity: u32,
}

impl CryptoPass {
    pub(crate) fn new(
        s: &InstalledScene,
        r: &Renderer,
        uniform: &wgpu::Buffer,
        pixels: &wgpu::Buffer,
        size: [u32; 2],
        sample_plane: u32,
        output_plane: u32,
    ) -> Result<Option<Self>> {
        let crypto = &s.cryptomatte;
        if crypto.types.is_empty() {
            return Ok(None);
        }
        let d = &r.device;
        let limits = d.limits();
        let pixel_count = u64::from(size[0]) * u64::from(size[1]);
        let type_count = crypto.types.len() as u64;
        let heads_bytes = pixel_count
            .checked_mul(type_count)
            .and_then(|n| n.checked_mul(4))
            .context("cryptomatte heads buffer overflow")?;
        gpu_memory::storage_binding(&limits, "cryptomatte heads", heads_bytes, "reduce resolution or cryptomatte channels")?;

        let max_binding = u64::from(limits.max_storage_buffer_binding_size).min(limits.max_buffer_size);
        let min_nodes = pixel_count.checked_mul(type_count).context("cryptomatte node count overflow")?;
        let mem_nodes = (r.planning_memory(r.device_memory) / 8) / 12;
        let max_nodes = (max_binding / 12).min(mem_nodes.max(min_nodes)).min(u64::from(u32::MAX - 1));
        ensure!(
            min_nodes <= max_nodes,
            gpu_memory::device_limit(
                "cryptomatte unique-ID pool",
                format_args!("{} bytes minimum", min_nodes * 12),
                format_args!("limit {} bytes", max_nodes * 12),
                "reduce resolution or the number of cryptomatte channels"
            )
        );
        // Size the per-pixel unique-ID pool for at least `levels + 6` unique IDs per pixel
        // (minimum 12 per pixel), clamped by device binding and planning memory budgets.
        let nodes_per_pixel = u64::from(crypto.levels).saturating_add(6).max(12);
        let target_nodes = min_nodes.saturating_mul(nodes_per_pixel).max(4096).min(max_nodes);
        let pool_capacity = u32::try_from(target_nodes)?;
        let nodes_bytes = u64::from(pool_capacity) * 12;
        gpu_memory::storage_binding(&limits, "cryptomatte unique-ID pool", nodes_bytes, "reduce resolution or cryptomatte channels")?;

        let id_bytes = (crypto.id_tables.len().max(1) * 4) as u64;
        let id_tables = gpu_memory::buffer(
            d,
            &wgpu::BufferDescriptor {
                label: Some("cryptomatte ID tables"),
                size: id_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            },
        );
        if !crypto.id_tables.is_empty() {
            r.queue.write_buffer(&id_tables, 0, bytemuck::cast_slice(&crypto.id_tables));
        }

        let heads = gpu_memory::buffer(
            d,
            &wgpu::BufferDescriptor {
                label: Some("cryptomatte pixel heads"),
                size: heads_bytes.max(4),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            },
        );
        let nodes = gpu_memory::buffer(
            d,
            &wgpu::BufferDescriptor {
                label: Some("cryptomatte unique-ID nodes"),
                size: nodes_bytes.max(12),
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            },
        );
        let stats = gpu_memory::buffer(
            d,
            &wgpu::BufferDescriptor {
                label: Some("cryptomatte stats"),
                size: 16,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            },
        );
        let stats_readback = gpu_memory::buffer(
            d,
            &wgpu::BufferDescriptor {
                label: Some("cryptomatte stats readback"),
                size: 16,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            },
        );

        let params_value = CryptoParams {
            size,
            sample_plane,
            output_plane,
            type_count: crypto.types.len() as u32,
            levels: crypto.levels,
            object_stride: crypto.object_stride,
            pool_capacity,
            type_offsets: crypto.type_offsets,
        };
        let params = gpu_memory::buffer(
            d,
            &wgpu::BufferDescriptor {
                label: Some("cryptomatte params"),
                size: std::mem::size_of::<CryptoParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            },
        );
        r.queue.write_buffer(&params, 0, bytemuck::bytes_of(&params_value));

        let (accumulate, resolve) = r.pipelines.cryptomatte.get_or_init(|| {
            let group = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("cryptomatte"),
                entries: &layout_entries(),
            });
            let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("cryptomatte"),
                bind_group_layouts: &[Some(&group)],
                immediate_size: 0,
            });
            let acc_shader = &native::CRYPTOMATTE_CRYPTO_ACCUMULATE;
            let res_shader = &native::CRYPTOMATTE_CRYPTO_RESOLVE;
            let acc = r.compiler.compute_entry(
                &layout,
                &native::shader_module(d, acc_shader),
                acc_shader.entry,
                "cryptomatte accumulate",
            );
            let res = r.compiler.compute_entry(
                &layout,
                &native::shader_module(d, res_shader),
                res_shader.entry,
                "cryptomatte resolve",
            );
            (acc, res)
        }).clone();

        let group = accumulate.get_bind_group_layout(0);
        let entries = [
            entry(0, uniform.as_entire_binding()),
            entry(1, pixels.as_entire_binding()),
            entry(2, id_tables.as_entire_binding()),
            entry(3, heads.as_entire_binding()),
            entry(4, nodes.as_entire_binding()),
            entry(5, stats.as_entire_binding()),
            entry(6, params.as_entire_binding()),
        ];
        let bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cryptomatte"),
            layout: &group,
            entries: &entries,
        });

        Ok(Some(Self {
            accumulate,
            resolve,
            bind,
            heads,
            stats,
            stats_readback,
            size,
            pool_capacity,
        }))
    }

    pub(crate) fn clear(&self, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.heads, 0, None);
        encoder.clear_buffer(&self.stats, 0, None);
    }

    pub(crate) fn encode_accumulate(&self, encoder: &mut wgpu::CommandEncoder, first_sample: bool) {
        if first_sample {
            self.clear(encoder);
        }
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("cryptomatte sample accumulate"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.accumulate);
        pass.set_bind_group(0, &self.bind, &[]);
        pass.dispatch_workgroups(self.size[0].div_ceil(8), self.size[1].div_ceil(8), 1);
    }

    pub(crate) fn encode_resolve(&self, encoder: &mut wgpu::CommandEncoder) {
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cryptomatte rank resolve"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.resolve);
            pass.set_bind_group(0, &self.bind, &[]);
            pass.dispatch_workgroups(self.size[0].div_ceil(8), self.size[1].div_ceil(8), 1);
        }
        encoder.copy_buffer_to_buffer(&self.stats, 0, &self.stats_readback, 0, 16);
    }

    pub(crate) fn parse_stats(&self, bytes: &[u8]) -> CryptoFrameStats {
        let words: &[u32] = bytemuck::cast_slice(&bytes[..16]);
        CryptoFrameStats {
            allocated_nodes: words[0],
            pool_capacity: self.pool_capacity,
            pool_exhausted: words[1] != 0,
            truncated_pixels: words[2],
            max_discarded_coverage: f32::from_bits(words[3]),
        }
    }
}

pub(crate) fn layout_entries() -> [wgpu::BindGroupLayoutEntry; 7] {
    use wgpu::BufferBindingType::{Storage, Uniform};
    let types = [
        Uniform,
        Storage { read_only: false },
        Storage { read_only: true },
        Storage { read_only: false },
        Storage { read_only: false },
        Storage { read_only: false },
        Uniform,
    ];
    std::array::from_fn(|binding| {
        pipelines::buffer_entry(binding as u32, wgpu::ShaderStages::COMPUTE, types[binding])
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn murmur3_32_matches_known_cryptomatte_vectors() {
        // Standard MurmurHash3_x86_32 (seed 0) test vectors (verified against reference C implementation).
        assert_eq!(murmur3_32(b"", 0), 0x0000_0000);
        assert_eq!(murmur3_32(b"hello", 0), 0x248b_fa47);
        assert_eq!(murmur3_32(b"hello, world", 0), 0x149b_bb7f);
        assert_eq!(murmur3_32(b"bunny", 0), 0x1385_1a76);
        assert_eq!(murmur3_32(b"default", 0), 0x42c9_679f);
        // Official Cryptomatte specification 1.2.0 / Psyop reference vectors:
        assert_eq!(id_float_bits("hello"), 0x248b_fa47);
        assert_eq!(manifest_hex(id_float_bits("hello")), "248bfa47");
        assert_eq!(CryptoType::Object.metadata_key(), "3ae39a5");
        assert_eq!(CryptoType::Material.metadata_key(), "be359d6");
        assert_eq!(CryptoType::Asset.metadata_key(), "f42029d");
        // Verify exact UTF-8 bytes without Unicode normalization (NFC vs NFD differ).
        let nfc = "caf\u{00e9}";
        let nfd = "cafe\u{0301}";
        assert_ne!(id_float_bits(nfc), id_float_bits(nfd));
        // Metadata keys are first 7 hex digits of unsigned MurmurHash3_32(type_name, 0).
        for kind in CryptoType::ALL {
            let key = kind.metadata_key();
            assert_eq!(key.len(), 7);
            assert!(key.chars().all(|c| matches!(c, '0'..='9' | 'a'..='f')));
        }
    }

    #[test]
    fn hash_to_float_bits_corrects_zero_and_255_exponents() {
        // Exponent 0 (zero / subnormal) flips bit 23 -> exponent 1, never zero.
        assert_eq!(hash_to_float_bits(0x0000_0000), 0x0080_0000);
        assert_eq!(hash_to_float_bits(0x0012_3456), 0x0092_3456);
        assert_eq!(hash_to_float_bits(0x8000_0001), 0x8080_0001);
        // Exponent 255 (Inf / NaN) flips bit 23 -> exponent 254 (finite normal).
        assert_eq!(hash_to_float_bits(0x7f80_0000), 0x7f00_0000);
        assert_eq!(hash_to_float_bits(0x7fff_ffff), 0x7f7f_ffff);
        assert_eq!(hash_to_float_bits(0xff80_1234), 0xff00_1234);
        // Normal exponents pass through untouched.
        assert_eq!(hash_to_float_bits(0x3f80_0000), 0x3f80_0000);
        assert_eq!(hash_to_float_bits(0x248b_fa47), 0x248b_fa47);
        // Every converted value is finite, normal, and nonzero.
        for sample in [0u32, 1, 0x007f_ffff, 0x7f80_0000, 0xffff_ffff, 0x8000_0000] {
            let bits = hash_to_float_bits(sample);
            let f = f32::from_bits(bits);
            assert!(f.is_normal() && bits != 0, "{sample:#010x} -> {bits:#010x}");
        }
    }

    #[test]
    fn pointer_escaping_preserves_slashes_and_tildes() {
        assert_eq!(escape_pointer_segment("plain_name"), "plain_name");
        assert_eq!(escape_pointer_segment("a/b~c/d~0"), "a~1b~0c~1d~00");
    }

    #[test]
    fn metadata_attributes_follow_cryptomatte_1_2_0_schema() {
        let m = CryptoManifest {
            kind: CryptoType::Object,
            key: CryptoType::Object.metadata_key(),
            entries: BTreeMap::from([("/sphere".to_owned(), manifest_hex(id_float_bits("/sphere")))]),
            json: format!("{{\"/sphere\":\"{}\"}}", manifest_hex(id_float_bits("/sphere"))),
        };
        let installed = InstalledCryptomatte {
            types: vec![CryptoType::Object],
            levels: 6,
            object_stride: 2,
            type_offsets: [0; 4],
            id_tables: vec![0, id_float_bits("/sphere")],
            manifests: vec![m],
        };
        let attrs: BTreeMap<_, _> = installed.exr_attributes().into_iter().collect();
        let k = CryptoType::Object.metadata_key();
        assert_eq!(attrs[&format!("cryptomatte/{k}/name")], "CryptoObject");
        assert_eq!(attrs[&format!("cryptomatte/{k}/hash")], "MurmurHash3_32");
        assert_eq!(attrs[&format!("cryptomatte/{k}/conversion")], "uint32_to_float32");
        assert!(attrs[&format!("cryptomatte/{k}/manifest")].contains("\"/sphere\""));
    }
}
