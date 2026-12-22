//! Source material slots and per-node bindings for one asset placement.
use anyhow::{Context, Result, ensure};
use std::collections::BTreeMap;
use vork_scene::{NodeKind, Table};

/// Extra material slots for individual placed meshes; primitives retain their source slot.
#[derive(Clone, Default)]
pub(crate) struct NodeMaterialSlots(BTreeMap<(usize, Option<usize>), usize>);

impl NodeMaterialSlots {
    pub(crate) fn uv_overrides(
        &self,
        layout: impl Fn(Option<usize>) -> [u32; 2],
    ) -> Vec<(usize, Option<usize>, [u32; 2])> {
        self.0
            .iter()
            .filter_map(|(&(node, source), &slot)| {
                let uv = layout(Some(slot));
                (uv != layout(source)).then_some((node, source, uv))
            })
            .collect()
    }

    pub(crate) fn slot(&self, node: usize, source: Option<usize>) -> Option<usize> {
        self.0.get(&(node, source)).copied().or(source)
    }
}

struct Selectors<'a> {
    doc: Option<&'a gltf::Document>,
    fbx: bool,
    count: usize,
    identities: Option<super::identity::Identities>,
    variant_sources: BTreeMap<usize, usize>,
}

impl Selectors<'_> {
    fn specific<'a>(
        &mut self,
        materials: &'a Table<String>,
    ) -> Result<BTreeMap<usize, (&'a str, &'a String)>> {
        let mut result = BTreeMap::new();
        for (key, name) in materials.iter().filter(|(key, _)| key.as_str() != "*") {
            let slot = if let Some(doc) = self.doc {
                if self.identities.is_none() {
                    self.identities = Some(super::identity::materials(doc, self.fbx)?);
                }
                self.identities.as_ref().unwrap().resolve(key)?
            } else {
                let index = key
                    .strip_prefix('#')
                    .and_then(|s| s.parse::<usize>().ok())
                    .context("asset material bindings require a glTF document")?;
                ensure!(index < self.count, "unknown imported material index {key}");
                index
            };
            ensure!(
                result.insert(slot, (key.as_str(), name)).is_none(),
                "multiple remaps target imported material #{slot}"
            );
        }
        Ok(result)
    }

    fn root_slots<T: Clone>(
        &mut self,
        materials: &Table<String>,
        binding: impl Fn(&str, &String) -> T,
    ) -> Result<(Vec<Option<T>>, Option<T>)> {
        let default = materials.get("*").map(|name| binding("*", name));
        let mut slots = vec![default.clone(); self.count];
        for (slot, (key, name)) in self.specific(materials)? {
            slots[slot] = Some(binding(key, name));
        }
        if let Some(doc) = self.doc
            && (self.fbx || super::identity::usd_document(doc))
        {
            for material in doc.materials() {
                if let Some(source) = super::identity::source_slot(&material) {
                    let index = material.index().unwrap();
                    let binding = slots.get(source).with_context(|| {
                        format!("imported material #{index} has invalid source slot #{source}")
                    })?;
                    slots[index] = binding.clone();
                    self.variant_sources.insert(index, source);
                }
            }
        }
        Ok((slots, default))
    }
}

pub(crate) fn asset_material_slots(
    materials: &Table<String>,
    doc: Option<&gltf::Document>,
    count: usize,
    fbx: bool,
) -> Result<(Vec<Option<String>>, Option<String>)> {
    Selectors {
        doc,
        count,
        fbx,
        identities: None,
        variant_sources: BTreeMap::new(),
    }
    .root_slots(materials, |_, name| name.clone())
}

pub(crate) struct MaterialSlots {
    pub(crate) slots: Vec<Option<String>>,
    pub(crate) default: Option<String>,
    pub(crate) node_slots: NodeMaterialSlots,
    inline_addresses: BTreeMap<Option<usize>, String>,
    variant_sources: BTreeMap<usize, usize>,
}

impl MaterialSlots {
    pub(crate) fn new(kind: &NodeKind, doc: Option<&gltf::Document>) -> Result<Self> {
        let mut node_slots = NodeMaterialSlots::default();
        let mut inline_addresses = BTreeMap::new();
        let mut variant_sources = BTreeMap::new();
        let (slots, default) = match kind {
            NodeKind::Mesh { materials, .. } => {
                let mut slots: Vec<_> = materials.iter().cloned().map(Some).collect();
                if slots.is_empty() {
                    slots.push(None);
                }
                (slots, None)
            }
            NodeKind::Asset {
                file,
                materials,
                nodes,
            } => {
                let fbx = super::fbx::is_file(file.as_ref());
                let count = doc.map_or_else(
                    || usize::from(crate::splats::is_file(file)),
                    |doc| doc.materials().len(),
                );
                let mut selectors = Selectors {
                    doc,
                    count,
                    fbx,
                    identities: None,
                    variant_sources: BTreeMap::new(),
                };
                let address = |owner: &str, key: &str, name: &str| name.starts_with('~').then(||
                    format!("{owner}#material[{}]", crate::cryptomatte::escape_pointer_segment(key)));
                let (root, fallback) = selectors.root_slots(materials, |key, name|
                    (name.clone(), address("", key, name)))?;
                variant_sources = std::mem::take(&mut selectors.variant_sources);
                let mut take_name = |slot, binding: Option<(String, Option<String>)>| binding.map(|(name, address)| {
                    if let Some(address) = address { inline_addresses.insert(slot, address); }
                    name
                });
                let mut slots: Vec<_> = root.into_iter().enumerate()
                    .map(|(i, binding)| take_name(Some(i), binding)).collect();
                let default = take_name(None, fallback);
                if let Some(doc) = doc.filter(|_| nodes.values().any(|n| !n.materials.is_empty())) {
                    let identities = super::identity::nodes(doc, fbx)?;
                    // Append local finishes after the document slots so the original indices stay valid.
                    let mut extra_slots = BTreeMap::new();
                    for (key, overrides) in nodes.iter().filter(|(_, n)| !n.materials.is_empty()) {
                        let index = identities.resolve(key)?;
                        let mesh = doc
                            .nodes()
                            .nth(index)
                            .and_then(|node| node.mesh())
                            .with_context(|| {
                                format!("asset node {key:?}: material bindings need a mesh")
                            })?;
                        let wildcard = overrides.materials.get("*").map(|name| ("*", name));
                        let owner = format!("/{}", crate::cryptomatte::escape_pointer_segment(key));
                        let local = selectors
                            .specific(&overrides.materials)
                            .with_context(|| format!("asset node {key:?} materials"))?;
                        for primitive in mesh.primitives() {
                            let source = primitive.material().index();
                            let name = source
                                .map(|i| variant_sources.get(&i).copied().unwrap_or(i))
                                .and_then(|i| local.get(&i).copied())
                                .or(wildcard);
                            if let Some((selector, name)) = name {
                                let suffix = address(&owner, selector, name);
                                let slot = *extra_slots.entry((name.clone(), suffix.clone())).or_insert_with(|| {
                                    if let Some(suffix) = suffix { inline_addresses.insert(Some(slots.len()), suffix); }
                                    slots.push(Some(name.clone()));
                                    slots.len() - 1
                                });
                                node_slots.0.insert((index, source), slot);
                            }
                        }
                    }
                }
                (slots, default)
            }
            _ => (Vec::new(), None),
        };
        Ok(Self {
            slots,
            default,
            node_slots,
            inline_addresses,
            variant_sources,
        })
    }

    pub(crate) fn select(&self, slot: Option<usize>) -> Option<&str> {
        match slot {
            Some(index) if index < self.slots.len() => self.slots[index].as_deref(),
            _ => self.default.as_deref(),
        }
    }

    pub(crate) fn source_slot(&self, translated: usize) -> usize {
        self.variant_sources.get(&translated).copied().unwrap_or(translated)
    }

    pub(crate) fn inline_address(&self, node: usize, source: Option<usize>) -> Option<&str> {
        let slot = self.node_slots.slot(node, source).filter(|i| *i < self.slots.len());
        self.inline_addresses.get(&slot).map(String::as_str)
    }

    pub(crate) fn on_node(&self, node: usize, source: Option<usize>) -> Option<&str> {
        self.select(self.node_slots.slot(node, source))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn rejects_out_of_range_material_variant_source_slots() -> Result<()> {
        for (generator, source) in [("vork OpenUSD", 1), ("vork OpenUSD", 999), ("other", 999)] {
            let doc = gltf::Gltf::from_slice(&serde_json::to_vec(&json!({
                "asset": {"version": "2.0", "generator": generator},
                "materials": [{"extras": {"source_slot": source}}]
            }))?)?;
            let result = asset_material_slots(&Table::default(), Some(&doc.document), 1, false);
            if generator == "vork OpenUSD" {
                assert_eq!(
                    result.unwrap_err().to_string(),
                    format!("imported material #0 has invalid source slot #{source}")
                );
            } else {
                assert_eq!(result?, (vec![None], None));
            }
        }
        Ok(())
    }
}
