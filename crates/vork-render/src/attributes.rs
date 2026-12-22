//! Resolve named material attribute slots at installation; GPU readers use packed slots.
use anyhow::{Result, ensure};
use vork_scene::v2;

pub(crate) fn names(scene: &v2::Scene) -> Result<Vec<String>> {
    // Clay normalization can replace a mesh binding while leaving the original
    // material in the document. Only geometry consumers contribute to its
    // installed layout, including custom coverage, displacement and AOV stages.
    let clay_bindings = scene.render.settings.object_grey
        .then(|| crate::programs::mesh_material_names(scene));
    let mut names: std::collections::BTreeSet<_> = scene
        .materials
        .iter()
        .filter(|(name, _)| clay_bindings.as_ref().is_none_or(|used| used.contains(*name)))
        .flat_map(|(_, material)| {
            let clay_table = clay_bindings.is_some()
                && material.implementation() == v2::MaterialImplementation::OpenPbr;
            material.inputs.iter().filter_map(move |(input, value)| {
                (!clay_table || crate::materials::openpbr_input_in_clay(input))
                    .then_some(value)
            })
        })
        .filter_map(|value| value.attribute_binding().map(|binding| binding.attribute.clone()))
        .collect();
    for (name,material) in &scene.materials {
        if let Some(graph) = &material.graph {
            if clay_bindings.as_ref().is_some_and(|used| !used.contains(name)) { continue; }
            for op in graph.dependencies() {
                if let Some(v2::material_graph::Port::Literal(v2::Input::Token(attribute))) = op.ports.get("geomprop") {
                    names.insert(attribute.clone());
                }
            }
        }
    }
    Ok(names.into_iter().collect())
}

pub(crate) fn arity(ty: v2::BufferType) -> Result<u32> {
    Ok(match ty {
        v2::BufferType::F32 => 1,
        v2::BufferType::Vec2 => 2,
        v2::BufferType::Vec3 => 3,
        v2::BufferType::Vec4 => 4,
        _ => anyhow::bail!("attributes require float through float4"),
    })
}
// 4 means the destination-width prefix. Scalar destinations retain the r default;
// colour destinations retain rgb. Explicit scalar selectors broadcast.
pub(crate) fn channel(binding: &v2::AttributeBinding, width: u32) -> Result<u32> {
    use v2::Channel;
    Ok(match binding.channel {
        Some(Channel::R) => 0,
        Some(Channel::G) => 1,
        Some(Channel::B) => 2,
        Some(Channel::A) => 3,
        Some(Channel::Rgb) => {
            ensure!(width == 3, "rgb requires a float3 destination");
            4
        }
        None if width == 1 => 0,
        None => 4,
    })
}
pub(crate) fn factor(binding: &v2::AttributeBinding, width: u32) -> Result<[f32; 4]> {
    let mut result = [1.; 4];
    match &binding.factor {
        None => {}
        Some(v2::Factor::Number(v)) => result.fill(*v),
        Some(v2::Factor::Vector(v)) => {
            ensure!(
                v.len() == width as usize,
                "attribute factor requires {width} components"
            );
            result[..v.len()].copy_from_slice(v);
        }
    }
    ensure!(
        result.iter().all(|v| v.is_finite()),
        "attribute factor must be finite"
    );
    Ok(result)
}
pub(crate) fn validate(binding: &v2::AttributeBinding, width: u32, source: u32) -> Result<()> {
    let source = if source == 3 && v2::is_color_attribute(&binding.attribute) { 4 } else { source };
    let channel = channel(binding, width)?;
    if channel < 4 {
        ensure!(
            channel < source,
            "attribute {:?}: channel exceeds its {source} components",
            binding.attribute
        );
    } else {
        // float3 retains the existing rgb default for glTF COLOR float4.
        ensure!(
            source == width || (width == 3 && source == 4),
            "attribute {:?}: expected {width} components, found {source}",
            binding.attribute
        );
    }
    factor(binding, width)?;
    Ok(())
}

/// A binding has exactly one owner; ambiguity is an authoring error.
pub(crate) fn resolve<'a>(scene: &'a v2::Scene, node: &v2::Node, name: &str) -> Result<&'a str> {
    use anyhow::Context;
    let v2::NodeKind::Mesh { geometry, instances, .. } = &node.kind else { anyhow::bail!("attribute requires a native mesh") };
    // Return the scene-owned buffer key, rather than borrowing the node.
    let instance_name = instance_name(scene, geometry, name);
    let vertex = (instance_name == name).then(|| scene.geometry[geometry].attributes.get(name)).flatten();
    let instance = instances.as_ref().and_then(|i| i.attributes.get(instance_name));
    ensure!(vertex.is_none() || instance.is_none(), "attribute {name:?} exists on both geometry and instances");
    let buffer = vertex.or(instance).with_context(|| {
        let mut available: Vec<_> = scene.geometry[geometry].attributes.keys()
            .chain(instances.iter().flat_map(|i| i.attributes.keys()))
            .map(String::as_str)
            .collect();
        available.sort();
        available.dedup();
        format!(
            "missing attribute {name:?}; available: {}",
            if available.is_empty() { "none".to_owned() } else { available.join(", ") }
        )
    })?;
    Ok(scene.buffers.get_key_value(buffer).context("unknown attribute buffer")?.0)
}

pub(crate) fn instance_name<'a>(scene: &v2::Scene, geometry: &str, name: &'a str) -> &'a str {
    if name == vork_splat::POSITION && scene.gaussian_proxy_geometry.as_deref() == Some(geometry) {
        "TRANSLATION"
    } else {
        name
    }
}

pub(crate) fn scalar(ty: v2::BufferType) -> vork_slang::AttributeScalar {
    use v2::BufferType::*;
    match ty {
        I32 | Ivec2 | Ivec3 | Ivec4 => vork_slang::AttributeScalar::Int,
        U32 | Uvec2 | Uvec3 | Uvec4 => vork_slang::AttributeScalar::Uint,
        _ => vork_slang::AttributeScalar::Float,
    }
}

pub(crate) fn instance_value(
    scene: &v2::Scene, node: &v2::Node, index: Option<u32>, name: &str, buffers: &crate::buffers::SceneBuffers,
) -> Option<[f32; 4]> {
    let v2::NodeKind::Mesh { geometry, instances: Some(instances), .. } = &node.kind else { return None };
    let buffer = &buffers.data[instances.attributes.get(instance_name(scene, geometry, name))?];
    let width = buffer.element_type.width();
    let start = index? as usize * width;
    let mut value = [0.; 4];
    if width == 3 && v2::is_color_attribute(name) { value[3] = 1.; }
    for (out, word) in value.iter_mut().zip(&buffer.words[start..start + width]) {
        *out = match scalar(buffer.element_type) {
            vork_slang::AttributeScalar::Float => f32::from_bits(*word),
            vork_slang::AttributeScalar::Int => (*word as i32) as f32,
            vork_slang::AttributeScalar::Uint => *word as f32,
        };
    }
    Some(value)
}
