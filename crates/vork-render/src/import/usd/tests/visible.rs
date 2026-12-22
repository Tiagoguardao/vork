use super::*;
use glam::{Affine2, Mat4, Vec2, Vec3};

fn node<'a>(asset: &'a gltf::Gltf, path: &str) -> gltf::Node<'a> {
    asset.nodes().find(|n| n.name() == Some(path)).unwrap()
}

#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn intrinsic_shapes_match_openusd_extents_and_keep_instance_bindings() -> Result<()> {
    let warnings = crate::warnings::Collector::quiet();
    let _scope = warnings.enter();
    let asset = fixture("intrinsics.usda", include_bytes!("intrinsics.usda"))?;
    let blob = asset.blob.as_deref().unwrap();
    // Local half-extents from UsdGeom.Boundable.ComputeExtentFromPlugins.
    let extents = [
        ("/DefaultCube", [1., 1., 1.]),
        ("/DefaultSphere", [1., 1., 1.]),
        ("/DefaultCylinder", [1., 1., 1.]),
        ("/DefaultCone", [1., 1., 1.]),
        ("/DefaultCapsule", [0.5, 0.5, 1.]),
        ("/DefaultPlane", [1., 1., 0.]),
        ("/Authored/Cube", [3., 3., 3.]),
        ("/Authored/Sphere", [1.25, 1.25, 1.25]),
        ("/Authored/Cylinder", [2., 3., 3.]),
        ("/Authored/Cone", [2., 3., 2.]),
        ("/Authored/Capsule", [4., 1., 1.]),
        ("/Authored/PlaneX", [0., 3., 2.]),
        ("/Authored/PlaneY", [2., 0., 3.]),
        ("/Authored/PlaneZ", [2., 3., 0.]),
        ("/Sampled", [2., 2., 2.]),
        ("/InstanceRootSmall", [0.5, 0.5, 0.5]),
        ("/InstanceRootLarge", [4., 4., 4.]),
    ];
    let center = Vec3::new(10., 20., 30.);
    let parent = Mat4::from_cols_array_2d(&node(&asset, "/Authored").transform().matrix());
    let control = node(&asset, "/Authored/Control").mesh().unwrap();
    let control = control.primitives().next().unwrap();
    let control_positions = control.reader(|_| Some(blob)).read_positions().unwrap();
    assert_eq!(
        control_positions
            .map(|p| parent.transform_point3(Vec3::from(p)))
            .reduce(Vec3::min),
        Some(center)
    );

    for (path, half) in extents {
        let mesh = node(&asset, path)
            .mesh()
            .unwrap_or_else(|| panic!("missing geometry for {path}"));
        let primitive = mesh.primitives().next().unwrap();
        let reader = primitive.reader(|_| Some(blob));
        let positions: Vec<Vec3> = reader.read_positions().unwrap().map(Vec3::from).collect();
        let normals: Vec<Vec3> = reader.read_normals().unwrap().map(Vec3::from).collect();
        let half = Vec3::from(half);
        let min = positions.iter().copied().reduce(Vec3::min).unwrap();
        let max = positions.iter().copied().reduce(Vec3::max).unwrap();
        assert!(
            min.abs_diff_eq(-half, 1e-6) && max.abs_diff_eq(half, 1e-6),
            "{path}: {min} to {max}"
        );
        let indices: Vec<_> = reader.read_indices().unwrap().into_u32().collect();
        for tri in indices.chunks_exact(3) {
            let [a, b, c] = [tri[0], tri[1], tri[2]].map(|index| positions[index as usize]);
            let cross = (b - a).cross(c - a);
            assert!(
                tri.iter().all(|&index| cross.dot(normals[index as usize]) > 0.),
                "{path}: winding and normal disagree"
            );
        }
        if path.starts_with("/Authored/") {
            let world = positions.iter().map(|&p| parent.transform_point3(p));
            assert!(
                world
                    .clone()
                    .reduce(Vec3::min)
                    .unwrap()
                    .abs_diff_eq(center - half, 1e-6),
                "{path}"
            );
            assert!(
                world
                    .reduce(Vec3::max)
                    .unwrap()
                    .abs_diff_eq(center + half, 1e-6),
                "{path}"
            );
            assert_eq!(primitive.material().name(), Some("/Finish"));
        }
        if path.contains("Plane") {
            assert_eq!(
                primitive.material().double_sided(),
                !path.ends_with("PlaneY")
            );
        }
    }
    let apex = node(&asset, "/Authored/Cone")
        .mesh()
        .unwrap()
        .primitives()
        .next()
        .unwrap()
        .reader(|_| Some(blob))
        .read_positions()
        .unwrap()
        .filter(|p| p[1] == 3.)
        .collect::<Vec<_>>();
    assert!(!apex.is_empty());
    assert!(apex.iter().all(|p| *p == [0., 3., 0.]));
    for shape in [
        "Cube", "Sphere", "Cylinder", "Cone", "Capsule", "PlaneX", "PlaneY", "PlaneZ",
    ] {
        let a = node(&asset, &format!("/InstanceA/{shape}"))
            .mesh()
            .unwrap()
            .index();
        let b = node(&asset, &format!("/InstanceB/{shape}"))
            .mesh()
            .unwrap()
            .index();
        assert_eq!(a, b, "{shape}");
    }
    let scatter = node(&asset, "/Scatter");
    let prototype_meshes = scatter
        .children()
        .map(|p| p.children().next().unwrap().mesh().unwrap().index())
        .collect::<Vec<_>>();
    assert_eq!(prototype_meshes.len(), 2);
    assert_eq!(prototype_meshes[0], prototype_meshes[1]);
    assert!(
        warnings
            .snapshot()
            .iter()
            .any(|w| w.requested["path"] == "/Sampled" && w.requested["field"] == "radius")
    );
    Ok(())
}

#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn display_fallback_inherits_and_tracks_unbound_subdivision_faces() -> Result<()> {
    let warnings = crate::warnings::Collector::quiet();
    let _scope = warnings.enter();
    let asset = fixture("display.usda", include_bytes!("display.usda"))?;
    let blob = asset.blob.as_deref().unwrap();
    let inherited = node(&asset, "/Tint/Inherited")
        .mesh()
        .unwrap()
        .primitives()
        .next()
        .unwrap()
        .material();
    assert_eq!(
        inherited.pbr_metallic_roughness().base_color_factor(),
        [0., 1., 0., 0.25]
    );
    assert_eq!(inherited.alpha_mode(), gltf::material::AlphaMode::Blend);
    let swatches = node(&asset, "/Tint/Swatches").mesh().unwrap();
    assert_eq!(swatches.primitives().len(), 2);
    for primitive in swatches.primitives() {
        let material = primitive.material();
        let reader = primitive.reader(|_| Some(blob));
        let positions = reader.read_positions().unwrap().collect::<Vec<_>>();
        let indices: Vec<_> = reader.read_indices().unwrap().into_u32().collect();
        if material.name() == Some("/Finish") {
            assert_eq!(indices.len(), 16 * 6);
            assert_eq!(
                material.pbr_metallic_roughness().base_color_factor(),
                [0., 0., 1., 1.]
            );
            assert!(reader.read_colors(0).is_none());
            assert!(positions.iter().all(|p| (2. ..=3.).contains(&p[0])));
        } else {
            assert_eq!(indices.len(), 2 * 16 * 6);
            assert_eq!(material.alpha_mode(), gltf::material::AlphaMode::Blend);
            let colors: Vec<_> = reader.read_colors(0).unwrap().into_rgba_f32().collect();
            assert_eq!(colors.len(), positions.len());
            for triangle in indices.chunks_exact(3) {
                let x = triangle.iter().map(|&i| positions[i as usize][0]).sum::<f32>() / 3.;
                let expected = if x < 1. { [0., 1., 0., 0.75] } else { [1., 1., 0., 0.5] };
                assert!(triangle.iter().all(|&i| colors[i as usize] == expected));
            }
        }
    }
    let mut positions = Vec::new();
    for (path, rgba) in [
        ("/RedInstance/Shared", [1., 0., 0., 1.]),
        ("/BlueInstance/Shared", [0., 0., 1., 1.]),
    ] {
        let mesh = node(&asset, path).mesh().unwrap();
        let primitive = mesh.primitives().next().unwrap();
        assert_eq!(
            primitive
                .material()
                .pbr_metallic_roughness()
                .base_color_factor(),
            rgba
        );
        positions.push(primitive.get(&gltf::Semantic::Positions).unwrap().index());
    }
    assert_eq!(
        positions[0], positions[1],
        "constant display can share geometry"
    );
    let notices = warnings.snapshot();
    for (field, interpolation) in [
        ("primvars:displayColor", "vertex"),
        ("primvars:displayOpacity", "faceVarying"),
    ] {
        assert!(
            notices
                .iter()
                .any(|w| w.requested["path"] == "/Tint/Varying"
                    && w.requested["field"] == field
                    && w.dropped.contains(interpolation))
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_texture_coordinates_resolve_per_use_with_a_shared_material() -> Result<()> {
    let warnings = crate::warnings::Collector::quiet();
    let _scope = warnings.enter();
    let asset = fixture("uv_coordinates.usda", include_bytes!("uv_coordinates.usda"))?;
    let first = |path| {
        node(&asset, path)
            .mesh()
            .unwrap()
            .primitives()
            .next()
            .unwrap()
    };
    let mapped = first("/Mapped");
    let unmapped = first("/Unmapped");
    assert!(mapped.get(&gltf::Semantic::TexCoords(0)).is_some());
    assert!(unmapped.get(&gltf::Semantic::TexCoords(0)).is_none());
    let slots = crate::import::identity::materials(&asset.document, false)?;
    assert_eq!(
        slots.resolve("/Finish")?,
        mapped.material().index().unwrap()
    );
    assert_eq!(
        crate::import::identity::source_slot(&unmapped.material()),
        mapped.material().index()
    );
    let root: vork_scene::Node = serde_json::from_value(json!({
        "type": "asset",
        "file": "uv_coordinates.usda",
        "materials": {"/Finish": "root_finish"},
        "nodes": {"/Unmapped": {"materials": {"/Finish": "local_finish"}}}
    }))?;
    let bindings = crate::import::bindings::MaterialSlots::new(&root.kind, Some(&asset.document))?;
    assert_eq!(bindings.source_slot(unmapped.material().index().unwrap()), mapped.material().index().unwrap());
    assert_eq!(
        bindings.select(unmapped.material().index()),
        Some("root_finish")
    );
    assert_eq!(
        bindings.on_node(
            node(&asset, "/Unmapped").index(),
            unmapped.material().index()
        ),
        Some("local_finish")
    );
    for (primitive, roughness) in [
        (
            mapped,
            Coordinates::St {
                fallback: [0.25, 0.125],
                transform: Affine2::IDENTITY.to_cols_array(),
            },
        ),
        (unmapped, Coordinates::ReaderFallback([0.25, 0.125])),
    ] {
        let inputs = texture_inputs(&primitive.material())?;
        assert_eq!(
            inputs.base_color.unwrap().coordinates,
            Coordinates::SchemaFallback
        );
        assert_eq!(
            inputs.normal_coordinates,
            Some(Coordinates::Authored([0.5, 0.75]))
        );
        assert_eq!(inputs.specular_roughness.unwrap().coordinates, roughness);
    }
    let notices = warnings.snapshot();
    assert_eq!(
        notices
            .iter()
            .filter(|w| w.requested["field"] == "primvars:st")
            .count(),
        1
    );
    assert!(
        notices
            .iter()
            .any(|w| w.requested["path"] == "/Unmapped" && w.requested["field"] == "primvars:st")
    );
    Ok(())
}

#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_reader_fallback_follows_interface_chains_and_handles_cycles() -> Result<()> {
    let source = include_str!("uv_coordinates.usda");
    for (tail, expected) in [
        ("float2 inputs:uvDefault = (0.75, 0.5)", [0.75, 0.5]),
        (
            "float2 inputs:uvDefault.connect = </Finish.inputs:uvFallback>",
            [0., 0.],
        ),
    ] {
        let source = source.replace(
            "float2 inputs:uvFallback = (0.25, 0.125)",
            &format!("float2 inputs:uvFallback.connect = </Finish.inputs:uvDefault>\n    {tail}"),
        );
        let asset = fixture("uv_coordinates.usda", source.as_bytes())?;
        let material = node(&asset, "/Unmapped")
            .mesh()
            .unwrap()
            .primitives()
            .next()
            .unwrap()
            .material();
        assert_eq!(
            texture_inputs(&material)?.specular_roughness.unwrap().coordinates,
            Coordinates::ReaderFallback(expected)
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_instance_proxies_inherit_indexed_st_from_each_instance_root() -> Result<()> {
    let asset = fixture("inherited_st.usda", include_bytes!("inherited_st.usda"))?;
    let blob = asset.blob.as_deref().unwrap();
    for (path, expected) in [
        ("/InstanceA/Quad", [0.625, 0.25]),
        ("/InstanceB/Quad", [0.125, 0.75]),
    ] {
        let primitive = node(&asset, path).mesh().unwrap().primitives().next().unwrap();
        let coords = primitive.reader(|_| Some(blob)).read_tex_coords(0).unwrap();
        let coords: Vec<_> = coords.into_f32().collect();
        assert!(!coords.is_empty());
        assert!(coords.iter().all(|&uv| uv == expected), "{path}");
        assert_eq!(
            texture_inputs(&primitive.material())?.specular_roughness.unwrap().coordinates,
            Coordinates::St {
                fallback: [0.25, 0.125],
                transform: Affine2::IDENTITY.to_cols_array(),
            }
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_transform2d_preserves_mesh_uvs_and_transforms_the_reader_fallback() -> Result<()> {
    let source = include_str!("uv_coordinates.usda")
        .replace("</Finish/ST.outputs:result>", "</Finish/Transform.outputs:result>")
        .replace(
            "texCoord2f[] primvars:st = [(0.625,0.625)]",
            "texCoord2f[] primvars:st = [(0.25,0.25), (0.75,0.75), (0.75,0.75), (0.25,0.25)]",
        )
        .replace("interpolation = \"constant\"", "interpolation = \"vertex\"");
    for (parameters, expected_uvs, expected_fallback) in [
        ("", [[0.25, 0.25], [0.75, 0.75]], [0.25, 0.125]),
        (
            "float2 inputs:scale = (0.5, 1)
 float inputs:rotation = 90
 float2 inputs:translation = (1, 0.25)",
            [[0.75, 0.375], [0.25, 0.625]],
            [0.875, 0.375],
        ),
    ] {
        let source = source.replace(
            "    def Shader \"ST\"",
            &format!(r#"
    def Shader "Transform"
    {{
        uniform token info:id = "UsdTransform2d"
        float2 inputs:in.connect = </Finish/ST.outputs:result>
        {parameters}
        float2 outputs:result
    }}
    def Shader "ST""#),
        );
        let asset = fixture("uv_coordinates.usda", source.as_bytes())?;
        let mesh = node(&asset, "/Mapped").mesh().unwrap();
        let primitive = mesh.primitives().next().unwrap();
        let Coordinates::St { transform, .. } = texture_inputs(&primitive.material())?
            .specular_roughness.unwrap().coordinates else {
            panic!("the transformed texture must use the mesh UVs");
        };
        let transform = Affine2::from_cols_array(&transform);
        let mut texels = std::collections::BTreeSet::new();
        let coords = primitive.reader(|_| asset.blob.as_deref()).read_tex_coords(0).unwrap();
        for [u, v] in coords.into_f32() {
            // The two fixture UVs sample different texels in swatches.png.
            let mapped = transform.transform_point2(Vec2::new(u, 1. - v));
            assert!(expected_uvs.iter().any(|&uv| mapped.abs_diff_eq(uv.into(), 1e-6)));
            texels.insert(((2. * mapped.x) as u32, (2. * mapped.y) as u32));
        }
        assert_eq!(texels.len(), 2);

        let mesh = node(&asset, "/Unmapped").mesh().unwrap();
        let material = mesh.primitives().next().unwrap().material();
        let Coordinates::ReaderFallback(fallback) = texture_inputs(&material)?
            .specular_roughness.unwrap().coordinates else {
            panic!("missing mesh UVs must use the transformed fallback");
        };
        assert!(Vec2::from(fallback).abs_diff_eq(expected_fallback.into(), 1e-6));
    }
    Ok(())
}

#[test]
#[ignore = "requires the installed OpenUSD reader"]
fn usd_scalar_constant_st_is_read_locally_and_inherited() -> Result<()> {
    let inherited = include_str!("inherited_st.usda");
    for (source, path, expected) in [
        (
            inherited.replace(
                r#"texCoord2f[] primvars:st = [(0.125, 0.25), (0.625, 0.75)] (
        interpolation = "constant"
    )
    int[] primvars:st:indices = [1]"#,
                "texCoord2f primvars:st = (0.75, 0.375)",
            ),
            "/InstanceA/Quad",
            [0.75, 0.625],
        ),
        (
            include_str!("uv_coordinates.usda").replace(
                "texCoord2f[] primvars:st = [(0.625,0.625)]",
                "texCoord2f primvars:st = (0.125, 0.75)",
            ),
            "/Mapped",
            [0.125, 0.25],
        ),
    ] {
        let asset = fixture("inherited_st.usda", source.as_bytes())?;
        let mesh = node(&asset, path).mesh().unwrap();
        let primitive = mesh.primitives().next().unwrap();
        let coords = primitive.reader(|_| asset.blob.as_deref()).read_tex_coords(0).unwrap();
        let coords: Vec<_> = coords.into_f32().collect();
        assert!(!coords.is_empty());
        assert!(coords.iter().all(|&uv| uv == expected), "{path}");
        assert!(matches!(
            texture_inputs(&primitive.material())?.specular_roughness.unwrap().coordinates,
            Coordinates::St { .. }
        ));
    }
    Ok(())
}
