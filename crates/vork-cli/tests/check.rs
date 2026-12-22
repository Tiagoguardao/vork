use serde_json::{Value, json};
use std::{io::Write, process::{Command, Output, Stdio}};

mod support;

fn check(scene: &Value) -> Output {
    check_with(scene, "std/path")
}
fn check_with(scene: &Value, profile: &str) -> Output {
    check_with_settings(scene, profile, &[])
}
fn check_with_settings(scene: &Value, profile: &str, settings: &[&str]) -> Output {
    let mut child = Command::new(support::binary())
        .args(["check", "-", "--profile", profile]).args(settings)
        // A check must not consult device selection or try this invalid ICD.
        .env("VORK_GPU", "not-a-device")
        .env("VK_ICD_FILENAMES", "/missing/check-must-not-open-vulkan.json")
        .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped())
        .spawn().unwrap();
    child.stdin.take().unwrap().write_all(scene.to_string().as_bytes()).unwrap();
    child.wait_with_output().unwrap()
}
fn starter() -> Value {
    serde_json::from_str(vork_scene::STARTER_SCENE).unwrap()
}

#[test]
fn check_refuses_divergent_height_fog_world() {
    let mut scene = json!({
        "version": 2, "render": {"resolution": [16, 16]},
        "nodes": [
            {"type": "light", "shape": "environment", "name": "sky",
             "medium": {"program": "std/height_fog", "inputs": {"emission": [0.5, 1, 0]}}},
            {"type": "camera"}
        ]
    });
    let output = check(&scene);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(3), "{stderr}");
    assert!(stderr.contains("unbounded medium emission has no proven finite integral"), "{stderr}");
    assert!(stderr.contains("sky") && stderr.contains("inputs.emission"), "{stderr}");

    // A uniform second layer bounds both emitting channels even though the
    // first layer still has a finite optical depth towards +Y.
    scene["nodes"][0]["medium"]["inputs"]["density2"] = json!(0.1);
    let output = check(&scene);
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
}

#[test]
fn check_names_the_sampled_raster_camera_range() {
    let mut scene = json!({
        "version": 2, "render": {"resolution": [16, 16]},
        "nodes": [
            {"name": "box", "type": "mesh", "geometry": {"std": "box"}},
            {"name": "eye", "type": "camera", "translation": [0, 0, 10],
             "material": {"program": "std/camera", "inputs": {"clip_start": 0.000001}}}
        ]
    });
    let output = check_with(&scene, "std/final");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(3), "{stderr}");
    assert!(stderr.contains("camera \"eye\"") && stderr.contains("clip_start"), "{stderr}");
    for profile in ["std/path", "std/previs"] {
        let output = check_with(&scene, profile);
        assert!(output.status.success(), "{profile}: {}", String::from_utf8_lossy(&output.stderr));
    }

    scene["nodes"][1]["material"]["inputs"]["clip_start"] = json!(0.00001);
    let output = check_with(&scene, "std/final");
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));

    scene["nodes"][1]["material"]["inputs"]["clip_start"] = json!(0.1);
    scene["nodes"][1]["translation"] = json!([30_000_000, 0, 10]);
    let output = check_with(&scene, "std/final");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(3), "{stderr}");
    assert!(stderr.contains("camera \"eye\"") && stderr.contains("translation"), "{stderr}");
}

#[test]
fn check_samples_final_range_when_the_camera_moves() {
    let mut scene = json!({
        "version": 2,
        "render": {"resolution": [16, 16], "duration": 1000000},
        "nodes": [
            {"name": "box", "type": "mesh", "geometry": {"std": "box"}},
            {"name": "rig", "type": "node", "children": [
                {"name": "eye", "type": "camera", "translation": [0, 0, 10]}
            ]}
        ],
        "animation": [{"tracks": [{
            "path": ["nodes", "box", "translation"], "keys": [[0, [0, 0, 0]], [1, [1, 0, 0]]]
        }]}]
    });
    let output = check_with(&scene, "std/final");
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));

    scene["render"]["duration"] = json!(2);
    scene["animation"][0]["tracks"][0]["path"][1] = json!("rig");
    scene["animation"][0]["tracks"][0]["keys"][1][1] = json!([30_000_000, 0, 0]);
    let output = check_with(&scene, "std/final");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(3), "{stderr}");
    assert!(stderr.contains("camera \"eye\"") && stderr.contains("translation"), "{stderr}");
}

#[test]
fn check_warns_once_for_open_solid_glass() {
    let corners = [[0, 1, 0], [1, 0, 0], [0, 0, 1], [-1, 0, 0], [0, 0, -1], [0, -1, 0]];
    let dome = [[0, 2, 1], [0, 3, 2], [0, 4, 3], [0, 1, 4]];
    let sphere = [dome, [[5, 1, 2], [5, 2, 3], [5, 3, 4], [5, 4, 1]]].concat();
    let inverted: Vec<_> = sphere.iter().map(|&[a, b, c]| [a, c, b]).collect();
    let split: Vec<_> = sphere.iter().flatten().map(|&i| corners[i]).collect();
    let uv: Vec<_> = sphere.iter().flat_map(|_| [[0, 0], [1, 0], [0, 1]]).collect();
    let mut mixed = split.clone();
    mixed.extend([[3, 0, 0], [4, 0, 0], [3, 1, 0]]);
    let scene = json!({
        "version": 2,
        "materials": {
            "key_glass": {"inputs": {"transmission_weight": 1, "geometry_thin_walled": false}},
            "sheet_glass": {"inputs": {"transmission_weight": 1, "geometry_thin_walled": true}},
            "opaque": {"inputs": {"base_color": [0.4, 0.4, 0.4]}}
        },
        "buffers": {
            "key_positions": {"type": "vec3", "data": [[0, 0, 0], [3, 0, 0]]}
        },
        "geometry": {
            "dome": {
                "attributes": {"POSITION": {"type": "vec3", "data": corners}},
                "indices": {"type": "u32", "data": dome.as_flattened()}
            },
            "sphere": {
                "attributes": {"POSITION": {"type": "vec3", "data": corners}},
                "indices": {"type": "u32", "data": sphere.as_flattened()}
            },
            "inside_out": {
                "attributes": {"POSITION": {"type": "vec3", "data": corners}},
                "indices": {"type": "u32", "data": inverted.as_flattened()}
            },
            "split_sphere": {"attributes": {
                "POSITION": {"type": "vec3", "data": split},
                "TEXCOORD_0": {"type": "vec2", "data": uv}
            }},
            "mixed": {
                "attributes": {"POSITION": {"type": "vec3", "data": mixed}},
                "material_ranges": [
                    {"start": 0, "count": split.len(), "material_index": 0},
                    {"start": split.len(), "count": 3, "material_index": 1}
                ]
            },
            "sheet": {"attributes": {
                "POSITION": {"type": "vec3", "data": [[0, 0, 0], [1, 0, 0], [0, 1, 0]]}
            }}
        },
        "nodes": [
            {"type": "camera", "translation": [0, 0, 8]},
            {"type": "mesh", "name": "key_top", "geometry": "dome", "materials": ["key_glass"],
                "instances": {"attributes": {"TRANSLATION": "key_positions"}}},
            {"type": "mesh", "name": "sphere", "geometry": "sphere", "materials": ["key_glass"]},
            {"type": "mesh", "name": "bad_glass", "geometry": "inside_out", "materials": ["key_glass"]},
            {"type": "mesh", "name": "split", "geometry": "split_sphere", "materials": ["key_glass"]},
            {"type": "mesh", "name": "disconnected_trim", "geometry": "mixed", "materials": ["key_glass", "opaque"]},
            {"type": "mesh", "name": "thin_sheet", "geometry": "sheet", "materials": ["sheet_glass"]},
            {"type": "mesh", "name": "std_sphere", "geometry": {"std": "sphere"}, "materials": ["key_glass"]},
            {"type": "mesh", "name": "std_box", "geometry": {"std": "box"}, "materials": ["key_glass"]}
        ]
    });
    for profile in ["std/path", "std/final", "std/previs"] {
        let output = check_with(&scene, profile);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{profile}: {stderr}");
        let glass: Vec<_> = stderr.lines().filter(|line| line.contains("on an open surface")).collect();
        assert_eq!(glass.len(), 1, "{profile}: {stderr}");
        assert!(glass[0].contains("object `key_top` uses solid glass material `key_glass`"), "{stderr}");
        assert!(glass[0].contains("4 open edges"), "{stderr}");
        assert!(dome.iter().any(|&[_, a, b]| {
            let a = corners[a].map(|x| x as f32);
            let b = corners[b].map(|x| x as f32);
            glass[0].contains(&format!("{a:?} to {b:?}")) || glass[0].contains(&format!("{b:?} to {a:?}"))
        }), "expected endpoints on the open rim: {stderr}");
        let inverted: Vec<_> = stderr.lines().filter(|line| line.contains("negative signed volume")).collect();
        assert_eq!(inverted.len(), 1, "{profile}: {stderr}");
        assert!(inverted[0].contains("object `bad_glass` uses solid glass material `key_glass`"), "{stderr}");
        assert!(glass[0].contains("Close the mesh, or set geometry_thin_walled: true"), "{stderr}");
    }
}

// #6809, the archived sapphire pane and both landing review meshes.
#[test]
fn glass_pane_winding_and_missing_triangle() {
    let mut scene = json!({"version":2, "materials":{"glass":{"inputs":{"transmission_weight":1}}},
        "nodes":[{"type":"camera"}, {"type":"mesh","name":"pane","materials":["glass"],
            "geometry":{"attributes": {"POSITION": {"type": "vec3", "data": [[-0.025, -0.0005, -0.025], [0.025, -0.0005, -0.025], [0.025, 0.0005, -0.025], [-0.025, 0.0005, -0.025], [-0.025, -0.0005, 0.025], [0.025, -0.0005, 0.025], [0.025, 0.0005, 0.025], [-0.025, 0.0005, 0.025]]}}, "indices": {"type": "u32", "data": [0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 2, 3, 7, 2, 7, 6, 1, 2, 6, 1, 6, 5, 3, 0, 4, 3, 4, 7]}}}]});
    let run = |scene: &Value| {
        let out = check(scene);
        let log = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(out.status.success(), "{log}");
        log
    };
    assert!(!run(&scene).contains("object `pane`"));
    let reverse_winding = |scene: &mut Value| {
        for tri in scene["nodes"][1]["geometry"]["indices"]["data"].as_array_mut().unwrap().chunks_exact_mut(3) {
            tri.swap(1, 2);
        }
    };
    reverse_winding(&mut scene);
    let log = run(&scene);
    assert!(log.contains("object `pane`") && log.contains("negative signed volume"), "{log}");
    scene["nodes"][1]["geometry"]["indices"]["data"].as_array_mut().unwrap().truncate(33);
    let log = run(&scene);
    assert!(log.contains("3 open edges") && log.matches("] to [").count() == 3, "{log}");
}

#[test]
fn glass_cavity_at_ray_edge_and_reversed_first_face() {
    let mesh = |name: &str, points: &[[i32; 3]]| json!({
        "name": name, "type":"mesh", "materials":["glass"],
        "geometry":{"attributes":{"POSITION":{"type":"vec3","data":points}}}
    });
    let cube = [[0, 0, 39], [1, -1, 39], [1, 0, 38], [0, 0, 39], [1, 0, 40], [1, -1, 39], [0, 0, 39], [1, 0, 38], [1, 1, 39], [0, 0, 39], [1, 1, 39], [1, 0, 40], [2, 0, 39], [1, 0, 38], [1, -1, 39], [2, 0, 39], [1, -1, 39], [1, 0, 40], [2, 0, 39], [1, 1, 39], [1, 0, 38], [2, 0, 39], [1, 0, 40], [1, 1, 39], [-50, -50, 50], [-50, 50, 50], [-50, 50, -50], [-50, -50, 50], [-50, 50, -50], [-50, -50, -50], [50, -50, -50], [50, 50, -50], [50, 50, 50], [50, -50, -50], [50, 50, 50], [50, -50, 50], [50, -50, -50], [50, -50, 50], [-50, -50, 50], [50, -50, -50], [-50, -50, 50], [-50, -50, -50], [-50, 50, -50], [-50, 50, 50], [50, 50, 50], [-50, 50, -50], [50, 50, 50], [50, 50, -50], [-50, 50, -50], [50, 50, -50], [50, -50, -50], [-50, 50, -50], [50, -50, -50], [-50, -50, -50], [-50, -50, 50], [50, -50, 50], [50, 50, 50], [-50, -50, 50], [50, 50, 50], [-50, 50, 50]];
    let mixed = [[-4, 0, 0], [0, 0, -4], [0, -4, 0], [-4, 0, 0], [0, -4, 0], [0, 0, 4], [-4, 0, 0], [0, 4, 0], [0, 0, -4], [-4, 0, 0], [0, 0, 4], [0, 4, 0], [4, 0, 0], [0, -4, 0], [0, 0, -4], [4, 0, 0], [0, 0, 4], [0, -4, 0], [4, 0, 0], [0, 0, -4], [0, 4, 0], [4, 0, 0], [0, 4, 0], [0, 0, 4], [-2, 0, 0], [0, 0, -2], [0, -2, 0], [-2, 0, 0], [0, 0, 2], [0, -2, 0], [-2, 0, 0], [0, 0, -2], [0, 2, 0], [-2, 0, 0], [0, 2, 0], [0, 0, 2], [2, 0, 0], [0, 0, -2], [0, -2, 0], [2, 0, 0], [0, -2, 0], [0, 0, 2], [2, 0, 0], [0, 2, 0], [0, 0, -2], [2, 0, 0], [0, 0, 2], [0, 2, 0]];
    let scene = json!({"version":2, "materials":{"glass":{"inputs":{"transmission_weight":1}}},
        "nodes":[{"type":"camera"},mesh("hollow_cube",&cube),mesh("mixed_faces",&mixed)]});
    let out = check(&scene);
    let log = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{log}");
    assert!(!log.contains("hollow_cube"), "{log}");
    assert!(log.contains("mixed_faces") && log.contains("incident triangles"), "{log}");
    assert!(!log.contains("negative signed volume"), "{log}");
}

#[test]
fn glass_diagnostics_follow_connected_shells_across_material_ranges() {
    let tetra = [[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]];
    let corners = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
    let shell = |scale: f32, offset: f32, inward: bool| -> Vec<[f32; 3]> {
        tetra.into_iter().flat_map(|[a,b,c]| if inward { [a,c,b] } else { [a,b,c] })
            .map(|i| corners[i].map(|x| x * scale + offset)).collect()
    };
    let mesh = |name: &str, a: Vec<[f32; 3]>, b: Vec<[f32; 3]>, mats: [&str; 2]| json!({
        "name": name, "type": "mesh", "materials": mats,
        "geometry": {"attributes": {"POSITION": {"type": "vec3", "data": ([&a[..], &b[..]].concat())}},
            "material_ranges": [{"start": 0, "count": a.len(), "material_index": 0},
                                {"start": a.len(), "count": b.len(), "material_index": 1}]}
    });
    let mut overlapping_cavities = shell(4., 1., true);
    overlapping_cavities.extend(shell(4., 2., true));
    let mut vessel = shell(20., 0., false);
    vessel.extend(shell(8., 1., true));
    let scene = json!({"version": 2,
        "programs": {"offset":{"source":"import vork; struct Inputs {}; float3 displace(DisplacementContext c, Inputs i) {return c.NORMAL*.1;} Closure surface(ShadingContext c, Inputs i) {return unlit(float3(1.));}"}},
        "materials": {"glass": {"inputs": {"transmission_weight": 1}}, "opaque": {}, "trim": {"program":"offset"}},
        "nodes": [{"type":"camera"},
            mesh("displaced_face", shell(1.,0.,true)[..9].to_vec(), shell(1.,0.,true)[9..].to_vec(), ["glass","trim"]),
            mesh("displaced_trim", shell(1.,0.,true), shell(1.,5.,false), ["glass","trim"]),
            mesh("separate", shell(10.,0.,false), shell(1.,20.,true), ["glass","glass"]),
            mesh("overlap", shell(30.,0.,false), overlapping_cavities, ["glass","glass"]),
            mesh("mixed_certainty", shell(10.,0.,false), [shell(8.,1.,true), shell(1.,20.,true)].concat(), ["glass","glass"]),
            mesh("protruding", shell(10.,0.,false), shell(8.,1.,true), ["glass","glass"]),
            mesh("opaque_vessel", shell(10.,0.,false), shell(1.,1.,true), ["opaque","glass"]),
            mesh("opaque_error", shell(10.,0.,true), shell(1.,20.,false), ["opaque","glass"]),
            mesh("cavity", shell(10.,0.,false), shell(1.,1.,true), ["glass","glass"]),
            mesh("two_inward", shell(1.,0.,true), shell(1.,2.,true), ["glass","glass"]),
            mesh("double_outer", [shell(20.,0.,false), shell(8.,1.,false)].concat(), shell(1.,2.,true), ["glass","glass"]),
            mesh("piece_in_cavity", vessel, shell(1.,2.,true), ["glass","glass"]),
            mesh("same_material", shell(1.,0.,false)[..3].to_vec(), shell(1.,20.,false)[..3].to_vec(), ["glass","glass"]),
            mesh("two_open", shell(1.,0.,false)[..3].to_vec(), shell(1.,20.,false)[..3].to_vec(), ["opaque","glass"])]
    });
    let output = check(&scene);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    let inward: Vec<_> = stderr.lines().filter(|line| line.contains("negative signed volume")).collect();
    assert!(inward.iter().any(|line| line.contains("object `displaced_face`") && line.contains("could not determine")), "{stderr}");
    let mixed: Vec<_> = inward.iter().filter(|line| line.contains("object `mixed_certainty`")).collect();
    assert!(mixed.iter().any(|line| line.contains("[1.0, 1.0, 1.0]") && line.contains("could not determine")), "{stderr}");
    assert!(mixed.iter().any(|line| line.contains("[20.0, 20.0, 20.0]") && !line.contains("could not determine")), "{stderr}");
    assert!(!inward.iter().any(|line| line.contains("object `cavity`") || line.contains("object `opaque_error`")), "{stderr}");
    assert!(inward.iter().any(|line| line.contains("object `displaced_trim`")), "{stderr}");
    assert!(inward.iter().any(|line| line.contains("object `two_inward`") && line.contains("2 inward-wound shells")), "{stderr}");
    assert!(inward.iter().any(|line| line.contains("object `double_outer`")), "{stderr}");
    assert!(inward.iter().any(|line| line.contains("object `overlap`")), "{stderr}");
    assert!(inward.iter().any(|line| line.contains("object `protruding`")), "{stderr}");
    assert!(inward.iter().any(|line| line.contains("object `opaque_vessel`")), "{stderr}");
    assert!(inward.iter().any(|line| line.contains("object `separate`")), "{stderr}");
    assert!(inward.iter().any(|line| line.contains("object `piece_in_cavity`") && line.contains("[2.0, 2.0, 2.0]")), "{stderr}");
    let open = stderr.lines().find(|line| line.contains("object `two_open`")).unwrap();
    assert!(stderr.lines().any(|line| line.contains("object `same_material`") && line.contains("6 open edges")), "{stderr}");
    assert!(open.contains("object `two_open`") && open.contains("3 open edges") && open.contains("[20."), "{stderr}");
}

#[test]
fn glass_touching_indexed_shells_keep_their_winding_beside_an_open_part() {
    let mut scene = json!({"version":2, "materials":{"glass":{"inputs":{"transmission_weight":1}}},
        "nodes":[{"type":"camera"}, {"type":"mesh", "name":"parts", "materials":["glass"],
        "geometry":{"attributes":{
            "POSITION":{"type":"vec3","data":[[0,0,0],[1,0,0],[0,1,0],[0,0,1],
                [0,0,0],[1,0,0],[0,-1,0],[0,0,-1],[3,0,0],[4,0,0],[3,1,0]]},
            "NORMAL":{"type":"vec3","data": (vec![[0,1,0]; 11])},
            "TEXCOORD_0":{"type":"vec2","data":[[0,0],[0,0],[0,0],[0,0],
                [1,0],[1,0],[1,0],[1,0],[0,0],[0,0],[0,0]]}},
            "indices":{"type":"u32","data":[0,2,1,0,1,3,1,2,3,2,0,3,
                4,5,6,4,7,5,5,7,6,6,7,4,8,9,10]}}}]});
    let output = check(&scene);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success() && stderr.contains("negative signed volume") && stderr.contains("3 open edges"), "{stderr}");

    // Independent attribute charts erase the index evidence at the shared edge.
    // Report that the four-face junction makes the shell orientation ambiguous.
    let mesh = &mut scene["nodes"][1]["geometry"];
    let positions = mesh["attributes"]["POSITION"]["data"].clone();
    let corners = mesh["indices"]["data"].as_array().unwrap()[..24].iter()
        .map(|i| positions[i.as_u64().unwrap() as usize].clone()).collect::<Vec<_>>();
    *mesh = json!({"attributes":{"POSITION":{"type":"vec3","data":corners},
        "TEXCOORD_0":{"type":"vec2","data": (0..24).map(|i| [i,0]).collect::<Vec<_>>()}}});
    let output = check(&scene);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success() && stderr.contains("4 incident triangles") && stderr.contains("winding cannot be verified"), "{stderr}");
}

#[test]
fn glass_winding_uses_authored_positions_with_inactive_morphs_and_mirrored_placements() {
    let dir = tempfile::tempdir().unwrap();
    let nodes = json!([{"name":"ordinary","mesh":0},{"name":"mirrored","mesh":0,"scale":[-1,1,1],"translation":[30,0,0]}]);
    let gltf = json!({
        "asset":{"version":"2.0"}, "scene":0, "scenes":[{"nodes":[0,1]}], "nodes":nodes,
        "meshes":[{"weights":[0], "primitives":[{"attributes":{"POSITION":0},"targets":[{"POSITION":1}],"material":0}]}],
        "buffers":[{"uri":"shape.bin","byteLength":288}],
        "bufferViews":[{"buffer":0,"byteLength":144},{"buffer":0,"byteOffset":144,"byteLength":144}],
        "accessors":[{"bufferView":0,"componentType":5126,"count":12,"type":"VEC3","min":[0,0,0],"max":[1,1,1]},
                     {"bufferView":1,"componentType":5126,"count":12,"type":"VEC3","min":[0,0,0],"max":[0,0,0]}],
        "extensionsUsed":["KHR_materials_transmission","KHR_materials_volume"],
        "materials":[{"name":"window","extensions":{"KHR_materials_transmission":{"transmissionFactor":1},
            "KHR_materials_volume":{"thicknessFactor":1}}}]
    });
    std::fs::write(dir.path().join("shape.gltf"), gltf.to_string()).unwrap();
    let scene = json!({"version":2, "nodes":[{"type":"camera"},{"type":"asset","name":"glass_parts","file":"shape.gltf"}]});
    let file = dir.path().join("scene.json");
    std::fs::write(&file, scene.to_string()).unwrap();
    let vertices = [[0f32,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]];
    for inward in [false,true] {
        let mut bytes = Vec::new();
        for [a,b,c] in [[0,2,1],[0,1,3],[1,2,3],[2,0,3]] {
            for i in if inward { [a,c,b] } else { [a,b,c] } {
                bytes.extend(vertices[i].into_iter().flat_map(f32::to_le_bytes));
            }
        }
        bytes.resize(288,0);
        std::fs::write(dir.path().join("shape.bin"), bytes).unwrap();
        let result = Command::new(support::binary()).arg("check").arg(&file).args(["--profile","std/path"]).output().unwrap();
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(result.status.success(), "{stderr}");
        let inverted: Vec<_> = stderr.lines().filter(|l| l.contains("negative signed volume")).collect();
        assert_eq!(inverted.len(), if inward { 2 } else { 0 }, "{stderr}");
        assert!(inverted.iter().all(|l| l.contains("[0.0, 0.0, 0.0]")), "{stderr}");
    }
}

#[test]
fn check_uses_imported_wall_type_for_open_glass() {
    let dir = tempfile::tempdir().unwrap();
    let positions = [0_f32, 0., 0., 1., 0., 0., 0., 1., 0.];
    let bytes: Vec<_> = positions.into_iter().chain([0., 1., 0.,0.,0., 1.,0.,0.]).flat_map(f32::to_le_bytes).collect();
    std::fs::write(dir.path().join("triangle.bin"), bytes).unwrap();
    let mut nodes = vec![json!({"type":"camera", "translation":[0,0,3]})];
    for (wall, thickness) in [("solid", 1), ("thin", 0)] {
        let gltf = json!({
            "asset":{"version":"2.0"}, "scene":0, "scenes":[{"nodes":[0,1,2]}],
            "nodes":[{"mesh":0,"name":"left"},{"mesh":0,"name":"right","translation":[3,0,0]},{"name":"moving_sibling"}],
            "meshes":[{"primitives":[{"attributes":{"POSITION":0},"material":0}]}],
            "buffers":[{"uri":"triangle.bin","byteLength":68}],
            "bufferViews":[{"buffer":0,"byteLength":36},{"buffer":0,"byteOffset":36,"byteLength":8},{"buffer":0,"byteOffset":44,"byteLength":24}],
            "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]},
                {"bufferView":1,"componentType":5126,"count":2,"type":"SCALAR","min":[0],"max":[1]},
                {"bufferView":2,"componentType":5126,"count":2,"type":"VEC3"}],
            "animations":[{"channels":[{"sampler":0,"target":{"node":2,"path":"translation"}}],"samplers":[{"input":1,"output":2}]}],
            "extensionsUsed":["KHR_materials_transmission","KHR_materials_volume"],
            "materials":[{"name":"GLTF Glass","extensions":{
                "KHR_materials_transmission":{"transmissionFactor":1},
                "KHR_materials_volume":{"thicknessFactor":thickness}
            }}]
        });
        let fbx = format!(r#"; FBX 7.4.0 project file
FBXHeaderExtension: {{ FBXHeaderVersion: 1003
 FBXVersion: 7400
}}
Objects: {{
 Model: 1,"Model::Triangle","Mesh" {{ }}
 Geometry: 2,"Geometry::Triangle","Mesh" {{
  Vertices: *9 {{ a: 0,0,0,100,0,0,0,100,0 }}
  PolygonVertexIndex: *3 {{ a: 0,1,-3 }}
 }}
 Material: 3,"Material::FBX Glass","" {{
  Version: 102
  ShadingModel: "unknown"
  Properties70: {{
   P: "3dsMax|ClassIDa","int","","",{class_id_a}
   P: "3dsMax|ClassIDb","int","","",{class_id_b}
   P: "3dsMax|Parameters|transmission_weight","double","","",1
   P: "3dsMax|Parameters|geometry_thin_walled","bool","","",{thin}
  }}
 }}
}}
Connections: {{
 C: "OO",1,0
 C: "OO",2,1
 C: "OO",3,1
}}
"#, class_id_a = 0xf1551e33_u32 as i32, class_id_b = 0x37fb1337_u32, thin = 1 - thickness);
        for (format, source) in [("fbx", fbx), ("gltf", gltf.to_string())] {
            let file = format!("{wall}.{format}");
            std::fs::write(dir.path().join(&file), source).unwrap();
            nodes.push(json!({"type":"asset", "name":format!("{format}_{wall}"), "file":file}));
        }
    }
    let scene = dir.path().join("scene.json");
    std::fs::write(&scene, json!({"version":2, "nodes":nodes, "animation":[{"clip":{"target":"gltf_solid"}}]}).to_string()).unwrap();
    for profile in ["std/path", "std/final", "std/previs"] {
        let result = Command::new(support::binary()).arg("check").arg(&scene)
            .args(["--profile", profile]).output().unwrap();
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(result.status.success(), "{profile}: {stderr}");
        let warnings: Vec<_> = stderr.lines().filter(|line| line.contains("on an open surface")).collect();
        assert_eq!(warnings.len(), 3, "{profile}: {stderr}");
        for child in ["left[0]", "right[1]"] {
            assert!(warnings.iter().any(|line| line.contains("gltf_solid") && line.contains(child)), "{profile}: {stderr}");
        }
        for (object, material) in [("fbx_solid", "/Materials/FBX Glass"), ("gltf_solid", "GLTF Glass")] {
            let warning = format!("object `{object}` uses solid glass material `{material}`");
            assert!(warnings.iter().any(|line| line.contains(&warning)), "{profile}: {stderr}");
        }
    }
}

#[test]
fn cycles_matched_profile_passes_production_check() {
    let directory = tempfile::tempdir().unwrap();
    let profile = directory.path().join("diffuse.profile.json");
    std::fs::write(
        &profile,
        serde_json::to_vec_pretty(&json!({
            "version": 5,
            "base": "std/path",
            "sampling": {"samples": 256, "noise_target": null},
            "reconstruct": "none",
            "secondary": {
                "bounces": 16,
                "indirect_clamp": 0,
                "diffuse": {"bounces": 16},
                "glossy": {"bounces": 16},
                "transmission": {"bounces": 16},
            }
        }))
        .unwrap(),
    )
    .unwrap();
    let scene = json!({
        "version": 2,
        "composition": {"space": "3d", "view": {"program": "std/agx"}},
        "render": {"resolution": [128, 128], "fps": 24, "duration": 1, "background": "environment"},
        "materials": {
            "subject": {"inputs": {"base_color": [0.55, 0.15, 0.055], "specular_weight": 0, "specular_roughness": 0.35}},
            "floor": {"inputs": {"base_color": [0.35, 0.35, 0.35], "specular_weight": 0, "specular_roughness": 0.5}}
        },
        "nodes": [
            {"type": "camera", "name": "camera", "translation": [0, 1.5, 5], "target": [0, 1, 0],
             "material": {"program": "std/camera", "inputs": {"lens": 50, "sensor_width": 36, "sensor_height": 36}}},
            {"type": "mesh", "name": "subject", "geometry": {"std": "sphere"}, "materials": ["subject"], "translation": [0, 1, 0]},
            {"type": "mesh", "name": "floor", "geometry": {"std": "box"}, "materials": ["floor"], "translation": [0, -0.1, 0], "scale": [12, 0.2, 12]},
            {"type": "light", "name": "world", "shape": "environment", "color": [0.02, 0.02, 0.02]},
            {"type": "light", "name": "key", "shape": "rectangle", "energy": 500, "size": 2, "size_y": 2, "translation": [-3, 4, 3], "target": [0, 1, 0]}
        ]
    });
    let result = check_with(&scene, profile.to_str().unwrap());
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
}

fn build_scene(builder: [&str; 2], request: Value) -> Value {
    let dir = tempfile::tempdir().unwrap();
    let output = Command::new(support::binary())
        .current_dir(dir.path())
        .args(builder)
        .arg(request.to_string())
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{builder:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

fn assert_scene_loads(scene: &Value) {
    let output = check(scene);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn rigid_builder_output_loads() {
    let mut scene = starter();
    scene["geometry"]["piece"] = json!({"attributes": {
        "POSITION": {"type": "vec3", "data": [[0, 0, 0], [1, 0, 0], [0, 1, 0]]}
    }});
    let response = build_scene(["sim", "rigid"], json!({
        "scene": scene,
        "options": {"name": "load", "body": [
            {"geometry": "piece", "shape": {"type": "box", "size": [1, 1, 1]}},
            {"geometry": "piece", "shape": {"type": "sphere", "radius": 0.5}}
        ]}
    }));
    let scene = &response["scene"];
    assert_scene_loads(scene);

    let pieces = scene["nodes"].as_array().unwrap().iter()
        .find(|node| node["name"] == "load_pieces_0").unwrap();
    let ids = pieces["instances"]["ids"].as_str().unwrap();
    assert_eq!(scene["buffers"][ids], json!({"type": "u32", "data": [0, 1]}));
}

#[test]
fn rigid_builder_names_the_scene_field_for_non_object_values() {
    let work = tempfile::tempdir().unwrap();
    let request_file = work.path().join("request.json");
    for scene in [json!("scene.json"), json!([])] {
        let request = json!({"scene":scene,"options":{"name":"load"}});
        std::fs::write(&request_file, request.to_string()).unwrap();
        let output = Command::new(support::binary())
            .args(["sim", "rigid"]).arg(&request_file).output().unwrap();
        assert!(!output.status.success());
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains("request.scene must be a JSON object"), "{stderr}");
        assert!(stderr.contains("pass the request file as the command argument"), "{stderr}");
    }
}

#[test]
fn smoke_builder_output_loads() {
    let response = build_scene(["sim", "smoke"], json!({
        "scene": starter(),
        "options": {"name": "gas"}
    }));
    assert_scene_loads(&response["scene"]);
}

#[test]
fn smoke_take_binding_names_the_playback_scene_edit() {
    for name in ["gas", "steam"] {
        let response = build_scene(["sim", "smoke"], json!({
            "scene": starter(),
            "options": {"name": name}
        }));
        let mut scene = response["scene"].clone();
        let output = format!("{name}_volume");
        let geometry = &mut scene["geometry"][&output];
        geometry["take"] = json!("smoke.vtake");
        geometry["generation"] = json!("93891c604c590febf84a24d671d8c9b4");
        geometry["output"] = json!(output);
        let result = check(&scene);
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(!result.status.success());
        assert!(stderr.contains(&format!("geometry {output}.take binds playback")), "{stderr}");
        assert!(stderr.contains("remove simulation") && stderr.contains(&format!("remove geometry {output}.tile_grid"))
            && stderr.contains("vork help take"), "{stderr}");
    }
}

fn decode_windows_1252(bytes: &[u8]) -> String {
    const EXTENDED: [char; 32] = [
        '€', '\u{81}', '‚', 'ƒ', '„', '…', '†', '‡', 'ˆ', '‰', 'Š', '‹', 'Œ', '\u{8d}', 'Ž', '\u{8f}',
        '\u{90}', '‘', '’', '“', '”', '•', '–', '—', '˜', '™', 'š', '›', 'œ', '\u{9d}', 'ž', 'Ÿ',
    ];
    bytes.iter().map(|&byte| match byte {
        0x80..=0x9f => EXTENDED[usize::from(byte - 0x80)],
        _ => char::from(byte),
    }).collect()
}

/// A tool reading the reply in Windows-1252 can extract and rewrite the scene
/// as escaped JSON without corrupting Unicode or breaking solver admission.
#[test]
fn recorded_builder_replies_check_after_a_windows_round_trip() {
    let mut smoke = starter();
    smoke["nodes"].as_array_mut().unwrap().push(json!(
        {"type": "mesh", "name": "slab", "geometry": {"std": "box", "size": [2, 0.2, 2]}, "translation": [0, -0.05, 0]}));
    smoke["programs"]["push"] = json!({"source": "import sim; public struct Inputs { public float strength = 1.; }; \
        public float3 force(Cell c, Inputs i) { return float3(0., i.strength, 0.); }"});
    let mut rigid = starter();
    rigid["geometry"]["crate"] = json!({"std": "box", "size": [0.3, 0.3, 0.3]});
    rigid["geometry"]["ball"] = json!({"std": "sphere", "radius": 0.2});
    rigid["nodes"].as_array_mut().unwrap().push(json!({"type": "mesh", "name": "ground", "geometry": {"std": "grid"}}));
    rigid["programs"]["wind"] = json!({"source": "import sim; public struct Inputs { public float k = 1.; }; \
        public float3 force(Point p, Inputs i) { return float3(i.k, 0., 0.); }"});
    let crate_body = json!({"geometry": "crate", "shape": {"type": "box", "size": [0.3, 0.3, 0.3]}, "translation": [0, 1, 0]});
    let cases = [
        ("smoke", starter(), json!({"name": "gas"})),
        ("smoke", smoke, json!({"name": "fire",
            "domain": {"center": [0, 0.6, 0], "size": [0.8, 1.2, 0.8], "voxel_size": 0.05},
            "boundary": "open", "expansion": 0.2,
            "sources": [
                {"shape": "sphere", "center": [0, 0.2, 0], "radius": 0.15, "field": "density", "operation": "add", "value": 1.2},
                {"shape": "sphere", "center": [0, 0.2, 0], "radius": 0.15, "field": "temperature", "operation": "add", "value": 600},
                {"shape": "sphere", "center": [0, 0.2, 0], "radius": 0.15, "field": "fuel", "operation": "add", "value": 1}
            ],
            "force": {"program": "push"}, "look": {"emission": [2, 1, 0.5], "extinction": 3}, "cooling_rate": 2, "collider": ["slab"]})),
        ("rigid", rigid.clone(), json!({"name": "load", "body": [crate_body]})),
        ("rigid", rigid, json!({"name": "load", "gravity": [0, -5, 0], "sleep": false, "dt": (1.0 / 120.0), "seed": 7,
            "force": {"program": "wind", "inputs": {"k": 0.5}},
            "body": [{"geometry": "crate", "shape": {"type": "box", "size": [0.3, 0.3, 0.3]}, "translation": [0, 1, 0],
                      "mass": 2, "friction": 0.3, "bounciness": 0.4, "velocity": [0.5, 0, 0]},
                     {"geometry": "ball", "shape": {"type": "sphere", "radius": 0.2}, "translation": [0.5, 1.5, 0],
                      "angular_velocity": [0, 1, 0]}],
            "collider": [{"node": "ground", "shape": {"type": "triangle_mesh"}, "friction": 0.8}]})),
    ];
    // sim/soft reads a USD body, which needs `vork setup --usd`; its passes are
    // bundled programs named in the scene, not copied library text.
    for (builder, mut scene, options) in cases {
        let camera_name = if builder == "smoke" { "café" } else { "cámara 📷" };
        let camera = scene["nodes"].as_array_mut().unwrap().iter_mut()
            .find(|node| node["type"] == "camera").unwrap();
        camera["name"] = json!(camera_name);
        for to_file in [false, true] {
            let case = format!("sim {builder} {options} {}", if to_file { "--output" } else { "stdout" });
            let dir = tempfile::tempdir().unwrap();
            std::fs::write(dir.path().join("request.json"), json!({"scene": scene, "options": options}).to_string()).unwrap();
            let mut command = Command::new(support::binary());
            command.current_dir(dir.path()).args(["sim", builder, "request.json"])
                .env("VORK_EXPERIMENTAL", "1");
            if to_file { command.args(["--output", "reply.json"]); }
            let output = command.output().unwrap();
            assert!(output.status.success(), "{case}: {}", String::from_utf8_lossy(&output.stderr));
            let reply = if to_file { std::fs::read(dir.path().join("reply.json")).unwrap() } else { output.stdout };
            let text = decode_windows_1252(&reply);
            let scene = serde_json::from_str::<Value>(&text).unwrap()["scene"].take();
            let has_camera = |scene: &Value| scene["nodes"].as_array().unwrap().iter()
                .any(|node| node["type"] == "camera" && node["name"] == camera_name);
            assert!(has_camera(&scene), "{case}: Windows-1252 read lost {camera_name}");
            assert!(reply.is_ascii(), "{case}: expected an ASCII-escaped reply");

            // JSON escaping makes the extracted scene writable in Windows-1252.
            // A literal UTF-8 write takes a different byte path and would garble the name.
            let written = serde_json::value_to_vec(&scene).unwrap();
            let literal = scene.to_string();
            assert!(written.is_ascii(), "{case}: rewritten scene cannot be written as ASCII");
            assert!(written != literal.as_bytes(), "{case}: rewritten scene kept the UTF-8 bytes");
            let misread = decode_windows_1252(literal.as_bytes());
            assert!(misread.as_bytes() != literal.as_bytes(), "{case}: code-page control kept the UTF-8 bytes");
            assert!(!has_camera(&serde_json::from_str(&misread).unwrap()), "{case}: code-page control preserved the name");

            let path = dir.path().join("windows.json");
            std::fs::write(&path, written).unwrap();
            let output = Command::new(support::binary()).current_dir(dir.path()).arg("check").arg(&path)
                .env("VORK_GPU", "not-a-device")
                .env("VK_ICD_FILENAMES", "/missing/check-must-not-open-vulkan.json")
                .env("VORK_EXPERIMENTAL", "1")
                .output().unwrap();
            assert!(output.status.success(), "{case}: {}", String::from_utf8_lossy(&output.stderr));
        }
    }
}

// Compiler diagnostics are not user output. A scene force program is compiled
// inside vork's own smoke adapter, whose arithmetic must not make Slang warn.
#[test]
fn smoke_force_program_checks_without_compiler_warnings() {
    let mut scene = starter();
    scene["programs"]["push"] = json!({"source": "import sim; public struct Inputs { public float strength = 1.; }; \
        public float3 force(Cell c, Inputs i) { return float3(0., i.strength, 0.); }"});
    let response = build_scene(["sim", "smoke"], json!({
        "scene": scene,
        "options": {"name": "gas", "force": {"program": "push"}}
    }));
    let output = check(&response["scene"]);
    let text = format!("{}{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
    assert!(output.status.success(), "{text}");
    assert!(support::compiler_warnings(&text).is_empty(), "{text}");
}

#[test]
fn open_stock_fire_requires_opt_in_to_build_and_replay() {
    let dir = tempfile::tempdir().unwrap();
    let run = |switch: Option<&str>, args: &[&str]| {
        let mut command = Command::new(support::binary());
        command.current_dir(dir.path()).args(args).env_remove("VORK_EXPERIMENTAL");
        if let Some(value) = switch {
            command.env("VORK_EXPERIMENTAL", value);
        }
        command.output().unwrap()
    };
    let message = "Leave boundary at its default (closed floor) or close y_min, or add a floor collider.";
    let refused = |output: Output| {
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(!output.status.success(), "{stderr}");
        assert!(stderr.contains("stock fire with an open floor boundary") && stderr.contains(message)
            && stderr.contains("VORK_EXPERIMENTAL=1"), "{stderr}");
    };
    let fire_sources = json!([
        {"shape": "sphere", "center": [0, 0.2, 0], "radius": 0.15, "field": "density", "operation": "add", "value": 0.9},
        {"shape": "sphere", "center": [0, 0.2, 0], "radius": 0.15, "field": "temperature", "operation": "add", "value": 2880},
        {"shape": "sphere", "center": [0, 0.2, 0], "radius": 0.15, "field": "fuel", "operation": "add", "value": 1}
    ]);
    let mut request = json!({"scene": starter(), "options": {"name":"fire", "boundary":"open", "sources": fire_sources}});
    let write_request = |request: &Value| {
        std::fs::write(dir.path().join("request.json"), request.to_string()).unwrap();
    };
    let sim = ["sim", "smoke", "request.json"];
    let check = ["check", "scene.json"];
    write_request(&request);
    refused(run(None, &sim));
    refused(run(Some("0"), &sim));
    let built = run(Some("1"), &sim);
    assert!(built.status.success(), "{}", String::from_utf8_lossy(&built.stderr));
    let reply: Value = serde_json::from_slice(&built.stdout).unwrap();
    std::fs::write(dir.path().join("scene.json"), reply["scene"].to_string()).unwrap();
    refused(run(None, &check));
    refused(run(None, &["render", "scene.json", "--out", "frame.png"]));
    assert!(!dir.path().join("frame.png").exists());
    let checked = run(Some("1"), &check);
    assert!(checked.status.success(), "{}", String::from_utf8_lossy(&checked.stderr));

    request["options"]["sources"] = json!([
        {"shape": "sphere", "center": [0, 0.2, 0], "radius": 0.15, "field": "density", "operation": "add", "value": 1},
        {"shape": "sphere", "center": [0, 0.2, 0], "radius": 0.15, "field": "temperature", "operation": "add", "value": 200}
    ]);
    write_request(&request);
    let smoke = run(None, &sim);
    assert!(smoke.status.success(), "{}", String::from_utf8_lossy(&smoke.stderr));
    request["options"]["sources"] = fire_sources;
    request["options"].as_object_mut().unwrap().remove("boundary");
    write_request(&request);
    let fire = run(None, &sim);
    assert!(fire.status.success(), "{}", String::from_utf8_lossy(&fire.stderr));
}

#[test]
fn geo_scatter_builder_output_loads() {
    let mut scene = starter();
    scene["geometry"]["surface"] = json!({"attributes": {
        "POSITION": {"type": "vec3", "data": [[0, 0, 0], [0, 0, 2], [2, 0, 0]]}
    }});
    scene["buffers"]["weights"] = json!({"type": "f32", "data": [0.5, 1, 1]});
    let fragment = build_scene(["geo", "scatter"], json!({
        "scene": scene, "name": "scatter", "geometry": "surface", "instance": "surface",
        "density": 8, "seed": 1, "density_mask": "weights"
    }));
    scene["nodes"].as_array_mut().unwrap()
        .extend(fragment["nodes"].as_array().unwrap().iter().cloned());
    for (name, buffer) in fragment["buffers"].as_object().unwrap() {
        scene["buffers"][name] = buffer.clone();
    }
    assert_scene_loads(&scene);
}

#[test]
fn scatter_packs_typed_columns_like_inline_scene_buffers() {
    let work = tempfile::tempdir().unwrap();
    let dir = work.path();
    let request = json!({
        "scene": {
            "version": 2,
            "nodes": [],
            "geometry": {"surface": {"attributes": {
                "POSITION": {"type": "vec3", "data": [[0, 0, 0], [0, 0, 2], [2, 0, 0]]}
            }}}
        },
        "name": "plants", "geometry": "surface",
        "instance": [{"instance": "surface", "weight": 100}, {"instance": "surface"}],
        "seed": 7, "density": 1600, "rotation": {"yaw": true}, "scale": 1
    });
    std::fs::write(dir.join("request.json"), request.to_string()).unwrap();
    let run = |args: &[&str]| {
        let result = Command::new(support::binary()).current_dir(dir).args(args).output().unwrap();
        assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
        result.stdout
    };
    let inline = run(&["geo", "scatter", "request.json", "--inline"]);
    std::fs::write(dir.join("inline.json"), inline).unwrap();
    run(&["write-scene", "inline.json", "--output", "reference/shot.json"]);
    run(&["geo", "scatter", "request.json", "--output", "scatter/shot.json"]);
    let reference = std::fs::read(dir.join("reference/shot.json")).unwrap();
    assert_eq!(reference, std::fs::read(dir.join("scatter/shot.json")).unwrap());

    let saved: Value = serde_json::from_slice(&reference).unwrap();
    let first = &saved["buffers"]["plants_instances_0_TRANSLATION"];
    let second = &saved["buffers"]["plants_instances_1_TRANSLATION"];
    for semantic in ["TRANSLATION", "ROTATION", "SCALE", "variant"] {
        assert!(saved["buffers"][format!("plants_instances_0_{semantic}")]["file"].is_string());
        assert!(saved["buffers"][format!("plants_instances_1_{semantic}")]["data"].is_array());
    }
    let file = first["file"].as_str().unwrap();
    let bytes = std::fs::read(dir.join("scatter").join(file)).unwrap();
    assert_eq!(bytes, std::fs::read(dir.join("reference").join(file)).unwrap());

    let stdout: Value =
        serde_json::from_slice(&run(&["geo", "scatter", "request.json"])).unwrap();
    assert_eq!(second, &stdout["buffers"]["plants_instances_1_TRANSLATION"]);
    let stdout_file = stdout["buffers"]["plants_instances_0_TRANSLATION"]["file"].as_str().unwrap();
    assert_eq!(bytes, std::fs::read(dir.join(stdout_file)).unwrap());
}

#[test]
fn scatter_asset_placements_match_mesh_with_only_referenced_columns() {
    let work = tempfile::tempdir().unwrap();
    let dir = work.path();
    let mut request = json!({
        "scene": {
            "version": 2,
            "nodes": [{"name": "tree", "type": "asset", "file": "tree.gltf"}],
            "geometry": {"surface": {"attributes": {
                "POSITION": {"type": "vec3", "data": [[0, 0, 0], [0, 0, 2], [2, 0, 0]]}
            }}}
        },
        "name": "plants", "geometry": "surface", "instance": [{"instance": "surface"}],
        "seed": 7, "density": 1600, "rotation": {"yaw": true, "tilt": 0.2}, "scale": [0.5, 2]
    });
    let run = |request: &Value, args: &[&str]| {
        let output = Command::new(support::binary())
            .current_dir(dir)
            .args(["geo", "scatter"])
            .arg(request.to_string())
            .args(args)
            .output()
            .unwrap();
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        output.stdout
    };
    let mesh: Value = serde_json::from_slice(&run(&request, &["--inline"])).unwrap();
    run(&request, &["--output", "mesh/shot.json"]);
    let saved_mesh: Value =
        serde_json::from_slice(&std::fs::read(dir.join("mesh/shot.json")).unwrap()).unwrap();
    let attributes = &mesh["nodes"][0]["instances"]["attributes"];
    let column = |semantic: &str| {
        let key = attributes[semantic].as_str().unwrap();
        let file = saved_mesh["buffers"][key]["file"].as_str().unwrap();
        assert!(dir.join("mesh").join(file).is_file());
        mesh["buffers"][key]["data"].as_array().unwrap()
    };
    let translations = column("TRANSLATION");
    let rotations = column("ROTATION");
    let scales = column("SCALE");
    assert_eq!(column("variant").len(), translations.len());

    request["instance"][0]["instance"] = json!("tree");
    run(&request, &["--output", "asset/shot.json"]);
    let asset: Value =
        serde_json::from_slice(&std::fs::read(dir.join("asset/shot.json")).unwrap()).unwrap();
    let columns = asset["buffers"].as_object().unwrap();
    let asset_attributes = asset["nodes"][0]["instances"]["attributes"].as_object().unwrap();
    assert_eq!(columns.len(), 3);
    assert_eq!(columns.len(), asset_attributes.len());
    assert_eq!(std::fs::read_dir(dir.join("asset")).unwrap().count(), 2);
    for (semantic, expected) in [("TRANSLATION", translations), ("ROTATION", rotations), ("SCALE", scales)] {
        let key = asset_attributes[semantic].as_str().unwrap();
        let buffer = &columns[key];
        let file = buffer["file"].as_str().unwrap();
        let bytes = std::fs::read(dir.join("asset").join(file)).unwrap();
        let offset = buffer["offset"].as_u64().unwrap_or(0) as usize;
        let expected: Vec<_> = expected.iter().flat_map(|row| row.as_array().unwrap())
            .flat_map(|v| (v.as_f64().unwrap() as f32).to_le_bytes()).collect();
        assert_eq!(&bytes[offset..offset + expected.len()], expected);
    }
    let children = asset["nodes"][0]["children"].as_array().unwrap();
    assert_eq!(children.len(), 1);
    let file = children[0]["file"].as_str().unwrap();
    assert_eq!(std::path::Path::new(file).file_name().unwrap(), "tree.gltf");
}

/// A standalone geo call reads its operands by their fields: a malformed
/// buffer and image that share the operand's name are not its resources.
#[test]
#[cfg(target_os="linux")]
fn geo_bevel_publishes_large_columns_without_an_inline_json_tree() {
    use std::os::unix::process::CommandExt;
    let dir = tempfile::tempdir().unwrap();
    // A 64-segment box fits here as typed columns. Expanding every coordinate and
    // index to Value in the publication path exhausts the process address space.
    for _ in 0..2 {
        let mut command = Command::new(support::binary());
        command.current_dir(dir.path()).env("XDG_CACHE_HOME",dir.path().join("cache")).args([
            "geo","bevel",r#"{"scene":{"version":2,"nodes":[],"geometry":{"box":{"std":"box"}}},"name":"s","input":"box","width":0.2,"segments":64}"#
        ]);
        unsafe { command.pre_exec(|| {
            let limit = libc::rlimit { rlim_cur:768 << 20, rlim_max:768 << 20 };
            if libc::setrlimit(libc::RLIMIT_AS, &limit) == 0 { Ok(()) } else {Err(std::io::Error::last_os_error())}
        }); }
        let output = command.output().unwrap();
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        let fragment:Value = serde_json::from_slice(&output.stdout).unwrap();
        let view = &fragment["geometry"]["s_mesh"]["attributes"]["POSITION"];
        assert!(view["count"].as_u64().unwrap() > 4096);
        assert!(dir.path().join(view["file"].as_str().unwrap()).is_file());
    }
}

#[test]
fn geo_bevel_keeps_the_nonplanar_sweep_corner_manifold() {
    use std::collections::BTreeMap;

    let request = json!({
        "scene": {"version": 2, "nodes": [], "geometry": {"w": {
            "std": "sweep",
            "profile": [[-0.1, -0.1], [0.1, -0.1], [0.1, 0.1], [-0.1, 0.1], [-0.1, -0.1]],
            "path": [[0, 0, 0], [1, 0, 0], [1, 1, 0], [2, 1, 0.5]]
        }}},
        "name": "t", "input": "w", "width": 0.02, "segments": 1
    });
    let output = Command::new(support::binary())
        .args(["geo", "bevel", "--inline"])
        .arg(request.to_string())
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let fragment: Value = serde_json::from_slice(&output.stdout).unwrap();
    let mesh = &fragment["geometry"]["t_mesh"];
    let positions: Vec<[f32; 3]> = serde_json::from_value(mesh["attributes"]["POSITION"]["data"].clone()).unwrap();
    let indices: Vec<usize> = serde_json::from_value(mesh["indices"]["data"].clone()).unwrap();
    assert!(!indices.is_empty() && indices.len() % 3 == 0);
    // Packed corners may differ in shading attributes. Only equal positions
    // identify the same vertex. A tolerance can collapse narrow facets here.
    let vertex = |index: usize| positions[index].map(|x| if x == 0.0 { 0 } else { x.to_bits() });
    let mut links = BTreeMap::<_, BTreeMap<_, _>>::new();
    for face in indices.chunks_exact(3) {
        let [a, b, c] = [face[0], face[1], face[2]].map(vertex);
        assert!(a != b && b != c && c != a, "collapsed face {face:?}");
        for (center, from, to) in [(a, b, c), (b, c, a), (c, a, b)] {
            assert!(links.entry(center).or_default().insert(from, to).is_none(),
                "repeated directed edge {center:?} to {from:?}");
        }
    }
    for (center, link) in &links {
        for neighbor in link.keys() {
            assert!(links[neighbor].contains_key(center), "edge has no reverse incidence");
        }
        let start = *link.keys().next().unwrap();
        let mut next = start;
        for step in 1..=link.len() {
            next = link[&next];
            assert_eq!(next == start, step == link.len(), "vertex link at {center:?}");
        }
    }
}

#[test]
fn geo_bevel_ignores_an_unrelated_resource_with_the_operands_name() {
    let mut scene = starter();
    scene["buffers"]["box"] = json!({"type": "vec3", "data": "not a buffer"});
    scene["images"]["box"] = json!({"canvas": {"broken": true}});
    scene["geometry"]["box"] = json!({"std": "box", "size": [1, 1, 1]});
    let fragment = build_scene(["geo", "bevel"], json!({
        "scene": scene, "name": "rounded", "input": "box", "width": 0.05, "segments": 2
    }));
    let geometry = &fragment["geometry"]["rounded_mesh"];
    let positions = geometry["attributes"]["POSITION"]["data"].as_array();
    assert!(positions.is_some_and(|data| data.len() > 24), "{fragment}");
}

#[test]
fn geo_help_examples_run_and_builders_share_a_scene_document() {
    let dir = tempfile::tempdir().unwrap();
    let mut requests = Vec::new();
    let mut scene = json!({"version": 2, "nodes": [], "geometry": {}, "buffers": {}});
    for builder in ["boolean", "bevel", "scatter", "terrain"] {
        let help = Command::new(support::binary())
            .args(["geo", builder, "--help"])
            .output()
            .unwrap();
        assert!(help.status.success());
        let help = String::from_utf8(help.stdout).unwrap();
        assert!(help.contains("read JSON from stdin"), "{help}");
        let prefix = format!("vork geo {builder} '");
        let example = help.lines()
            .find_map(|line| line.strip_prefix(&prefix)?.strip_suffix('\''))
            .expect("copyable geo help example");
        let result = Command::new(support::binary())
            .current_dir(dir.path())
            .args(["geo", builder, example])
            .output()
            .unwrap();
        assert!(result.status.success(), "{builder}: {}", String::from_utf8_lossy(&result.stderr));
        let request: Value = serde_json::from_str(example).unwrap();
        for table in ["geometry", "buffers"] {
            if let Some(entries) = request["scene"][table].as_object() {
                let shared = scene[table].as_object_mut().unwrap();
                for (name, definition) in entries {
                    shared.entry(name.clone()).or_insert_with(|| definition.clone());
                }
            }
        }
        requests.push((builder, request));
    }
    for (builder, mut request) in requests {
        request["scene"] = scene.clone();
        let fragment = build_scene(["geo", builder], request.clone());
        assert!(fragment.as_object().is_some_and(|fields| !fields.is_empty()), "{builder}");

        request["scene"].as_object_mut().unwrap().remove("nodes");
        request["scene"].as_object_mut().unwrap().remove("version");
        let mut child = Command::new(support::binary())
            .args(["geo", builder, "-"])
            .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped())
            .spawn().unwrap();
        child.stdin.take().unwrap().write_all(request.to_string().as_bytes()).unwrap();
        let rejected = child.wait_with_output().unwrap();
        let error = String::from_utf8_lossy(&rejected.stderr);
        assert!(!rejected.status.success(), "{builder}");
        assert!(error.contains(r#"scene must be a v2 scene document with "version": 2 and a "nodes" array"#), "{builder}: {error}");
    }
}

#[test]
fn geo_reads_operands_and_relative_resources_from_a_saved_scene() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("scene.json");
    let run = |builder: &str, options: Value| {
        let output = Command::new(support::binary())
            .args(["geo", builder, "--scene"])
            .arg(&path)
            .arg(options.to_string())
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{builder}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        serde_json::from_slice::<Value>(&output.stdout).unwrap()
    };
    let scene = json!({
        "version": 2, "nodes": [],
        "buffers": {
            "p": {"type": "vec3", "file": "positions.bin", "count": 3},
            "normals": {"type": "vec3", "file": "normals.bin", "count": 3},
            "mask": {"type": "f32", "file": "mask.bin", "count": 3}
        },
        "geometry": {
            "box": {"std": "box"},
            "ground": {"attributes": {"POSITION": "p", "NORMAL": "normals"}},
            "unrelated": {"geo": "bevel", "input": "missing"}
        }
    });
    std::fs::write(&path, scene.to_string()).unwrap();
    let positions = [0f32, 0., 0., 0., 0., 2., 2., 0., 0.];
    let positions: Vec<_> = positions.into_iter().flat_map(f32::to_le_bytes).collect();
    std::fs::write(dir.path().join("positions.bin"), positions).unwrap();
    let normals: Vec<_> = [1f32, 0., 0.].repeat(3).into_iter().flat_map(f32::to_le_bytes).collect();
    std::fs::write(dir.path().join("normals.bin"), normals).unwrap();
    let weights: Vec<_> = [1f32; 3].into_iter().flat_map(f32::to_le_bytes).collect();
    std::fs::write(dir.path().join("mask.bin"), weights).unwrap();
    let scatter = run("scatter", json!({
        "name":"plants", "geometry":"ground", "instance":"box", "density":16,
        "density_mask":"mask", "rotation":{"align":"normal"}, "scale":2, "scale_mask":"mask"
    }));
    let attributes = &scatter["nodes"][0]["instances"]["attributes"];
    for attribute in ["TRANSLATION", "ROTATION", "SCALE"] {
        let column = attributes[attribute].as_str().unwrap();
        assert!(!scatter["buffers"][column]["data"].as_array().unwrap().is_empty());
    }
    let bevel = run("bevel", json!({"name":"soft", "input":"box", "width":0.1}));
    assert!(bevel["geometry"]["soft_mesh"]["attributes"]["POSITION"]["data"].is_array());

    let model = json!({
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}],
        "nodes": [{"name": "Tetrahedron", "mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "buffers": [{"uri": "tetrahedron.bin", "byteLength": 72}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": 48},
            {"buffer": 0, "byteOffset": 48, "byteLength": 24}
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3",
             "min": [0, 0, 0], "max": [1, 1, 1]},
            {"bufferView": 1, "componentType": 5123, "count": 12, "type": "SCALAR"}
        ]
    });
    let tetrahedron = [0f32, 0., 0., 1., 0., 0., 0., 1., 0., 0., 0., 1.];
    let faces = [0u16, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3];
    let bytes: Vec<_> = tetrahedron.into_iter().flat_map(f32::to_le_bytes)
        .chain(faces.into_iter().flat_map(u16::to_le_bytes)).collect();
    std::fs::write(dir.path().join("tetrahedron.bin"), bytes).unwrap();
    std::fs::write(dir.path().join("tetrahedron.gltf"), model.to_string()).unwrap();
    let imported = json!({"version":2, "nodes":[{"type":"node", "translation":[3,0,0],
        "children":[{"type":"asset", "name":"source", "file":"tetrahedron.gltf"}]}]});
    std::fs::write(&path, imported.to_string()).unwrap();
    let bevel = run("bevel", json!({"name":"soft", "input":"source/Tetrahedron", "width":0.1}));
    let positions = bevel["geometry"]["soft_mesh"]["attributes"]["POSITION"]["data"]
        .as_array()
        .unwrap();
    assert!(!positions.is_empty());
    assert!(positions.iter().all(|p| p[0].as_f64().unwrap() > 2.9));
}

#[test]
fn program_bindings_refusal_names_the_replacement() {
    let mut scene = starter();
    scene["programs"] = json!({"wind": {"file": "wind.slang", "bindings": {"base": "positions"}}});
    let output = check(&scene);
    let error = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(), "{error}");
    assert_eq!(error.lines().count(), 1, "{error}");
    assert!(error.contains("program wind: program.bindings was removed"), "{error}");
    assert!(error.contains(r#"use material.inputs.NAME = {"buffer": "..."}"#), "{error}");
    assert!(error.contains("vork help upgrade --all"), "{error}");
}

fn failure(scene: &Value, code: i32, text: &str) {
    let output = check(scene);
    let error = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(code), "{error}");
    assert!(error.contains(text), "expected {text:?}: {error}");
}

#[test]
fn incomplete_installed_final_recipe_is_refused_before_rendering() {
    let dir = tempfile::tempdir().unwrap();
    let source = std::fs::canonicalize(support::binary()).unwrap();
    let binary = support::installed_binary(&source, dir.path());
    let installed = dir.path().join("libraries/std/profiles/final.json");
    std::fs::create_dir_all(installed.parent().unwrap()).unwrap();
    let scene = dir.path().join("scene.json");
    std::fs::write(&scene, vork_scene::STARTER_SCENE).unwrap();
    let custom = dir.path().join("custom.json");
    std::fs::write(&custom, r#"{"version":1,"base":"std/final","sampling":{"samples":128}}"#).unwrap();
    let recipe: Value = serde_json::from_str(include_str!("../../../libraries/std/profiles/final.json")).unwrap();
    for diagnostic in ["version", "primary"] {
        let mut broken = recipe.clone();
        broken.as_object_mut().unwrap().remove(diagnostic);
        std::fs::write(&installed, broken.to_string()).unwrap();
        for profile in ["std/final", custom.to_str().unwrap()] {
            for command in ["check", "render"] {
                let mut child = binary();
                child.arg(command).arg(&scene).args(["--profile", profile, "--set", "samples=8"]);
                if command == "render" {
                    child.arg("--out").arg(dir.path().join("frame.png"));
                }
                let output = child.output().unwrap();
                let error = String::from_utf8_lossy(&output.stderr);
                assert_eq!(output.status.code(), Some(2), "{command} {profile}: {error}");
                assert!(error.contains(diagnostic), "{error}");
                assert!(!error.contains("panicked"), "{error}");
            }
        }
    }
}

#[test]
fn relocated_cli_requires_installed_std_recipes_even_with_blender_lut() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let source = std::fs::canonicalize(env!("CARGO_BIN_EXE_vork")).unwrap();
    let binary = support::installed_binary(&source, root);
    let blender = root.join("libraries/blender");
    std::fs::create_dir_all(&blender).unwrap();
    std::fs::write(blender.join("filmic.exr"), include_bytes!("../../../libraries/blender/filmic.exr")).unwrap();
    let scene = root.join("scene.json");
    std::fs::write(&scene, vork_scene::STARTER_SCENE).unwrap();
    let result = binary().arg("check").arg(&scene).output().unwrap();
    let error = String::from_utf8_lossy(&result.stderr);
    assert_eq!(result.status.code(), Some(2), "{error}");
    let expected = root.canonicalize().unwrap().join("libraries/std");
    assert!(error.contains(&expected.display().to_string()), "{error}");
}

#[test]
fn installed_std_recipe_names_are_discovered() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let source = std::fs::canonicalize(support::binary()).unwrap();
    let binary = support::installed_binary(&source, root);
    let library = root.join("libraries/std");
    for (path, bytes) in [
        ("profiles/discovered.json", br#"{"version":1,"primary":"raster","shading":"clay","fragment":"std/lighting","delivery":"std/delivery/video"}"#.as_slice()),
        ("fragments/lighting.json", include_bytes!("../../../libraries/std/fragments/studio.json")),
        ("delivery/video.json", include_bytes!("../../../libraries/std/delivery/previs.json")),
    ] {
        let path = library.join(path);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, bytes).unwrap();
    }
    let scene = root.join("scene.json");
    std::fs::write(&scene, vork_scene::STARTER_SCENE).unwrap();
    let check = |name: &str| binary().arg("check").arg(&scene)
        .args(["--profile", name]).output().unwrap();
    let expect_error = |name: &str, diagnostic: &str, available: &str| {
        let result = check(name);
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert_eq!(result.status.code(), Some(2), "{stderr}");
        assert!(stderr.contains(diagnostic) && stderr.contains(available), "{stderr}");
    };
    let result = check("std/discovered");
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
    #[cfg(unix)]
    {
        let launcher = root.join("bin/vork");
        std::fs::create_dir(launcher.parent().unwrap()).unwrap();
        std::os::unix::fs::symlink(binary().get_program(), &launcher).unwrap();
        let result = std::process::Command::new(launcher)
            .arg("check").arg(&scene)
            .args(["--profile", "std/discovered"]).output().unwrap();
        assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
    }
    expect_error("std/missing", "unknown profile std/missing", "available: std/discovered");
    expect_error("std/final", "unknown profile std/final", "available: std/discovered");
    std::fs::create_dir(library.join("profiles/directory.json")).unwrap();
    expect_error("std/directory", "unknown profile std/directory", "available: std/discovered");
    for (field, path, unknown, available) in [
        ("fragment", "fragments/unknown.json", "std/unknown", "available: std/lighting"),
        ("delivery", "delivery/unknown.json", "std/delivery/unknown", "available: std/delivery/video"),
    ] {
        std::fs::write(library.join("profiles/invalid.json"), json!({
            "version": 1, "base": "std/discovered", (field): unknown
        }).to_string()).unwrap();
        expect_error("std/invalid", &format!("unknown {field} {unknown}"), available);
        std::fs::create_dir(library.join(path)).unwrap();
        expect_error("std/invalid", &format!("unknown {field} {unknown}"), available);
    }
}

#[test]
fn removed_node_clock_pitch_names_the_edit() {
    let scene = json!({"version":2, "nodes":[{"type":"camera","name":"cam","time":{"pitch":"follow"}}]});
    failure(&scene, 3, "remove time.pitch; audio pitch follows clock speed; see vork help upgrade");
}

#[test]
fn check_uses_scene_delivery_rate_unless_overridden() {
    let scene = json!({"version":2, "nodes":[{"type":"camera"}],
        "render":{"resolution":[64,48], "fps":30, "duration":150_000_000}});
    // This shot exceeds the output frame index at 30 fps and fits at 24.
    let output = check_with(&scene, "std/previs");
    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&output.stderr).contains("output frame count exceeds u32"));
    let output = check_with_settings(&scene, "std/previs", &["--set", "fps=24"]);
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
}

#[test]
fn authored_programs_can_use_retired_dotted_names() {
    for name in ["std.particles", "post.white_balance"] {
        let scene = json!({"version":2,"nodes":[{"type":"camera"}],
            "programs":{name:{"source":"import vork; struct Inputs {}; import std.view; ViewResult view(ViewContext c, Inputs i) { return finish_view(float3(1, 0, 0),c,1.); }"}},
            "composition":{"space":"3d","view":{"program":name}},"render":{}});
        let output = check(&scene);
        assert!(output.status.success(), "{name}: {}", String::from_utf8_lossy(&output.stderr));
    }
}

#[test]
fn retired_modules_refuse_in_one_line() {
    for (module, replacement) in [("post/white_balance", "std.white_balance"), ("std/particles", "fluid.particles")] {
        for imported in [false, true] {
            let mut scene = starter();
            let program = if imported {
                json!({"source": format!("import {}; struct Inputs {{}}; import std.view; ViewResult view(ViewContext c, Inputs i) {{return finish_view(float3(0.25),c,1.);}}", module.replace('/', "."))})
            } else { json!(module) };
            scene["composition"] = json!({"space":"3d","view":{"program":program}});
            let output = check(&scene);
            let error = String::from_utf8_lossy(&output.stderr);
            assert_eq!(output.status.code(), Some(3), "{error}");
            assert_eq!(error.lines().count(), 1, "{error}");
            assert!(error.contains(replacement) && error.contains("vork help upgrade"), "{error}");
        }
    }
}

#[test]
fn renamed_math_member_refuses_in_one_line() {
    let mut scene = starter();
    scene["nodes"][0]["materials"] = json!([{"program": {"source":
        "import blender.nodes; struct Inputs {}; Closure surface(ShadingContext c, Inputs i) { return unlit(float3(Math(MathOperation.FRACTION, 1.25, 0., 0., false))); }"
    }}]);
    let output = check(&scene);
    let error = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(3), "{error}");
    assert_eq!(error.lines().count(), 1, "{error}");
    assert!(error.contains("FRACTION"), "{error}");
    assert!(error.split(|c: char| !c.is_ascii_alphanumeric()).any(|token| token == "FRACT"), "{error}");
}

#[test]
fn check_expands_and_installs_without_a_gpu() {
    let mut scene = starter();
    for name in ["box", "sphere", "grid", "cylinder", "cone", "torus", "capsule", "revolve"] {
        let geometry = if name == "revolve" {
            json!({"std":name,"profile":[[0,0],[1,0],[1,1],[0,1]]})
        } else { json!({"std":name}) };
        scene["nodes"].as_array_mut().unwrap().push(json!({"type":"mesh","geometry":geometry}));
    }
    let output = check(&scene);
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    assert_eq!(String::from_utf8_lossy(&output.stdout).trim(), "Scene checked successfully");
}

#[test]
fn check_accepts_the_curve_basis_upgrade() {
    let mut scene = json!({
        "version": 2,
        "buffers": {
            "keys": {"type": "vec3", "data": [[0, 0, 0], [1, 1, 0], [2, 0, 0]]},
            "diameters": {"type": "f32", "data": [0.1, 0.1, 0.1]},
            "counts": {"type": "u32", "data": [3]}
        },
        "geometry": {"strand": {
            "topology": "curves", "attributes": {"POSITION": "keys"},
            "widths": "diameters", "curve_vertex_counts": "counts"
        }},
        "nodes": [{"type": "camera"}, {"type": "mesh", "geometry": "strand"}]
    });
    for basis in [None, Some("linear"), Some("centripetal")] {
        if let Some(basis) = basis {
            scene["geometry"]["strand"]["basis"] = json!(basis);
        }
        let output = check(&scene);
        assert!(output.status.success(), "{basis:?}: {}", String::from_utf8_lossy(&output.stderr));
    }
    scene["geometry"]["strand"]["basis"] = json!("catmull_rom");
    failure(&scene, 3, "curve basis catmull_rom was renamed to centripetal; see vork help upgrade");
    scene["geometry"]["strand"]["basis"] = json!("bezier");
    failure(&scene, 3, "unknown value \"bezier\"");
    scene["geometry"]["strand"] = json!({"attributes": {"POSITION": "keys"}, "basis": "linear"});
    failure(&scene, 3, "basis requires curves topology");
}

#[test]
fn check_rejects_schema_program_assets_and_timeline() {
    let mut scene = starter();
    scene["render"]["typo"] = json!(true);
    failure(&scene, 3, "typo");
    let mut scene = starter();
    scene["composition"] = json!({"space":"3d","view":{"program":"std/missing"}});
    failure(&scene, 3, "std/missing");
    let mut scene = starter();
    scene["render"]["duration"] = json!(-1);
    failure(&scene, 3, "render requires positive dimensions/time");
    let mut scene = starter();
    scene["nodes"].as_array_mut().unwrap().push(json!({"type":"asset","file":"missing-check-asset.glb"}));
    failure(&scene, 5, "missing-check-asset.glb");
}

#[test]
fn height_fog_retired_inputs_name_the_replacement() {
    let mut scene = starter();
    scene["materials"]["mist"] = json!({"program":"std/height_fog"});
    scene["nodes"].as_array_mut().unwrap().push(json!({"type":"light","shape":"environment","medium":"mist"}));
    for (old, new) in [("absorption","absorption_color"), ("scattering","color"),
                       ("absorption2","absorption_color2"), ("scattering2","color2")] {
        scene["materials"]["mist"]["inputs"] = json!({(old): [0.1,0.2,0.3]});
        failure(&scene, 3, &format!("height fog input {old} was renamed to {new}; see vork help upgrade"));
        scene["materials"]["mist"]["inputs"] = json!({(new): [0.1,0.2,0.3]});
        let output = check(&scene);
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    }
}

#[test]
fn check_uses_fog_feature_admission() {
    let mut scene = starter();
    scene["materials"] = json!({"fog":{"program":{"source":"import vork; struct Inputs {}; MediumCoefficients medium(MediumContext ctx, Inputs inputs) { MediumCoefficients m = {}; m.scattering = float3(0.02); return m; }"}}});
    scene["nodes"].as_array_mut().unwrap().push(json!({"type":"light", "shape":"environment", "medium":"fog"}));
    // Implicit geometry is admitted without opening a GPU or compiling native shaders.
    scene["buffers"]["grid"] = json!({"type":"f32", "dims":[2,2,2], "data":[-1,-1,-1,-1,1,1,1,1]});
    scene["geometry"] = json!({"field":{"topology":"implicit", "attributes":{"density":"grid"}}});
    let output = check(&scene);
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    scene["materials"]["custom"] = json!({"program":{"source":"import vork; struct Inputs {}; Closure surface(ShadingContext c, Inputs i) { Closure s = {}; s.geometry_opacity=1; s.base_weight=1; s.base_color=float3(.65,.12,.04); return s; }"}});
    scene["nodes"].as_array_mut().unwrap().push(json!({"type":"mesh", "geometry":"field", "translation":[0,1,1.3], "materials":["custom"]}));
    let output = check(&scene);
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
}

#[test]
fn check_accepts_medium_comments_with_hash_and_target_tokens() {
    let mut scene = starter();
    let source = "// Hearth coal fire medium (sim-look Rank #1):\n\
/* Notes mentioning SLANG, VORK_NATIVE_MEDIUM, __target_switch, and 50%: */\n\
import vork;\n\
struct Inputs {};\n\
MediumCoefficients medium(MediumContext ctx, Inputs inputs) {\n\
    MediumCoefficients m = {};\n\
    m.scattering = float3(0.02); // Channel #0..#2\n\
    return m;\n\
}\n";
    scene["materials"] = json!({"hearth_fire":{"program":{"source":source}}});
    scene["nodes"].as_array_mut().unwrap().push(json!({"type":"light", "shape":"environment", "medium":"hearth_fire"}));
    let output = check(&scene);
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
}

#[test]
fn file_base_and_optional_shader_compilation_share_render_installation() {
    let dir = std::env::temp_dir().join(format!("vork-check-files-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("display.slang"), "import vork; struct Inputs {}; import std.view; ViewResult view(ViewContext ctx, Inputs inputs) { return finish_view(ctx.color,ctx,1.); }").unwrap();
    let mut scene = starter();
    scene["composition"] = json!({"space":"3d","view":{"program":{"file":"display.slang"}}});
    std::fs::write(dir.join("scene.json"), scene.to_string()).unwrap();
    for shaders in [false, true] {
        let mut command = Command::new(env!("CARGO_BIN_EXE_vork"));
        command.arg("check").arg(dir.join("scene.json"))
            .env("VORK_CACHE_DIR", dir.join("cache"))
            .env("VORK_GPU", "not-a-device");
        if shaders { command.arg("--shaders"); }
        let output = command.output().unwrap();
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        for file in std::fs::read_dir(dir.join("cache")).unwrap() {
            let name = file.unwrap().file_name().to_string_lossy().into_owned();
            assert!(!name.contains("pipeline-keys") && !name.contains("shader-warm"), "check wrote driver cache ledger {name}");
            if !shaders { assert!(!name.contains("slang-variant"), "default check generated native shader {name}"); }
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn environment_fragment_survives_a_scene_bundle_move() {
    let dir = std::env::temp_dir().join(format!("vork-check-environment-{}", std::process::id()));
    std::fs::create_dir_all(dir.join("bundle/scene")).unwrap();
    std::fs::create_dir_all(dir.join("bundle/art")).unwrap();
    let mut hdr = b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 2 +X 4\n".to_vec();
    hdr.extend([128, 128, 128, 129].repeat(8));
    std::fs::write(dir.join("bundle/art/sky.hdr"), &hdr).unwrap();
    for frame in 0..2 {
        std::fs::write(dir.join(format!("bundle/art/sky.{frame:02}.hdr")), &hdr).unwrap();
    }

    #[cfg(unix)]
    let (working_dir, assets) = {
        std::os::unix::fs::symlink("bundle", dir.join("working")).unwrap();
        std::os::unix::fs::symlink("art", dir.join("bundle/env")).unwrap();
        (dir.join("working"), "env")
    };
    #[cfg(not(unix))]
    let (working_dir, assets) = (dir.join("bundle"), "art");

    let prepare = |options: Value| {
        Command::new(env!("CARGO_BIN_EXE_vork"))
            .current_dir(&working_dir)
            .env("VORK_CACHE_DIR", dir.join("cache"))
            .args(["std", "environment", &options.to_string()])
            .output()
            .unwrap()
    };
    let input = format!("{assets}/sky.hdr");
    let output_path = format!("{assets}/weight.exr");
    let mut options = json!({"file":input, "output":output_path});
    let output = prepare(json!({"file":input, "output":output_path, "scene_dir":"missing"}));
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("scene_dir"));
    assert!(!working_dir.join(&output_path).exists());

    let write_scene = |output: Output, path: &str, source: &std::path::Path, weight: &std::path::Path| {
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        let mut scene: Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(scene["images"]["environment_image"]["file"], json!(source));
        assert_eq!(scene["images"]["environment_lighting_weight"]["file"], json!(weight));
        scene["version"] = json!(2);
        scene["nodes"].as_array_mut().unwrap().push(json!({"type":"camera"}));
        std::fs::write(working_dir.join(path), scene.to_string()).unwrap();
    };
    let output = prepare(options.clone());
    use std::path::Path;
    write_scene(output, "default.json", &Path::new(assets).join("sky.hdr"), &Path::new(assets).join("weight.exr"));

    let output = prepare(json!({"file":format!("{assets}/sky.%02d.hdr"), "output":format!("{assets}/animated.exr")}));
    write_scene(output, "animated.json", &Path::new(assets).join("animated.source.%06d.exr"), &Path::new(assets).join("animated.%06d.exr"));

    options["scene_dir"] = json!("scene");
    options["output"] = json!("scene/weight.exr");
    let source = Path::new("..").join("art").join("sky.hdr");
    write_scene(prepare(options), "scene/explicit.json", &source, Path::new("weight.exr"));
    std::fs::rename(dir.join("bundle"), dir.join("moved")).unwrap();

    for path in ["default.json", "animated.json", "scene/explicit.json"] {
        let output = Command::new(env!("CARGO_BIN_EXE_vork"))
            .arg("check")
            .arg(dir.join("moved").join(path))
            .env("VORK_CACHE_DIR", dir.join("cache"))
            .env("VORK_GPU", "not-a-device")
            .output()
            .unwrap();
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
#[cfg(vork_private_tests)]
fn water_example_checks_without_a_gpu() {
    let output = Command::new(env!("CARGO_BIN_EXE_vork"))
        .arg("check")
        .arg(concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/water/scene.json")) // export-example-private: water is outside the public example payload
        .env("VORK_GPU", "not-a-device")
        .env("VK_ICD_FILENAMES", "/missing/check-must-not-open-vulkan.json")
        .output().unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    assert_eq!(String::from_utf8_lossy(&output.stdout).trim(), "Scene checked successfully");
}

#[test]
fn missing_fonts_are_reported_together() {
    let scene = json!({"version":2,"nodes":[{"type":"camera"}],"geometry":{
        "one":{"std":"text","body":"first","font":"missing-first.ttf"},
        "two":{"std":"text","body":"second","font":"missing-second.otf"}}});
    let output = check(&scene);
    let error = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success());
    for name in ["missing-first.ttf", "missing-second.otf", "restore the font file or correct its path"] {assert!(error.contains(name), "{error}");}
    assert_eq!(error.lines().count(), 1, "{error}");
    assert_eq!(error.matches("read font").count(), 2, "{error}");
}

#[test]
fn gaussian_default_material_names_do_not_depend_on_asset_paths() {
    let dir=std::env::temp_dir().join(format!("vork-check-splats-{}",std::process::id()));
    std::fs::create_dir_all(dir.join("captures with spaces")).unwrap();
    let mut ply=String::from("ply\nformat ascii 1.0\nelement vertex 1\n");
    for name in ["x","y","z","scale_0","scale_1","scale_2","opacity","rot_0","rot_1","rot_2","rot_3","f_dc_0","f_dc_1","f_dc_2"] {
        ply.push_str(&format!("property float {name}\n"));
    }
    ply.push_str("end_header\n0 0 0 0 0 -2 0 1 0 0 0 0.1 0.2 0.3\n");
    let relative="captures with spaces/point.ply";
    std::fs::write(dir.join(relative),ply).unwrap();
    let scene=json!({"version":2,"materials":{"Gaussian radiance":{},"Gaussian radiance_":{}},
        "nodes":[{"type":"asset","name":"relative","file":relative},
            {"type":"asset","name":"absolute","file":dir.join(relative)},
            {"type":"camera","translation":[0,0,3]}],"render":{"resolution":[8,8]}});
    std::fs::write(dir.join("scene.json"),scene.to_string()).unwrap();
    let output=Command::new(env!("CARGO_BIN_EXE_vork")).arg("check").arg(dir.join("scene.json")).args(["--profile","std/path"])
        .env("VORK_GPU","not-a-device").env("VK_ICD_FILENAMES","/missing/check-must-not-open-vulkan.json")
        .output().unwrap();
    assert!(output.status.success(),"{}",String::from_utf8_lossy(&output.stderr));
    // Splats need path transport: the default raster profile uses proxies, naming both assets.
    let output=Command::new(env!("CARGO_BIN_EXE_vork")).arg("check").arg(dir.join("scene.json"))
        .env("VORK_GPU","not-a-device").env("VK_ICD_FILENAMES","/missing/check-must-not-open-vulkan.json")
        .output().unwrap();
    let error=String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{error}");
    for name in ["absolute", "relative"] {
        assert_eq!(error.matches(&format!("Gaussian splats on `{name}`")).count(), 1, "{error}");
    }
    // Geometry-dependent closures must refuse before a shader can read a
    // triangle boundary that point geometry does not have.
    for (inputs,message) in [
        (json!({"transmission_weight":1}),"no closed dielectric boundary"),
        (json!({"subsurface_weight":1}),"no solid interior for subsurface scattering"),
    ] {
        let mut replacement=scene.clone();
        replacement["materials"]=json!({"surface":{"inputs":inputs}});
        for node in replacement["nodes"].as_array_mut().unwrap().iter_mut().take(2) {
            node["materials"]=json!({"*":"surface"});
        }
        std::fs::write(dir.join("refused.json"),replacement.to_string()).unwrap();
        let output=Command::new(env!("CARGO_BIN_EXE_vork")).arg("check").arg(dir.join("refused.json")).args(["--profile","std/path"])
            .env("VORK_GPU","not-a-device").env("VK_ICD_FILENAMES","/missing/check-must-not-open-vulkan.json")
            .output().unwrap();
        let error=String::from_utf8_lossy(&output.stderr);
        assert!(!output.status.success() && error.contains(message),"{error}");
        assert_eq!(error.lines().filter(|line|line.starts_with("Error:")).count(),1,"one refusal line");
    }
    // Program trace reports triangle boundaries only, so a scene with splats
    // refuses it instead of tracing straight through the points.
    std::fs::write(dir.join("probe.slang"),"import vork;\npublic struct Inputs {};\npublic Closure surface(ShadingContext ctx,Inputs i) {\n    let h=trace(ctx.POSITION,float3(0.,1.,0.),0.001,10.);\n    Closure c;c.base_color=h.hit ? float3(0.) : float3(1.);return c;\n}\n").unwrap();
    let mut traced=scene.clone();
    traced["programs"]=json!({"probe":{"file":"probe.slang"}});
    traced["materials"]=json!({"probe":{"program":"probe"}});
    traced["nodes"].as_array_mut().unwrap().push(json!({"type":"mesh","geometry":{"std":"sphere","radius":0.5},"materials":["probe"]}));
    std::fs::write(dir.join("traced.json"),traced.to_string()).unwrap();
    let output=Command::new(env!("CARGO_BIN_EXE_vork")).arg("check").arg(dir.join("traced.json")).args(["--profile","std/path"])
        .env("VORK_GPU","not-a-device").env("VK_ICD_FILENAMES","/missing/check-must-not-open-vulkan.json")
        .output().unwrap();
    let error=String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success() && error.contains("trace does not support Gaussian splats"),"{error}");
    assert_eq!(error.lines().filter(|line|line.starts_with("Error:")).count(),1,"one refusal line");
    // The same program on the mesh alone remains valid.
    traced["nodes"].as_array_mut().unwrap().drain(0..2);
    std::fs::write(dir.join("traced-mesh.json"),traced.to_string()).unwrap();
    let output=Command::new(env!("CARGO_BIN_EXE_vork")).arg("check").arg(dir.join("traced-mesh.json")).args(["--profile","std/path"])
        .env("VORK_GPU","not-a-device").env("VK_ICD_FILENAMES","/missing/check-must-not-open-vulkan.json")
        .output().unwrap();
    assert!(output.status.success(),"{}",String::from_utf8_lossy(&output.stderr));
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn image_stroke_agrees_with_its_schema() {
    let image = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../vork-render/tests/fixtures/shape-labels.png");
    let output = check(&json!({
        "version": 2, "composition": {"space": "2d"},
        "images": {"picture": {"file": image}},
        "nodes": [{"type": "path", "d": "M8 8H56V56H8Z", "stroke": {"image": "picture"}}],
        "render": {"resolution": [64, 64]}
    }));
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
}

/// Each profile reports the affected feature and object when it simplifies or refuses it.
#[test]
fn raster_reports_each_simplification_with_its_object() {
    let hair = |mut scene: Value| {
        scene["buffers"]["strand"] = json!({"type":"vec3","data":[[0,0,0],[0,0.5,0],[0,1,0],[0,1.5,0]]});
        scene["buffers"]["widths"] = json!({"type":"f32","data":[0.02,0.02,0.01,0.01]});
        scene["buffers"]["counts"] = json!({"type":"u32","data":[4]});
        scene["geometry"]["strands"] = json!({"topology":"curves","attributes":{"POSITION":"strand"},"widths":"widths","curve_vertex_counts":"counts"});
        scene["nodes"].as_array_mut().unwrap().push(json!({"type":"node","name":"Hero","children":[
            {"type":"mesh","name":"Scalp","geometry":"strands","materials":[{"program":"std/hair"}]}]}));
        scene
    };
    let fog = |mut scene: Value| {
        scene["materials"]["mist"] = json!({"program":{"source":"import vork; struct Inputs {}; MediumCoefficients medium(MediumContext ctx, Inputs inputs) { MediumCoefficients m = {}; m.scattering = float3(0.02); return m; }"}});
        scene["nodes"].as_array_mut().unwrap().push(json!({"type":"light","name":"Mist","shape":"environment","medium":"mist"}));
        scene
    };
    // An unnamed object is named by what it is.
    let world_fog = |scene: Value| {
        let mut scene = fog(scene);
        scene["nodes"].as_array_mut().unwrap().last_mut().unwrap().as_object_mut().unwrap().remove("name");
        scene
    };
    let catcher = |mut scene: Value| {
        scene["nodes"].as_array_mut().unwrap().push(json!({"type":"mesh","name":"Floor","geometry":{"std":"grid"},"is_shadow_catcher":true}));
        scene
    };
    let curved = |mut scene: Value| {
        scene["programs"]["bend"] = json!({"source":"import vork; struct Inputs {}; PropagationStep propagation(PropagationContext c, Inputs i) { PropagationStep s; s.direction=c.direction; s.distance=0.125; return s; }"});
        scene["propagation"] = json!({"program":"bend","bounds":[[-20,-20,-20],[20,20,20]]});
        scene
    };
    let fisheye = |mut scene: Value| {
        scene["programs"]["fisheye"] = json!({"source":"import vork; struct Inputs {}; CameraRay camera(CameraContext c, Inputs i) { CameraRay r; r.origin=c.origin; float2 p=c.uv*2.-1.; r.direction=normalize(c.forward+p.x*c.right+p.y*c.up+0.3*dot(p,p)*c.forward); return r; }"});
        let camera = scene["nodes"].as_array_mut().unwrap().iter_mut().find(|node| node["type"] == "camera").unwrap();
        camera["name"] = "Fisheye".into();
        camera["material"] = json!({"program":"fisheye"});
        scene["render"]["camera"] = "Fisheye".into();
        scene
    };
    let cases: [(&str, &dyn Fn(Value) -> Value, &str, &str, &str); 6] = [
        ("hair", &hair, "`Hero/Scalp`", "physical hair", "drawn as lit curves"),
        ("fog", &fog, "`Mist`", "participating media", "omitted"),
        ("unnamed world fog", &world_fog, "the World medium `mist`", "participating media", "omitted"),
        ("catcher", &catcher, "`Floor`", "shadow catchers", "drawn as ordinary geometry"),
        ("curved propagation", &curved, "program `bend`", "curved propagation", "drawn with straight rays"),
        ("uncalibrated camera", &fisheye, "`Fisheye`", "camera without a projective calibration", "drawn with a standard perspective lens"),
    ];
    for (name, build, object, feature, fallback) in cases {
        let scene = build(starter());
        for profile in ["std/previs", "std/draft", "std/final"] {
            let output = check_with(&scene, profile);
            let diagnostic = String::from_utf8_lossy(&output.stderr);
            assert!(output.status.success(), "{name} {profile}: {diagnostic}");
            let warnings: Vec<_> = diagnostic.lines().filter(|line| line.contains("raster:") && line.contains(object)).collect();
            assert_eq!(warnings.len(), 1, "{diagnostic}");
            assert!(warnings[0].contains(&format!("raster: {feature} on {object}")) && warnings[0].ends_with(fallback), "{diagnostic}");
        }
        let output = check(&scene);
        assert!(output.status.success(), "{name} std/path: {}", String::from_utf8_lossy(&output.stderr));
    }
    // Every feature is named at once, so one edit or one profile change settles the scene.
    let output = check_with(&catcher(hair(starter())), "std/final");
    let error = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{error}");
    assert!(error.contains("physical hair on `Hero/Scalp`") && error.contains("shadow catchers on `Floor`"), "{error}");
}

#[test]
fn unnamed_inline_world_medium_reports_omission() {
    let mut scene = starter();
    scene["nodes"].as_array_mut().unwrap().push(json!({
        "type":"light","shape":"environment","medium":{"program":{
            "source":include_str!("../../vork-scene/tests/fixtures/medium.slang")
        }}
    }));
    let output = check_with(&scene, "std/final");
    let error = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{error}");
    for expected in ["participating media", ".medium", "omitted"] {
        assert!(error.contains(expected), "{error}");
    }
    assert!(!error.contains('~'), "{error}");
}

fn obstruction_scene() -> Value {
    json!({"version":2,"render":{"resolution":[16,16],"duration":1,"background":[0,0,0]},
        "nodes":[{"name":"view","children":[{"type":"camera","name":"cam"}]},
            {"type":"mesh","name":"shell","geometry":{"std":"box","size":[4,4,4]}}]})
}

fn assert_obstruction(output: Output, expected: bool) {
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    assert_eq!(
        stderr.contains("inside solid mesh \"shell\""),
        expected,
        "{stderr}"
    );
}

#[test]
fn camera_obstruction_only_reports_shells_present_in_the_main_view() {
    let scene = obstruction_scene();
    assert_obstruction(check_with(&scene, "std/final"), true);
    let mut excluded = scene.clone();
    excluded["render"]["root"] = json!("view");
    let excluded_result = check_with(&excluded, "std/final");
    let mut absent = scene;
    absent["nodes"][1]["active"] = json!([0.5, 1]);
    let absent_result = check_with(&absent, "std/final");
    for output in [&excluded_result, &absent_result] {
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
    assert_eq!(
        [excluded_result, absent_result].map(|output| {
            String::from_utf8_lossy(&output.stderr).contains("inside solid mesh")
        }),
        [false, false],
        "excluded and time-inactive shells"
    );
}

#[test]
fn camera_obstruction_reports_authored_and_imported_stock_cameras() {
    let mut scene = obstruction_scene();
    assert_obstruction(check_with(&scene, "std/final"), true);
    let dir = tempfile::tempdir().unwrap();
    let camera = json!({"asset":{"version":"2.0"},"scenes":[{"nodes":[0]}],
        "nodes":[{"camera":0,"name":"cam"}],
        "cameras":[{"type":"perspective","perspective":{"yfov":0.6,"znear":0.01,"zfar":100}}]});
    std::fs::write(dir.path().join("camera.gltf"), camera.to_string()).unwrap();
    scene["nodes"][0] = json!({"type":"asset","name":"rig","file":"camera.gltf"});
    scene["render"]["camera"] = json!("rig/cam");
    let path = dir.path().join("scene.json");
    std::fs::write(&path, scene.to_string()).unwrap();
    assert_obstruction(
        Command::new(support::binary())
            .arg("check")
            .arg(path)
            .args(["--profile", "std/final"])
            .env("VORK_GPU", "not-a-device")
            .env(
                "VK_ICD_FILENAMES",
                "/missing/check-must-not-open-vulkan.json",
            )
            .output()
            .unwrap(),
        true,
    );
}

#[test]
#[ignore = "requires pinned Slang"]
fn surface_and_environment_share_prelude_constants() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("prelude.json");
    let procedural_source = r#"
        import vork;
        import blender.procedurals;
        static const float PI = 3.;
        struct Inputs {};
        Closure surface(ShadingContext c, Inputs i) {
            static_assert(PI == 3. && TAU > 6., "use authored PI and default TAU");
            return unlit(float3(noise(float3(PI / TAU))));
        }
    "#;
    let mut scene = json!({
        "version": 2,
        "programs": {
            "surface": {"source": "import vork; struct Inputs {}; Closure surface(ShadingContext c, Inputs i) { return unlit(float3(PI / TAU)); }"},
            "surface_local": {"source": "import vork; static const float PI=1.; static const float TAU=2.; struct Inputs {}; Closure surface(ShadingContext c, Inputs i) { static_assert(PI == 1. && TAU == 2., \"use authored constants\"); return unlit(float3(PI / TAU)); }"},
            "sky": {"source": "import vork; struct Inputs {}; float3 environment(EnvironmentContext c, Inputs i) { return float3(PI / TAU); }"},
            "sky_local": {"source": "import vork; static const float PI=.75; struct Inputs {}; float3 environment(EnvironmentContext c, Inputs i) { static_assert(PI == .75 && TAU > 6., \"use authored PI and default TAU\"); return float3(PI / TAU); }"},
            "procedural": {"source": procedural_source}
        },
        "materials": {
            "surface": {"program": "surface"},
            "surface_local": {"program": "surface_local"},
            "sky": {"program": "sky"},
            "procedural": {"program": "procedural"}
        },
        "nodes": [
            {"type": "camera"},
            {"type": "light", "shape": "environment", "material": "sky"},
            {"type": "mesh", "geometry": {"std": "sphere"}, "translation": [-1,0,-4], "materials": ["surface"]},
            {"type": "mesh", "geometry": {"std": "sphere"}, "translation": [1,0,-4], "materials": ["surface_local"]},
            {"type": "mesh", "geometry": {"std": "sphere"}, "translation": [0,2,-4], "materials": ["procedural"]}
        ]
    });
    for sky in ["sky", "sky_local"] {
        scene["materials"]["sky"]["program"] = json!(sky);
        std::fs::write(&path, scene.to_string()).unwrap();
        for profile in ["std/path", "std/final"] {
            let output = Command::new(support::binary()).arg("check").arg(&path)
                .args(["--profile", profile, "--shaders"]).output().unwrap();
            assert!(output.status.success(), "{profile}, {sky}: {}", String::from_utf8_lossy(&output.stderr));
        }
    }
}

#[test]
fn builder_sidecars_are_portable_and_use_the_scene_writer() {
    let work = tempfile::tempdir().unwrap();
    let directory = work.path();
    // Another user can occupy this shared name while the scene directory is writable.
    std::fs::write(directory.join("vork-scene-writes"), b"").unwrap();
    let heights = vec![vec![0; 24]; 24];
    let terrain = json!({"scene":{"version":2,"nodes":[]},"name":"hill","spacing":1,"height":heights});
    let run = |args: &[&str], request: &Value| {
        let request_path = directory.join("request.json");
        std::fs::write(&request_path, request.to_string()).unwrap();
        let output = Command::new(support::binary()).current_dir(directory)
            .env("TMPDIR", directory)
            .env("TMP", directory)
            .args(args).arg(request_path).output().unwrap();
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        output.stdout
    };
    let smoke = json!({"scene":{"version":2,"geometry":{"mesh":{"std":"sphere"}},
        "nodes":[{"type":"mesh","name":"wall","geometry":"mesh"}],
        "animation":[{"tracks":[{"path":["nodes","wall","translation"],
            "keys":[[0,[0,0,0]],[1,[1,0,0]]]}]}]},
        "options":{"name":"gas","collider":["wall"]}});
    let reply: Value = serde_json::from_slice(&run(&["sim", "smoke"], &smoke)).unwrap();
    let scene = &reply["scene"];
    assert!(scene["buffers"]["gas_collider_0_triangles"]["file"].is_string());
    let recorded = json!({"scene":scene,"options":scene["simulation"]["solvers"][0]["options"]});
    let rebuilt: Value = serde_json::from_slice(&run(&["sim", "smoke"], &recorded)).unwrap();
    assert_eq!(rebuilt, reply);

    let fragment: Value = serde_json::from_slice(&run(&["geo", "terrain"], &terrain)).unwrap();
    let position = fragment["geometry"]["hill_mesh"]["attributes"]["POSITION"].as_str().unwrap();
    let packed = &fragment["buffers"][position];
    assert!(packed["data"].is_null(), "{packed}");
    assert_eq!(packed["count"], 576);
    assert!(directory.join(packed["file"].as_str().unwrap()).is_file());

    let mut scene = starter();
    scene["geometry"]["hill"] = fragment["geometry"]["hill_mesh"].clone();
    scene["geometry"]["ball"] = json!({"std":"sphere","radius":0.5});
    for (name, buffer) in fragment["buffers"].as_object().unwrap() {
        scene["buffers"][name] = buffer.clone();
    }
    scene["nodes"].as_array_mut().unwrap().push(json!({"type":"mesh","name":"hill_collider","geometry":"hill"}));
    let request = json!({"scene":scene,"options":{"name":"load","body":[
        {"geometry":"ball","shape":{"type":"sphere","radius":0.5}}],
        "collider":[{"node":"hill_collider","shape":{"type":"triangle_mesh"}}]}});
    let compact: Value = serde_json::from_slice(&run(&["sim", "rigid"], &request)).unwrap();
    let inline: Value = serde_json::from_slice(&run(&["sim", "rigid", "--inline"], &request)).unwrap();
    let packed_buffers: Vec<_> = compact["scene"]["buffers"].as_object().unwrap().iter()
        .filter_map(|(name, buffer)| {
            let data = inline["scene"]["buffers"][name]["data"].as_array()?;
            let sidecar = buffer["file"].as_str()?;
            assert_eq!(buffer["count"].as_u64().unwrap() as usize, data.len(), "{name}");
            Some((name, buffer, sidecar))
        }).collect();
    assert!(!packed_buffers.is_empty());
    std::fs::write(directory.join("sim.json"), compact["scene"].to_string()).unwrap();
    let check = Command::new(support::binary()).current_dir(directory)
        .args(["check", "sim.json"]).output().unwrap();
    assert!(check.status.success(), "{}", String::from_utf8_lossy(&check.stderr));

    run(&["write-scene", "--output", "moved/shot.json"], &inline["scene"]);
    let saved: Value = serde_json::from_slice(&std::fs::read(directory.join("moved/shot.json")).unwrap()).unwrap();
    for (name, buffer, sidecar) in packed_buffers {
        let hash = std::path::Path::new(sidecar).file_name().unwrap().to_str().unwrap();
        assert_eq!(saved["buffers"][name]["file"], format!("shot.json.buffers.{hash}"));
        assert_eq!(saved["buffers"][name]["offset"], buffer["offset"]);
    }

    run(&["write-scene", "--output", "shot.json"], &compact["scene"]);
    run(&["write-scene", "--output", "sim.json"], &starter());
    let check = Command::new(support::binary()).current_dir(directory)
        .args(["check", "shot.json"]).output().unwrap();
    assert!(check.status.success(), "{}", String::from_utf8_lossy(&check.stderr));
}


#[test]
fn rigid_builder_checks_the_rewritten_scene_before_writing() {
    let directory = tempfile::tempdir().unwrap();
    let destination = directory.path().join("sim.json");
    let mut scene = starter();
    scene["geometry"]["rigid_box"] = json!({"std":"box","size":[1,1,1]});
    let request = |scene, colliders| json!({
        "scene": scene,
        "options": {"name":"rig", "body":[{"geometry":"rigid_box",
            "translation":[0,3,0], "shape":{"type":"box","size":[1,1,1]}}],
            "collider":colliders}
    });
    let run = |request: Value| {
        Command::new(support::binary()).args(["sim", "rigid", &request.to_string(), "--output"])
            .arg(&destination).output().unwrap()
    };
    let mut invalid_node = scene.clone();
    invalid_node["nodes"].as_array_mut().unwrap().push(
        json!({"name":"bad_light","type":"light","light":{"shape":"sun"}}));
    let bad = run(request(invalid_node, json!([])));
    assert!(!bad.status.success());
    let stderr = String::from_utf8_lossy(&bad.stderr);
    assert!(stderr.contains("unknown field") && stderr.contains("\"light\""), "{stderr}");
    assert!(!destination.exists());

    scene["geometry"]["ruler"] = json!({"std":"box","size":[1,1,1]});
    scene["nodes"].as_array_mut().unwrap().extend([
        json!({"name":"ruler0","type":"mesh","geometry":"ruler"}),
        json!({"name":"group","type":"node","children":[
            {"name":"ruler1","type":"mesh","geometry":"ruler","translation":[2,0,0]}
        ]}),
    ]);
    for shape in [json!({"type":"box","size":[1,1,1]}), json!({"type":"sphere","radius":0.5})] {
        let shared = run(request(scene.clone(), json!([
            {"node":"ruler0","shape":{"type":"box","size":[1,1,1]}},
            {"node":"ruler1","shape":shape},
        ])));
        assert!(shared.status.success(), "{}", String::from_utf8_lossy(&shared.stderr));
        let reply: Value = serde_json::from_slice(&std::fs::read(&destination).unwrap()).unwrap();
        assert_scene_loads(&reply["scene"]);
        let mistaken_scene = check(&reply);
        let stderr = String::from_utf8_lossy(&mistaken_scene.stderr);
        assert!(!mistaken_scene.status.success());
        assert!(stderr.contains("save its .scene member"), "{stderr}");
        std::fs::remove_file(&destination).unwrap();
    }

    let colliders = json!([
        {"node":"ruler0","shape":{"type":"triangle_mesh"}},
        {"node":"ruler1","shape":{"type":"triangle_mesh"}},
    ]);
    let shared = run(request(scene, colliders));
    assert!(shared.status.success(), "{}", String::from_utf8_lossy(&shared.stderr));
    let reply: Value = serde_json::from_slice(&std::fs::read(&destination).unwrap()).unwrap();
    assert_scene_loads(&reply["scene"]);
}

#[test]
fn dense_smoke_colliders_require_opt_in_for_build_and_replay() {
    let dir = tempfile::tempdir().unwrap();
    let mut scene = starter();
    let nodes = scene["nodes"].as_array_mut().unwrap();
    let ball = nodes.len();
    nodes.push(json!({
        "type":"mesh", "name":"smoke_ball", "translation":[0,0.5,0],
        "geometry":{"std":"sphere", "radius":0.2, "segments":16, "rings":8}
    }));
    nodes.push(json!({
        "type":"mesh", "name":"smoke_slab", "translation":[0,-0.1,0],
        "geometry":{"std":"box", "size":[1.6,0.2,1.6]}
    }));
    scene["animation"] = json!([{"tracks":[{
        "path":["nodes","smoke_ball","translation"],
        "keys":[[0,[-0.12,0.5,0]], [1,[0.12,0.5,0]]]
    }]}]);
    let build = |scene: &Value, opt_in: bool| {
        let request = json!({"scene":scene,"options":{"name":"gas","collider":["smoke_slab","smoke_ball"]}});
        std::fs::write(dir.path().join("request.json"), request.to_string()).unwrap();
        Command::new(support::binary())
            .current_dir(dir.path())
            .args(["sim","smoke","request.json","--output","reply.json"])
            .env("VORK_EXPERIMENTAL", if opt_in { "1" } else { "0" })
            .output().unwrap()
    };
    let replay = |command: &str, opt_in: bool| {
        let mut cli = Command::new(support::binary());
        cli.current_dir(dir.path()).args([command,"scene.json","--profile","std/path"])
            .env("VORK_EXPERIMENTAL", if opt_in { "1" } else { "0" })
            .env("VORK_GPU", "not-a-device");
        if command == "render" { cli.args(["--out","frame.png"]); }
        cli.output().unwrap()
    };
    let save_expansion = || {
        let reply: Value = serde_json::from_slice(&std::fs::read(dir.path().join("reply.json")).unwrap()).unwrap();
        std::fs::write(dir.path().join("scene.json"), reply["scene"].to_string()).unwrap();
    };
    let accept = |output: Output| assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let refuse = |output: Output| {
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(3), "{stderr}");
        assert!(stderr.contains("512 candidate triangles per projected smoke column"), "{stderr}");
        assert!(stderr.contains("closed collision proxy") && stderr.contains("VORK_EXPERIMENTAL=1"), "{stderr}");
    };

    accept(build(&scene, false));
    save_expansion();
    accept(replay("check", false));

    scene["nodes"][ball]["geometry"]["segments"] = json!(128);
    scene["nodes"][ball]["geometry"]["rings"] = json!(64);
    refuse(build(&scene, false));
    accept(build(&scene, true));
    save_expansion();
    refuse(replay("check", false));
    refuse(replay("render", false));
    accept(replay("check", true));

    // A single stationary dense collider is subject to the same admission gate,
    // while a valid stationary 512-tri collider is admitted with SMOKE_FIXED.
    scene["animation"] = json!([]);
    let build_single = |scene: &Value, opt_in: bool| {
        let request = json!({"scene":scene,"options":{"name":"gas","collider":["smoke_ball"]}});
        std::fs::write(dir.path().join("request.json"), request.to_string()).unwrap();
        Command::new(support::binary())
            .current_dir(dir.path())
            .args(["sim","smoke","request.json","--output","reply.json"])
            .env("VORK_EXPERIMENTAL", if opt_in { "1" } else { "0" })
            .output().unwrap()
    };
    refuse(build_single(&scene, false));
    accept(build_single(&scene, true));
    save_expansion();
    refuse(replay("check", false));
    refuse(replay("render", false));
    accept(replay("check", true));

    scene["nodes"][ball]["geometry"]["segments"] = json!(16);
    scene["nodes"][ball]["geometry"]["rings"] = json!(17);
    accept(build_single(&scene, false));
    save_expansion();
    let expanded: Value = serde_json::from_slice(&std::fs::read(dir.path().join("scene.json")).unwrap()).unwrap();
    assert!(expanded["buffers"].get("gas_collider_0_fixed_positions").is_some());
    assert!(expanded["buffers"].get("gas_fixed_page").is_some());
    let steps = expanded["simulation"]["steps"].as_array().unwrap();
    assert!(!steps.iter().any(|s| s == "gas_collider_0_columns" || s == "gas_collider_0_cells"));
    assert!(steps.iter().any(|s| s == "gas_restore_fixed_solids"));
    accept(replay("check", false));
}

#[test]
#[ignore = "requires a GPU and pinned Slang"]
fn fixed_smoke_collider_completes_cfl_retry_through_frame_two() {
    let dir = tempfile::tempdir().unwrap();
    let mut scene = starter();
    scene["render"]["fps"] = json!(24);
    scene["render"]["duration"] = json!(1);
    scene["render"]["resolution"] = json!([64, 64]);
    // A closed 512-triangle sphere contained inside a single 1/32 m cell
    // certifies at 512 projected candidates (>256). With dt=1/24 and a hot
    // source, CFL subdivision retries display frame 2; cached fixed work must
    // complete without aborting or requiring VORK_EXPERIMENTAL=1.
    scene["nodes"].as_array_mut().unwrap().push(json!({
        "type": "mesh",
        "name": "tiny_ball",
        "translation": [0.015625, 0.515625, 0.015625],
        "geometry": {"std": "sphere", "radius": 0.005, "segments": 16, "rings": 17}
    }));
    let request = json!({
        "scene": scene,
        "options": {
            "name": "gas",
            "dt": 1.0 / 24.0,
            "buoyancy": 0.02,
            "collider": ["tiny_ball"],
            "sources": [
                {"shape": "sphere", "center": [0, 0.2, 0], "radius": 0.15, "field": "density", "operation": "add", "value": 2.0},
                {"shape": "sphere", "center": [0, 0.2, 0], "radius": 0.15, "field": "temperature", "operation": "add", "value": 200000.0},
                {"shape": "sphere", "center": [0, 0.2, 0], "radius": 0.15, "field": "fuel", "operation": "add", "value": 4.0}
            ]
        }
    });
    std::fs::write(dir.path().join("request.json"), request.to_string()).unwrap();
    let build = Command::new(support::binary())
        .current_dir(dir.path())
        .args(["sim", "smoke", "request.json", "--output", "reply.json"])
        .env("VORK_EXPERIMENTAL", "0")
        .output()
        .unwrap();
    assert!(build.status.success(), "{}", String::from_utf8_lossy(&build.stderr));
    let reply: Value = serde_json::from_slice(&std::fs::read(dir.path().join("reply.json")).unwrap()).unwrap();
    let expanded = &reply["scene"];
    assert!(expanded["buffers"].get("gas_collider_0_fixed_positions").is_some());
    assert!(!expanded["simulation"]["steps"].as_array().unwrap().iter()
        .any(|s| s == "gas_collider_0_columns" || s == "gas_collider_0_cells"));
    std::fs::write(dir.path().join("scene.json"), expanded.to_string()).unwrap();

    // Confirm CFL subdivision actually triggers on or before frame 2.
    let ask_req = json!([
        {"at": 0.125, "buffer": "gas_substeps"}
    ]);
    let ask = Command::new(support::binary())
        .current_dir(dir.path())
        .args(["ask", "scene.json", &ask_req.to_string()])
        .env("VORK_EXPERIMENTAL", "0")
        .output()
        .unwrap();
    assert!(ask.status.success(), "{}", String::from_utf8_lossy(&ask.stderr));
    let ask_out: Value = serde_json::from_slice(&ask.stdout).unwrap();
    let substeps = ask_out[0][2].as_u64().unwrap_or(0);
    assert!(substeps > 1, "expected CFL subdivision (>1 substep), got {ask_out}");

    // Render past display frame 2 without VORK_EXPERIMENTAL=1.
    let render = Command::new(support::binary())
        .current_dir(dir.path())
        .args([
            "render", "scene.json",
            "--profile", "std/path",
            "--set", "samples=1",
            "--set", "denoise=false",
            "--at", "3/24",
            "--out", "frame2.png",
        ])
        .env("VORK_EXPERIMENTAL", "0")
        .output()
        .unwrap();
    assert!(render.status.success(), "{}", String::from_utf8_lossy(&render.stderr));
    assert!(dir.path().join("frame2.png").is_file());
}

#[test]
fn check_solid_glass_requires_closed_point_surfaces() {
    let mut scene = json!({
        "version": 2,
        "geometry": {"points":{"topology":"points","point_shape":"disc",
            "attributes":{"POSITION":{"type":"vec3","data":[[0,0,0]]},
                          "NORMAL":{"type":"vec3","data":[[0,0,-1]]}},
            "widths":{"type":"f32","data":[2]}}},
        "materials": {"glass":{"inputs":{"transmission_weight":1}}},
        "nodes": [{"type":"camera","translation":[0,0,3]},
                  {"type":"mesh","name":"sheet","geometry":"points","materials":["glass"]}]
    });
    let refused = check(&scene);
    let reason = String::from_utf8_lossy(&refused.stderr);
    assert_eq!(refused.status.code(), Some(3), "{reason}");
    assert!(reason.contains("geometry_thin_walled: true"), "{reason}");

    // Instancing exercises expanded raster points, which retain per-row normals.
    scene["nodes"][1]["instances"] = json!({"attributes":{"TRANSLATION":{"type":"vec3","data":[[0,0,0]]}}});
    let raster = check_with(&scene, "std/final");
    let warning = String::from_utf8_lossy(&raster.stderr);
    assert!(raster.status.success(), "{warning}");
    assert!(warning.contains("object `sheet` uses solid glass material `glass` on an open surface"), "{warning}");

    scene["materials"]["glass"]["inputs"]["geometry_thin_walled"] = json!(true);
    let thin = check(&scene);
    assert!(thin.status.success(), "{}", String::from_utf8_lossy(&thin.stderr));

    scene["materials"]["glass"]["inputs"]["geometry_thin_walled"] = json!(false);
    scene["geometry"]["points"]["point_shape"] = json!("sphere");
    scene["geometry"]["points"]["attributes"].as_object_mut().unwrap().remove("NORMAL");
    let sphere = check(&scene);
    assert!(sphere.status.success(), "{}", String::from_utf8_lossy(&sphere.stderr));
}

#[test]
fn sim_builder_asset_bases_and_rebasing_are_explicit_and_non_compounding() {
    use std::io::Write;
    let work = tempfile::tempdir().unwrap();
    let root = work.path();
    std::fs::create_dir_all(root.join("scene/shaders")).unwrap();
    std::fs::create_dir_all(root.join("assets")).unwrap();
    std::fs::create_dir_all(root.join("frames")).unwrap();
    std::fs::create_dir_all(root.join("generated")).unwrap();

    let smoke_slang = "import sim;\npublic struct Inputs {};\npublic SmokeRate source(Cell c, Inputs i) { return {0., 0., 0.}; }\n";
    std::fs::write(root.join("scene/shaders/candle_smoke_source.slang"), smoke_slang).unwrap();
    let particle_slang = "import sim;\npublic struct Inputs {};\npublic float3 force(Point p, Inputs i) { return float3(0., 0., 0.); }\n";
    std::fs::write(root.join("scene/shaders/gust_force.slang"), particle_slang).unwrap();

    let quad_bytes = |y: f32| -> Vec<u8> {
        let mut bytes = Vec::new();
        for v in [
            -2.0_f32, y, -2.0,
            2.0, y, -2.0,
            2.0, y, 2.0,
            -2.0, y, -2.0,
            2.0, y, 2.0,
            -2.0, y, 2.0,
        ] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        bytes
    };
    let mut norm_bytes = Vec::new();
    for _ in 0..6 {
        for v in [0.0_f32, 1.0, 0.0] {
            norm_bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    std::fs::write(root.join("assets/lh_tower_pos.bin"), quad_bytes(0.0)).unwrap();
    std::fs::write(root.join("assets/lh_tower_norm.bin"), &norm_bytes).unwrap();

    // Valid 1x1 opaque white PNG for image sequence testing.
    const PNG_1X1: &[u8] = &[
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
        0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02, 0x00, 0x00, 0x00, 0x90, 0x77, 0x53,
        0xde, 0x00, 0x00, 0x00, 0x0c, 0x49, 0x44, 0x41, 0x54, 0x08, 0xd7, 0x63, 0xf8, 0xff, 0xff, 0x3f,
        0x00, 0x05, 0xfe, 0x02, 0xfe, 0xdc, 0xcc, 0x59, 0xe7, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e,
        0x44, 0xae, 0x42, 0x60, 0x82,
    ];
    std::fs::write(root.join("frames/plate_0001.png"), PNG_1X1).unwrap();

    let run_stdin = |cwd: &std::path::Path, args: &[&str], request: &Value| -> Output {
        let mut child = Command::new(support::binary())
            .current_dir(cwd)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        child.stdin.take().unwrap().write_all(request.to_string().as_bytes()).unwrap();
        child.wait_with_output().unwrap()
    };
    let check_file = |rel: &str| {
        let output = Command::new(support::binary())
            .current_dir(root)
            .args(["check", rel])
            .env("VORK_GPU", "not-a-device")
            .env("VK_ICD_FILENAMES", "/missing/check-must-not-open-vulkan.json")
            .output()
            .unwrap();
        assert!(output.status.success(), "vork check {rel}: {}", String::from_utf8_lossy(&output.stderr));
    };

    let make_scene = |shader: &str, pos: &str, norm: &str, plate: &str| json!({
        "version": 2,
        "buffers": {
            "lh_tower_pos": {"type": "vec3", "file": pos, "count": 6},
            "lh_tower_norm": {"type": "vec3", "file": norm, "count": 6},
            "lh_tower_uv": {"type": "vec2", "data": [[0, 0], [1, 0], [1, 1], [0, 0], [1, 1], [0, 1]]},
        },
        "geometry": {
            "tower": {"attributes": {"POSITION": "lh_tower_pos", "NORMAL": "lh_tower_norm", "TEXCOORD_0": "lh_tower_uv"}},
            "crate": {"std": "box", "size": [0.5, 0.5, 0.5]},
            "cloth_mesh": {"std": "grid", "size": [1.0, 1.0], "segments": [4, 4]},
        },
        "images": {"plate": {"file": plate}},
        "materials": {"painted": {"inputs": {"base_color": {"image": "plate"}}}},
        "programs": {"candle": {"file": shader}},
        "nodes": [
            {"type": "camera", "name": "cam", "translation": [0, 2, 5], "target": [0, 0.5, 0]},
            {"type": "light", "name": "key", "shape": "sun", "energy": 2, "translation": [1, 3, 1], "target": [0, 0, 0]},
            {"type": "mesh", "name": "tower_mesh", "geometry": "tower", "materials": ["painted"]},
            {"type": "mesh", "name": "cloth", "geometry": "cloth_mesh", "translation": [0, 1.5, 0]},
        ],
    });

    // 1) Chain 4 builders through stdin -> stdout (keeping CWD as the single base)
    //    and rebase once on the final --output into generated/.
    let mut scene = make_scene(
        "scene/shaders/candle_smoke_source.slang",
        "assets/lh_tower_pos.bin",
        "assets/lh_tower_norm.bin",
        "frames/plate_%04d.png",
    );
    let out1 = run_stdin(root, &["sim", "smoke", "-"], &json!({
        "scene": scene,
        "options": {"name": "smoke1", "sources": [{"program": "candle"}]},
    }));
    assert!(out1.status.success(), "{}", String::from_utf8_lossy(&out1.stderr));
    scene = serde_json::from_slice::<Value>(&out1.stdout).unwrap()["scene"].clone();
    assert_eq!(scene["programs"]["candle"]["file"], "scene/shaders/candle_smoke_source.slang");

    scene["programs"]["gust_force"] = json!({"file": "scene/shaders/gust_force.slang"});
    let out2 = run_stdin(root, &["sim", "particles", "-"], &json!({
        "scene": scene,
        "options": {"name": "rain", "rate": 2000, "lifetime": 1.0, "force": {"program": "gust_force"}},
    }));
    assert!(out2.status.success(), "{}", String::from_utf8_lossy(&out2.stderr));
    scene = serde_json::from_slice::<Value>(&out2.stdout).unwrap()["scene"].clone();

    let out3 = run_stdin(root, &["sim", "rigid", "-"], &json!({
        "scene": scene,
        "options": {
            "name": "rig",
            "body": [{"geometry": "crate", "translation": [0, 2, 0], "shape": {"type": "box", "size": [0.5, 0.5, 0.5]}}],
            "collider": [{"node": "tower_mesh", "shape": {"type": "triangle_mesh"}}],
        },
    }));
    assert!(out3.status.success(), "{}", String::from_utf8_lossy(&out3.stderr));
    scene = serde_json::from_slice::<Value>(&out3.stdout).unwrap()["scene"].clone();

    let out4 = run_stdin(root, &["sim", "soft", "-", "--output", "generated/stdin_chain.json"], &json!({
        "scene": scene,
        "options": {"name": "drape", "body": "cloth", "collider": "tower_mesh", "pins": [0, 4]},
    }));
    assert!(out4.status.success(), "{}", String::from_utf8_lossy(&out4.stderr));
    let final_scene = serde_json::from_slice::<Value>(&std::fs::read(root.join("generated/stdin_chain.json")).unwrap()).unwrap()["scene"].clone();
    assert_eq!(final_scene["programs"]["candle"]["file"], "../scene/shaders/candle_smoke_source.slang");
    assert_eq!(final_scene["programs"]["gust_force"]["file"], "../scene/shaders/gust_force.slang");
    assert_eq!(final_scene["buffers"]["lh_tower_pos"]["file"], "../assets/lh_tower_pos.bin");
    assert_eq!(final_scene["images"]["plate"]["file"], "../frames/plate_%04d.png");
    std::fs::write(root.join("generated/stdin_chain_scene.json"), final_scene.to_string()).unwrap();
    check_file("generated/stdin_chain_scene.json");

    // 2) Sequential outputs across DIFFERENT directories using named request files:
    //    cwd (stdin) -> dir_a/step1.json -> dir_b/step2.json -> dir_b/step3.json -> dir_c/step4.json.
    let start_scene = make_scene(
        "scene/shaders/candle_smoke_source.slang",
        "assets/lh_tower_pos.bin",
        "assets/lh_tower_norm.bin",
        "frames/plate_%04d.png",
    );
    let step1_out = run_stdin(root, &["sim", "smoke", "-", "--output", "dir_a/step1.json"], &json!({
        "scene": start_scene,
        "options": {"name": "smoke1", "sources": [{"program": "candle"}]},
    }));
    assert!(step1_out.status.success(), "{}", String::from_utf8_lossy(&step1_out.stderr));
    let step1_scene = serde_json::from_slice::<Value>(&std::fs::read(root.join("dir_a/step1.json")).unwrap()).unwrap()["scene"].clone();
    assert_eq!(step1_scene["programs"]["candle"]["file"], "../scene/shaders/candle_smoke_source.slang");

    std::fs::write(
        root.join("dir_a/req2.json"),
        json!({"scene": step1_scene, "options": {"name": "rain", "rate": 2000, "lifetime": 1.0}}).to_string(),
    ).unwrap();
    let step2_out = Command::new(support::binary())
        .current_dir(root)
        .args(["sim", "particles", "dir_a/req2.json", "--output", "dir_b/step2.json"])
        .output()
        .unwrap();
    assert!(step2_out.status.success(), "{}", String::from_utf8_lossy(&step2_out.stderr));
    let step2_scene = serde_json::from_slice::<Value>(&std::fs::read(root.join("dir_b/step2.json")).unwrap()).unwrap()["scene"].clone();
    assert_eq!(step2_scene["programs"]["candle"]["file"], "../scene/shaders/candle_smoke_source.slang");
    assert_eq!(step2_scene["buffers"]["lh_tower_pos"]["file"], "../assets/lh_tower_pos.bin");
    assert_eq!(step2_scene["images"]["plate"]["file"], "../frames/plate_%04d.png");

    // Same-directory named request -> output must never compound prefixes.
    std::fs::write(
        root.join("dir_b/req3.json"),
        json!({
            "scene": step2_scene,
            "options": {
                "name": "rig",
                "body": [{"geometry": "crate", "translation": [0, 2, 0], "shape": {"type": "box", "size": [0.5, 0.5, 0.5]}}],
                "collider": [{"node": "tower_mesh", "shape": {"type": "triangle_mesh"}}],
            },
        }).to_string(),
    ).unwrap();
    let step3_out = Command::new(support::binary())
        .current_dir(root)
        .args(["sim", "rigid", "dir_b/req3.json", "--output", "dir_b/step3.json"])
        .output()
        .unwrap();
    assert!(step3_out.status.success(), "{}", String::from_utf8_lossy(&step3_out.stderr));
    let step3_scene = serde_json::from_slice::<Value>(&std::fs::read(root.join("dir_b/step3.json")).unwrap()).unwrap()["scene"].clone();
    assert_eq!(step3_scene["programs"]["candle"]["file"], "../scene/shaders/candle_smoke_source.slang");
    assert_eq!(step3_scene["buffers"]["lh_tower_pos"]["file"], "../assets/lh_tower_pos.bin");

    // Named request -> different output dir_c/ rebases every earlier sidecar once cleanly.
    std::fs::write(
        root.join("dir_b/req4.json"),
        json!({
            "scene": step3_scene,
            "options": {"name": "drape", "body": "cloth", "collider": "tower_mesh", "pins": [0, 4]},
        }).to_string(),
    ).unwrap();
    let step4_out = Command::new(support::binary())
        .current_dir(root)
        .args(["sim", "soft", "dir_b/req4.json", "--output", "dir_c/step4.json"])
        .output()
        .unwrap();
    assert!(step4_out.status.success(), "{}", String::from_utf8_lossy(&step4_out.stderr));
    let step4_scene = serde_json::from_slice::<Value>(&std::fs::read(root.join("dir_c/step4.json")).unwrap()).unwrap()["scene"].clone();
    assert_eq!(step4_scene["programs"]["candle"]["file"], "../scene/shaders/candle_smoke_source.slang");
    assert_eq!(step4_scene["buffers"]["lh_tower_pos"]["file"], "../assets/lh_tower_pos.bin");
    assert_eq!(step4_scene["images"]["plate"]["file"], "../frames/plate_%04d.png");
    std::fs::write(root.join("dir_c/final_scene.json"), step4_scene.to_string()).unwrap();
    check_file("dir_c/final_scene.json");

    // Named request to stdout (and --inline) rebases paths once to cwd so stdout matches cwd.
    for extra in [&[][..], &["--inline"][..]] {
        let mut cmd = Command::new(support::binary());
        cmd.current_dir(root).args(["sim", "rigid", "dir_b/req3.json"]).args(extra);
        let stdout_out = cmd.output().unwrap();
        assert!(stdout_out.status.success(), "{}", String::from_utf8_lossy(&stdout_out.stderr));
        let stdout_scene = serde_json::from_slice::<Value>(&stdout_out.stdout).unwrap()["scene"].clone();
        assert_eq!(stdout_scene["programs"]["candle"]["file"], "scene/shaders/candle_smoke_source.slang");
        assert_eq!(stdout_scene["buffers"]["lh_tower_pos"]["file"], "assets/lh_tower_pos.bin");
        std::fs::write(root.join("stdout_from_file_scene.json"), stdout_scene.to_string()).unwrap();
        check_file("stdout_from_file_scene.json");
    }

    // 3) Piping a previous --output reply on stdin without its location is refused cleanly
    //    instead of compounding ../ prefixes or guessing --output's directory.
    let bad_pipe = run_stdin(root, &["sim", "particles", "-", "--output", "dir_a/bad_step2.json"], &json!({
        "scene": step1_scene,
        "options": {"name": "rain", "rate": 2000, "lifetime": 1.0},
    }));
    assert!(!bad_pipe.status.success(), "expected piped dir_a reply from cwd to fail");
    let bad_stderr = String::from_utf8_lossy(&bad_pipe.stderr);
    assert!(bad_stderr.contains("../scene/shaders/candle_smoke_source.slang"), "{bad_stderr}");
    assert!(!root.join("dir_a/bad_step2.json").exists());

    // Running stdin from inside dir_a/ (matching the scene's base) succeeds without compounding.
    let in_dir_a = run_stdin(&root.join("dir_a"), &["sim", "particles", "-", "--output", "in_dir_step2.json"], &json!({
        "scene": step1_scene,
        "options": {"name": "rain", "rate": 2000, "lifetime": 1.0},
    }));
    assert!(in_dir_a.status.success(), "{}", String::from_utf8_lossy(&in_dir_a.stderr));
    let in_dir_scene = serde_json::from_slice::<Value>(&std::fs::read(root.join("dir_a/in_dir_step2.json")).unwrap()).unwrap()["scene"].clone();
    assert_eq!(in_dir_scene["programs"]["candle"]["file"], "../scene/shaders/candle_smoke_source.slang");

    // Cathedral pattern: ../scene/shaders/... piped on stdin with a non-existent output folder is refused cleanly.
    let cathedral_bad = run_stdin(root, &["sim", "smoke", "-", "--output", "fresh_out/smoke.json"], &json!({
        "scene": {
            "version": 2,
            "programs": {"candle": {"file": "../scene/shaders/candle_smoke_source.slang"}},
            "nodes": [
                {"type": "camera", "name": "cam", "translation": [0, 1, 4], "target": [0, 0.5, 0]},
                {"type": "light", "name": "key", "shape": "sun", "energy": 2, "translation": [1, 2, 1], "target": [0, 0, 0]},
            ],
        },
        "options": {"name": "candle_smoke", "sources": [{"program": "candle"}]},
    }));
    assert!(!cathedral_bad.status.success(), "expected output-relative stdin path to be refused");
    assert!(!root.join("fresh_out/smoke.json").exists());

    // 4) Colliding filenames with distinct contents across cwd, req_dir, and out (issue #6243).
    std::fs::create_dir_all(root.join("out")).unwrap();
    std::fs::create_dir_all(root.join("other")).unwrap();
    std::fs::create_dir_all(root.join("req_dir")).unwrap();
    std::fs::write(root.join("mesh.bin"), quad_bytes(0.0)).unwrap();
    std::fs::write(root.join("out/mesh.bin"), quad_bytes(5.0)).unwrap();
    std::fs::write(root.join("req_dir/mesh.bin"), quad_bytes(3.0)).unwrap();
    std::fs::write(root.join("out/only-in-out.bin"), 42.0_f32.to_le_bytes()).unwrap();

    let make_rigid_req = |extra_file: Option<&str>, collider_file: &str| {
        let mut buffers = serde_json::Map::new();
        buffers.insert("mesh".into(), json!({"type": "vec3", "file": collider_file, "count": 6}));
        if let Some(extra) = extra_file {
            buffers.insert("extra".into(), json!({"type": "f32", "file": extra, "count": 1}));
        }
        json!({
            "scene": {
                "version": 2,
                "buffers": buffers,
                "geometry": {
                    "floor_geo": {"attributes": {"POSITION": "mesh"}},
                    "crate": {"std": "box", "size": [0.5, 0.5, 0.5]},
                },
                "nodes": [
                    {"type": "camera", "name": "cam", "translation": [0, 2, 5]},
                    {"type": "mesh", "name": "floor", "geometry": "floor_geo"},
                ],
            },
            "options": {
                "name": "rig",
                "body": [{"geometry": "crate", "translation": [0, 2, 0], "shape": {"type": "box", "size": [0.5, 0.5, 0.5]}}],
                "collider": [{"node": "floor", "shape": {"type": "triangle_mesh"}}],
            },
        })
    };
    let baked_y = |reply: &Value| -> f64 {
        reply["scene"]["buffers"]["rig_mesh_lower"]["data"][0][1].as_f64().unwrap()
    };

    // 4a) Exact #6243 repro: stdin referring to mesh.bin + only-in-out.bin with --output out/r1.json
    //     must fail with an actionable ambiguity error and never silently select out/mesh.bin.
    let amb = run_stdin(root, &["sim", "rigid", "-", "--output", "out/r1.json"], &make_rigid_req(Some("only-in-out.bin"), "mesh.bin"));
    assert!(!amb.status.success(), "expected ambiguous stdin request to fail");
    let amb_err = String::from_utf8_lossy(&amb.stderr);
    assert!(amb_err.contains("only-in-out.bin") && amb_err.contains("mesh.bin"), "{amb_err}");
    assert!(!root.join("out/r1.json").exists());

    // 4b) Removing only-in-out.bin resolves mesh.bin strictly against cwd (y = 0.0), never out/mesh.bin (y = 5.0).
    let cwd_only = run_stdin(root, &["sim", "rigid", "-", "--output", "out/r2.json"], &make_rigid_req(None, "mesh.bin"));
    assert!(cwd_only.status.success(), "{}", String::from_utf8_lossy(&cwd_only.stderr));
    let r2: Value = serde_json::from_slice(&std::fs::read(root.join("out/r2.json")).unwrap()).unwrap();
    assert_eq!(r2["scene"]["buffers"]["mesh"]["file"], "../mesh.bin");
    assert_eq!(baked_y(&r2), 0.0);

    // 4c) Changing --output to other/r3.json (where only-in-out.bin does not exist) still resolves mesh.bin to cwd (y = 0.0)
    //     and rebases the missing reference once from cwd to ../only-in-out.bin.
    let other_out = run_stdin(root, &["sim", "rigid", "-", "--output", "other/r3.json"], &make_rigid_req(Some("only-in-out.bin"), "mesh.bin"));
    assert!(other_out.status.success(), "{}", String::from_utf8_lossy(&other_out.stderr));
    let r3: Value = serde_json::from_slice(&std::fs::read(root.join("other/r3.json")).unwrap()).unwrap();
    assert_eq!(r3["scene"]["buffers"]["mesh"]["file"], "../mesh.bin");
    assert_eq!(r3["scene"]["buffers"]["extra"]["file"], "../only-in-out.bin");
    assert_eq!(baked_y(&r3), 0.0);

    // 4d) Named request file in req_dir/ resolves strictly against req_dir/ (y = 3.0), even when
    //     cwd/mesh.bin (y = 0.0), out/mesh.bin (y = 5.0), and out/only-in-out.bin all exist.
    std::fs::write(root.join("req_dir/req.json"), make_rigid_req(Some("only-in-out.bin"), "mesh.bin").to_string()).unwrap();
    let named_out = Command::new(support::binary())
        .current_dir(root)
        .args(["sim", "rigid", "req_dir/req.json", "--output", "out/r4.json"])
        .output()
        .unwrap();
    assert!(named_out.status.success(), "{}", String::from_utf8_lossy(&named_out.stderr));
    let r4: Value = serde_json::from_slice(&std::fs::read(root.join("out/r4.json")).unwrap()).unwrap();
    assert_eq!(r4["scene"]["buffers"]["mesh"]["file"], "../req_dir/mesh.bin");
    assert_eq!(r4["scene"]["buffers"]["extra"]["file"], "../req_dir/only-in-out.bin");
    assert_eq!(baked_y(&r4), 3.0);

    // 4e) Missing collider file in req_dir/ fails cleanly instead of falling back to cwd or out.
    std::fs::write(root.join("req_dir/missing_req.json"), make_rigid_req(None, "only-in-out.bin").to_string()).unwrap();
    let missing_named = Command::new(support::binary())
        .current_dir(root)
        .args(["sim", "rigid", "req_dir/missing_req.json", "--output", "out/r5.json"])
        .output()
        .unwrap();
    assert!(!missing_named.status.success(), "expected missing collider under req_dir to fail");
    assert!(!root.join("out/r5.json").exists());

    // 5) vork write-scene without --base-dir uses named file's folder and guards ambiguous stdin.
    let ws_scene = json!({
        "version": 2,
        "nodes": [],
        "buffers": {
            "mesh": {"type": "vec3", "file": "mesh.bin", "count": 6},
            "extra": {"type": "f32", "file": "only-in-out.bin", "count": 1},
        },
    });
    std::fs::write(root.join("req_dir/scene.json"), ws_scene.to_string()).unwrap();
    let ws_named = Command::new(support::binary())
        .current_dir(root)
        .args(["write-scene", "req_dir/scene.json", "--output", "out/ws_named.json"])
        .output()
        .unwrap();
    assert!(ws_named.status.success(), "{}", String::from_utf8_lossy(&ws_named.stderr));
    let ws_saved: Value = serde_json::from_slice(&std::fs::read(root.join("out/ws_named.json")).unwrap()).unwrap();
    assert_eq!(ws_saved["buffers"]["mesh"]["file"], "../req_dir/mesh.bin");
    assert_eq!(ws_saved["buffers"]["extra"]["file"], "../req_dir/only-in-out.bin");

    let ws_amb = run_stdin(root, &["write-scene", "-", "--output", "out/ws_amb.json"], &ws_scene);
    assert!(!ws_amb.status.success(), "expected ambiguous write-scene stdin without --base-dir to fail");
    let ws_err = String::from_utf8_lossy(&ws_amb.stderr);
    assert!(ws_err.contains("--base-dir") && ws_err.contains("only-in-out.bin") && ws_err.contains("mesh.bin"), "{ws_err}");
    assert!(!root.join("out/ws_amb.json").exists());
}

#[test]
fn check_missing_asset_attribute_lists_available_primitive_attributes() {
    let dir = tempfile::tempdir().unwrap();
    let mut bytes = Vec::new();
    for f in [0f32, 0., 0., 1., 0., 0., 0., 1., 0., 0., 0., 1., 0., 0., 1.] {
        bytes.extend_from_slice(&f.to_le_bytes());
    }
    std::fs::write(dir.path().join("mesh.bin"), bytes).unwrap();
    let gltf = json!({
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "material": 0}]}],
        "materials": [{"name": "paint"}],
        "buffers": [{"byteLength": 60, "uri": "mesh.bin"}],
        "bufferViews": [{"buffer": 0, "byteLength": 36},
                        {"buffer": 0, "byteOffset": 36, "byteLength": 24}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
             "min": [0, 0, 0], "max": [1, 1, 0]},
            {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC2"}
        ]
    });
    std::fs::write(dir.path().join("mesh.gltf"), serde_json::to_vec(&gltf).unwrap()).unwrap();
    let program = "import vork;\nstruct Inputs { Attribute<float2> uv; };\nClosure surface(ShadingContext ctx, Inputs inputs) { Closure c = {}; c.base_color = float3(read_attribute(inputs.uv, ctx).value, 0.); return c; }\n";
    let scene_for = |attr: &str| json!({
        "version": 2,
        "programs": {"uv_shader": {"source": program}},
        "materials": {"finish": {"program": "uv_shader", "inputs": {"uv": {"attribute": attr}}}},
        "nodes": [
            {"type": "camera", "translation": [0, 0, 3]},
            {"type": "asset", "file": "mesh.gltf", "materials": {"paint": "finish"}}
        ]
    });
    let bad = dir.path().join("bad.json");
    std::fs::write(&bad, scene_for("UV0").to_string()).unwrap();
    let out = Command::new(support::binary()).args(["check", bad.to_str().unwrap()]).output().unwrap();
    assert!(!out.status.success(), "expected missing UV0 to fail");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("asset material input uv: missing attribute \"UV0\"; available: POSITION, TEXCOORD_0"),
        "{stderr}"
    );

    let good = dir.path().join("good.json");
    std::fs::write(&good, scene_for("TEXCOORD_0").to_string()).unwrap();
    let out = Command::new(support::binary()).args(["check", good.to_str().unwrap()]).output().unwrap();
    assert!(out.status.success(), "expected TEXCOORD_0 to succeed: {}", String::from_utf8_lossy(&out.stderr));
}

#[test]
fn particle_collider_accepts_hidden_mesh_and_warns_when_unmatched() {
    let dir = tempfile::tempdir().unwrap();
    let build = |nodes: Value| -> Value {
        let base = json!({
            "version": 2,
            "geometry": {
                "floor_geo": {"std": "box", "size": [4.0, 0.2, 4.0]},
            },
            "nodes": nodes,
            "render": {"camera": "cam", "resolution": [64, 64], "fps": 24, "duration": 0.25},
        });
        let req = json!({
            "scene": base,
            "options": {
                "name": "grit",
                "rate": 60,
                "lifetime": 1.0,
                "collider": {"object": 10, "response": "stick"},
            },
        });
        let mut child = Command::new(support::binary())
            .current_dir(dir.path())
            .args(["sim", "particles", "-"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        child.stdin.take().unwrap().write_all(req.to_string().as_bytes()).unwrap();
        let out = child.wait_with_output().unwrap();
        assert!(out.status.success(), "vork sim particles failed: {}", String::from_utf8_lossy(&out.stderr));
        serde_json::from_slice::<Value>(&out.stdout).unwrap()["scene"].clone()
    };

    let hidden_scene = build(json!([
        {"type": "camera", "name": "cam", "translation": [0, 1, 3], "target": [0, 0, 0]},
        {"type": "mesh", "name": "pcol_floor", "geometry": "floor_geo", "translation": [0, -0.5, 0], "pass_index": 10, "visible": false},
    ]));
    let hidden_out = check(&hidden_scene);
    assert!(hidden_out.status.success(), "hidden collider check failed: {}", String::from_utf8_lossy(&hidden_out.stderr));
    let hidden_err = String::from_utf8_lossy(&hidden_out.stderr);
    assert!(!hidden_err.contains("matched zero static collider meshes"), "unexpected unmatched warning for hidden collider: {hidden_err}");

    let unmatched_scene = build(json!([
        {"type": "camera", "name": "cam", "translation": [0, 1, 3], "target": [0, 0, 0]},
        {"type": "mesh", "name": "other_floor", "geometry": "floor_geo", "translation": [0, -0.5, 0], "pass_index": 11, "visible": true},
    ]));
    let unmatched_out = check(&unmatched_scene);
    assert!(unmatched_out.status.success(), "unmatched collider check failed: {}", String::from_utf8_lossy(&unmatched_out.stderr));
    let unmatched_err = String::from_utf8_lossy(&unmatched_out.stderr);
    assert!(
        unmatched_err.contains("sim/particles collider object 10 matched zero static collider meshes"),
        "expected unmatched collider warning, got: {unmatched_err}"
    );
}
