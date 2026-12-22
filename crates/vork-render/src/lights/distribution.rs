//! Retained spatial proposal derived from the evaluated analytic light buffer.
use super::{Light, tree::{Tree, Node, analytic_sources}};

pub(crate) fn node_count(lights: usize) -> usize { lights.saturating_mul(2).saturating_sub(1).max(1) }

pub(crate) fn nodes(lights: &[Light]) -> anyhow::Result<Vec<Node>> {
    // path_sampler.sample_unit supplies 23-bit midpoint source coordinates.
    anyhow::ensure!(lights.len() <= (1 << 23), "analytic light tree exceeds the path sampler source-coordinate capacity");
    // Membership is evaluated on every light upload, including animation and
    // shutter samples. Keep installed identities for shadow links and RNG keys.
    // Test RGB directly: a quantized/underflowed power guide is not proof of zero.
    let mut sources: Vec<_> = analytic_sources(lights).into_iter()
        .filter(|source| lights[source.identity as usize].radiance[..3].iter().any(|&v| v != 0.))
        .collect();
    // Lamp-hit replay draws one member of a finite score run, so the tree
    // keeps each such run in one subtree that begins at its first lamp.
    let mut start = 0;
    let mut runs = vec![None; lights.len()];
    while start < lights.len() {
        let end = (lights[start].params[0] as usize).clamp(start + 1, lights.len());
        if end - start > 1 && lights[start].position[3] != 0. {
            runs[start..end].fill(Some(start as u32));
        }
        start = end;
    }
    for source in &mut sources {
        source.run = runs[source.identity as usize];
    }
    let mut tree = Tree::build(&sources)?;
    // Selection scans active lamps in installed order. Map its selected rank
    // directly to the spatial leaf used for the original MIS probability.
    for (node, &leaf) in tree.nodes.iter_mut().zip(&tree.leaves) {
        node.source[3] = leaf;
    }
    // An internal root has no input source index. Mark linked multi-light trees
    // so slab and unguided surface draws can retain their unrestricted fast path.
    if sources.len() > 1 && sources.iter().any(|s| lights[s.identity as usize]
        .shadow_offsets[crate::constants::LIGHT_CONTRIBUTION_WORD] & crate::constants::LIGHT_LINK_ALL == 0) {
        tree.nodes[0].source[2] = 1;
    }
    Ok(if tree.nodes.is_empty() { vec![bytemuck::Zeroable::zeroed()] } else { tree.nodes })
}

// Each consecutive run with the same score geometry has a single geometric
// factor at every receiver. Keep installed identities, including black gaps.
pub(crate) fn prepare_score_runs(lights: &mut [Light]) {
    let active = |l: &Light| l.radiance[..3].iter().any(|&v| v != 0.);
    let power = Light::selection_power;
    let mut start = 0;
    while start < lights.len() {
        let mut end = start + 1;
        let mut sum = power(&lights[start]);
        lights[start].params[2] = sum as f32;
        while end < lights.len() && active(&lights[start]) && active(&lights[end])
            && same_score_geometry(&lights[start], &lights[end]) {
            let next = sum + power(&lights[end]);
            if next > f64::from(f32::MAX) { break; }
            sum = next;
            lights[end].params[2] = sum as f32;
            end += 1;
        }
        lights[start].params[0] = end as f32;
        lights[start].params[3] = sum as f32;
        start = end;
    }
}

fn same_score_geometry(a: &Light, b: &Light) -> bool {
    let kind = a.position[3];
    use crate::constants::{LIGHT_CONTRIBUTION_WORD, LIGHT_LINK_ALL, LIGHT_LINK_WORD};
    if (a.shadow_offsets[LIGHT_CONTRIBUTION_WORD] ^ b.shadow_offsets[LIGHT_CONTRIBUTION_WORD]) & LIGHT_LINK_ALL != 0
        || a.shadow_offsets[LIGHT_LINK_WORD] != b.shadow_offsets[LIGHT_LINK_WORD] { return false; }
    if kind != b.position[3] { return false; }
    if kind == 0. { return a.direction[..3] == b.direction[..3]; }
    a.position == b.position && if kind == 3. {
        a.direction[..3] == b.direction[..3] && a.emitter_u[..3] == b.emitter_u[..3]
            && a.emitter_v == b.emitter_v
    } else {
        a.params[1] == b.params[1] && (kind != 2. || a.direction == b.direction)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bytemuck::Zeroable;

    #[test]
    fn guide_runs_preserve_membership_and_individual_power() -> anyhow::Result<()> {
        let mut lamps = vec![Light::zeroed(); 6];
        for (i, lamp) in lamps.iter_mut().enumerate() {
            lamp.position[3] = 2.;
            lamp.radiance = [i as f32 + 1.; 4];
        }
        lamps[2].radiance = [0.; 4];
        lamps[5].direction[3] = 0.5;
        prepare_score_runs(&mut lamps);
        assert_eq!(lamps[0].params[0], 2.);
        assert_eq!(lamps[2].params[0], 3.);
        assert_eq!(lamps[3].params[0], 5.);
        assert!((lamps[3].params[3] - 9.).abs() < 1e-5);
        assert!((lamps[4].params[2] - 9.).abs() < 1e-5);
        let tree = nodes(&lamps)?;
        for (rank, identity) in [0, 1, 3, 4, 5].into_iter().enumerate() {
            let leaf = &tree[tree[rank].source[3] as usize];
            assert_eq!(leaf.links[0], u32::MAX);
            assert_eq!(leaf.source[1], identity);
        }
        Ok(())
    }

    /// Lamp-hit replay (path_stages.slang collect_lamp_hits) enters a finite
    /// score run at its first lamp, walks up to the node with the run's count
    /// and skips that subtree. Each run must therefore be exactly one subtree.
    #[test]
    fn finite_score_runs_are_whole_subtrees_entered_at_their_first_lamp() -> anyhow::Result<()> {
        let rect = |x: f32, power: f32| Light {
            position: [x, 4., 0., 3.], direction: [0., -1., 0., 0.], radiance: [power; 4],
            emitter_u: [1., 0., 0., 0.], emitter_v: [0., 0., 1., 0.], ..Light::zeroed()
        };
        let mut lamps = Vec::new();
        // Coincident runs of 38, 7, 67 and 9 lamps between lone lamps, a black
        // gap and suns that share a direction (never grouped); the last run
        // also coincides with a lone lamp outside it.
        for (x, size) in [(0., 38), (3., 1), (-2., 7), (9., 1), (1., 67)] {
            for k in 0..size { lamps.push(rect(x, 0.3 + k as f32 * 0.01)); }
        }
        lamps.push(Light::zeroed());
        lamps.extend((0..3).map(|_| Light { direction: [0., -1., 0., 0.], radiance: [1.; 4], ..Light::zeroed() }));
        for k in 0..11 { lamps.push(rect(-5. + k as f32 * 0.5, 1.)); }
        for _ in 0..9 { lamps.push(rect(-5., 2.)); }
        prepare_score_runs(&mut lamps);
        let nodes = nodes(&lamps)?;
        let leaf_of = |identity: usize| nodes.iter().position(|n| n.links[0] == u32::MAX && n.source[1] == identity as u32).unwrap();
        let mut start = 0;
        let mut runs = 0;
        while start < lamps.len() {
            let end = lamps[start].params[0] as usize;
            let members = end - start;
            if members > 1 && lamps[start].position[3] != 0. {
                runs += 1;
                let mut root = leaf_of(start);
                while (nodes[root].links[3] as usize) < members { root = nodes[root].links[2] as usize; }
                assert_eq!(nodes[root].links[3] as usize, members, "run {start}..{end}");
                let leaves: Vec<_> = (root..root + 2 * members - 1)
                    .filter(|&i| nodes[i].links[0] == u32::MAX).map(|i| nodes[i].source[1] as usize).collect();
                assert_eq!(leaves.first(), Some(&start), "run {start}..{end} begins at its first lamp");
                let mut sorted = leaves.clone();
                sorted.sort_unstable();
                assert_eq!(sorted, (start..end).collect::<Vec<_>>(), "run {start}..{end}");
                assert!(nodes[root..root + 2 * members - 1].iter().all(|n| n.lower_power[..3] == nodes[root].lower_power[..3]
                    && n.upper_infinite[..3] == nodes[root].upper_infinite[..3]), "run {start}..{end} shares its bounds");
            }
            start = end;
        }
        assert_eq!(runs, 4);
        // Every parent walk stays within the shader's depth bound.
        for leaf in (0..nodes.len()).filter(|&i| nodes[i].links[0] == u32::MAX) {
            let (mut node, mut depth) = (leaf, 0);
            while nodes[node].links[2] != u32::MAX { node = nodes[node].links[2] as usize; depth += 1; }
            assert!(depth <= vork_slang::registry::LIGHT_TREE_MAX_DEPTH as usize);
        }
        Ok(())
    }

    #[test]
    fn opposite_suns_keep_individual_receiver_scores() {
        let sun = |z| Light { direction: [0., 0., z, 0.], radiance: [1.; 4], ..Light::zeroed() };
        let score = |lamp: &Light, power: f32| power * (-lamp.direction[2]).max(0.1);
        for [first, second] in [[-1., 1.], [1., -1.]] {
            let mut lamps = [sun(first), sun(second)];
            // +Z receiver, with normalized light directions. As in receiver_lamp,
            // the run head contributes the projection and the members split by power.
            let individual = lamps.map(|lamp| score(&lamp, 1.));
            prepare_score_runs(&mut lamps);
            let mut guided = [0.; 2];
            let mut start = 0;
            while start < lamps.len() {
                let end = lamps[start].params[0] as usize;
                let run_power = lamps[start].params[3];
                let run_score = score(&lamps[start], run_power);
                let mut previous_power = 0.;
                for i in start..end {
                    let cumulative_power = lamps[i].params[2];
                    guided[i] = run_score * ((cumulative_power - previous_power) / run_power);
                    previous_power = cumulative_power;
                }
                start = end;
            }
            for (actual, expected) in guided.into_iter().zip(individual) {
                assert!((actual - expected).abs() < 1e-6,
                    "sun order {first}, {second}: guided {guided:?}, individual {individual:?}");
            }
        }
        let mut aligned = [sun(-1.), sun(-1.)];
        prepare_score_runs(&mut aligned);
        assert_eq!(aligned[0].params[0], 2.);
    }

    /// Splitting an emitter into coincident equal-power sources must preserve
    /// radiance on both sides of the exhaustive/sampled budget boundary. Delta
    /// sources remove emitter-direction variance, exposing normalization errors.
    #[test]
    #[ignore = "requires a ray-query GPU"]
    fn source_splitting_preserves_surface_energy() -> anyhow::Result<()> {
        let r = crate::test_renderer()?;
        use serde_json::json;
        let document = json!({
            "version":2,
            "render":{"resolution":[16,16],"background":[0,0,0]},
            "buffers":{
                "p":{"type":"vec3","data":[[-3,-3,0],[3,-3,0],[3,3,0],[-3,-3,0],[3,3,0],[-3,3,0]]},
                "n":{"type":"vec3","data":[[0,0,1],[0,0,1],[0,0,1],[0,0,1],[0,0,1],[0,0,1]]}
            },
            "geometry":{"plane":{"attributes":{"POSITION":"p","NORMAL":"n"}}},
            "materials":{"receiver":{"inputs":{"base_color":[0.8,0.5,0.2],"specular_weight":0}}},
            "nodes":[
                {"type":"camera","translation":[0,0,4]},
                {"type":"mesh","geometry":"plane","materials":["receiver"]}
            ]
        });
        for shape in ["sun", "point"] {
            let mut reference: Option<Vec<[f32;4]>> = None;
            for count in [1, 4, 5, 65] {
                let mut source = document.clone();
                for _ in 0..count {
                    let mut light = json!({
                        "type":"light","shape":shape,"translation":[0,0,2],
                        "target":[0,0,0],"energy":8. / f64::from(count)
                    });
                    light[if shape=="sun" {"angle"} else {"radius"}] = 0.into();
                    source["nodes"].as_array_mut().unwrap().push(light);
                }
                let input = vork_scene::v2::with_test_settings(&source.to_string(),
                    r#"{"samples":8,"fast_gi":null,"shadow_method":"ray"}"#)?;
                let scene = crate::test_scene(input, std::path::Path::new("."))?;
                let mut installed = r.install(scene, std::path::Path::new("."))?;
                let mut slot = installed.create_frame_slot(&r, crate::ReadbackPrecision::Float)?;
                let image = installed.render_frame(&r, &mut slot, 0.)?.linear_rgba.unwrap();
                assert!(image.iter().flatten().all(|x| x.is_finite()));
                if let Some(reference) = &reference {
                    let error = image.iter().zip(reference).flat_map(|(a,b)|
                        (0..3).map(move |c| (a[c]-b[c]).abs())).fold(0f32,f32::max);
                    assert!(error < 2e-5, "{shape}, {count} split sources: max error {error}");
                } else {
                    assert!(image.iter().any(|p| p[0] > 0.01), "positive control must be lit");
                    reference = Some(image);
                }
            }
        }
        // Coloured delta lights over an orthographic flat receiver have no
        // emitter or camera variance. Above the budget, colour variance proves
        // source selection is actually active (not an unbound-tree fallback).
        let budget = vork_slang::renderer_registry::REG_ANALYTIC_LIGHT_SAMPLES;
        let mut sampled_image: Option<Vec<[f32;4]>> = None;
        for (count, seed) in [(budget, 11), (budget+1, 11), (budget+1, 29)] {
            let mut source = document.clone();
            source["nodes"][0]["material"] = json!({"program":"std/camera",
                "inputs":{"projection":"ortho","ortho_scale":4}});
            source["materials"]["receiver"]["inputs"]["base_color"] = json!([1,1,1]);
            for i in 0..count {
                source["nodes"].as_array_mut().unwrap().push(json!({
                    "type":"light","shape":"sun","translation":[0,0,2],"target":[0,0,0],
                    "angle":0,"energy":8. / f64::from(count),
                    "color":if i%2==0 {json!([1,0,0])} else {json!([0,0,1])}
                }));
            }
            let profile = json!({"samples":8,"fast_gi":null,"shadow_method":"ray"}).to_string();
            let input = vork_scene::v2::with_test_settings(&source.to_string(), &profile)?;
            let mut scene = crate::test_scene(input, std::path::Path::new("."))?;
            scene.render.settings.seed = seed;
            scene.render.settings.disable_denoiser();
            let mut installed = r.install(scene, std::path::Path::new("."))?;
            let mut slot = installed.create_frame_slot(&r, crate::ReadbackPrecision::Float)?;
            let image = installed.render_frame(&r, &mut slot, 0.)?.linear_rgba.unwrap();
            let patch: Vec<f32> = (4..12).flat_map(|y| (4..12).map(move |x| y*16+x))
                .map(|i| image[i][0]).collect();
            let lo = patch.iter().copied().fold(f32::INFINITY, f32::min);
            let hi = patch.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            assert!(lo.is_finite() && hi.is_finite());
            if count <= budget {
                assert!(hi-lo < 1e-5, "exact delta-light sum must be uniform: {lo}..{hi}");
            } else {
                assert!(hi-lo > 1e-3, "sampled source selection must be active: {lo}..{hi}");
                if let Some(previous) = &sampled_image {
                    assert!(image.iter().zip(previous).any(|(a,b)| (a[0]-b[0]).abs()>1e-3),
                        "render seed must scramble source selection");
                }
                sampled_image = Some(image);
            }
        }
        // A retained install must cross the exact/sampled boundary in both
        // directions as the ninth emitter animates, matching static frames.
        for profile in ["std/final", "std/path"] {
            let mut source = document.clone();
            for i in 0..budget {
                source["nodes"].as_array_mut().unwrap().push(json!({
                    "type":"light","shape":"sun","angle":0,"energy":1,
                    "color":if i%2==0 {json!([1,0,0])} else {json!([0,0,1])}
                }));
            }
            let install = |value: &serde_json::Value| -> anyhow::Result<crate::InstalledScene> {
                let mut scene = crate::test_scene(value.clone(), std::path::Path::new("."))?;
                let settings = vork_scene::Profile::load(profile)?.resolve(&serde_json::Map::new())?;
                scene.apply_settings(settings)?;
                scene.render.settings.samples = 8;
                scene.render.settings.disable_denoiser();
                r.install(scene, std::path::Path::new("."))
            };
            let mut baseline = install(&source)?;
            let mut slot = baseline.create_frame_slot(&r, crate::ReadbackPrecision::Float)?;
            let baseline = baseline.render_frame(&r, &mut slot, 0.)?.linear_rgba.unwrap();
            source["nodes"].as_array_mut().unwrap().push(json!({
                "type":"light","name":"animated","shape":"sun","angle":0,"energy":0,"color":[0,1,0]
            }));
            source["animation"] = json!([{"tracks":[{"path":["nodes","animated","energy"],"keys":[[0,0],[1,8]]}]}]);
            let mut animated = install(&source)?;
            let mut a = animated.create_frame_slot(&r, crate::ReadbackPrecision::Float)?;
            let mut b = animated.create_frame_slot(&r, crate::ReadbackPrecision::Float)?;
            let dark = animated.render_frame(&r, &mut a, 0.)?.linear_rgba.unwrap();
            assert_eq!(baseline, dark, "{profile}: inert ninth emitter changed the frame");
            let bright = animated.render_frame(&r, &mut b, 1.)?.linear_rgba.unwrap();
            assert!(bright.iter().zip(&dark).any(|(a,b)| a[1]>b[1]+0.01));
            assert_eq!(dark, animated.render_frame(&r, &mut a, 0.)?.linear_rgba.unwrap());
            source.as_object_mut().unwrap().remove("animation");
            source["nodes"].as_array_mut().unwrap().last_mut().unwrap()["energy"] = json!(8);
            let mut reference = install(&source)?;
            let mut slot = reference.create_frame_slot(&r, crate::ReadbackPrecision::Float)?;
            assert_eq!(bright, reference.render_frame(&r, &mut slot, 1.)?.linear_rgba.unwrap());
        }
        Ok(())
    }

    /// A weak member can have no representable interval in its run's power
    /// prefix. Its blue contribution under the path clamp must survive the
    /// uniform lamp-hit draw just as when both lamps are visited individually.
    #[test]
    #[ignore = "requires a ray-query GPU"]
    fn weak_coincident_lamp_keeps_lamp_hit_support_under_clamping() -> anyhow::Result<()> {
        use serde_json::json;
        let (bright, weak) = (1e10f32, 10f32);
        let r = crate::test_renderer()?;
        let document = json!({
            "version":2,
            "render":{"resolution":[24,24],"background":[0,0,0]},
            "buffers":{
                "p":{"type":"vec3","data":[[-3,-3,0],[3,-3,0],[3,3,0],[-3,-3,0],[3,3,0],[-3,3,0],
                    [-1,-3,0],[-1,3,0],[-1,3,3],[-1,-3,0],[-1,3,3],[-1,-3,3]]},
                "n":{"type":"vec3","data":[[0,0,1],[0,0,1],[0,0,1],[0,0,1],[0,0,1],[0,0,1],
                    [1,0,0],[1,0,0],[1,0,0],[1,0,0],[1,0,0],[1,0,0]]}
            },
            "geometry":{"room":{"attributes":{"POSITION":"p","NORMAL":"n"}}},
            // A specular receiver: lamp-hit replay is compiled out of wholly diffuse scenes.
            "materials":{"receiver":{"inputs":{"base_color":[0.8,0.8,0.8],"base_metalness":1,"specular_roughness":0.3}}},
            "nodes":[
                {"type":"light","shape":"environment","energy":0},
                {"type":"camera","translation":[3,0,2.5],"target":[-1,0,0.5]},
                {"type":"mesh","geometry":"room","materials":["receiver"]}
            ]
        });
        let lamp = |energy: f32, color: [u8; 3]| json!({"type":"light","shape":"rectangle","size":1,
            "translation":[0,0,1.5],"energy":f64::from(energy),"color":color});
        let blue_mean = |lamps: Vec<serde_json::Value>, seed, grouped: bool| -> anyhow::Result<f64> {
            let lamp_count = lamps.len();
            let mut source = document.clone();
            source["nodes"].as_array_mut().unwrap().extend(lamps);
            let mut scene = crate::test_scene(source, std::path::Path::new("."))?;
            let settings = vork_scene::Profile::load("std/path")?.resolve(&serde_json::Map::new())?;
            scene.apply_settings(settings)?;
            scene.render.settings.samples = 512;
            scene.render.settings.seed = seed;
            scene.render.settings.integrator.path_mut().unwrap().quality.adaptive.enabled = false;
            scene.render.settings.disable_denoiser();
            let mut installed = r.install(scene, std::path::Path::new("."))?;
            let mut slot = installed.create_frame_slot(&r, crate::ReadbackPrecision::Float)?;
            let image = installed.render_frame(&r, &mut slot, 0.)?.linear_rgba.unwrap();
            let lamps: Vec<_> = slot.evaluated_lights.iter().filter(|l| l.position[3] == 3.).collect();
            assert_eq!(lamps.len(), lamp_count);
            if let [first, second] = lamps.as_slice() {
                assert_eq!(same_score_geometry(first, second), grouped);
                if grouped && first.radiance[0] > 0. {
                    let mut records = [**first, **second];
                    prepare_score_runs(&mut records);
                    assert_eq!(records[0].params[2], records[1].params[2], "weak member has no power interval");
                }
            }
            anyhow::ensure!(image.iter().flatten().all(|x| x.is_finite()));
            Ok(image.iter().map(|p| f64::from(p[2])).sum::<f64>() / image.len() as f64)
        };
        let red = lamp(bright, [1, 0, 0]);
        let blue = lamp(weak, [0, 0, 1]);
        assert_eq!(blue_mean(vec![red.clone()], 0, false)?, 0., "red-only control");
        assert!(blue_mean(vec![blue.clone()], 0, false)? > 1e-3, "blue-only control");

        // A half-turn about the emitter normal preserves the square and its
        // power but splits the score run. Both tests then have the same light
        // selection probabilities, including their effect on the clamp.
        let mut separate = red.clone();
        separate["rotation"] = json!([0, 0, 1, 0]);
        for red_first in [true, false] {
            let pair = |red| if red_first { vec![red, blue.clone()] } else { vec![blue.clone(), red] };
            let mut grouped = 0.;
            let mut exhaustive = 0.;
            for seed in [13, 97] {
                grouped += blue_mean(pair(red.clone()), seed, true)?;
                exhaustive += blue_mean(pair(separate.clone()), seed, false)?;
            }
            assert!(exhaustive > 1e-3);
            assert!((grouped / exhaustive - 1.).abs() < 0.03,
                "red first {red_first}: grouped blue {grouped} vs exhaustive {exhaustive}");
        }
        Ok(())
    }

    /// The member rank collect_lamp_hits (path_stages.slang) draws from one
    /// 32-bit word, or None when the word is redrawn.
    fn lamp_run_rank(word: u32, members: u32) -> Option<u32> {
        (word >= members.wrapping_neg() % members).then_some(word % members)
    }

    /// Every member of a coincident run up to the supported lamp count keeps
    /// exactly probability 1/members at lamp hits, counted over all 2^32 words
    /// without a scene of that size, and eight redraws all fail below 2^-72.
    #[test]
    fn lamp_run_rank_is_exactly_uniform_up_to_the_lamp_limit() {
        let limit = 1u32 << 23;
        let words = 1u64 << 32;
        for members in [2, 3, 7, 1000, 1024, (1 << 22) + 1, limit - 1, limit] {
            let rejected = u64::from(members.wrapping_neg() % members);
            assert_eq!(lamp_run_rank((rejected as u32).wrapping_sub(1), members).is_none(), rejected > 0);
            assert_eq!(lamp_run_rank(rejected as u32, members), Some(rejected as u32 % members));
            assert_eq!(lamp_run_rank(u32::MAX, members), Some(u32::MAX % members));
            // Accepted words are the contiguous range [rejected, 2^32); count
            // each rank's words in it.
            let per_rank = |rank: u64| (words - 1 - rank) / u64::from(members) + 1
                - if rejected > rank { (rejected - 1 - rank) / u64::from(members) + 1 } else { 0 };
            let expected = (words - rejected) / u64::from(members);
            assert!(expected >= 1 << 9, "{members}: {expected} words per rank");
            for rank in 0..u64::from(members) { assert_eq!(per_rank(rank), expected, "{members} rank {rank}"); }
            assert!((rejected as f64 / words as f64).powi(vork_slang::registry::LAMP_RUN_RANK_DRAWS as i32) < 2f64.powi(-72));
        }
    }

    /// A 16-bit rotation selects only even ranks in a balanced 2^17-leaf
    /// hierarchy. Alternating colours must both retain positive support.
    #[test]
    #[ignore = "requires a ray-query GPU and a large analytic source set"]
    fn source_selection_retains_support_above_rotation_grid() -> anyhow::Result<()> {
        let r = crate::test_renderer()?;
        use serde_json::json;
        let mut reference = None;
        for count in [2u32, 1u32 << 17] {
            let mut nodes = vec![
                json!({"type":"camera","translation":[0,0,4],"material":{"program":"std/camera",
                    "inputs":{"projection":"ortho","ortho_scale":4}}}),
                json!({"type":"mesh","geometry":"plane","materials":["receiver"]})
            ];
            for i in 0..count {
                nodes.push(json!({"type":"light","shape":"sun","translation":[0,0,2],
                    "target":[0,0,0],"angle":0,"energy":8. / f64::from(count),
                    "color":if i%2==0 {json!([1,0,0])} else {json!([0,1,0])}}));
            }
            let source = json!({"version":2,"render":{"resolution":[16,16],"background":[0,0,0]},
                "buffers":{"p":{"type":"vec3","data":[[-3,-3,0],[3,-3,0],[3,3,0],[-3,-3,0],[3,3,0],[-3,3,0]]},
                    "n":{"type":"vec3","data":[[0,0,1],[0,0,1],[0,0,1],[0,0,1],[0,0,1],[0,0,1]]}},
                "geometry":{"plane":{"attributes":{"POSITION":"p","NORMAL":"n"}}},
                "materials":{"receiver":{"inputs":{"base_color":[1,1,1],"specular_weight":0}}},"nodes":nodes});
            let input = vork_scene::v2::with_test_settings(&source.to_string(),
                r#"{"samples":8,"fast_gi":null,"shadow_method":"ray"}"#)?;
            let mut scene = crate::test_scene(input, std::path::Path::new("."))?;
            scene.render.settings.disable_denoiser();
            let mut installed = r.install(scene, std::path::Path::new("."))?;
            let mut slot = installed.create_frame_slot(&r, crate::ReadbackPrecision::Float)?;
            let image = installed.render_frame(&r, &mut slot, 0.)?.linear_rgba.unwrap();
            let means = [0,1].map(|c| image.iter().map(|p| p[c] as f64).sum::<f64>() / image.len() as f64);
            if let Some(reference) = reference {
                let reference: [f64;2] = reference;
                for c in 0..2 {assert!(means[c] > 0.5 * reference[c],
                    "channel {c} lost source support: {} versus {}",means[c],reference[c]);}
            } else {assert!(means.iter().all(|x| *x>0.01));reference=Some(means);}
        }
        Ok(())
    }

    #[test]
    fn active_membership_tracks_zero_crossings_without_renumbering() -> anyhow::Result<()> {
        let mut lights = vec![Light::zeroed(); 10];
        for light in &mut lights[..8] { light.radiance = [1.; 4]; }
        let original = nodes(&lights[..8])?;
        assert_eq!(bytemuck::cast_slice::<_, u8>(&original), bytemuck::cast_slice::<_, u8>(&nodes(&lights)?));
        lights[9].radiance[2] = f32::MIN_POSITIVE;
        let active = nodes(&lights)?;
        assert_eq!(active[0].links[3], 9);
        assert!(active.iter().any(|n| n.links[0] == u32::MAX && n.source[1] == 9));
        lights[9].radiance[2] = 0.;
        assert_eq!(bytemuck::cast_slice::<_, u8>(&original), bytemuck::cast_slice::<_, u8>(&nodes(&lights)?));
        lights.fill(Light::zeroed());
        assert_eq!(nodes(&lights)?[0].links[3], 0);
        lights[9].radiance[0] = 1.;
        let singleton = nodes(&lights)?;
        assert_eq!(singleton[0].links[3], 1);
        assert_eq!(singleton[0].source[1], 9);
        Ok(())
    }

    #[test]
    fn spatial_nodes_handle_empty_dark_and_hdr_guides() -> anyhow::Result<()> {
        assert_eq!(nodes(&[])?.len(), node_count(0));
        let mut lights = vec![Light::zeroed(); 5];
        for (i, light) in lights.iter_mut().enumerate() {
            light.position = [i as f32, 0., 0., 1.];
            light.radiance = [if i == 0 { f32::MAX } else { 0. }; 4];
        }
        let tree = nodes(&lights)?;
        assert_eq!(tree.len(), node_count(1));
        assert!(tree.iter().all(|n| n.lower_power.iter().chain(n.upper_infinite.iter()).all(|p| p.is_finite())));
        assert_eq!(tree.iter().filter(|n| n.links[0] == u32::MAX).count(), 1);
        Ok(())
    }
}
