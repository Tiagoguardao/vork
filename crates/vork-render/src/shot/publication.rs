use super::*;
use serde_json::{Value, json};
use std::ops::RangeInclusive;

/// The destination and stage fields of the public picture timing receipt.
#[derive(serde::Serialize, serde::Deserialize)]
pub(crate) struct PictureTiming {
    version: u32,
    pub(crate) output: Vec<PathBuf>,
    sidecars: Vec<PathBuf>,
    stages: serde_json::Map<String, Value>,
}

impl PictureTiming {
    pub(crate) fn new(out: &[PathBuf], stages: serde_json::Map<String, Value>) -> Self {
        Self { version: 4, output: out.to_vec(), sidecars: Vec::new(), stages }
    }
}

/// Files and summaries staged for a picture run. Metadata is published only after timings.
#[derive(Default)]
pub(crate) struct Publication {
    pub(super) sidecars: Vec<PathBuf>,
    exposures: Vec<Value>,
    metadata: Vec<(PathBuf, Vec<u8>)>,
}

impl Publication {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn report_header(renderer: &Renderer, before: &std::collections::BTreeMap<String, f64>,
        wall: Instant, end: Instant, totals: crate::timing::StageTotals, reused: bool,
        frames: usize, first: usize, at: Option<f32>, size: [u32; 2], out: &[PathBuf], fields: Value) -> Result<Value> {
        let creation: Vec<_> = renderer.pipeline_timings().into_iter().filter_map(|(name, ms)| {
            let delta = ms - before.get(&name).copied().unwrap_or(0.);
            (delta > 0.).then_some((name, delta))
        }).collect();
        let cache = renderer.pipeline_cache_admission();
        let mut report = json!({
            "device": renderer.adapter_info.name, "backend": format!("{:?}", renderer.adapter_info.backend),
            "pipeline_cache_supported": renderer.pipeline_cache_supported(), "pipeline_cache_status": cache.as_str(),
            "pipeline_cache_input_bytes": cache.input_bytes(), "pipeline_cache_rejection": cache.rejection(),
            "pipeline_creation_ms": creation, "frames": frames, "frame_start": at.is_none().then_some(first),
            "still_time": at, "resolution": size, "device_reused": reused,
            "device_ms": if reused { 0. } else { renderer.startup.as_secs_f64() * 1000. },
            "first_frame_ms": totals.first_frame_ms, "ready_ms": totals.setup_ms,
            "loop_wall_ms": totals.frames_ms, "wall_ms": (end - wall).as_secs_f64() * 1000.,
        });
        let Value::Object(fields) = fields else { unreachable!("picture report fields") };
        report.as_object_mut().unwrap().extend(fields);
        let (stages, saves) = crate::timing::stages(&renderer.device, wall, end, totals);
        let Value::Object(stages) = stages else { unreachable!("picture timing stages") };
        let Value::Object(timing) = serde_json::to_value(PictureTiming::new(out, stages))?
            else { unreachable!("picture timing receipt") };
        report.as_object_mut().unwrap().extend(timing);
        report["pipeline_cache_saves"] = serde_json::to_value(saves)?;
        report["pipeline_cache_save_pending"] = renderer.compiler.save_pending().into();
        Ok(report)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn picture_meta(&mut self, path: &Path, chunk: Option<&RangeInclusive<u32>>,
        fps: vork_scene::Time, frames: Vec<Value>, warnings: &crate::warnings::Collector, settings: &Value,
        mut meta: Value, identity: Option<&export_identity::Identity>, target: crate::output_device::Target,
        png_depth: crate::PngDepth, viewed: bool, rows: &[(usize, crate::Exposure)]) -> Result<()> {
        meta["version"] = 3.into();
        meta["fps"] = serde_json::to_value(fps)?;
        meta["frames"] = Value::Array(frames);
        meta["warnings"] = serde_json::to_value(warnings.snapshot())?;
        meta["profile"] = settings["profile"].clone();
        meta["render_settings"] = settings.clone();
        if mp4_destination(path) && let Some(identity) = identity {
            export_identity::record(&mut meta, identity, path)?;
        }
        if viewed {
            meta["output_display"] = serde_json::to_value(target.display)?;
            if !video_destination(path) {
                meta["output_png_depth"] = if png_depth == crate::PngDepth::Sixteen { 16 } else { 8 }.into();
            }
        }
        if let Some(summary) = exposure_summary(rows) {
            self.exposures.push(json!({"output": path, "exposure": summary}));
            meta["exposure"] = summary;
        }
        let dest = crate::output_run::sidecar(path, "meta.json", chunk);
        if let Some(parent) = dest.parent() { std::fs::create_dir_all(parent)?; }
        self.metadata.push((dest.clone(), serde_json::value_to_vec_pretty(&meta)?));
        self.sidecars.push(dest);
        Ok(())
    }

    pub(crate) fn finish(self, report: &mut Value, interrupted: bool, warnings: &crate::warnings::Collector,
        out: &[PathBuf], chunk: Option<&RangeInclusive<u32>>, run: Option<&crate::output_run::OutputRun>) -> Result<()> {
        report["interrupted"] = interrupted.into();
        report["warnings"] = serde_json::to_value(warnings.snapshot())?;
        report["sidecars"] = serde_json::to_value(self.sidecars)?;
        report["exposure"] = self.exposures.into();
        if let Some(run) = run {
            write_picture_timings(run, out, chunk, report)?;
            run.complete(&self.metadata)?;
        }
        #[cfg(feature = "frame-profile")]
        crate::frame_profile::report(report);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    fn load(dir: &Path, name: &str) -> Result<Value> {
        Ok(serde_json::from_slice(&std::fs::read(dir.join(name))?)?)
    }

    fn keys(value: &Value, common: &str, extra: &str) {
        let expected: BTreeSet<_> = common.split_whitespace().chain(extra.split_whitespace()).collect();
        let actual: BTreeSet<_> = value.as_object().unwrap().keys().map(String::as_str).collect();
        assert_eq!(actual, expected);
    }

    #[test]
    #[ignore = "requires Vulkan or Metal, pinned Slang and a video encoder"]
    fn picture_sidecar_keys_and_mixed_still_selection() -> Result<()> {
        let common_meta = "schema output files kept version fps frames object_ids warnings profile render_settings exposure output_display output_png_depth";
        let common_timing = "version device backend pipeline_cache_supported pipeline_cache_status pipeline_cache_input_bytes
            pipeline_cache_rejection pipeline_creation_ms pipeline_cache_save_pending pipeline_cache_saves frames frame_start
            still_time resolution png_write video_write output encoder_finish_ms scene_parse_ms install_ms device_ms first_frame_ms
            ready_ms loop_wall_ms wall_ms encoder_backend samples stages render_settings device_reused install_reused interrupted warnings sidecars exposure";
        for canvas in [false, true] {
            let dir = tempfile::tempdir()?;
            let root = dir.path();
            let mut doc = if canvas {
                json!({"version":2,"composition":{"space":"2d"},"nodes":[{"type":"path","d":"M0 0H16V16H0Z","fill":"red"}]})
            } else {
                json!({"version":2,"nodes":[{"type":"camera","name":"cam","translation":[0,0,4]},
                    {"type":"mesh","geometry":{"std":"sphere","radius":1}}]})
            };
            doc["render"] = json!({"resolution":[32,24],"fps":4,"duration":1,"background":[0.3,0.2,0.1]});
            if canvas { doc["render"]["background"] = json!("#503020"); }
            let dest = root.join("still.png");
            let mut shot = Shot {
                scene: root.join("scene.json"), document: Some(serde_json::to_vec(&doc)?),
                out: vec![dest.clone().into()], at: Some("0.5".parse()?),
                outputs: vec![Output::Color], profile: Some(vork_scene::Profile::load("std/previs")?),
                ..Default::default()
            };
            if !canvas { shot.out.push(root.join("clip.mp4").into()); }
            let _render = shot.render()?;
            assert_eq!(image::image_dimensions(dest)?, (32,24));
            let meta = load(root, "still.png.meta.json")?;
            keys(&meta, common_meta, if canvas { "canvas" } else { "_internal denoiser" });
            let timing = load(root, "still.png.timings.json")?;
            keys(&timing, common_timing, if canvas { "canvas exr_write" } else {
                "renderer_pixel_readback encoder_pixel_readback encoder_open_ms encoder_prepare_ms encoder_attach_ms pipeline_ms
                 environment_install_ms material_bind_ms asset_decode_ms texture_upload_ms texture_cache_hits device_stages_ms
                 geometry_vertex_bytes frames_in_flight transient_bytes gpu_timing_readback png_workers simulation_ms take_load_ms
                 shader_creation install_stages_ms frame_redos frame_redo_ms deferred_variants
                 invalid_pixel_count"
            });
            let rows = meta["frames"].as_array().unwrap();
            assert_eq!(rows.len(), 1);
            assert_eq!(rows[0]["index"], 2);
            assert_eq!(rows[0]["time"], 0.5);
            if !canvas {
                assert_eq!(rows[0]["camera"], "cam");
                let camera = load(root, "clip.mp4.camera.json")?;
                assert_eq!(camera["frame_start"], 0);
                assert_eq!(camera["frames"].as_array().unwrap().len(), 4);
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires Vulkan or Metal and pinned Slang"]
    fn light_groups_meta_tracks_animated_stills_and_sequences() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        let doc = json!({
            "version": 2,
            "render": {"resolution": [32, 32], "fps": 4, "duration": 1, "background": "environment"},
            "materials": {
                "panel_mat": {
                    "program": "std/openpbr",
                    "lightgroup": "panel",
                    "inputs": {
                        "base_color": [0.1, 0.1, 0.1],
                        "emission_color": [1.0, 1.0, 0.0],
                        "emission_luminance": 2.0
                    }
                }
            },
            "nodes": [
                {"type": "camera", "name": "cam", "translation": [0, 1.5, 4]},
                {"type": "light", "name": "key", "shape": "point", "translation": [-1, 2, 1], "color": [1.0, 0.5, 0.25], "energy": 10.0, "lightgroup": "key"},
                {"type": "light", "name": "fill", "shape": "point", "translation": [1, 2, 1], "color": [1.0, 1.0, 1.0], "energy": 5.0, "lightgroup": "fill"},
                {"type": "light", "name": "sky", "shape": "environment", "color": [0.4, 0.6, 0.8], "energy": 0.5, "lightgroup": "sky"},
                {"type": "mesh", "name": "panel_mesh", "translation": [0, 1, -1], "geometry": {"std": "box", "size": [1, 1, 0.1]}, "materials": ["panel_mat"]}
            ],
            "animation": [{
                "name": "lights",
                "tracks": [
                    {"path": ["nodes", "key", "energy"], "keys": [[0.0, 10.0], [1.0, 40.0]]},
                    {"path": ["nodes", "key", "color"], "keys": [[0.0, [1.0, 0.5, 0.25]], [1.0, [0.25, 0.5, 1.0]]]},
                    {"path": ["nodes", "sky", "energy"], "keys": [[0.0, 0.5], [1.0, 2.0]]},
                    {"path": ["materials", "panel_mat", "inputs", "emission_luminance"], "keys": [[0.0, 2.0], [1.0, 8.0]]},
                    {"path": ["materials", "panel_mat", "inputs", "emission_color"], "keys": [[0.0, [1.0, 1.0, 0.0]], [1.0, [0.0, 1.0, 1.0]]]}
                ]
            }]
        });
        let doc_bytes = serde_json::to_vec(&doc)?;
        let channels = vec![
            Output::Color,
            Output::LightGroup("key".into()),
            Output::LightGroup("fill".into()),
            Output::LightGroup("panel".into()),
            Output::LightGroup("sky".into()),
            Output::LightGroup("ungrouped".into()),
        ];
        let profile = vork_scene::Profile::load("std/path")?;
        let settings: serde_json::Map<String, Value> = serde_json::from_value(json!({"samples": 1, "denoise": false}))?;

        // Two stills from the same animated scene at t=0.0 and t=1.0.
        for (tag, at, expected_key_e, expected_key_em, expected_panel_l, expected_panel_em, expected_sky_e) in [
            ("t0", "0", 10.0, [10.0, 5.0, 2.5], 2.0, [2.0, 2.0, 0.0], 0.5),
            ("t1", "1", 40.0, [10.0, 20.0, 40.0], 8.0, [0.0, 8.0, 8.0], 2.0),
        ] {
            let shot = Shot {
                scene: root.join("scene.json"),
                document: Some(doc_bytes.clone()),
                out: vec![root.join(format!("{tag}_%06d.exr")).into()],
                at: Some(at.parse()?),
                outputs: channels.clone(),
                profile: Some(profile.clone()),
                settings: settings.clone(),
                ..Default::default()
            };
            let _render = shot.render()?;
            let meta = load(root, &format!("{tag}.exr.meta.json"))?;
            assert_eq!(meta["light_groups"]["key"][0]["energy"], expected_key_e);
            assert_eq!(meta["light_groups"]["key"][0]["emission"], json!(expected_key_em));
            assert_eq!(meta["light_groups"]["panel"][0]["emission_luminance"], expected_panel_l);
            assert_eq!(meta["light_groups"]["panel"][0]["emission"], json!(expected_panel_em));
            assert_eq!(meta["light_groups"]["sky"][0]["energy"], expected_sky_e);
            assert_eq!(meta["light_groups"]["fill"][0]["energy"], 5.0);
            assert!(meta["frames"][0].get("light_groups").is_none());
        }

        // Animated sequence: varying members marked "animated" at top level, exact values per frame.
        let seq_shot = Shot {
            scene: root.join("scene.json"),
            document: Some(doc_bytes),
            out: vec![root.join("seq_%06d.exr").into()],
            frame_start: Some(0),
            frame_end: Some(2),
            outputs: channels,
            profile: Some(profile),
            settings,
            ..Default::default()
        };
        let _render = seq_shot.render()?;
        let seq_meta = load(root, "seq_000000-000002.exr.meta.json")?;
        assert_eq!(seq_meta["light_groups"]["fill"][0]["energy"], 5.0);
        assert_eq!(seq_meta["light_groups"]["key"][0]["emission"], "animated");
        assert!(seq_meta["light_groups"]["key"][0].get("energy").is_none());
        assert_eq!(seq_meta["light_groups"]["panel"][0]["emission"], "animated");
        assert!(seq_meta["light_groups"]["panel"][0].get("emission_luminance").is_none());
        assert_eq!(seq_meta["light_groups"]["sky"][0]["emission"], "animated");
        let frames = seq_meta["frames"].as_array().unwrap();
        assert_eq!(frames.len(), 3);
        assert_eq!(frames[0]["light_groups"]["key"][0]["energy"], 10.0);
        assert_eq!(frames[1]["light_groups"]["key"][0]["energy"], 17.5);
        assert_eq!(frames[2]["light_groups"]["key"][0]["energy"], 25.0);
        assert_eq!(frames[0]["light_groups"]["panel"][0]["emission_luminance"], 2.0);
        assert_eq!(frames[2]["light_groups"]["panel"][0]["emission_luminance"], 5.0);
        Ok(())
    }
}
