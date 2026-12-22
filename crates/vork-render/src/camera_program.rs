//! Camera programs use the retained material-word buffer and its animation plan.
use super::*;
use crate::raster_admission::{Placement, node_address, node_path};
use vork_scene::v2;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone)]
pub(crate) struct State {
    pub node: std::sync::Arc<str>,
    pub program: std::sync::Arc<vork_slang::CameraProgram>,
    /// Enables the standard camera's optics envelope for point bounds.
    pub standard_camera: bool,
    pub raster: Option<RasterOptics>,
    pub words: Vec<u32>,
    pub offset: usize,
    pub focus: f32,
    pub time: Option<f32>,
    pub evaluated: Evaluated,
}
type Certificate=Option<[[f32;4];4]>;

#[derive(Clone)]
pub(crate) struct RasterOptics {
    placement: std::sync::Arc<Placement>,
    stock: std::sync::Arc<vork_slang::CameraProgram>,
    words: Vec<u32>,
}
#[derive(Clone,Default)]
struct SampleCalibration {
    words:Vec<u32>, focus:u32, time:u32, aspects:Vec<(u32,Certificate,bool)>,
}
/// Evaluated optics belong to this sampled node, alongside its evaluated words.
#[derive(Default)]
pub(crate) struct Evaluated(std::sync::Mutex<SampleCalibration>);
impl Clone for Evaluated {
    fn clone(&self)->Self {Self(std::sync::Mutex::new(self.0.lock().unwrap().clone()))}
}

pub(crate) struct ProjectionEnvelope<'a> {
    camera: &'a State,
    optics: AnimatedOptics,
}

enum AnimatedOptics {
    Fixed,
    Bounded(Box<[State; 2]>),
    Unbounded,
}

pub(crate) struct ProjectionBounds {
    pub near: f32,
    pub orthographic: bool,
    pub pixels_per_unit: f32,
    pub aperture_radius: f32,
    pub focus_depth: f32,
    pub needs_screen_fallback: bool,
    cone_slope: [f32; 2],
}

impl ProjectionBounds {
    pub(crate) fn cone_secant(&self, focus_depth: f32) -> f32 {
        if self.orthographic {
            return 1.;
        }
        let blur = if self.aperture_radius > 0. {
            self.aperture_radius * (1. / self.near + 1. / focus_depth)
        } else {
            0.
        };
        let [x, y] = self.cone_slope;
        (1. + (x + blur).powi(2) + (y + blur).powi(2)).sqrt()
    }
}

impl<'a> ProjectionEnvelope<'a> {
    pub(crate) fn new(
        node: &'a EvalNode,
        animation: &animation::Plan,
        material_inputs: &[(String, String)],
    ) -> Result<Option<Self>> {
        let NodeKind::Camera { material, focus_object } = &node.node.kind else {
            return Ok(None);
        };
        let Some(camera) = node.camera.as_ref() else {
            return Ok(None);
        };
        let optics = if !camera.standard_camera
            && camera.program.point_projection_uses_time(&programs::abi())
                .map_err(|error| camera.diagnostic(error))?
        {
            // Custom calibration can peak between sampled frames or shutter
            // endpoints. Bound it in screen space for the retained geometry.
            AnimatedOptics::Unbounded
        } else if let Some(material) = material {
            let inputs: Vec<_> = material_inputs.iter()
                .filter(|(name, _)| name == material)
                .map(|(_, input)| input.as_str())
                .collect();
            if inputs.is_empty() {
                AnimatedOptics::Fixed
            } else {
                camera.optics_envelope(animation, material, &inputs, focus_object.is_some())
                    .map_or(AnimatedOptics::Unbounded, |states| AnimatedOptics::Bounded(Box::new(states)))
            }
        } else {
            AnimatedOptics::Fixed
        };
        Ok(Some(Self { camera, optics }))
    }

    pub(crate) fn bounds(&self, resolution: [u32; 2]) -> Result<Option<ProjectionBounds>> {
        let [width, height] = resolution.map(|value| value as f32);
        let aspect = width / height;
        let Some(current) = self.camera.calibration(aspect)? else {
            return Ok(None);
        };
        let (widest, longest, needs_screen_fallback) = match &self.optics {
            AnimatedOptics::Fixed => (current, current, false),
            AnimatedOptics::Unbounded => (current, current, true),
            AnimatedOptics::Bounded(states) => {
                let [widest, longest] = states.as_ref();
                match (widest.calibration(aspect).ok().flatten(), longest.calibration(aspect).ok().flatten()) {
                    (Some(widest), Some(longest)) => (widest, longest, false),
                    _ => (current, current, true),
                }
            }
        };
        let [screen, clip, aperture, _] = longest;
        Ok(Some(ProjectionBounds {
            near: clip[0],
            orthographic: clip[2] != 0.,
            pixels_per_unit: height * screen[1] * 0.5,
            aperture_radius: aperture[0],
            focus_depth: aperture[1],
            needs_screen_fallback,
            cone_slope: [
                (1. + screen[2].abs()) / widest[0][0],
                (1. + screen[3].abs()) / widest[0][1],
            ],
        }))
    }

    pub(crate) fn supports_animated_object_focus(&self) -> bool {
        self.camera.standard_camera
    }

    pub(crate) fn validate_object_focus(&self, aspect: f32, depth: f32) -> Result<()> {
        let mut camera = self.camera.clone();
        camera.focus = depth;
        camera.calibration(aspect)?;
        Ok(())
    }
}

impl State {
    /// The shortest focal length bounds the view cone. The longest bounds pixel
    /// magnification and, with the lowest f-stop, the aperture radius.
    fn optics_envelope(
        &self,
        animation: &animation::Plan,
        material: &str,
        inputs: &[&str],
        object_focus: bool,
    ) -> Option<[Self; 2]> {
        if !self.standard_camera
            || inputs.iter().any(|&input| !matches!(input, "lens" | "focus_distance" | "aperture_fstop"))
        {
            return None;
        }
        let mut widest = self.clone();
        let mut longest = self.clone();
        for &input in inputs {
            if input == "focus_distance" && object_focus {
                continue;
            }
            let (index, field) = self.program.inputs.fields.iter().enumerate()
                .find(|(_, field)| field.name == input)?;
            // Camera tracks use the packed baseline, including zero for an
            // omitted animated input (programs::bind_input_words).
            let base = f32::from_bits(self.words[field.offset]);
            let [lower, upper] = animation.material_scalar_envelope(material, input, base);
            for (state, value) in [
                (&mut widest, lower),
                (&mut longest, if input == "lens" { upper } else { lower }),
            ] {
                state.words[index / 32] |= 1 << (index % 32);
                state.words[field.offset] = value.to_bits();
            }
        }
        Some([widest, longest])
    }

    pub fn calibration(&self, aspect: f32) -> Result<Certificate> {
        self.projection(aspect).map(|(certificate, _)| certificate)
    }

    pub(crate) fn sampled_calibration(&self, aspect: f32) -> Result<Certificate> {
        let (certificate, fallback) = self.projection(aspect)?;
        // A camera without a certificate callback was already reported at admission.
        if fallback
            && self.program.calibration_entry.is_some()
            && let (Some(raster), Some(time)) = (&self.raster, self.time)
        {
            crate::raster_admission::warn_camera_fallback(&raster.placement, Some(time));
        }
        Ok(certificate)
    }

    fn projection(&self, aspect: f32) -> Result<(Certificate, bool)> {
        let mut evaluated=self.evaluated.0.lock().unwrap();
        let time=self.time.unwrap_or_default().to_bits();
        if evaluated.words!=self.words || evaluated.focus!=self.focus.to_bits() || evaluated.time!=time {
            *evaluated=SampleCalibration {words:self.words.clone(),focus:self.focus.to_bits(),time,aspects:Vec::new()};
        }
        if let Some((_,certificate,fallback))=evaluated.aspects.iter().find(|(a,_,_)|*a==aspect.to_bits()) {
            return Ok((*certificate, *fallback));
        }
        let mut certificate = self.evaluate_calibration(aspect)?;
        let fallback = certificate.is_none() && self.raster.is_some();
        if let Some(raster) = &self.raster {
            if certificate.is_none() {
                certificate = raster.stock.calibration(&programs::abi(), &raster.words, aspect, -1., 0.)
                    .and_then(|value| value.context("missing stock camera calibration"))
                    .and_then(validate_certificate).map_err(|error| self.diagnostic(error))?;
            }
            if let Some(projection) = &mut certificate { projection[2][0] = 0.; }
        }
        evaluated.aspects.push((aspect.to_bits(),certificate,fallback));
        Ok((certificate, fallback))
    }
    pub(crate) fn diagnostic(&self, error: anyhow::Error) -> anyhow::Error {
        let node = if self.node.is_empty() { "<unnamed camera>".into() } else { format!("camera {:?}", self.node) };
        match self.time {
            Some(time) => anyhow::anyhow!("{node} at sample time {time} s: {error:#}"),
            None => anyhow::anyhow!("{node}: {error:#}"),
        }
    }

    fn evaluate_calibration(&self,aspect:f32)->Result<Certificate> {
        self.program.calibration(&programs::abi(), &self.words, aspect, self.focus, self.time.unwrap_or_default())
            .and_then(|certificate| certificate.map_or(Ok(None), validate_certificate))
            .map_err(|error| self.diagnostic(error))
    }
}

fn validate_certificate(c: [[f32; 4]; 4]) -> Result<Certificate> {
    if c[1][3] == 0. {
        return Ok(None);
    }
    let [screen, clip, aperture, shape] = c;
    let fields = vork_slang::CAMERA_CALIBRATION_FIELDS;
    let check = |field: &str, value: f32, valid, limit: &str| -> Result<()> {
        ensure!(valid, "invalid projective camera calibration: {field} = {value}, expected {limit}");
        Ok(())
    };
    for (field, value) in fields.iter().flatten().zip(c.iter().flatten()) {
        check(field, *value, value.is_finite(), "a finite value")?;
    }
    check(fields[1][3], clip[3], clip[3] == 1., "1 for an enabled certificate")?;
    check(fields[0][0], screen[0], screen[0] > 0., "> 0")?;
    check(fields[0][1], screen[1], screen[1] > 0., "> 0")?;
    check(fields[1][0], clip[0], clip[0] > 0., "> 0 m")?;
    ensure!(clip[1] > clip[0], "invalid projective camera calibration: {} = {}, expected > {} m ({})",
        fields[1][1], clip[1], clip[0], fields[1][0]);
    check(fields[1][2], clip[2], clip[2] == 0. || clip[2] == 1., "0 (persp) or 1 (ortho)")?;
    check(fields[2][0], aperture[0], aperture[0] >= 0., ">= 0 m")?;
    if aperture[0] > 0. {
        check(fields[2][1], aperture[1], aperture[1] > 0., "> 0 m")?;
        check(fields[3][0], shape[0], shape[0] > 0., "> 0")?;
        check(fields[2][2], aperture[2], aperture[2] >= 0. && aperture[2].fract() == 0., "a nonnegative integer")?;
    }
    Ok(Some(c))
}

pub(crate) struct Instance {
    pub standard_camera: bool,
    pub install_identity: vork_slang::InputIdentity,
    pub node: usize,
    pub material: String,
    pub id: u32,
    pub offset: usize,
    pub spectral: bool,
    pub unit_weight: bool,
    pub sensor: bool,
    pub uses_time: bool,
    pub words: Vec<u32>,
    pub program: std::sync::Arc<vork_slang::CameraProgram>,
}
pub(crate) use crate::camera_dispatch_native::Native;

#[derive(Debug)]
pub(crate) struct UnknownCamera(String);

impl std::fmt::Display for UnknownCamera {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.write_str(&self.0) }
}

impl std::error::Error for UnknownCamera {}

/// Validate a call selector before device work. Imported names follow the same
/// conversion as installation, including the selected glTF scene and fallback names.
pub(crate) fn validate_selection(scene: &v2::Scene, base: &Path, name: &str) -> Result<()> {
    validate_selection_in(scene, base, name, &Default::default())
}

pub(crate) fn validate_selection_in(scene: &v2::Scene, base: &Path, name: &str,
    files: &crate::asset_revision::SourceFiles) -> Result<()> {
    use crate::failure::{FailureKind, scene as scene_error};
    anyhow::ensure!(!scene.is_canvas(), anyhow::anyhow!("--set camera requires a 3D view").context(FailureKind::Requires3dScene));

    let mut nodes = Vec::new();
    let mut pending: Vec<_> = scene.nodes.iter().rev().collect();
    while let Some(node) = pending.pop() {
        if !name.is_empty() && node.name == name && matches!(node.kind, NodeKind::Camera { .. }) {
            return Ok(());
        }
        pending.extend(node.children.iter().rev());
        nodes.push(node);
    }

    let _warnings = crate::warnings::Collector::quiet().enter();
    let mut imported = Vec::new();
    for (index, node) in nodes.iter().enumerate() {
        let NodeKind::Asset { file, nodes: overrides, .. } = &node.kind else { continue };
        let path = base.join(file);
        if crate::splats::is_file(&path) { continue; }
        let gltf = crate::import::open_with(&path, || files.source(&path).open_regular()).map_err(scene_error)?;
        let prefix = crate::import::identity::scene_prefix(&node.name, index);
        let names = crate::import::identity::scene_names(&gltf.document, crate::import::fbx::is_file(&path), &prefix)?;
        crate::lights::import(&gltf.document, index, 0, glam::Mat4::IDENTITY, &names, &Default::default(), overrides,
            &mut imported, &mut Default::default()).map_err(scene_error)?;
    }
    let cameras = nodes.into_iter().chain(imported.iter().map(|node| &node.node))
        .filter(|node| !node.name.is_empty() && matches!(node.kind, NodeKind::Camera { .. }))
        .map(|node| node.name.as_str()).collect::<BTreeSet<_>>();
    if !cameras.contains(name) {
        let cameras = if cameras.is_empty() { "(none)".to_owned() } else {
            cameras.iter().map(|name| format!("{name:?}")).collect::<Vec<_>>().join(", ")
        };
        return Err(anyhow::Error::new(UnknownCamera(format!(
            "--set camera: unknown camera {name:?}; scene cameras: {cameras}"
        ))).context(FailureKind::Usage));
    }
    Ok(())
}

pub(crate) fn camera_change<'a>(scene: &v2::Scene, base: &Path, name: Option<&'a str>, validated: bool) -> Result<Option<&'a str>> {
    let Some(name) = name else { return Ok(None); };
    if !validated { validate_selection(scene, base, name)?; }
    Ok((scene.render.camera.as_deref() != Some(name)).then_some(name))
}

pub(crate) fn apply_selection(scene: &mut v2::Scene, base: &Path, name: Option<&str>) -> Result<()> {
    if let Some(name) = camera_change(scene, base, name, false)? {
        scene.render.camera = Some(name.to_owned());
    }
    Ok(())
}

pub(crate) fn default_optics(node: &EvalNode) -> bool {
    matches!(node.node.kind, NodeKind::Camera { material: None, focus_object: None, .. })
}

/// Resolve all possible view cameras once with the same default and cut semantics.
/// Aspects belong to views, not to the camera's position in the node list.
pub(crate) fn views(scene: &v2::Scene, nodes: &[EvalNode], animation: &animation::Plan, initial_time: impl Into<vork_time::Request>, image_order: &[String]) -> BTreeMap<String,Vec<[u32;2]>> {
    views_for_camera(scene, nodes, animation, initial_time, image_order, scene.render.camera.as_deref())
}

pub(crate) fn views_for_camera(scene: &v2::Scene, nodes: &[EvalNode], animation: &animation::Plan,
    initial_time: impl Into<vork_time::Request>, image_order: &[String], camera: Option<&str>) -> BTreeMap<String,Vec<[u32;2]>> {
    let default=nodes.iter().find(|n|matches!(n.node.kind,NodeKind::Camera {..})).map(|n|n.node.name.as_str());
    let start=camera.map(str::to_owned).or_else(||animation.start_camera(&scene.render,initial_time));
    let fallback=start.as_deref().or(default);
    let primary:Vec<_>=animation.camera_names().chain(fallback).collect();
    let mut views:BTreeMap<String,Vec<[u32;2]>>=BTreeMap::new();
    for name in &primary {views.entry((*name).into()).or_default().push(scene.render.camera_film());}
    for image in image_order.iter().filter_map(|name|scene.images[name].render.as_ref()) {
        let names=image.camera.as_deref().or(fallback).into_iter().collect::<Vec<_>>();
        for name in names {views.entry(name.into()).or_default().push(image.resolution);}
    }
    for resolutions in views.values_mut() {resolutions.sort_unstable();resolutions.dedup();}
    views
}

/// Only retain cameras whose static optics can use the same transport without
/// additional admission diagnostics. Other cameras get normal admission when selected.
pub(crate) fn retain_stock_views(r: &Renderer, scene: &v2::Scene, views: &mut BTreeMap<String, Vec<[u32; 2]>>, nodes: &[EvalNode], render: &v2::Render) -> Result<()> {
    if views.len() != 1 { return Ok(()); }
    let selected = views.keys().next().unwrap();
    let candidates: Vec<_> = nodes.iter().enumerate().filter_map(|(index, node)| {
        let NodeKind::Camera { material, focus_object: None } = &node.node.kind else { return None };
        if nodes.get(index + 1).is_some_and(|next| next.parent == Some(index)) { return None; }
        let binding = material.as_ref().and_then(|name| scene.materials.get(name));
        if material.is_some() && !binding.is_some_and(|m| m.program == "std/camera") { return None; }
        Some((&node.node.name, material.as_ref(), binding))
    }).collect();
    if candidates.len() < 2 || !candidates.iter().any(|(name, _, _)| *name == selected) { return Ok(()); }

    let abi = programs::abi();
    let (program, _) = compile_camera(r, &abi, vork_slang::module_source("std/camera").unwrap(), Path::new("std/camera.slang"))?;
    let animated = materials::animated_inputs(scene)?;
    let aspect = render.camera_aspect();
    let mut eligible = Vec::new();
    for (name, material, binding) in candidates {
        if material.is_some_and(|m| animated.contains_key(m)) { continue; }
        let Ok(words) = camera_words(&program, binding) else { continue };
        let Ok(Some(certificate)) = program.calibration(&abi, &words, aspect, -1., 0.)
            .and_then(|value| value.map_or(Ok(None), validate_certificate)) else { continue };
        if render.settings.integrator.is_path() || certificate[2][0] == 0. {
            eligible.push(name);
        }
    }
    if eligible.contains(&selected) {
        for name in eligible { views.entry(name.clone()).or_insert_with(|| vec![render.camera_film()]); }
    }
    Ok(())
}

fn camera_words(program: &vork_slang::CameraProgram, material: Option<&v2::Material>) -> Result<Vec<u32>> {
    let values = material.into_iter().flat_map(|m| &m.inputs)
        .map(|(k,v)| Ok((k.clone(),serde_json::to_value(v)?))).collect::<Result<BTreeMap<_,_>>>()?;
    program.inputs.pack(&values, |name,_| bail!("camera input {name} must be numeric"))
}

pub(crate) fn install(r: &Renderer, scene: &v2::Scene, nodes: &mut [EvalNode], base: &Path, views: &BTreeMap<String,Vec<[u32;2]>>) -> Result<Vec<Instance>> {
    let placements = collect_cameras(scene).into_iter().map(|(index, _, placement)| (index, placement)).collect();
    install_with_analysis(r, scene, nodes, base, views, &placements, |_, _, _, _, _, _, _| Ok(()))
}

fn collect_cameras(scene: &v2::Scene) -> Vec<(usize, &v2::Node, Placement)> {
    fn visit<'a>(nodes: &'a [v2::Node], parent: &str, address: &str, next: &mut usize,
        origins: &BTreeMap<String, Vec<String>>, out: &mut Vec<(usize, &'a v2::Node, Placement)>) {
        for (index, node) in nodes.iter().enumerate() {
            let id = *next;
            *next += 1;
            if !matches!(node.kind, NodeKind::Camera { .. }) && node.children.is_empty() { continue; }
            let address = node_address(address, index);
            if matches!(node.kind, NodeKind::Camera { .. }) {
                out.push((id, node, Placement::new(parent, address.clone(), node, origins)));
            }
            if !node.children.is_empty() {
                visit(&node.children, &node_path(parent, node), &address, next, origins, out);
            }
        }
    }
    let mut cameras = Vec::new();
    let mut next = 0;
    visit(&scene.nodes, "", "", &mut next, &scene.origins, &mut cameras);
    cameras
}

/// Inspect the moving shot before selecting its device. A session view always uses std/camera.
pub(crate) fn budget_ray_camera(scene: &std::sync::Arc<v2::Scene>, base: &Path, time: &vork_time::Request,
    opened: &crate::footage::Opened, suppress_cuts: bool) -> Result<Option<String>> {
    fn matches_camera(node: &v2::Node, selected: Option<&str>) -> bool {
        matches!(node.kind, NodeKind::Camera { .. }) && selected.is_none_or(|name| name == node.name)
    }
    fn selected_camera<'a>(nodes: &'a [v2::Node], selected: Option<&str>) -> Option<&'a v2::Node> {
        nodes.iter().find_map(|node| {
            if matches_camera(node, selected) {
                Some(node)
            } else {
                selected_camera(&node.children, selected)
            }
        })
    }
    let selected = if !suppress_cuts && crate::shot::has_camera_cuts(scene) {
        animation::Plan::compile_in(scene, base, None, opened)?.start_camera(&scene.render, time)
    } else { scene.render.camera.clone() };
    let Some(node) = selected_camera(&scene.nodes, selected.as_deref()) else { return Ok(None) };
    let NodeKind::Camera { material: Some(name), focus_object } = &node.kind else { return Ok(None) };
    let material = &scene.materials[name];
    if material.program == "std/camera" { return Ok(None); }
    let abi = programs::abi();
    let (source, origin, _) = programs::resolve_program_source(scene, base, &material.program, "camera")?;
    let key = programs::stage_key(b"camera-optics-v4", &[], &abi, &source, &origin)?;
    let program = programs::cached_proof(&disk_cache::Store::host_paths(), key,
        &vork_slang::Compiler::discover(), &abi, &source, &origin,
        |compiler| compiler.compile_camera(&abi, &source, &origin, &key.to_hex()[..12]))?;
    let [width, height] = scene.render.camera_film();
    if program.calibration_entry.is_none() { return Ok(Some(node.name.clone())); }
    let mut words = camera_words(&program, Some(material))?;
    if let Some(animation) = programs::InputAnimation::new_in(scene, base, name, &program.inputs, &mut words, opened)? {
        animation.words_request(time, time.numeric()?, &mut words)?;
    }
    let focus = if let Some(target) = focus_object {
        let cpu = crate::ask::evaluation::CpuScene::new(scene.clone(), base, opened.clone(), None)?;
        let index = cpu.nodes.iter().position(|n| matches_camera(&n.node, selected.as_deref()))
            .context("selected focus camera is absent from the sampled world")?;
        let pose = cpu.sample_offset(time, 0.)?;
        crate::targets::focus_distance(pose.worlds[index], pose.worlds[cpu.node(target)?])
    } else {
        -1.
    };
    let certificate = program.calibration(&abi, &words, width as f32 / height as f32, focus, time.numeric()?)?;
    Ok(certificate.map_or(Ok(None), validate_certificate)?.is_none().then(|| node.name.clone()))
}

fn compile_camera(r: &Renderer, abi: &vork_slang::Abi, source: &str, origin: &Path)
    -> Result<(std::sync::Arc<vork_slang::CameraProgram>, vork_slang::InputIdentity)> {
    let key = programs::stage_key(b"camera-optics-v4", &[], abi, source, origin)?;
    let compiler = vork_slang::Compiler::discover();
    let identity = programs::program_identity(&r.disk_cache, &compiler, abi, source, origin)?;
    let program = programs::cached(r, key, &compiler.with_identity(&identity), abi, source, origin,
        |compiler| compiler.compile_camera(abi, source, origin, &key.to_hex()[..12]))?;
    Ok((std::sync::Arc::new(program), identity))
}

fn install_with_analysis(r: &Renderer, scene: &v2::Scene, nodes: &mut [EvalNode], base: &Path, views: &BTreeMap<String,Vec<[u32;2]>>, placements: &BTreeMap<usize, Placement>, mut analyze: impl FnMut(&EvalNode, &Placement, &Instance, &[Option<u32>], f32, bool, bool) -> Result<()>) -> Result<Vec<Instance>> {
    let dynamic=materials::animated_inputs(scene)?;
    let abi=programs::abi();
    let mut result=Vec::new();
    let mut raster_stock = None;
    let approximate = crate::raster_admission::approximates(scene);
    for (node,n) in nodes.iter_mut().enumerate() {
        if n.camera.is_some() || !views.contains_key(&n.node.name) {continue;}
        let NodeKind::Camera {material:name,focus_object}=&n.node.kind else {continue;};
        let default: v2::Material=serde_json::from_value(serde_json::json!({"program":"std/camera"}))?;
        let material=name.as_ref().map_or(&default,|name|&scene.materials[name]);
        let name=name.clone().unwrap_or_default();
        let (source, origin, _) = programs::resolve_program_source(scene, base, &material.program, "camera")?;
        let (program, install_identity) = compile_camera(r, &abi, &source, &origin)?;
        let session_view = n.node.is_session_view();
        let input_error = |error: anyhow::Error| {
            if session_view { error.context("view").context(crate::failure::FailureKind::InvalidView) }
            else { error }
        };
        let words=camera_words(&program, Some(material)).map_err(input_error)?;
        let varying=program.inputs.varying_words(&words,dynamic.get(&name).unwrap_or(&BTreeSet::new()));
        let spectral=program.needs_spectral(&abi,&varying)?;
        let unit_weight=program.unit_weight(&abi,&varying)?;
        let uses_time=program.uses_time(&abi)?;
        let standard_camera = material.program == "std/camera" || vork_slang::module_source("std/camera").is_some_and(|stock| stock == source)
            && program.dependencies.is_empty();
        let stock_calibration=material.program=="std/camera";
        let placement = placements.get(&node).cloned().unwrap_or_else(||
            Placement::new("", node_address("", node), &n.node, &scene.origins));
        let raster = if approximate {
            if raster_stock.is_none() {
                let stock = if stock_calibration { program.clone() } else {
                    compile_camera(r, &abi, vork_slang::module_source("std/camera").expect("stock camera source"),
                        Path::new("std/camera.slang"))?.0
                };
                let words = stock.inputs.pack(&BTreeMap::new(), |_, _| unreachable!("stock camera inputs are numeric"))?;
                raster_stock = Some((stock, words));
            }
            let (stock, words) = raster_stock.as_ref().unwrap();
            Some(RasterOptics { placement: std::sync::Arc::new(placement.clone()), stock: stock.clone(), words: words.clone() })
        } else { None };
        let sensor = program.sensor_entry.is_some();
        let non_rgb_unit_rays = spectral || !unit_weight || sensor;
        n.camera=Some(State {raster, node:n.node.name.as_str().into(),program:program.clone(),standard_camera:stock_calibration,words:words.clone(),offset:0,focus:if focus_object.is_some() {f32::MAX} else {-1.},time:None,evaluated:Default::default()});
        n.dynamic=true;
        let instance = Instance {install_identity,standard_camera,node,material:name.clone(),id:result.len() as u32+1,offset:0,spectral: spectral && !approximate,unit_weight: unit_weight || approximate,sensor: sensor && !approximate,uses_time,words,program};
        // Sampled clones inherit certificates for their actual view aspects.
        for &[w,h] in &views[&n.node.name] {
            let aspect = w as f32/h as f32;
            let state = n.camera.as_ref().unwrap();
            let (certificate, fallback) = state.projection(aspect).map_err(input_error)?;
            analyze(n, &placement, &instance, &varying, aspect, certificate.is_some() && !fallback, non_rgb_unit_rays)?;
        }
        result.push(instance);
    }
    vork_slang::InputIdentity::verify_all(result.iter().map(|camera| &camera.install_identity))?;
    Ok(result)
}

/// Check nominal output samples for optics that can differ from their installed
/// certificates. Use the frame evaluator for cuts, presence, capture aspects,
/// material tracks and object focus.
pub(crate) fn check_samples(scene: &InstalledScene) -> Result<()> {
    let animated = scene.animation.material_inputs();
    let needs_sampling = scene.camera_programs.iter().any(|camera| {
        calibration_varies(camera, &scene.nodes[camera.node], &animated)
    });
    if !needs_sampling && !samples_raster_range(scene) {
        return Ok(());
    }
    let mut samples = scene.animation.samples();
    let mut nodes = crate::values::sample_storage(&scene.nodes);
    let mut worlds = scene.nodes.iter().map(|node| node.world).collect::<Vec<_>>();
    for index in 0..crate::shot::clip_frame_count(&scene.render)? {
        let request = vork_time::Request::Frame(index as u32, scene.render.fps);
        crate::values::sample_frame(scene, request, &mut samples, &mut nodes, &mut worlds)?;
    }
    Ok(())
}

pub(crate) fn calibration_varies(camera: &Instance, node: &EvalNode, animated: &[(String, String)]) -> bool {
    camera.program.calibration_entry.is_some()
        && (camera.uses_time
            || animated.iter().any(|(material, _)| material == &camera.material)
            || matches!(node.node.kind, NodeKind::Camera { focus_object: Some(_), .. }))
}

fn samples_raster_range(scene: &InstalledScene) -> bool {
    let settings = &scene.render.settings;
    if settings.integrator.is_path() || settings.center_lighting { return false; }
    if scene.animation.plays_camera_cuts() { return true; }
    scene.camera_programs.iter().any(|camera| {
        let index = camera.node;
        let node = &scene.nodes[index];
        let primary = index == scene.camera;
        view_resolutions(&scene.scene, &scene.render, &scene.image_order, &node.node.name, primary, primary)
            .next().is_some()
            && (!crate::passes::path::position_at_rest(index, &scene.nodes, &scene.animation, &scene.targets)
                || std::iter::successors(Some(index), |&i| scene.nodes[i].parent)
                    .any(|i| !scene.targets.rig_dependencies[i].is_empty())
                || scene.animation.presence_can_vary(index))
    })
}

/// Only the active output and captures that the output plan actually needs.
pub(crate) fn view_resolutions<'a>(scene: &'a v2::Scene, render: &v2::Render, image_order: &'a [String],
    camera: &'a str, active: bool, fallback: bool) -> impl Iterator<Item = [u32; 2]> + 'a
{
    active.then_some(render.camera_film()).into_iter().chain(image_order.iter()
        .filter_map(|name| scene.images[name].render.as_ref())
        .filter(move |image| image.camera.as_deref().map_or(fallback, |name| name == camera))
        .map(|image| image.resolution))
}

pub(crate) fn admit_raster_range(settings: &v2::Settings, state: &State, certificate: Certificate, eye: Vec3) -> Result<()> {
    if settings.integrator.is_path() || settings.center_lighting { return Ok(()); }
    let Some(certificate) = certificate else { return Ok(()); };
    let [near, _, orthographic, _] = certificate[1];
    if orthographic != 0. { return Ok(()); }
    let coordinate = eye.abs().max_element();
    let spacing = coordinate.next_up() - coordinate;
    // The sampled raster path projects world-space points and reconstructs
    // receivers from f32 clip coordinates. Give the perspective near plane
    // room for the roundoff of the world-to-view subtraction and projection.
    if near <= 4. * spacing {
        let (field, advice) = if spacing >= near {
            ("translation", "move the scene and camera closer to the world origin or increase clip_start")
        } else {
            ("clip_start", "increase the camera's near clip distance")
        };
        return Err(crate::failure::scene(state.diagnostic(anyhow::anyhow!(
            "{field}: sampled raster cannot resolve clip_start = {near} m at this camera position (f32 spacing {spacing} m); {advice}"
        ))));
    }
    Ok(())
}

/// The radius about the camera position that holds every ray origin std/camera
/// (libraries/std/camera.slang) produces under certificate `c` at `resolution`,
/// in camera-axis units. A ray starts at its near-plane point: the position,
/// plus the lens point, plus clip_start times (forward + aim); an orthographic
/// ray starts at the film point pushed clip_start forward. Film coordinates
/// reach the screen edge plus the path film filter's resolved support.
/// Propagated rays start at the lens or film point itself, inside the same ball.
fn origin_radius(c: &[[f32;4];4], film: [u32;2], render: &v2::Render, film_radius: f32) -> f32 {
    // Filter offsets are measured in grid pixels. For a nested view
    // sharing the primary film, the smaller grid bounds both.
    let resolution = if render.preview_film == Some(film) { render.resolution } else { film };
    let [screen, clip, aperture, _] = c;
    let film = |axis: usize| (1. + 2. * film_radius / resolution[axis] as f32 + screen[2 + axis].abs()) / screen[axis];
    let film = film(0).hypot(film(1));
    // The shared raster lens point and this sample's own are each within the aperture.
    let lens = 2. * aperture[0];
    if clip[2] != 0. {lens + film + clip[0]} else {lens + clip[0] * (1. + film + if aperture[0] > 0. {aperture[0] / aperture[1]} else {0.})}
}
/// Balls holding every origin that any sample of any reachable camera can
/// start from, for the life of the install; None when some camera's are not
/// known. A camera is known when it is std/camera with constant inputs, its
/// position is at rest, and an open aperture does not focus on an object (the
/// aim then scales with a distance evaluated each frame). `resolutions` are
/// all view sizes: every camera is bounded at each.
pub(crate) fn origin_balls(instances: &[Instance], nodes: &[EvalNode], animated: &BTreeMap<String,BTreeSet<String>>, resolutions: &[[u32;2]], render: &v2::Render, film_radius: Option<f32>, at_rest: impl Fn(usize)->bool) -> Result<Option<Vec<(Vec3,f32)>>> {
    let Some(film_radius) = film_radius else { return Ok(None); };
    if instances.is_empty() || resolutions.is_empty() {return Ok(None);}
    let mut balls=Vec::new();
    for p in instances {
        let node=&nodes[p.node];
        if !p.standard_camera || animated.contains_key(&p.material) || !at_rest(p.node) {return Ok(None);}
        let state=node.camera.as_ref().context("camera program installed")?;
        let focus_object=matches!(node.node.kind,NodeKind::Camera {focus_object:Some(_),..});
        let mut radius=0_f32;
        for &[w,h] in resolutions {
            let Some(c)=state.calibration(w as f32/h as f32)? else {return Ok(None);};
            if c[2][0]>0. && focus_object {return Ok(None);}
            radius=radius.max(origin_radius(&c,[w,h],render,film_radius));
        }
        // The view frame is orthonormal about the node's world position
        // (values::node_view), so camera-axis units are world units.
        let centre=node.world.w_axis.truncate();
        // f32 evaluation of the origin in the kernel stays far inside this slack.
        let radius=radius*1.001+1e-5*(centre.abs().max_element()+radius);
        if !centre.is_finite() || !radius.is_finite() {return Ok(None);}
        balls.push((centre,radius));
    }
    Ok(Some(balls))
}

pub(crate) fn native(instances: &mut [Instance]) -> Native {
    let standard_camera = !instances.is_empty() && instances.iter().all(|camera| camera.standard_camera);
    // Imported cameras join the table after the first install. Assign IDs from
    // the complete set before generating either dispatch representation.
    for (index, camera) in instances.iter_mut().enumerate() {
        camera.id = if standard_camera { 1 } else { index as u32+1 };
    }
    let programs = if standard_camera { &instances[..1] } else { &instances[..] };
    let mut native=crate::camera_dispatch_native::generate(&programs::abi(),programs.iter().map(|i|(i.id,i.program.as_ref())));
    native.inputs = instances.iter().map(|camera| camera.install_identity.clone()).collect();
    native.standard_camera=standard_camera;
    if !standard_camera {
        native.units = instances.iter().map(|camera| {
            let mut unit = crate::camera_dispatch_native::generate(&programs::abi(), [(1, camera.program.as_ref())]);
            unit.inputs.push(camera.install_identity.clone());
            std::sync::Arc::new(unit)
        }).collect();
    }
    native
}

pub(crate) fn selection(scene: &InstalledScene, node: usize, state: &EvalNode, aspect: f32) -> [u32;4] {
    let state=state.camera.as_ref().expect("camera program installed");
    if state.raster.is_some() { return [0; 4]; }
    let uncalibrated=state.calibration(aspect).expect("validated calibration").is_none();
    scene.camera_programs.iter().find(|p|p.node==node).map_or([0;4],|p|[p.id,p.offset as u32,u32::from(p.spectral || scene.spectral)|(u32::from(uncalibrated)<<1)|(u32::from(p.sensor)<<2)|(u32::from(!p.standard_camera)<<3)|(u32::from(!p.unit_weight)<<4)|(u32::from(scene.dispersion_only && !p.spectral)<<5),state.focus.to_bits()])
}

pub(crate) struct CameraTransport {
    pub uncalibrated: bool,
    pub reasons: Vec<(&'static str, String)>,
}

/// Views inherit transport settings. Check every reachable aspect before choosing transport.
pub(crate) fn transport(r: &Renderer, scene: &v2::Scene, base: &Path, initial_time: impl Into<vork_time::Request>, opened: &crate::footage::Opened, image_order: &[String], suppress_camera_cuts: bool) -> Result<CameraTransport> {
    let mut placements = BTreeMap::new();
    let mut nodes = Vec::new();
    for (_, node, placement) in collect_cameras(scene) {
        placements.insert(nodes.len(), placement);
        nodes.push(EvalNode { node: node.without_children(), camera: None, parent: None,
            world: Mat4::IDENTITY, dynamic: false, embedded: None });
    }
    let mut animation=animation::Plan::compile_in(scene,base,None,opened)?;
    if suppress_camera_cuts { animation.suppress_camera_cuts(); }
    let views=views(scene,&nodes,&animation,initial_time,image_order);
    let mut uncalibrated=false;
    let check_aperture = !scene.render.settings.integrator.is_path();
    let mut reasons=Vec::new();
    install_with_analysis(r,scene,&mut nodes,base,&views,&placements,|node,placement,p,varying,aspect,calibrated,non_rgb_unit_rays| {
        let name = placement.label();
        if non_rgb_unit_rays {
            if scene.render.settings.approximate_path_looks && check_aperture {
                crate::raster_admission::warn_node("camera sensor, spectral or ray-weight programs", placement, "drawn with RGB unit-weight rays");
            } else { reasons.push(("camera sensor, spectral or ray-weight programs", name.clone())); }
        }
        let state=node.camera.as_ref().unwrap();
        if !calibrated {
            if scene.render.settings.approximate_path_looks && check_aperture {
                crate::raster_admission::warn_camera_fallback(placement, None);
            } else {
                uncalibrated=true;
                reasons.push(("cameras without a projective calibration", name));
            }
        } else if check_aperture {
            let focus=if matches!(node.node.kind,NodeKind::Camera {focus_object:Some(_),..}) {None} else {Some(state.focus)};
            if p.program.aperture_possible(&programs::abi(),varying,aspect,focus)? {
                if scene.render.settings.approximate_path_looks {
                    crate::raster_admission::warn_node("physical aperture", placement, "rendered as a pinhole");
                } else {
                    reasons.push(("a physical aperture outside previs", name));
                }
            }
        }
        Ok(())
    })?;
    Ok(CameraTransport { uncalibrated, reasons })
}

pub(crate) fn spectral_materials(r: &Renderer, scene: &v2::Scene, base: &Path, stages: &BTreeMap<String, programs::Stages>, bindings: &BTreeSet<String>) -> Result<Vec<String>> {
    Ok(spectral_requirements(r,scene,base,stages,bindings)?.into_iter().map(|(name,_)|name).collect())
}

/// Only material instances reachable from geometry enter transport. An unused
/// program declaration cannot select spectra. Inputs use the same varying-word
/// mask as the material compiler; unknown values conservatively retain effects.
pub(crate) fn spectral_requirements(r: &Renderer, scene: &v2::Scene, base: &Path, stages: &BTreeMap<String, programs::Stages>, bindings: &BTreeSet<String>) -> Result<Vec<(String,vork_slang::SpectralRequirement)>> {
    use vork_slang::SpectralRequirement::{Camera, DispersiveInterface, Rgb};
    let dynamic=materials::animated_inputs(scene)?;
    let abi=programs::abi();
    let names: Vec<_> = bindings.iter().cloned().collect();
    // Keep nested results in key order: speculative workers must not change
    // serial error precedence or the first positive spectral proof.
    let analyzed = programs::parallel_map(&names, |name| Ok((|| -> Result<vork_slang::SpectralRequirement> {
        let medium=stages.get(name).is_none_or(|s|s.medium);
        let surface=stages.get(name).is_some_and(|s|s.surface);
        let material=&scene.materials[name];
        let varying=dynamic.get(name).cloned().unwrap_or_default();
        if material.implementation() == vork_scene::v2::MaterialImplementation::OpenPbr {
            return Ok(if materials::openpbr_spectral(material, &varying) { DispersiveInterface } else { Rgb });
        }
        if let Some(graph) = &material.graph {
            let graph = graph.lower(&format!("materials.{name}.graph"), &scene.images).map_err(anyhow::Error::msg)?;
            return Ok(if graph.dispersive { DispersiveInterface } else { Rgb });
        }
        let surface_source = programs::SurfaceSource::material(material);
        let compiler = surface_source.compiler(scene, &vork_slang::Compiler::discover())?;
        let (source, origin) = surface_source.source(scene, base)?;
        if medium {
            let key = programs::stage_key(b"spectral-surface-v1", b"medium", &abi, &source, &origin)?;
            let tag = key.to_hex();
            let program = programs::cached(r, key, &vork_slang::Compiler::discover(),
                &abi, &source, &origin,
                |compiler| compiler.compile_medium(&abi, &source, &origin, &tag[..12]))?;
            let values=material.inputs.iter().map(|(k,v)|Ok((k.clone(),serde_json::to_value(v)?))).collect::<Result<BTreeMap<_,_>>>()?;
            if program.needs_spectral(&abi,&program.inputs.effect_words(&values,&varying)?)? {return Ok(Camera);}
            if !surface {return Ok(Rgb);}
        }
        let program=programs::compile_shared(r,&compiler,&abi,&source,&origin)?;
        let values=programs::input_values(material)?;
        Ok(program.effect_probe_shared()?.spectral_requirement(&program.inputs.effect_words(&values,&varying)?))
    })()))?;
    names.into_iter().zip(analyzed).filter_map(|(name, spectral)| spectral.map(|yes| (yes != Rgb).then_some((name,yes))).transpose()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    fn read_image(name: &str) -> Value {
        json!({"material":{"program":{"source":"struct Inputs { Image src; }; float4 composite(CompositeContext c, Inputs i) { return compositor_sample(i.src,c.uv); }"},
            "inputs":{"src":{"image":name}}}})
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang"]
    fn aperture_admission_across_session_devices_and_check() -> Result<()> {
        let dir=tempfile::tempdir()?;
        let path=dir.path().join("camera.json");
        let mut doc=json!({"version":2,"render":{"camera":"main","resolution":[8,8]},
            "images":{"lens_view":{"render":{"camera":"lens","resolution":[8,8]}}},
            "nodes":[{"type":"camera","name":"main"},{"type":"camera","name":"lens",
                "material":{"program":"std/camera","inputs":{"use_dof":true}}}]});
        let profile=vork_scene::Profile::load("std/draft")?;
        let load=|doc:&Value,profile:&vork_scene::Profile| -> Result<v2::Scene> {
            std::fs::write(&path,serde_json::to_vec(doc)?)?;
            load_with_settings_in(&path,profile.resolve(&Default::default())?,None,&Default::default())
        };
        let minimal=Renderer::providing(None,DeviceNeeds::default())?;
        assert!(!minimal.device.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY));
        minimal.install(load(&doc,&profile)?,dir.path())?;
        doc["composition"]=json!({"space":"3d","compositor":[read_image("lens_view")]});
        let direct=load(&doc,&profile)?;
        minimal.install(direct.clone(),dir.path())?;
        let retained=Renderer::providing(Some(minimal),DeviceNeeds::ALL)?;
        let retained=Renderer::providing(Some(retained),DeviceNeeds::default())?;
        assert!(retained.device.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY));
        retained.install(direct,dir.path())?;
        Renderer::check(&path,&profile,false)?;
        doc["images"]["relay"]=json!({"render":{"camera":"main","resolution":[8,8]},
            "composition":{"compositor":[read_image("lens_view")]}});
        doc["composition"]["compositor"]=json!([read_image("relay")]);
        let transitive=load(&doc,&vork_scene::Profile::load("std/final")?)?;
        retained.install(transitive,dir.path())?;
        let previs=retained.install(load(&doc,&vork_scene::Profile::load("std/previs")?)?,dir.path())?;
        assert!(!previs.plan.effects.path);
        Ok(())
    }

    fn camera_needs_path(r: &Renderer, scene: &v2::Scene) -> Result<bool> {
        let options=InstallOptions::default();
        let outputs=compositor::output_plan(r,scene,Path::new("."),&options)?;
        let findings=transport(r,scene,Path::new("."),0.,&options.opened,&outputs.image_order,options.suppress_camera_cuts)?;
        Ok(!findings.reasons.is_empty())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn aperture_refinement_respects_views_and_world_transport() -> Result<()> {
        let r = crate::test_renderer()?;
        let base:v2::Scene=v2::from_test_value(json!({"version":2,
            "render":{"camera":"main","resolution":[8,8]},
            "materials":{"fog":{"program":{"source":include_str!("../../vork-scene/tests/fixtures/medium.slang")},"inputs":{"height_falloff":0.05}}},
            "nodes":[{"type":"camera","name":"main"},
                {"type":"camera","name":"lens","material":{"program":"std/camera","inputs":{"use_dof":true}}}]}))?;
        assert!(!camera_needs_path(&r,&base)?);
        let mut active=base.clone();active.render.camera=Some("lens".into());
        assert!(camera_needs_path(&r,&active)?);
        let mut world=base.clone();world.render.camera=Some("lens".into());
        world.nodes.push(v2::from_test_value(json!({"type":"light","shape":"environment","medium":"fog"}))?);
        assert!(camera_needs_path(&r,&world)?);
        let mut capture=base.clone();capture.images.insert("view".into(),v2::from_test_value(json!({"render":{"camera":"lens"}}))?);
        assert!(!camera_needs_path(&r,&capture)?);
        let mut cuts=base;cuts.animation=v2::from_test_value(json!([{"tracks":[{"path":["render","camera"],"keys":[[0,"main"],[1,"lens"]]}]}]))?;
        assert!(camera_needs_path(&r,&cuts)?);
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn aperture_refinement_covers_clock_and_capture_aspect() -> Result<()> {
        let r = crate::test_renderer()?;
        for (condition,capture,expected) in [("time>0.5",false,true),("aspect<1.",false,false),("aspect<1.",true,true),("false",true,false)] {
            let source=include_str!("../../../libraries/std/camera.slang")
                .replace("i.use_dof && !ortho",condition);
            let mut doc=json!({"version":2,
                "render":{"resolution":[16,8],"camera":"lens"},
                "programs":{"lens":{"source":source}},
                "nodes":[{"type":"camera","name":"lens","material":{"program":"lens"}}]});
            if capture {
                doc["images"]=json!({"portrait":{"render":{"camera":"lens","resolution":[8,16]}}});
                doc["composition"]=json!({"space":"3d","compositor":[read_image("portrait")]});
            }
            let scene=v2::from_test_value(doc)?;
            assert_eq!(camera_needs_path(&r,&scene)?,expected,"{condition}, capture={capture}");
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU, OIDN and pinned Slang; set VORK_GPU_TESTS=1"]
    fn raster_camera_denoises_like_its_rgb_pinhole() -> Result<()> {
        let renderer = crate::test_renderer()?;
        let source = r#"
            struct Inputs {};
            CameraRay camera(CameraContext c, Inputs i) {
                CameraRay ray;
                ray.origin = c.origin;
                ray.direction = c.forward;
                ray.t_min = .1;
                ray.t_max = 1000.;
                ray.wavelength_scale = 0.8;
                ray.weight = 2.;
                return ray;
            }
            float3 sensor(SensorContext c, Inputs i) { return float3(1., 0., 0.); }
        "#;
        let mut doc = scene(source, false);
        doc["materials"]["test"] = json!({"inputs":{"base_weight":0,"specular_weight":0,
            "emission_color":[0.7,0.3,0.1],"emission_luminance":1}});
        doc["nodes"][0].as_object_mut().unwrap().remove("material");
        doc["render"]["resolution"] = json!([48, 32]);
        doc["buffers"]["p"]["data"] = json!([[-0.4,-0.4,-2],[0.4,-0.4,-2],[0,0.4,-2]]);
        let profile = vork_scene::Profile::load("std/previs")?;
        let render = |doc: Value| -> Result<_> {
            let mut scene: Scene = v2::from_test_value(doc)?;
            let overrides = json!({"denoise":true,"samples":4});
            scene.apply_settings(profile.resolve(overrides.as_object().unwrap())?)?;
            let mut installed = renderer.install(scene, Path::new("."))?;
            let mut slot = installed.create_frame_slot(&renderer, ReadbackPrecision::Float)?;
            let denoiser = slot.view.post.denoiser.as_ref().context("expected active OIDN denoiser")?;
            assert!(!denoiser.spectral && denoiser.use_guides, "effective RGB unit-weight optics retain guides");
            Ok(installed.render_frame(&renderer, &mut slot, 0.)?.linear_rgba.unwrap())
        };
        let rgb = render(doc.clone())?;
        doc["materials"]["optics"] = json!({"program":"test"});
        doc["nodes"][0]["material"] = json!("optics");
        crate::test_linear::assert_linear_eq(&rgb, &render(doc)?);
        Ok(())
    }

    fn scene(source: &str, medium: bool) -> Value {
        let mut value=json!({"version":2,
            "composition":{"space":"3d","view":{"program":"std/standard","inputs":{}}},"render":{"dither":false,"resolution":[16,16],"background":[0,0,0]},
            "programs":{"test":{"source":source}},
            "materials":{"test":{"program":"test"},"black":{"inputs":{"base_weight":0,"specular_weight":0}}},
            "buffers":{"p":{"type":"vec3","data":[[-10,-10,-2],[10,-10,-2],[0,10,-2]]}},
            "geometry":{"g":{"attributes":{"POSITION":"p"}}},
            "nodes":[{"type":"camera","material":{"program":"std/camera","inputs":{"projection":"ortho","ortho_scale":1,"clip_start":0.01}}},
                {"type":"mesh","geometry":"g","materials":["test"]}]});
        if medium {
            value["nodes"][1]["materials"]=json!(["black"]);
            value["nodes"].as_array_mut().unwrap().push(json!({"type":"light","shape":"environment","energy":0,"medium":"test"}));
        }
        value
    }

    fn render(r: &Renderer, value: Value, spectral: bool, path: bool) -> Result<[f32;3]> {
        let mut scene: v2::Scene=vork_scene::v2::from_test_value(value)?;
        scene.render.settings=vork_scene::v2::from_test_value(json!({"integrator":if path {"path"} else {"raster"},"samples":32,"denoiser":null}))?;
        let installed=r.install(scene,Path::new("."))?;
        assert_eq!(installed.spectral,spectral,"wavelength output dependency must select transport");
        let mut slot=installed.create_frame_slot(r,ReadbackPrecision::Float)?;
        slot.submit_outputs(&installed,r,0.,ReadbackOutputs {float:FloatOutputs {color:true,..Default::default()},..Default::default()})?;
        let pixels=slot.collect(r)?.linear_rgba.context("linear readback")?;
        let mut mean=[0.;3];
        for p in &pixels {for c in 0..3 {assert!(p[c].is_finite(),"nonfinite radiance: {p:?}");mean[c]+=p[c]/pixels.len() as f32;}}
        Ok(mean)
    }

    #[test]
    fn sampled_calibration_retains_only_its_true_input_values()->Result<()> {
        let program=std::sync::Arc::new(vork_slang::Compiler::discover().compile_camera(&programs::abi(),
            "struct Inputs {float gain=2.;}; CameraRay camera(CameraContext c,Inputs i){CameraRay r;r.origin=c.origin;r.direction=c.forward;r.t_min=.1;r.t_max=1000.;return r;} CameraCalibration camera_calibration(float aspect,float focus,float time,Inputs i){CameraCalibration c;c.screen=float4(i.gain/aspect,i.gain,time,0.);c.clip=float4(.1,1000.,0.,1.);c.aperture=float4(.1,focus,0.,0.);return c;}",
            Path::new("sampled-calibration.slang"),"sampledcalibration")?);
        let words=program.inputs.pack(&Default::default(),|_,_|unreachable!())?;
        let mut state=State {raster: None, node:"test_camera".into(),program,standard_camera:false,words,offset:0,focus:10.,time:None,evaluated:Default::default()};
        let first=state.calibration(1.)?.unwrap();
        assert_eq!(first[0],[2.,2.,0.,0.]);
        assert_eq!(state.calibration(1.)?,Some(first));
        assert_eq!(state.evaluated.0.lock().unwrap().aspects.len(),1);
        assert_eq!(state.calibration(2.)?.unwrap()[0],[1.,2.,0.,0.]);
        assert_eq!(state.evaluated.0.lock().unwrap().aspects.len(),2);
        let original=state.clone();
        state.time=Some(3.);state.focus=20.;
        state.words=state.program.inputs.pack(&BTreeMap::from([("gain".into(),json!(4.))]),|_,_|unreachable!())?;
        let changed=state.calibration(2.)?.unwrap();
        assert_eq!(changed[0],[2.,4.,3.,0.]);assert_eq!(changed[2][1],20.);
        assert_eq!(state.evaluated.0.lock().unwrap().aspects.len(),1);
        assert_eq!(original.calibration(1.)?,Some(first));
        Ok(())
    }

    #[test]
    fn budget_camera_follows_the_selected_lens() -> Result<()> {
        let source = "struct Inputs {}; CameraRay camera(CameraContext c, Inputs i){CameraRay r;r.origin=c.origin;r.direction=c.forward;r.t_min=.1;r.t_max=1000.;return r;}";
        let scene = v2::from_test_value(json!({"version":2,"render":{"resolution":[8,8]},
            "programs":{"ray":{"source":source}},"materials":{"ray":{"program":"ray"}},
            "nodes":[{"type":"camera","name":"stock"},{"type":"node","name":"rig","children":[{"type":"camera","name":"custom","material":"ray"}]}],
            "animation":[{"tracks":[{"path":["render","camera"],"keys":[[0,"stock"],[1,"custom"]]}]}]}))?;
        let base = Path::new(".");
        let scene = std::sync::Arc::new(scene);
        let opened = Default::default();
        assert_eq!(budget_ray_camera(&scene, base, &0.0.into(), &opened, false)?, None);
        assert_eq!(budget_ray_camera(&scene, base, &1.0.into(), &opened, false)?.as_deref(), Some("custom"));
        assert_eq!(budget_ray_camera(&scene, base, &1.0.into(), &opened, true)?, None);
        Ok(())
    }

    #[test]
    fn budget_camera_samples_focus_in_world_space() -> Result<()> {
        let source = r#"
            struct Inputs {};
            CameraRay camera(CameraContext c, Inputs i) {
                float2 film = c.uv * float2(2., -2.) + float2(-1., 1.);
                CameraRay r;
                r.origin = c.origin;
                r.direction = normalize(c.forward + film.x * c.right + film.y * c.up);
                r.t_min = .1;
                r.t_max = 1000.;
                return r;
            }
            CameraCalibration camera_calibration(float aspect, float focus, float time, Inputs i) {
                CameraCalibration c = (CameraCalibration)0;
                c.screen = float4(1., 1., 0., 0.);
                c.clip = float4(.1, 1000., 0., focus > 10. ? 1. : 0.);
                return c;
            }"#;
        let scene = v2::from_test_value(json!({"version":2,"render":{"resolution":[16,8]},
            "programs":{"lens":{"source":source}},"materials":{"lens":{"program":"lens"}},
            "nodes":[{"type":"camera","name":"cam","material":"lens","focus_object":"subject"},
                {"type":"node","name":"rig","children":[{"type":"node","name":"subject","translation":[0,0,-2]}]}],
            "animation":[{"tracks":[{"path":["nodes","rig","translation"],"keys":[[0,[0,0,0]],[1,[0,0,-20]]]}]}]}))?;
        let scene = std::sync::Arc::new(scene);
        let opened = Default::default();
        assert_eq!(budget_ray_camera(&scene, Path::new("."), &0.0.into(), &opened, false)?.as_deref(), Some("cam"));
        assert_eq!(budget_ray_camera(&scene, Path::new("."), &1.0.into(), &opened, false)?, None);
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn only_reachable_camera_programs_need_path_transport() -> Result<()> {
        let r = crate::test_renderer()?;
        let source="struct Inputs {}; CameraRay camera(CameraContext c,Inputs i){CameraRay r;r.origin=c.origin;r.direction=c.forward;r.t_min=.1;r.t_max=1000.;return r;}";
        let base=json!({"version":2,"render":{"resolution":[8,8],"camera":"ordinary"},
            "programs":{"custom":{"source":source}},"materials":{"custom":{"program":"custom"}},
            "nodes":[{"type":"camera","name":"ordinary"},{"type":"camera","name":"custom","material":"custom"}]});
        for (selected,cut,capture,calibrated,path) in [("ordinary",false,false,false,false),("custom",false,false,false,true),("ordinary",true,false,false,true),("ordinary",false,true,false,true),("custom",false,false,true,false)] {
            let mut value=base.clone();value["render"]["camera"]=json!(selected);
            if calibrated {value["programs"]["custom"]["source"]=json!(vork_slang::module_source("std/camera").unwrap());}
            if cut {value["animation"]=json!([{"tracks":[{"path":["render","camera"],"keys":[[0,"ordinary"],[1,"custom"]]}]}]);}
            if capture {value["composition"]=json!({"space":"3d","compositor":[read_image("capture")]});value["images"]=json!({"capture":{"render":{"camera":"custom","resolution":[8,8]}}});}
            // A reachable uncalibrated camera makes a raster request refuse; path renders it.
            let scene:v2::Scene=v2::from_test_value(value)?;
            let installed=match r.install(scene.clone(),Path::new(".")) {
                Ok(installed) => {assert!(!path,"selected={selected},cut={cut},capture={capture}: raster must refuse");installed}
                Err(error) => {
                    assert!(path && crate::failure::raster_refused(&error),"selected={selected},cut={cut},capture={capture}: {error:#}");
                    let mut scene=scene;
                    scene.render.settings=vork_scene::v2::from_test_value(json!({"integrator":"path","denoiser":null}))?;
                    r.install(scene,Path::new("."))?
                }
            };
            assert_eq!(installed.plan.effects.implicit,path);
            if path && !crate::proofs::Group::Coverage.disabled() {
                assert_eq!(installed.pipelines.shader.native_triangle_closest(), crate::plan::EffectPlan::hardware_metal_rt(&r),
                    "uncalibrated cameras need control passes but add no geometric primitives");
            }
            let mut slot=installed.create_frame_slot(&r,ReadbackPrecision::Float)?;
            slot.submit_outputs(&installed,&r,0.,ReadbackOutputs {float:FloatOutputs {color:true,..Default::default()},..Default::default()})?;
            assert!(slot.collect(&r)?.linear_rgba.unwrap().iter().flatten().all(|v|v.is_finite()));
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn installation_validates_only_reachable_camera_aspects() -> Result<()> {
        let r = crate::test_renderer()?;
        let source="struct Inputs {}; CameraRay camera(CameraContext c,Inputs i){CameraRay r;r.origin=c.origin;r.direction=c.forward;r.t_min=.1;r.t_max=1000.;return r;} CameraCalibration camera_calibration(float aspect,float focus,float time,Inputs i){CameraCalibration c;c.screen=float4(aspect==2. && time<1.?1.:-1.,1.,0.,0.);c.clip=float4(.1,1000.,0.,1.);return c;}";
        let base=json!({"version":2,"render":{"resolution":[8,8],"camera":"main"},
            "programs":{"aspect":{"source":source}},"materials":{"aspect":{"program":"aspect"}},
            "buffers":{"p":{"type":"vec3","data":[[0,0,-2],[0,1,-2]]},"w":{"type":"f32","data":[0.2,0.2]},"c":{"type":"u32","data":[2]}},
            "geometry":{"hair":{"topology":"curves","curve_vertex_counts":"c","widths":"w","attributes":{"POSITION":"p"}}},
            "nodes":[{"type":"camera","name":"main"},{"type":"camera","name":"capture","material":"aspect"},{"type":"mesh","geometry":"hair"}]});
        let unused=r.install(v2::from_test_value(base.clone())?,Path::new("."))?;
        assert_eq!(unused.camera_programs.len(),1);
        assert!(unused.nodes.iter().find(|n|n.node.name=="capture").unwrap().camera.is_none());
        let mut capture=base.clone();
        capture["images"]=json!({"view":{"render":{"camera":"capture","resolution":[16,8]}}});
        capture["composition"]=json!({"space":"3d","compositor":[read_image("view")]});
        // Exercise installation directly, before curve sizing or any sampled view
        // can populate the retained certificate. No primary-aspect prerequisite.
        let input:v2::Scene=v2::from_test_value(capture.clone())?;
        let mut nodes=input.nodes.iter().map(|node|EvalNode {node:node.clone(),camera:None,parent:None,world:Mat4::IDENTITY,dynamic:false,embedded:None}).collect::<Vec<_>>();
        let animation=animation::Plan::compile(&input,Path::new("."))?;
        let selected=views(&input,&nodes,&animation,0.,&["view".into()]);
        install(&r,&input,&mut nodes,Path::new("."),&selected)?;
        assert_eq!(nodes[1].camera.as_ref().unwrap().evaluated.0.lock().unwrap().aspects.iter().map(|(aspect,_,_)|*aspect).collect::<Vec<_>>(),vec![2f32.to_bits()]);
        let installed=r.install(v2::from_test_value(capture.clone())?,Path::new("."))?;
        assert_eq!(installed.camera_programs.len(),2);
        let mut slot=installed.create_frame_slot(&r,ReadbackPrecision::Float)?;
        slot.submit_outputs(&installed,&r,0.,ReadbackOutputs {float:FloatOutputs {color:true,..Default::default()},..Default::default()})?;
        assert!(slot.collect(&r)?.linear_rgba.unwrap().iter().flatten().all(|v|v.is_finite()));
        assert!(slot.submit_outputs(&installed,&r,1.,ReadbackOutputs {float:FloatOutputs {color:true,..Default::default()},..Default::default()}).is_err(),"a later selected sample must still reject invalid calibration");
        capture["images"]["view"]["render"]["resolution"]=json!([8,8]);
        assert!(r.install(v2::from_test_value(capture)?,Path::new(".")).err().context("selected invalid capture accepted")?.to_string().contains("invalid projective camera calibration"));
        let mut inherited=base.clone();
        inherited["render"]["resolution"]=json!([16,8]);
        inherited["images"]=json!({"view":{"render":{"resolution":[8,8]}}});
        inherited["composition"]=json!({"space":"3d","compositor":[read_image("view")]});
        inherited["animation"]=json!([{"tracks":[{"path":["render","camera"],"keys":[[0,"main"],[1,"capture"]]}]}]);
        r.install(v2::from_test_value(inherited)?,Path::new("."))?;
        let mut selected=base;selected["render"]["camera"]=json!("capture");
        assert!(r.install(v2::from_test_value(selected)?,Path::new(".")).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn dispersion_outside_the_view_preserves_single_sample_rgb() -> Result<()> {
        let r = crate::test_renderer()?;
        let mut scene: v2::Scene = v2::from_test_value(json!({
            "version":2, "render":{"resolution":[8,8]},
            "buffers":{"p":{"type":"vec3","data":[[-1,-1,-2],[1,-1,-2],[0,1,-2]]}},
            "geometry":{"tile":{"attributes":{"POSITION":"p"}}},
            "nodes":[{"type":"camera"},
                {"type":"light","shape":"environment","energy":1,"color":[1,1,1]},
                {"type":"mesh","translation":[1000,0,0],"geometry":"tile",
                 "materials":[{"inputs":{"transmission_weight":1,"transmission_dispersion_scale":0.3}}]}]
        }))?;
        scene.render.settings=v2::from_test_value(json!({"integrator":"path","samples":1,"denoiser":null}))?;
        let installed=r.install(scene,Path::new("."))?;
        assert!(installed.dispersion_only);
        let mut slot=installed.create_frame_slot(&r,ReadbackPrecision::Float)?;
        slot.submit_outputs(&installed,&r,0.,ReadbackOutputs {float:FloatOutputs {color:true,..Default::default()},..Default::default()})?;
        for pixel in slot.collect(&r)?.linear_rgba.context("RGB environment readback")? {
            assert!(pixel[0]>0. && (pixel[0]-pixel[1]).abs()<1e-5 && (pixel[1]-pixel[2]).abs()<1e-5,
                "a path missing the dispersive tile acquired chroma: {pixel:?}");
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn signed_spectral_samples_preserve_a_white_environment() -> Result<()> {
        let r = crate::test_renderer()?;
        for composite in [false,true] {
            let mut input:crate::Scene=serde_json::from_value(json!({"version":2,
                "render":{"resolution":[8,8]},
                "programs":{
                    "sensor":{"source":"struct Inputs {}; CameraRay camera(CameraContext c,Inputs i){CameraRay r;r.origin=c.origin;r.direction=c.forward;r.t_min=.1;r.t_max=1000.;return r;} float3 sensor(SensorContext c,Inputs i){return float3(c.wavelength>0.?1.:0.);}"},
                    "copy":{"source":"struct Inputs {Image source;}; float4 composite(CompositeContext c,Inputs i){return compositor_load(i.source,int2(c.uv*c.size));}"}},
                "materials":{"sensor":{"program":"sensor"},"copy":{"program":"copy","inputs":{"source":{"channel":"color"}}}},
                "nodes":[{"type":"camera","material":"sensor"},
                    {"type":"light","shape":"environment","energy":1,"color":[1,1,1]}]}))?;
            if composite {*input.compositor_mut()=serde_json::from_value(json!(["copy"]))?;}
            input.render.settings=serde_json::from_value(json!({"integrator":"path","samples":4096,"denoiser":null}))?;
            let installed=r.install(input,Path::new("."))?;
            assert!(installed.camera_programs[0].spectral);
            let mut slot=installed.create_frame_slot(&r,ReadbackPrecision::Float)?;
            slot.submit_outputs(&installed,&r,0.,ReadbackOutputs {float:FloatOutputs {color:true,..Default::default()},..Default::default()})?;
            let pixels=slot.collect(&r)?.linear_rgba.context("white spectral readback")?;
            let mean:Vec<_>=(0..3).map(|c|pixels.iter().map(|p|p[c]).sum::<f32>()/pixels.len() as f32).collect();
            for c in 0..3 {assert!((mean[c]-1.).abs()<0.01,"signed spectral white, composite={composite}: {mean:?}");}
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn spectral_cutout_filters_the_restored_wavelength() -> Result<()> {
        let r = crate::test_renderer()?;
        let mut cutout = scene("struct Inputs {}; Closure surface(ShadingContext c,Inputs i){Closure s=unlit(float3(1.));s.geometry_opacity=c.wavelength>580. ? 1.:0.;return s;}", false);
        cutout["nodes"].as_array_mut().unwrap().push(json!({"type":"mesh","geometry":"g","materials":["black"],"translation":[0,0,-1]}));
        let actual = render(&r, cutout, true, true)?;
        let reference = render(&r, scene("struct Inputs {}; Closure surface(ShadingContext c,Inputs i){return unlit(float3(c.wavelength>580. ? 1.:0.));}", false), true, true)?;
        assert!(reference[0] > 0.4, "missing long-wave reference {reference:?}");
        for c in 0..3 {
            assert!((actual[c]-reference[c]).abs()<0.025, "cutout {actual:?}, spectral emitter {reference:?}");
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn spectral_emitter_surface_and_medium_receive_path_wavelength() -> Result<()> {
        let r = crate::test_renderer()?;
        // A zero/unset context makes these black. No camera/sensor program is
        // present: the authored output dependency must select spectral path transport.
        let sources=[
            ("struct Inputs {}; Closure surface(ShadingContext c,Inputs i) {return unlit(float3(c.wavelength>=380. && c.wavelength<=780. ? 1.:0.));}",false),
            ("struct Inputs {}; Closure surface(ShadingContext c,Inputs i) {return unlit(float3(c.wavelength>=380. && c.wavelength<=780. ? 1.:0.));}",false),
            ("struct Inputs {}; MediumCoefficients medium(MediumContext c,Inputs i) {MediumCoefficients m;m.emission=float3(c.wavelength>=380. && c.wavelength<=780. ? 1.:0.);return m;}",true),
        ];
        for (source,medium) in sources {
            let mean=render(&r,scene(source,medium),true,true)?;
            // Select the same spectral path for a wavelength-independent
            // reference through its sensor, without assuming a white calibration.
            let mut reference=scene(&source.replace("c.wavelength>=380. && c.wavelength<=780. ? 1.:0.","1."),medium);
            reference["programs"]["sensor"]=json!({"source":"struct Inputs {}; CameraRay camera(CameraContext c,Inputs i) {CameraRay r;r.origin=c.origin+(c.uv.x-.5)*c.right+(.5-c.uv.y)*c.up;r.direction=c.forward;r.t_min=.01;r.t_max=1000.;return r;} float3 sensor(SensorContext c,Inputs i) {return float3(c.wavelength>=380. && c.wavelength<=780. ? 1.:0.);}"});
            reference["materials"]["sensor"]=json!({"program":"sensor"});
            reference["nodes"][0]["material"]=json!("sensor");
            let reference=render(&r,reference,false,true)?;
            eprintln!("spectral medium={medium}: {mean:?}, reference {reference:?}");
            for c in 0..3 {assert!(mean[c]>0.1 && (mean[c]-reference[c]).abs()<0.02*reference[c],"missing scene wavelength: {mean:?}, reference {reference:?}");}
        }
        // A short-wave emitter must also retain its spectral shape rather than
        // receiving one fixed representative wavelength for the whole image.
        let blue="struct Inputs {}; Closure surface(ShadingContext c,Inputs i) {return unlit(float3(c.wavelength<500. ? 1.:0.));}";
        let mean=render(&r,scene(blue,false),true,true)?;
        assert!(mean[2]>0.3 && mean[2]>3.*mean[0] && mean[2]>3.*mean[1],"spectral emission lost its band: {mean:?}");
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn unused_emitter_wavelength_keeps_rgb_in_raster_and_path() -> Result<()> {
        let r = crate::test_renderer()?;
        // Both surface and source are constant RGB even though the source reads
        // wavelength. This also compiles emission dispatch outside path kernels.
        let source="struct Inputs {}; Closure surface(ShadingContext c,Inputs i) {float unused=c.wavelength;return unlit(float3(.25));}";
        for path in [false,true] {
            let mean=render(&r,scene(source,false),false,path)?;
            for channel in mean {assert!((channel-0.25).abs()<0.001,"RGB radiance changed: {mean:?}");}
        }
        Ok(())
    }
}

#[cfg(test)]
mod calibration_validation_tests {
    use super::*;
    #[test]
    fn animated_projection_bounds_use_widest_cone_and_largest_aperture() -> Result<()> {
        use serde_json::json;
        let inputs = json!({
            "lens": 50., "shift": [0.25, -0.125], "clip_start": 0.25,
            "use_dof": true, "aperture_fstop": 4., "focus_distance": 10.
        });
        let scene: v2::Scene = v2::from_test_value(json!({
            "version": 2,
            "nodes": [{"type": "camera", "name": "zoom", "material": "lens"}],
            "materials": {"lens": {"program": "std/camera", "inputs": inputs}},
            "animation": [{"tracks": [
                {"path": ["materials", "lens", "inputs", "lens"], "keys": [[0, 20.], [1, 80.]]},
                {"path": ["materials", "lens", "inputs", "aperture_fstop"], "keys": [[0, 1.], [1, 4.]]},
                {"path": ["materials", "lens", "inputs", "focus_distance"], "keys": [[0, 2.], [1, 10.]]}
            ]}]
        }))?;
        let program = std::sync::Arc::new(vork_slang::Compiler::discover().compile_camera(
            &programs::abi(),
            include_str!("../../../libraries/std/camera.slang"),
            Path::new("std/camera.slang"),
            "animatedprojectionbounds",
        )?);
        let words = program.inputs.pack(&serde_json::from_value(inputs)?, |_, _| unreachable!())?;
        let node = EvalNode {
            node: scene.nodes[0].clone(),
            camera: Some(State {
                node: "zoom".into(),
                program,
                standard_camera: true,
                raster: None,
                words,
                offset: 0,
                focus: -1.,
                time: None,
                evaluated: Default::default(),
            }),
            parent: None,
            world: Mat4::IDENTITY,
            dynamic: false,
            embedded: None,
        };
        let animation = animation::Plan::compile(&scene, Path::new("."))?;
        let bounds = ProjectionEnvelope::new(&node, &animation, &animation.material_inputs())?
            .context("missing camera envelope")?
            .bounds([800, 400])?
            .context("missing projection bounds")?;
        assert!(!bounds.needs_screen_fallback);
        assert!(!bounds.orthographic);
        assert_eq!(bounds.near, 0.25);
        assert_eq!(bounds.focus_depth, 2.);
        // A 36 mm horizontal fit gives an 18 mm vertical span at 2:1.
        assert!((bounds.pixels_per_unit - 400. * 80. / 18.).abs() < 0.001);
        assert!((bounds.aperture_radius - 0.04).abs() < 1e-6);
        // At 20 mm the shifted horizontal and vertical slopes are 1.35 and 0.675.
        // The aperture adds 0.04 * (1/0.25 + 1/2) to both slopes.
        let expected = (1. + (1.35_f32 + 0.18).powi(2) + (0.675_f32 + 0.18).powi(2)).sqrt();
        assert!((bounds.cone_secant(bounds.focus_depth) - expected).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn invalid_projective_camera_calibration_is_refused() -> Result<()> {
        use serde_json::json;
        // Compile the standard optics as an authored camera with an unrelated name.
        let program = std::sync::Arc::new(vork_slang::Compiler::discover().compile_camera(
            &programs::abi(),
            include_str!("../../../libraries/std/camera.slang"),
            Path::new("authored-lens.slang"),
            "authoredlens",
        )?);
        for (inputs, focus, message) in [
            (json!({"lens": -1}), -1., "lens = -1, expected > 0 mm"),
            (json!({"sensor_width": 0}), -1., "sensor_width = 0, expected > 0 mm"),
            (json!({"sensor_height": 0}), -1., "sensor_height = 0, expected > 0 mm"),
            (json!({"ortho_scale": 0}), -1., "ortho_scale = 0, expected > 0 m"),
            (json!({"use_dof": true, "projection": "ortho"}), -1.,
                "projection = 1, expected 0 (persp) when use_dof is true"),
            (json!({"use_dof": true, "focus_distance": -2}), -1.,
                "focus_distance = -2, expected > 0 m"),
            (json!({"use_dof": true}), 0., "focus_object depth = 0, expected > 0 m"),
            (json!({"use_dof": true, "aperture_fstop": 0}), -1.,
                "aperture_fstop = 0, expected > 0"),
            (json!({"use_dof": true, "aperture_blades": 2}), -1.,
                "aperture_blades = 2, expected 0 or 3 through 16"),
            (json!({"use_dof": true, "aperture_ratio": 101}), -1.,
                "aperture_ratio = 101, expected 0.01 through 100"),
            (json!({"clip_start": -1}), -1., "clip_start = -1, expected > 0 m"),
            (json!({"clip_end": 0}), -1., "clip_end = 0, expected > 0.1 m (clip_start)"),
        ] {
            let words = program.inputs.pack(&serde_json::from_value(inputs)?, |_, _| unreachable!())?;
            let state = State {raster: None, node: "hero".into(), program: program.clone(), standard_camera: false, words, offset: 0, focus, time: None, evaluated: Default::default()};
            assert_eq!(
                state.calibration(1.).unwrap_err().to_string(),
                format!("camera \"hero\": invalid projective camera calibration: {message}"),
            );
        }
        // 1 mm is below both the default focal length and the near clip plane.
        for (inputs, focus) in [
            (json!({"use_dof": true, "focus_distance": 0.001}), -1.),
            (json!({"use_dof": true}), 0.001),
        ] {
            let words = program.inputs.pack(&serde_json::from_value(inputs)?, |_, _| unreachable!())?;
            let state = State {raster: None, node: "hero".into(), program: program.clone(), standard_camera: false, words, offset: 0, focus, time: None, evaluated: Default::default()};
            let calibration = state.calibration(1.)?.context("macro calibration missing")?;
            assert!(calibration[2][0] > 0.);
            assert_eq!(calibration[2][1], 0.001);
        }
        Ok(())
    }

    #[test]
    fn nonfinite_certificate_refusal_names_the_field() {
        let mut certificate = [[0.; 4]; 4];
        certificate[1][3] = 1.;
        certificate[0][2] = f32::INFINITY;
        assert_eq!(validate_certificate(certificate).unwrap_err().to_string(),
            "invalid projective camera calibration: screen.z = inf, expected a finite value");
    }

    #[test]
    fn authored_certificate_refusals_name_the_field_and_limit() -> Result<()> {
        let source = r#"
            struct Inputs {};
            CameraRay camera(CameraContext ctx, Inputs i) {
                CameraRay ray;
                ray.origin = ctx.origin;
                ray.direction = ctx.forward;
                return ray;
            }
            CameraCalibration camera_calibration(float aspect, float focus, float time, Inputs i) {
                CameraCalibration c;
                c.screen = float4(1., 1., 0., 0.);
                c.clip = float4(0.1, 1000., 0., 1.);
                c.aperture = float4(0.01, 10., 0., 0.);
                if (time == 1.) c.clip.w = -1.;
                if (time == 2.) c.screen.x = 0.;
                if (time == 3.) c.screen.y = -1.;
                if (time == 4.) c.clip.z = 2.;
                if (time == 5.) c.aperture.x = -1.;
                if (time == 6.) c.aperture.y = 0.;
                if (time == 7.) c.shape.x = -1.;
                if (time == 8.) c.aperture.z = 0.5;
                if (time == 9.) c.status = CameraCalibrationStatus(99);
                return c;
            }
        "#;
        let abi = programs::abi();
        let program = std::sync::Arc::new(vork_slang::Compiler::discover().compile_camera(
            &abi, source, Path::new("authored-certificate.slang"), "authoredcertificate",
        )?);
        let words = program.inputs.pack(&Default::default(), |_, _| unreachable!())?;
        let mut state = State {raster: None, node: "rig".into(), program, standard_camera: false, words, offset: 0, focus: -1., time: None, evaluated: Default::default()};
        assert!(state.calibration(1.)?.is_some());
        for (index, message) in [
            "calibration enabled = -1, expected 1 for an enabled certificate",
            "screen.x = 0, expected > 0",
            "screen.y = -1, expected > 0",
            "projection = 2, expected 0 (persp) or 1 (ortho)",
            "aperture radius = -1, expected >= 0 m",
            "focus depth = 0, expected > 0 m",
            "aperture_ratio = -1, expected > 0",
            "aperture_blades = 0.5, expected a nonnegative integer",
            "status = 99, expected a known CameraCalibrationStatus",
        ].iter().enumerate() {
            let time = (index + 1) as f32;
            state.time = Some(time);
            assert_eq!(state.calibration(1.).unwrap_err().to_string(),
                format!("camera \"rig\" at sample time {time} s: invalid projective camera calibration: {message}"));
        }
        Ok(())
    }

    #[test]
    fn scene_check_validates_static_and_sampled_calibration() -> Result<()> {
        use serde_json::json;
        let folder = tempfile::tempdir()?;
        let path = folder.path().join("focus.json");
        let profile = vork_scene::Profile::parse("camera-validation", br#"{"version":2,"base":"std/previs"}"#)?;
        let check = |doc: &serde_json::Value| -> Result<()> {
            std::fs::write(&path, serde_json::to_vec(doc)?)?;
            Renderer::check(&path, &profile, false)
        };
        let mut scene = json!({
            "version": 2,
            "render": {"resolution": [8, 8], "fps": 4, "duration": 1},
            "materials": {"optics": {"program": "std/camera", "inputs": {
                "lens": 45, "use_dof": true, "focus_distance": 0.034
            }}},
            "nodes": [{"type": "camera", "name": "firefly", "material": "optics"}]
        });
        check(&scene)?;
        scene["materials"]["optics"]["inputs"]["focus_distance"] = json!(-0.034);
        let err = check(&scene).unwrap_err();
        assert!(format!("{err:#}").contains(
            "camera \"firefly\": invalid projective camera calibration: focus_distance = -0.034, expected > 0 m"
        ), "{err:#}");

        scene["materials"]["optics"]["inputs"]["focus_distance"] = json!(0.1);
        scene["animation"] = json!([{"tracks": [{
            "path": ["materials", "optics", "inputs", "focus_distance"], "keys": [[0, 0.1], [0.5, 0.034]]
        }]}]);
        check(&scene)?;
        scene["animation"][0]["tracks"][0]["keys"][1][1] = json!(-0.034);
        let err = check(&scene).unwrap_err();
        assert!(format!("{err:#}").contains(
            "camera \"firefly\" at sample time 0.5 s: invalid projective camera calibration: focus_distance = -0.034, expected > 0 m"
        ), "{err:#}");
        scene.as_object_mut().unwrap().remove("animation");
        scene["programs"] = json!({"custom": {"source": r#"
            struct Inputs {};
            CameraRay camera(CameraContext ctx, Inputs i) {
                CameraRay ray;
                ray.origin = ctx.origin;
                ray.direction = ctx.forward;
                ray.t_min = 0.1;
                ray.t_max = 1000.;
                return ray;
            }
            CameraCalibration camera_calibration(float aspect, float focus, float time, Inputs i) {
                CameraCalibration c;
                c.screen = float4(1., 1., 0., 0.);
                c.clip = float4(0.1, 1000., 0., time < 0.5 ? 1. : 0.);
                return c;
            }
        "#}});
        scene["materials"]["optics"] = json!({"program": "custom"});
        let camera = scene["nodes"][0].clone();
        scene["nodes"] = json!([{"type":"node","name":"rig","children":[camera]}]);
        let collector = crate::warnings::Collector::quiet();
        let _scope = collector.enter();
        check(&scene)?;
        let warnings = collector.snapshot();
        let fallback: Vec<_> = warnings.iter()
            .filter(|w| w.requested["feature"] == "camera without a projective calibration").collect();
        assert_eq!(fallback.len(), 1, "{warnings:?}");
        assert_eq!(fallback[0].requested["node"], "rig/firefly");
        assert_eq!(fallback[0].requested["address"], "nodes[0].children[0]");
        assert!(fallback[0].dropped.contains("at sample time 0.5 s: drawn with a standard perspective lens"));

        // Where approximation is disabled, the very same certificate still needs
        // calibrated raster optics. Malformed enabled certificates failed above.
        let mut settings = profile.resolve(&Default::default())?;
        settings.approximate_path_looks = false;
        let strict = crate::load_with_settings(&path, settings, None)?;
        let renderer = pollster::block_on(Renderer::create(DeviceNeeds::ALL, crate::DeviceMode::Noop(crate::NoopWork::Check { shaders: false })))?;
        let installed = renderer.install(strict, folder.path())?;
        let err = check_samples(&installed).unwrap_err();
        assert!(format!("{err:#}").contains(
            "camera \"firefly\" at sample time 0.5 s: invalid projective camera calibration: clip.w = 0 (disabled), expected 1 for raster transport"
        ), "{err:#}");
        Ok(())
    }

    #[test]
    fn audit69_camera_fallback_warnings_keep_placement_identity() -> Result<()> {
        use serde_json::json;
        if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") { return Ok(()); }
        let r = Renderer::new()?;
        let source = "struct Inputs {}; CameraRay camera(CameraContext c, Inputs i) {CameraRay r;r.origin=c.origin;r.direction=c.forward;r.t_min=.1;r.t_max=10.;return r;}";
        let mut document = json!({"version":2,
            "programs":{"custom":{"source":source}},
            "materials":{"custom":{"program":"custom"}},
            "nodes":[{"type":"node","name":"rig","children":[
                {"type":"camera","name":"hero","material":"custom"},
                {"type":"camera","material":"custom"},
                {"type":"camera","material":"custom"}]}]
        });
        for (named, expected) in [
            (true, vec![("rig/hero", "nodes[0].children[0]")]),
            (false, vec![
                ("an unnamed camera under `rig`", "nodes[0].children[0]"),
                ("an unnamed camera under `rig`", "nodes[0].children[1]"),
            ]),
        ] {
            document["render"] = json!({"resolution":[16,16],"camera":"hero"});
            // At zero cut weight the view uses the default unnamed camera.
            if !named {
                document["render"].as_object_mut().unwrap().remove("camera");
                document["animation"] = json!([{"weight":0,"tracks":[{"path":["render","camera"],"keys":[[0,"hero"]]}]}]);
                document["nodes"][0]["children"].as_array_mut().unwrap().rotate_left(1);
                document["nodes"][0]["children"][2].as_object_mut().unwrap().remove("material");
            }
            let mut scene = crate::test_scene(document.clone(), Path::new("."))?;
            let profile = vork_scene::Profile::load("std/previs")?;
            scene.apply_settings(profile.resolve(&Default::default())?)?;
            let collector = warnings::Collector::quiet();
            let _scope = collector.enter();
            let opened = crate::footage::Opened::default();
            transport(&r, &scene, Path::new("."), 0., &opened, &[], false)?;
            let warnings = collector.snapshot();
            assert_eq!(warnings.len(), expected.len(), "{warnings:?}");
            for (warning, (label, address)) in warnings.iter().zip(expected) {
                assert!(warning.requested["node"].as_str().unwrap().starts_with(label), "{warning:?}");
                assert_eq!(warning.requested["address"], address);
            }
        }
        Ok(())
    }

    #[test]
    fn sampled_calibration_status_can_depend_on_time() -> Result<()> {
        let source = r#"
            struct Inputs {};
            CameraRay camera(CameraContext ctx, Inputs i) {
                CameraRay ray;
                ray.origin = ctx.origin;
                ray.direction = ctx.forward;
                return ray;
            }
            CameraCalibration camera_calibration(float aspect, float focus, float time, Inputs i) {
                CameraCalibration c;
                if (time > 0.) c.status = CameraCalibrationStatus.Lens;
                c.invalid_value = -1.;
                return c;
            }
        "#;
        let abi = programs::abi();
        let program = std::sync::Arc::new(vork_slang::Compiler::discover().compile_camera(
            &abi, source, Path::new("timed-lens.slang"), "timedlens",
        )?);
        assert!(program.uses_time(&abi)?);
        let words = program.inputs.pack(&Default::default(), |_, _| unreachable!())?;
        let mut state = State {raster: None, node: "hero".into(), program, standard_camera: false, words, offset: 0, focus: -1., time: None, evaluated: Default::default()};
        assert!(state.calibration(1.)?.is_none());
        state.time = Some(1.);
        assert_eq!(state.calibration(1.).unwrap_err().to_string(),
            "camera \"hero\" at sample time 1 s: invalid projective camera calibration: lens = -1, expected > 0 mm");
        Ok(())
    }
}

#[cfg(test)]
mod origin_tests {
    use super::origin_radius;

    #[test]
    fn wide_filter_covers_orthographic_ray_inside_edge_solid() {
        let calibration = [[1., 1., 0., 0.], [0.01, 100., 1., 0.], [0.; 4], [0.; 4]];
        // A 2x2 film spans [-1,1]. The last pixel centre is (0.5,0.5).
        // A (+3,+3) pixel offset within radius 4 starts inside this solid.
        use crate::passes::path::{camera_exterior, PathSolid};
        use glam::Vec3;
        let lo = Vec3::new(3.4, 3.4, -0.1);
        let hi = Vec3::new(3.6, 3.6, 0.);
        let solid = PathSolid { lo, hi, row: 0, contact_bounds: (lo, hi), surface_clearance: None, shadow_bounds: None, rest_bounds: Some((lo, hi)), error_bound: 0.0 };
        let origin = Vec3::new(3.5, 3.5, -0.01);
        assert!(origin.cmpge(lo).all() && origin.cmple(hi).all());
        for (support, exterior) in [(1.5, true), (4., false)] {
            let mut render = super::v2::Render { resolution: [2,2], ..Default::default() };
            let radius = origin_radius(&calibration, [2, 2], &render, support);
            render.preview_film = Some([8, 8]);
            let preview = origin_radius(&calibration, [8, 8], &render, support);
            assert_eq!(camera_exterior(std::slice::from_ref(&solid), Some(&[(Vec3::ZERO, preview)])), exterior);
            assert_eq!(camera_exterior(std::slice::from_ref(&solid), Some(&[(Vec3::ZERO, radius)])), exterior);
        }
    }
}
