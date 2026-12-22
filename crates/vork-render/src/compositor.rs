//! Ordered image graphs. Each entry can retain its result for later image inputs.
use super::*;
use vork_scene::v2::{CompositeEntry, CompositeReads};
use vork_slang::{Compiler, CompositeProgram};
mod images;
mod canvas;
pub(crate) use canvas::{CanvasGraph, CanvasGraphPrograms};
#[derive(Clone, Copy)]
pub(crate) enum Normalization {
    None,
    Frame,
}
impl Normalization {
    fn first(self, first: bool) -> Self {
        if first { self } else { Self::None }
    }
}
pub(crate) struct Program {
    compiled: CompositeProgram,
    reads: vork_scene::v2::CompositeReads,
    pub(crate) install_identity: vork_slang::InputIdentity,
    words: wgpu::Buffer,
    input_words: Vec<u32>,
    animation: Option<programs::InputAnimation>,
    channels: Vec<String>,
    slots: std::collections::BTreeMap<String, u32>,
}
/// Scene producers reached by a requested final image or control plane.
#[derive(Clone, Copy, Default)]
pub(crate) struct Dependencies {
    pub color: bool,
    pub beauty: bool,
    pub depth: bool,
    pub ids: bool,
    pub normals: bool,
    pub motion: bool,
    pub vector: bool,
    pub aovs: bool,
    pub aov_output: bool,
    pub light_groups: bool,
    pub noisy_image: bool,
    pub crypto: bool,
    pub lighting_layers: bool,
    pub variance: bool,
    pub denoise_guides: bool,
    pub world_normal: bool,
    pub uv: bool,
    pub ao: bool,
    pub material_index: bool,
    pub sample_count: bool,
    pub mist: bool,
    pub lobe_colors: bool,
    pub position: bool,
    pub extra_guides: bool,
    pub coverage: bool,
    pub catcher: bool,
    pub images: bool,
}
impl Dependencies {
    pub fn surface_passes(self) -> bool {
        self.mist || self.world_normal || self.uv || self.ao || self.lobe_colors
            || self.material_index || self.position
    }
    pub fn path_passes(self) -> bool {
        self.sample_count || self.position || self.requires_fixed_sampling()
    }
    pub fn requires_fixed_sampling(&self) -> bool {
        self.lighting_layers || self.variance || self.denoise_guides || self.extra_guides
            || self.mist || self.world_normal || self.uv || self.ao || self.lobe_colors
    }
    /// Clay keeps its centre-lighting policy. Four subpixel visibility rays
    /// are the minimum for the opt-in matte, independently of the light budget.
    pub fn visibility_samples(self, settings: &vork_scene::v2::Settings, samples: u32) -> u32 {
        if self.coverage && settings.center_lighting { samples.max(4) } else { samples }
    }

    pub fn controls(self) -> bool {self.depth || self.ids || self.normals || self.motion}
    pub fn resources(self) -> Vec<&'static str> {
        let mut reads=Vec::new();
        for (enabled,name) in [(self.beauty,"linear sample accumulation"),(self.depth,"resolved depth"),(self.ids,"resolved IDs"),(self.normals,"resolved normals"),(self.motion,"resolved motion"),(self.aovs,"AOV resolved"),(self.light_groups,"light groups"),(self.coverage,"raster coverage"),(self.catcher,"catcher radiance sums"),(self.images,"render images")] {
            if enabled {reads.push(name);}
        }
        reads
    }
}
impl Program {
    pub(crate) fn reads_input(&self,name:&str)->bool {self.slots.get(name).is_some_and(|&slot|self.reads(slot))}
    fn reads(&self, slot:u32) -> bool {self.compiled.image_reads.as_ref().is_none_or(|reads|reads.contains(&slot))}
}
/// Walk the ordered image DAG backwards, following previous and named edges.
/// A replacement root kills its previous image, including unread earlier entries.
pub(crate) fn dependencies(programs: &std::collections::HashMap<String, Program>, names: &[CompositeEntry]) -> (Dependencies, Vec<Option<usize>>) {
    dependencies_from(names, |name| &programs[name].reads)
}

fn dependencies_from<'a>(
    names: &[CompositeEntry], reads: impl Fn(&str) -> &'a CompositeReads,
) -> (Dependencies, Vec<Option<usize>>) {
    let mut result = Dependencies { color: true, ..Default::default() };
    let (last_reader, previous) = vork_scene::v2::trace_compositor(names, reads, |channel| {
        match channel {
            "color" => result.beauty = true,
            "noisy_image" => {
                result.beauty = true;
                result.noisy_image = true;
            }
            "depth" => result.depth = true,
            "object_index" => result.ids = true,
            "object_index_coverage" => result.coverage = true,
            c if c.starts_with("coverage_ids:") => result.coverage = true,
            c if c.starts_with("coverage_aov:") => {
                result.coverage = true;
                result.aovs = true;
            }
            "view_normal" => result.normals = true,
            "motion" => result.motion = true,
            "shadow_catcher" => result.catcher = true,
            c if c.starts_with("aov:") => result.aovs = true,
            c if c.starts_with("lightgroup:") => result.light_groups = true,
            c if c.starts_with("image:") => result.images = true,
            _ => (),
        }
    });
    result.beauty |= previous;
    (result, last_reader)
}

pub(crate) fn coverage_reads(programs: &std::collections::HashMap<String,Program>, names: &[CompositeEntry]) -> std::collections::BTreeSet<String> {
    let mut channels = std::collections::BTreeSet::new();
    vork_scene::v2::trace_compositor(names, |name| &programs[name].reads, |channel| {
        if channel == "object_index_coverage" || channel.starts_with("coverage_ids:") || channel.starts_with("coverage_aov:") {
            channels.insert(channel.to_owned());
        }
    });
    channels
}

pub(crate) fn light_group_reads(programs: &std::collections::HashMap<String, Program>, names: &[CompositeEntry]) -> std::collections::BTreeSet<String> {
    let mut groups = std::collections::BTreeSet::new();
    vork_scene::v2::trace_compositor(names, |name| &programs[name].reads, |channel| {
        if let Some(group) = channel.strip_prefix("lightgroup:") {
            groups.insert(group.to_owned());
        }
    });
    groups
}

pub(crate) fn image_reads(programs:&std::collections::HashMap<String,Program>, names:&[vork_scene::v2::CompositeEntry]) -> std::collections::BTreeSet<String> {
    vork_scene::v2::sampled_compositor_images(names, |name| &programs[name].reads)
}
/// Close the cross-view DAG as well as each view's compositor DAG. Unread
/// render-image bindings never install captures or reserve their scene work.
fn image_plan<'a>(
    scene: &Scene, proof: impl Fn(&str) -> &'a CompositeReads + Copy, mut main: Dependencies,
) -> Result<(Dependencies, Vec<String>)> {
    let reads = |names: &[CompositeEntry], root: Option<&str>, d: Dependencies| {
        let mut reads = if d.color { vork_scene::v2::sampled_compositor_images(names, proof) } else { Default::default() };
        // Transport can read off-subtree surfaces through seed publications.
        // Keep their bound captures whenever a view consumes scene radiance.
        if d.beauty || d.controls() || d.coverage || d.aovs || d.catcher || d.light_groups || d.noisy_image || d.path_passes() {
            reads.extend(scene.image_reads(if d.beauty || d.aovs || d.catcher || d.light_groups || d.noisy_image || d.path_passes() {None} else {root}));
        }
        reads
    };
    let mut needed=reads(scene.compositor(),scene.render.root.as_deref(),main);
    let mut visited=std::collections::BTreeSet::new();
    while let Some(name)=needed.iter().find(|name|!visited.contains(*name)).cloned() {
        visited.insert(name.clone());
        let Some((image,render))=scene.images.get(&name).and_then(|i|i.render.as_ref().map(|render|(i,render))) else {continue;};
        let (mut d,_)=dependencies_from(image.compositor(),proof);
        let input_reads=reads(image.compositor(),render.root.as_deref(),d);
        d.images=input_reads.iter().any(|name|scene.images.get(name).is_some_and(|i|i.render.is_some()));
        needed.extend(input_reads);
        main.color |= d.color;main.beauty |= d.beauty;main.depth |= d.depth;main.ids |= d.ids;
        main.normals |= d.normals;main.motion |= d.motion;main.aovs |= d.aovs;main.light_groups |= d.light_groups;main.noisy_image |= d.noisy_image;main.coverage |= d.coverage;main.catcher |= d.catcher;
    }
    let order:Vec<_>=scene.image_order(None)?.into_iter().filter(|name|needed.contains(name)).collect();
    main.images=!order.is_empty();
    Ok((main,order))
}

pub(crate) struct OutputPlan {
    pub programs: std::collections::HashMap<String, Program>,
    pub output_dependencies: Dependencies,
    pub allocation_dependencies: Dependencies,
    pub image_order: Vec<String>,
}

pub(crate) fn output_plan(r: &Renderer, scene: &Scene, base: &Path, options: &InstallOptions) -> Result<OutputPlan> {
    let programs = install(r, scene, base, &options.opened)?;
    let (output_dependencies, allocation_dependencies, image_order) =
        output_dependencies(scene, options, |name| &programs[name].reads)?;
    ensure!(!scene.render.settings.integrator.is_path() || !allocation_dependencies.coverage, "compositor coverage requires raster camera visibility; select std/final or std/previs");
    ensure!(scene.render.settings.integrator.is_path() || !allocation_dependencies.light_groups, "light groups require std/path; the selected profile cannot attribute light to sources yet");
    Ok(OutputPlan { programs, output_dependencies, allocation_dependencies, image_order })
}

fn output_dependencies<'a>(
    scene: &Scene, options: &InstallOptions, proof: impl Fn(&str) -> &'a CompositeReads + Copy,
) -> Result<(Dependencies, Dependencies, Vec<String>)> {
    let readback = options.readback;
    let (mut output_dependencies, _) = dependencies_from(scene.compositor(), proof);
    if !options.gpu_color && !readback.color && !readback.color16 && !readback.float.color {output_dependencies=Default::default();}
    output_dependencies.depth |= readback.depth_ids || readback.float.depth;
    output_dependencies.ids |= readback.depth_ids || readback.path_passes.material_index;
    output_dependencies.normals |= readback.normals || readback.float.normals;
    output_dependencies.vector = readback.path_passes.vector;
    output_dependencies.motion |= readback.motion || readback.float.motion || readback.path_passes.vector;
    output_dependencies.aov_output = readback.aovs && !scene.render.aovs.is_empty();
    output_dependencies.aovs |= output_dependencies.aov_output;
    output_dependencies.light_groups |= readback.light_groups && !options.light_groups.is_empty();
    output_dependencies.crypto |= readback.cryptomatte && !options.cryptomatte.is_empty();
    output_dependencies.lighting_layers |= readback.path_passes.lighting;
    output_dependencies.variance |= readback.path_passes.variance;
    output_dependencies.denoise_guides |= readback.path_passes.denoise_guides;
    output_dependencies.lobe_colors |= readback.path_passes.lobe_colors;
    output_dependencies.material_index |= readback.path_passes.material_index;
    output_dependencies.sample_count |= readback.path_passes.sample_count;
    output_dependencies.mist |= readback.path_passes.mist;
    output_dependencies.ao |= readback.path_passes.ao;
    output_dependencies.uv |= readback.path_passes.uv;
    output_dependencies.world_normal |= readback.path_passes.world_normal;
    output_dependencies.position |= readback.path_passes.position;
    output_dependencies.extra_guides |= readback.path_passes.extra_guides;
    output_dependencies.noisy_image |= readback.float.noisy_image;
    output_dependencies.beauty |= readback.float.noisy_image;
    output_dependencies.catcher |= readback.aovs && crate::catcher::has_catchers(scene);
    // Captures retain their own scene producers. File images need no scene passes.
    output_dependencies.images &= scene.images.values().any(|i|i.render.is_some());
    let (allocation_dependencies, image_order) = image_plan(scene, proof, output_dependencies)?;
    Ok((output_dependencies, allocation_dependencies, image_order))
}

/// Animated words belong to a recorded view/ring slot; the common change tracker
/// copies each sample immediately before the work that consumes it.
pub(crate) struct FrameInputs {
    buffers: std::collections::HashMap<String, wgpu::Buffer>,
}
impl FrameInputs {
    pub(crate) fn new(programs: &std::collections::HashMap<String, Program>, r: &Renderer, names: &[vork_scene::v2::CompositeEntry]) -> Self {
        let buffers = names.iter().filter_map(|name| {
            let program = &programs[name.material()];
            program.animation.as_ref()?;
            Some((name.material().clone(), init(&r.device, "animated compositor inputs",
                bytemuck::cast_slice(&program.input_words),
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST)))
        }).collect();
        Self { buffers }
    }
    /// A world's inputs at a sample's time.
    pub(crate) fn upload(&self, s: &InstalledScene, time: f32, changes: &mut crate::values::ChangeTracker) -> Result<()> {
        self.publish(&s.compositor, changes, |animation, words| { animation.words(time, words); Ok(()) })
    }
    /// Each animated program's words as `sample` evaluates them, published through the change tracker: a
    /// world's at a sample's time, a canvas's at its frame's exact instant.
    fn publish(&self, programs: &std::collections::HashMap<String, Program>, changes: &mut crate::values::ChangeTracker,
        mut sample: impl FnMut(&programs::InputAnimation, &mut [u32]) -> Result<()>) -> Result<()> {
        for (name, buffer) in &self.buffers {
            let program = &programs[name];
            let mut words = program.input_words.clone();
            sample(program.animation.as_ref().expect("an animated program"), &mut words)?;
            changes.upload(buffer, 0, bytemuck::cast_slice(&words));
        }
        Ok(())
    }
}
/// Enable producers independently of the user's file/readback channels.
pub(crate) fn channel_flags(s: &InstalledScene, names: &[vork_scene::v2::CompositeEntry]) -> u32 {
    use vork_slang::registry::{COMPOSITOR_IDS, COMPOSITOR_MOTION, COMPOSITOR_SURFACE};
    let (reads, _) = dependencies(&s.compositor, names);
    (u32::from(reads.depth || reads.normals) * COMPOSITOR_SURFACE)
        | (u32::from(reads.ids) * COMPOSITOR_IDS)
        | (u32::from(reads.motion) * COMPOSITOR_MOTION)
}

struct BufferSlice {
    buffer: wgpu::Buffer,
    offset: u64,
    size: u64,
}

/// Live GPU targets read by the main compositor (and shadow catchers) that must
/// be preserved across the sequence denoiser's sliding window.
pub(crate) struct SequenceTargets {
    textures: Vec<wgpu::Texture>,
    capture_ids: Vec<usize>,
    buffers: Vec<BufferSlice>,
}

impl SequenceTargets {
    pub(crate) fn new(
        s: &InstalledScene,
        deps: Dependencies,
        targets: &crate::view::Targets,
        post: &crate::passes::resolve::Resources,
        size: [u32; 2],
    ) -> Option<Self> {
        let mut textures = Vec::new();
        let mut capture_ids = Vec::new();
        let mut buffers = Vec::new();

        if deps.depth {
            textures.push(targets.post_depth.texture().clone());
        }
        if deps.ids {
            textures.push(targets.post_ids.texture().clone());
        }
        if deps.normals {
            textures.push(targets.post_normals.texture().clone());
        }
        if deps.motion {
            textures.push(targets.post_motion.texture().clone());
        }
        if deps.images {
            let reads = image_reads(&s.compositor, &s.render.compositor);
            for (id, entry) in s.graph.views.entries.iter().enumerate() {
                if let crate::views::ViewKind::Image { name, render } = &entry.kind
                    && reads.contains(name)
                {
                    textures.push(render.texture().clone());
                    capture_ids.push(id);
                }
            }
        }
        if deps.aovs {
            buffers.push(BufferSlice {
                buffer: targets.aov_values.clone(),
                offset: 0,
                size: targets.aov_values.size(),
            });
        }
        if deps.catcher || (s.has_catchers && deps.beauty) {
            buffers.push(BufferSlice {
                buffer: targets.catcher.clone(),
                offset: 0,
                size: targets.catcher.size(),
            });
        }
        if deps.noisy_image
            && let Some(noisy) = &post.noisy_accumulation
        {
            buffers.push(BufferSlice {
                buffer: noisy.clone(),
                offset: 0,
                size: noisy.size(),
            });
        }
        if deps.light_groups
            && let Some(base) = post.planes.light_group_base
            && post.planes.light_group_count > 0
        {
            let pixels = u64::from(size[0]) * u64::from(size[1]);
            buffers.push(BufferSlice {
                buffer: post.pixels.clone(),
                offset: u64::from(base) * pixels * 4,
                size: u64::from(post.planes.light_group_count) * 3 * pixels * 4,
            });
        }
        if deps.coverage
            && let Some(coverage) = &targets.coverage
        {
            use vork_slang::registry::{COV_HEADER_SCALE, COV_PAIR_WORDS, COV_RANKS};
            let pixels = u64::from(size[0]) * u64::from(size[1]);
            buffers.push(BufferSlice {
                buffer: coverage.buffer.clone(),
                offset: u64::from(coverage.header + COV_HEADER_SCALE as u32) * 4,
                size: 4,
            });
            if let Some(ranks) = coverage.ranks {
                buffers.push(BufferSlice {
                    buffer: coverage.buffer.clone(),
                    offset: u64::from(ranks) * 4,
                    size: pixels * (COV_RANKS * COV_PAIR_WORDS) as u64 * 4,
                });
            }
            for &mask_base in coverage.masks.values() {
                buffers.push(BufferSlice {
                    buffer: coverage.buffer.clone(),
                    offset: u64::from(mask_base) * 4,
                    size: pixels * 4,
                });
            }
        }

        if textures.is_empty() && buffers.is_empty() {
            None
        } else {
            Some(Self {
                textures,
                capture_ids,
                buffers,
            })
        }
    }
}

/// GPU snapshot of one pending frame's compositor targets for sequence denoising.
pub(crate) struct SequenceSnapshot {
    textures: Vec<wgpu::Texture>,
    buffers: Vec<wgpu::Buffer>,
}

impl SequenceSnapshot {
    fn matches(&self, targets: &SequenceTargets) -> bool {
        self.textures.len() == targets.textures.len()
            && self.buffers.len() == targets.buffers.len()
            && self
                .textures
                .iter()
                .zip(&targets.textures)
                .all(|(saved, live)| {
                    saved.width() == live.width()
                        && saved.height() == live.height()
                        && saved.format() == live.format()
                })
            && self
                .buffers
                .iter()
                .zip(&targets.buffers)
                .all(|(saved, live)| saved.size() == live.size)
    }

    pub(crate) fn capture(
        r: &Renderer,
        encoder: &mut wgpu::CommandEncoder,
        targets: &SequenceTargets,
        pool: &mut Vec<Self>,
    ) -> Self {
        let snapshot = if let Some(index) = pool.iter().position(|entry| entry.matches(targets)) {
            pool.swap_remove(index)
        } else {
            let textures = targets
                .textures
                .iter()
                .map(|live| {
                    crate::gpu_memory::texture(
                        &r.device,
                        &wgpu::TextureDescriptor {
                            label: Some("sequence compositor target snapshot"),
                            size: wgpu::Extent3d {
                                width: live.width(),
                                height: live.height(),
                                depth_or_array_layers: 1,
                            },
                            mip_level_count: 1,
                            sample_count: 1,
                            dimension: wgpu::TextureDimension::D2,
                            format: live.format(),
                            usage: wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST,
                            view_formats: &[],
                        },
                    )
                })
                .collect();
            let buffers = targets
                .buffers
                .iter()
                .map(|live| {
                    crate::gpu_memory::buffer(
                        &r.device,
                        &wgpu::BufferDescriptor {
                            label: Some("sequence compositor buffer snapshot"),
                            size: live.size,
                            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                            mapped_at_creation: false,
                        },
                    )
                })
                .collect();
            Self { textures, buffers }
        };
        for (live, saved) in targets.textures.iter().zip(&snapshot.textures) {
            encoder.copy_texture_to_texture(
                live.as_image_copy(),
                saved.as_image_copy(),
                wgpu::Extent3d {
                    width: saved.width(),
                    height: saved.height(),
                    depth_or_array_layers: 1,
                },
            );
        }
        for (live, saved) in targets.buffers.iter().zip(&snapshot.buffers) {
            encoder.copy_buffer_to_buffer(&live.buffer, live.offset, saved, 0, live.size);
        }
        snapshot
    }

    pub(crate) fn restore(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        targets: &SequenceTargets,
        s: &InstalledScene,
    ) -> Result<()> {
        ensure!(
            self.matches(targets),
            "sequence compositor snapshot does not match live targets"
        );
        for (live, saved) in targets.textures.iter().zip(&self.textures) {
            encoder.copy_texture_to_texture(
                saved.as_image_copy(),
                live.as_image_copy(),
                wgpu::Extent3d {
                    width: saved.width(),
                    height: saved.height(),
                    depth_or_array_layers: 1,
                },
            );
        }
        for (live, saved) in targets.buffers.iter().zip(&self.buffers) {
            encoder.copy_buffer_to_buffer(saved, 0, &live.buffer, live.offset, live.size);
        }
        if !targets.capture_ids.is_empty() {
            let mut image_changes = s.transients.submit.lock().unwrap();
            for &id in &targets.capture_ids {
                image_changes.changed(crate::values::ChangeKey::Capture(id), &[]);
            }
        }
        Ok(())
    }
}
/// A graph's entries as (authored path, material) instances.
fn instances<'a>(instances: &mut Vec<(String, &'a String)>, path: String, chain: &'a [vork_scene::v2::CompositeEntry]) {
    for (index, name) in chain.iter().enumerate() {
        instances.push((format!("{path}[{index}]"), name.material()));
    }
}
fn world_instances(scene: &Scene) -> Vec<(String, &String)> {
    let mut all = Vec::new();
    // Authored paths precede resolved chains so automatic lens/motion entries
    // cannot shift the index reported for an authored per-step instance.
    instances(&mut all, "composition.compositor".into(), scene.compositor());
    for (name, image) in &scene.images {
        if image.render.is_some() {
            instances(&mut all, format!("images.{name}.composition.compositor"), image.compositor());
        }
    }
    all
}

/// Before clay normalizes mesh bindings, compute AOV liveness using the same
/// host proofs as the final compositor install. Numeric inputs and GPU storage
/// are installed later, after constant material animation has been folded.
pub(crate) fn needs_material_aovs(r: &Renderer, scene: &Scene, base: &Path, options: &InstallOptions) -> Result<bool> {
    if options.readback.aovs {
        return Ok(true);
    }
    let mut reads = std::collections::HashMap::new();
    for (path, name) in world_instances(scene) {
        if !reads.contains_key(name) {
            reads.insert(name.clone(), reflect(&r.disk_cache, scene, base, name, &path)?.reads);
        }
    }
    let (_, allocation, _) = output_dependencies(scene, options, |name| &reads[name])?;
    Ok(allocation.aovs)
}

/// The programs of a world's graphs: its own and each rendered image's.
pub(crate) fn install(
    r: &Renderer,
    scene: &Scene,
    base: &Path,
    opened: &crate::footage::Opened,
) -> Result<std::collections::HashMap<String, Program>> {
    install_instances(r, scene, base, opened, world_instances(scene))
}
fn install_instances(
    r: &Renderer,
    scene: &Scene,
    base: &Path,
    opened: &crate::footage::Opened,
    instances: Vec<(String, &String)>,
) -> Result<std::collections::HashMap<String, Program>> {
    let mut result = std::collections::HashMap::new();
    for (path, name) in instances {
        if result.contains_key(name) {
            continue;
        }
        let Reflected { compiled, install_identity, channels, slots, mut words, reads } =
            reflect(&r.disk_cache, scene, base, name, &path)?;
        let animation = programs::InputAnimation::new_in(scene, base, name, &compiled.inputs, &mut words, opened)?;
        let input_words = words.clone();
        let words = init(
            &r.device,
            "compositor inputs",
            bytemuck::cast_slice(if words.is_empty() { &[0] } else { &words }),
            if scene.is_canvas() { wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST } else { wgpu::BufferUsages::STORAGE },
        );
        result.insert(
            name.clone(),
            Program {
                compiled,
                reads,
                install_identity,
                words,
                input_words,
                animation,
                channels,
                slots,
            },
        );
    }
    vork_slang::InputIdentity::verify_all(result.values().map(|program| &program.install_identity))?;
    Ok(result)
}

struct Reflected {
    compiled: CompositeProgram,
    install_identity: vork_slang::InputIdentity,
    words: Vec<u32>,
    channels: Vec<String>,
    slots: std::collections::BTreeMap<String, u32>,
    reads: vork_scene::v2::CompositeReads,
}

fn reflect(store: &disk_cache::Store, scene: &Scene, base: &Path, name: &str, path: &str) -> Result<Reflected> {
    let material = scene
        .materials
        .get(name)
        .context("unknown compositor material")?;
    let (source, origin, _) = programs::resolve_program_source(scene, base, &material.program, "compositor")?;
    let mut inputs = std::collections::BTreeMap::new();
    inputs.extend(
        material
            .inputs
            .iter()
            .map(|(k, v)| Ok((k.clone(), serde_json::to_value(v)?)))
            .collect::<Result<std::collections::BTreeMap<_, _>>>()?,
    );
    let abi = programs::abi();
    // Explicit beauty bindings have their own slot; zero is implicit previous.
    // Compilation needs slot aliases, not the names bound to those slots.
    // Rebinding the same program to another graph image reuses its code.
    let mut resources = std::collections::BTreeMap::new();
    let mut aliases = std::collections::BTreeMap::new();
    for (name, value) in inputs.iter().filter(|(_, value)| value.is_object()) {
        use vork_scene::v2::Input;
        let identity = match serde_json::from_value::<Input>(value.clone())? {
            Input::Texture(v) => format!("image:{}", v.image),
            Input::Step(v) => format!("step:{}", v.step),
            Input::Aov(v) => anyhow::bail!("{path}: input {name}: {{\"aov\": {:?}}} was retired in compositor programs; use {{\"channel\": \"aov:{}\"}}", v.aov, v.aov),
            Input::Coverage(v) => v.image_key(),
            Input::Channel(v) => v.image_key(),
            _ => anyhow::bail!("{path}: input {name} must bind an image"),
        };
        let next = resources.len() as u32 + 1;
        let slot = *resources.entry(identity).or_insert(next);
        aliases.insert(name, slot);
    }
    let key = programs::stage_key(
        b"composite-graph-4",
        &serde_json::to_vec(&aliases)?,
        &abi,
        &source,
        &origin,
    )?;
    let tag = key.to_hex();
    let compiler = Compiler::discover();
    let install_identity = programs::program_identity(store, &compiler, &abi, &source, &origin)
        .with_context(|| format!("{path}: material {name}, program {}", material.program))?;
    let compiled = programs::cached_proof(
        store,
        key,
        &compiler.with_identity(&install_identity),
        &abi, &source, &origin,
        |compiler| {
            compiler.compile_composite_bound(
                &abi,
                &source,
                &origin,
                &tag[..12],
                &inputs,
            )
        },
    ).with_context(|| format!("{path}: material {name}, program {} (materials.{name}.inputs)", material.program))?;
    let mut channels = Vec::new();
    let mut slots = std::collections::BTreeMap::new();
    let words = compiled.inputs.pack(&inputs, |name, value| {
        // Internal image keys: a kernel channel token, "image:<name>" or "aov:<name>"; graph images use "step:<name>".
        let channel = match serde_json::from_value::<vork_scene::v2::Input>(value.clone()) {
            Ok(vork_scene::v2::Input::Texture(t)) if scene.images.contains_key(&t.image) => format!("image:{}", t.image),
            Ok(vork_scene::v2::Input::Step(n)) => format!("step:{}", n.step),
            Ok(vork_scene::v2::Input::Channel(c)) => c.image_key(),
            Ok(vork_scene::v2::Input::Aov(a)) => anyhow::bail!("compositor input {name}: {{\"aov\": {:?}}} was retired in compositor programs; use {{\"channel\": \"aov:{}\"}}", a.aov, a.aov),
            Ok(vork_scene::v2::Input::Coverage(c)) => c.image_key(),
            _ => anyhow::bail!("compositor input {name}: expected {{\"step\": earlier name}}, {{\"image\": images name}}, {{\"channel\": ...}} or {{\"coverage\": ...}}; got {value}"),
        };
        let channel = channel.as_str();
        let slot = if let Some(index) = channels.iter().position(|c| c == channel) {
            index as u32 + 1
        } else {
            channels.push(channel.to_owned());
            channels.len() as u32
        };
        slots.insert(name.to_owned(), slot);
        Ok(slot)
    }).with_context(|| format!("{path}: material {name}, program {} (materials.{name}.inputs)", material.program))?;
    let sampled = |slot| compiled.image_reads.as_ref().is_none_or(|reads| reads.contains(&slot));
    let reads = vork_scene::v2::CompositeReads {
        previous: sampled(0),
        channels: channels.iter().enumerate().filter(|(index, _)| sampled(*index as u32 + 1))
            .map(|(_, channel)| channel.clone()).collect(),
    };
    Ok(Reflected { compiled, install_identity, words, channels, slots, reads })
}

/// Resolve only chains with bindings whose liveness can affect a media clock.
/// CPU queries and GPU installation share the lowered program and its cache.
pub(crate) fn resolve_media_reads(scene: &mut Scene, base: &Path) -> Result<()> {
    use vork_scene::v2::{CompositeEntry, Input, Node, is_media_file};
    scene.composite_reads.clear();
    if !scene.images.values().any(|image| image.file.as_deref().is_some_and(is_media_file)) {
        return Ok(());
    }
    let mut chains = vec![scene.compositor()];
    fn collect<'a>(nodes: &'a [Node], chains: &mut Vec<&'a [CompositeEntry]>) {
        for node in nodes {
            if let Some(scope) = &node.composition { chains.push(&scope.compositor); }
            collect(&node.children, chains);
        }
    }
    collect(&scene.nodes, &mut chains);
    chains.extend(scene.images.values().map(|image| image.compositor()));
    let mut materials = std::collections::BTreeSet::new();
    for chain in chains {
        if chain.iter().filter_map(|entry| scene.materials.get(entry.material())).any(|material|
            material.inputs.values().any(|input| matches!(input, Input::Texture(binding) if
                scene.images.get(&binding.image).and_then(|i| i.file.as_deref()).is_some_and(is_media_file)))) {
            materials.extend(chain.iter().map(|entry| entry.material().clone()));
        }
    }
    let store = disk_cache::Store::host();
    for name in materials {
        let stage = reflect(&store, scene, base, &name, &format!("compositor material {name}"))?;
        scene.composite_reads.insert(name, stage.reads);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn record(
    s: &InstalledScene,
    r: &Renderer,
    uniform: &wgpu::Buffer,
    targets: &crate::view::Targets,
    pixels: &wgpu::Buffer,
    light_group_base: Option<u32>,
    light_groups: &[String],
    source: &wgpu::Buffer,
    noisy_source: &wgpu::Buffer,
    names: &[vork_scene::v2::CompositeEntry],
    inputs: &FrameInputs,
    size: [u32; 2],
    accumulated: Normalization,
    recorder: &mut graph::Recorder,
    stage: graph::Pass,
    beauty: bool,
) -> Result<wgpu::Buffer> {
    let mut source = source.clone();
    let mut dispatches = Vec::new();
    let mut accumulated=accumulated;
    if stage==graph::Pass::Compositor && s.has_catchers && beauty {
        let (finished,dispatch)=crate::catcher::finish(s,r,uniform,targets,&source,size,accumulated)?;
        source=finished;dispatches.push(dispatch);accumulated=Normalization::None;
    }
    // All step outputs are row-major FP32 storage buffers. Within this recording,
    // equal byte lengths are interchangeable: logical extents are separate uniforms.
    // Index by (last reader, writer) so even a wide fork finds a free buffer in log time.
    let mut by_size = std::collections::HashMap::<u64, std::collections::BTreeMap<(usize, usize), wgpu::Buffer>>::new();
    let working_image = |index: usize, last_reader: usize, bytes: u64| {
        let slots = by_size.entry(bytes).or_default();
        let image = if slots.first_key_value().is_some_and(|(&(reader, _), _)| reader < index) {
            slots.pop_first().unwrap().1
        } else {
            // The world pool keys on label, size and usage across ordered views.
            // Name a new slot by its ordinal at this size so a different chain
            // can request the same backing even when its writer index differs.
            let ordinal = slots.len();
            s.transients.buffer(&r.device, &format!("{stage:?} image {ordinal}"), bytes, wgpu::BufferUsages::STORAGE)
        };
        slots.insert((last_reader, index), image.clone());
        images::Storage::Bound(image)
    };
    let (finished, images) = record_images(images::Sources::World(s, targets, pixels, light_group_base, light_groups, noisy_source), &s.compositor, r, uniform, &images::Storage::Bound(source), names,
        &inputs.buffers, size, accumulated, working_image)?;
    let images::Storage::Bound(source) = finished else { unreachable!("world storage") };
    dispatches.extend(images.iter().map(|pass| pass.bind(&r.device, &[])));
    if !dispatches.is_empty() {
        recorder.compositor(stage, dispatches, Vec::new(), None);
    }
    Ok(source)
}

/// Record a graph's entries over `source` (associated RGBA, row-major, `size`): one dispatch per live entry,
/// and a last one that resamples to `size` when the last entry works at another resolution. A world's and a
/// canvas's graph are recorded here; `sources` is where the entries' world channels and image inputs come
/// from, and `working_image` maps each writer and its last reader to a storage binding.
#[allow(clippy::too_many_arguments)]
fn record_images(
    sources: images::Sources<'_>,
    programs: &std::collections::HashMap<String, Program>,
    r: &Renderer,
    uniform: &wgpu::Buffer,
    source: &images::Storage,
    names: &[vork_scene::v2::CompositeEntry],
    inputs: &std::collections::HashMap<String, wgpu::Buffer>,
    size: [u32; 2],
    accumulated: Normalization,
    mut working_image: impl FnMut(usize, usize, u64) -> images::Storage,
) -> Result<(images::Storage, Vec<images::Pass>)> {
    let mut source = source.clone();
    let mut dispatches = Vec::new();
    let original = source.clone();
    let original_normalization = accumulated;
    let mut previous_size = size;
    let mut nodes = std::collections::BTreeMap::new();
    let (_, last_readers) = dependencies(programs, names);
    for (index, entry) in names.iter().enumerate() {
        let Some(last_reader) = last_readers[index] else { continue };
        let name = entry.material();
        let program = &programs[name];
        let words = inputs.get(name).unwrap_or(&program.words);
        let extent = entry.extent(size)?;
        let bytes = u64::from(extent[0]).checked_mul(u64::from(extent[1]))
            .and_then(|pixels| pixels.checked_mul(constants::ACCUMULATION_PIXEL_BYTES))
            .context("compositor image size overflows")?;
        let limits = r.device.limits();
        ensure!(bytes <= u64::from(limits.max_storage_buffer_binding_size) && bytes <= limits.max_buffer_size,
            crate::gpu_memory::device_limit(format_args!("compositor entry {index}"), format_args!("{bytes} bytes"), format_args!("storage binding={} bytes, buffer={} bytes",limits.max_storage_buffer_binding_size,limits.max_buffer_size), "reduce compositor image resolution"));
        let output = working_image(index, last_reader, bytes);
        // Size queries use authored metadata even when the previous producer is dead.
        previous_size=if index==0 {size} else {names[index-1].extent(size)?};
        dispatches.push(images::pass(sources, r, uniform, program, words, &source,
            size, extent, previous_size, accumulated.first(index == 0), &program.compiled.entry, &output, &nodes, &original, original_normalization)?);
        source = output;
        previous_size = extent;
        if let Some(name) = entry.name() { nodes.insert(name.to_owned(), (source.clone(), extent)); }
    }
    if previous_size != size {
        let program = &programs[names.last().unwrap().material()];
        let bytes = u64::from(size[0]) * u64::from(size[1]) * constants::ACCUMULATION_PIXEL_BYTES;
        let output = working_image(names.len(), names.len(), bytes);
        dispatches.push(images::pass(sources, r, uniform, program, &program.words, &source,
            size, size, previous_size, Normalization::None, "vork_copy", &output, &nodes, &original, original_normalization)?);
        source = output;
    }
    Ok((source, dispatches))
}

#[cfg(test)]
mod coverage_plan_tests {
    use super::*;

    #[test]
    fn unused_coverage_does_not_request_a_plane_or_subpixel_visibility() {
        let dead = CompositeReads { previous:false, channels:vec!["object_index_coverage".into()] };
        let live = CompositeReads { previous:false, channels:vec!["color".into()] };
        let entries = vec!["dead".into(), "live".into()];
        let (deps, _) = dependencies_from(&entries, |name| if name=="dead" {&dead} else {&live});
        let mut settings = vork_scene::v2::Settings::default();
        settings.center_lighting=true;
        assert!(!deps.resources().contains(&"raster coverage"));
        assert_eq!(deps.visibility_samples(&settings,1),1);
        let (requested, _) = dependencies_from(&entries[..1], |_| &dead);
        assert!(requested.resources().contains(&"raster coverage"));
        assert_eq!(requested.visibility_samples(&settings,1),4);
        assert_eq!(requested.visibility_samples(&settings,16),16);
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires real GPU and pinned Slang"]
fn coverage_intrinsic_accepts_wgsl_whitespace() -> Result<()> {
    let source = "struct Inputs {}; float4 composite(CompositeContext ctx, Inputs i) {
        return float4(0., 0., 0.5, 1.);
    }";
    let scene = serde_json::json!({
        "version": 2,
        "render": {"resolution": [1, 1]},
        "nodes": [{"type": "camera"}],
        "composition": {"space": "3d", "compositor": [{"material": {"program": "read"}}]},
        "programs": {"read": {"source": source}}
    });
    let renderer = Renderer::new()?;
    let mut installed = renderer.install(vork_scene::v2::from_test_value(scene)?, Path::new("."))?;
    let program = installed.compositor.values_mut().next().unwrap();
    // Exercise the backend ABI directly, with legal whitespace at the call site.
    program.compiled.wgsl.push_str(
        "\nfn probe_coverage() -> vec2<u32> { return vork_compositor_coverage (0u, vec2<i32>(0), 0u); }"
    );
    let mut slot = installed.create_frame_slot(&renderer, ReadbackPrecision::Float)?;
    slot.submit_outputs(&installed, &renderer, 0., ReadbackOutputs {
        float: FloatOutputs { color: true, ..Default::default() }, ..Default::default()
    })?;
    assert_eq!(slot.collect(&renderer)?.linear_rgba.unwrap(), [[0., 0., 0.5, 1.]]);
    Ok(())
}
