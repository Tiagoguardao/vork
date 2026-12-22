//! Install-time frame graph. Passes declare the named resources they read and
//! write, in execution order; `Graph::new` drops passes the plan does not run or
//! whose writes reach no sink (the view colour, and CPU readback when the install
//! reads pixels back), and rejects a read of a produced resource before its writer. The compiled graph is
//! a flat step list with one run bit per step: a frame sets the bits from its
//! values and walks the list. No names, hashing or allocation exist per frame.
//!
//! Transients are backed once per installed scene and shared by every frame
//! slot: one queue executes slot submissions in order, and `Transients::submit`
//! keeps each frame's samples contiguous. Within a frame, one backing serves
//! several names whose step intervals are disjoint and whose descriptors are
//! identical (wgpu cannot place two resources in one allocation).
//!
//! Each view records its steps once, when it is created: pass modules build
//! their bind groups and dispatches and hand compute work to a `Recorder`;
//! `Graph::record` orders it with the raster and frame passes.
//!
//! To add a pass: add a `Pass` variant, declare it in `declare` at its place in
//! the order with its reads, writes, install condition and run bit, then record
//! its compute work with `Recorder::compute` (post passes; also list it in
//! `Pass::is_compute`), or encode it in `encode_view` (raster) or
//! `FrameSlot::encode_sample` (frame passes).
use crate::*;
use std::collections::{HashMap, HashSet};
use std::sync::Mutex;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub(crate) enum Pass {
    Deform,
    /// Acceleration-structure rebuilds after deformation, before any ray reads.
    Rays,
    /// The irradiance volume update, when its lighting inputs changed.
    Probes,
    Fibre,
    /// Every render image view, in install DAG order.
    Images,
    /// Same-frame seed publications, without retained lighting.
    ImageInputs,
    Depth,
    /// Decoupled visibility passes and their slot merges (passes/decoupled.rs).
    Visibility,
    Clusters,
    Forward,
    /// Decoupled slot shading into the resolved colour.
    Shade,
    /// Screen refraction: the shade's opaque image pyramid, then the transparent
    /// composite over the resolved colour (passes/decoupled.rs).
    Refraction,
    SubsurfaceDiffuse,
    SubsurfaceCompose,
    TransparentControls,
    Controls,
    Path,
    Reflections,
    Ao,
    PostSource,
    Denoise,
    Compositor,
    Resolve,
    AovResolve,
    CryptoAccumulate,
    CryptoResolve,
    Readback,
}
impl Pass {
    /// Post passes whose work is prebuilt compute dispatches.
    fn is_compute(self) -> bool {
        matches!(
            self,
            Pass::SubsurfaceDiffuse | Pass::Controls
                | Pass::Path
                | Pass::Reflections
                | Pass::Ao
                | Pass::PostSource
                | Pass::Compositor
                | Pass::Resolve
        )
    }
    /// View passes run once per view; frame passes once per sample of the frame.
    pub(crate) fn per_view(self) -> bool {
        !matches!(
            self,
            Pass::Deform | Pass::Rays | Pass::Probes | Pass::Fibre | Pass::Images | Pass::ImageInputs | Pass::Readback
        )
    }
}

/// Per-frame run condition of a compiled step.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Run {
    Always,
    /// The view produces colour (not a nominal controls-only sample).
    Color,
    /// Colour post processing after the last shutter sample.
    FinalColor,
    /// The probe volume's lighting inputs changed.
    Probes,
    Fibre,
    /// First sample of a frame whose images are captured.
    Images,
    /// The sample's pixels are read back.
    Pixels,
}
/// Values of the run conditions for one sample of one view.
#[derive(Clone, Copy)]
pub(crate) struct RunBits {
    pub color: bool,
    pub final_sample: bool,
    pub probes: bool,
    pub fibre: bool,
    pub images: bool,
    pub pixels: bool,
}
impl RunBits {
    pub(crate) fn runs(self, run: Run) -> bool {
        match run {
            Run::Always => true,
            Run::Color => self.color,
            Run::FinalColor => self.color && self.final_sample,
            Run::Probes => self.probes,
            Run::Fibre => self.fibre,
            Run::Images => self.images,
            Run::Pixels => self.pixels,
        }
    }
}

/// Resources that outlive one sample: read before their writer is valid.
/// Frame scope spans the shutter samples of one output frame; persistent
/// resources span frames and are rewritten only when their inputs change.
const RETAINED: &[&str] = &[
    "catcher radiance sums",
    "light groups",
    "cryptomatte sample",
    "cryptomatte pool",
    "time step accumulation",
    "time step albedo",
    "time step normal",
    "linear sample accumulation",
    "denoising guides",
    "filtered denoising guides",
    // AOV planes share the packed readback buffer and sum across samples.
    "packed PNG pixels",
    "path adaptive moments",

    "render images",
    "ray structures",
    "mesh source areas",
    "light probe volume",
    "fibre transport",
];
fn retained(name: &str) -> bool {
    RETAINED.contains(&name)
}

pub(crate) struct Declared {
    pass: Pass,
    reads: Vec<&'static str>,
    writes: &'static [&'static str],
    run: Run,
    enabled: bool,
}
impl Declared {
    pub(crate) fn reads(&mut self, names: &'static [&'static str]) -> &mut Self {
        self.reads = names.to_vec();
        self
    }
    pub(crate) fn writes(&mut self, names: &'static [&'static str]) -> &mut Self {
        self.writes = names;
        self
    }
    pub(crate) fn run(&mut self, run: Run) -> &mut Self {
        self.run = run;
        self
    }
    /// Install-time condition: the scene plan needs this pass.
    pub(crate) fn when(&mut self, enabled: bool) -> &mut Self {
        self.enabled = enabled;
        self
    }
}
#[derive(Default)]
pub(crate) struct Builder(Vec<Declared>);
impl Builder {
    pub(crate) fn pass(&mut self, pass: Pass) -> &mut Declared {
        self.0.push(Declared {
            pass,
            reads: Vec::new(),
            writes: &[],
            run: Run::Always,
            enabled: true,
        });
        self.0.last_mut().unwrap()
    }
}

/// Resources outside the frame: what the install's consumers read.
const VIEW_COLOUR: &str = "view colour";
const CPU_READBACK: &str = "CPU readback";

pub(crate) const STUDIO_RECEIVERS: &str = "studio observations and receiver guides";
pub(crate) const STUDIO_CASTERS: &str = "studio caster hierarchy";

const MSAA: &[&str] = &[
    "depth 4x",
    "ID 4x",
    "screen motion 4x",
    "world normals 4x",
    "ambient 4x",
];

fn declare(b: &mut Builder, plan: &crate::plan::ScenePlan) {
    use Pass::*;
    let e = &plan.effects;
    b.pass(Deform)
        .when(plan.deform)
        .writes(&["deformed vertices"]);
    b.pass(Rays)
        .when(plan.rays)
        .reads(&["deformed vertices", "ray structures"])
        .writes(&["ray structures", "mesh source areas"]);
    if e.image_feedback {
        b.pass(ImageInputs).run(Run::Images)
            .reads(&["deformed vertices", "ray structures", "mesh source areas"])
            .writes(&["render image inputs"]);
    }
    b.pass(Probes)
        .when(e.probes)
        .run(Run::Probes)
        .reads(&["deformed vertices", "ray structures", "mesh source areas", "light probe volume"])
        .writes(&["light probe volume"]);
    if e.image_feedback && e.probes {
        b.0.last_mut().unwrap().reads(&["deformed vertices", "ray structures", "mesh source areas", "light probe volume", "render image inputs"]);
    }
    b.pass(Fibre).when(e.fibre).run(Run::Fibre).reads(&["deformed vertices"]).writes(&["fibre transport"]);
    if e.image_feedback && e.fibre {
        b.0.last_mut().unwrap().reads(&["deformed vertices", "render image inputs"]);
    }
    // Captures consume shared scene producers even when the main compositor
    // replaces camera beauty. Their inputs must survive main-view pruning.
    b.pass(Images)
        .run(Run::Images)
        .reads(&["deformed vertices", "ray structures", "mesh source areas", "light probe volume", "fibre transport"])
        .writes(&["render images"]);
    b.pass(Depth)
        .reads(if e.trace {&["deformed vertices","ray structures"]} else {&["deformed vertices"]})
        .writes(&["depth 4x", "camera eligibility"]);
    // Visibility draws the depth pass's camera-culled draw commands.
    b.pass(Visibility)
        .when(plan.decoupled)
        .run(Run::Color)
        .reads(if e.trace {&["deformed vertices","camera eligibility","ray structures"]} else {&["deformed vertices","camera eligibility"]})
        .writes(&["visibility keys", "visibility depth", "visibility slots"]);
    b.pass(Clusters)
        .when(plan.cluster)
        .run(Run::Color)
        .writes(&["cluster light lists"]);
    // Controls: unlit surface responses, no lights or shadows.
    b.pass(Forward)
        .reads(if e.trace {&["deformed vertices", "depth 4x", "camera eligibility", "render images","ray structures"]} else {&["deformed vertices", "depth 4x", "camera eligibility", "render images"]})
        .writes(&MSAA[1..]);
    b.pass(TransparentControls)
        .when(plan.transparent)
        .reads(if e.trace {&["deformed vertices", "depth 4x","ray structures"]} else {&["deformed vertices", "depth 4x"]})
        .writes(&MSAA[1..]);
    b.pass(Controls).when(e.standalone_controls(None)).reads(MSAA).writes(&[
        "denoising guides",
        "resolved depth",
        "resolved IDs",
        "resolved normals",
        "resolved ambient",
        "resolved motion",
    ]);
    // The shade blends transparent slots over the opaque ones. Its ambient is the
    // opaque surfaces' as far as they are transmitted, replacing the controls'
    // nearest-surface (transparent) ambient.
    const SHADE_READS: &[&str] = &["render images", "visibility slots", "visibility keys", "cluster light lists", "ray structures", "light probe volume", "fibre transport", "resolved IDs"];
    b.pass(Shade)
        .when(plan.decoupled)
        .run(Run::Color)
        .reads(&SHADE_READS[..SHADE_READS.len()-usize::from(!e.indirect)])
        .writes(&[
            "resolved IDs",
            "HDR resolved",
            "resolved ambient",
            "decoupled AO receivers",
            "decoupled AO normals",
            "reflection records",
            "reflection guides",
            // Budgeted packets trace before reusing camera records. Reserve
            // their output from Shade even when this view takes the full path.
            "full-resolution reflection estimates",
            "AOV resolved",
            "raster coverage",
            "refraction pyramid",
            "refraction receivers",
            "subsurface records",
        ]);
    // Burley diffusion filters the shade's capture; the compose replaces the
    // captured slot's diffusion in the resolved colour and ambient.
    b.pass(SubsurfaceDiffuse)
        .when(e.subsurface)
        .run(Run::Color)
        .reads(&["visibility slots", "subsurface records"])
        .writes(if plan.screen_refraction {&["subsurface correction", "subsurface ambient correction", "subsurface receiver correction", "subsurface receiver ambient correction"]} else {&["subsurface correction", "subsurface ambient correction"]});
    b.pass(SubsurfaceCompose)
        .when(e.subsurface)
        .run(Run::Color)
        .reads(if plan.screen_refraction {&["subsurface correction", "subsurface ambient correction", "HDR resolved", "resolved ambient", "subsurface receiver correction", "subsurface receiver ambient correction", "refraction pyramid"]} else {&["subsurface correction", "subsurface ambient correction", "HDR resolved", "resolved ambient"]})
        .writes(if plan.screen_refraction {&["HDR resolved", "resolved ambient", "refraction pyramid"]} else {&["HDR resolved", "resolved ambient"]});
    b.pass(Refraction)
        .when(plan.screen_refraction)
        .run(Run::Color)
        .reads(&["visibility slots", "cluster light lists", "ray structures", "light probe volume", "refraction pyramid", "refraction receivers", "HDR resolved", "AOV resolved"])
        .writes(&["refraction pyramid", "HDR resolved", "AOV resolved", "raster coverage", "reflection records", "reflection guides"]);
    b.pass(Path)
        .when(e.path)
        .run(Run::Always)
        .reads(&["ray structures", "mesh source areas", "render images", "path adaptive moments", "denoising guides"])
        .writes(&["HDR resolved", "path adaptive moments", "AOV resolved", "denoising guides", "catcher radiance sums", "light groups", "cryptomatte sample", "packed PNG pixels", "resolved depth", "resolved normals", "resolved IDs", "resolved motion"]);
    b.pass(AovResolve).when(plan.aovs).run(Run::Color).reads(&["AOV resolved"]).writes(&["packed PNG pixels"]);
    b.pass(CryptoAccumulate).when(plan.crypto).run(Run::Color).reads(&["cryptomatte sample"]).writes(&["cryptomatte pool"]);
    b.pass(CryptoResolve).when(plan.crypto).run(Run::FinalColor).reads(&["cryptomatte pool"]).writes(&["packed PNG pixels"]);
    b.pass(Reflections)
        .when(e.reflections)
        .run(Run::Color)
        .reads(&[
            "visibility slots",
            "reflection records",
            "reflection guides",
            "resolved depth",
            "resolved normals",
            "decoupled AO receivers",
            "decoupled AO normals",
            "resolved ambient",
            "HDR resolved",
            "ray structures",
            "light probe volume",
        ])
        .writes(&["full-resolution reflection estimates"]);
    b.pass(Ao)
        .when(e.indirect)
        .run(Run::Color)
        .reads(&[
            "resolved depth",
            "resolved normals",
            "resolved ambient",
            "HDR resolved",
            "decoupled AO receivers",
            "decoupled AO normals",
            "ray structures",
            "light probe volume",
        ])
        .writes(&[
            "AO selected receivers",
            "AO filtered visibility depth normal",
            "AO per-sample visibility depth normal",
            "hemisphere incident radiance",
            "hemisphere per-sample incident radiance",
        ]);
    b.pass(PostSource)
        .when(e.compositor || e.denoise)
        .run(Run::Color)
        .reads(&[
            "cluster light lists",

            "HDR resolved",
            "resolved depth",
            "resolved IDs",
            "resolved normals",
            "resolved ambient",
            "resolved motion",
            "full-resolution reflection estimates",
            "reflection guides",
            "hemisphere incident radiance",
            "hemisphere per-sample incident radiance",
            "AO selected receivers",
            "AO filtered visibility depth normal",
            "AO per-sample visibility depth normal",
            "linear sample accumulation",
        ])
        .writes(&[
            "linear sample accumulation",
        ]);
    b.pass(Denoise)
        .when(e.denoise)
        .run(Run::FinalColor)
        .reads(&["linear sample accumulation", "resolved normals", "denoising guides"])
        .writes(&["linear sample accumulation"]);
    b.pass(Compositor)
        .when(e.compositor)
        .run(Run::FinalColor)
        .reads(&["linear sample accumulation", "resolved depth", "resolved IDs", "resolved normals", "resolved motion", "AOV resolved", "light groups", "catcher radiance sums"])
        .writes(&["compositor colour"]);
    b.pass(Resolve)
        .when(!e.fuse_controls())
        .reads(&[
            "cluster light lists",

            "HDR resolved",
            "decoupled AO receivers",
            "decoupled AO normals",
            "resolved depth",
            "resolved IDs",
            "resolved normals",
            "resolved ambient",
            "resolved motion",
            "full-resolution reflection estimates",
            "reflection guides",
            "hemisphere incident radiance",
            "hemisphere per-sample incident radiance",
            "AO selected receivers",
            "AO filtered visibility depth normal",
            "AO per-sample visibility depth normal",
            "linear sample accumulation",
            "compositor colour",
        ])
        .writes(&[
            "linear sample accumulation",
            "packed PNG pixels",
            VIEW_COLOUR,
        ]);
    b.pass(Resolve)
        .when(e.fuse_controls())
        .reads(&["cluster light lists","HDR resolved", "depth 4x", "ID 4x", "world normals 4x", "ambient 4x", "screen motion 4x", "linear sample accumulation"])
        .writes(&["linear sample accumulation", "packed PNG pixels", VIEW_COLOUR]);
    b.pass(Readback)
        .run(Run::Pixels)
        .reads(&["packed PNG pixels"])
        .writes(&[CPU_READBACK]);
}

#[derive(Clone, Copy, Debug)]
struct Scheduled {
    pass: Pass,
    run: Run,
}
/// The compiled pass order of one installed scene, and each resource's
/// interval over it.
pub(crate) struct Graph {
    pub(crate) views: crate::views::ViewTable,
    order: Vec<Scheduled>,
    intervals: HashMap<&'static str, (u16, u16)>,
    /// Resources a compiled pass or a sink reads.
    #[cfg(test)]
    read: HashSet<&'static str>,
}
impl Graph {
    pub(crate) fn uses(&self,name:&str)->bool {self.intervals.contains_key(name)}
    pub(crate) fn runs(&self, pass: Pass) -> bool {self.order.iter().any(|s|s.pass==pass)}
    pub(crate) fn rasterizes(&self) -> bool {
        self.runs(Pass::Depth) || self.runs(Pass::Visibility) || self.runs(Pass::Forward)
    }
    pub(crate) fn draws(&self, kind:crate::bundles::Kind) -> bool {
        use crate::bundles::Kind;
        self.runs(match kind {Kind::Depth=>Pass::Depth,Kind::Controls=>Pass::Forward,
            Kind::TransparentControls=>Pass::TransparentControls,
            Kind::Visibility(_)|Kind::TransparentFragments(_)=>Pass::Visibility,
            Kind::Fibre(_,_)=>Pass::Fibre})
    }
    /// The compiled passes in queue order, once each.
    pub(crate) fn passes(&self) -> Vec<Pass> {
        let mut passes = Vec::new();
        for scheduled in &self.order {
            if !passes.contains(&scheduled.pass) {passes.push(scheduled.pass);}
        }
        passes
    }
    /// `readback`: the install's consumers read pixels back to the CPU.
    pub(crate) fn new(plan: &crate::plan::ScenePlan, readback: bool) -> Result<Self> {
        Self::for_outputs(plan, readback, plan.effects.outputs)
    }
    pub(crate) fn for_outputs(plan:&crate::plan::ScenePlan, readback:bool, outputs:Option<crate::compositor::Dependencies>)->Result<Self> {
        Self::for_view_outputs(plan, readback, outputs, None)
    }
    /// Shared pipelines/layouts keep the union plan; each view executes only
    /// its selected lighting and reconstruction providers.
    pub(crate) fn for_view(plan:&crate::plan::ScenePlan, readback:bool,
        outputs:crate::compositor::Dependencies, settings:&vork_scene::v2::Settings)->Result<Self> {
        Self::for_view_outputs(plan, readback, Some(outputs), Some(settings))
    }
    fn for_view_outputs(plan:&crate::plan::ScenePlan, readback:bool,
        outputs:Option<crate::compositor::Dependencies>, settings:Option<&vork_scene::v2::Settings>)->Result<Self> {
        let mut b = Builder::default();
        declare(&mut b, plan);
        if let Some(settings)=settings {
            let integrator=&settings.integrator;
            for d in &mut b.0 {
                match d.pass {
                    Pass::Ao => d.enabled &= integrator.indirect().is_some(),
                    Pass::Reflections => d.enabled &= matches!(integrator.reflections(),Some(vork_scene::Reflections::Auto | vork_scene::Reflections::Ray)),
                    Pass::Denoise => d.enabled &= integrator.denoiser().is_some() || settings.reconstruct,
                    _ => (),
                }
            }
        }
        let view=outputs.is_none_or(|o|o.color || o.controls() || o.noisy_image);
        let sinks: &[_] = match (view,readback) {
            (true,true)=>&[VIEW_COLOUR,CPU_READBACK],
            (true,false)=>&[VIEW_COLOUR],
            (false,true)=>&[CPU_READBACK],
            (false,false)=>&[],
        };
        if let Some(outputs)=outputs {
            for d in &mut b.0 {
                match d.pass {
                    Pass::Compositor => {d.reads=outputs.resources();d.enabled &= outputs.color;},
                    Pass::PostSource => {
                        d.enabled &= outputs.beauty || outputs.catcher || outputs.noisy_image;
                        if !plan.effects.indirect && !plan.effects.reflections {
                            d.reads=vec!["HDR resolved","linear sample accumulation"];
                        }
                    },
                    Pass::Denoise => {
                        d.enabled &= outputs.beauty || outputs.catcher;
                        if plan.effects.path {d.reads.retain(|name|*name!="resolved normals");}
                    },
                    Pass::Controls => d.enabled &= plan.effects.standalone_controls(Some(outputs)),
                    Pass::Shade => d.enabled &= outputs.beauty || outputs.coverage || outputs.aovs || outputs.catcher,
                    Pass::Path => {
                        d.enabled &= outputs.beauty || outputs.aovs || outputs.catcher || outputs.light_groups || outputs.noisy_image || outputs.crypto || outputs.path_passes() || outputs.controls();
                        if !plan.effects.denoise && !outputs.denoise_guides {d.reads.retain(|name|*name!="denoising guides");}
                    },
                    Pass::Resolve if !outputs.color && !outputs.controls() && !outputs.noisy_image => d.enabled=false,
                    Pass::Resolve if plan.effects.fuse_controls() && outputs.color => {
                        d.reads=vec!["HDR resolved","linear sample accumulation"];
                        if outputs.controls() {d.reads.extend(MSAA);}
                    },
                    Pass::Resolve if plan.effects.compositor || !outputs.color || (!plan.effects.indirect && !plan.effects.reflections) => {
                        d.reads=if outputs.color {if plan.effects.compositor {vec!["compositor colour"]} else {vec!["HDR resolved","linear sample accumulation"]}} else if plan.effects.fuse_controls() && outputs.controls() {MSAA.to_vec()} else {Vec::new()};
                        if outputs.noisy_image {
                            for name in ["HDR resolved", "linear sample accumulation"] {
                                if !d.reads.contains(&name) { d.reads.push(name); }
                            }
                        }
                        for (needed,name) in [(outputs.controls(),"resolved depth"),(outputs.controls(),"resolved IDs"),(outputs.normals,"resolved normals"),(outputs.motion,"resolved motion")] {
                            if needed && !plan.effects.fuse_controls() {d.reads.push(name);}
                        }
                    },
                    Pass::AovResolve => d.enabled &= outputs.aov_output,
                    Pass::CryptoAccumulate | Pass::CryptoResolve => d.enabled &= outputs.crypto,
                    _=>(),
                }
            }
        }
        // Both passes bind the same writable workspace. Individual views
        // can record the bounds and trace dispatches at either site.
        for d in b.0.iter_mut().filter(|d| matches!(d.pass, Pass::PostSource | Pass::Resolve)) {
            d.reads.extend([STUDIO_RECEIVERS, STUDIO_CASTERS]);
        }
        let contact = settings.map_or(plan.effects.studio_contact, |s| s.studio_contact_enabled())
            && outputs.is_none_or(|o| o.beauty);
        if contact {
            // The studio caster hierarchy is populated in the first colour
            // resolve. Keep the nominal inputs and the single-sample
            // visibility guide live until that dispatch.
            let pass = if b.0.iter().any(|d| d.pass == Pass::PostSource && d.enabled) {
                Pass::PostSource
            } else {
                Pass::Resolve
            };
            for d in b.0.iter_mut().filter(|d| d.pass == pass) {
                for name in ["depth 4x", "ID 4x", "world normals 4x", "decoupled AO normals"] {
                    if !d.reads.contains(&name) { d.reads.push(name); }
                }
            }
        }
        Self::compile(b, sinks)
    }
    fn compile(b: Builder, sinks: &[&'static str]) -> Result<Self> {
        // A pass runs if a running pass or a sink reads one of its writes. Order
        // does not decide liveness, so a misordered writer is an error below.
        let mut declared: Vec<_> = b.0.into_iter().filter(|d| d.enabled).collect();
        let mut live = vec![false; declared.len()];
        let mut read: HashSet<_> = sinks.iter().copied().collect();
        while let Some(i) = (0..declared.len())
            .find(|&i| !live[i] && declared[i].writes.iter().any(|name| read.contains(name)))
        {
            live[i] = true;
            read.extend(declared[i].reads.iter().copied());
        }
        let mut live = live.into_iter();
        declared.retain(|_| live.next().unwrap());
        // Outputs of dropped passes stay bound as unread placeholders.
        let produced: HashSet<_> = declared
            .iter()
            .flat_map(|d| d.writes.iter().copied())
            .collect();
        let mut written = HashSet::new();
        let mut intervals = HashMap::<&'static str, (u16, u16)>::new();
        for (at, d) in declared.iter().enumerate() {
            let at = at as u16;
            for &name in d.reads.iter().chain(d.writes) {
                intervals
                    .entry(name)
                    .and_modify(|i| i.1 = at)
                    .or_insert((at, at));
            }
            for name in &d.reads {
                ensure!(
                    !produced.contains(name) || written.contains(name) || retained(name),
                    "frame graph: {:?} reads {name} before its writer",
                    d.pass
                );
            }
            written.extend(d.writes.iter().copied());
        }
        for name in RETAINED.iter() {
            intervals.insert(name, (0, u16::MAX));
        }
        Ok(Self {
            views: Default::default(),
            intervals,
            #[cfg(test)]
            read,
            order: declared
                .iter()
                .map(|d| Scheduled {
                    pass: d.pass,
                    run: d.run,
                })
                .collect(),
        })
    }
    /// Some compiled pass or sink reads `name`; an unread output needs no backing.
    #[cfg(test)]
    pub(crate) fn reads(&self, name: &str) -> bool {
        self.read.contains(name)
    }
    /// One view's step list: its recorded compute work and the raster and
    /// frame passes, in graph order. Compute passes the view recorded nothing
    /// for drop out. Image views run no frame passes.
    pub(crate) fn record(&self, frame_passes: bool, mut recorder: Recorder) -> Result<Vec<Step>> {
        let mut recorded=HashMap::<Pass,Vec<Compute>>::new();
        for (pass,node) in recorder.steps {recorded.entry(pass).or_default().push(node);}
        let mut steps = Vec::new();
        for &Scheduled { pass, run } in &self.order {
            if !frame_passes && !pass.per_view() {
                continue;
            }
            let nodes=recorded.remove(&pass).unwrap_or_default();
            if nodes.is_empty() {
                if !pass.is_compute() { steps.push(Step {pass,run,work:Work::Encode}); }
            } else {
                if pass == Pass::Path && let Some(pilot) = recorder.path_pilot.take() {
                    steps.push(Step { pass, run, work: Work::PathPilot(pilot) });
                }
                let spans:Vec<_>=nodes.iter().map(|node|node.span).collect();
                let nested_path = pass == Pass::Path && spans.windows(2).any(|pair| pair[0] != pair[1]);
                for (index,mut node) in nodes.into_iter().enumerate() {
                    node.nested_path = nested_path;
                    // Expanded nodes with the same span share one interval.
                    // Distinct contiguous stages of a pass own separate pairs.
                    node.begin=index==0 || spans[index-1]!=node.span;
                    node.end=index+1==spans.len() || spans[index+1]!=node.span;
                    steps.push(Step {pass,run,work:Work::Compute(node)});
                }
            }
        }
        // Producers may record shared bindings before liveness is known; only
        // the compiled dependency closure becomes executable work.
        Ok(steps)
    }
}

/// Buffers that need an explicit clear before the first camera sample.
pub(crate) struct FilmClear {
    pub(crate) guides: Option<wgpu::Buffer>,
    pub(crate) aovs: Option<wgpu::Buffer>,
}

/// Shared readback buffer and view-level probe state for streaming path wavefronts.
pub(crate) struct PathFeedback {
    pub(crate) position_only: bool,
    pub(crate) probe: SharedPathProbe,
    pool_address: u64,
    sample_batch: usize,
    direct_accumulate: bool,
    film_clear: Option<FilmClear>,
    state_buffer: Option<wgpu::Buffer>,
    readback: std::sync::Mutex<wgpu::Buffer>,
}

#[derive(Default)]
struct SharedPathProbeState {
    #[cfg(test)]
    photon_launches: Vec<(usize, usize)>,
    /// Learned iteration count for ping-pong photon light passes, used only to
    /// choose the first synchronous drain check (never to bypass confirmation).
    photon_predicted_iters: Option<usize>,
    /// Learned iteration count for ping-pong catcher reference passes, used only
    /// to choose the first synchronous drain check (never to bypass confirmation).
    catcher_predicted_iters: Option<usize>,
    /// Learned iteration count for streaming wavefront refill, keyed by
    /// `(total_work, adaptive_stage)`.
    stream_predicted_iters: Option<(u64, u32, usize)>,
    /// Observed wall ms per streaming iteration for watchdog submission pacing.
    stream_iter_ms: Option<f64>,
}

impl SharedPathProbeState {
    fn observe_photon_drain(&mut self, drained_iters: usize) {
        self.photon_predicted_iters = Some(
            self.photon_predicted_iters.map_or(drained_iters, |prev| prev.max(drained_iters)),
        );
    }

    fn observe_catcher_drain(&mut self, drained_iters: usize) {
        self.catcher_predicted_iters = Some(
            self.catcher_predicted_iters.map_or(drained_iters, |prev| prev.max(drained_iters)),
        );
    }
}

/// View-level learned streaming wavefront iteration counts, shared across all
/// frame slots and warm re-recordings of a view.
#[derive(Clone, Default)]
pub(crate) struct SharedPathProbe(std::sync::Arc<std::sync::Mutex<SharedPathProbeState>>);

#[cfg(test)]
impl SharedPathProbe {
    pub(crate) fn take_photon_launches(&self) -> Vec<(usize, usize)> {
        std::mem::take(&mut self.0.lock().unwrap().photon_launches)
    }

    pub(crate) fn stream_snapshot(&self) -> (Option<usize>, Option<(u64, u32, usize)>) {
        let shared = self.0.lock().unwrap();
        (shared.photon_predicted_iters, shared.stream_predicted_iters)
    }
}

/// Test only: `max_rays` caps the streaming wavefront slot capacity. Every
/// transport wave records its admitted slot count, published primary queue
/// width, and whether refill or dense camera queue mode was active.
#[cfg(test)]
#[derive(Default)]
pub(crate) struct TestPathLaunches {
    pub max_rays: u32,
    pub rays: Vec<u32>,
    pub published: Vec<u32>,
    pub emitted: Vec<u32>,
    pub capture_map: bool,
    pub split_film: bool,
    pub reuse_first_map: bool,
    pub first_map: Option<wgpu::Buffer>,
    pub stop_after_reset: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    pub subsets: Vec<(usize, usize, usize)>,
    pub maps: Vec<(bool, wgpu::Buffer)>,
    pub refilled: bool,
    pub dense_camera: bool,
    pub film: Option<wgpu::Texture>,
    pub film_pixels: Vec<[[f32; 4]; 2]>,
}

#[cfg(test)]
impl TestPathLaunches {
    fn snapshot_map(&mut self, r: &crate::Renderer, encoder: &mut wgpu::CommandEncoder,
                    photon: &PhotonWavefront, finalized: bool) {
        if !self.capture_map { return; }
        let (buffer, offset, size) = &photon.map;
        let copy = PathFeedback::timing_readback(&r.device, *size);
        encoder.copy_buffer_to_buffer(buffer, *offset, &copy, 0, *size);
        self.maps.push((finalized, copy));
    }

    fn copy_film_pixel(&self, encoder: &mut wgpu::CommandEncoder, readback: &wgpu::Buffer, offset: u64) {
        if let Some(film) = &self.film {
            encoder.copy_texture_to_buffer(film.as_image_copy(), wgpu::TexelCopyBufferInfo {
                buffer: readback, layout: wgpu::TexelCopyBufferLayout { offset, ..Default::default() }
            }, wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 });
        }
    }
}

impl PathFeedback {
    pub(crate) fn new(device: &wgpu::Device, state_buffer: Option<wgpu::Buffer>, pool_address: u64, sample_batch: usize, probe: SharedPathProbe) -> Self {
        let readback = Self::timing_readback(device, if cfg!(test) { 64 } else { 16 });
        Self { position_only: false, probe, pool_address, sample_batch, direct_accumulate: false, film_clear: None, state_buffer, readback: std::sync::Mutex::new(readback) }
    }

    pub(crate) fn with_film(mut self, direct_accumulate: bool, film_clear: Option<FilmClear>) -> Self {
        self.direct_accumulate = direct_accumulate;
        self.film_clear = film_clear;
        self
    }

    fn clear_film_buffers(&self, encoder: &mut wgpu::CommandEncoder, f: &crate::view::ViewState) {
        let Some(clear) = &self.film_clear else { return };
        if f.nominal_sample { return; }
        if !f.nominal_sample && f.sample_index == 0 {
            if let Some(guides) = &clear.guides {
                encoder.clear_buffer(guides, 0, None);
            }
            if let Some(aovs) = &clear.aovs {
                encoder.clear_buffer(aovs, 0, None);
            }
        }
    }

    fn state(&self) -> &wgpu::Buffer {
        self.state_buffer.as_ref().expect("path state buffer")
    }

    fn timing_readback(device: &wgpu::Device, size: u64) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("path wavefront readback"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        })
    }

    fn queue_empty(&self, offset: u64, encoder: &mut wgpu::CommandEncoder,
                   r: &crate::Renderer, segments: &mut crate::command_finish::Segments) -> Result<bool> {
        let readback = self.readback.lock().unwrap();
        encoder.copy_buffer_to_buffer(self.state(), offset, &readback, 0, 4);
        let (submission, _) = segments.interop(r, encoder, "check next path queue");
        let (tx, rx) = std::sync::mpsc::channel();
        readback.map_async(wgpu::MapMode::Read, ..8, move |status| { let _ = tx.send(status); });
        r.wait(submission)?;
        rx.recv()??;
        let empty = readback.get_mapped_range(..8)[..4] == [0; 4];
        readback.unmap();
        Ok(empty)
    }

    fn stream_status(&self, stream: &StreamWavefront, parity: usize, total_work: u64,
                     encoder: &mut wgpu::CommandEncoder, r: &crate::Renderer,
                     segments: &mut crate::command_finish::Segments) -> Result<(u64, u32, u32)> {
        let mut readback = self.readback.lock().unwrap();
        let bytes = 16u64;
        if readback.size() < bytes {
            *readback = Self::timing_readback(&r.device, bytes.next_power_of_two());
        }
        let state = self.state();
        if stream.needs_refill {
            encoder.copy_buffer_to_buffer(state, stream.cursor_offset, &readback, 0, 4);
        }
        encoder.copy_buffer_to_buffer(state, stream.header_offsets[parity], &readback, 4, 4);
        if let Some(boundary) = stream.boundary_offsets {
            encoder.copy_buffer_to_buffer(state, boundary[parity], &readback, 8, 4);
        }
        if let Some(catcher) = &stream.catcher {
            encoder.copy_buffer_to_buffer(state, catcher.dispatch_offset, &readback, 12, 4);
        }
        let (submission, _) = segments.interop(r, encoder, "check stream wavefront");
        let (tx, rx) = std::sync::mpsc::channel();
        readback.map_async(wgpu::MapMode::Read, ..bytes, move |status| { let _ = tx.send(status); });
        r.wait(submission)?;
        rx.recv()??;
        let mapped = readback.get_mapped_range(..bytes);
        let cursor = if stream.needs_refill {
            u32::from_le_bytes(mapped[0..4].try_into().unwrap()) as u64
        } else {
            total_work
        };
        let closest = u32::from_le_bytes(mapped[4..8].try_into().unwrap());
        let boundary = if stream.boundary_offsets.is_some() {
            u32::from_le_bytes(mapped[8..12].try_into().unwrap())
        } else { 0 };
        let catcher_count = if stream.catcher.is_some() {
            u32::from_le_bytes(mapped[12..16].try_into().unwrap())
        } else { 0 };
        drop(mapped);
        readback.unmap();
        Ok((cursor, closest.saturating_add(boundary), catcher_count))
    }

    #[cfg(test)]
    fn observe_test_launch(
        &self,
        header_offset: u64,
        boundary_offset: Option<u64>,
        copy_film: bool,
        encoder: &mut wgpu::CommandEncoder,
        r: &crate::Renderer,
        segments: &mut crate::command_finish::Segments,
        test: &std::sync::Mutex<TestPathLaunches>,
    ) -> Result<()> {
        let mut readback = self.readback.lock().unwrap();
        let bytes = 48u64;
        if readback.size() < bytes {
            *readback = Self::timing_readback(&r.device, bytes.next_power_of_two());
        }
        let state = self.state();
        encoder.copy_buffer_to_buffer(state, header_offset, &readback, 0, 4);
        if let Some(boundary) = boundary_offset {
            encoder.copy_buffer_to_buffer(state, boundary, &readback, 4, 4);
        }
        let mut observation = test.lock().unwrap();
        if copy_film {
            observation.copy_film_pixel(encoder, &readback, 32);
        }
        let (submission, _) = segments.interop(r, encoder, "observe test stream launch");
        let (tx, rx) = std::sync::mpsc::channel();
        readback.map_async(wgpu::MapMode::Read, ..bytes, move |status| { let _ = tx.send(status); });
        r.wait(submission)?;
        rx.recv()??;
        let mapped = readback.get_mapped_range(..bytes);
        let closest = u32::from_le_bytes(mapped[0..4].try_into().unwrap());
        let boundary = if boundary_offset.is_some() {
            u32::from_le_bytes(mapped[4..8].try_into().unwrap())
        } else { 0 };
        if copy_film { observation.emitted.push(closest); }
        observation.published.push(closest.saturating_add(boundary));
        if copy_film && observation.film.is_some() {
            observation.film_pixels.push(bytemuck::pod_read_unaligned(&mapped[16..48]));
        }
        drop(mapped);
        readback.unmap();
        Ok(())
    }
}

/// Fully bound compute work. Optional pipelines are resolved while recording;
/// replay cannot request a pipeline that was not installed.
#[cfg(target_os="macos")]
pub(crate) type TraceVariant = crate::pipelines::Drawn<wgpu::ComputePipeline>;
#[cfg(not(target_os="macos"))]
pub(crate) type TraceVariant = crate::pipelines::Drawn<std::sync::Arc<dyn wgpu::hal::PathTraceExecutable>>;
/// Secondary-hit wavefront stages encoded around a GI or reflection trace dispatch.
#[derive(Clone)]
pub(crate) struct SecondaryWavefront {
    pub(crate) reset: wgpu::ComputePipeline,
    pub(crate) prefix: wgpu::ComputePipeline,
    pub(crate) scatter: wgpu::ComputePipeline,
    pub(crate) prepare_continue: Option<wgpu::ComputePipeline>,
    pub(crate) eval_globals: wgpu::BindGroup,
    pub(crate) eval_hits: wgpu::BindGroup,
    pub(crate) eval_units: Vec<crate::pipelines::Drawn<wgpu::ComputePipeline>>,
    pub(crate) shade: crate::pipelines::Drawn<wgpu::ComputePipeline>,
    pub(crate) continue_trace: Option<crate::pipelines::Drawn<wgpu::ComputePipeline>>,
    pub(crate) resolve: wgpu::ComputePipeline,
    pub(crate) prefix_bind: wgpu::BindGroup,
    pub(crate) wf_bind: wgpu::BindGroup,
    pub(crate) args: wgpu::Buffer,
    pub(crate) config_stride: u32,
    pub(crate) max_continue_rounds: u32,
}

#[derive(Clone)]
pub(crate) struct Dispatch {
    #[cfg(not(target_os="macos"))]
    pub(crate) native_dispatch: Option<[u32; 3]>,
    #[cfg(target_os="macos")]
    pub(crate) metal_args: Option<(wgpu::ComputePipeline, wgpu::BindGroup, wgpu::Buffer)>,
    path_position: Option<(usize,u32,usize,bool)>,
    pipeline: Option<wgpu::ComputePipeline>,
    trace: Option<TraceVariant>,
    variant: Option<crate::pipelines::Drawn<wgpu::ComputePipeline>>,
    wavefront: Option<std::sync::Arc<SecondaryWavefront>>,
    resolve_bind: Option<(wgpu::BindGroup, u32)>,
    bind: wgpu::BindGroup,
    groups: [u32; 3],
    dynamic_offset: Option<u32>,
    color_only: bool,
    /// Group 1 material tables, or screen reflection field storage.
    material: Option<wgpu::BindGroup>,
    /// Ray geometry and reflection record arrays as group 3.
    hits: Option<wgpu::BindGroup>,
    /// Group 2 read tables: irradiance and shared ray-visibility tables.
    read_table: Option<wgpu::BindGroup>,
    pub(crate) label: Option<String>,
}
fn path_stage_ready(mode: Option<u32>, specialized: bool, ready_mask: u64) -> bool {
    if let Some(mode) = mode {
        let program = crate::passes::path::stages::PathStage::of(mode % 64).program();
        (ready_mask & (1u64 << (program % 64))) != 0
    } else {
        specialized
    }
}

impl Dispatch {
    pub(crate) fn path_trace(executable: TraceVariant,
        bind: wgpu::BindGroup, material: wgpu::BindGroup, hits: wgpu::BindGroup, offset: u32, pixels: [u32; 3]) -> Self {
        Self { #[cfg(target_os="macos")] metal_args:None, #[cfg(not(target_os="macos"))] native_dispatch:None, path_position:None, pipeline: None, variant: None, wavefront: None, resolve_bind: None, trace: Some(executable), bind, groups: pixels,
            dynamic_offset: Some(offset), material: Some(material), hits: Some(hits), read_table: None, color_only: true, label: None }
    }

    fn path_stage_specialized(&self, specialized: bool, ready_mask: u64) -> bool {
        path_stage_ready(self.path_position.map(|(_, mode, _, _)| mode), specialized, ready_mask)
    }

    fn encode_trace(&self, encoder: &mut wgpu::CommandEncoder, height: u32, specialized: bool, ready_mask: u64) {
        self.encode_trace_dims(encoder,[self.groups[0],height,self.groups[2]],specialized,ready_mask);
    }
    pub(crate) fn at_path_stage(mut self, round:usize, mode:u32, band:usize, starts_tile:bool) -> Self {
        self.path_position=Some((round,mode,band,starts_tile));
        self
    }
    #[cfg(target_os="macos")]
    fn encode_metal_stage(&self, pass: &mut wgpu::ComputePass<'_>, dims: [u32; 3],
                          specialized: bool, prepared_queue: &mut Option<[u32; 3]>) {
        if let Some((pipeline,bind,_))=&self.metal_args {
            // Indirect stages consume a published queue. Their outputs go to
            // other queues or later rounds. Consecutive consumers of the same
            // input address can share the converted threadgroup dimensions.
            if *prepared_queue != Some(dims) {
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0,bind,self.dynamic_offset.as_slice());
                pass.dispatch_workgroups(1,1,1);
                *prepared_queue = Some(dims);
            }
        } else {
            *prepared_queue = None;
        }
        pass.set_pipeline(self.trace.as_ref().unwrap().current(specialized));
        pass.set_bind_group(0,&self.bind,self.dynamic_offset.as_slice());
        pass.set_bind_group(1,self.material.as_ref().unwrap(),&[]);
        pass.set_bind_group(3,self.hits.as_ref().unwrap(),&[]);
        if let Some((_,_,args))=&self.metal_args {
            pass.dispatch_workgroups_indirect(args,0);
        } else { pass.dispatch_workgroups(dims[0].div_ceil(crate::passes::path::GROUP_WIDTH),dims[1],dims[2]); }
    }
    #[cfg(not(target_os="macos"))]
    fn path_trace_launch(&self, dims: [u32; 3], specialized: bool) -> wgpu::hal::PathTraceLaunch {
        let trace = self.trace.as_ref().unwrap();
        let dimensions = self.native_dispatch.unwrap_or(dims);
        wgpu::hal::PathTraceLaunch {
            pipeline: trace.current(specialized).clone(),
            offset: self.dynamic_offset.unwrap(),
            dimensions,
        }
    }
    fn encode_trace_dims(&self, encoder:&mut wgpu::CommandEncoder, dims:[u32;3], specialized:bool, ready_mask: u64) {
        let stage_specialized = self.path_stage_specialized(specialized, ready_mask);
        #[cfg(target_os="macos")]
        {
            let mut pass=encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: self.label.as_deref().or(Some("path trace")),
                timestamp_writes: None,
            });
            self.encode_metal_stage(&mut pass,dims,stage_specialized,&mut None);
        }
        #[cfg(not(target_os="macos"))]
        unsafe {
            let launch = self.path_trace_launch(dims, stage_specialized);
            encoder.trace_path(launch.pipeline,
                [&self.bind, self.material.as_ref().unwrap(), self.hits.as_ref().unwrap()],
                launch.offset, launch.dimensions);
        }
    }

    pub(crate) fn encode_packet(&self,encoder:&mut wgpu::CommandEncoder,specialized:bool) {
        if self.trace.is_some() { self.encode_trace(encoder, self.groups[1], specialized, if specialized { !0u64 } else { 0 }); return; }
        let timestamps = moda_engine::gpu_profile::pass_timestamps();
        let mut pass=encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: moda_engine::gpu_profile::compute_writes(&timestamps) });
        self.encode_raster(&mut pass, specialized);
    }

    pub(crate) fn workgroups(&self) -> u32 {
        self.groups.into_iter().product()
    }

    pub(crate) fn encode_raster(&self, pass: &mut wgpu::ComputePass<'_>, specialized: bool) {
        let [x, y, z] = self.groups;
        let Some(wf) = &self.wavefront else {
            self.bind_compute(pass, specialized);
            pass.dispatch_workgroups(x, y, z);
            return;
        };
        let run_eval_and_shade = |pass: &mut wgpu::ComputePass<'_>| {
            pass.set_pipeline(&wf.prefix);
            pass.set_bind_group(0, &wf.prefix_bind, &[]);
            pass.dispatch_workgroups(1, 1, 1);

            pass.set_pipeline(&wf.scatter);
            pass.set_bind_group(0, &wf.wf_bind, &[0]);
            pass.dispatch_workgroups_indirect(&wf.args, 0);

            let material = self.material.as_ref().expect("wavefront material bind group");
            for (b, unit) in wf.eval_units.iter().enumerate() {
                pass.set_pipeline(unit.current(specialized));
                pass.set_bind_group(0, &wf.eval_globals, &[]);
                pass.set_bind_group(1, material, &[]);
                pass.set_bind_group(3, &wf.eval_hits, &[]);
                pass.set_bind_group(4, &wf.wf_bind, &[(b as u32 + 1) * wf.config_stride]);
                pass.dispatch_workgroups_indirect(&wf.args, 32 + 16 * (b as u64 + 1));
            }

            pass.set_pipeline(wf.shade.current(specialized));
            self.bind_groups(pass);
            pass.set_bind_group(4, &wf.wf_bind, &[0]);
            pass.dispatch_workgroups_indirect(&wf.args, 0);
        };

        pass.set_pipeline(&wf.reset);
        pass.set_bind_group(0, &wf.prefix_bind, &[]);
        pass.dispatch_workgroups(1, 1, 1);

        self.bind_compute(pass, specialized);
        pass.set_bind_group(4, &wf.wf_bind, &[0]);
        pass.dispatch_workgroups(x, y, z);

        run_eval_and_shade(pass);

        if wf.max_continue_rounds > 0
            && let (Some(prep), Some(cont)) = (&wf.prepare_continue, &wf.continue_trace)
        {
            for _ in 0..wf.max_continue_rounds {
                pass.set_pipeline(prep);
                pass.set_bind_group(0, &wf.prefix_bind, &[]);
                pass.dispatch_workgroups(1, 1, 1);

                pass.set_pipeline(cont.current(specialized));
                self.bind_groups(pass);
                pass.set_bind_group(4, &wf.wf_bind, &[0]);
                pass.dispatch_workgroups_indirect(&wf.args, 16);

                run_eval_and_shade(pass);
            }
        }

        pass.set_pipeline(&wf.resolve);
        let (res_bind, res_off) = self.resolve_bind.as_ref().expect("wavefront resolve bind group");
        pass.set_bind_group(0, res_bind, &[*res_off]);
        pass.dispatch_workgroups(x, y, z);
    }

    fn bind_groups(&self, pass: &mut wgpu::ComputePass<'_>) {
        pass.set_bind_group(0, &self.bind, self.dynamic_offset.as_slice());
        if let Some(bind) = &self.material { pass.set_bind_group(1, bind, &[]); }
        if let Some(bind) = &self.read_table { pass.set_bind_group(2, bind, &[]); }
        if let Some(bind) = &self.hits { pass.set_bind_group(3, bind, &[]); }
    }

    fn bind_compute(&self, pass: &mut wgpu::ComputePass<'_>, specialized: bool) {
        pass.set_pipeline(self.variant.as_ref().map_or(self.pipeline.as_ref().unwrap(), |p| p.current(specialized)));
        self.bind_groups(pass);
    }

    pub(crate) fn new(
        pipeline: &wgpu::ComputePipeline,
        bind: wgpu::BindGroup,
        groups: [u32; 3],
    ) -> Self {
        Self {
            #[cfg(target_os="macos")] metal_args:None, #[cfg(not(target_os="macos"))] native_dispatch:None,
            path_position: None,
            pipeline: Some(pipeline.clone()),
            trace: None,
            variant: None,
            wavefront: None,
            resolve_bind: None,
            bind,
            groups,
            dynamic_offset: None,
            color_only: true,
            material: None,
            hits: None,
            read_table: None,
            label: None,
        }
    }
    pub(crate) fn with_wavefront(mut self, wavefront: std::sync::Arc<SecondaryWavefront>) -> Self {
        self.wavefront = Some(wavefront);
        self
    }
    pub(crate) fn with_resolve_bind(mut self, bind: wgpu::BindGroup, offset: u32) -> Self {
        self.resolve_bind = Some((bind, offset));
        self
    }
    pub(crate) fn with_label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }
    pub(crate) fn with_pipeline(mut self, pipeline: crate::pipelines::Drawn<wgpu::ComputePipeline>) -> Self {
        self.variant = Some(pipeline);
        self
    }

    pub(crate) fn with_offset(mut self, offset: u32) -> Self {
        self.dynamic_offset = Some(offset);
        self
    }
    pub(crate) fn with_material(mut self, material: &wgpu::BindGroup) -> Self {
        self.material = Some(material.clone());
        self
    }
    pub(crate) fn with_hits(mut self, hits: wgpu::BindGroup) -> Self {
        self.hits = Some(hits);
        self
    }
    pub(crate) fn with_read_table(mut self, table: Option<wgpu::BindGroup>) -> Self {
        self.read_table = table;
        self
    }
    /// The dispatch also writes the control targets, not only colour.
    pub(crate) fn all_targets(mut self) -> Self {
        self.color_only = false;
        self
    }
}
pub(crate) struct AdaptiveCheckpoints {
    pub(crate) support: Dispatch,
    pub(crate) reductions: Vec<Dispatch>,
}

/// Prebuilt ping-pong round templates for a photon light pass preceding a
/// streaming eye wavefront.
pub(crate) struct PhotonWavefront {
    #[cfg(test)]
    pub(crate) map: (wgpu::Buffer, u64, u64),
    pub(crate) finalize: Dispatch,
    pub(crate) interval: usize,
    pub(crate) init: Vec<Dispatch>,
    pub(crate) even: Vec<Dispatch>,
    pub(crate) odd: Vec<Dispatch>,
}

/// Stage profiling selection observed directly on the streaming wavefront.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StreamStageProfile {
    Queues,
    Mode(u32),
}

impl StreamStageProfile {
    fn matches(self, mode: u32) -> bool {
        match self {
            Self::Queues => crate::passes::path::stages::PathStage::of(mode % 64).queue_word().is_some(),
            Self::Mode(selected) => mode == selected,
        }
    }
}

/// Prebuilt ping-pong templates for a shadow-catcher reference sub-pass paired
/// with a streaming wavefront. Pinned catcher slots hold their Pass-0 state
/// until this sub-pass commits them and releases the pool for the next wave.
pub(crate) struct CatcherWavefront {
    pub(crate) init: Vec<Dispatch>,
    pub(crate) even: Vec<Dispatch>,
    pub(crate) odd: Vec<Dispatch>,
    pub(crate) resume: Vec<Dispatch>,
    pub(crate) dispatch_offset: u64,
}

pub(crate) fn delivery_count(sample: usize, end: usize, batch: usize) -> usize {
    (batch - sample % batch).min(end - sample)
}

/// A deferred launch fills the whole interval, including rows a later
/// exposure window will consume. Direct launches regenerate the light map
/// when delivery resumes partway through an interval.
pub(crate) fn transport_planes(sample: usize, budget: usize, batch: usize,
                               direct_count: Option<usize>) -> usize {
    direct_count.unwrap_or_else(|| {
        if sample % batch == 0 { batch.min(budget.saturating_sub(sample)) } else { 0 }
    })
}

pub(crate) fn film_windows(pixels: u64, window: u64) -> impl Iterator<Item = (usize, u64)> {
    (0..pixels).step_by(window as usize).map(move |start| window.min(pixels - start)).enumerate()
}

pub(crate) struct FilmWindows {
    pub(crate) pixels: u64,
    pub(crate) ranges: wgpu::Buffer,
    pub(crate) offset: u64,
    pub(crate) clear: (u64, u64),
    pub(crate) publish: Vec<Dispatch>,
}

/// Prebuilt ping-pong round templates for a streaming wavefront (both refill
/// mode when `total_work > capacity` and zero-refill fast mode with dense
/// round-0 camera queue when `total_work <= capacity`).
pub(crate) struct StreamWavefront {
    pub(crate) film: Option<FilmWindows>,
    pub(crate) photon: Option<PhotonWavefront>,
    pub(crate) catcher: Option<CatcherWavefront>,
    pub(crate) first_even: Option<Vec<Dispatch>>,
    pub(crate) even: Vec<Dispatch>,
    pub(crate) odd: Vec<Dispatch>,
    pub(crate) needs_refill: bool,
    pub(crate) capacity: u32,
    pub(crate) pixel_count: u64,
    pub(crate) scheduled_rounds: usize,
    pub(crate) adaptive_pilot: Option<usize>,
    pub(crate) cursor_offset: u64,
    pub(crate) header_offsets: [u64; 2],
    pub(crate) boundary_offsets: Option<[u64; 2]>,
    pub(crate) profile: Option<StreamStageProfile>,
}

/// In zero-refill mode (`total_work <= capacity`), every path starts at round 0
/// and is guaranteed to terminate within `scheduled_rounds` rounds. When
/// `scheduled_rounds` is at most this bound, encoding all rounds in one
/// submission avoids the mid-span CPU-GPU sync stall (`stream_status`), which
/// costs more than empty indirect tail rounds on both Vulkan and Metal.
const ZERO_REFILL_NO_POLL_ROUNDS: usize = 24;

fn next_photon_check(iter: usize, predicted: Option<usize>, max_iters: usize) -> usize {
    let target = if iter == 0 {
        predicted.unwrap_or(1)
    } else if iter < 6 {
        iter + 1
    } else if iter < 10 {
        iter + 2
    } else {
        iter + 4
    };
    target.clamp(iter + 1, max_iters.max(1))
}

/// Drive a ping-pong photon light pass until the next closest-hit queue is
/// synchronously confirmed empty or `max_iters` rounds have run. Keeping
/// `predicted` decoupled from completion ensures eye shading never consumes
/// an incomplete photon map when a later batch outlives earlier ones.
fn drive_photon_wavefront(
    max_iters: usize,
    predicted: Option<usize>,
    mut run_batch: impl FnMut(usize, usize) -> Result<bool>,
) -> Result<usize> {
    let max_iters = max_iters.max(1);
    let mut iter = 0usize;
    let mut next = next_photon_check(0, predicted, max_iters);
    loop {
        let target = next.clamp(iter + 1, max_iters);
        let drained = run_batch(iter, target)?;
        iter = target;
        if iter >= max_iters || drained {
            return Ok(iter);
        }
        next = next_photon_check(iter, predicted, max_iters);
    }
}

/// Worst-case round count for a streaming wavefront to drain `total_work` items
/// when each path survives at most `scheduled_rounds` rounds and `reset_all`
/// triggers refills when active plus pinned slots fit in a quarter of the pool (admitting at least
/// `capacity - (capacity >> 2)` slots per refill, i.e. >= 3/4 of capacity).
fn stream_wavefront_safety_bound(total_work: u64, capacity: u32, scheduled_rounds: usize) -> usize {
    let capacity = u64::from(capacity.max(1));
    let min_refill = (capacity - (capacity >> 2)).max(1);
    let max_refills = total_work.saturating_sub(capacity).div_ceil(min_refill);
    let rounds = scheduled_rounds.max(1) as u64;
    usize::try_from(max_refills.saturating_add(1).saturating_mul(rounds)).unwrap_or(usize::MAX)
}

/// Drive streaming wavefront batches until the observed drain predicate
/// (`active == 0 && cursor >= total_work`) holds, keeping the pacing predictor
/// independent of the completion decision. Returns a device diagnostic if the
/// queue stalls for `scheduled_rounds` rounds without advancing `cursor` (or
/// draining once `cursor >= total_work`), or still has not drained at the
/// worst-case safety bound for 3/4-capacity refills.
fn drive_stream_wavefront_capped(
    total_work: u64,
    capacity: u32,
    scheduled_rounds: usize,
    initial_check: usize,
    catcher_refill: bool,
    mut run_batch: impl FnMut(usize, usize) -> Result<Option<(u64, u32)>>,
) -> Result<Option<usize>> {
    if total_work == 0 {
        return Ok(Some(0));
    }
    let stall_rounds = scheduled_rounds.max(1);
    let safety_bound = stream_wavefront_safety_bound(total_work, capacity, stall_rounds);
    let mut next_check = initial_check.max(1);
    let mut iter = 0usize;
    let mut last_cursor = total_work.min(u64::from(capacity));
    let mut last_progress_iter = 0usize;
    loop {
        // A pinned pool needs host replay before it can refill. Poll at
        // lifetime boundaries even if the predictor spans several pools.
        // In each such window either a GPU refill ran or all paths have
        // finished and the host can release the pins and refill now.
        if catcher_refill {
            next_check = next_check.min(iter.saturating_add(stall_rounds - iter % stall_rounds));
        }
        let target = next_check.min(safety_bound).max(iter.saturating_add(1)).min(safety_bound);
        let Some((cursor, active)) = run_batch(iter, target)? else {
            return Ok(None);
        };
        iter = target;
        if active == 0 && cursor >= total_work {
            return Ok(Some(iter));
        }
        let observed_cursor = cursor.min(total_work);
        if observed_cursor > last_cursor {
            last_cursor = observed_cursor;
            last_progress_iter = iter;
        } else if iter.saturating_sub(last_progress_iter) >= stall_rounds {
            return Err(crate::failure::device(anyhow::anyhow!(
                "path streaming wavefront stalled after {iter} rounds without draining \
                 (cursor {cursor}/{total_work}, active {active}, capacity {capacity}, \
                 no progress for {} rounds, max path lifetime {stall_rounds} rounds)",
                iter - last_progress_iter,
            )));
        }
        if iter >= safety_bound {
            return Err(crate::failure::device(anyhow::anyhow!(
                "path streaming wavefront exceeded safety bound of {safety_bound} rounds without draining \
                 (cursor {cursor}/{total_work}, active {active}, capacity {capacity}, \
                 scheduled_rounds {stall_rounds})"
            )));
        }
        let step = estimate_stream_step(iter, cursor, total_work, active, capacity).max(1);
        next_check = iter.saturating_add(step);
    }
}

#[cfg(test)]
fn drive_stream_wavefront(
    total_work: u64,
    capacity: u32,
    scheduled_rounds: usize,
    initial_check: usize,
    mut run_batch: impl FnMut(usize, usize) -> Result<(u64, u32)>,
) -> Result<usize> {
    drive_stream_wavefront_capped(total_work, capacity, scheduled_rounds, initial_check, false, |start, target| {
        let (cursor, active) = run_batch(start, target)?;
        Ok(Some((cursor, active)))
    }).map(|rounds| rounds.expect("uninterrupted test batch"))
}

fn estimate_stream_step(iter: usize, cursor: u64, total_work: u64, active: u32, capacity: u32) -> usize {
    if cursor < total_work {
        if active == 0 {
            return 1;
        }
        let remaining = total_work - cursor;
        let refilled = cursor.saturating_sub(u64::from(capacity));
        let rate = if iter > 0 && refilled > 0 {
            refilled as f64 / iter as f64
        } else {
            (u64::from(capacity) / 4).max(1) as f64
        };
        let est = (remaining as f64 / rate).ceil() as usize;
        if est > 32 { (est * 3 / 4).max(32) } else { est.max(2) }
    } else if active >= 16_384 {
        5
    } else if active >= 2_048 {
        4
    } else if active >= 256 {
        3
    } else {
        2
    }
}

fn encode_path_band(
    encoder: &mut wgpu::CommandEncoder,
    dispatches: &[Dispatch],
    color_enabled: bool,
    specialized: bool,
    path_ready_mask: u64,
) {
    let mut sequence = dispatches.iter().filter(|d| !d.color_only || color_enabled).peekable();
    if let Some(&first) = sequence.peek() {
        #[cfg(target_os = "macos")]
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            let mut prepared_queue = None;
            for dispatch in sequence {
                let stage_specialized = dispatch.path_stage_specialized(specialized, path_ready_mask);
                dispatch.encode_metal_stage(&mut pass, dispatch.groups, stage_specialized, &mut prepared_queue);
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            let groups = [&first.bind, first.material.as_ref().unwrap(), first.hits.as_ref().unwrap()];
            let launches = sequence
                .inspect(|d| debug_assert!(d.bind == first.bind, "a native path sequence spans bind groups"))
                .map(|d| d.path_trace_launch(d.groups, d.path_stage_specialized(specialized, path_ready_mask)))
                .collect();
            unsafe { encoder.trace_path_sequence(groups, launches); }
        }
    }
}

fn encode_stream_round(
    encoder: &mut wgpu::CommandEncoder,
    dispatches: &[Dispatch],
    round: usize,
    profile: Option<StreamStageProfile>,
    marker: Option<&crate::timing::Marker>,
    f: &crate::view::ViewState,
    r: &crate::Renderer,
    segments: &mut crate::command_finish::Segments,
    feedback: &PathFeedback,
    specialized: bool,
    path_ready_mask: u64,
) -> Result<()> {
    let Some(profile) = profile else {
        encode_path_band(encoder, dispatches, f.color_enabled, specialized, path_ready_mask);
        return Ok(());
    };
    let at = timing::query("profile stage 0");
    let mut start = 0usize;
    for (index, dispatch) in dispatches.iter().enumerate() {
        let (_, mode, tile, _) = dispatch.path_position.unwrap();
        if !profile.matches(mode) || (dispatch.color_only && !f.color_enabled) {
            continue;
        }
        if start < index {
            encode_path_band(encoder, &dispatches[start..index], f.color_enabled, specialized, path_ready_mask);
        }
        let resolve = r.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stream path stage timestamps"), size: 256, mapped_at_creation: false,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
        });
        let readback = r.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stream path stage dimensions and timestamps"), size: 32, mapped_at_creation: false,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        });
        let [x, y, z] = dispatch.groups;
        if z == 0 {
            let address = u64::from(x) | (u64::from(y) << 32);
            encoder.copy_buffer_to_buffer(feedback.state(), address - feedback.pool_address, &readback, 16, 12);
        }
        #[cfg(target_os = "macos")]
        {
            let _ = marker;
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                    query_set: &f.queries,
                    beginning_of_pass_write_index: Some(at),
                    end_of_pass_write_index: Some(at + 1),
                }),
            });
            let stage_specialized = dispatch.path_stage_specialized(specialized, path_ready_mask);
            dispatch.encode_metal_stage(&mut pass, dispatch.groups, stage_specialized, &mut None);
        }
        #[cfg(not(target_os = "macos"))]
        {
            if let Some(m) = marker { m.encode(encoder, &f.queries, at); } else { encoder.write_timestamp(&f.queries, at); }
            encode_path_band(encoder, std::slice::from_ref(dispatch), f.color_enabled, specialized, path_ready_mask);
            if let Some(m) = marker { m.encode(encoder, &f.queries, at + 1); } else { encoder.write_timestamp(&f.queries, at + 1); }
        }
        encoder.resolve_query_set(&f.queries, at..at + 2, &resolve, 0);
        encoder.copy_buffer_to_buffer(&resolve, 0, &readback, 0, 16);
        let (submission, _) = segments.interop(r, encoder, "after stream path stage profile");
        let (tx, rx) = std::sync::mpsc::channel();
        readback.map_async(wgpu::MapMode::Read, .., move |result| { let _ = tx.send(result); });
        r.wait(submission)?;
        rx.recv()??;
        let bytes = readback.get_mapped_range(..);
        let ticks: Vec<u64> = bytemuck::pod_collect_to_vec(&bytes[..16]);
        let read: Vec<u32> = if z == 0 { bytemuck::pod_collect_to_vec(&bytes[16..28]) } else { Vec::new() };
        let dimensions: &[u32] = if z == 0 { &read } else { &dispatch.groups };
        let items: u64 = dimensions.iter().map(|&n| u64::from(n)).product();
        let ms = timing::elapsed_ms(ticks[0], ticks[1], r.queue.get_timestamp_period()).context("invalid path stage timestamps")?;
        let _ = writeln!(std::io::stderr(), "path stage profile sample={} tile={tile} round={round} mode={mode} items={items} gpu_ms={ms:.6}", f.sample_index);
        start = index + 1;
    }
    if start < dispatches.len() {
        encode_path_band(encoder, &dispatches[start..], f.color_enabled, specialized, path_ready_mask);
    }
    Ok(())
}

/// The prebuilt compute work of one step. Clears and begin timing belong to the
/// first encoded range; end timing belongs to the last.
pub(crate) struct Compute {
    label: &'static str,
    span: &'static str,
    nested_path: bool,
    /// Binds the view's colour output as group 1.
    output: bool,
    dispatches: Vec<Dispatch>,
    stream: Option<StreamWavefront>,
    raster_work: Option<crate::raster_budget::Work>,
    /// Maximum dispatches per submission segment; zero keeps the step together.
    separate: usize,
    /// Shared state buffer and probe handle for streaming path wavefronts.
    feedback: Option<std::sync::Arc<PathFeedback>>,
    clear: Vec<wgpu::Buffer>,
    marker: Option<crate::timing::Marker>,
    begin: bool,
    end: bool,
}
impl Compute {
    fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        queries: &wgpu::QuerySet,
        output: &wgpu::BindGroup,
        color_enabled: bool,
        specialized: bool,
        path_ready_mask: u64,
        range: std::ops::Range<usize>,
    ) {
        let first = range.start == 0;
        let begin = self.begin && first;
        let end = self.end && range.end == self.dispatches.len();
        let separate_begin=begin && !self.clear.is_empty();
        if separate_begin {self.marker.as_ref().expect("installed compositor timing marker").encode(encoder,queries,timing::query(self.span));}
        if first { for buffer in &self.clear { encoder.clear_buffer(buffer,0,None); } }
        if self.dispatches.get(range.start).is_some_and(|d|d.trace.is_some()) {
            let stamp=|encoder:&mut wgpu::CommandEncoder,index|{
                if let Some(marker)=&self.marker {marker.encode(encoder,queries,index);}
                else {encoder.write_timestamp(queries,index);}
            };
            if begin && !separate_begin {
                #[cfg(not(target_os="macos"))]
                stamp(encoder,timing::query(self.span));
            }
            let dispatches=&self.dispatches[range];
            #[cfg(target_os="macos")]
            {
                if dispatches.iter().all(|d|d.path_position.is_some()) {
                    let bands=dispatches.iter().filter_map(|d|d.path_position.map(|p|p.2+1)).max().unwrap_or(0);
                    let first_band=dispatches.iter().filter_map(|d|d.path_position.map(|p|p.2)).min().unwrap_or(0);
                    let active_bands: Vec<usize> = (first_band..bands)
                        .filter(|&band| dispatches.iter().any(|d| d.path_position.unwrap().2 == band && (!d.color_only || color_enabled)))
                        .collect();
                    if active_bands.is_empty() {
                        if let Some(marker) = &self.marker {
                            if (begin && !separate_begin) || end {
                                marker.encode_timestamps(encoder, wgpu::ComputePassTimestampWrites {
                                    query_set: queries,
                                    beginning_of_pass_write_index: (begin && !separate_begin).then_some(timing::query(self.span)),
                                    end_of_pass_write_index: end.then_some(timing::query(self.span) + 1),
                                });
                            }
                        } else {
                            if begin && !separate_begin { stamp(encoder, timing::query(self.span)); }
                            if end { stamp(encoder, timing::query(self.span) + 1); }
                        }
                    } else {
                        let first_active = active_bands[0];
                        let last_active = *active_bands.last().unwrap();
                        for band in active_bands {
                            let write_begin = begin && !separate_begin && band == first_active;
                            let write_end = end && band == last_active;
                            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                                label: Some(self.label),
                                timestamp_writes: (write_begin || write_end).then_some(wgpu::ComputePassTimestampWrites {
                                    query_set: queries,
                                    beginning_of_pass_write_index: write_begin.then_some(timing::query(self.span)),
                                    end_of_pass_write_index: write_end.then_some(timing::query(self.span) + 1),
                                }),
                            });
                            let mut prepared_queue = None;
                            for dispatch in dispatches.iter().filter(|d| d.path_position.unwrap().2 == band && (!d.color_only || color_enabled)) {
                                let stage_specialized = dispatch.path_stage_specialized(specialized, path_ready_mask);
                                dispatch.encode_metal_stage(&mut pass, dispatch.groups, stage_specialized, &mut prepared_queue);
                            }
                        }
                    }
                } else {
                    if begin && !separate_begin { stamp(encoder, timing::query(self.span)); }
                    for dispatch in dispatches {
                        if !dispatch.color_only || color_enabled { dispatch.encode_trace(encoder, dispatch.groups[1], specialized, path_ready_mask); }
                    }
                    if end { stamp(encoder, timing::query(self.span) + 1); }
                }
                return;
            }
            #[cfg(not(target_os="macos"))]
            {
                if dispatches.iter().all(|d|d.path_position.is_some()) {
                    // Bands own disjoint pixels and path storage. Finish the sequence
                    // for one band while its descriptors remain in scope.
                    let bands=dispatches.iter().filter_map(|d|d.path_position.map(|p|p.2+1)).max().unwrap_or(0);
                    let first_band=dispatches.iter().filter_map(|d|d.path_position.map(|p|p.2)).min().unwrap_or(0);
                    for band in first_band..bands {
                        let mut sequence=dispatches.iter().filter(|d|d.path_position.unwrap().2==band && (!d.color_only || color_enabled)).peekable();
                        if let Some(&first)=sequence.peek() {
                            let groups=[&first.bind,first.material.as_ref().unwrap(),first.hits.as_ref().unwrap()];
                            // One band's stages share one settings page (passes::path).
                            let launches=sequence.inspect(|d|debug_assert!(d.bind==first.bind,"a native path sequence spans bind groups"))
                                .map(|d| d.path_trace_launch(d.groups, d.path_stage_specialized(specialized, path_ready_mask))).collect();
                            unsafe {encoder.trace_path_sequence(groups,launches);}
                        }
                    }
                } else {
                    for dispatch in dispatches {
                        if !dispatch.color_only || color_enabled {dispatch.encode_trace(encoder,dispatch.groups[1],specialized,path_ready_mask);}
                    }
                }
                if end {stamp(encoder,timing::query(self.span)+1);}
                return;
            }
        }
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(self.label),
            timestamp_writes: ((begin && !separate_begin) || end).then_some(wgpu::ComputePassTimestampWrites {
                query_set: queries,
                beginning_of_pass_write_index: (begin && !separate_begin).then_some(timing::query(self.span)),
                end_of_pass_write_index: end.then_some(timing::query(self.span) + 1),
            }),
        });
        for dispatch in &self.dispatches[range] {
            if dispatch.color_only && !color_enabled {
                continue;
            }
            pass.set_pipeline(dispatch.variant.as_ref().map_or(dispatch.pipeline.as_ref().unwrap(), |pipeline|pipeline.current(specialized)));
            if self.output {
                pass.set_bind_group(1, output, &[]);
            }
            pass.set_bind_group(0, &dispatch.bind, dispatch.dynamic_offset.as_slice());
            if let Some(material) = &dispatch.material {
                pass.set_bind_group(1, material, &[]);
            }
            if let Some(table) = &dispatch.read_table {
                pass.set_bind_group(2, table, &[]);
            }
            if let Some(hits) = &dispatch.hits {
                pass.set_bind_group(3, hits, &[]);
            }

            let [x, y, z] = dispatch.groups;
            pass.dispatch_workgroups(x, y, z);
        }
    }
}

pub(crate) enum Work {
    /// Encoded by its pass module over the view's or slot's prebuilt objects.
    Encode,
    Compute(Compute),
    /// Adaptive path checkpoint reductions: run before any transport or
    /// publication step of a sample, whether or not that sample starts a batch.
    PathPilot(AdaptiveCheckpoints),
}
/// One recorded step of a view: built once when the view is created.
pub(crate) struct Step {
    pub pass: Pass,
    pub run: Run,
    pub work: Work,
}
impl Step {
    pub(crate) fn has_nested_path_spans(&self) -> bool {
        matches!(&self.work, Work::Compute(work) if work.nested_path)
    }
    #[cfg(test)]
    pub(crate) fn path_stream_admission(&self) -> Option<(u32, bool)> {
        let Work::Compute(work) = &self.work else { return None };
        let stream = work.stream.as_ref()?;
        Some((stream.capacity, stream.needs_refill))
    }
    #[cfg(test)]
    pub(crate) fn path_photon_map_bytes(&self) -> Option<u64> {
        let Work::Compute(work) = &self.work else { return None };
        Some(work.stream.as_ref()?.photon.as_ref()?.map.2)
    }
    pub(crate) fn direct_accumulate_batch(&self) -> Option<usize> {
        let Work::Compute(work) = &self.work else { return None };
        let feedback = work.feedback.as_ref()?;
        (feedback.direct_accumulate && feedback.sample_batch > 1).then_some(feedback.sample_batch)
    }
    pub(crate) fn is_position_transport(&self) -> bool {
        matches!(&self.work, Work::Compute(work) if work.feedback.as_ref().is_some_and(|f| f.position_only))
    }
    pub(crate) fn has_path_work(&self, sample: usize, nominal: bool) -> bool {
        let Work::Compute(work) = &self.work else { return true };
        let Some(feedback) = &work.feedback else { return true };
        if feedback.position_only { return sample == 0 && !nominal; }
        nominal || work.stream.is_none() || feedback.direct_accumulate || sample % feedback.sample_batch == 0
    }
    pub(crate) fn needs_interop(&self)->bool {
        matches!(&self.work,Work::Compute(work) if work.feedback.is_some())
    }
    pub(crate) fn separates(&self) -> bool {
        matches!(&self.work, Work::Compute(work) if work.separate>0)
    }
    /// Only queries written by this recorded step may be resolved. Call after
    /// checking the step's run bit, using the same view as the encoder.
    pub(crate) fn timestamp_mask(&self, view: &crate::view::ViewState) -> u128 {
        if self.pass==Pass::Reflections && view.decoupled.as_ref().is_some_and(|v|v.packets) {return 0;}
        let mask = |name| crate::timing::mask(name);
        match &self.work {
            Work::PathPilot(_) => 0,
            Work::Compute(work) => mask(work.span),
            Work::Encode => match self.pass {
                Pass::Deform => mask("deform"),
                Pass::Rays => mask("acceleration structures"),
                Pass::Probes => mask("probes"),
                Pass::Fibre => mask("fibre"),
                Pass::Images => mask("images"),
                Pass::ImageInputs => mask("image inputs"),
                Pass::Depth => mask("depth"),
                Pass::Visibility if view.decoupled.as_ref().is_some_and(|v|v.packets) => 0,
                Pass::Visibility => mask("visibility"),
                // Banded shading interleaves its stages: one "shade" span covers them.
                Pass::Shade if view.decoupled.as_ref().is_some_and(|v| v.packets || v.bands > 1) => mask("shade"),
                Pass::Shade => mask("shade") | mask("material compose") | if view.decoupled.as_ref().is_some_and(crate::passes::decoupled::classified) {mask("material classify")} else {0},
                Pass::Refraction => mask("refraction"),
                Pass::Clusters if view.lighting.clusters.is_some() => mask("clusters"),
                Pass::Forward => mask("forward"),
                Pass::SubsurfaceCompose if view.subsurface.is_some() => mask("subsurface_compose"),
                // The controls pass finishes the transparency interval; path
                // controls also start it because there is no raster colour pass.
                Pass::TransparentControls if !view.transparent_order.is_empty() => mask("transparency"),
                _ => 0,
            },
        }
    }
}
/// Collects the compute work pass modules build while a view is created.
#[derive(Default)]
pub(crate) struct Recorder {
    steps: Vec<(Pass, Compute)>,
    path_pilot: Option<AdaptiveCheckpoints>,
}
impl Recorder {
    pub(crate) fn prepend_steps(&mut self, prefix: Self) {
        debug_assert!(prefix.path_pilot.is_none());
        self.steps.splice(..0, prefix.steps);
    }

    pub(crate) fn compute(
        &mut self,
        pass: Pass,
        label: &'static str,
        span: &'static str,
        output: bool,
        dispatches: Vec<Dispatch>,
    ) {
        debug_assert!(pass.is_compute() && (matches!(pass, Pass::Compositor | Pass::Ao | Pass::Reflections | Pass::Path) || self.steps.iter().all(|(p, _)| *p != pass)));
        self.steps.push((
            pass,
            Compute {
                label,
                span,
                output,
                separate: 0,
                feedback:None,
                raster_work: None,
                dispatches,
                stream: None,
                nested_path: false,
                clear: Vec::new(),
                marker: None,
                begin: true,
                end: true,
            },
        ));
    }
    pub(crate) fn compute_raster(
        &mut self, pass: Pass, label: &'static str, span: &'static str, work: crate::raster_budget::Work,
    ) {
        self.compute(pass, label, span, false, Vec::new());
        self.steps.last_mut().unwrap().1.raster_work = Some(work);
    }

    pub(crate) fn feedback_last(&mut self, r:&crate::Renderer, feedback:Option<std::sync::Arc<PathFeedback>>) {
        if r.adapter_info.backend==wgpu::Backend::Metal {
            self.steps.last_mut().unwrap().1.marker=Some(r.timestamp_marker.get_or_init(||timing::Marker::new(r)).clone());
        }
        self.steps.last_mut().unwrap().1.feedback=feedback;
    }
    pub(crate) fn stream_last(&mut self, stream: StreamWavefront) {
        self.steps.last_mut().unwrap().1.stream = Some(stream);
    }
    pub(crate) fn path_pilot(&mut self, dispatch: AdaptiveCheckpoints) {
        debug_assert!(self.path_pilot.is_none(), "path pilot checkpoints already recorded");
        self.path_pilot = Some(dispatch);
    }
    pub(crate) fn separate_last_every(&mut self,dispatches:usize) {
        assert!(dispatches>0);
        self.steps.last_mut().expect("recorded compute step").1.separate = dispatches;
    }
    pub(crate) fn compositor(&mut self, stage: Pass, dispatches:Vec<Dispatch>, clear:Vec<wgpu::Buffer>, marker:Option<crate::timing::Marker>) {
        self.compute(stage,"compositor image pass","compositor",false,dispatches);
        self.steps.last_mut().unwrap().1.clear=clear;
        self.steps.last_mut().unwrap().1.marker=marker;
    }
}

#[derive(Clone, PartialEq, Eq, Hash)]
enum Key {
    Texture {
        size: wgpu::Extent3d,
        mips: u32,
        samples: u32,
        format: wgpu::TextureFormat,
        usage: wgpu::TextureUsages,
    },
    Buffer {
        size: u64,
        usage: wgpu::BufferUsages,
    },
}
#[derive(Clone, PartialEq)]
enum Backing {
    Texture(wgpu::Texture),
    Buffer(wgpu::Buffer),
}
impl Backing {
    fn destroy(&self) {
        match self {
            Backing::Texture(texture) => texture.destroy(),
            Backing::Buffer(buffer) => buffer.destroy(),
        }
    }
}
/// Destroy and drop the backings `outgrown` selects.
fn destroy_where(physical: &mut Vec<Physical>, outgrown: impl Fn(&Physical) -> bool) {
    physical.retain(|p| {
        let destroy = outgrown(p);
        if destroy { p.backing.destroy(); }
        !destroy
    });
}
struct Physical {
    key: Key,
    busy: Vec<(u16, u16)>,
    /// Names it held in the replaced generation (Transients::begin_generation).
    replaced: Vec<String>,
    backing: Backing,
    bytes: u64,
}
#[derive(Default)]
pub(crate) struct State {
    named: HashMap<(String, Key), Backing>,
    #[cfg(test)]
    requests: std::collections::HashSet<(String, Key)>,
    physical: Vec<Physical>,
    requested: u64,
}
/// The install stays invalid after publication fails. Preserve authored guidance
/// for slots collected later and for attempts to submit against that history.
#[derive(Debug)]
pub(crate) enum PublicationFailure {
    Authored(String),
    Take(String),
    Other(String),
}
impl From<&anyhow::Error> for PublicationFailure {
    fn from(error: &anyhow::Error) -> Self {
        if crate::failure::cause::<crate::take_playback::InvalidTake>(error).is_some() {
            Self::Take(error.to_string())
        } else if crate::failure::kind(error) == Some(crate::failure::FailureKind::Scene) {
            Self::Authored(error.to_string())
        } else {
            Self::Other(format!("{error:#}"))
        }
    }
}
impl PublicationFailure {
    pub(crate) fn invalidated(&self, context: &str) -> anyhow::Error {
        match self {
            Self::Take(message) => crate::failure::scene(anyhow::anyhow!("{message}")),
            Self::Authored(message) => crate::failure::scene(anyhow::anyhow!("{context}: {message}")),
            Self::Other(message) => anyhow::anyhow!("{context}: {message}"),
        }
    }
}
/// A publication receipt checked at the existing output fence.
pub(crate) enum PublicationDiagnostic {
    /// The producing frame's shader diagnostic word. A reservation retry there
    /// is a redo of every queued frame, not a failed publication.
    Shader { height: u64, band_rows: u64 },
    RasterSlots,
    ProbeStatus,
    Environment,
    Placement,
    Timestamps { first: usize, group_ends: Vec<bool> },
    Exposure(u64),
    ComputedGeometry,
    PointDisplacement,
    TriangleDisplacement(usize),
    SolverStatus(String),
}
type Publication = (wgpu::SubmissionIndex, Vec<(PublicationDiagnostic, wgpu::Buffer)>);
pub(crate) type PublicationChecks = std::sync::Arc<Mutex<PublicationQueue>>;

// Accepted receipts need no storage. Keep replay demands with their producer
// sequence until replacement slots start a new publication generation.
#[derive(Default)]
pub(crate) enum PublicationOutcome {
    #[default]
    Valid,
    Failed,
    MustRedo(Vec<(u64, crate::Reservations)>),
}

#[derive(Default)]
pub(crate) struct PublicationQueue {
    next: u64,
    pub(crate) outcome: PublicationOutcome,
    pending: Vec<(u64, Publication)>,
}
impl PublicationQueue {
    // The frame's final receipt is a fence for every producer it submitted.
    pub(crate) fn push(&mut self, publication: Publication) -> u64 {
        let sequence = self.next_sequence();
        self.pending.push((sequence, publication));
        sequence
    }
    pub(crate) fn next_sequence(&mut self) -> u64 {
        let sequence = self.next;
        self.next += 1;
        sequence
    }
    pub(crate) fn drain_through(&mut self, sequence: u64) -> impl Iterator<Item = (u64, Publication)> {
        let count = self.pending.partition_point(|(item, _)| *item <= sequence);
        self.pending.drain(..count)
    }
}
/// Probe captures are shared. Only ordered, accepted exposures may publish them.
#[derive(Default)]
pub(crate) struct ProbeCollection {
    pub(crate) submitted: u64,
    pub(crate) accepted: u64,
}
/// Transient and frame-scoped backings shared by all frame slots and views of
/// one installed scene. Used only while creating slots.
pub(crate) struct Transients {
    pub(crate) probe_collection: std::sync::Arc<Mutex<ProbeCollection>>,
    intervals: HashMap<&'static str, (u16, u16)>,
    state: crate::residency::Cache<Mutex<State>>,
    /// Submission-ordered input history for the shared published render images.
    /// Held while one frame submits all its samples.
    pub(crate) submit: Mutex<crate::values::ChangeTracker>,
    // An aborted exposure may have submitted prefixes and discarded suffixes.
    // This belongs to the installation, not evictable storage or a frame slot.
    pub(crate) recording_error: std::sync::Arc<std::sync::OnceLock<PublicationFailure>>,
    pub(crate) publication_checks: PublicationChecks,
}
impl Transients {
    pub(crate) fn new(graph: &Graph, ledger: &std::sync::Arc<crate::residency::Ledger>) -> Self {
        Self {
            probe_collection: Default::default(),
            intervals: graph.intervals.clone(),
            state: crate::residency::Cache::new(ledger),
            submit: Mutex::default(),
            recording_error: Default::default(),
            publication_checks: Default::default(),
        }
    }
    pub(crate) const RECORDING_ABORTED: &'static str = "frame recording aborted; reinstall the scene before submitting again";

    pub(crate) fn check_recording(&self) -> Result<()> {
        if let Some(error) = self.recording_error.get() {
            return Err(error.invalidated("frame recording or publication previously failed; reinstall the scene before submitting again"));
        }
        Ok(())
    }
    /// Called under `submit` for the entire exposure, through its final submission.
    /// Retained keys are speculative until all recording succeeds. Prefixes may
    /// already be queued, so neither resetting keys nor replacing one slot can
    /// recover shared captures, lighting, field publication and simulation state.
    /// A lost GPU is not this installation's failure: its error says to quit vork,
    /// because resubmitting in the same process can wedge a Mac GPU.
    pub(crate) fn record(&self, loss: &crate::failure::SessionLoss, encode: impl FnOnce() -> Result<()>) -> Result<()> {
        loss.check()?;
        self.check_recording()?;
        crate::failure::after_gpu(loss, encode()).map_err(|error| {
            if crate::failure::cause::<crate::take_playback::InvalidTake>(&error).is_some() {
                self.recording_error.get_or_init(|| PublicationFailure::from(&error));
                return error;
            }
            self.recording_error.get_or_init(|| PublicationFailure::Other(format!("{error:#}")));
            if error.is::<crate::failure::GpuLost>() { return error; }
            error.context(Self::RECORDING_ABORTED)
        })
    }
    pub(crate) fn retain(&self) -> std::sync::Arc<Mutex<State>> {
        self.state.get_or_try_init(|| {
            *self.submit.lock().unwrap() = Default::default();
            Ok((Mutex::new(State::default()), 0))
        }).expect("transient storage")
    }
    fn get(&self, label: &str, key: Key, bytes: u64, create: impl FnOnce() -> Backing) -> Backing {
        let retained = self.retain();
        let mut state = retained.lock().unwrap();
        state.requested += bytes;
        #[cfg(test)]
        state.requests.insert((label.to_owned(), key.clone()));
        if let Some(backing) = state.named.get(&(label.to_owned(), key.clone())) {
            return backing.clone();
        }
        // Undeclared names keep a whole-frame interval: shared, never aliased.
        let interval = self.intervals.get(label).copied().unwrap_or((0, u16::MAX));
        let disjoint = |&(a, b): &(u16, u16)| b < interval.0 || interval.1 < a;
        destroy_where(&mut state.physical, |p| p.key != key && p.busy.is_empty() && p.replaced.iter().any(|name| name == label));
        let found = state
            .physical
            .iter()
            .position(|p| p.key == key && p.busy.iter().all(disjoint));
        let i = found.unwrap_or_else(|| {
            state.physical.push(Physical {
                key: key.clone(),
                busy: Vec::new(),
                replaced: Vec::new(),
                backing: create(),
                bytes,
            });
            state.physical.len() - 1
        });
        state.physical[i].busy.push(interval);
        let backing = state.physical[i].backing.clone();
        state.named.insert((label.to_owned(), key), backing.clone());
        self.state.set_bytes(state.physical.iter().map(|p|p.bytes).sum());
        backing
    }
    pub(crate) fn texture(
        &self,
        d: &wgpu::Device,
        desc: &wgpu::TextureDescriptor,
    ) -> wgpu::Texture {
        let key = Key::Texture {
            size: desc.size,
            mips: desc.mip_level_count,
            samples: desc.sample_count,
            format: desc.format,
            usage: desc.usage,
        };
        let bytes = crate::gpu_memory::texture_bytes(desc);
        match self.get(desc.label.unwrap_or(""), key, bytes, || {
            Backing::Texture(crate::gpu_memory::texture(&d, desc))
        }) {
            Backing::Texture(t) => t,
            Backing::Buffer(_) => unreachable!(),
        }
    }
    /// One-level 2D target; the transient form of `crate::texture`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn target(
        &self,
        d: &wgpu::Device,
        label: &str,
        w: u32,
        h: u32,
        samples: u32,
        format: wgpu::TextureFormat,
        usage: wgpu::TextureUsages,
    ) -> wgpu::Texture {
        let live=self.intervals.contains_key(label) || !matches!(label,
            "depth 4x"|"ID 4x"|"screen motion 4x"|"world normals 4x"|"ambient 4x"|
            "HDR resolved"|"resolved depth"|"resolved IDs"|"resolved normals"|"resolved ambient"|"resolved motion");
        let (w,h)=if live {(w,h)} else {(1,1)};
        self.texture(
            d,
            &wgpu::TextureDescriptor {
                label: Some(label),
                size: extent(w, h),
                mip_level_count: 1,
                sample_count: samples,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            },
        )
    }
    pub(crate) fn buffer(
        &self,
        d: &wgpu::Device,
        label: &str,
        size: u64,
        usage: wgpu::BufferUsages,
    ) -> wgpu::Buffer {
        let key = Key::Buffer { size, usage };
        match self.get(label, key, size, || {
            Backing::Buffer(crate::gpu_memory::buffer(&d, &wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            }))
        }) {
            Backing::Buffer(b) => b,
            Backing::Texture(_) => unreachable!(),
        }
    }
    /// Count only physical backings requested since the last measurement.
    /// A hit counts too, and aliased resources share a single allocation.
    #[cfg(test)]
    pub(crate) fn take_requested_backing_bytes(&self) -> u64 {
        let retained = self.retain();
        let mut state = retained.lock().unwrap();
        let requested = std::mem::take(&mut state.requests);
        state.physical.iter().filter(|p| requested.iter().any(|key| {
            state.named.get(key) == Some(&p.backing)
        })).map(|p| p.bytes).sum()
    }

    /// Retained shots release their slots before changing the layout. Retire
    /// the entire backing set, including names absent from the next layout.
    /// A label can still have distinct extents in simultaneous camera and
    /// image views. The next retain resets the corresponding input history.
    pub(crate) fn retire_layout(&mut self) {
        drop(self.state.take());
    }

    /// Start a generation of frame slots that replaces every existing one
    /// (InstalledScene::redo_frame). The replaced slots must never submit again,
    /// even if a replacement fails: the new generation reuses their backings
    /// where sizes match and destroys each outgrown one before allocating its
    /// replacement, so a redo never holds both sizes of pooled storage.
    pub(crate) fn begin_generation(&self) {
        let retained = self.retain();
        let mut state = retained.lock().unwrap();
        state.requested = 0;
        for physical in &mut state.physical {
            physical.busy.clear();
            physical.replaced.clear();
        }
        for ((label, _), backing) in std::mem::take(&mut state.named) {
            if let Some(physical) = state.physical.iter_mut().find(|p| p.backing == backing) { physical.replaced.push(label); }
        }
    }
    /// Destroy the backings the current generation did not request (no busy
    /// interval): storage of names the replaced slots used and the new ones do not.
    pub(crate) fn release_previous_generations(&self) {
        let retained = self.retain();
        let mut state = retained.lock().unwrap();
        destroy_where(&mut state.physical, |p| p.busy.is_empty());
        self.state.set_bytes(state.physical.iter().map(|p|p.bytes).sum());
    }
    /// Bytes every slot and view requested (separate allocations before the
    /// graph) and bytes the graph allocated.
    pub(crate) fn bytes(&self) -> (u64, u64) {
        let retained = self.retain();
        let state = retained.lock().unwrap();
        (
            state.requested,
            state.physical.iter().map(|p| p.bytes).sum::<u64>(),
        )
    }
}

/// Encode one view step over the view's prebuilt resources.
pub(crate) fn encode_view(
    encoder: &mut wgpu::CommandEncoder,
    f: &crate::view::ViewState,
    step: &Step,
    r: &crate::Renderer,
    segments: &mut crate::command_finish::Segments,
) -> Result<()> {
    if step.pass==Pass::Reflections && f.decoupled.as_ref().is_some_and(|v|v.packets) {return Ok(());}
    let split = step.separates();
    if split { crate::command_finish::submission_boundary_labeled(r, encoder, segments, Some(&format!("before {:?}", step.pass))); }
    match (&step.work, step.pass) {
        (Work::PathPilot(checkpoints), Pass::Path) => {
            let budget = f.sample_budget();
            if !f.nominal_sample
                && let Some(minimum) = crate::passes::path::adaptive_pilot(budget)
            {
                if f.sample_index == minimum {
                    checkpoints.support.encode_packet(encoder, false);
                }
                if f.sample_index >= minimum
                    && f.sample_index < budget
                    && f.sample_index % minimum == 0
                    && (f.sample_index / minimum).is_power_of_two()
                {
                    let round = (f.sample_index / minimum).ilog2() as usize;
                    checkpoints.reductions[round].encode_packet(encoder, false);
                }
            }
        }
        (Work::PathPilot(_), pass) => unreachable!("{pass:?} is not a path pilot pass"),
        (Work::Compute(work), Pass::Path) if work.feedback.is_some() && work.stream.is_some() => {
            let feedback = work.feedback.as_ref().unwrap();
            let stream = work.stream.as_ref().unwrap();
            let first = &work.dispatches[0];
            let planes = if f.nominal_sample { 1 } else {
                transport_planes(f.sample_index, f.sample_budget(), feedback.sample_batch,
                    feedback.direct_accumulate.then_some(f.sample_batch_count))
            };
            let stamp = |encoder: &mut wgpu::CommandEncoder, index| {
                if let Some(marker) = &work.marker { marker.encode(encoder, &f.queries, index); }
                else { encoder.write_timestamp(&f.queries, index); }
            };
            if work.begin { stamp(encoder, timing::query(work.span)); }
            if !first.color_only || f.color_enabled {
                let total_work = stream.pixel_count * planes as u64;
                if total_work > 0 {
                    let specialized = !f.variants_pending();
                    let ready_mask = f.path_ready_mask;
                    if !f.nominal_sample && let Some(photon) = &stream.photon
                        && (feedback.direct_accumulate || f.sample_index % photon.interval == 0)
                    {
                        #[cfg(test)]
                        if let Some(test) = &r.test_path_launches {
                            let mut readback = feedback.readback.lock().unwrap();
                            if readback.size() < 48 {
                                *readback = PathFeedback::timing_readback(&r.device, 64);
                            }
                            test.lock().unwrap().copy_film_pixel(encoder, &readback, 16);
                        }
                        #[cfg(test)]
                        feedback.probe.0.lock().unwrap().photon_launches.push((f.sample_index, if feedback.direct_accumulate { planes }
                            else { photon.interval.min(f.sample_budget() - f.sample_index) }));
                        encode_path_band(encoder, &photon.init, f.color_enabled, specialized, ready_mask);
                        #[cfg(test)]
                        if let Some(test) = &r.test_path_launches {
                            feedback.observe_test_launch(
                                stream.header_offsets[0], None, true, encoder, r, segments, test,
                            )?;
                        }
                        #[cfg(test)]
                        if let Some(test) = &r.test_path_launches
                            && let Some(stop) = test.lock().unwrap().stop_after_reset.take()
                        {
                            // observe_test_launch waited for the reset submission.
                            stop.store(true, std::sync::atomic::Ordering::Release);
                            return Ok(());
                        }
                        let max_photon_iters = stream.scheduled_rounds.max(1);
                        let predicted = feedback.probe.0.lock().unwrap().photon_predicted_iters;
                        let drained_iter = drive_photon_wavefront(max_photon_iters, predicted, |p_batch_start, target| {
                            for p_iter in p_batch_start..target {
                                if p_iter > p_batch_start {
                                    segments.admit(r, encoder, 1.0);
                                }
                                let round_dispatches = if p_iter % 2 == 0 { &photon.even } else { &photon.odd };
                                encode_path_band(encoder, round_dispatches, f.color_enabled, specialized, ready_mask);
                            }
                            if target >= max_photon_iters {
                                return Ok(true);
                            }
                            feedback.queue_empty(stream.header_offsets[target % 2], encoder, r, segments)
                        })?;
                        // NEXT changes from a bucket tag to a list link exactly once per map.
                        encode_path_band(encoder, std::slice::from_ref(&photon.finalize), f.color_enabled, specialized, ready_mask);
                        #[cfg(test)]
                        if let Some(test) = &r.test_path_launches {
                            let mut observation = test.lock().unwrap();
                            // Atomic insertion can permute the same deposits. Give both
                            // exposures the same list order before their first eye pass.
                            // Never restore a map on continuation or after cancellation.
                            if observation.reuse_first_map && f.sample_index == 0 {
                                let (buffer, offset, size) = &photon.map;
                                if let Some(first) = observation.first_map.take() {
                                    assert_eq!(first.size(), *size);
                                    encoder.copy_buffer_to_buffer(&first, 0, buffer, *offset, *size);
                                    observation.reuse_first_map = false;
                                } else {
                                    let first = r.device.create_buffer(&wgpu::BufferDescriptor {
                                        label: Some("reference photon map"), size: *size,
                                        usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                                        mapped_at_creation: false,
                                    });
                                    encoder.copy_buffer_to_buffer(buffer, *offset, &first, 0, *size);
                                    observation.first_map = Some(first);
                                }
                            }
                            observation.snapshot_map(r, encoder, photon, true);
                        }
                        feedback.probe.0.lock().unwrap().observe_photon_drain(drained_iter);
                    }
                    feedback.clear_film_buffers(encoder, f);
                    // The light map lives across all windows of this logical batch.
                    let window = stream.film.as_ref().map_or(stream.pixel_count, |film| film.pixels);
                    for (index, pixels) in film_windows(stream.pixel_count, window) {
                        let total_work = pixels * planes as u64;
                        if let Some(film) = &stream.film {
                            encoder.copy_buffer_to_buffer(&film.ranges, index as u64 * 8, feedback.state(), film.offset, 8);
                            encoder.clear_buffer(feedback.state(), film.clear.0, Some(film.clear.1));
                        }
                        encode_path_band(encoder, &work.dispatches, f.color_enabled, specialized, ready_mask);
                        #[cfg(test)]
                        if !f.nominal_sample && let Some(test) = &r.test_path_launches {
                            {
                                let mut observation = test.lock().unwrap();
                                if let Some(photon) = &stream.photon {
                                    observation.subsets.push((f.sample_index, planes, photon.interval));
                                    observation.snapshot_map(r, encoder, photon, false);
                                }
                                observation.rays.push(total_work.min(u64::from(stream.capacity)) as u32);
                                observation.refilled |= stream.needs_refill;
                                observation.dense_camera |= stream.first_even.is_some();
                            }
                            feedback.observe_test_launch(
                                stream.header_offsets[0],
                                stream.boundary_offsets.map(|b| b[0]),
                                false,
                                encoder, r, segments, test,
                            )?;
                        }
                        if !stream.needs_refill && stream.scheduled_rounds <= ZERO_REFILL_NO_POLL_ROUNDS {
                            let rounds = stream.scheduled_rounds.max(1);
                            let iter_est_ms = (f64::from(stream.capacity) * 0.000005)
                                .max(0.5)
                                .min(crate::raster_budget::TARGET_MS * 0.5);
                            for iter in 0..rounds {
                                if iter > 0 {
                                    segments.admit(r, encoder, iter_est_ms);
                                }
                                let round_dispatches = if iter == 0 {
                                    stream.first_even.as_deref().unwrap_or(&stream.even)
                                } else if iter % 2 == 0 {
                                    &stream.even
                                } else {
                                    &stream.odd
                                };
                                let slice = if stream.profile.is_none() && iter + 1 == rounds && round_dispatches.len() > 1 {
                                    &round_dispatches[..round_dispatches.len() - 1]
                                } else {
                                    round_dispatches
                                };
                                encode_stream_round(
                                    encoder, slice, iter, stream.profile, work.marker.as_ref(),
                                    f, r, segments, feedback, specialized, ready_mask,
                                )?;
                            }
                            if !f.nominal_sample && let Some(catcher) = &stream.catcher {
                                encode_path_band(encoder, &catcher.init, f.color_enabled, specialized, ready_mask);
                                for c_iter in 0..rounds {
                                    if c_iter > 0 {
                                        segments.admit(r, encoder, iter_est_ms);
                                    }
                                    let round_dispatches = if c_iter % 2 == 0 { &catcher.even } else { &catcher.odd };
                                    let slice = if stream.profile.is_none() && c_iter + 1 == rounds && round_dispatches.len() > 1 {
                                        &round_dispatches[..round_dispatches.len() - 1]
                                    } else {
                                        round_dispatches
                                    };
                                    encode_stream_round(
                                        encoder, slice, c_iter, stream.profile, work.marker.as_ref(),
                                        f, r, segments, feedback, specialized, ready_mask,
                                    )?;
                                }
                            }
                        } else {
                            let adaptive_stage = stream.adaptive_pilot
                                .map_or(0u32, |pilot| ((f.sample_index / pilot) as u32).min(2));
                            let min_iters = total_work.div_ceil(u64::from(stream.capacity.max(1))).max(1) as usize;
                            let (initial_check, mut iter_est_ms) = {
                                let shared = feedback.probe.0.lock().unwrap();
                                let predicted = if f.nominal_sample {
                                    // Nominal primary-hit controls terminate on bounce 0.
                                    min_iters.saturating_add(2)
                                } else {
                                    shared.stream_predicted_iters
                                        .filter(|&(w, stage, _)| w == total_work && stage == adaptive_stage)
                                        .map(|(_, _, iters)| iters)
                                        .unwrap_or_else(|| min_iters.saturating_add(min_iters / 2).saturating_add(10))
                                };
                                let est = shared.stream_iter_ms
                                    .unwrap_or_else(|| (f64::from(stream.capacity) * 0.00002).max(1.0))
                                    .min(crate::raster_budget::TARGET_MS * 0.5);
                                (predicted, est)
                            };
                            let mut wave_iter = 0usize;
                            let mut first_resume = None;
                            let Some(drained_iter) = drive_stream_wavefront_capped(
                                total_work,
                                stream.capacity,
                                stream.scheduled_rounds,
                                initial_check,
                                stream.needs_refill && stream.catcher.is_some(),
                                |batch_start, target| {
                                    let stopped = |segments: &crate::command_finish::Segments| {
                                        segments.stop_aborted() || (!f.nominal_sample
                                            && f.stop_still.as_ref().is_some_and(|stop| stop.requested()))
                                    };
                                    let wall_start = std::time::Instant::now();
                                    for iter in batch_start..target {
                                        if stopped(segments) { return Ok(None); }
                                        if iter > batch_start {
                                            segments.admit(r, encoder, iter_est_ms);
                                        }
                                        let round_dispatches = if iter == 0 {
                                            stream.first_even.as_deref().unwrap_or(&stream.even)
                                        } else if wave_iter % 2 == 0 {
                                            &stream.even
                                        } else {
                                            &stream.odd
                                        };
                                        encode_stream_round(
                                            encoder, round_dispatches, iter, stream.profile, work.marker.as_ref(),
                                            f, r, segments, feedback, specialized, ready_mask,
                                        )?;
                                        wave_iter += 1;
                                    }
                                    if !stream.needs_refill && stream.catcher.is_none() && target >= stream.scheduled_rounds {
                                        return Ok(Some((total_work, 0)));
                                    }
                                    let (cursor, active, catcher_count) = feedback.stream_status(
                                        stream, wave_iter % 2, total_work, encoder, r, segments,
                                    )?;
                                    // A stop can discard queued rounds while this batch is in flight.
                                    if stopped(segments) { return Ok(None); }
                                    let elapsed = wall_start.elapsed().as_secs_f64() * 1000.0;
                                    let round_ms = if target > batch_start {
                                        elapsed / (target - batch_start) as f64
                                    } else {
                                        iter_est_ms
                                    };
                                    if target > batch_start {
                                        iter_est_ms = round_ms.clamp(0.1, crate::raster_budget::TARGET_MS * 0.5);
                                        feedback.probe.0.lock().unwrap().stream_iter_ms = Some(iter_est_ms);
                                    }
                                    if !f.nominal_sample
                                        && active == 0
                                        && let Some(catcher) = &stream.catcher
                                    {
                                        if catcher_count > 0 {
                                            encode_path_band(encoder, &catcher.init, f.color_enabled, specialized, ready_mask);
                                            let max_catcher_iters = stream.scheduled_rounds.max(1);
                                            let c_pred = feedback.probe.0.lock().unwrap().catcher_predicted_iters;
                                            let c_drained = drive_photon_wavefront(max_catcher_iters, c_pred, |c_batch_start, c_target| {
                                                for c_iter in c_batch_start..c_target {
                                                    if c_iter > c_batch_start {
                                                        segments.admit(r, encoder, iter_est_ms);
                                                    }
                                                    let round_dispatches = if c_iter % 2 == 0 { &catcher.even } else { &catcher.odd };
                                                    encode_stream_round(
                                                        encoder, round_dispatches, c_iter, stream.profile, work.marker.as_ref(),
                                                        f, r, segments, feedback, specialized, ready_mask,
                                                    )?;
                                                }
                                                if c_target >= max_catcher_iters {
                                                    return Ok(true);
                                                }
                                                feedback.queue_empty(stream.header_offsets[c_target % 2], encoder, r, segments)
                                            })?;
                                            feedback.probe.0.lock().unwrap().observe_catcher_drain(c_drained);
                                        }
                                        if stream.needs_refill && cursor < total_work && catcher_count > 0 {
                                            encoder.clear_buffer(feedback.state(), catcher.dispatch_offset, Some(4));
                                            encode_path_band(encoder, &catcher.resume, f.color_enabled, specialized, ready_mask);
                                            // Only the first pool predicts when to poll next
                                            // sample. Including work after resume delays that
                                            // poll by another pool on every sample (#6956).
                                            first_resume.get_or_insert(target);
                                            wave_iter = 0;
                                            // Replay releases the pins. Resume scans the entire
                                            // idle pool, including finished non-catcher slots.
                                            let admitted = u64::from(stream.capacity).min(total_work - cursor);
                                            return Ok(Some((cursor + admitted, admitted as u32)));
                                        }
                                    }
                                    Ok(Some((cursor, active)))
                                },
                            )? else { return Ok(()); };
                            // A partial window is a poor predictor for the next full one.
                            if !f.nominal_sample && pixels == window {
                                feedback.probe.0.lock().unwrap().stream_predicted_iters =
                                    Some((total_work, adaptive_stage, first_resume.unwrap_or(drained_iter)));
                            }
                        }
                        // Drain before reading sample planes, then publish before reuse.
                        if let Some(film) = &stream.film {
                            encode_path_band(encoder, &film.publish, f.color_enabled, specialized, ready_mask);
                        }
                    }
                }
            }
            if work.end { stamp(encoder, timing::query(work.span) + 1); }
        }
        (Work::Compute(work), Pass::Path) if work.feedback.is_some() => {
            // Multi-sample batch publication (`publish_sample`, mode 7): runs on every sample.
            work.encode(encoder, &f.queries, &f.output_bind, f.color_enabled,
                                 !f.variants_pending(), f.path_ready_mask, 0..work.dispatches.len());
        }
        (Work::Compute(work), _) if work.raster_work.is_some() => {
            let at = timing::query(work.span);
            if work.begin { timing::boundary(r, encoder, &f.queries, at); }
            if f.color_enabled {
                work.raster_work.as_ref().unwrap().encode(r, encoder, segments, work.label, !f.variants_pending())?;
            }
            if work.end { timing::boundary(r, encoder, &f.queries, at + 1); }
        }
        (Work::Compute(work), _) if split && !work.dispatches.is_empty() => {
            for begin in (0..work.dispatches.len()).step_by(work.separate) {
                if begin>0 {crate::command_finish::submission_boundary(r,encoder,segments);}
                work.encode(encoder,&f.queries,&f.output_bind,f.color_enabled,!f.variants_pending(),f.path_ready_mask,begin..(begin+work.separate).min(work.dispatches.len()));
            }
        }
        (Work::Compute(work), _) => work.encode(encoder, &f.queries, &f.output_bind,
            f.color_enabled, !f.variants_pending(), f.path_ready_mask, 0..work.dispatches.len()),
        (Work::Encode, Pass::Depth) => passes::depth::encode(encoder, f, r),
        (Work::Encode, Pass::Clusters) => passes::clusters::encode(encoder, f),
        (Work::Encode, Pass::Forward) => passes::forward::encode(encoder, f, r),
        (Work::Encode, Pass::Visibility) => passes::decoupled::visibility(encoder, f, r, segments)?,
        (Work::Encode, Pass::Shade) => passes::decoupled::shade(encoder, f, r, segments)?,
        (Work::Encode, Pass::Refraction) => passes::decoupled::refraction(encoder, f, r, segments)?,
        (Work::Encode, Pass::AovResolve) => {if let Some(resolve)=&f.aov_resolve {resolve.encode(encoder);}},
        (Work::Encode, Pass::CryptoAccumulate) => {if let Some(crypto)=&f.crypto {crypto.encode_accumulate(encoder, f.sample_index == 0);}},
        (Work::Encode, Pass::CryptoResolve) => {if let Some(crypto)=&f.crypto {crypto.encode_resolve(encoder);}},

        (Work::Encode, Pass::SubsurfaceCompose) => passes::subsurface::compose(encoder, f),
        (Work::Encode, Pass::TransparentControls) => {
            passes::transparent::encode_controls(encoder, f)
        }
        (Work::Encode, pass) => unreachable!("{pass:?} is not a view raster pass"),
    }
    if split { crate::command_finish::submission_boundary_labeled(r, encoder, segments, Some(&format!("after {:?}", step.pass))); }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn photon_wavefront_check_schedule_drains_synchronously() {
        // Cold pass starts at round 1 so single-bounce scenes drain immediately,
        // stepping +1 through shallow bounces and widening for deeper tails.
        assert_eq!(super::next_photon_check(0, None, 22), 1);
        assert_eq!(super::next_photon_check(1, None, 22), 2);
        assert_eq!(super::next_photon_check(4, None, 22), 5);
        assert_eq!(super::next_photon_check(6, None, 22), 8);
        assert_eq!(super::next_photon_check(10, None, 22), 14);
        assert_eq!(super::next_photon_check(20, None, 22), 22);
        // Warm pass jumps directly to the learned round.
        assert_eq!(super::next_photon_check(0, Some(4), 22), 4);
        assert_eq!(super::next_photon_check(4, Some(4), 22), 5);
        // Synchronous photon drain: even after repeated short batches, a longer
        // third batch must finish all remaining photon rounds before returning.
        let mut state = super::SharedPathProbeState::default();
        for &(actual_drain, expected_checks) in &[(1usize, 1usize), (1, 1), (6, 6), (6, 1), (22, 5), (22, 0)] {
            let mut executed = 0usize;
            let mut sync_checks = 0usize;
            let drained = super::drive_photon_wavefront(22, state.photon_predicted_iters, |start, target| {
                assert_eq!(start, executed, "photon rounds must advance contiguously");
                executed = target;
                if target >= 22 {
                    return Ok(true);
                }
                sync_checks += 1;
                Ok(executed >= actual_drain)
            }).unwrap();
            assert_eq!(executed, drained);
            assert!(drained >= actual_drain, "current photon batch stopped at {drained} < {actual_drain}");
            assert_eq!(sync_checks, expected_checks, "actual_drain={actual_drain}");
            state.observe_photon_drain(drained);
        }
        assert_eq!(state.photon_predicted_iters, Some(22));
    }

    use super::*;

    #[test]
    fn recording_failure_survives_transient_eviction() -> Result<()> {
        let ledger = std::sync::Arc::new(crate::residency::Ledger::default());
        let transients = Transients {
            probe_collection: Default::default(),
            intervals: Default::default(),
            state: crate::residency::Cache::new(&ledger),
            submit: Default::default(),
            recording_error: Default::default(),
            publication_checks: Default::default(),
        };
        transients.record(&Default::default(), || Ok(()))?;
        let error = transients.record(&Default::default(), || {
            Err(std::io::Error::new(std::io::ErrorKind::NotFound, "missing footage").into())
        }).unwrap_err();
        assert_eq!(error.downcast_ref::<std::io::Error>().unwrap().kind(), std::io::ErrorKind::NotFound);
        // Reacquiring dropped storage resets publication history, but cannot
        // make partially submitted simulation or slot-private TLAS state valid.
        drop(transients.retain());
        transients.state.set_bytes(1);
        assert_eq!(ledger.evict(1), 1);
        drop(transients.retain());
        let retry = transients.record(&Default::default(), || panic!("failed installation admitted recording")).unwrap_err();
        assert!(retry.to_string().contains("reinstall"));
        assert!(retry.to_string().contains("missing footage"));
        Ok(())
    }
    #[test]
    fn gpu_loss_during_recording_says_quit_not_reinstall() {
        let ledger = std::sync::Arc::new(crate::residency::Ledger::default());
        let transients = Transients {
            probe_collection: Default::default(),
            intervals: Default::default(), state: crate::residency::Cache::new(&ledger),
            submit: Default::default(), recording_error: Default::default(),
            publication_checks: Default::default(),
        };
        let loss = crate::failure::SessionLoss::default();
        let error = transients.record(&loss, || {
            loss.record("GPU device lost: Caused GPU Timeout Error (kIOGPUCommandBufferCallbackErrorTimeout)".into());
            anyhow::bail!("command buffer failed")
        }).unwrap_err();
        let retry = transients.record(&loss, || panic!("recorded after GPU loss")).unwrap_err();
        for error in [error, retry] {
            let message = format!("{error:#}");
            assert!(error.is::<crate::failure::GpuLost>(), "{message}");
            assert!(message.contains("the GPU stopped responding") && !message.contains("reinstall"), "{message}");
            assert!(message.contains("kIOGPUCommandBufferCallbackErrorTimeout"), "{message}");
        }
    }
    #[test]
    fn asynchronous_publication_failure_invalidates_all_slots() -> Result<()> {
        let ledger = std::sync::Arc::new(crate::residency::Ledger::default());
        let transients = Transients {
            probe_collection: Default::default(),
            intervals: Default::default(), state: crate::residency::Cache::new(&ledger),
            submit: Default::default(), recording_error: Default::default(),
            publication_checks: Default::default(),
        };
        // A slot retains this handle even after its transient storage is evicted.
        let slot = transients.recording_error.clone();
        slot.set(PublicationFailure::Other("medium work budget exhausted in render-image capture".into())).unwrap();
        let error = transients.record(&Default::default(), || panic!("invalid publication was reused")).unwrap_err();
        assert!(error.to_string().contains("reinstall"));
        assert!(error.to_string().contains("render-image capture"));
        Ok(())
    }
    #[test]
    fn authored_publication_retry_keeps_cause_and_reinstall_guidance() {
        let original = crate::failure::scene(anyhow::anyhow!("invalid physical coefficients"));
        let failure = PublicationFailure::from(&original);
        let retry = failure.invalidated("frame publication invalidated; reinstall the scene");
        assert_eq!(crate::failure::exit_code(&retry), 3, "{retry:#}");
        assert_eq!(format!("{retry:#}"), format!("frame publication invalidated; reinstall the scene: {original}"));
    }
    #[test]
    fn standalone_controls_pipeline_covers_every_scheduled_output() {
        use crate::{compositor::Dependencies, plan::{EffectPlan, ScenePlan}};
        // Include composited subsurface/previs (Monster), explicit controls,
        // image-only roots, path and implicit ownership, and capture subsets.
        for flags in 0..256 {
            // Spatial diffusion is a raster provider; path owns its own transport.
            if flags & 1 != 0 && flags & 128 != 0 { continue; }
            let effects = EffectPlan {
                path: flags & 1 != 0, implicit: flags & 2 != 0,
                compositor: flags & 4 != 0, indirect: flags & 8 != 0,
                reflections: flags & 16 != 0, denoise: flags & 32 != 0,
                force_standalone_controls: flags & 64 != 0, subsurface: flags & 128 != 0,
                ..Default::default()
            };
            for bits in 0..64 {
                let outputs = Dependencies {
                    color: true, beauty: bits & 1 != 0, depth: bits & 2 != 0,
                    normals: bits & 4 != 0, images: bits & 8 != 0,
                    aovs: bits & 16 != 0, aov_output: bits & 16 != 0, catcher: bits & 32 != 0,
                    ..Default::default()
                };
                // Installation drops beauty-only providers for control/image roots.
                let effects = if !outputs.beauty && !outputs.catcher {
                    EffectPlan { subsurface: false, indirect: false, reflections: false,
                        denoise: false, ..effects }
                } else { effects };
                let plan = ScenePlan {
                    effects: EffectPlan { outputs: Some(outputs), ..effects },
                    decoupled: !effects.path, exposure_samples: 1, visibility_samples: 1,
                    screen_refraction: false, draws: Vec::new(), casters: Default::default(),
                    transparent: false, deform: false, rays: effects.path, cluster: false,
                    samples: 1, aovs: outputs.aovs, crypto: outputs.crypto,
                };
                let graph = Graph::new(&plan, true)
                    .unwrap_or_else(|error| panic!("effects={flags}, outputs={bits}: {error}"));
                assert!(!graph.runs(Pass::Controls) || effects.standalone_controls(Some(outputs)),
                    "scheduled controls without installation: effects={flags}, outputs={bits}");
                if flags == 132 && bits == 1 {
                    assert!(graph.runs(Pass::Controls), "composited subsurface beauty needs standalone controls");
                    assert!(effects.standalone_controls(Some(outputs)));
                }
            }
        }
    }

    #[test]
    fn decoupled_shading_follows_culling_and_controls() {
        let mut plan = crate::plan::ScenePlan {
            decoupled: true, exposure_samples: 1, visibility_samples: 1, screen_refraction: false,
            effects: Default::default(),
            draws: Vec::new(), casters: Default::default(), transparent: false,
            deform: false, rays: false, cluster: false,
            samples: 1, aovs: false, crypto: false,
        };
        let graph = Graph::new(&plan, true).unwrap();
        let index = |graph: &Graph, pass| graph.order.iter().position(|p| p.pass == pass).unwrap();
        assert!(graph.reads("visibility slots"));
        assert!(index(&graph, Pass::Depth) < index(&graph, Pass::Visibility));
        assert!(index(&graph, Pass::Visibility) < index(&graph, Pass::Shade));
        assert!(index(&graph, Pass::Forward) < index(&graph, Pass::Shade));
        assert!(index(&graph, Pass::Shade) < index(&graph, Pass::Resolve));
        plan.aovs = true;
        let graph = Graph::new(&plan, true).unwrap();
        assert!(index(&graph, Pass::Shade) < index(&graph, Pass::AovResolve));
        plan.screen_refraction = true;
        let graph = Graph::new(&plan, true).unwrap();
        assert!(index(&graph, Pass::Shade) < index(&graph, Pass::Refraction));
        assert!(index(&graph, Pass::Refraction) < index(&graph, Pass::AovResolve));
        assert!(index(&graph, Pass::Refraction) < index(&graph, Pass::Resolve));
        assert!(graph.reads("refraction pyramid") && graph.reads("refraction receivers"));
        plan.screen_refraction = false;
        plan.effects.indirect = true;
        let graph = Graph::new(&plan, true).unwrap();
        assert!(graph.reads("visibility slots"));
        assert!(index(&graph, Pass::Depth) < index(&graph, Pass::Visibility));
        assert!(index(&graph, Pass::Visibility) < index(&graph, Pass::Shade));
        assert!(index(&graph, Pass::Controls) < index(&graph, Pass::Shade));
        assert!(index(&graph, Pass::Shade) < index(&graph, Pass::Ao));
        assert!(index(&graph, Pass::Ao) < index(&graph, Pass::Resolve));
        assert!(graph.reads("decoupled AO receivers"));
        plan.effects.indirect = false;
        plan.effects.reflections = true;
        let graph = Graph::new(&plan, true).unwrap();
        assert!(graph.reads("visibility slots"));
        assert!(index(&graph, Pass::Depth) < index(&graph, Pass::Visibility));
        assert!(index(&graph, Pass::Visibility) < index(&graph, Pass::Shade));
        assert!(index(&graph, Pass::Controls) < index(&graph, Pass::Shade));
        assert!(index(&graph, Pass::Shade) < index(&graph, Pass::Reflections));
        assert!(index(&graph, Pass::Reflections) < index(&graph, Pass::Resolve));
        assert!(graph.reads("reflection guides"));
        assert!(graph.reads("reflection records"));
    }
    #[test]
    fn studio_workspace_is_live_only_across_its_resolve_bindings() {
        let mut plan = crate::plan::ScenePlan {
            effects: crate::plan::EffectPlan { studio_contact: true, ..Default::default() },
            decoupled: true, exposure_samples: 1, visibility_samples: 1, screen_refraction: false,
            draws: Vec::new(), casters: Default::default(), transparent: false,
            deform: false, rays: false, cluster: false, samples: 1, aovs: false, crypto: false,
        };
        for compositor in [false, true] {
            plan.effects.compositor = compositor;
            let graph = Graph::new(&plan, true).unwrap();
            let index = |pass| graph.order.iter().position(|step| step.pass == pass).unwrap() as u16;
            let first = index(if compositor { Pass::PostSource } else { Pass::Resolve });
            assert!(index(Pass::Shade) < first);
            for label in [STUDIO_RECEIVERS, STUDIO_CASTERS] {
                assert_eq!(graph.intervals.get(label), Some(&(first, index(Pass::Resolve))));
            }
        }
    }

    #[test]
    fn output_dependencies_prune_scene_producers_and_keep_requested_controls() {
        let mut plan=crate::plan::ScenePlan {
            effects:crate::plan::EffectPlan {compositor:true,outputs:Some(crate::compositor::Dependencies {color:true,..Default::default()}),..Default::default()},
            decoupled:true,exposure_samples:1,visibility_samples:1,screen_refraction:false,
            draws:Vec::new(),casters:Default::default(),transparent:false,
            deform:false,rays:false,cluster:false,samples:1,aovs:false,crypto:false,
        };
        let graph=Graph::new(&plan,true).unwrap();
        assert_eq!(graph.passes(),vec![Pass::Compositor,Pass::Resolve,Pass::Readback]);
        plan.effects.outputs.as_mut().unwrap().depth=true;
        let graph=Graph::new(&plan,true).unwrap();
        assert!(graph.runs(Pass::Depth) && graph.runs(Pass::Controls));
        assert!(!graph.runs(Pass::Visibility) && !graph.runs(Pass::Shade) && !graph.runs(Pass::PostSource));
        plan.effects.outputs.as_mut().unwrap().beauty=true;
        let graph=Graph::new(&plan,true).unwrap();
        assert!(graph.runs(Pass::Visibility) && graph.runs(Pass::Shade) && graph.runs(Pass::PostSource));
        plan.effects.outputs.as_mut().unwrap().depth=false;
        let graph=Graph::new(&plan,true).unwrap();
        assert!(!graph.runs(Pass::Forward));
        assert!(graph.runs(Pass::Images),"material shading can consume captures without a controls pass");
        plan.effects.path=true;plan.effects.compositor=false;plan.decoupled=false;
        let graph=Graph::new(&plan,true).unwrap();
        assert!(graph.runs(Pass::Path));
        assert!(!graph.runs(Pass::Depth) && !graph.runs(Pass::Forward) && !graph.runs(Pass::Controls));
        plan.effects.denoise=true;
        let graph=Graph::new(&plan,true).unwrap();
        assert!(graph.runs(Pass::Denoise));
        assert!(!graph.runs(Pass::Depth) && !graph.runs(Pass::Forward));
        plan.effects.denoise=false;
        plan.effects.outputs=Some(crate::compositor::Dependencies {depth:true,..Default::default()});
        let graph=Graph::new(&plan,true).unwrap();
        assert!(graph.runs(Pass::Path) && graph.runs(Pass::Resolve));
        assert!(!graph.runs(Pass::Depth) && !graph.runs(Pass::Forward) && !graph.runs(Pass::Controls));
        plan.effects.denoise=true;
        plan.effects.outputs=Some(crate::compositor::Dependencies {color:true,beauty:true,depth:true,ids:true,motion:true,..Default::default()});
        let graph=Graph::new(&plan,true).unwrap();
        assert!(graph.runs(Pass::Path) && graph.runs(Pass::Denoise) && graph.runs(Pass::Resolve));
        assert!(!graph.runs(Pass::Depth) && !graph.runs(Pass::Forward) && !graph.runs(Pass::TransparentControls) && !graph.runs(Pass::Controls));
        plan.effects.denoise=false;
        plan.effects.outputs=Some(crate::compositor::Dependencies {aovs:true,aov_output:true,..Default::default()});
        plan.aovs=true;
        let graph=Graph::new(&plan,true).unwrap();
        assert!(graph.runs(Pass::Path) && graph.runs(Pass::AovResolve));
        assert!(!graph.runs(Pass::Resolve) && !graph.runs(Pass::Forward));
        plan.effects.outputs=Some(Default::default());
        assert!(Graph::new(&plan,false).unwrap().passes().is_empty());
    }

    #[test]
    fn capture_only_output_retains_shared_scene_producers() {
        for path in [false, true] {
          for lighting in [false, true] {
            for feedback in [false, true] {
                let mut plan=crate::plan::ScenePlan {
                    effects:crate::plan::EffectPlan {
                        path, compositor:true, probes:lighting, fibre:lighting, image_feedback:feedback && lighting,
                        outputs:Some(crate::compositor::Dependencies {color:true,images:true,..Default::default()}),
                        ..Default::default()
                    },
                    decoupled:!path, exposure_samples:1, visibility_samples:1, screen_refraction:false,
                    draws:Vec::new(), casters:Default::default(), transparent:false,
                    deform:true, rays:true, cluster:false, samples:1, aovs:false, crypto:false,
                };
                let graph=Graph::new(&plan,true).unwrap();
                let passes=graph.passes();
                let index=|pass|passes.iter().position(|p|*p==pass).expect("capture producer retained");
                assert!(index(Pass::Deform)<index(Pass::Rays));
                assert!(index(Pass::Rays)<index(Pass::Images));
                if lighting {
                    assert!(index(Pass::Probes)<index(Pass::Images));
                    assert!(index(Pass::Fibre)<index(Pass::Images));
                    if feedback {assert!(index(Pass::Rays)<index(Pass::ImageInputs));}
                }
                assert!(index(Pass::Images)<index(Pass::Compositor));
                assert!(!graph.runs(Pass::Path) && !graph.runs(Pass::Shade) && !graph.runs(Pass::Depth),
                    "capture dependencies must not revive unused main-view shading");
                // Removing the capture consumer still prunes all shared work.
                plan.effects.outputs.as_mut().unwrap().images=false;
                assert_eq!(Graph::new(&plan,true).unwrap().passes(),
                    vec![Pass::Compositor,Pass::Resolve,Pass::Readback]);
            }
          }
        }
    }

    #[test]
    fn rejects_read_before_writer() {
        let mut b = Builder::default();
        b.pass(Pass::Forward)
            .reads(&["depth 4x"])
            .writes(&[VIEW_COLOUR]);
        b.pass(Pass::Depth).writes(&["depth 4x"]);
        assert!(Graph::compile(b, &[VIEW_COLOUR]).is_err());
    }
    #[test]
    fn physical_fibre_transport_is_a_live_lighting_dependency() {
        let plan = crate::plan::ScenePlan {
            decoupled: true, exposure_samples: 1, visibility_samples: 1, screen_refraction: false,
            effects: crate::plan::EffectPlan { fibre: true, ..Default::default() },
            draws: Vec::new(), casters: Default::default(), transparent: true,
            deform: false, rays: false, cluster: false,
            samples: 1, aovs: false, crypto: false,
        };
        let graph = Graph::new(&plan, true).unwrap();
        let fibre = graph.order.iter().position(|p| p.pass == Pass::Fibre)
            .expect("lighting must retain its transport producer");
        let shade = graph.order.iter().position(|p| p.pass == Pass::Shade).unwrap();
        assert!(fibre < shade);
    }

    #[test]
    fn probe_volume_update_exists_only_when_enabled_and_precedes_colour() {
        for probes in [false, true] {
          for image_feedback in [false, true] {
            let plan = crate::plan::ScenePlan {
            decoupled: true, exposure_samples: 1, visibility_samples: 1, screen_refraction: false,
                effects: crate::plan::EffectPlan { probes, image_feedback: image_feedback && probes, ..Default::default() },
                draws: Vec::new(), casters: Default::default(),
                transparent: false, deform: false,
                rays: probes, cluster: true, samples: 2, aovs: false, crypto: false,
            };
            let graph = Graph::new(&plan, true).unwrap();
            let index = |p| graph.order.iter().position(|s| s.pass == p);
            assert_eq!(index(Pass::Probes).is_some(), probes);
            if let Some(update) = index(Pass::Probes) {
                assert!(index(Pass::Rays).unwrap() < update && update < index(Pass::Shade).unwrap());
                assert_eq!(graph.order[update].run, Run::Probes);
                if image_feedback {
                    let seed = index(Pass::ImageInputs).expect("same-frame image producer");
                    assert!(seed < update);
                    assert!(update < index(Pass::Images).unwrap());
                } else {
                    assert!(index(Pass::ImageInputs).is_none());
                }
            }
          }
        }
    }
    #[test]
    fn clustered_lists_precede_raster_consumers() {
        for path in [false, true] {
            for cluster in [false, true] {
                for screen_refraction in [false, true] {
                    if path && screen_refraction {continue;}
                    let plan = crate::plan::ScenePlan {
                        decoupled: !path, exposure_samples: 1, visibility_samples: 1, screen_refraction,
                        effects: crate::plan::EffectPlan { path, ..Default::default() },
                        draws: Vec::new(), casters: Default::default(),
                        transparent: screen_refraction, deform: false,
                        rays: path, cluster, samples: 2, aovs: false, crypto: false,
                    };
                    let graph = Graph::new(&plan, true).unwrap();
                    let index = |p| graph.order.iter().position(|s| s.pass == p);
                    assert_eq!(index(Pass::Clusters).is_some(), cluster);
                    if let Some(clusters) = index(Pass::Clusters) {
                        assert!(clusters < index(if path { Pass::Path } else { Pass::Shade }).unwrap());
                        if screen_refraction {assert!(clusters < index(Pass::Refraction).unwrap());}
                        let step = &graph.order[clusters];
                        for _repeat in [false, true] {
                            let bits = RunBits { color: true, final_sample: false,
                                probes: false, fibre: false, images: false, pixels: false };
                            assert!(bits.runs(step.run), "each colour sample needs current camera clusters");
                        }
                    }
                }
            }
        }
    }
    #[test]
    fn retained_reads_precede_writers_and_dropped_outputs_are_placeholders() {
        let mut b = Builder::default();
        b.pass(Pass::Compositor).when(false).writes(&[]);
        b.pass(Pass::Resolve)
            .reads(&["linear sample accumulation"])
            .writes(&["linear sample accumulation", VIEW_COLOUR]);
        let graph = Graph::compile(b, &[VIEW_COLOUR]).unwrap();
        assert_eq!(graph.order.len(), 1);
        assert_eq!(graph.order[0].pass, Pass::Resolve);
    }
    #[test]
    fn denoiser_retains_controls_before_sample_accumulation() {
        let plan = crate::plan::ScenePlan {
            decoupled: false, exposure_samples: 1, visibility_samples: 1, screen_refraction: false,
            effects: crate::plan::EffectPlan {
                denoise: true,
                ..Default::default()
            },
            draws: Vec::new(),
            casters: Default::default(),
            transparent: false,
            deform: false,
            rays: false,
            cluster: false,
            samples: 4,
            aovs: false,
            crypto: false,
        };
        let graph = Graph::new(&plan, true).unwrap();
        let index = |p| graph.order.iter().position(|s| s.pass == p).unwrap();
        assert!(index(Pass::Controls) < index(Pass::PostSource));
        assert!(index(Pass::PostSource) < index(Pass::Denoise));
        assert!(index(Pass::Denoise) < index(Pass::Resolve));
    }
    #[test]
    fn query_controls_retain_acceleration_without_beauty() {
        for trace in [false,true] {
            let plan=crate::plan::ScenePlan {
                decoupled:true,exposure_samples:1,visibility_samples:1,screen_refraction:false,
                effects:crate::plan::EffectPlan {path:false,trace,..Default::default()},
                draws:Vec::new(),casters:Default::default(),transparent:false,
                deform:false,rays:true,cluster:false,samples:1,aovs:false,crypto:false,
            };
            let outputs=crate::compositor::Dependencies {normals:true,..Default::default()};
            let graph=Graph::for_outputs(&plan,true,Some(outputs)).unwrap();
            assert!(!graph.runs(Pass::Path) && !graph.runs(Pass::Shade));
            let mut declared=Builder::default();declare(&mut declared,&plan);
            for pass in [Pass::Depth,Pass::Forward,Pass::TransparentControls] {
                let node=declared.0.iter().find(|node|node.pass==pass).unwrap();
                assert_eq!(node.reads.contains(&"ray structures"),trace);
            }
            if trace {
                let index=|pass|graph.order.iter().position(|step|step.pass==pass).unwrap();
                assert!(index(Pass::Rays)<index(Pass::Depth));
                assert!(index(Pass::Rays)<index(Pass::Forward));
            }
        }
    }
    #[test]
    fn passes_prune_by_sinks() {
        let build = || {
            let mut b = Builder::default();
            b.pass(Pass::Rays).writes(&["ray structures"]);
            b.pass(Pass::Forward)
                .reads(&["ray structures"])
                .writes(&["HDR resolved"]);
            // Written but read by nothing that reaches a sink.
            b.pass(Pass::Ao)
                .writes(&["AO filtered visibility depth normal"]);
            b.pass(Pass::Resolve)
                .reads(&["HDR resolved"])
                .writes(&["packed PNG pixels", VIEW_COLOUR]);
            b.pass(Pass::Readback)
                .reads(&["packed PNG pixels"])
                .writes(&[CPU_READBACK]);
            b
        };
        let passes = |g: &Graph| g.order.iter().map(|s| s.pass).collect::<Vec<_>>();
        let all = Graph::compile(build(), &[VIEW_COLOUR, CPU_READBACK]).unwrap();
        use Pass::*;
        assert_eq!(passes(&all), [Rays, Forward, Resolve, Readback]);
        assert!(all.reads("packed PNG pixels"));
        let colour = Graph::compile(build(), &[VIEW_COLOUR]).unwrap();
        assert_eq!(passes(&colour), [Rays, Forward, Resolve]);
        assert!(!colour.reads("packed PNG pixels"));
    }

    #[test]
    fn path_pilot_precedes_transport_and_runs_on_every_sample() -> Result<()> {
        let r = pollster::block_on(crate::Renderer::create(
            crate::DeviceNeeds::ALL,
            crate::DeviceMode::Noop(crate::NoopWork::Check { shaders: false }),
        ))?;
        let layout = r.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pilot test"),
            entries: &[],
        });
        let pipeline_layout = r.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pilot test"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let module = r.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pilot test"),
            source: wgpu::ShaderSource::Wgsl("@compute @workgroup_size(1) fn main() {}".into()),
        });
        let pipeline = r.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("pilot test"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let bind = r.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pilot test"),
            layout: &layout,
            entries: &[],
        });
        let dummy = || Dispatch::new(&pipeline, bind.clone(), [1, 1, 1]);
        let plan = crate::plan::ScenePlan {
            decoupled: false,
            exposure_samples: 32,
            visibility_samples: 1,
            screen_refraction: false,
            effects: crate::plan::EffectPlan { path: true, ..Default::default() },
            draws: Vec::new(),
            casters: Default::default(),
            transparent: false,
            deform: false,
            rays: true,
            cluster: false,
            samples: 32,
            aovs: false,
            crypto: false,
        };
        let graph = Graph::new(&plan, true)?;
        let feedback = std::sync::Arc::new(PathFeedback::new(&r.device, None, 0, 16, Default::default()));
        let mut recorder = Recorder::default();
        recorder.compute(
            Pass::Path,
            "queue round 0",
            "queue round 0",
            false,
            vec![
                dummy().at_path_stage(0, 6, 0, true),
                dummy().at_path_stage(0, 1, 0, true),
            ],
        );
        recorder.feedback_last(&r, Some(feedback.clone()));
        recorder.stream_last(StreamWavefront {
            film: None,
            photon: None,
            catcher: None,
            first_even: None,
            even: vec![],
            odd: vec![],
            needs_refill: false,
            capacity: 1,
            pixel_count: 1,
            scheduled_rounds: 1,
            adaptive_pilot: None,
            cursor_offset: 0,
            header_offsets: [0, 0],
            boundary_offsets: None,
            profile: None,
        });
        recorder.compute(
            Pass::Path,
            "check terminations",
            "check terminations",
            false,
            vec![dummy().at_path_stage(0, 7, 0, false)],
        );
        recorder.feedback_last(&r, Some(feedback));
        recorder.path_pilot(AdaptiveCheckpoints {
            support: dummy(),
            reductions: vec![dummy()],
        });

        let steps = graph.record(true, recorder)?;
        let path_steps: Vec<&Step> = steps.iter().filter(|s| s.pass == Pass::Path).collect();
        assert_eq!(path_steps.len(), 3, "pilot + transport + publish");
        assert!(matches!(path_steps[0].work, Work::PathPilot(_)));
        assert!(matches!(path_steps[1].work, Work::Compute(_)));
        assert!(matches!(path_steps[2].work, Work::Compute(_)));

        // Transport sample (checkpoint on batch boundary, e.g. sample 16 with batch 16):
        // PathPilot must precede start_camera (mode 1) and run on the sample.
        assert!(path_steps[0].has_path_work(16, false));
        assert!(path_steps[1].has_path_work(16, false));
        assert!(path_steps[2].has_path_work(16, false));
        // Non-transport sample (checkpoint inside a batch, e.g. sample 17 or sample 16 with batch 32):
        // transport is skipped, while PathPilot still runs before publish_sample (mode 7).
        assert!(path_steps[0].has_path_work(17, false));
        assert!(!path_steps[1].has_path_work(17, false));
        assert!(path_steps[1].has_path_work(17, true));
        assert!(path_steps[2].has_path_work(17, false));
        assert!(!path_steps[0].has_nested_path_spans());
        assert!(!path_steps[0].needs_interop());
        Ok(())
    }

    /// Exact scheduling model of `path_stages.slang` streaming wavefront refill:
    /// `reset_all` refills whenever `cursor < total_work && next_active <= capacity >> 2`,
    /// filling every inactive slot sequentially from `cursor`.
    struct MockStreamGpu {
        slots: Vec<usize>,
        total_work: u64,
        cursor: u64,
        completed: u64,
        refills: usize,
        round: usize,
        lifetime_for: Box<dyn FnMut(usize, usize, usize) -> usize>,
    }

    impl MockStreamGpu {
        fn new(
            total_work: u64,
            capacity: u32,
            mut lifetime_for: impl FnMut(usize, usize, usize) -> usize + 'static,
        ) -> Self {
            let cap = capacity as usize;
            let initial = total_work.min(u64::from(capacity)) as usize;
            let mut slots = vec![0usize; cap];
            for (rank, slot) in slots.iter_mut().take(initial).enumerate() {
                *slot = lifetime_for(0, rank, initial);
            }
            Self {
                slots,
                total_work,
                cursor: initial as u64,
                completed: 0,
                refills: 0,
                round: 0,
                lifetime_for: Box::new(lifetime_for),
            }
        }

        fn active(&self) -> u32 {
            self.slots.iter().filter(|&&rem| rem > 0).count() as u32
        }

        fn step_to(&mut self, target: usize) -> (u64, u32) {
            assert!(target > self.round, "batches must advance at least one round");
            let cap = self.slots.len();
            let threshold = cap >> 2;
            while self.round < target {
                for rem in &mut self.slots {
                    if *rem > 0 {
                        *rem -= 1;
                        if *rem == 0 {
                            self.completed += 1;
                        }
                    }
                }
                let next_active = self.slots.iter().filter(|&&rem| rem > 0).count();
                if self.cursor < self.total_work && next_active <= threshold {
                    self.refills += 1;
                    let dead = cap - next_active;
                    let admit = ((self.total_work - self.cursor) as usize).min(dead);
                    let mut rank = 0usize;
                    for rem in &mut self.slots {
                        if *rem == 0 && self.cursor < self.total_work {
                            *rem = (self.lifetime_for)(self.refills, rank, admit);
                            self.cursor += 1;
                            rank += 1;
                        }
                    }
                }
                self.round += 1;
            }
            (self.cursor, self.active())
        }
    }

    #[test]
    fn stream_wavefront_staggered_lifetimes_drains_past_full_pool_cap() -> Result<()> {
        // Counterexample from #6136: R=10, total_work=16*capacity. In every cohort,
        // capacity/4 paths survive 10 rounds and the rest survive 9 rounds, so each
        // refill admits only 3/4 of capacity every 9 rounds. At the old cap of
        // (16 + 1) * 10 = 170 rounds, only 18 refills (14.5 pools) have been admitted.
        for capacity in [64u32, 100u32] {
            let r = 10usize;
            let total_work = 16 * u64::from(capacity);
            let old_cap = (total_work.div_ceil(u64::from(capacity)) as usize + 1) * r;
            let long_survivors = (capacity >> 2) as usize;
            let mut probe_gpu = MockStreamGpu::new(total_work, capacity, move |_cohort, rank, _admit| {
                if rank < long_survivors { r } else { r - 1 }
            });
            let (cursor_at_old_cap, active_at_old_cap) = probe_gpu.step_to(old_cap);
            assert!(
                cursor_at_old_cap < total_work && active_at_old_cap > 0,
                "counterexample must still have unprocessed work at old cap {old_cap}: \
                 cursor={cursor_at_old_cap}/{total_work}, active={active_at_old_cap}"
            );

            let mut gpu = MockStreamGpu::new(total_work, capacity, move |_cohort, rank, _admit| {
                if rank < long_survivors { r } else { r - 1 }
            });
            let min_iters = total_work.div_ceil(u64::from(capacity)).max(1) as usize;
            let drained_iter = drive_stream_wavefront(
                total_work,
                capacity,
                r,
                min_iters * 3 + 10,
                |_start, target| Ok(gpu.step_to(target)),
            )?;
            assert!(drained_iter > old_cap, "must run past old cap {old_cap}, got {drained_iter}");
            assert_eq!(gpu.cursor, total_work);
            assert_eq!(gpu.completed, total_work);
            assert_eq!(gpu.active(), 0);
            assert_eq!(gpu.refills, 20);
        }

        // Non-multiples of 4, tiny capacities, single-pool batches, and 40-pool runs.
        for &(capacity, total_work, r) in &[
            (1u32, 12u64, 5usize),
            (2, 15, 6),
            (3, 25, 7),
            (4, 100, 10),
            (5, 130, 8),
            (7, 200, 9),
            (16, 16, 10),
            (16, 9, 10),
            (32, 32 * 40, 10),
        ] {
            let long_survivors = (capacity >> 2) as usize;
            let mut gpu = MockStreamGpu::new(total_work, capacity, move |_cohort, rank, _admit| {
                if rank < long_survivors { r } else { (r - 1).max(1) }
            });
            let min_iters = total_work.div_ceil(u64::from(capacity)).max(1) as usize;
            let drained_iter = drive_stream_wavefront(
                total_work,
                capacity,
                r,
                min_iters * 3 + 10,
                |_start, target| Ok(gpu.step_to(target)),
            )?;
            assert!(drained_iter <= stream_wavefront_safety_bound(total_work, capacity, r));
            assert_eq!(gpu.cursor, total_work, "cap={capacity}, work={total_work}, r={r}");
            assert_eq!(gpu.completed, total_work, "cap={capacity}, work={total_work}, r={r}");
            assert_eq!(gpu.active(), 0, "cap={capacity}, work={total_work}, r={r}");
        }
        Ok(())
    }

    #[test]
    fn stream_wavefront_pacing_predictor_is_independent_of_completion() -> Result<()> {
        let capacity = 64u32;
        let total_work = 16 * u64::from(capacity);
        let r = 10usize;
        let long_survivors = (capacity >> 2) as usize;
        let safety_bound = stream_wavefront_safety_bound(total_work, capacity, r);
        for initial_check in [0usize, 1, 5, 58, 170, 189, 190, 191, 500, usize::MAX] {
            let mut gpu = MockStreamGpu::new(total_work, capacity, move |_cohort, rank, _admit| {
                if rank < long_survivors { r } else { r - 1 }
            });
            let drained_iter = drive_stream_wavefront(
                total_work,
                capacity,
                r,
                initial_check,
                |_start, target| Ok(gpu.step_to(target)),
            )?;
            assert!(
                (190..=safety_bound).contains(&drained_iter),
                "initial_check={initial_check} drained at unexpected iter {drained_iter}"
            );
            assert_eq!(gpu.cursor, total_work);
            assert_eq!(gpu.completed, total_work);
            assert_eq!(gpu.active(), 0);
        }
        Ok(())
    }

    #[test]
    fn stream_wavefront_high_bounce_and_adaptive_skip_never_false_fail() -> Result<()> {
        // High-bounce scenes where every path survives all R rounds across multiple
        // intermediate checks with zero cursor progress between checks.
        for r in [66usize, 130usize] {
            let capacity = 64u32;
            let total_work = 6 * u64::from(capacity);
            let mut gpu = MockStreamGpu::new(total_work, capacity, move |_, _, _| r);
            let drained_iter = drive_stream_wavefront(
                total_work,
                capacity,
                r,
                58,
                |_start, target| Ok(gpu.step_to(target)),
            )?;
            assert!(drained_iter >= 6 * r);
            assert_eq!(gpu.completed, total_work);
            assert_eq!(gpu.active(), 0);
        }

        // Adaptive skipping can advance cursor beyond capacity while leaving active==0
        // and cursor < total_work, and wave InterlockedAdd can overshoot cursor > total_work.
        let capacity = 32u32;
        let total_work = 1000u64;
        let r = 10usize;
        let mut cursor = 256u64; // init skipped 8x capacity and produced 0 active paths
        let mut active = 0u32;
        let mut round = 0usize;
        let drained = drive_stream_wavefront(total_work, capacity, r, 1, |_start, target| {
            while round < target {
                round += 1;
                if cursor < total_work {
                    cursor = (cursor + 256).min(total_work + 31);
                    active = if cursor >= total_work { 16 } else { 0 };
                } else if active > 0 {
                    active = active.saturating_sub(4);
                }
            }
            Ok((cursor, active))
        })?;
        assert!(cursor >= total_work);
        assert_eq!(active, 0);
        assert!(drained <= stream_wavefront_safety_bound(total_work, capacity, r));
        Ok(())
    }

    #[test]
    fn stream_wavefront_stalled_queue_returns_device_diagnostic() {
        let capacity = 64u32;
        let total_work = 1024u64;
        let r = 10usize;

        // 1. Active paths stuck forever before cursor reaches total_work.
        let err = drive_stream_wavefront(total_work, capacity, r, 4, |_s, _t| {
            Ok((u64::from(capacity), capacity))
        })
        .unwrap_err();
        assert_eq!(crate::failure::kind(&err), Some(crate::failure::FailureKind::Device));
        assert!(format!("{err:#}").contains("stalled"), "{err:#}");

        // 2. Refill broken: active==0 while cursor < total_work.
        let err = drive_stream_wavefront(total_work, capacity, r, 4, |_s, _t| {
            Ok((u64::from(capacity), 0))
        })
        .unwrap_err();
        assert_eq!(crate::failure::kind(&err), Some(crate::failure::FailureKind::Device));
        assert!(format!("{err:#}").contains("stalled"), "{err:#}");

        // 3. Tail drain stuck: cursor reached total_work, but 1 path never terminates.
        let err = drive_stream_wavefront(total_work, capacity, r, 4, |_s, _t| {
            Ok((total_work, 1))
        })
        .unwrap_err();
        assert_eq!(crate::failure::kind(&err), Some(crate::failure::FailureKind::Device));
        assert!(format!("{err:#}").contains("stalled"), "{err:#}");

        // 4. Init broken: cursor stays at 0.
        let err = drive_stream_wavefront(total_work, capacity, r, 4, |_s, _t| Ok((0, 0)))
            .unwrap_err();
        assert_eq!(crate::failure::kind(&err), Some(crate::failure::FailureKind::Device));
        assert!(format!("{err:#}").contains("stalled"), "{err:#}");
    }

    #[test]
    fn catcher_replay_refills_before_the_next_path_lifetime() -> Result<()> {
        // #6956 street shot. A prior sample can predict the entire frame,
        // but each pool holds catcher slots until the host observes drain.
        let (work, capacity, lifetime) = (2_073_600u64, 905_008u32, 78usize);
        let bound = stream_wavefront_safety_bound(work, capacity, lifetime);
        let mut cursor = u64::from(capacity);
        let mut ready = lifetime;
        let drained = drive_stream_wavefront_capped(work, capacity, lifetime, bound, true, |_, end| {
            if end < ready {
                return Ok(Some((cursor, 1)));
            }
            let admitted = (work - cursor).min(u64::from(capacity));
            cursor += admitted;
            ready = end + lifetime;
            Ok(Some((cursor, admitted as u32)))
        })?;
        assert_eq!(drained, Some(bound));
        Ok(())
    }

    #[test]
    fn stream_wavefront_leaking_refill_hits_safety_bound_diagnostic() {
        // Broken shader leaks film_slot_live so only 1 slot refills every R-1 rounds:
        // cursor keeps creeping up (avoiding per-window stall), yet cannot drain within
        // the 3/4-refill safety bound and must fail instead of publishing partial work.
        let capacity = 64u32;
        let total_work = 16 * u64::from(capacity);
        let r = 10usize;
        let safety_bound = stream_wavefront_safety_bound(total_work, capacity, r);
        let err = drive_stream_wavefront(total_work, capacity, r, 5, |_s, target| {
            let cursor = (u64::from(capacity) + (target / (r - 1)) as u64).min(total_work - 1);
            Ok((cursor, capacity - 1))
        })
        .unwrap_err();
        assert_eq!(crate::failure::kind(&err), Some(crate::failure::FailureKind::Device));
        let message = format!("{err:#}");
        assert!(
            message.contains("safety bound") && message.contains(&safety_bound.to_string()),
            "{message}"
        );
    }

    #[test]
    fn path_stage_ready_selects_per_stage_specialization_independently() {
        let surface = crate::slang_forward::AUTHORED_SURFACE_STAGE;
        let shadow = crate::slang_forward::SHADOW_STAGE;
        let surface_bit = 1u64 << (crate::passes::path::stages::PathStage::of(surface).program() % 64);
        let shadow_bit = 1u64 << (crate::passes::path::stages::PathStage::of(shadow).program() % 64);

        let pending = !0u64 & !surface_bit & !shadow_bit;
        assert!(!path_stage_ready(Some(surface), false, pending));
        assert!(!path_stage_ready(Some(shadow), false, pending));

        let partial = pending | shadow_bit;
        assert!(!path_stage_ready(Some(surface), false, partial));
        assert!(path_stage_ready(Some(shadow), false, partial));

        let ready = !0u64;
        assert!(path_stage_ready(Some(surface), false, ready));
        assert!(path_stage_ready(Some(shadow), false, ready));

        assert!(!path_stage_ready(None, false, ready));
        assert!(path_stage_ready(None, true, pending));
    }

    #[test]
    fn stream_wavefront_64spp_hd_converges_in_few_syncs() -> Result<()> {
        // 1080p @ 64 spp with direct accumulation (total_work = 132.7M, capacity = 350K)
        // must converge geometrically rather than crawling in 32-round sync steps.
        let capacity = 350_000u32;
        let total_work = 1920u64 * 1080 * 64;
        let r = 8usize;
        let min_iters = total_work.div_ceil(u64::from(capacity)) as usize;
        let initial_check = min_iters + min_iters / 2 + 10;
        let mut syncs = 0usize;
        let mut cursor = u64::from(capacity);
        let rate_per_round = u64::from(capacity) / 4; // steady-state ~4 bounces/path
        let drained = drive_stream_wavefront(total_work, capacity, r, initial_check, |start, target| {
            syncs += 1;
            let rounds = (target - start) as u64;
            cursor = cursor.saturating_add(rounds.saturating_mul(rate_per_round));
            let active = if cursor >= total_work + rate_per_round * 2 { 0 } else { capacity / 2 };
            Ok((cursor.min(total_work), active))
        })?;
        assert!(drained > min_iters * 3, "expected ~4x min_iters drain, got {drained}");
        assert!(syncs <= 8, "geometric step should converge in <= 8 syncs, took {syncs}");
        Ok(())
    }

    #[test]
    fn stream_wavefront_zero_refill_drains_early_and_caps_at_scheduled_rounds() -> Result<()> {
        let capacity = 256u32;
        let total_work = 128u64;
        let r = 66usize;
        // Paths terminate after 10 rounds; zero-refill mode drains at the first
        // check once active hits 0 without exceeding scheduled_rounds.
        let mut checks = 0usize;
        let drained = drive_stream_wavefront(total_work, capacity, r, 12, |_start, target| {
            checks += 1;
            let active = if target < 10 { 128 } else { 0 };
            Ok((total_work, active))
        })?;
        assert_eq!(drained, 12);
        assert_eq!(checks, 1);

        // Paths surviving all scheduled_rounds terminate once target reaches r.
        let mut checks = 0usize;
        let drained = drive_stream_wavefront(total_work, capacity, r, 12, |_start, target| {
            checks += 1;
            let active = if target < r { 64 } else { 0 };
            Ok((total_work, active))
        })?;
        assert_eq!(drained, r);
        assert!(checks >= 2);
        Ok(())
    }

    #[test]
    fn interrupted_stream_batch_exits_at_the_stall_check() -> Result<()> {
        assert_eq!(drive_stream_wavefront_capped(12, 8, 4, 4, false, |_, _| Ok(None))?, None);
        assert!(drive_stream_wavefront_capped(12, 8, 4, 4, false, |_, _| Ok(Some((4, 0)))).is_err());
        Ok(())
    }
}
