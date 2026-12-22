use super::*;
pub use super::SimReceipt;
pub use super::sim_callback::SimCallback;
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Image {
    #[schemars(extend("x-source" = "vork (explicit contract/technique choice)", "x-help-path" = "image.file", "x-help" = "file-path; XOR render; png jpg tif hdr exr ies mov mp4 mkv webm or %04d frame pattern; 8-bit may be block-compressed; 16-bit integer and floating-point inputs use uncompressed half-float precision, not exact source integer codes; ies: LM-63 Type C"))]
    pub file: Option<String>,
    /// Seconds into media; omitted follows scene time. EXR sequences honor
    /// framesPerSecond metadata; other sequences use render.fps.
    #[serde(default)]
    #[schemars(extend("x-source" = "vork (footage clock)", "x-help-path" = "image.time", "x-help" = "number|rational string|null; seconds from first displayed frame; null follows scene time; animatable; subframes hold; out-of-range holds ends"))]
    pub time: Option<vork_time::Clock>,
    #[serde(default)]
    #[schemars(extend("x-source" = "vork (nested scene-linear render)", "x-help-path" = "image.render", "x-help" = "ImageRender; renders a camera view into the texture; inherits the parent’s profile settings, including its sample budget and any --set samples override; inherits fps and AOVs; closed shutter; scene-linear premultiplied RGBA", "x-help-extra" = "image.render restrictions: shared parent pose; aperture sampling is renderer-selected; geometry_opacity/alpha_cutoff/geometry_normal/environment image inputs unsupported"))]
    pub render: Option<ImageRender>,
    /// A rendered image's composition: its image graph, run on the capture before it is published.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("x-source" = "vork", "x-help-path" = "image.composition", "x-help" = "{compositor}|null; a rendered image's image graph; requires render"))]
    pub composition: Option<ImageComposition>,
    /// The canvas node this image is a picture of, once the document around the canvas is split from it
    /// (`Scene::without_compositions`): the 2D engine draws it. Never authored.
    #[serde(skip)]
    pub picture_of: Option<String>,
    /// Explicit input encoding; omitted uses embedded colour metadata, then the format fallback.
    #[serde(default)]
    #[schemars(extend("x-source" = "Blender 5.2.1 Image.colorspace_settings.name", "x-help-path" = "image.color_space", "x-help" = "sRGB|Display P3|Linear Rec.709|Linear Rec.2020|ACEScg|Non-Color|null; omitted/null: embedded colour description, else hdr/exr/ies linear Rec.709 and other files sRGB"))]
    pub color_space: Option<ColorSpace>,
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "super::output::optional_present")]
    #[schemars(with = "Wrap", extend("default" = "repeat", "x-source" = "glTF 2.0 sampler.wrapS", "x-help-path" = "image.wrap_s", "x-help" = "repeat|clamp_to_edge|mirrored_repeat; omitted on a fitted canvas paint: clamp_to_edge"))]
    pub wrap_s: Option<Wrap>,
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "super::output::optional_present")]
    #[schemars(with = "Wrap", extend("default" = "repeat", "x-source" = "glTF 2.0 sampler.wrapT", "x-help-path" = "image.wrap_t", "x-help" = "repeat|clamp_to_edge|mirrored_repeat; omitted on a fitted canvas paint: clamp_to_edge"))]
    pub wrap_t: Option<Wrap>,
    #[serde(default)]
    #[schemars(extend("x-source" = "glTF 2.0 sampler.magFilter (undefined default: vork linear)", "x-help-path" = "image.mag_filter", "x-help" = "nearest|linear"))]
    pub mag_filter: MagFilter,
    #[serde(default)]
    #[schemars(extend("x-source" = "glTF 2.0 sampler.minFilter (undefined default: vork linear_mipmap_linear, anisotropic)", "x-help-path" = "image.min_filter", "x-help" = "nearest|linear|nearest_mipmap_nearest|linear_mipmap_nearest|nearest_mipmap_linear|linear_mipmap_linear"))]
    pub min_filter: MinFilter,
}
impl Image {
    /// This rendered image's graph: its composition's ordered entries.
    pub fn compositor(&self) -> &[CompositeEntry] {
        self.composition.as_ref().map_or(&[][..], |composition| composition.compositor.as_slice())
    }
    /// The render this image runs: its own fields and image graph over the settings it inherits from
    /// `parent`. None for an image that is not rendered.
    pub fn resolved_render(&self, parent: &Render) -> Option<Render> {
        let render = self.render.as_ref()?;
        Some(Render {
            camera: render.camera.clone(),
            root: render.root.clone(),
            resolution: render.resolution,
            background: render.background.clone(),
            compositor: self.compositor().to_vec(),
            settings: parent.settings.clone(),
            fps: parent.fps,
            aovs: parent.aovs.clone(),
            ..Render::default()
        })
    }
    /// Upload encoding after input colour conversion. Metadata is resolved by the decoder.
    pub fn is_srgb(&self) -> bool {
        if self.render.is_some() || self.picture_of.is_some() {
            return false;
        }
        match self.color_space {
            Some(ColorSpace::LinearRec709 | ColorSpace::LinearRec2020 | ColorSpace::ACEScg | ColorSpace::NonColor) => false,
            // Float files upload scene-linear whatever they declare: EXR pixels are associated, and a transfer
            // curve applied to associated colour is wrong. The decoder converts a declared encoded space itself.
            Some(ColorSpace::Srgb | ColorSpace::DisplayP3) | None => !std::path::Path::new(self.file.as_deref().unwrap_or(""))
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| ["hdr", "exr", "ies"].iter().any(|float| e.eq_ignore_ascii_case(float))),
        }
    }
    /// Native scalar data bindings require linear channels. The sRGB
    /// transfer applies to RGB only, so alpha remains available.
    pub fn supports_data_read(&self, channel: Option<&Channel>) -> bool {
        match self.color_space {
            None => !self.is_srgb() || matches!(channel, Some(Channel::A)),
            Some(ColorSpace::Srgb) => matches!(channel, Some(Channel::A)),
            Some(ColorSpace::NonColor | ColorSpace::LinearRec709) => true,
            _ => false,
        }
    }
    pub fn sampler(&self) -> Sampler {
        Sampler {
            wrap_s: self.wrap_s.unwrap_or_default(),
            wrap_t: self.wrap_t.unwrap_or_default(),
            mag_filter: self.mag_filter,
            min_filter: self.min_filter,
        }
    }
}
/// The glTF 2.0 sampler of an image.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq, Hash)]
pub struct Sampler {
    pub wrap_s: Wrap,
    pub wrap_t: Wrap,
    pub mag_filter: MagFilter,
    pub min_filter: MinFilter,
}
impl Sampler {
    /// glTF sampler codes: (wrapS, wrapT, minFilter, magFilter).
    pub fn gltf_codes(&self) -> (u32, u32, u32, u32) {
        let wrap = |w: Wrap| match w {
            Wrap::Repeat => 10497,
            Wrap::ClampToEdge => 33071,
            Wrap::MirroredRepeat => 33648,
        };
        let min = match self.min_filter {
            MinFilter::Nearest => 9728,
            MinFilter::Linear => 9729,
            MinFilter::NearestMipmapNearest => 9984,
            MinFilter::LinearMipmapNearest => 9985,
            MinFilter::NearestMipmapLinear => 9986,
            MinFilter::LinearMipmapLinear => 9987,
        };
        let mag = match self.mag_filter {
            MagFilter::Nearest => 9728,
            MagFilter::Linear => 9729,
        };
        (wrap(self.wrap_s), wrap(self.wrap_t), min, mag)
    }
}
/// Settings that a nested image may author. The parent owns transport and time;
/// a capture has a closed shutter and runs the automatic per-step compositor.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct ImageRender {
    #[schemars(extend("x-source" = "vork (explicit contract/technique choice)", "x-help-path" = "image.render.camera", "x-help" = "camera-node-name|null; null = the only authored camera, else first imported"))]
    pub camera: Option<String>,
    #[schemars(extend("x-source" = "vork (explicit contract/technique choice)", "x-help-path" = "image.render.root", "x-help" = "node-name|null; only this subtree draws and is lit; objects outside still cast shadows; null = whole scene"))]
    pub root: Option<String>,
    #[schemars(extend("x-source" = "Blender 5.2.1 RenderSettings.resolution_x/resolution_y", "x-help-path" = "image.render.resolution", "x-help" = "uvec2"))]
    pub resolution: [u32; 2],
    #[schemars(extend("x-source" = "vork (Blender RenderSettings.film_transparent plus a constant RGB)", "x-help-path" = "image.render.background", "x-help" = "environment|transparent|RGB"))]
    pub background: Background,
}
/// `images.<name>.composition`: the image graph of a rendered image.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ImageComposition {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    #[schemars(extend("x-source" = "vork", "x-help-path" = "image.composition.compositor", "x-help" = "same ordered image graph as composition.compositor; names local to this capture"))]
    pub compositor: Vec<CompositeEntry>,
}
impl Default for ImageRender {
    fn default() -> Self {
        let r = Render::default();
        Self {
            camera: r.camera,
            root: r.root,
            resolution: r.resolution,
            background: r.background,
        }
    }
}
/// Blender colour space names, verbatim.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, JsonSchema, PartialEq, Eq, Hash)]
pub enum ColorSpace {
    #[serde(rename = "sRGB")]
    Srgb,
    #[serde(rename = "Linear Rec.709")]
    LinearRec709,
    #[serde(rename = "Linear Rec.2020")]
    LinearRec2020,
    ACEScg,
    #[serde(rename = "Display P3")]
    DisplayP3,
    #[serde(rename = "Non-Color")]
    NonColor,
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize, JsonSchema, Default, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum Wrap {
    #[default]
    Repeat,
    ClampToEdge,
    MirroredRepeat,
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize, JsonSchema, Default, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum MagFilter {
    Nearest,
    #[default]
    Linear,
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize, JsonSchema, Default, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum MinFilter {
    Nearest,
    Linear,
    NearestMipmapNearest,
    LinearMipmapNearest,
    NearestMipmapLinear,
    #[default]
    LinearMipmapLinear,
}
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Program {
    /// Writable single-u32 binding whose element zero is published by publish_stop.
    #[serde(default, skip_serializing_if="Option::is_none")]
    #[schemars(extend("x-source" = "vork simulation contract", "x-help-path" = "program.stop_output", "x-help" = "binding alias for publish_stop(uint value); fixed single-u32 simulation output"))]
    pub stop_output: Option<String>,
    /// Resolved bundled compute entry, used by the scheduler for endpoint sampling and diagnostics.
    #[serde(skip)]
    pub bundled_compute: Option<String>,
    /// Original declaration for diagnostics after resolving named compute invocations.
    #[serde(skip)]
    pub callback_origin: Option<String>,
    #[serde(default, skip_serializing_if="Option::is_none")]
    #[schemars(extend("x-source" = "simulation invocation", "x-help-path" = "program.sim_callback", "x-help" = "typed entry selected by the simulation builder"))]
    pub sim_callback: Option<SimCallback>,
    #[serde(default, skip_serializing_if="Option::is_none")]
    #[schemars(extend("x-source" = "simulation invocation", "x-help-path" = "program.sim_receipt", "x-help" = "rigid|smoke_open_floor; typed diagnostic receipt selected by the simulation builder"))]
    pub sim_receipt: Option<SimReceipt>,
    #[serde(default, skip_serializing_if="Option::is_none")]
    #[schemars(extend("x-source" = "vork bundled compute programs", "x-help-path" = "program.program", "x-help" = "named compute source, e.g. sim/smoke_advect; XOR file or source"))]
    pub program: Option<String>,
    #[schemars(extend("x-source" = "vork (explicit contract/technique choice)", "x-help-path" = "program.schedule", "x-help" = "install|frame|simulation; frame uses output FPS; simulation uses scene.simulation pass order; each material instance dispatches with its inputs"))]
    pub schedule: Option<ComputeSchedule>,
    #[schemars(extend("x-source" = "vork (explicit contract/technique choice)", "x-help-path" = "program.dispatch", "x-help" = "item count or [x,y,z] threads; install/init dt=0; frame schedule frame 0 dt=0; simulation ticks use fixed dt"))]
    pub dispatch: Option<ComputeDispatch>,
    #[schemars(extend("x-source" = "vork (explicit contract/technique choice)", "x-help-path" = "program.file", "x-help" = "file-path; XOR source; Slang module, import vork"))]
    pub file: Option<String>,
    #[schemars(extend("x-source" = "vork (explicit contract/technique choice)", "x-help-path" = "program.source", "x-help" = "Slang source; XOR file; import vork", "x-help-extra" = "program enum inputs: lowercased Slang case-name tokens (e.g. fog_glow)"))]
    pub source: Option<String>,
    #[serde(default,skip_serializing_if="Option::is_none")]
    #[schemars(extend("x-source" = "vork program source location", "x-help-path" = "program.source_origin", "x-help" = "virtual filename|null; inline source only; resolves local imports"))]
    pub source_origin: Option<String>,
}
/// Number of threads, independent of the internal workgroup size.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum ComputeDispatch {
    Count(u32),
    Dimensions([u32; 3]),
}
impl ComputeDispatch {
    pub fn threads(self) -> [u32; 3] {
        match self {
            Self::Count(n) => [n, 1, 1],
            Self::Dimensions(n) => n,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ComputeSchedule {
    Frame,
    Install,
    /// Invoked only by the scene simulation schedule.
    Simulation,
}
/// A deterministic fixed-clock schedule over ordinary typed named buffers.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Simulation {
    /// Time of the initialized state S0, in seconds.
    #[schemars(extend("x-source" = "vork simulation contract", "x-help-path" = "simulation.t0", "x-help" = "number|rational string; seconds; initialized state S0; requests before t0 hold S0"))]
    pub t0: vork_time::Clock,
    /// Positive fixed tick duration, in seconds; independent of render FPS.
    #[schemars(extend("x-source" = "vork simulation contract", "x-help-path" = "simulation.dt", "x-help" = "number|rational string; positive finite seconds; fixed tick independent of output FPS; inputs sample left endpoints"))]
    pub dt: vork_time::Clock,
    /// Simulation randomness is independent of image sampling randomness.
    #[schemars(extend("x-source" = "vork simulation contract", "x-help-path" = "simulation.seed", "x-help" = "u32; independent of image sampling seed"))]
    pub seed: u32,
    /// Complete persistent state and scratch buffers used by these passes.
    #[schemars(extend("x-source" = "vork simulation contract", "x-help-path" = "simulation.state", "x-help" = "buffer-name[]; complete typed persistent and scratch state; exclusive schedule ownership"))]
    pub state: Vec<String>,
    /// Ordered compute program names establishing S0.
    #[schemars(extend("x-source" = "vork simulation contract", "x-help-path" = "simulation.init", "x-help" = "program-name[]; ordered initialization passes; schedule simulation"))]
    pub init: Vec<String>,
    /// Ordered compute program names advancing Sn to Sn+1.
    #[schemars(extend("x-source" = "vork simulation contract", "x-help-path" = "simulation.steps", "x-help" = "program-name[]; ordered tick passes with storage barriers; schedule simulation"))]
    pub steps: Vec<String>,
    /// Ordered, nonoverlapping ranges of tick passes with bounded iteration counts.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    #[schemars(extend("x-source" = "vork simulation contract", "x-help-path" = "simulation.repeats", "x-help" = "ordered disjoint ranges in steps; start inclusive, end exclusive; 1 to 32 iterations, or up to 255 with until"))]
    pub repeats: Vec<SimulationRepeat>,
    /// Bundled solvers as their builders recorded them. A recorded solver's
    /// expanded resources and passes are a read-only view of this record.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    #[schemars(extend("x-source" = "vork simulation contract", "x-help-path" = "simulation.solvers", "x-help" = "[{library, options}]; written by vork sim rigid; its expanded resources and passes are read-only: admission rebuilds them from options and refuses any difference; change a solver by re-running vork sim rigid"))]
    pub solvers: Vec<SolverRecord>,
}
/// One bundled solver's intent: the library and the options its builder took.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SolverRecord {
    /// Bundled solver library, such as `sim/rigid`.
    pub library: String,
    /// The builder options, including the solver name.
    pub options: serde_json::Map<String, serde_json::Value>,
}
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SimulationRepeat {
    /// Index of the first step in the repeated block.
    pub start: usize,
    /// Index of the first step after the block.
    pub end: usize,
    /// Maximum number of passes through the block.
    pub iterations: u64,
    /// A matching word at the end of a sweep declares all later sweeps no-ops.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("x-source" = "vork simulation contract", "x-help-path" = "simulation.repeats.until", "x-help" = "optional {buffer, equals}. Stop when a sweep leaves the named one-word u32 buffer equal to the given value. Later sweeps must be no-ops because replay may run one extra sweep"))]
    pub until: Option<RepeatUntil>,
    /// Buffers grown together when the measured count exceeds their row capacity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("x-source" = "vork simulation contract", "x-help-path" = "simulation.repeats.grow", "x-help" = "count names a single-u32 state buffer; buffers lists one-dimensional state buffers scaled together on tick retry; shortest length sets initial row capacity"))]
    pub grow: Option<GrowableBuffers>,
    /// Fixed u32[3] control: requested subdivision factor, substep index, substeps per tick.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("x-source" = "vork simulation contract", "x-help-path" = "simulation.repeats.substeps", "x-help" = "fixed three-u32 state buffer for whole-tick retry; the solver raises word zero above one for a shorter substep; words one and two are its index and count"))]
    pub substeps: Option<String>,
}
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RepeatUntil {
    /// Single-u32 simulation state buffer written within the repeated range.
    pub buffer: String,
    /// Word value that ends the repeat.
    pub equals: u32,
}
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GrowableBuffers {
    /// Fixed, single-u32 state buffer holding the number of required rows.
    pub count: String,
    /// One-dimensional state buffers scaled together. The shortest declared length
    /// is the initial row capacity. Other lengths must be whole multiples of it.
    pub buffers: Vec<String>,
}
impl Simulation {
    pub fn valid_dt(dt: &vork_time::Clock) -> bool {
        let seconds = dt.as_f32();
        seconds.is_finite() && seconds > 0.
    }
}
impl Program {
    /// Compute schedules invoke the exported `compute` entry, verified by Slang.
    /// Materials select surface (Closure or curves-only Hair), entries they consume.
    pub fn is_compute(&self) -> bool {
        self.schedule.is_some()
    }
    /// Whether this compute program writes the buffer bound to its input
    /// `alias`; `simulation_state` when the scene's simulation owns that
    /// buffer. A simulation callback writes only its role's slots; a simulation
    /// pass writes only simulation state and reads non-state buffers read-only;
    /// a frame or install program only reads simulation state.
    pub fn binding_writes(&self, alias: &str, simulation_state: bool) -> bool {
        match self.sim_callback {
            Some(role) => role.writes_binding(alias),
            None => match self.schedule {
                Some(ComputeSchedule::Simulation) => simulation_state,
                Some(ComputeSchedule::Frame | ComputeSchedule::Install) => !simulation_state,
                None => false,
            },
        }
    }
}
fn openpbr() -> String {
    "std/openpbr".into()
}
#[derive(Clone, Debug, PartialEq, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(extend("x-help-extra" = "material (glTF import): mapped to OpenPBR; coat_ior 1.5; occlusion affects indirect only"))]
/// A program instance or a local surface graph.
pub struct Material {
    #[serde(default = "openpbr", skip_serializing_if = "String::is_empty")]
    #[schemars(extend("x-source" = "vork (explicit contract/technique choice)", "x-help-path" = "material.program", "x-help" = "program-name|inline program|<library>/<module>; std/openpbr, std/hair (curves only), or custom", "x-help-extra" = "program.surface emission: authoritative radiance for hits and light samples; lit output is authored shading\nprogram.surface: Closure|Blend|Hair surface(ShadingContext,Inputs); Hair needs curves"))]
    #[schemars(with = "NameOr<Program>")]
    pub program: String,
    #[serde(default, skip_serializing_if = "Table::is_empty")]
    #[schemars(extend("default" = {}, "x-source" = "OpenPBR Surface 1.1.1 defaults (spec table)", "x-help-path" = "material.inputs", "x-help" = "{name: number|vector|bool|enum-token|{image}|{buffer}|{attribute}|{grid}|{aov}|{coverage}|{step}|{channel}|{geometry}}", "x-help-extra" = "material.inputs (transmission): transmission_depth 0 = sqrt(tint) per solid interface; thin sheets = full tint; positive-depth solids = Beer absorption\nmaterial.inputs (animation): numeric scalar/vector/colour inputs on surface/environment/compute/compositor/display programs use ordinary tracks; geometry_thin_walled is structural; an omitted animated program input has a zero blend baseline (author inputs for another baseline)\nmaterial.inputs (coat): coat_color tints the base and emission; coat_darkening reduces reflected base light\nmaterial.inputs (approximations): base_diffuse_roughness uses Lambert diffuse; std/path evaluates transmission scatter on static closed solids with positive transmission depth; raster approximates scattering with Beer-only transmission\nmaterial.inputs.subsurface: thick: radius × radius_scale; thin: diffuse reflection/transmission split by scatter_anisotropy"))]
    pub inputs: Table<Input>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "material_graph::Graph", extend("x-source" = "vork", "x-help-path" = "material.graph", "x-help" = "{nodes,surface}; excludes program and inputs"))]
    pub graph: Option<material_graph::Graph>,
    #[serde(default = "material_double_sided")]
    #[schemars(extend("x-source" = "Blender renders both sides; imported glTF retains doubleSided", "x-help-path" = "material.double_sided", "x-help" = "bool; false culls back faces"))]
    pub double_sided: bool,
    /// Highest priority owns an overlapping dielectric region. Equal priorities
    /// use the most recently entered solid; simultaneous entries use solid order.
    #[serde(default)]
    #[schemars(extend("x-source" = "vork (dielectric medium ownership)", "x-help-path" = "material.priority", "x-help" = "integer; highest owns overlapping solid media; equal priorities: last entered wins, simultaneous entries: later solid order wins; lower-priority boundaries change membership only"))]
    pub priority: i32,
    /// Upper bound on absorption plus scattering over all positions, shutter times and channels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("x-source" = "PBRT v4 extinction majorant", "x-help-path" = "material.extinction_majorant", "x-help" = "optional finite nonnegative extinction ceiling in inverse world metres; automatic when omitted"))]
    pub extinction_majorant: Option<f32>,
    /// Meaning of geometry_opacity; the renderer owns its integration method.
    #[serde(default)]
    #[schemars(extend("x-source" = "vork surface presence semantics", "x-help-path" = "material.opacity", "x-help" = "coverage|transmittance|null; null = coverage, transmittance for transmitting surfaces; coverage = occupied area fraction; transmittance = continuous attenuation by 1 - geometry_opacity; renderer chooses integration"))]
    pub opacity: Option<Opacity>,
    /// Source light group name for an emitting surface, hair or medium material on `std/path`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("x-source" = "Blender Object/World lightgroup", "x-help-path" = "material.lightgroup", "x-help" = "string|null; [A-Za-z_][A-Za-z0-9_]* (not ungrouped); emitting surface/hair/medium materials; omit for lightgroup:ungrouped"))]
    pub lightgroup: Option<String>,
    /// Discrete compositing index. Equal authored indices select materials together.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 1, max = 65535), extend("x-source" = "Blender Material.pass_index", "x-help-path" = "material.pass_index", "x-help" = "1..65535|null; material index, assigned in canonical address order when omitted"))]
    pub pass_index: Option<u16>,
}
// Preserve field presence until the choice has been checked. In particular,
// an explicit std/openpbr and an explicit empty inputs table both select a program.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AuthoredMaterial {
    #[serde(default, deserialize_with = "super::output::optional_present")]
    graph: Option<material_graph::Graph>,
    #[serde(default, deserialize_with = "super::output::optional_present")]
    program: Option<String>,
    #[serde(default, deserialize_with = "super::output::optional_present")]
    inputs: Option<Table<Input>>,
    #[serde(default = "material_double_sided")]
    double_sided: bool,
    #[serde(default)]
    priority: i32,
    extinction_majorant: Option<f32>,
    opacity: Option<Opacity>,
    lightgroup: Option<String>,
    pass_index: Option<u16>,
}

impl TryFrom<AuthoredMaterial> for Material {
    type Error = &'static str;

    fn try_from(m: AuthoredMaterial) -> std::result::Result<Self, Self::Error> {
        let program = match (&m.graph, m.program) {
            (Some(_), None) if m.inputs.is_none() => String::new(),
            (Some(_), _) => return Err("graph cannot be combined with program or inputs"),
            (None, Some(name)) if name.is_empty() => return Err("program name cannot be empty"),
            (None, name) => name.unwrap_or_else(openpbr),
        };
        Ok(Self {
            graph: m.graph,
            program,
            inputs: m.inputs.unwrap_or_default(),
            double_sided: m.double_sided,
            priority: m.priority,
            extinction_majorant: m.extinction_majorant,
            opacity: m.opacity,
            lightgroup: m.lightgroup,
            pass_index: m.pass_index,
        })
    }
}

/// The implementation selected by a material binding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaterialImplementation<'a> {
    OpenPbr,
    Source(&'a str),
}

impl Material {
    pub fn image_names(&self) -> impl Iterator<Item = &String> {
        let images = self.inputs.values().filter_map(|input| match input {
            Input::Texture(binding) => Some(&binding.image),
            _ => None,
        });
        images.chain(self.graph.iter().flat_map(material_graph::Graph::dependencies)
            .filter_map(|op| match op.ports.get("image") {
                Some(material_graph::Port::Literal(Input::Token(name))) if op.op == "image" => Some(name),
                _ => None,
            }))
    }

    pub fn buffer_inputs(&self) -> impl Iterator<Item = (&String, &String)> {
        self.inputs.iter().filter_map(|(name, input)| match input {
            Input::Buffer(binding) => Some((name, &binding.buffer)),
            _ => None,
        })
    }

    pub fn implementation(&self) -> MaterialImplementation<'_> {
        match self.program.as_str() {
            "std/openpbr" => MaterialImplementation::OpenPbr,
            source => MaterialImplementation::Source(source),
        }
    }
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Opacity { #[default] Coverage, Transmittance }
/// A material input value. Resources are explicit tagged objects; a plain string is
/// only ever an enum token of the program's reflected input type.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum Input {
    Number(#[serde(deserialize_with="super::numeric")] f32),
    Vector(#[serde(deserialize_with="super::numeric")] Vec<f32>),
    Bool(bool),
    Buffer(BufferBinding),
    Geometry(GeometryBinding),
    Geometries(GeometryArrayBinding),
    Texture(TextureBinding),
    Attribute(AttributeBinding),
    Grid(GridBinding),
    Aov(AovBinding),
    Coverage(CoverageBinding),
    Channel(ChannelBinding),
    Step(StepBinding),
    /// An enum token of the program's reflected input type.
    Token(String),
}
/// A named scene buffer selected by this program instance.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BufferBinding {
    #[schemars(with = "NameOr<Buffer>")]
    #[schemars(extend("x-source" = "vork program buffer", "x-help-path" = "material.buffer.buffer", "x-help" = "buffer name or inline buffer; NAME_load(i), NAME_count, dense NAME_dims; out-of-range reads return zero; mat4 = VorkMat4 {c0..c3 columns}; writable compute buffers also expose NAME_store(i,v), out-of-range stores ignored"))]
    pub buffer: String,
}
/// Read-only evaluated geometry of a named mesh object, sampled by the compute clock.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GeometryBinding {
    #[schemars(extend("x-source" = "vork geometry chain", "x-help-path" = "material.geometry.geometry", "x-help" = "mesh-node name; read-only geometry at the program's canonical sample time"))]
    pub geometry: String,
}
/// Read-only evaluated geometry array of named mesh objects, sampled by the compute clock.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GeometryArrayBinding {
    #[schemars(extend("x-source" = "vork geometry chain", "x-help-path" = "material.geometries.geometries", "x-help" = "mesh-node names; read-only geometry array at the program's canonical sample time"))]
    pub geometries: Vec<String>,
}
/// An earlier named compositor entry, local to this graph.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StepBinding {
    #[schemars(extend("x-source" = "vork", "x-help-path" = "material.step.step", "x-help" = "earlier compositor entry name; clamped bilinear image sampling"))]
    pub step: String,
}
/// A volume grid buffer for a FloatGrid or VectorGrid program input.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GridBinding {
    #[schemars(with = "NameOr<Buffer>")]
    #[schemars(extend("x-source" = "vork (explicit contract/technique choice)", "x-help-path" = "material.grid.grid", "x-help" = "buffer-name|inline buffer; buffer with a grid"))]
    pub grid: String,
}
/// A render.aovs write handle for surface and hair programs.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AovBinding {
    #[schemars(extend("x-source" = "vork (explicit contract/technique choice)", "x-help-path" = "material.aov.aov", "x-help" = "render.aovs name; surface/hair Aov write handle (compositor programs use {channel: \"aov:<name>\"})"))]
    pub aov: String,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AovResolve { Coverage }
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CoverageBinding {
    pub coverage: ObjectCoverage,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ObjectCoverage {
    #[schemars(extend("x-help-path" = "material.coverage.object_index", "x-help" = "array of object IDs selected before the four-rank cutoff; ID 0 selects background"))]
    pub object_index: std::collections::BTreeSet<u32>,
}
impl CoverageBinding {
    pub fn image_key(&self) -> String {
        let ids = self.coverage.object_index.iter().map(u32::to_string).collect::<Vec<_>>();
        format!("coverage_ids:{}", ids.join(","))
    }
}
/// A render channel read by a compositor program (`color`, `noisy_image`, `aov:<name>`, `lightgroup:<name>`, or control channel).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ChannelBinding {
    #[schemars(extend("x-source" = "vork (explicit contract/technique choice)", "x-help-path" = "material.channel.channel", "x-help" = "color|noisy_image|depth|view_normal|object_index|object_index_coverage|motion|shadow_catcher|aov:<name>|lightgroup:<name>; compositor programs"))]
    pub channel: KernelChannel,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("x-help-path" = "material.channel.resolve", "x-help" = "coverage; raster compositor scalar mask for aov:<name> integrated over camera visibility samples"))]
    pub resolve: Option<AovResolve>,
}
impl ChannelBinding {
    pub fn image_key(&self) -> String {
        match (&self.channel, self.resolve) {
            (KernelChannel::Aov(name), Some(AovResolve::Coverage)) => format!("coverage_aov:{name}"),
            _ => self.channel.token().into_owned(),
        }
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum KernelChannel {
    Color,
    NoisyImage,
    Depth,
    ViewNormal,
    ObjectIndex,
    ObjectIndexCoverage,
    Motion,
    ShadowCatcher,
    Aov(String),
    LightGroup(String),
}
impl KernelChannel {
    pub fn token(&self) -> std::borrow::Cow<'static, str> {
        match self {
            Self::Color => "color".into(),
            Self::NoisyImage => "noisy_image".into(),
            Self::Depth => "depth".into(),
            Self::ViewNormal => "view_normal".into(),
            Self::ObjectIndex => "object_index".into(),
            Self::ObjectIndexCoverage => "object_index_coverage".into(),
            Self::Motion => "motion".into(),
            Self::ShadowCatcher => "shadow_catcher".into(),
            Self::Aov(name) => format!("aov:{name}").into(),
            Self::LightGroup(name) => format!("lightgroup:{name}").into(),
        }
    }
}
impl std::str::FromStr for KernelChannel {
    type Err = String;
    fn from_str(value: &str) -> std::result::Result<Self, Self::Err> {
        if let Some(name) = value.strip_prefix("aov:") {
            if name.is_empty() || !name.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-')) {
                return Err("aov:<name> requires ASCII letters, digits, _ or -".into());
            }
            if super::constants::is_reserved_aov_name(name) {
                return Err(format!("AOV {name:?} collides with a reserved channel or EXR layer"));
            }
            return Ok(Self::Aov(name.to_owned()));
        }
        if let Some(name) = value.strip_prefix("lightgroup:") {
            if name != super::constants::LIGHTGROUP_UNGROUPED && !super::constants::is_valid_lightgroup_name(name) {
                return Err(format!("lightgroup:{name} requires name matching [A-Za-z_][A-Za-z0-9_]* or ungrouped"));
            }
            return Ok(Self::LightGroup(name.to_owned()));
        }
        Ok(match value {
            "color" => Self::Color,
            "noisy_image" => Self::NoisyImage,
            "depth" => Self::Depth,
            "view_normal" => Self::ViewNormal,
            "object_index" => Self::ObjectIndex,
            "object_index_coverage" => Self::ObjectIndexCoverage,
            "motion" => Self::Motion,
            "shadow_catcher" => Self::ShadowCatcher,
            _ => return Err(format!("unknown compositor channel {value:?}; expected color, noisy_image, depth, view_normal, object_index, object_index_coverage, motion, shadow_catcher, aov:<name> or lightgroup:<name>")),
        })
    }
}
impl Serialize for KernelChannel {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.token())
    }
}
impl<'de> Deserialize<'de> for KernelChannel {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let value = String::deserialize(deserializer)?;
        value.parse().map_err(serde::de::Error::custom)
    }
}
impl JsonSchema for KernelChannel {
    fn schema_name() -> std::borrow::Cow<'static, str> { "KernelChannel".into() }
    fn json_schema(_: &mut schemars::SchemaGenerator) -> schemars::Schema {
        schemars::json_schema!({
            "oneOf": [
                {
                    "type": "string",
                    "enum": [
                        "color", "noisy_image", "depth", "view_normal",
                        "object_index", "object_index_coverage", "motion", "shadow_catcher"
                    ]
                },
                { "type": "string", "pattern": "^aov:[A-Za-z0-9_-]+$" },
                { "type": "string", "pattern": "^lightgroup:[A-Za-z_][A-Za-z0-9_]*$" }
            ]
        })
    }
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(extend("x-help-extra" = "material.attribute: binds geometry or instance columns to numeric inputs; custom programs read_attribute(handle,ctx) gives value, dx, dy"))]
/// Install-resolved named float vertex data. Custom programs declare Attribute<float>
/// through Attribute<float4>; read_attribute returns value, dx and dy. Missing or
/// incompatible streams on any bound geometry fail install.
pub struct AttributeBinding {
    #[schemars(extend("x-source" = "vork (explicit contract/technique choice)", "x-help-path" = "material.attribute.attribute", "x-help" = "string; geometry or instance attribute name; colour values are linear Rec.709 (no sRGB decoding)"))]
    pub attribute: String,
    #[schemars(extend("x-source" = "vork (explicit contract/technique choice)", "x-help-path" = "material.attribute.channel", "x-help" = "r|g|b|a|rgb; omitted: r scalar, rgb colour, exact for vectors"))]
    pub channel: Option<Channel>,
    #[schemars(extend("x-source" = "vork (explicit contract/technique choice)", "x-help-path" = "material.attribute.factor", "x-help" = "number|vector; omitted = 1"))]
    pub factor: Option<Factor>,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
/// An image handle. Standard material inputs can multiply the sampled image by an attribute and a factor.
pub struct TextureBinding {
    #[schemars(extend("x-source" = "vork", "x-help-path" = "material.texture.image", "x-help" = "image-name|inline image; the program owns sampling and UV transforms"))]
    #[schemars(with = "NameOr<Image>")]
    pub image: String,
    /// Named geometry or instance attribute to multiply with the image.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub attribute: Option<String>,
    /// Selects the sampled image channel, including when multiplied by an attribute.
    #[schemars(extend("x-help-path" = "material.texture.channel", "x-help" = "r|g|b|a|rgb; selects the sampled image channel before multiplication by an attribute"))]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub channel: Option<Channel>,
    /// Linear multiplier, with the width of the destination input.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub factor: Option<Factor>,
}
impl Input {
    pub fn attribute_binding(&self) -> Option<std::borrow::Cow<'_, AttributeBinding>> {
        use std::borrow::Cow;
        match self {
            Self::Attribute(binding) => Some(Cow::Borrowed(binding)),
            Self::Texture(binding) => Some(Cow::Owned(AttributeBinding {
                attribute: binding.attribute.as_ref()?.clone(),
                channel: None,
                factor: binding.factor.clone(),
            })),
            _ => None,
        }
    }
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum Factor {
    Number(#[serde(deserialize_with="super::numeric")] f32),
    Vector(#[serde(deserialize_with="super::numeric")] Vec<f32>),
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Channel {
    R,
    G,
    B,
    A,
    Rgb,
}
/// One OpenPBR Surface parameter: identifier, type, default and allowed range.
#[derive(Clone, Copy, Debug)]
pub struct OpenPbrParam {
    pub name: &'static str,
    pub kind: OpenPbrKind,
    /// Empty for normals and tangents, whose default is the unperturbed frame.
    pub default: &'static [f32],
    pub meaning: &'static str,
    /// Specification unit; length uses scene metres.
    pub unit: &'static str,
    /// Specification spelling, including the unperturbed frame defaults.
    pub default_text: &'static str,
    /// Accepted as a table material input, rather than only a Closure field.
    pub supported: bool,
    /// Present in the evaluated Closure; false for std evaluation inputs.
    pub closure: bool,
    /// Accepted with a warning; retained transport ignores this input.
    pub approximated: bool,
    pub min: f32,
    pub max: f32,
    pub open_min: bool,
    pub open_max: bool,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpenPbrKind {
    Float,
    Color3,
    Bool,
    Vector3,
}
impl OpenPbrParam {
    pub fn supported() -> impl Iterator<Item = &'static Self> {
        super::constants::OPENPBR.iter().filter(|p| p.supported)
    }
    pub fn find(name: &str) -> Option<&'static Self> {
        super::constants::OPENPBR.iter().find(|p| p.name == name)
    }
    /// Whether a constant channel lies in the parameter's allowed range.
    pub fn allows(&self, x: f32) -> bool {
        x.is_finite()
            && if self.open_min {
                x > self.min
            } else {
                x >= self.min
            }
            && if self.open_max {
                x < self.max
            } else {
                x <= self.max
            }
    }
}

#[cfg(test)]
mod image_tokens {
    #[test]
    fn authored_materials_render_both_sides_by_default() {
        let material: super::Material = serde_json::from_value(serde_json::json!({})).unwrap();
        assert!(material.double_sided);
        let material: super::Material = serde_json::from_value(serde_json::json!({"double_sided":false})).unwrap();
        assert!(!material.double_sided);
    }
    use super::*;
    #[test]
    fn blender_colour_spaces_and_gltf_sampler_tokens() {
        let image = |v: serde_json::Value| serde_json::from_value::<Image>(v).unwrap();
        assert!(image(serde_json::json!({"file":"a.png"})).is_srgb());
        assert!(!image(serde_json::json!({"file":"a.exr"})).is_srgb());
        assert!(!image(serde_json::json!({"file":"a.png","color_space":"Non-Color"})).is_srgb());
        assert!(!image(serde_json::json!({"file":"a.png","color_space":"Linear Rec.709"})).is_srgb());
        // A float file uploads linear whatever it declares; the decoder converts a declared encoding itself.
        assert!(!image(serde_json::json!({"file":"a.exr","color_space":"sRGB"})).is_srgb());
        assert!(!image(serde_json::json!({"file":"a.exr","color_space":"Display P3"})).is_srgb());
        assert!(image(serde_json::json!({"file":"a.png","color_space":"Display P3"})).is_srgb());
        let s = image(serde_json::json!({"file":"a.png","wrap_s":"clamp_to_edge","wrap_t":"mirrored_repeat",
            "mag_filter":"nearest","min_filter":"nearest_mipmap_linear"})).sampler();
        assert_eq!(s.gltf_codes(), (33071, 33648, 9986, 9728));
        assert_eq!(Sampler::default().gltf_codes(), (10497, 10497, 9987, 9729));
        for bad in [serde_json::json!({"file":"a.png","color_space":"linear"}), serde_json::json!({"file":"a.png","wrap":"clamp"})] {
            assert!(serde_json::from_value::<Image>(bad).is_err());
        }
    }
}

fn material_double_sided() -> bool { true }

impl<'de> Deserialize<'de> for Material {
    fn deserialize<D: serde::Deserializer<'de>>(de: D) -> std::result::Result<Self, D::Error> {
        AuthoredMaterial::deserialize(de)?.try_into().map_err(serde::de::Error::custom)
    }
}
