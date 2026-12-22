//! Ordered fields and queue offsets shared by the path host and shaders.
use std::fmt::Write;

const PATH_COLUMNS: &[&str] = &[
    "OriginX",
    "OriginY",
    "OriginZ",
    "DirectionX",
    "DirectionY",
    "DirectionZ",
    "Maximum",
    "ThroughputR",
    "ThroughputG",
    "ThroughputB",
    "Rng",
    "RayEvent",
    "HitInstance",
    "HitObject",
    "HitPrimitive",
    "HitDistance",
    "HitU",
    "HitV",
    "RadianceR",
    "RadianceG",
    "RadianceB",
    "PreviousPdf",
    "LightGroups",
    "BounceDepths",
    "FilmFlags",
    "TransparentCount",
    "OpticalCount",
    "Interface",
    "CameraIor",
    "CameraBoundarySlots",
    "BoundarySlots",
    "CommitSlots",
    "TermR",
    "TermG",
    "TermB",
    "LastWorldX",
    "LastWorldY",
    "LastWorldZ",
    "ClosestSlots",
    "UnsortedSlots",
    "SurfaceSlots",
    "AuthoredSlots",
    "AuthoredIndex",
    "ConnectionMask",
    "ConnectionGroups",
    "WalkExitOrBlendLimit",
    "MissSlots",
    "LampLikelihood",
    "MeshLikelihood",
    "FinishSlots",
];

const PROCEDURAL_COLUMNS: &[&str] = &["SampleSeed", "PointWorldX", "PointWorldY", "PointWorldZ"];

const FLIGHT_PLANES: &[&str] = &[
    "Observer",
    "ObserverY",
    "ObserverZ",
    "NearClip",
    "FarClip",
    "Bounce",
    "PreviousDistance",
    "Escaped",
    "Pending",
    "HitPoint",
    "HitPointY",
    "HitPointZ",
    "SegmentDirection",
    "SegmentDirectionY",
    "SegmentDirectionZ",
];

const CAMERA_PLANES: &[&str] = &[
    "Wavelength",
    "Scale",
    "Observer",
    "ObserverY",
    "ObserverZ",
    "FilmU",
    "FilmV",
    "Time",
    "OpticalLength",
    "PhysicalOrigin",
    "PhysicalOriginY",
    "PhysicalOriginZ",
    "Emission",
    "EmissionG",
    "EmissionB",
    "EmissionLength",
    "EmissionBounce",
    "LightLength",
    "SampledLightLength",
    "MeshLength",
    "FieldLength",
    "SegmentProposalLength",
    "SegmentLightLength",
    "SegmentSampledLightLength",
];

const FIRST_OUTPUT: &[&str] = &[
    "FirstAccepted",
    "OutputSlots",
    "OutputDirX",
    "OutputDirY",
    "OutputDirZ",
    "OutputLobe",
    "SampleDepth",
];
const CATCHER: &[&str] = &[
    "CatcherSlots",
    "CatcherBackgroundR",
    "CatcherBackgroundG",
    "CatcherBackgroundB",
    "RawEnvironmentR",
    "RawEnvironmentG",
    "RawEnvironmentB",
    "CameraOriginX",
    "CameraOriginY",
    "CameraOriginZ",
    "CameraDirectionX",
    "CameraDirectionY",
    "CameraDirectionZ",
    "ObserverX",
    "ObserverY",
    "ObserverZ",
    "CameraMin",
    "CameraMax",
    "ForegroundCoverage",
];
const MEDIUM: &[(&str, u32)] = &[
    ("OpticalRecord", 1),
    ("SourceSlots", 1),
    ("EndpointWeight", 1),
    ("VolumeDepth", 1),
    ("FilmMeasure", 1),
    ("OpticalRecords", 6),
    ("LightPoints", width(SEGMENT_LIGHT)),
    ("ResolveSlots", 1),
    ("EnvironmentWeight", 3),
    ("ScatterSource", 1),
];

#[derive(Clone, Copy)]
enum RoundField {
    Dispatch(&'static [&'static str]),
    Counter(&'static str),
}

const ROUND_PRIMARY: &[&str] = &["CLOSEST", "SURFACE", "MISS", "FINISH"];
const ROUND_MEDIUM: &[&str] = &["MEDIUM_RESOLVE", "MEDIUM_SOURCE"];
const ROUND_COMPUTE: &[&str] = &[
    "COMPUTE_SURFACE",
    "COMPUTE_WALK_EXIT",
    "COMPUTE_OPAQUE_ENDPOINT",
    "COMPUTE_REGION_PREFIX",
    "COMPUTE_BOUNDARY",
    "COMPUTE_COMMIT",
    "COMPUTE_ATTENUATE",
    "COMPUTE_MISS",
    "COMPUTE_FINISH",
];

const ROUND_HEADER: &[RoundField] = &[
    RoundField::Dispatch(ROUND_PRIMARY),
    RoundField::Dispatch(&["CONNECTION", "REGION_PREFIX"]),
    RoundField::Counter("REGION_SCATTER_COUNT"),
    RoundField::Dispatch(&[
        "SHADOW_SHADE", "BOUNDARY", "COMMIT", "CAMERA_BOUNDARY", "ATTENUATE",
        "WALK", "WALK_EXIT", "SAMPLED_SOURCE", "LIT_RECEIVER", "OPAQUE_ENDPOINT",
        "FIBRE", "FIRST_OUTPUT", "AUTHORED_SURFACE", "WALK_EXIT_AUTHORED", "BASE_SURFACE", "GENERAL_SURFACE",
    ]),
    RoundField::Dispatch(ROUND_MEDIUM),
    RoundField::Dispatch(ROUND_COMPUTE),
];

#[derive(Clone, Copy, PartialEq, Eq)]
enum RoundKind {
    Dispatch,
    Counter,
}

impl RoundKind {
    fn words(self) -> u32 {
        match self {
            Self::Dispatch => DISPATCH_WORDS,
            Self::Counter => 1,
        }
    }
}

fn round_fields() -> impl Iterator<Item = (&'static str, u32, RoundKind)> {
    ROUND_HEADER.iter()
        .flat_map(|field| {
            let (names, kind) = match field {
                RoundField::Dispatch(names) => (*names, RoundKind::Dispatch),
                RoundField::Counter(name) => (std::slice::from_ref(name), RoundKind::Counter),
            };
            names.iter().map(move |&name| (name, kind))
        })
        .scan(0, |offset, (name, kind)| {
            let start = *offset;
            *offset += kind.words();
            Some((name, start, kind))
        })
}

fn round_offset(name: &str) -> u32 {
    round_fields().find(|&(field, ..)| field == name).unwrap().1
}

fn round_reset_slang(source: &mut String) {
    // Adjacent dispatch groups share a reset predicate. A counter starts a new
    // dispatch run, whose height and depth lanes are relative to its own start.
    let mut runs: Vec<std::ops::Range<u32>> = Vec::new();
    let mut end = 0;
    for (_, start, kind) in round_fields() {
        end = start + kind.words();
        if kind == RoundKind::Dispatch {
            if let Some(run) = runs.last_mut().filter(|run| run.end == start) {
                run.end = end;
            } else {
                runs.push(start..end);
            }
        }
    }
    // The caller bounds the reset by the selected round size, so the final
    // run also handles any enabled medium and compute dispatches.
    let mut predicates = Vec::new();
    for run in runs {
        let mut terms = Vec::new();
        if run.start != 0 {
            terms.push(format!("(w)>={}u", run.start));
        }
        if run.end != end {
            terms.push(format!("(w)<{}u", run.end));
        }
        let word = if run.start == 0 { "(w)".to_owned() } else { format!("((w)-{}u)", run.start) };
        terms.push(format!("{word}%{DISPATCH_WORDS}u!=0u"));
        predicates.push(format!("({})", terms.join(" && ")));
    }
    writeln!(source, "#define PATH_ROUND_DIMENSION(w) ({})", predicates.join(" || ")).unwrap();
}

const STAGE_MARKERS: &[(&str, u32)] = &[
    ("ADMIT_CAMERA", 1),
    ("RECORD_LIT", 8),
    ("CAMERA_BOUNDARY", 13),
    ("WALK_EXIT", 19),
    ("WALK_EXIT_PHOTON_GATHER", 21),
    ("RESUME_LIT", 30),
    ("ADMIT_CATCHER", 31),
    ("WALK_EXIT_SOURCES", 40),
    ("WALK_EXIT_OPTICS", 45),
    ("WALK_EXIT_AUTHORED", 59),
    ("REFILL_CAMERA", 61),
    ("RESET_ROUND", 62),
    ("FINALIZE_PHOTONS", 63),
];

const DISPATCH_DIMENSIONS: &[&str] = &["X", "Y", "Z"];
const DISPATCH_WORDS: u32 = DISPATCH_DIMENSIONS.len() as u32;
const REGION_TABLES: &[&str] = &["COUNTS", "SCATTER", "AUTHORED"];
const RESULT_WORDS: u32 = 3;
const FIXED_HEADER_WORDS: u32 = 48;
const CATCHER_DISPATCH: u32 = FIXED_HEADER_WORDS - DISPATCH_WORDS;
const GAUSSIAN_SOURCE_PLANES: u32 = 2;
const GUIDE_ALBEDO_PLANES: u32 = 4;
const GUIDE_NORMAL_PLANES: u32 = 3;
const BUILTIN_SURFACE_WIDTH: u32 = 128;
const _: () = assert!(BUILTIN_SURFACE_WIDTH.is_power_of_two());
const FLAT_LAMP_CAPACITY: u32 = 16;

const CAMERA_CROSSING: &[&str] = &[
    "IDENTITY", "DISTANCE", "INSTANCE", "OBJECT", "PRIMITIVE",
    "BARYCENTRIC_X", "BARYCENTRIC_Y",
];

const CONNECTION: &[(&str, u32)] = &[
    ("Origin", 3),
    ("Direction", 3),
    ("Value", 3),
    ("Distance", 1),
    ("Flags", 1),
    ("CasterGroupsOrSource", 1),
    ("Result", 1),
    ("Seed", 1),
    ("SegmentOwner", 1),
];

const BLOCKER: &[(&str, u32)] = &[
    ("Distance", 1),
    ("Instance", 1),
    ("Object", 1),
    ("Primitive", 1),
    ("Barycentrics", 2),
    ("OpacityAndMore", 1),
    ("TransparentDepth", 1),
];

const WALK: &[(&str, u32)] = &[
    ("Slot", 1),
    ("World", 3),
    ("Face", 3),
    ("Albedo", 3),
    ("Radius", 3),
    ("Anisotropy", 1),
    ("Geometric", 3),
    ("Roughness", 1),
    ("EntryRatio", 1),
];

const SAMPLED_SOURCE: &[(&str, u32)] = &[
    ("Instance", 1),
    ("Object", 1),
    ("Primitive", 1),
    ("Barycentrics", 2),
    ("Axis", 3),
    ("Connections", 3),
];

const FIBRE: &[(&str, u32)] = &[
    ("Slot", 1),
    ("AbsorptionRoughness", 4),
    ("Parameters", 4),
    ("Strand", 3),
    ("Geometric", 3),
    ("World", 3),
    ("Face", 3),
    ("Entering", 1),
    ("TangentSign", 1),
];

const FIELD_HIT: &[(&str, u32)] = &[("Local", 3), ("Normal", 3), ("ShadingNormal", 3)];

const FIELD_SOURCE: &[(&str, u32)] = &[
    ("Object", 1),
    ("Direction", 3),
    ("Point", 3),
    ("Face", 3),
    ("Emission", 3),
    ("Pdf", 1),
];

const SEGMENT_LIGHT: &[(&str, u32)] =
    &[("World", 3), ("Weight", 3), ("LogScale", 1), ("Source", 1)];

const fn width(fields: &[(&str, u32)]) -> u32 {
    let mut total = 0;
    let mut index = 0;
    while index < fields.len() {
        total += fields[index].1;
        index += 1;
    }
    total
}

fn plane_count(planes: &[&str], last: &str) -> u32 {
    (planes.iter().position(|&plane| plane == last).unwrap() + 1) as u32
}

fn constants(mut emit: impl FnMut(&str, u32)) {
    let compute_start = round_offset(ROUND_COMPUTE[0]);
    let compute_words = ROUND_COMPUTE.len() as u32 * DISPATCH_WORDS;
    for (name, offset, _) in round_fields() {
        if offset >= compute_start {
            // Compute follows either round size. Address from the end.
            emit(&format!("{name}_BACK"), compute_start + compute_words - offset);
        } else {
            emit(&format!("QUEUE_{name}"), offset);
        }
    }
    for &(name, marker) in STAGE_MARKERS {
        emit(&format!("MARKER_{name}"), marker);
    }
    emit("REGION_TABLES", REGION_TABLES.len() as u32);
    for (offset, name) in REGION_TABLES.iter().enumerate() {
        emit(&format!("REGION_{name}_TABLE"), offset as u32);
    }
    for (name, value) in [
        ("DISPATCH_WORDS", DISPATCH_WORDS),
        ("FIXED_HEADER_WORDS", FIXED_HEADER_WORDS),
        ("CATCHER_DISPATCH", CATCHER_DISPATCH),
        ("STREAM_CURSOR", 0),
        ("STREAM_LIMIT", 1),
        ("FILM_WINDOW", 2),
        ("STREAM_REFILL_DISPATCH", 4),
        ("BUILTIN_SURFACE_WIDTH", BUILTIN_SURFACE_WIDTH),
        ("FLAT_LAMP_CAPACITY", FLAT_LAMP_CAPACITY),
        ("FLAT_LAMP_SEARCH_STEP", FLAT_LAMP_CAPACITY / 2),
        ("BASE_ROUND_WORDS", round_offset(ROUND_MEDIUM[0])),
        ("MEDIUM_ROUND_WORDS", compute_start),
        ("COMPUTE_ROUND_WORDS", compute_words),
        ("FIXED_PATH_PLANES", PATH_COLUMNS.len() as u32),
        (
            "PROCEDURAL_PLANES",
            PROCEDURAL_COLUMNS.len() as u32 + GAUSSIAN_SOURCE_PLANES,
        ),
        ("GAUSSIAN_SOURCE_PLANES", GAUSSIAN_SOURCE_PLANES),
        ("RESULT_WORDS", RESULT_WORDS),
        ("RESULT_AND_CONNECTION_WORDS", RESULT_WORDS + width(CONNECTION)),
        (
            "FLIGHT_MEDIUM_EXTRA",
            plane_count(FLIGHT_PLANES, "SegmentDirectionZ")
                - plane_count(FLIGHT_PLANES, "HitPointZ"),
        ),
        ("GUIDE_COVERAGE", GUIDE_ALBEDO_PLANES - 1),
        ("GUIDE_ALBEDO_PLANES", GUIDE_ALBEDO_PLANES),
        ("GUIDE_PLANES", GUIDE_ALBEDO_PLANES + GUIDE_NORMAL_PLANES),
        ("REGION_BUCKET_MIN_SIZE", 4096),
        ("CONNECTION_WORDS", width(CONNECTION)),
        ("BLOCKER_WORDS", width(BLOCKER)),
        ("WALK_WORDS", width(WALK)),
        ("SAMPLED_SOURCE_WORDS", width(SAMPLED_SOURCE)),
        ("FIELD_HIT_WORDS", width(FIELD_HIT)),
        ("FIELD_SOURCE_WORDS", width(FIELD_SOURCE)),
        ("FIBRE_WORDS", width(FIBRE)),
        ("PANE_WORDS", 18),
        ("THIN_SHEET_WORDS", 96),
        ("FLIGHT_PLANES", plane_count(FLIGHT_PLANES, "HitPointZ")),
        (
            "MEDIUM_FLIGHT_PLANES",
            plane_count(FLIGHT_PLANES, "SegmentDirectionZ"),
        ),
        (
            "AUTHORED_CAMERA_PLANES",
            plane_count(CAMERA_PLANES, "ObserverZ"),
        ),
        (
            "SENSOR_CAMERA_PLANES",
            plane_count(CAMERA_PLANES, "SegmentSampledLightLength"),
        ),
        ("FIRST_OUTPUT_PLANES", FIRST_OUTPUT.len() as u32),
        ("CATCHER_PLANES", CATCHER.len() as u32),
        ("MEDIUM_PLANES", width(MEDIUM)),
    ] {
        emit(name, value);
    }
}

pub fn rust() -> String {
    let mut source = String::new();
    writeln!(source, "pub const CAMERA_CROSSING_WORDS: u32 = {};", CAMERA_CROSSING.len()).unwrap();
    constants(|name, value| writeln!(source, "pub const {name}: u32 = {value};").unwrap());
    uniform_flags(|name, value| writeln!(source, "pub const {name}: u32 = {value};").unwrap());
    uniform_masks(|name, value| writeln!(source, "pub const {name}: u32 = {value};").unwrap());
    camera_environment_modes(|name, value| writeln!(source, "pub const {name}: u32 = {value};").unwrap());
    source
}

fn fields(source: &mut String, name: &str, fields: &[(&str, u32)]) {
    writeln!(source, "struct {name} {{").unwrap();
    let mut offset = 0;
    for &(name, width) in fields {
        writeln!(source, "    static const uint {name} = {offset}u;").unwrap();
        if width > 1 {
            writeln!(source, "    static const uint {name}Width = {width}u;").unwrap();
        }
        offset += width;
    }
    writeln!(source, "    static const uint Count = {offset}u;\n}};").unwrap();
}

// Slang numbers are preprocessor literals so a named address produces the
// same IR as its original operand, including constant declaration order.
pub fn slang() -> String {
    let mut source = String::new();
    for (name, columns) in [
        ("PATH_FIXED_COLUMNS", PATH_COLUMNS),
        ("PATH_PROCEDURAL_COLUMNS", PROCEDURAL_COLUMNS),
        ("PATH_CAMERA_COLUMNS", CAMERA_PLANES),
        ("PATH_FLIGHT_COLUMNS", FLIGHT_PLANES),
    ] {
        writeln!(source, "#define {name} {}", columns.join(", ")).unwrap();
    }
    writeln!(
        source,
        "#define VORK_PATH_TAIL_COLUMNS {}, {}",
        FIRST_OUTPUT.join(", "),
        CATCHER.join(", ")
    )
    .unwrap();
    // The primary enum's ordinals are the first dispatches in ROUND_HEADER.
    let primary = ROUND_PRIMARY.iter()
        .map(|queue| format!("{}{}", &queue[..1], queue[1..].to_ascii_lowercase()))
        .collect::<Vec<_>>();
    writeln!(source, "#define PATH_PRIMARY_QUEUES {}", primary.join(", ")).unwrap();
    constants(|name, value| {
        let suffix = if matches!(name, "CATCHER_DISPATCH" | "FLAT_LAMP_CAPACITY") { "" } else { "u" };
        writeln!(source, "#define PATH_{name} {value}{suffix}").unwrap();
    });
    writeln!(source, "#define PATH_FLAT_LAMP_CAPACITY_UINT {FLAT_LAMP_CAPACITY}u").unwrap();
    for (offset, dimension) in DISPATCH_DIMENSIONS.iter().enumerate().skip(1) {
        writeln!(source, "#define PATH_CATCHER_DISPATCH_{dimension} {}", CATCHER_DISPATCH + offset as u32).unwrap();
    }
    round_reset_slang(&mut source);
    fields(&mut source, "MediumColumn", MEDIUM);
    for (record, fields) in [
        ("FIELD_HIT", FIELD_HIT),
        ("FIELD_SOURCE", FIELD_SOURCE),
        ("SEGMENT_LIGHT", SEGMENT_LIGHT),
        ("CONNECTION", CONNECTION),
        ("BLOCKER", BLOCKER),
        ("WALK", WALK),
        ("SAMPLED_SOURCE", SAMPLED_SOURCE),
        ("FIBRE", FIBRE),
    ] {
        let mut offset = 0;
        for &(field, width) in fields {
            let mut name = format!("PATH_{record}_");
            for (index, ch) in field.chars().enumerate() {
                if index > 0
                    && ch.is_ascii_uppercase()
                    && field.as_bytes()[index - 1].is_ascii_lowercase()
                {
                    name.push('_');
                }
                name.push(ch.to_ascii_uppercase());
            }
            if offset == 0 && record != "CONNECTION" && record != "BLOCKER" {
                writeln!(source, "#define {name}(base) base").unwrap();
            } else {
                writeln!(source, "#define {name} {offset}u").unwrap();
            }
            if field == "Connections" || field == "Barycentrics" {
                for component in 1..width {
                    writeln!(source, "#define {name}_{component} {}u", offset + component).unwrap();
                }
            }
            offset += width;
        }
    }
    source
}

// This header is used in both dielectric_scene and the path entry module.
// Keep it to address macros so importing both modules adds no shared symbols.
pub fn camera_crossing_slang() -> String {
    let mut source = format!("#define PATH_CAMERA_CROSSING_WORDS {}u\n", CAMERA_CROSSING.len());
    for (offset, name) in CAMERA_CROSSING.iter().enumerate() {
        let address = if offset == 0 { "base".to_owned() } else { format!("(base+{offset}u)") };
        writeln!(source, "#define PATH_CAMERA_CROSSING_{name}(base) {address}").unwrap();
    }
    source
}

const UNIFORM: &[(&str, &str, &str)] = &[
    ("bounces", "uint4", ""),
    ("limits", "uint4", ""),
    ("clamp", "float4", ""),
    (
        "sampling",
        "uint4",
        "Sample planes, seed, sampling flags, output flags.",
    ),
    ("adaptive", "float4", ""),
    (
        "boundaries",
        "uint4",
        "Boundary and subsurface offsets, first sample plane, solid owner count.",
    ),
    ("environment", "uint4", ""),
    ("implicit", "uint4", ""),
    ("matte", "uint4", ""),
    ("propagation", "uint4", ""),
    (
        "pool",
        "uint4",
        "Initial planes, total planes, outputs offset, round count.",
    ),
    (
        "tile",
        "uint4",
        "First column, first row, skipped row period and row stride.",
    ),
    (
        "metal_dispatch",
        "uint4",
        "Queue-count address, reset width and camera width.",
    ),
    (
        "interiors",
        "uint4",
        "Descriptors in each live path's interior row (InstalledScene::staged_interior_row).",
    ),
    (
        "queue_layout",
        "uint4",
        "Total connection terms, round RNG offset, optional camera end, first round header.",
    ),
    (
        "light_groups",
        "uint4",
        "Active light group count, film_pixels base plane, material_words table base, crypto sample base.",
    ),
    (
        "path_passes",
        "uint4",
        "Path pass flags with first world-space plane in high 16 bits, lighting_base, variance_base|(denoise_guides_base<<16), extra_guides_base|(catcher_stride<<16).",
    ),
    ("authored_flight", "uint4", ""),
    ("receiver", "uint4", "Lamp RGB rows, World tap bound, reserved medium terms and lobe batch size."),
    (
        "material_aovs",
        "uint4",
        "Y is nonzero when no material writes AOVs.",
    ),
    ("surface_tables", "uint4", "Material index and source UV directory in material_words (x), sample count plane (y) and mist start/depth (zw)."),
];

pub fn uniform_rust() -> String {
    let mut source = String::from(
        "#[repr(C, align(16))]\n#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]\nstruct PathUniform {\n",
    );
    for &(name, _, comment) in UNIFORM {
        if !comment.is_empty() {
            writeln!(source, "    // {comment}").unwrap();
        }
        if name == "metal_dispatch" {
            source.push_str("    #[cfg(target_os = \"macos\")]\n");
        }
        writeln!(source, "    {name}: [u32; 4],").unwrap();
    }
    source.push_str("}\n");
    source
}

pub fn uniform_flags_slang() -> String {
    let mut source = String::new();
    uniform_flags(|name, value| writeln!(source, "#define PATH_{name} {value}u").unwrap());
    uniform_masks(|name, value| writeln!(source, "#define PATH_{name} {value}u").unwrap());
    camera_environment_modes(|name, value| writeln!(source, "#define PATH_{name} {value}u").unwrap());
    source
}

pub fn uniform_slang() -> String {
    let mut source = String::from("struct PathSettings {\n");
    for &(name, ty, _) in UNIFORM {
        match name {
            "metal_dispatch" => {
                source.push_str("#if defined(VORK_METAL) && defined(VORK_QUEUED_PATH)\n")
            }
            _ => {}
        }
        writeln!(source, "    {ty} {name};").unwrap();
        match name {
            "metal_dispatch" => source.push_str("#endif\n"),
            _ => {}
        }
    }
    source.push_str("};\n");
    source
}

// Bit positions within PathSettings. The same numeric value in another vector
// component is a separate contract.
const UNIFORM_FLAGS: &[(&str, u32, bool)] = &[
    ("ANIMATED_SEED", 2, false),
    ("FIRST_OUTPUTS", 3, false),
    ("TRACK_OPTICS", 4, false),
    ("SHARED_EVENTS", 5, false),
    ("SHADE_BLOCKERS", 6, false),
    ("SPECULAR_AA", 7, false),
    ("CAMERA_PLANES", 8, true),
    ("PHYSICAL_HAIR", 16, true),
    ("OPEN_LIGHTING", 17, true),
    ("PANE_RECORDS", 19, false),
    ("WALK_RECORDS", 20, false),
    ("SAMPLED_SOURCES", 21, false),
    ("LAMP_REPLAY", 22, false),
    ("THIN_SHEET_RECORDS", 23, false),
    ("PHOTON_PASS", 24, false),
    ("PHOTON_CAUSTICS", 25, false),
    ("SHADOW_SKIP_SOLIDS", 26, false),
    ("CAMERA_EXTERIOR", 31, false),
    ("OUTPUT_DEPTH", 0, false),
    ("OUTPUT_IDS", 1, false),
    ("OUTPUT_NORMALS", 2, false),
    ("OUTPUT_HOLDOUT", 3, false),
    ("OUTPUT_SPECTRAL", 4, false),
    ("CATCHER_PASS", 5, false),
    ("CATCHER_FILM", 6, false),
    ("PROCEDURAL_HITS", 7, false),
    ("OUTPUT_MOTION", 8, false),
    ("CAMERA_ENVIRONMENT_SLOT", 13, true),
    ("ADAPTIVE", 0, false),
    ("RANDOM_WALK", 1, false),
    ("REFLECTING_LIT", 2, false),
    ("LIT_PHASE", 3, false),
    ("BUILTIN_GRID", 4, false),
    ("STREAM_REFILL", 5, false),
    ("DIRECT_ACCUMULATE", 6, false),
    ("DIRECT_GUIDES", 7, false),
    ("CAMERA_CONTAINMENT", 0, false),
    ("HAS_MEDIA", 1, false),
    ("LOCAL_WALK_QUERY", 2, false),
    ("BATCH_AOV_OFFSET", 31, false),
    ("VOLUME_SOURCES", 3, false),
    ("REFLECTIVE_CAUSTICS", 0, false),
    ("REFRACTIVE_CAUSTICS", 1, false),
    ("PASS_LIGHTING", 0, false),
    ("PASS_VARIANCE", 1, false),
    ("PASS_DENOISE_GUIDES", 2, false),
    ("PASS_EXTRA_GUIDES", 3, false),
    ("PASS_WORLD_NORMAL", 4, false),
    ("PASS_POSITION", 5, false),
    ("PASS_UV", 6, false),
    ("PASS_AO", 9, false),
    ("PASS_MIST", 10, false),
    ("MIST_QUADRATIC", 11, false),
    ("MIST_INVERSE_QUADRATIC", 12, false),
    ("PASS_MATERIAL_INDEX", 8, false),
    ("PASS_LOBE_COLORS", 7, false),
];

fn uniform_flags(mut emit: impl FnMut(&str, u32)) {
    for &(name, shift, named_shift) in UNIFORM_FLAGS {
        if named_shift {
            emit(&format!("{name}_SHIFT"), shift);
        }
        if name != "CAMERA_PLANES" && name != "CAMERA_ENVIRONMENT_SLOT" {
            emit(name, 1 << shift);
        }
    }
}

fn uniform_masks(mut emit: impl FnMut(&str, u32)) {
    let mask = |flag| {
        1u32 << UNIFORM_FLAGS
            .iter()
            .find(|&&(name, _, _)| name == flag)
            .unwrap()
            .1
    };
    let controls = mask("OUTPUT_DEPTH")
        | mask("OUTPUT_IDS")
        | mask("OUTPUT_NORMALS")
        | mask("OUTPUT_MOTION");
    emit("OUTPUT_CONTROLS", controls);
    emit(
        "OUTPUT_CONTROLS_AND_HOLDOUT",
        controls | mask("OUTPUT_HOLDOUT"),
    );
    emit("BATCH_AOV_ADDRESS", !mask("BATCH_AOV_OFFSET"));
}

// Camera-visible environment source in PathSettings.matte.z.
fn camera_environment_modes(mut emit: impl FnMut(&str, u32)) {
    for (name, value) in [
        ("CAMERA_ENVIRONMENT_LIGHTING", 0), // Retained lighting image.
        ("CAMERA_ENVIRONMENT_CONSTANT", 2), // One RGB in the constant buffer.
        ("CAMERA_ENVIRONMENT_SAMPLE", 4), // Camera RGB in the output texture or exposure plane.
        ("CAMERA_ENVIRONMENT_PROPAGATED", 5), // RGB evaluated at the propagation escape.
    ] {
        emit(name, value);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multiword_columns_expose_their_declared_width() {
        let mut source = String::new();
        let columns = [("Barycentrics", 2), ("Position", 3)];
        fields(&mut source, "Column", &columns);
        for (name, width) in columns {
            assert!(source.contains(&format!("uint {name}Width = {width}u;")));
        }
    }
}
