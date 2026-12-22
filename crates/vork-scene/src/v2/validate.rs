//! Structural validation shared by file loading and programmatic authoring.
use super::*;
use anyhow::{Context, Result, bail, ensure};

impl BufferType {
    pub fn width(&self) -> usize {
        match self {
            Self::Ivec2 | Self::Uvec2 | Self::Vec2 => 2,
            Self::Ivec3 | Self::Uvec3 | Self::Vec3 => 3,
            Self::Ivec4 | Self::Vec4 | Self::Uvec4 => 4,
            Self::Mat4 => 16,
            _ => 1,
        }
    }
}
impl Buffer {
    /// Validate dimensions, grid metadata and inline/file view fields before decoding.
    pub fn validate_source(&self, name: &str) -> Result<()> {
        ensure!(self.data.is_none() || self.file.is_none(), "buffer {name}: data and file are mutually exclusive");
        if let Some(dims) = self.dims {
            ensure!(dims.iter().all(|&n| n > 0), "buffer {name}: dims must be positive");
            let count = dims.into_iter().try_fold(1u32, |n, d| n.checked_mul(d)).context("dense grid dimensions overflow")?;
            ensure!(count.checked_mul(self.element_type.width() as u32).is_some(), "buffer {name}: dense grid word count overflows");
            ensure!(self.grid.is_none(), "buffer {name}: dims cannot be combined with grid");
            ensure!(self.file.is_some() || (self.offset == 0 && self.count.is_none()), "buffer {name}: offset/count require a file");
            ensure!(self.count.is_none_or(|n| n == count), "buffer {name}: count differs from dims product");
            ensure!(self.data.as_ref().is_none_or(|v| v.len() == count as usize), "buffer {name}: data length differs from dims product");
        }
        if let Some(grid) = &self.grid {
            ensure!(!grid.is_empty() && self.data.is_none() && self.offset == 0 && self.count.is_none(), "buffer {name}: grids require a name/file and no data/offset/count");
            ensure!(matches!(self.element_type, BufferType::F32 | BufferType::Vec3), "buffer {name}: grid voxel type must be f32 or vec3");
            ensure!(self.file.as_deref().is_some_and(|p| p.ends_with(".vdb") || p.ends_with(".nvdb")), "buffer {name}: grids require .vdb/.nvdb files");
        }
        if self.data.is_some() {
            ensure!(
                self.offset == 0 && self.count.is_none(),
                "buffer {name}: offset/count require a file"
            );
        }
        Ok(())
    }
}
impl Scene {
    pub fn empty_triangle_mesh(&self, g: &Geometry) -> bool {
        matches!(g.topology, Topology::Triangles) && g.attributes.contains_key("POSITION")
            && g.attributes.values().chain(g.indices.iter()).all(|id|
                self.buffers.get(id).and_then(|b| b.data.as_ref()).is_some_and(Vec::is_empty))
    }

    pub fn empty_triangle_column(&self, name: &str) -> bool {
        self.geometry.values().any(|g| self.empty_triangle_mesh(g)
            && g.attributes.values().chain(g.indices.iter()).any(|id|id == name))
    }

    pub fn validate_geometry<'a>(
        &'a self,
        name: &str,
        g: &Geometry,
        lookup: &impl Fn(&str) -> Result<&'a Buffer>,
    ) -> Result<()> {
        if g.take.is_some() || g.generation.is_some() || g.output.is_some() {
            ensure!([&g.take, &g.generation, &g.output].iter().all(|s|s.as_deref().is_some_and(|v|!v.is_empty())),
                "geometry {name}: take, output and generation are required together");
            ensure!(matches!(g.topology,Topology::Implicit|Topology::Volume|Topology::Points|Topology::Triangles), "geometry {name}: expected a grid, triangles or points for take playback");
        }
        let lookup = |buffer: &str| {
            lookup(buffer).with_context(|| {
                if self.buffers.contains_key(buffer) {
                    format!("geometry {name:?}, {}", diagnostics::buffer_reference(buffer, &self.buffers[buffer]))
                } else {
                    format!("geometry {name:?}, buffer {buffer:?}: expected a buffer definition with its data or file, found no definition")
                }
            })
        };
        if let Some(grid)=&g.tile_grid {
            ensure!(g.take.is_none(), "geometry {name}: tile_grid requires a live volume; remove tile_grid to play this take");
            ensure!(matches!(g.topology,Topology::Volume), "geometry {name}: tile_grid requires a live volume");
            ensure!(grid.dimensions.iter().all(|&n|n>0) && grid.ambient_kelvin.is_none_or(|k|k.is_finite() && k>0.),
                "geometry {name}: invalid tile grid extent or ambient temperature");
            ensure!(!g.attributes.contains_key("velocity") || grid.domain_size.is_some(),
                "geometry {name}: provide tile_grid.domain_size in metres for the velocity channel");
            ensure!(grid.domain_size.is_none_or(|size|size.into_iter().all(|extent|extent > 0. && (2./extent).is_finite() && extent.is_finite())),
                "geometry {name}: tile_grid.domain_size needs three positive finite lengths in metres");
            let keys=lookup(&grid.keys)?;
            ensure!(keys.element_type==BufferType::U32 && lookup(&grid.count)?.element_type==BufferType::U32,
                "geometry {name}: tile keys and count must be u32");
            let arena=self.simulation.iter().flat_map(|sim|&sim.repeats).filter_map(|r|r.grow.as_ref())
                .find(|a|a.count==grid.count && a.buffers.contains(&grid.keys)).context("volume tile directory requires its grow arena")?;
            for field in g.attributes.values() {
                ensure!(arena.buffers.contains(field) && lookup(field)?.len()==keys.len().and_then(|n|n.checked_mul(512)),
                    "geometry {name}: channel {field} needs 512 cells per tile in the directory's arena");
            }
        }
        ensure!(g.basis.is_none() || matches!(g.topology, Topology::Curves), "geometry {name}: basis requires curves topology");
        ensure!(g.point_shape.is_none() || matches!(g.topology, Topology::Points), "geometry {name}: point_shape requires points topology");
        if matches!(g.topology, Topology::Implicit) {
            ensure!(g.attributes.len()==1 && g.indices.is_none() && g.material_ranges.is_empty() && g.morphs.is_empty() && g.subdivision.is_none() && g.face_vertex_counts.is_none() && g.crease_edge.is_empty() && g.widths.is_none() && g.curve_vertex_counts.is_none(), "geometry {name}: implicit requires exactly one grid and no mesh modifiers");
            let b=lookup(g.attributes.values().next().unwrap())?;
            ensure!(b.element_type==BufferType::F32 && b.dims.is_some_and(|d|d.iter().all(|&v|v>=2)), "geometry {name}: implicit requires f32 dims >= 2");
            return Ok(());
        }
        if matches!(g.topology, Topology::Volume) {
            ensure!(!g.attributes.is_empty(),
                "geometry {name:?}: attributes must map at least one field name to a grid buffer");
            ensure!(g.indices.is_none() && g.material_ranges.is_empty() && g.morphs.is_empty()
                && g.face_vertex_counts.is_none() && g.crease_edge.is_empty()
                && g.subdivision.is_none()
                && g.curve_vertex_counts.is_none() && g.widths.is_none(),
                "geometry {name}: volume fields cannot have mesh/curve data or modifiers");
            for (field, buffer) in &g.attributes {
                let grid = self.buffers.get(buffer).with_context(|| {
                    format!("geometry {name:?}: attributes[{field:?}] references undefined buffer {buffer:?}")
                })?;
                ensure!(grid.is_volume_grid(),
                    "geometry {name:?}: attributes[{field:?}] requires an f32 or vec3 grid buffer (dense dims or a named VDB grid)");
            }
            return Ok(());
        }
        for buffer in g.attributes.values().chain(g.indices.iter()) {
            ensure!(lookup(buffer)?.is_row_buffer(), "geometry {name}: multidimensional grid buffers require volume topology");
        }
        if matches!(g.topology, Topology::Curves) {
            let counts = g.curve_vertex_counts.as_ref().context("curves require curve_vertex_counts")?;
            let widths = g.widths.as_ref().context("curves require widths (diameter)")?;
            ensure!(lookup(counts)?.element_type == BufferType::U32, "curve_vertex_counts require u32");
            ensure!(lookup(widths)?.element_type == BufferType::F32, "widths require f32");
            ensure!(g.indices.is_none() && g.material_ranges.is_empty() && g.morphs.is_empty(),
                "geometry {name}: curves do not support indices, material_ranges or morphs yet");
            ensure!(g.subdivision.is_none() && g.crease_edge.is_empty(), "curves do not support mesh modifiers or creases");
            ensure!(g.attributes.contains_key("POSITION"), "curves require POSITION");
            ensure!(!g.attributes.keys().any(|a| matches!(a.as_str(), "NORMAL"|"TANGENT"|"TEXCOORD_0"|"TEXCOORD_1"|"JOINTS_0"|"WEIGHTS_0")),
                "curves generate normals and UVs; authored normal/tangent/UV and skin attributes are unsupported");
        } else if matches!(g.topology, Topology::Points) {
            let widths = g.widths.as_ref().context("points require widths (diameter)")?;
            ensure!(lookup(widths)?.element_type == BufferType::F32, "point widths require f32");
            ensure!(g.curve_vertex_counts.is_none() && g.indices.is_none() && g.material_ranges.is_empty() && g.morphs.is_empty(),
                "geometry {name}: points do not support curve counts, indices, material_ranges or morphs");
            ensure!(g.subdivision.is_none() && g.crease_edge.is_empty(),
                "points do not support mesh modifiers or creases");
            ensure!(g.attributes.contains_key("POSITION"), "points require POSITION");
            let disc = g.point_shape() == PointShape::Disc;
            ensure!(!disc || g.attributes.contains_key("NORMAL"),
                "geometry {name}: point_shape disc requires attributes.NORMAL, one finite nonzero vec3 per row giving each disc's front");
            ensure!(disc || !g.attributes.contains_key("NORMAL"),
                "geometry {name}: sphere points generate their normals; attributes.NORMAL orients discs only, so set point_shape: disc or remove NORMAL");
            ensure!(!g.attributes.keys().any(|a| matches!(a.as_str(), "TANGENT"|"TEXCOORD_0"|"TEXCOORD_1"|"JOINTS_0"|"WEIGHTS_0")),
                "points generate UVs; authored tangent/UV and skin attributes are unsupported");
        } else {
            ensure!(g.curve_vertex_counts.is_none() && g.widths.is_none(),
                "curve_vertex_counts requires curves; widths requires curves or points topology");
        }
        for (attr, buffer) in &g.attributes {
            let b = lookup(buffer)?;
            if is_color_attribute(attr) {
                ensure!(matches!(b.element_type, BufferType::Vec3 | BufferType::Vec4),
                    "geometry {name}: {attr} buffer has wrong type; expected Vec3 or Vec4");
            } else if let Some((_, expected)) = STANDARD_ATTRIBUTES.iter().find(|(n, _)| n == attr) {
                ensure!(
                    b.element_type == *expected,
                    "geometry {name}: {attr} buffer has wrong type; expected {expected:?}"
                );
            }
        }
        if let Some(index) = &g.indices {
            ensure!(
                matches!(lookup(index)?.element_type, BufferType::U32),
                "indices require u32"
            );
        }
        ensure!(g.subdivision.is_none() || g.material_ranges.is_empty(), "geometry {name}: subdivision requires one material (no material_ranges)");
        if let Some(sizes) = &g.face_vertex_counts {
            ensure!(
                matches!(g.topology, Topology::Triangles),
                "geometry {name}: polygon cages require triangle topology"
            );
            ensure!(
                !sizes.is_empty() && sizes.iter().all(|n| *n >= 3),
                "geometry {name}: face_vertex_counts require at least three corners per polygon"
            );
            ensure!(
                g.material_ranges.is_empty(),
                "geometry {name}: polygon cages cannot have triangle material_ranges; subdivide with std first"
            );
            let corners: u64 = sizes.iter().map(|n| u64::from(*n)).sum();
            let count = g
                .indices
                .as_ref()
                .and_then(|i| self.buffers[i].len())
                .or_else(|| {
                    g.indices
                        .is_none()
                        .then(|| {
                            g.attributes
                                .get("POSITION")
                                .and_then(|p| self.buffers[p].len())
                        })
                        .flatten()
                });
            if let Some(count) = count {
                ensure!(
                    corners == count as u64,
                    "geometry {name}: face_vertex_counts cover {corners} of {count} corners"
                );
            }
        }
        let mut edges = std::collections::BTreeSet::new();
        let vertices = g
            .attributes
            .get("POSITION")
            .and_then(|p| self.buffers.get(p))
            .and_then(Buffer::len);
        for edge in &g.crease_edge {
            let [a, b] = edge.vertices;
            ensure!(
                edge.crease.is_finite() && edge.crease >= 0.0,
                "geometry {name}: edge crease sharpness must be finite and nonnegative"
            );
            ensure!(
                a != b && vertices.is_none_or(|n| (a as usize) < n && (b as usize) < n),
                "geometry {name}: crease endpoints require distinct in-range vertices"
            );
            ensure!(
                edges.insert((a.min(b), a.max(b))),
                "geometry {name}: duplicate crease edge"
            );
        }
        if !g.material_ranges.is_empty() {
            ensure!(
                g.material_ranges
                    .iter()
                    .all(|range| range.start % 3 == 0 && range.count % 3 == 0),
                "geometry {name}: material_ranges require index starts and counts that are multiples of 3"
            );
            // Ranges partition the index range: every triangle draws exactly once.
            let mut ranges: Vec<_> = g
                .material_ranges
                .iter()
                .map(|x| (u64::from(x.start), u64::from(x.start) + u64::from(x.count)))
                .collect();
            ranges.sort();
            let mut next = 0;
            for (start, end) in ranges {
                ensure!(
                    start == next,
                    "geometry {name}: material_ranges must partition the index range; {} at index {next}",
                    if start < next { "overlap" } else { "gap" }
                );
                next = end;
            }
            let total = match &g.indices {
                Some(index) => lookup(index)?.len(),
                None => g
                    .attributes
                    .get("POSITION")
                    .and_then(|p| self.buffers.get(p)?.len()),
            };
            if let Some(total) = total {
                ensure!(
                    next == total as u64,
                    "geometry {name}: material_ranges cover {next} of {total} indices; they must partition the index range"
                );
            }
        }
        for morph in g.morphs.values() {
            for name in std::iter::once(&morph.POSITION).chain(morph.NORMAL.iter()) {
                ensure!(
                    matches!(lookup(name)?.element_type, BufferType::Vec3),
                    "morph deltas require vec3"
                );
            }
        }
        Ok(())
    }

    /// Validate one buffer descriptor without reading its numeric data or validating the scene.
    #[doc(hidden)]
    pub fn validate_buffer_descriptor(&self, name: &str) -> Result<()> {
        let b = self.buffers.get(name).with_context(|| format!("unknown buffer {name:?}"))?;
        b.validate_file_offset().map_err(|error| {
            anyhow::anyhow!("{}: {error}", diagnostics::scene_buffer_reference(self, name))
        })?;
        b.validate_source(name)
    }

    pub(super) fn validate_resources(&self, nodes_by_name: &NodeIndex<'_>, require_selection: bool, drawing: &MediaReaders<'_>) -> Result<()> {
        let mut errors = Vec::new();
        errors.extend(self.geometry_stages.iter().enumerate().map(|(index,stage)| -> Result<()> {
            ensure!(!self.geometry_stages[..index].contains(stage),"geometry_stages[{index}] repeats {}; remove the duplicate stage",stage.name());
            Ok(())
        }).filter_map(Result::err));
        let lookup = |name: &str| -> Result<&Buffer> {
            let buffer=self.buffers.get(name).with_context(|| {
                diagnostics::unknown("buffer", name, self.buffers.keys().map(String::as_str))
            })?;
            ensure!(buffer.grid.is_none(), "grid buffer {name} cannot be used as numeric data");
            Ok(buffer)
        };
        errors.extend(self.buffers.iter().map(|(name,b)| -> Result<()> {
            self.validate_buffer_descriptor(name)?;
            if let Some(data) = &b.data {
                ensure!(!data.is_empty() || self.empty_triangle_column(name), "buffer {name}: empty data");
                fn flat<'a>(value: &'a serde_json::Value, out: &mut Vec<&'a serde_json::Value>) {
                    if let Some(a) = value.as_array() {
                        for v in a {
                            flat(v, out);
                        }
                    } else {
                        out.push(value);
                    }
                }
                let mut numbers = Vec::with_capacity(b.element_type.width());
                for value in data {
                    numbers.clear();
                    flat(value, &mut numbers);
                    ensure!(
                        numbers.len() == b.element_type.width(),
                        "buffer {name}: element width mismatch"
                    );
                    for n in &numbers {
                        let valid = match b.element_type {
                            BufferType::U32 | BufferType::Uvec2 | BufferType::Uvec3 | BufferType::Uvec4 => {
                                n.as_u64().is_some_and(|n| u32::try_from(n).is_ok())
                            }
                            BufferType::I32 | BufferType::Ivec2 | BufferType::Ivec3 | BufferType::Ivec4 => n.as_i64().is_some_and(|n| i32::try_from(n).is_ok()),
                            _ => n.as_f64().is_some_and(|n| (n as f32).is_finite()),
                        };
                        ensure!(valid, "buffer {name}: invalid scalar");
                    }
                }
            }
            Ok(())
        }).filter_map(Result::err));
        errors.extend(self.programs.iter().map(|(name,p)| -> Result<()> {
            ensure!(p.source_origin.is_none() || p.source.is_some(),"program {name}: source_origin requires inline source");
            ensure!(p.source_origin.as_ref().is_none_or(|origin|!origin.is_empty() && Path::new(origin).file_name().is_some()),"program {name}: source_origin must name a virtual source file");
            if p.is_compute() {
                let mut instances = self.materials.values().filter(|m| m.program == *name).peekable();
                ensure!(instances.peek().is_some() && instances.all(|m| m.buffer_inputs().next().is_some()),
                    "compute {name}: bind at least one buffer in material.inputs on each instance");
                ensure!(
                    p.schedule.is_some() && p.dispatch.is_some(),
                    "compute {name}: schedule and dispatch required"
                );
                ensure!(
                    p.dispatch.unwrap().threads().iter().all(|n| *n > 0),
                    "compute {name}: dispatch dimensions must be positive"
                );
            } else {
                ensure!(
                    p.dispatch.is_none() && p.stop_output.is_none(),
                    "program {name}: compute bindings/dispatch require a schedule"
                );
            }
            Ok(())
        }).filter_map(Result::err));
        let result = (|| -> Result<()> {
        for (_, material, program) in self.compute_materials() {
            let Some(alias) = &program.stop_output else { continue };
            let bound = material.buffer_inputs().find(|(binding, _)| *binding == alias)
                .and_then(|(_, name)| self.buffers.get(name).map(|buffer| (name, buffer)));
            ensure!(program.schedule == Some(ComputeSchedule::Simulation) && bound.is_some_and(|(name, buffer)|
                buffer.element_type == BufferType::U32 && buffer.len() == Some(1)
                && self.compute_binding_writable(&material.program, name)
                && program.sim_callback.is_none_or(|role| role.writes_binding(alias))),
                "program {}: stop_output {alias:?} requires a writable single-u32 simulation binding for publish_stop", material.program);
        }
        if let Some(sim) = &self.simulation {
            ensure!(sim.t0.as_f32().is_finite() && Simulation::valid_dt(&sim.dt), "simulation: finite t0 and positive finite dt required");
            ensure!(!sim.state.is_empty() && !sim.init.is_empty() && !sim.steps.is_empty(), "simulation: state, init and steps must be nonempty");
            let mut previous_end = 0;
            let mut grown_buffers = std::collections::BTreeSet::new();
            let mut growth_counts = std::collections::BTreeSet::new();
            for block in &sim.repeats {
                ensure!(previous_end <= block.start && block.start < block.end && block.end <= sim.steps.len(),
                    "simulation: repeats require ordered disjoint step ranges");
                // A repeat without a stop word is unrolled into every tick, so
                // its count stays small. With one, unused sweeps never run.
                // Solver admission checks the whole range and iteration count
                // against the rebuilt part after programs have been resolved.
                let advance = self.programs.get(&sim.steps[block.end - 1])
                    .and_then(|program| program.bundled_compute.as_deref());
                let most = match (block.until.is_some(), advance) {
                    (true, Some("sim/rigid_advance_pose" | "sim/rigid_joint_load")) => u64::MAX,
                    (true, Some("sim/soft_finish_attempt")) => 255 * u64::from(u32::MAX),
                    (true, _) => 255,
                    _ => 32,
                };
                ensure!((1..=most).contains(&block.iterations),
                    "simulation: a repeat takes 1 to 32 iterations, or up to 255 with until unless the solver supplies the bound");
                if let Some(grow) = &block.grow {
                    let count = self.buffers.get(&grow.count).context("simulation: missing growth count buffer")?;
                    ensure!(count.element_type == BufferType::U32 && count.len() == Some(1)
                        && sim.state.contains(&grow.count) && growth_counts.insert(&grow.count),
                        "simulation: grow.count must name a unique single-u32 state buffer");
                    let rows = grow.buffers.iter().filter_map(|name| self.buffers.get(name)?.len())
                        .min().filter(|n| *n > 0).context("simulation: grow requires nonempty buffers")?;
                    for name in &grow.buffers {
                        let buffer = self.buffers.get(name).context("simulation: unknown grow buffer")?;
                        ensure!(buffer.dims.is_some_and(|d| d[0] > 0 && d[0] as usize % rows == 0 && d[1..] == [1,1])
                            && sim.state.contains(name) && grown_buffers.insert(name),
                            "simulation: grow.buffers must name unique one-dimensional state buffers with whole elements per row");
                    }
                }
                previous_end = block.end;
            }
            ensure!(growth_counts.is_disjoint(&grown_buffers), "simulation: growth count buffers must have fixed storage");
            let mut controls = std::collections::BTreeSet::new();
            for block in &sim.repeats {
                if let Some(name) = &block.substeps {
                    let buffer = self.buffers.get(name).context("simulation: missing substep control")?;
                    ensure!(block.iterations == 1 && block.until.is_none() && block.grow.is_some()
                        && buffer.element_type == BufferType::U32 && buffer.len() == Some(3)
                        && sim.state.contains(name) && !grown_buffers.contains(name) && controls.insert(name),
                        "simulation: substeps requires a unique fixed three-u32 state buffer on a single growth block");
                }
                let Some(until) = &block.until else { continue; };
                let name = &until.buffer;
                let buffer = self.buffers.get(name).with_context(|| format!("simulation: repeats.until buffer {name:?} is missing"))?;
                ensure!(buffer.element_type == BufferType::U32 && buffer.len() == Some(1)
                    && sim.state.contains(name) && !grown_buffers.contains(name),
                    "simulation: repeats.until buffer {name:?} must be a fixed, single-u32 state buffer");
                let writers = self.compute_materials().filter(|(_, material, program)| {
                    sim.steps[block.start..block.end].contains(&material.program)
                        && program.stop_output.as_ref().is_some_and(|alias|
                            material.buffer_inputs().any(|(binding, bound)| binding == alias && bound == name))
                }).count();
                ensure!(writers == 1, "simulation: repeats.until buffer {name:?} requires exactly one pass with stop_output bound to it inside the repeat; found {writers}. Publish with publish_stop(uint value)");
            }
            let state: std::collections::BTreeSet<_> = sim.state.iter().collect();
            ensure!(state.len() == sim.state.len(), "simulation: duplicate state buffer");
            for buffer in &sim.state { lookup(buffer)?; }
            let passes: std::collections::BTreeSet<_> = sim.init.iter().chain(&sim.steps).collect();
            for pass in &passes {
                let p = self.programs.get(*pass).with_context(|| format!("simulation: {}", diagnostics::unknown("program", pass, self.programs.keys().map(String::as_str))))?;
                ensure!(p.schedule == Some(ComputeSchedule::Simulation), "simulation pass {pass}: schedule must be simulation");
                if let Some(role) = p.sim_callback {
                    // Materials sharing a program bind independent output generations.
                    for (name, material) in self.materials.iter().filter(|(_, m)| &m.program == *pass) {
                        let mut writes = std::collections::BTreeMap::new();
                        for (alias, buffer) in material.buffer_inputs().filter(|(alias, _)| role.writes_binding(alias)) {
                            if let Some(previous) = writes.insert(buffer, alias) {
                                bail!("simulation pass {pass}: material {name} binds callback outputs {previous} and {alias} to the same buffer {buffer}");
                            }
                        }
                        for (alias, buffer) in material.buffer_inputs().filter(|(alias, _)| !role.writes_binding(alias)) {
                            if let Some(output) = writes.get(buffer) {
                                bail!("simulation pass {pass}: callback input {alias} reads buffer {buffer} while {output} writes it");
                            }
                        }
                    }
                }
                ensure!(
                    self.materials.values().filter(|m| &m.program == *pass).all(|m| {
                        m.buffer_inputs().all(|(_, b)| {
                            state.contains(b)
                                || (!self.compute_binding_writable(pass, b)
                                    && !self.compute_writes_buffer(b, |other| other.schedule == Some(ComputeSchedule::Frame)))
                        })
                    }),
                    "simulation pass {pass}: non-state bindings are read-only and cannot be written by a frame pass"
                );
            }
            for (name, p) in &self.programs {
                if p.schedule == Some(ComputeSchedule::Simulation) {
                    ensure!(passes.contains(name), "simulation program {name} is absent from init/steps");
                } else if p.schedule == Some(ComputeSchedule::Install) {
                    ensure!(self.materials.values().filter(|m| &m.program == name).all(|m| m.buffer_inputs().all(|(_, b)| !state.contains(b))), "compute {name}: simulation state has a single writer schedule");
                }
            }
        } else {
            ensure!(self.programs.values().all(|p| p.schedule != Some(ComputeSchedule::Simulation)), "simulation programs require scene.simulation");
        }
        Ok(())
        })();
        if let Err(error) = result {errors.push(error);}
        let computed: std::collections::BTreeSet<&str> = self
            .compute_materials()
            .flat_map(|(_, m, _)| m.buffer_inputs().filter_map(move |(_, b)| self.compute_binding_writable(&m.program, b).then_some(b.as_str())))
            .collect();
        let immutable = |buffer: &str, consumer: &str| -> Result<()> {
            ensure!(lookup(buffer)?.dims.is_none(), "dense grid {buffer} cannot be used by install-time {consumer}");
            ensure!(
                !computed.contains(buffer),
                "compute-bound buffer {buffer} cannot be used by install-time {consumer}"
            );
            Ok(())
        };
        errors.extend(self.geometry.iter().map(|(name, geometry)| -> Result<()> {
            let dynamic = match geometry.topology {
                Topology::Triangles | Topology::Points | Topology::Curves => {
                    geometry.attributes.values()
                        .chain(geometry.widths.iter())
                        .chain(geometry.ids.iter())
                        .any(|b| computed.contains(b.as_str()))
                        || geometry.count.is_some()
                        || geometry.status.is_some()
                }
                Topology::Volume | Topology::Implicit => false,
            };
            if dynamic {
                ensure!(geometry.subdivision.is_none(), "geometry {name:?} field subdivision: subdivision of a compute-bound cage is unsupported. Pre-subdivide and triangulate the mesh, then make the compute program write the refined vertices.");
                ensure!(geometry.face_vertex_counts.is_none(), "geometry {name:?} field face_vertex_counts: triangulate the mesh before binding it to compute.");
                if matches!(geometry.topology, Topology::Curves) {
                    for (_, buffer) in geometry.attributes.iter().filter(|(attr, _)| attr.as_str() != "POSITION") {
                        immutable(buffer, "curve attributes")?;
                    }
                    if let Some(position) = geometry.attributes.get("POSITION") {
                        for (_, _, program) in self.compute_materials().filter(|(_, m, _)| self.compute_binding_writable(&m.program, position) && m.buffer_inputs().any(|(_, b)| b == position)) {
                            ensure!(program.schedule == Some(ComputeSchedule::Frame),
                                "curve POSITION buffer {position} requires a frame-scheduled producer");
                        }
                    }
                }
            }
            if let Some(ids) = &geometry.ids {
                ensure!(matches!(geometry.topology,Topology::Points),"geometry.ids requires points");
                let ids=lookup(ids)?;
                ensure!(ids.element_type==BufferType::U32 && ids.is_row_buffer(),"geometry.ids requires a numeric u32 buffer");
                if let Some(position)=geometry.attributes.get("POSITION") {
                    if let (Some(a),Some(b))=(ids.len(),lookup(position)?.len()) {ensure!(a==b,"point ids count must match POSITION");}
                }
            }
            if let Some(status) = &geometry.status {
                ensure!(matches!(geometry.topology, Topology::Triangles | Topology::Points | Topology::Implicit) || geometry.tile_grid.is_some(), "geometry.status requires triangles, points, implicit surfaces or a live tile grid");
                if geometry.tile_grid.is_some() {
                    ensure!(self.simulation.as_ref().is_some_and(|s|s.state.contains(&status.buffer)),
                        "sparse volume status must belong to the committed simulation state");
                }
                let buffer = lookup(&status.buffer)?;
                ensure!(buffer.element_type == BufferType::U32 && buffer.grid.is_none() && buffer.dims.is_none() && buffer.len().is_none_or(|n| n == 1), "geometry.status requires a one-element numeric u32 buffer");
                ensure!(!status.message.trim().is_empty(), "geometry.status.message must describe the failure and remedy");
            }
            if let Some(count) = &geometry.count {
                ensure!(matches!(geometry.topology, Topology::Points), "geometry.count requires points");
                let buffer = lookup(count)?;
                ensure!(buffer.element_type == BufferType::U32 && buffer.len().is_none_or(|n| n == 1), "geometry.count requires a one-element u32 buffer");
            }
            for buffer in geometry.curve_vertex_counts.iter().chain(geometry.widths.iter()) {
                if !matches!(geometry.topology, Topology::Points) { immutable(buffer, "curve tessellation")?; }
                ensure!(lookup(buffer)?.is_row_buffer(), "curve data requires one-dimensional rows");
            }
            if let Some(buffer) = &geometry.indices {
                immutable(buffer, "indices")?;
            }
            for morph in geometry.morphs.values() {
                for buffer in std::iter::once(&morph.POSITION).chain(morph.NORMAL.iter()) {
                    immutable(buffer, "morph deltas")?;
                    ensure!(lookup(buffer)?.grid.is_none(), "morph deltas cannot use grid buffers");
                }
            }
            Ok(())
        }).filter_map(Result::err));
        let mut pending: Vec<&Node> = self.nodes.iter().collect();
        while let Some(node) = pending.pop() {
            let result = (|| -> Result<()> {
            pending.extend(node.children.iter());
            if let NodeKind::Mesh {
                instances, skin, ..
            } = &node.kind
            {
                if let Some(skin) = skin {
                    immutable(&skin.inverse_bind_matrices, "inverse bind matrices")?;
                }
                if let Some(instances) = instances {
                    if let Some(buffer) = instances.attributes.get("pass_index") {
                        immutable(buffer, "instance IDs")?;
                    }
                    if let Some(buffer) = instances.attributes.get("time_offset") {
                        immutable(buffer, "instance animation offsets")?;
                    }
                }
            }
            Ok(())
            })();
            if let Err(error) = result {errors.push(error);}
        }
        errors.extend(self.animation.iter().map(|layer| -> Result<()> {
            for track in layer.tracks.iter().flatten() {
                if let Times::Buffer(buffer) = &track.times {
                    immutable(buffer, "track times")?;
                    ensure!(lookup(buffer)?.grid.is_none(), "track times cannot use grid buffers");
                }
                if let Values::Buffer(buffer) = &track.values {
                    immutable(buffer, "track values")?;
                    ensure!(lookup(buffer)?.grid.is_none(), "track values cannot use grid buffers");
                }
            }
            Ok(())
        }).filter_map(Result::err));
        errors.extend(
            self.geometry.iter()
                .filter_map(|(name, geometry)| self.validate_geometry(name, geometry, &lookup).err()),
        );
        // Camera materials must opt into a ray program before surface-input validation.
        let mut camera_nodes: Vec<_> = self.nodes.iter().collect();
        let mut camera_materials = std::collections::BTreeSet::new();
        while let Some(node) = camera_nodes.pop() {
            let result = (|| -> Result<()> {
            camera_nodes.extend(&node.children);
            if let NodeKind::Camera { material: Some(name), .. } = &node.kind {
                camera_materials.insert(name.as_str());
                if let Some(material) = self.materials.get(name) {
                    ensure!(material.implementation() != super::MaterialImplementation::OpenPbr,
                        "camera {:?}: material {name} selects std/openpbr; camera materials require a camera program. Set program:\"std/camera\" beside inputs (e.g. lens), or omit camera.material for default optics. See `vork help cameras`", node.name);
                }
            }
            Ok(())
            })();
            if let Err(error) = result {errors.push(error);}
        }
        for (name, m) in &self.materials {
            if let Some(graph) = &m.graph {
                let path = format!("materials.{name}.graph");
                if let Err(issue) = graph.validate(&path, &self.images) {
                    errors.push(anyhow::Error::msg(issue));
                }
                if camera_materials.contains(name.as_str()) {
                    errors.push(anyhow::anyhow!("{path}: a surface graph cannot shade a camera"));
                }
                if let Some(group) = &m.lightgroup
                    && let Err(issue) = validate_authored_lightgroup(group, &format!("material {name}"))
                {
                    errors.push(issue);
                }
                continue;
            }
            if !self.programs.contains_key(&m.program)
                && let Some(message) = crate::libraries::removed_module(&m.program) {
                bail!("{message}");
            }
            let result = (|| -> Result<()> {
            if let Some(module) = crate::libraries::modules().find(|module| module.name == m.program) {
                ensure!(module.material, "material {name}: {} is a library-only module, not a material program", m.program);
            }
            ensure!(m.pass_index != Some(0), "material {name}: pass_index must be in 1..65535; zero is reserved for background");
            if let Some(group) = &m.lightgroup {
                validate_authored_lightgroup(group, &format!("material {name}"))?;
            }
            ensure!(
                self.programs.contains_key(&m.program)
                    || crate::libraries::material_programs().any(|name| name == m.program),
                "{}",
                diagnostics::unknown(
                    "program",
                    &m.program,
                    self.programs.keys().map(String::as_str).chain(crate::libraries::material_programs())
                )
            );
            Ok(())
            })();
            if let Err(error) = result { errors.push(anyhow::anyhow!("{error:#}; material {name}: choose a material program (vork help programs --all)")); }
            for (key, value) in &m.inputs {
                let result = (|| -> Result<()> {
                if m.program == "std/height_fog" && !self.programs.contains_key(&m.program)
                    && let Some(message) = crate::migration::known_message(&format!("height_fog.{key}"), &[]) {
                    bail!("material {name}: {message}");
                }
                if m.program == "std/hair" {
                    ensure!(!key.starts_with("bound_color_"), "material {name}: use the color input for a hair color binding");
                    if key == "color" && let Input::Texture(_) = value {
                        validate_openpbr_value(OpenPbrParam::find("base_color").unwrap(), value)
                            .map_err(|issue| anyhow::anyhow!("material {name}: hair color: {issue}"))?;
                    }
                }
                // A rejected camera binding cannot interpret its inputs as a surface.
                if m.implementation() == super::MaterialImplementation::OpenPbr && !camera_materials.contains(name.as_str()) {
                    let p =
                        validate_openpbr_input(key).with_context(|| format!("material {name}"))?;
                    validate_openpbr_value(p, value)
                        .map_err(|issue| anyhow::anyhow!("material {name}: {issue}"))?;
                }
                match value {
                    Input::Buffer(binding) => {
                        ensure!(!key.is_empty() && key.bytes().enumerate().all(|(i, b)|
                            b.is_ascii_alphabetic() || b == b'_' || (i > 0 && b.is_ascii_digit())),
                            "material {name}: invalid buffer input identifier {key}");
                        ensure!(lookup(&binding.buffer)?.grid.is_none(),
                            "material {name}: input {key}: sparse volume grids require a grid input");
                    }
                    Input::Geometry(GeometryBinding {geometry}) => {
                        ensure!(self.programs.get(&m.program).is_some_and(|program|program.is_compute()),
                            "material {name}: input {key}: Geometry requires a compute program; bind the collider on the geometry producer");
                        let target=nodes_by_name.get(geometry.as_str()).with_context(||format!("material {name}: input {key}: {}; name a native mesh object",diagnostics::unknown("mesh node",geometry,nodes_by_name.names.keys().copied())))?;
                        ensure!(matches!(target.kind,NodeKind::Mesh {..}),"material {name}: input {key}: geometry reference {geometry:?} requires a native mesh; use a named triangle collision proxy");
                    },
                    Input::Geometries(GeometryArrayBinding {geometries}) => {
                        ensure!(!key.is_empty() && key.bytes().enumerate().all(|(i, b)|
                            b.is_ascii_alphabetic() || b == b'_' || (i > 0 && b.is_ascii_digit())),
                            "material {name}: invalid geometry array input identifier {key}");
                        ensure!(self.programs.get(&m.program).is_some_and(|program|program.is_compute()),
                            "material {name}: input {key}: Geometries requires a compute program; bind the collider on the geometry producer");
                        for geometry in geometries {
                            let target=nodes_by_name.get(geometry.as_str()).with_context(||format!("material {name}: input {key}: {}; name a native mesh object",diagnostics::unknown("mesh node",geometry,nodes_by_name.names.keys().copied())))?;
                            ensure!(matches!(target.kind,NodeKind::Mesh {..}),"material {name}: input {key}: geometry reference {geometry:?} requires a native mesh; use a named triangle collision proxy");
                        }
                    },
                    Input::Grid(GridBinding { grid }) => ensure!(
                        self.buffers.get(grid).is_some_and(|b| b.is_volume_grid()),
                        "material {name}: input {key}: {}",
                        diagnostics::unknown("grid buffer", grid,
                            self.buffers.iter().filter(|(_, b)| b.is_volume_grid()).map(|(n, _)| n.as_str()))
                    ),
                    Input::Aov(AovBinding { aov }) => ensure!(
                        self.render.aovs.iter().any(|a| &a.name == aov),
                        "material {name}: input {key}: {}",
                        diagnostics::unknown("render.aovs entry", aov, self.render.aovs.iter().map(|a| a.name.as_str()))
                    ),
                    Input::Channel(ChannelBinding { channel: KernelChannel::Aov(aov), resolve: Some(_) }) => ensure!(
                        self.render.aovs.iter().any(|a| &a.name == aov && a.kind == AovType::Value),
                        "material {name}: input {key}: coverage requires a scalar render.aovs entry named {aov}"
                    ),
                    Input::Channel(ChannelBinding { channel: KernelChannel::Aov(aov), resolve: None }) => ensure!(
                        self.render.aovs.iter().any(|a| &a.name == aov),
                        "material {name}: input {key}: {}",
                        diagnostics::unknown("render.aovs entry", aov, self.render.aovs.iter().map(|a| a.name.as_str()))
                    ),
                    Input::Channel(ChannelBinding { resolve: Some(_), channel }) => bail!(
                        "material {name}: input {key}: resolve is only supported on scalar aov:<name> channels, not {}",
                        channel.token()
                    ),
                    Input::Channel(ChannelBinding { channel: KernelChannel::LightGroup(group), .. }) => {
                        if group != constants::LIGHTGROUP_UNGROUPED {
                            let known = self.light_groups();
                            ensure!(
                                known.contains(group),
                                "material {name}: input {key}: unknown lightgroup {group:?}; known light groups: {}",
                                format_known_lightgroups(&known)
                            );
                        }
                    }
                    _ => {}
                }
                if let Input::Texture(t) = value {
                    ensure!(m.program == "std/openpbr" || (m.program == "std/hair" && key == "color")
                        || (t.attribute.is_none() && t.factor.is_none() && t.channel.is_none()),
                        "material {name}: input {key}: image products require a standard surface input");
                    ensure!(
                        self.images.contains_key(&t.image),
                        "{}",
                        diagnostics::unknown(
                            "image",
                            &t.image,
                            self.images.keys().map(String::as_str)
                        )
                    );
                }
                Ok(())
                })();
                if let Err(error) = result {
                    errors.push(error);
                }
            }
        }
        fn instance_columns(scene: &Scene, i: &super::Instances) -> Result<()> {
            let count = i.ids.iter().chain(i.attributes.values()).filter_map(|name| scene.buffers.get(name).and_then(|b| b.len())).next();
            for (attribute, b) in &i.attributes {
                let buffer = scene.buffers.get(b).with_context(|| {
                    diagnostics::unknown(
                        "instance buffer",
                        b,
                        scene.buffers.keys().map(String::as_str),
                    )
                })?;
                ensure!(buffer.grid.is_none(), "instances.attributes.{attribute}: expected a row buffer, found a volume grid");
                let expected = match attribute.as_str() {
                    "TRANSLATION" | "SCALE" => Some(BufferType::Vec3),
                    "ROTATION" => Some(BufferType::Vec4),
                    "time_offset" => Some(BufferType::F32),
                    "pass_index" => Some(BufferType::U32), _ => None,
                };
                if let Some(expected) = expected {
                    ensure!(expected == buffer.element_type, "instances.attributes.{attribute}: buffer {b} has type {:?}; expected {:?}{}", buffer.element_type, expected, if attribute == "ROTATION" { " (xyzw)" } else { "" });
                }
                if let (Some(count), Some(len)) = (count, buffer.len()) {
                    ensure!(
                        len == count,
                        "instances.attributes.{attribute}: buffer {b} has {len} elements but another instance column has {count}"
                    );
                }
            }
            Ok(())
        }

        fn rigid_subtree(scene: &Scene, node: &Node) -> Result<()> {
            ensure!(matches!(node.kind, NodeKind::Node { instances: None } | NodeKind::Asset { .. }
                | NodeKind::Mesh { skin: None, .. })
                && node.target.is_none() && node.rig.is_empty() && node.audio.is_none() && node.composition.is_none()
                && !scene.places_instances(node),
                "node {:?}: instanced subtrees require static 3D mesh, asset or transform children", node.name);
            if let NodeKind::Mesh { geometry, .. } = &node.kind {
                ensure!(!scene.geometry.get(geometry).is_some_and(|g| scene.computed_geometry(g)),
                    "node {:?}: use a fixed mesh under an instanced subtree; computed geometry needs its own node", node.name);
            }
            for child in &node.children {
                rigid_subtree(scene, child)?;
            }
            Ok(())
        }

        fn nodes(scene: &Scene, media: &MediaReaders<'_>, list: &[Node]) -> Result<()> {
            let mut errors = Vec::new();
            for n in list {
                let result = (|| -> Result<()> {
                let t = &n.transform;
                ensure!(
                    t.translation
                        .iter()
                        .chain(&t.resolved_rotation())
                        .chain(&t.scale)
                        .all(|x| x.is_finite())
                        && glam::Quat::from_array(t.resolved_rotation()).length_squared()
                            > constants::NONDEGENERATE_EPSILON,
                    "node {:?}: transform must be finite with a nonzero rotation",
                    n.name
                );
                if let Some(AimTarget::Point(point)) = &n.target {
                    ensure!(point.iter().all(|x|x.is_finite()), "node {:?}: target point must be finite",n.name);
                }
                scene.validate_node_time(n, media)?;
                match &n.kind {
                    NodeKind::Mesh {
                        geometry,
                        materials,
                        instances,
                        skin,
                        morph_weights,
                        ..
                    } => {
                        let g = scene.geometry.get(geometry).with_context(|| {
                            diagnostics::unknown(
                                "geometry",
                                geometry,
                                scene.geometry.keys().map(String::as_str),
                            )
                        })?;
                        ensure!(
                            morph_weights.keys().all(|name| g.morphs.contains_key(name)),
                            "mesh {:?}: unknown morph weight name",
                            n.name
                        );
                        if matches!(g.topology, Topology::Volume | Topology::Implicit) {
                            ensure!(skin.is_none() && morph_weights.is_empty(), "volume and implicit geometry cannot have skin or morph weights");
                        }
                        let joints = g.attributes.get("JOINTS_0");
                        let weights = g.attributes.get("WEIGHTS_0");
                        if skin.is_some() {
                            ensure!(
                                joints.is_some() && weights.is_some(),
                                "mesh {:?}: skin requires JOINTS_0 and WEIGHTS_0 attributes",
                                n.name
                            );
                        } else if !matches!(g.topology, Topology::Volume | Topology::Implicit) {
                            ensure!(
                                joints.is_none() && weights.is_none(),
                                "mesh {:?}: joints/weights require a skin",
                                n.name
                            );
                        }
                        for m in materials {
                            if let Some(material) = scene.materials.get(m) {
                                for (input, value) in &material.inputs {
                                    if let Some(binding) = value.attribute_binding() {
                                        let vertex = g.attributes.get(&binding.attribute);
                                        let instance = instances.as_ref().and_then(|i| i.attributes.get(&binding.attribute));
                                        ensure!(vertex.is_none() || instance.is_none(), "attribute {:?} exists on both geometry and instances", binding.attribute);
                                        let buffer = vertex.or(instance).with_context(|| {
                                            let mut available: Vec<_> = g.attributes.keys()
                                                .chain(instances.iter().flat_map(|i| i.attributes.keys()))
                                                .map(String::as_str)
                                                .collect();
                                            available.sort();
                                            available.dedup();
                                            format!(
                                                "mesh {:?}: material {m} input {input}: missing attribute {:?}; available: {}",
                                                n.name,
                                                binding.attribute,
                                                if available.is_empty() { "none".to_owned() } else { available.join(", ") }
                                            )
                                        })?;
                                        let source = scene.buffers.get(buffer).with_context(|| diagnostics::unknown(
                                            "attribute buffer", buffer, scene.buffers.keys().map(String::as_str)))?;
                                        ensure!(source.is_row_buffer(), "surface attribute bindings cannot read volume grids; use a medium program");
                                        let ty = source.element_type;
                                        ensure!(
                                            instance.is_some() && ty.width() <= 4 || matches!(
                                                ty,
                                                BufferType::F32
                                                    | BufferType::Vec2
                                                    | BufferType::Vec3
                                                    | BufferType::Vec4
                                            ),
                                            "attribute {} requires f32 or vec2/3/4",
                                            binding.attribute
                                        );
                                    }
                                }
                            }
                            ensure!(
                                scene.materials.contains_key(m),
                                "{}",
                                diagnostics::unknown(
                                    "material",
                                    m,
                                    scene
                                        .materials
                                        .keys()
                                        .map(String::as_str)
                                )
                            );
                        }
                        ensure!(
                            materials.is_empty() || g.material_ranges.iter()
                                .all(|r| (r.material_index as usize) < materials.len()),
                            "mesh {:?}: material_ranges material_index exceeds its {} materials", n.name, materials.len()
                        );
                        if let Some(i) = instances {
                            if i.take.is_some() || i.generation.is_some() || i.output.is_some() {
                                ensure!([&i.take, &i.generation, &i.output].iter().all(|s| s.as_deref().is_some_and(|v| !v.is_empty())),
                                    "mesh {:?}: instances.take, generation and output are required together", n.name);
                                if i.count.is_none()
                                    && i.ids.is_some()
                                    && ["TRANSLATION", "ROTATION", "POSITION"].iter().all(|key| i.attributes.contains_key(*key))
                                {
                                    ensure!(i.attributes.contains_key("turn"),
                                        "mesh {:?}: this take was published before instanced takes recorded per-tick turn; publish it again", n.name);
                                    for key in ["POSITION", "turn"] {
                                        ensure!(scene.buffers.get(&i.attributes[key]).is_some_and(|b| b.element_type == BufferType::Vec3),
                                            "mesh {:?}: rigid take instances.attributes.{key} requires a vec3 buffer", n.name);
                                    }
                                }
                            }
                            if let Some(count) = &i.count {
                                ensure!(
                                    scene
                                        .buffers
                                        .get(count)
                                        .is_some_and(|b| matches!(b.element_type, BufferType::U32)),
                                    "instance count requires a u32 buffer"
                                );
                                ensure!(
                                    i.take.is_some() || scene.compute_materials().any(|(_, m, p)| p.is_compute()
                                        && scene.compute_binding_writable(&m.program, count)
                                        && m.buffer_inputs().any(|(_, b)| b == count)),
                                    "instance count requires a compute binding"
                                );
                            }
                            ensure!(
                                !i.attributes.contains_key("id"),
                                "{}", crate::migration::message("instances.attributes.id", &[])
                            );
                            ensure!(i.ids.is_some() || !i.attributes.is_empty(), "instances.attributes must contain at least one buffer column (TRANSLATION vec3, ROTATION vec4 xyzw, SCALE vec3, or a custom attribute); columns must have equal lengths");
                            if let Some(ids) = &i.ids {
                                ensure!(scene.buffers.get(ids).is_some_and(|b| b.element_type == BufferType::U32 && b.grid.is_none()), "instances.ids requires a u32 row buffer");
                            }
                            instance_columns(scene, i)?;
                        }
                        if let Some(s) = skin {
                            ensure!(
                                scene
                                    .buffers
                                    .get(&s.inverse_bind_matrices)
                                    .is_some_and(|b| matches!(b.element_type, BufferType::Mat4)),
                                "inverse_bind_matrices requires mat4"
                            );
                        }
                    }
                    NodeKind::Node { instances: Some(i) } => {
                        ensure!(i.take.is_none() && i.output.is_none() && i.generation.is_none()
                            && i.ids.is_none() && i.count.is_none() && !i.attributes.is_empty()
                            && i.attributes.iter().all(|(key, buffer)| matches!(key.as_str(), "TRANSLATION" | "ROTATION" | "SCALE")
                                && !scene.writes_buffer(buffer)),
                            "node {:?}: subtree instances require fixed TRANSLATION, ROTATION or SCALE columns", n.name);
                        instance_columns(scene, i)?;
                        for child in &n.children {
                            rigid_subtree(scene, child)?;
                        }
                    }
                    NodeKind::Asset {
                        file, materials, nodes
                    } => {
                        ensure!(!file.is_empty(), "asset {:?}: file is empty", n.name);
                        for m in super::AssetNodeOverrides::material_names(materials, nodes) {
                            ensure!(
                                scene.materials.contains_key(m),
                                "{}",
                                diagnostics::unknown(
                                    "material",
                                    m,
                                    scene
                                        .materials
                                        .keys()
                                        .map(String::as_str)
                                )
                            );
                        }
                    }
                    NodeKind::Camera { material, .. } => {
                        if let Some(material) = material {
                            ensure!(scene.materials.contains_key(material), "camera {:?}: unknown material {material}", n.name);
                        }
                    }
                    NodeKind::Light {
                        shape,
                        falloff_smooth,
                        emitter_shape,
                        spot_size,
                        spot_blend,
                        spread,
                        color,
                        temperature,
                        energy: intensity,
                        image,
                        face_image,
                        medium,
                        shadowed_by,
                        material,
                        angle,
                        radius,
                        size: width,
                        size_y: height,
                        lightgroup,
                        ..
                    } => {
                        ensure!(falloff_smooth.is_finite() && *falloff_smooth >= 0.,
                            "light {:?}: falloff_smooth must be finite and nonnegative", n.name);
                        ensure!(*falloff_smooth == 0. || !matches!(shape, LightShape::Sun | LightShape::Environment),
                            "light {:?}: falloff_smooth applies only to local lights", n.name);
                        ensure!(emitter_shape.is_none() || matches!(shape, LightShape::Point | LightShape::Spot),
                            "light {:?}: emitter_shape applies only to point and spot lights", n.name);
                        if let Some(group) = lightgroup {
                            validate_authored_lightgroup(group, &format!("light {:?}", n.name))?;
                        }
                        ensure!(
                            color.is_none_or(|c| c.iter().all(|v| v.is_finite() && *v >= 0.))
                                && intensity.is_none_or(|v| v.is_finite() && v >= 0.),
                            "invalid light radiance"
                        );
                        ensure!(
                            temperature.is_none_or(|t| (constants::LIGHT_TEMPERATURE_MIN..=constants::LIGHT_TEMPERATURE_MAX).contains(&t)),
                            "light {:?}: temperature must be {}..{} kelvin (Blender's Light.temperature range)",
                            n.name, constants::LIGHT_TEMPERATURE_MIN, constants::LIGHT_TEMPERATURE_MAX
                        );
                        ensure!(
                            temperature.is_none() || !matches!(shape, LightShape::Environment),
                            "light {:?}: temperature applies to sun, point, spot and area lights, not environment",
                            n.name
                        );
                        ensure!(
                            angle.is_finite() && *angle >= 0.,
                            "light {:?}: angle must be finite and nonnegative",
                            n.name
                        );
                        ensure!(
                            radius.is_finite() && *radius >= 0.,
                            "light {:?}: radius must be finite and nonnegative",
                            n.name
                        );
                        ensure!(
                            width.is_finite() && *width > 0.,
                            "light {:?}: size must be finite and positive",
                            n.name
                        );
                        ensure!(
                            height.is_none_or(|h| h.is_finite() && h > 0.),
                            "light {:?}: size_y must be finite and positive",
                            n.name
                        );
                        ensure!(matches!(shape, LightShape::Spot) || (*spot_size == constants::spot_size() && *spot_blend == constants::spot_blend()),
                            "light {:?}: spot_size/spot_blend apply only to spot lights", n.name);
                        ensure!((0. ..=constants::area_spread()).contains(spread), "light {:?}: spread must be in 0..=pi radians", n.name);
                        ensure!(matches!(shape, LightShape::Rectangle | LightShape::Ellipse) || *spread == constants::area_spread(), "light {:?}: spread applies only to rectangle and ellipse lights", n.name);
                        ensure!((0. ..=1.).contains(spot_blend), "light {:?}: spot_blend must be in 0..=1", n.name);
                        ensure!(
                            *spot_size > 0. && *spot_size <= std::f32::consts::PI,
                            "light {:?}: spot_size must be a full angle greater than 0 and at most pi radians (180 degrees)",
                            n.name
                        );
                        ensure!(
                            *angle < std::f32::consts::PI,
                            "light {:?}: angle must be below pi",
                            n.name
                        );
                        ensure!(
                            matches!(shape, LightShape::Sun) || *angle == constants::sun_angle(),
                            "light {:?}: angle applies only to sun lights",
                            n.name
                        );
                        ensure!(
                            matches!(shape, LightShape::Rectangle | LightShape::Ellipse)
                                || (*width == constants::area_dimension()
                                    && height.is_none_or(|h| h == constants::area_dimension())),
                            "light {:?}: size/size_y apply only to rectangle or ellipse lights",
                            n.name
                        );
                        ensure!(
                            matches!(shape, LightShape::Point | LightShape::Spot) || *radius == 0.,
                            "light {:?}: radius applies only to point and spot lights",
                            n.name
                        );
                        if let Some(name) = face_image {
                            ensure!(matches!(shape, LightShape::Rectangle), "light {:?}: face_image applies only to rectangle lights", n.name);
                            let asset = scene.images.get(name).with_context(|| format!("light {:?}: face_image references missing image {name:?}", n.name))?;
                            ensure!(asset.file.as_deref().is_some_and(|file| !time::is_media_file(file)
                                && !std::path::Path::new(file).extension().is_some_and(|ext| ext.eq_ignore_ascii_case("ies"))),
                                "light {:?}: face_image {name:?} requires a still image file", n.name);
                        }
                        if let Some(i) = image {
                            ensure!(
                                scene.images.contains_key(i),
                                "light image reference is invalid"
                            );
                        }
                        ensure!(
                            !matches!(shape, LightShape::Environment) || shadowed_by.is_none(),
                            "light {:?}: environment lights do not take shadowed_by: sky light also arrives along bounce rays that escape the scene, and those cannot skip chosen blockers; to keep an object from shadowing the sky set visible_diffuse: false on it, or set shadowed_by on a sun or local light",
                            n.name
                        );
                        ensure!(!matches!(shape,LightShape::Environment) || image.is_none(),"environment images are ordinary program inputs");
                        if let Some(name)=image {
                            if !matches!(shape,LightShape::Environment) {
                                let asset=&scene.images[name];
                                ensure!(asset.file.as_ref().is_some_and(|file| std::path::Path::new(file).extension().is_some_and(|ext|ext.eq_ignore_ascii_case("ies"))), "local light.image requires an IES asset");
                            }
                        }
                        if let Some(p) = material {
                            ensure!(
                                matches!(shape, LightShape::Environment),
                                "light.material applies only to environment lights"
                            );
                            ensure!(
                                image.is_none(),
                                "environment image and material are mutually exclusive"
                            );
                            if let Some(mat) = scene.materials.get(p) {
                                ensure!(
                                    mat.lightgroup.is_none(),
                                    "light {:?}: material {p:?} sets lightgroup, but the light node owns lightgroup; move lightgroup to the light node",
                                    n.name
                                );
                            }
                            ensure!(
                                scene.materials.contains_key(p),
                                "unknown environment material {p}"
                            );
                        }
                        if let Some(m) = medium {
                            ensure!(
                                matches!(shape, LightShape::Environment),
                                "medium applies only to environment lights"
                            );
                            ensure!(
                                scene.materials.contains_key(m),
                                "{}",
                                diagnostics::unknown(
                                    "medium material",
                                    m,
                                    scene.materials.keys().map(String::as_str)
                                )
                            );
                        }
                    }
                    _ => {}
                }
                Ok(())
                })();
                if let Err(error) = result {errors.push(error);}
                if let Err(error) = nodes(scene, media, &n.children) {errors.push(error);}
            }
            diagnostics::joined(errors)
        }
        if let Err(error) = nodes(self, drawing, &self.nodes) {errors.push(error);}
        if let Err(error) = self.validate_targets(nodes_by_name, drawing) {errors.push(error);}
        // A canvas has no camera.
        if let Err(error) = self.validate_render_selection(&self.main_render(), nodes_by_name, require_selection && !self.is_canvas()) {errors.push(error);}
        diagnostics::joined(errors)
    }
}
impl Scene {
    /// Rule 12 at open: `active` windows are ordered, `time` constants are in range,
    /// and `loop` or a negative speed has an end to traverse (A7.4). The one
    /// source's length is known only at install; several or none are refused here.
    pub(super) fn validate_node_time(&self, node: &Node, media: &MediaReaders<'_>) -> Result<()> {
        if matches!(
            &node.kind,
            NodeKind::Mesh {
                instances: Some(_),
                ..
            }
        ) {
            ensure!(
                self.audio_sources(node).is_empty(),
                "node {:?}: instanced sound is not built yet",
                node.name
            );
        }
        if let Some(audio) = &node.audio {
            ensure!(
                audio.gain.is_finite(),
                "node {:?}: audio.gain must be finite",
                node.name
            );
            ensure!(
                audio.file.as_ref().is_none_or(|f| !f.is_empty()),
                "node {:?}: audio.file must not be empty",
                node.name
            );
        }
        if let Some((a, b)) = node.active.window() {
            let Active::Window([start, end]) = &node.active else { unreachable!() };
            ensure!(start.as_f64().is_finite() && end.as_f64().is_finite() && a < b, "node {:?}: active: [start, end) needs start < end", node.name);
        }
        if let Some(time) = &node.time {
            if let Some(line) = time.refusal() { anyhow::bail!("node {:?}: {line}", node.name); }
            if (time.looping || time.reverse()) && time.duration.is_none() {
                let sources = media.media_sources(node);
                ensure!(sources.len() + media.separate_audio_sources(node, &sources).len() == 1, "node {:?}: time: {} write time.duration", node.name,
                    if sources.is_empty() { "loop and speed < 0 need an end;" } else { "several sources have no one length;" });
            }
        }
        Ok(())
    }
    /// Unique sound files in a subtree, for the node clock's default span.
    pub fn audio_sources(&self, node: &Node) -> std::collections::BTreeSet<String> {
        fn visit(node: &Node, out: &mut std::collections::BTreeSet<String>) {
            if let Some(file) = node.audio.as_ref().and_then(|a| a.file.as_ref()) {
                out.insert(file.clone());
            }
            for child in &node.children {
                visit(child, out);
            }
        }
        let mut out = std::collections::BTreeSet::new();
        visit(node, &mut out);
        out
    }
    /// Media discovery for one immutable scene. Share it across a node walk so tracks are resolved once.
    pub fn media_readers(&self) -> MediaReaders<'_> {
        MediaReaders { scene: self, has_media: self.images.values().any(|image| image.file.as_deref().is_some_and(is_media_file)),
            sources: Default::default(), pixel_media: Default::default() }
    }
    /// One image under two clocks: a movie shown under a node clock is not also read on scene
    /// time by a compositor, the scene's or a render image's.
    pub(super) fn validate_media_clocks(&self, drawing: &MediaReaders<'_>) -> Result<()> {
        let mut readers = BTreeMap::new();
        for image in self.compositor_image_reads(self.compositor()) { readers.entry(image).or_insert_with(|| "composition.compositor".to_string()); }
        for (name, source) in &self.images {
            for image in source.render.iter().flat_map(|_| self.compositor_image_reads(source.compositor())) {
                readers.entry(image).or_insert_with(|| format!("images.{name}.composition.compositor"));
            }
        }
        fn visit(media: &MediaReaders<'_>, nodes: &[Node], clock: Option<&str>, readers: &BTreeMap<String, String>) -> Result<()> {
            for node in nodes {
                let clock = if node.has_clock() { Some(node.name.as_str()) } else { clock };
                if let Some(owner) = clock {
                    if let Some((image, reader)) = media.pixel_media(node).iter().find_map(|image| readers.get(image).map(|reader| (image, reader))) {
                        anyhow::bail!("image {image:?} is shown under node {owner:?}'s clock and read by {reader} on scene time; give the compositor its own image");
                    }
                }
                visit(media, &node.children, clock, readers)?;
            }
            Ok(())
        }
        if readers.is_empty() { return Ok(()); }
        visit(drawing, &self.nodes, None, &readers)
    }
    /// Number of available authored cameras when neither a named camera nor a replace cut selects one.
    pub(super) fn unselected_camera_count(&self, render: &Render) -> Option<usize> {
        if render.camera.is_some() || self.animation.iter().any(|layer| layer.blend == Blend::Replace
            && layer.tracks.iter().flatten().any(|track| track.path == ["render", "camera"])) { return None; }
        let mut count = 0;
        self.visit_space_nodes(|node, _| count += usize::from(matches!(node.kind, NodeKind::Camera { .. }) && !node.is_session_view()));
        Some(count)
    }
    /// Check the main view's default when a render call supplies no camera.
    #[doc(hidden)]
    pub fn validate_default_camera(&self) -> Result<()> {
        if self.is_canvas() { return Ok(()); }
        let mut has_camera_source = false;
        self.visit_space_nodes(|node, _| {
            has_camera_source |= (matches!(node.kind, NodeKind::Camera { .. }) && !node.is_session_view())
                || matches!(node.kind, NodeKind::Asset { .. });
        });
        ensure!(has_camera_source, "scene requires at least one camera");
        self.require_camera_selection(&self.render)?;
        Ok(())
    }
    fn require_camera_selection(&self, render: &Render) -> Result<()> {
        if let Some(cameras) = self.unselected_camera_count(render) && cameras > 1 {
            let mut names = Vec::new();
            self.visit_space_nodes(|node, _| {
                if matches!(node.kind, NodeKind::Camera { .. }) && !node.is_session_view() {
                    names.push(if node.name.is_empty() { "(unnamed)".to_owned() } else { format!("{:?}", node.name) });
                }
            });
            names.sort_unstable();
            anyhow::bail!("a scene with {cameras} cameras requires render.camera, --set camera=NAME, or a session render with \"set\":{{\"camera\":\"NAME\"}}; scene cameras: {}", names.join(", "));
        }
        Ok(())
    }
    pub(super) fn validate_render(&self, r: &Render, nodes: &NodeIndex<'_>) -> Result<()> {
        self.validate_render_selection(r,nodes,true)
    }
    fn validate_render_selection(&self,r:&Render,nodes:&NodeIndex<'_>,require_camera:bool)->Result<()> {
        let mut names=std::collections::BTreeSet::new();
        for aov in &r.aovs {
            ensure!(!aov.name.is_empty() && aov.name.bytes().all(|b|b.is_ascii_alphanumeric() || b==b'_' || b==b'-') && names.insert(&aov.name),"AOV name {:?} must be unique, nonempty and use only ASCII letters, digits, _ and -",aov.name);
            ensure!(!constants::is_reserved_aov_name(&aov.name),
                "AOV name {:?} is reserved: it collides with a built-in output channel or reserved EXR layer namespace ({}, noisy_image, lightgroup_*, CryptoObject*, CryptoMaterial*, CryptoAsset*); rename the AOV",
                aov.name, constants::OUTPUT_CHANNELS.join(", "));
        }
        if let Some(name) = &r.camera {
            validate_camera(name, nodes)?;
        } else if require_camera {
            self.require_camera_selection(r)?;
        }
        if let Some(root) = &r.root {
            ensure!(
                nodes.names.contains_key(root.as_str()),
                "render.root: unknown node {root}"
            );
        }
        ensure!(
            (MIN_RENDER_SAMPLES..=MAX_RENDER_SAMPLES).contains(&r.settings.samples)
                && r.resolution.iter().all(|x| *x > 0)
                && r.fps.as_f32().is_finite()
                && r.fps > crate::Time::ZERO
                && r.duration.as_f32().is_finite()
                && r.duration.as_f32() > 0.,
            "render requires positive dimensions/time and samples in {MIN_RENDER_SAMPLES}..={MAX_RENDER_SAMPLES}"
        );
        ensure!(
            r.mist.start.is_finite() && r.mist.start >= 0. && r.mist.depth.is_finite() && r.mist.depth >= 0.,
            "render.mist.start and render.mist.depth must be finite nonnegative distances in metres"
        );
        ensure!(
            (constants::CRYPTOMATTE_LEVELS_MIN..=constants::CRYPTOMATTE_LEVELS_MAX).contains(&r.cryptomatte_levels)
                && r.cryptomatte_levels % 2 == 0,
            "render.cryptomatte_levels: expected an even integer in {}..={}; got {}",
            constants::CRYPTOMATTE_LEVELS_MIN,
            constants::CRYPTOMATTE_LEVELS_MAX,
            r.cryptomatte_levels
        );
        if let Some(m) = &r.motion_blur {
            ensure!(m.shutter.is_finite() && m.shutter >= 0., "render.motion_blur.shutter must be nonnegative frames");

        }
        self.validate_picture_stages(self.view(), &r.compositor, r.resolution)?;
        if let Background::Color(c) = &r.background {
            ensure!(
                c.iter().all(|v| v.is_finite() && *v >= 0.),
                "render.background colour must be finite and nonnegative"
            );
        }
        Ok(())
    }
    pub(super) fn validate_picture_stages(&self, view: NameOr<Material>, entries: &[CompositeEntry], resolution: [u32; 2]) -> Result<()> {
        let (_, display) = self.resolve_view(view)?;
        ensure!(self.programs.contains_key(&display.program) || crate::libraries::material_programs().any(|name| name == display.program),
            "composition.view: {}", diagnostics::unknown("program", &display.program,
                self.programs.keys().map(String::as_str).chain(crate::libraries::material_programs())));
        let mut earlier = std::collections::BTreeSet::new();
        for (index, entry) in entries.iter().enumerate() {
            let name = entry.material();
            let material = self.materials.get(name).with_context(|| format!("composition.compositor[{index}]: unknown material {name}"))?;
            entry.extent(resolution)?;

            for (key, input) in &material.inputs {
                if let Input::Step(binding) = input {
                    ensure!(earlier.contains(binding.step.as_str()), "composition.compositor[{index}]: step {} must name an earlier entry", binding.step);
                }
                if let Input::Aov(binding) = input {
                    bail!(
                        "composition.compositor[{index}]: input {key}: {{\"aov\": {:?}}} was retired in compositor programs; use {{\"channel\": \"aov:{}\"}}",
                        binding.aov, binding.aov
                    );
                }
            }
            if let Some(name) = entry.name() {
                ensure!(!name.is_empty() && earlier.insert(name), "composition.compositor[{index}]: empty or duplicate step name {name}");
            }
        }
        Ok(())
    }

}
fn validate_authored_lightgroup(name: &str, site: &str) -> Result<()> {
    ensure!(
        name != constants::LIGHTGROUP_UNGROUPED,
        "{site}: lightgroup \"ungrouped\" is reserved; omit lightgroup to leave a source in lightgroup:ungrouped"
    );
    ensure!(
        constants::is_valid_lightgroup_name(name),
        "{site}: lightgroup {name:?} must match [A-Za-z_][A-Za-z0-9_]*"
    );
    Ok(())
}
pub fn format_known_lightgroups(groups: &std::collections::BTreeSet<String>) -> String {
    groups
        .iter()
        .map(String::as_str)
        .chain(std::iter::once(constants::LIGHTGROUP_UNGROUPED))
        .collect::<Vec<_>>()
        .join(", ")
}
pub(super) fn validate_camera(name: &str, nodes: &NodeIndex<'_>) -> Result<()> {
    ensure!(
        nodes
            .get(name)
            .is_some_and(|n| matches!(n.kind, NodeKind::Camera { .. }))
            || name
                .split_once('/')
                .is_some_and(|(asset, child)| !child.is_empty()
                    && nodes
                        .get(asset)
                        .is_some_and(|n| matches!(n.kind, NodeKind::Asset { .. }))),
        "{}",
        diagnostics::unknown(
            "camera node",
            name,
            nodes.nodes.iter()
                .filter(|n| !n.name.is_empty() && matches!(n.kind, NodeKind::Camera { .. }))
                .map(|n| n.name.as_str()),
        )
    );
    Ok(())
}
/// The OpenPBR parameter a std/openpbr input or track names.
pub fn validate_openpbr_input(name: &str) -> Result<&'static OpenPbrParam> {
    let p = OpenPbrParam::find(name).with_context(|| match principled_spelling(name) {
        Some(meant) => format!(
            "unknown OpenPBR parameter {name:?}; did you mean {meant:?}? (Principled and glTF names are not inputs)"
        ),
        None => diagnostics::unknown("OpenPBR parameter", name, OpenPbrParam::supported().map(|p| p.name)),
    })?;
    ensure!(p.supported, "{name} is not a std/openpbr input; a surface program sets Closure.{name}");
    Ok(p)
}
/// The OpenPBR name for a common Principled or glTF spelling (error text only, never accepted).
fn principled_spelling(name: &str) -> Option<&'static str> {
    let stem = name.strip_suffix("_factor").unwrap_or(name);
    let known = [
        ("color", "base_color"),
        ("metallic", "base_metalness"),
        ("roughness", "specular_roughness"),
        ("ior", "specular_ior"),
        ("emissive", "emission_color"),
        ("emissive_strength", "emission_luminance"),
        ("emission_strength", "emission_luminance"),
        ("opacity", "geometry_opacity"),
        ("alpha", "geometry_opacity"),
        ("transmission", "transmission_weight"),
        ("normal", "geometry_normal"),
        ("anisotropy", "specular_roughness_anisotropy"),
        ("sheen", "fuzz_weight"),
        ("clearcoat", "coat_weight"),
    ];
    known
        .iter()
        .find(|(k, _)| *k == stem)
        .map(|(_, v)| *v)
        .or_else(|| {
            let renamed = stem.replace("sheen", "fuzz").replace("clearcoat", "coat");
            OpenPbrParam::find(&renamed).map(|p| p.name)
        })
}
/// A material input failure retains its authored field path and the failed constraint.
#[derive(Debug)]
pub(super) struct InputIssue {
    path: String,
    reason: InputReason,
}
#[derive(Debug)]
enum InputReason {
    Expected(&'static str),
    Length { actual: usize, shape: &'static str },
    NonFinite(f32),
    Range { value: f32, min: f32, max: f32, open_min: bool, open_max: bool },
}
impl std::fmt::Display for InputIssue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: ", self.path)?;
        match self.reason {
            InputReason::Expected(expected) => write!(f, "expected {expected}"),
            InputReason::Length { actual, shape } => write!(f, "expected {shape} triple (3 components), got {actual}"),
            InputReason::NonFinite(value) => write!(f, "{value} must be finite"),
            InputReason::Range { value, min, max, open_min, open_max } => write!(
                f, "{value} outside {}{min},{max}{}",
                if open_min { "(" } else { "[" }, if open_max { ")" } else { "]" }),
        }
    }
}
/// Constants and both binding factors use the same shape and range checks.
pub(super) fn validate_openpbr_value(p: &OpenPbrParam, value: &Input) -> std::result::Result<(), InputIssue> {
    let issue = |path: &str, reason| InputIssue { path: path.into(), reason };
    let scalar = |path: &str, x: f32| {
        if !x.is_finite() {
            Err(issue(path, InputReason::NonFinite(x)))
        } else if !p.allows(x) {
            Err(issue(path, InputReason::Range { value: x, min: p.min, max: p.max,
                open_min: p.open_min, open_max: p.open_max }))
        } else { Ok(()) }
    };
    let numeric = |path: &str, number: Option<f32>, vector: Option<&[f32]>| {
        match p.kind {
            OpenPbrKind::Float => scalar(path, number.ok_or_else(|| issue(path, InputReason::Expected("a number")))?),
            OpenPbrKind::Color3 => {
                let v = vector.ok_or_else(|| issue(path, InputReason::Expected("an RGB triple")))?;
                if v.len() != 3 { return Err(issue(path, InputReason::Length { actual: v.len(), shape: "RGB" })); }
                for (i, &x) in v.iter().enumerate() { scalar(&format!("{path}[{i}]"), x)?; }
                Ok(())
            }
            // Normal-map factors scale XY and have no parameter range.
            OpenPbrKind::Vector3 => {
                if let Some(v) = vector {
                    if v.len() != 3 { return Err(issue(path, InputReason::Length { actual: v.len(), shape: "XYZ" })); }
                    for (i, &x) in v.iter().enumerate() {
                        if !x.is_finite() { return Err(issue(&format!("{path}[{i}]"), InputReason::NonFinite(x))); }
                    }
                    return Ok(());
                }
                let x = number.ok_or_else(|| issue(path, InputReason::Expected("a normal-map scale number or XYZ triple")))?;
                if x.is_finite() { Ok(()) } else { Err(issue(path, InputReason::NonFinite(x))) }
            }
            OpenPbrKind::Bool => Err(issue(path, InputReason::Expected("a boolean"))),
        }
    };
    let expected = match p.kind {
        OpenPbrKind::Bool => "a boolean",
        OpenPbrKind::Float => "a number, texture binding or attribute binding",
        OpenPbrKind::Color3 => "an RGB triple, texture binding or attribute binding",
        OpenPbrKind::Vector3 => "a finite tangent-space XYZ triple or a texture binding",
    };
    let factor = match value {
        Input::Bool(_) if p.kind == OpenPbrKind::Bool => return Ok(()),
        Input::Number(x) if p.kind == OpenPbrKind::Float => return numeric(p.name, Some(*x), None),
        Input::Vector(v) if p.kind == OpenPbrKind::Color3 => return numeric(p.name, None, Some(v)),
        Input::Vector(v) if p.kind == OpenPbrKind::Vector3 => return numeric(p.name, None, Some(v)),
        Input::Texture(t) if p.kind != OpenPbrKind::Bool => {
            if p.kind == OpenPbrKind::Float && matches!(t.channel, Some(Channel::Rgb)) {
                return Err(issue(&format!("{}.channel", p.name), InputReason::Expected("a scalar channel")));
            }
            if let Some(binding) = value.attribute_binding() {
                return validate_openpbr_value(p, &Input::Attribute(binding.into_owned()));
            }
            if p.kind == OpenPbrKind::Vector3 && (t.factor.is_some() || t.channel.is_some()) {
                return Err(issue(p.name, InputReason::Expected(expected)));
            }
            &t.factor
        }
        Input::Attribute(t) if matches!(p.kind, OpenPbrKind::Float | OpenPbrKind::Color3) => {
            if t.attribute.is_empty() {
                return Err(issue(&format!("{}.attribute", p.name), InputReason::Expected("a nonempty attribute name")));
            }
            if p.kind == OpenPbrKind::Float && matches!(t.channel, Some(Channel::Rgb)) {
                return Err(issue(&format!("{}.channel", p.name), InputReason::Expected("a scalar channel (r, g, b or a)")));
            }
            &t.factor
        }
        _ => return Err(issue(p.name, InputReason::Expected(expected))),
    };
    match factor {
        None => Ok(()),
        Some(Factor::Number(x)) => numeric(&format!("{}.factor", p.name), Some(*x), None),
        Some(Factor::Vector(v)) => numeric(&format!("{}.factor", p.name), None, Some(v)),
    }
}

/// A named input of one canvas drawing operation. Its table and name are
/// also the first two segments of a track on that resource.
#[derive(Clone, Copy)]
pub enum CanvasRead<'a> {
    PathPaint(&'a str),
    FootagePaint(&'a str),
    StageMaterial(&'a str),
    StageImage(&'a str),
}
impl<'a> CanvasRead<'a> {
    pub(super) fn resource(self) -> (&'static str, &'a str) {
        match self {
            Self::PathPaint(name) | Self::StageMaterial(name) => ("materials", name),
            Self::FootagePaint(name) | Self::StageImage(name) => ("images", name),
        }
    }
}

/// An operation-local media index borrowing its scene: scene edits and extracted compositions cannot
/// reuse stale track bindings. Scenes without video never resolve tracks for media discovery.
pub struct MediaReaders<'a> {
    sources: std::cell::OnceCell<canvas::DrawingSources<'a>>,
    scene: &'a Scene,
    pixel_media: std::cell::OnceCell<PixelMedia>,
    has_media: bool,
}
#[derive(Default)]
struct PixelMedia {
    direct: std::collections::HashMap<*const Node, Vec<String>>,
    spans: std::collections::HashMap<*const Node, std::collections::BTreeSet<String>>,
}

impl<'a> MediaReaders<'a> {
    pub(super) fn structure(&self) -> &canvas::DrawingSources<'a> {
        self.sources.get_or_init(|| canvas::DrawingSources::new(self.scene))
    }

    /// One structural walk for canvas installation and for tracks following a
    /// drawing across a world boundary. Include alternative paints selected by
    /// keys even when they are absent at the sampled instant.
    pub fn drawing_reads(&self, node: &Node, mut visit: impl FnMut(CanvasRead<'_>)) {
        let media = if matches!(node.kind, NodeKind::Path { .. } | NodeKind::Text { .. }) {
            let reads = self.scene.paint_reads();
            let row = reads.stored_row(node);
            for read in reads.for_row(row) {
                if let PaintInput::Material(name) = &read.input { visit(CanvasRead::PathPaint(name)); }
            }
            self.paint_media(row, true)
        } else {
            self.world_node_media(node)
        };
        for name in media { visit(CanvasRead::FootagePaint(&name)); }
        if let Some(scope) = &node.composition {
            for step in &scope.compositor { visit(CanvasRead::StageMaterial(step.material())); }
            for name in self.scene.compositor_image_reads(&scope.compositor) { visit(CanvasRead::StageImage(&name)); }
            if let Some(NameOr::Name(view)) = &scope.view { visit(CanvasRead::StageMaterial(view)); }
        }
    }
    pub(super) fn visit_pixels(&self, node: &Node, visit: impl FnMut(&Node) -> bool) {
        self.structure().visit_pixels(node, visit);
    }

    /// Explicit sounds whose files do not already supply a picture span.
    pub fn separate_audio_sources(&self, node: &Node, images: &std::collections::BTreeSet<String>) -> std::collections::BTreeSet<String> {
        let mut files = self.scene.audio_sources(node);
        for name in images {
            if let Some(file) = &self.scene.images[name].file { files.remove(file); }
        }
        files
    }
    /// Movie and frame-sequence images sampled by materials or paints of `node` and its subtree.
    pub fn media_sources(&self, node: &Node) -> std::collections::BTreeSet<String> {
        if !self.has_media { return Default::default(); }
        self.pixel_index().spans.get(&std::ptr::from_ref(node)).cloned().unwrap_or_default()
    }
    /// Footage whose clock this stored node owns through a possible pixel occurrence.
    pub fn pixel_media(&self, node: &Node) -> &[String] {
        if !self.has_media { return &[]; }
        self.pixel_index().direct.get(&std::ptr::from_ref(node)).map_or(&[], Vec::as_slice)
    }

    fn pixel_index(&self) -> &PixelMedia {
        self.pixel_media.get_or_init(|| {
            let mut index = PixelMedia::default();
            let parents = self.structure().pixel_parents(&self.scene.nodes, |node| {
                let images = self.sampled_media(node);
                if !images.is_empty() { index.direct.insert(std::ptr::from_ref(node), images); }
            });
            // Carry each observed read back along the drawing edges that led to
            // it. Keyed alternatives can form cycles in their structural union.
            let mut pending: Vec<_> = index.direct.iter().flat_map(|(&node, names)|
                names.iter().map(move |name| (node, name))).collect();
            while let Some((node, name)) = pending.pop() {
                if index.spans.entry(node).or_default().insert(name.clone()) {
                    pending.extend(parents[&node].iter().map(|&reader| (reader, name)));
                }
            }
            index
        })
    }
    /// Media read by this drawing operation, including its compositor.
    fn sampled_media(&self, node: &Node) -> Vec<String> {
        let mut media = Vec::new();
        if self.has_media {
            self.drawing_reads(node, |read| {
                if let CanvasRead::FootagePaint(name) | CanvasRead::StageImage(name) = read
                    && self.scene.images.get(name).and_then(|image| image.file.as_deref()).is_some_and(is_media_file)
                    && !media.iter().any(|n| n == name) {
                    media.push(name.to_owned());
                }
            });
        }
        media
    }
    /// Movies and sequences shown by a node. For an evaluated copy, pass its original
    /// preorder row for authored/keyed paints and the evaluated node for world materials.
    pub fn node_media_at(&self, row: usize, node: &Node) -> Vec<String> {
        if matches!(node.kind, NodeKind::Path { .. } | NodeKind::Text { .. }) {
            self.paint_media(row, true)
        } else {
            self.world_node_media(node)
        }
    }

    /// Direct image paints on this preorder row require a native image-paint binding.
    pub fn direct_paint_media(&self, row: usize) -> Vec<String> {
        self.paint_media(row, false)
    }

    fn paint_media(&self, row: usize, include_materials: bool) -> Vec<String> {
        if !self.has_media { return Vec::new(); }
        self.media_images(self.scene.paint_reads().for_row(row).filter_map(|read| match &read.input {
            PaintInput::Image(image) => Some(image),
            PaintInput::MaterialImage { image, .. } if include_materials => Some(image),
            _ => None,
        }))
    }

    fn world_node_media(&self, node: &Node) -> Vec<String> {
        if !self.has_media { return Vec::new(); }
        let materials: Vec<&String> = match &node.kind {
            NodeKind::Mesh { materials, .. } => materials.iter().collect(),
            NodeKind::Asset { materials, nodes, .. } => super::AssetNodeOverrides::material_names(materials, nodes).collect(),
            NodeKind::Camera { material, .. } => material.iter().collect(),
            NodeKind::Light { material, medium, .. } => material.iter().chain(medium).collect(),
            _ => Vec::new(),
        };
        self.media_images(materials.into_iter().filter_map(|name| self.scene.materials.get(name))
            .flat_map(|material| material.inputs.values()).filter_map(|input| match input {
                Input::Texture(binding) => Some(&binding.image),
                _ => None,
            }))
    }

    fn media_images<'b>(&self, names: impl Iterator<Item = &'b String>) -> Vec<String> {
        let mut out = Vec::new();
        for name in names {
            if self.scene.images.get(name).and_then(|image| image.file.as_deref()).is_some_and(is_media_file) && !out.contains(name) {
                out.push(name.clone());
            }
        }
        out
    }
}

#[cfg(test)]
mod hemisphere_tests {
    use super::*;

    #[test]
    fn approximated_openpbr_inputs_keep_shape_range_and_finite_validation() {
        for name in ["base_diffuse_roughness", "transmission_scatter", "transmission_scatter_anisotropy"] {
            let p = validate_openpbr_input(name).unwrap();
            assert!(!p.closure, "approximation must not change the shaded Closure");
            let input = |x| if p.kind == OpenPbrKind::Color3 {
                Input::Vector(vec![x; 3])
            } else { Input::Number(x) };
            for x in [0., p.min, p.max] {
                validate_openpbr_value(p, &input(x)).unwrap();
            }
            for x in [p.min - 0.1, p.max + 0.1, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let error = validate_openpbr_value(p, &input(x)).unwrap_err().to_string();
                assert!(error.contains(name), "{error}");
                assert!(error.contains(if x.is_finite() { "outside" } else { "finite" }), "{error}");
            }
            let wrong = if p.kind == OpenPbrKind::Color3 { Input::Number(0.) } else { Input::Vector(vec![0.; 3]) };
            assert!(validate_openpbr_value(p, &wrong).is_err());
        }
    }

    #[test]
    fn supported_openpbr_descriptors_accept_documented_bindings() {
        for p in OpenPbrParam::supported() {
            assert_eq!(validate_openpbr_input(p.name).unwrap().name, p.name);
            let value = match p.kind {
                OpenPbrKind::Bool => serde_json::json!(p.default[0] != 0.),
                OpenPbrKind::Float => serde_json::json!(p.default[0]),
                OpenPbrKind::Color3 => serde_json::json!(p.default),
                OpenPbrKind::Vector3 => serde_json::json!({"image":"normal"}),
            };
            let input: Input = crate::v2::from_test_value(value).unwrap();
            assert!(validate_openpbr_value(p, &input).is_ok(), "{}", p.name);
            if p.kind == OpenPbrKind::Vector3 {
                assert!(validate_openpbr_value(p, &Input::Vector(vec![0., 0., 1.])).is_ok());
            }
        }
    }

    #[test]
    fn numeric_normal_inputs_retain_structured_failures() {
        let p = OpenPbrParam::find("geometry_normal").unwrap();
        for (input, path, finite) in [
            (Input::Vector(vec![0., f32::INFINITY, 1.]), "geometry_normal[1]", true),
            (Input::Vector(vec![0., 1.]), "geometry_normal", false),
        ] {
            let issue = validate_openpbr_value(p, &input).unwrap_err();
            assert_eq!(issue.path, path);
            if finite { assert!(matches!(issue.reason, InputReason::NonFinite(_))); }
            else { assert!(matches!(issue.reason, InputReason::Length { actual: 2, shape: "XYZ" })); }
        }

    }

    #[test]
    fn material_input_errors_identify_binding_factor_and_component() {
        let validate = |value| {
            let scene: Scene = crate::v2::from_test_value(serde_json::json!({
                "version":2,"nodes":[{"type":"camera"}],
                "materials":{"m":{"program":"std/openpbr","inputs":{"subsurface_color":value}}}
            })).unwrap();
            scene.validate()
        };
        for (factor, expected) in [
            (serde_json::json!([1.6,1.6,1.2]), "subsurface_color.factor[0]: 1.6 outside [0,1]"),
            (serde_json::json!([0.6,0.6]), "subsurface_color.factor: expected RGB triple (3 components), got 2"),
            (serde_json::json!(0.6), "subsurface_color.factor: expected an RGB triple"),
        ] {
            let value = serde_json::json!({"attribute":"COLOR_0","factor":factor});
            let error = validate(value).unwrap_err().to_string();
            assert_eq!(error, format!("material m: {expected}"));
        }
        validate(serde_json::json!({"attribute":"COLOR_0","factor":[0.6,0.6,0.2]})).unwrap();
        assert_eq!(validate(serde_json::json!([0.6,1.6,0.2])).unwrap_err().to_string(),
            "material m: subsurface_color[1]: 1.6 outside [0,1]");
    }

    #[test]
    fn material_binding_validation_preserves_descriptor_contracts() {
        for p in OpenPbrParam::supported() {
            for binding in ["image", "attribute"] {
                let factor = match p.kind {
                    OpenPbrKind::Float => serde_json::json!(p.default[0]),
                    OpenPbrKind::Color3 => serde_json::json!(p.default),
                    OpenPbrKind::Vector3 => serde_json::json!(-2.),
                    OpenPbrKind::Bool => serde_json::json!(1.),
                };
                for with_factor in [false, true] {
                    let mut value = serde_json::json!({binding:"source"});
                    if with_factor && (binding=="attribute" || p.kind != OpenPbrKind::Vector3) { value["factor"] = factor.clone(); }
                    let input = crate::v2::from_test_value(value).unwrap();
                    let accepted = p.kind != OpenPbrKind::Bool
                        && !(binding == "attribute" && p.kind == OpenPbrKind::Vector3);
                    assert_eq!(validate_openpbr_value(p, &input).is_ok(), accepted,
                        "{} {binding} factor={with_factor}", p.name);
                }
            }
        }
        let p = OpenPbrParam::find("base_weight").unwrap();
        for (value, path) in [
            (serde_json::json!({"attribute":""}), "base_weight.attribute"),
            (serde_json::json!({"attribute":"COLOR_0","channel":"rgb"}), "base_weight.channel"),
            (serde_json::json!({"attribute":"COLOR_0","factor":2.}), "base_weight.factor"),
        ] {
            let input = crate::v2::from_test_value(value).unwrap();
            assert_eq!(validate_openpbr_value(p, &input).unwrap_err().path, path);
        }
        for p in OpenPbrParam::supported().filter(|p| p.kind == OpenPbrKind::Float) {
            for value in [p.min, p.max, f32::NAN, f32::INFINITY] {
                let result = validate_openpbr_value(p, &Input::Number(value));
                assert_eq!(result.is_ok(), p.allows(value), "{}: {value}", p.name);
                if !value.is_finite() {
                    assert!(matches!(result.unwrap_err().reason, InputReason::NonFinite(_)));
                }
            }
        }
    }

    #[test]
    fn openpbr_constants_obey_parameter_ranges() {
        for inputs in [serde_json::json!({"transmission_weight": 7.}),
            serde_json::json!({"transmission_weight": 1e39}),
            serde_json::json!({"base_color": [5., -1., 1e39]})] {
            let scene: Scene = crate::v2::from_test_value(serde_json::json!({
                "version":2,"nodes":[{"type":"camera"}],"materials":{"m":{"program":"std/openpbr","inputs":inputs}}
            })).unwrap();
            assert!(scene.validate().is_err(), "{inputs}");
        }
    }

    #[test]
    fn object_focus_overrides_unused_manual_distance() {
        let scene: Scene = crate::v2::from_test_value(serde_json::json!({
            "version":2,"nodes":[{"type":"camera","focus_object":"subject","material":{"program":"std/camera","inputs":{"lens":50.,"focus_distance":0.01,"use_dof":true}}},
                {"type":"node","name":"subject","translation":[0.,0.,-2.]}]
        })).unwrap();
        scene.validate().unwrap();
    }

    #[test]
    fn zero_scale_is_valid_but_nonfinite_trs_and_zero_rotation_are_not() {
        let mut scene: Scene = crate::v2::from_test_value(serde_json::json!({
            "version":2,"nodes":[{"type":"node","scale":[0,1,1]},{"type":"camera"}]})).unwrap();
        scene.validate().unwrap();
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            scene.nodes[0].transform.scale = [value, 1., 1.];
            assert!(scene.validate().is_err());
            scene.nodes[0].transform.scale = [0., 1., 1.];
            scene.nodes[0].transform.translation = [value, 0., 0.];
            assert!(scene.validate().is_err());
            scene.nodes[0].transform.translation = [0.; 3];
        }
        // Rotations are normalized; rounded quaternions such as 0.707 stay valid, zero length does not.
        scene.nodes[0].transform.rotation = Some([0.,0.707,0.,0.707]);
        scene.validate().unwrap();
        scene.nodes[0].transform.rotation = Some([0.,0.,0.,0.]);
        assert!(scene.validate().is_err());
    }

    #[test]
    fn node_transforms_are_flat_and_rotation_has_two_forms() {
        // The glTF fields sit directly on the node; there is no transform wrapper.
        assert!(crate::v2::from_test_value::<Scene>(serde_json::json!({
            "version":2,"nodes":[{"type":"node","transform":{"translation":[0,0,1]}}]})).is_err());
        let parse = |rotation: serde_json::Value| crate::v2::from_test_value::<Scene>(serde_json::json!({
            "version":2,"nodes":[{"type":"node","rotation":rotation}]}));
        let euler = parse(serde_json::json!({"euler":[0.3,-0.4,1.2]})).unwrap().nodes[0].transform.resolved_rotation();
        let expected = (glam::Quat::from_rotation_z(1.2) * glam::Quat::from_rotation_y(-0.4) * glam::Quat::from_rotation_x(0.3)).to_array();
        assert!(euler.iter().zip(expected).all(|(a, b)| (a - b).abs() < 1e-6), "{euler:?}");
        let blender = parse(serde_json::json!({"euler":[std::f32::consts::FRAC_PI_2,0,0]})).unwrap().nodes[0].transform.matrix();
        assert!((blender.transform_vector3(glam::Vec3::Y) - glam::Vec3::Z).length() < 1e-6, "X is applied about the parent's X");
        for bad in [serde_json::json!([0,0,0]), serde_json::json!({"euler":[0,0]}), serde_json::json!({"euler":[0,0,0],"order":"ZYX"})] {
            let error = parse(bad).unwrap_err().to_string();
            assert!(error.contains("euler"), "{error}");
        }
    }

    #[test]
    fn geometry_status_requires_scalar_u32_and_named_failure() {
        let value=serde_json::json!({"version":2,"nodes":[{"type":"camera"}],
            "geometry":{"g":{"attributes":{"POSITION":{"type":"vec3","data":[[0,0,0],[1,0,0],[0,1,0]]}},
                "status":{"buffer":{"type":"u32","data":[0]},"message":"solver exhausted capacity; reduce contact distance"}}}});
        Scene::from_json(value.to_string().as_bytes()).unwrap().validate().unwrap();
        for (buffer,message) in [
            (serde_json::json!({"type":"f32","data":[0]}),"failure"),
            (serde_json::json!({"type":"u32","data":[0,0]}),"failure"),
            (serde_json::json!({"type":"u32","data":[0]})," "),
        ] {
            let mut invalid=value.clone();
            invalid["geometry"]["g"]["status"]=serde_json::json!({"buffer":buffer,"message":message});
            assert!(Scene::from_json(invalid.to_string().as_bytes()).and_then(|s|s.validate()).is_err());
        }
    }

    #[test]
    fn display_is_a_material_and_legacy_tracks_are_rejected() {
        let input = serde_json::json!({"version":2,"nodes":[{"type":"camera"}],
            "materials":{"grade":{"program":"std/agx","inputs":{"exposure":0}}},
            "composition":{"space":"3d","view":"grade"},
            "animation":[{"tracks":[{"path":["materials","grade","inputs","exposure"],"keys":[[0,0],[1,2]]}]}]});
        let scene: Scene = crate::v2::from_test_value(input.clone()).unwrap();
        scene.validate().unwrap();
        for property in ["view_transform", "exposure", "gamma", "dither_intensity"] {
            let mut invalid = input.clone();
            invalid["animation"][0]["tracks"][0]["path"] = serde_json::json!(["render",property]);
            let invalid: Scene = crate::v2::from_test_value(invalid).unwrap();
            assert!(invalid.validate().is_err());
        }
    }

    #[test]
    fn target_points_are_fixed_world_vec3_values() {
        let mut input: Scene=crate::v2::from_test_value(serde_json::json!({"version":2,
            "nodes":[{"type":"camera","target":[0,0,0],"translation":[0,0,5]}]})).unwrap();
        input.validate().unwrap();
        let copy:Scene=crate::v2::from_test_value(serde_json::to_value(&input).unwrap()).unwrap();
        copy.validate().unwrap();
        input.nodes[0].target=Some(AimTarget::Point([f32::NAN,0.,0.]));
        assert!(input.validate().unwrap_err().to_string().contains("target point must be finite"));
    }
    #[test]
    fn removed_library_programs_refuse_with_replacement() {
        for (name, replacement) in [("post/white_balance", "std.white_balance"), ("post.white_balance", "std.white_balance"),
            ("std/particles", "fluid.particles"), ("std.particles", "fluid.particles")] {
            let scene:Scene=crate::v2::from_test_value(serde_json::json!({"version":2,
                "nodes":[{"type":"camera"}],"materials":{"unused":{"program":name}}})).unwrap();
            let error = scene.validate().unwrap_err().to_string();
            assert_eq!(error.lines().count(), 1, "{error}");
            assert!(error.contains(replacement) && error.contains("vork help upgrade"), "{error}");
        }
    }

    #[test]
    fn library_modules_are_not_material_programs() {
        for module in crate::libraries::modules().filter(|module| !module.material) {
            let input: Scene = crate::v2::from_test_value(serde_json::json!({"version":2,
                "nodes":[{"type":"camera"}],"materials":{"test":{"program":module.name}}})).unwrap();
            let error = input.validate().unwrap_err().to_string();
            assert!(error.contains("library-only module"), "{}: {error}", module.name);
        }
    }

    #[test]
    fn independent_buffer_and_material_errors_are_reported_together() {
        let scene: Scene = crate::v2::from_test_value(serde_json::json!({"version":2,
            "nodes":[{"type":"camera"}],
            "buffers":{"empty":{"type":"f32","data":[]},"unaligned":{"type":"f32","data":[1],"offset":2}},
            "materials":{"first":{"program":"unknown-first"},"second":{"program":"std/color"},
                "paint":{"graph":{"surface":{"op":"open_pbr_surface","base_color":1}}}}})).unwrap();
        let error = scene.validate().unwrap_err().to_string();
        for name in [
            "buffer empty",
            r#"buffer "unaligned": expected a byte offset divisible by 4, found 2"#,
            "unknown-first",
            "materials.paint.graph.surface.base_color",
            "library-only module",
        ] {
            assert!(error.contains(name), "{error}");
        }
    }

    #[test]
    fn targets_compose_authored_and_animated_rotation_and_environment_accepts_null_shadow() {
        for kind in ["node", "camera", "light"] {
            let mut node = serde_json::json!({"name":"aimed","type":kind,"target":"subject","translation":[0,0,4]});
            if kind == "light" { node["shape"] = serde_json::json!("point"); }
            let scene = |node: serde_json::Value| serde_json::json!({"version":2,"render":{"camera":"camera"},"nodes":[
                {"type":"camera","name":"camera"},{"type":"node","name":"subject"},node]});
            let input: Scene = crate::v2::from_test_value(scene(node.clone())).unwrap();
            input.validate().unwrap();
            let mut animated = scene(node.clone());
            animated["animation"] = serde_json::json!([{"tracks":[{"path":["nodes","aimed","rotation"],"keys":[[0,[0,0,0,1]]]}]}]);
            let animated: Scene = crate::v2::from_test_value(animated).unwrap();
            animated.validate().unwrap();
            crate::v2::from_test_value::<Scene>(serde_json::to_value(input).unwrap()).unwrap().validate().unwrap();
            for rotation in [[0.,0.,0.,1.], [0.,1.,0.,0.]] {
                node["rotation"] = serde_json::json!(rotation);
                let input: Scene = crate::v2::from_test_value(scene(node.clone())).unwrap();
                input.validate().unwrap();
            }
            node["rotation"] = serde_json::Value::Null;
            assert!(crate::v2::from_test_value::<Scene>(scene(node)).is_err());
        }
        let input: Scene = crate::v2::from_test_value(serde_json::json!({"version":2,"nodes":[
            {"type":"camera"},{"type":"light","shape":"environment","shadowed_by":[]}]})).unwrap();
        let error = input.validate().unwrap_err().to_string();
        assert!(error.contains("environment lights do not take shadowed_by: sky light also arrives along bounce rays"), "{error}");
        assert!(error.contains("set visible_diffuse: false on it, or set shadowed_by on a sun or local light"), "{error}");
    }

    #[test]
    fn default_material_is_implicit_and_names_are_ordinary() {
        let mut json = serde_json::json!({"version":2,
            "buffers":{"p":{"type":"vec3","data":[[0,0,0],[1,0,0],[0,1,0]]}},
            "geometry":{"g":{"attributes":{"POSITION":"p"},"material_ranges":[{"material_index":0,"start":0,"count":3}]}},
            "nodes":[{"type":"camera","material":{"program":"std/camera","inputs":{"projection":"persp"}}},{"type":"mesh","geometry":"g"}]});
        let validate = |json: serde_json::Value| crate::v2::from_test_value::<Scene>(json).unwrap().validate();
        validate(json.clone()).unwrap();
        json["nodes"][1]["materials"] = serde_json::json!([]);
        validate(json.clone()).unwrap();
        json["nodes"][1]["materials"] = serde_json::json!(["std/default"]);
        assert!(validate(json.clone()).is_err());
        json["nodes"][1]["materials"] = serde_json::json!(["plain"]);
        json["materials"] = serde_json::json!({"plain":{"program":"std/openpbr"}});
        validate(json).unwrap();
    }



}


#[cfg(test)]
mod light_dimension_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn invalid_dimensions_and_spot_angles_name_the_light_and_field() -> Result<()> {
        for (shape, field, value) in [
            ("sun", "angle", -1.0),
            ("point", "radius", -1.0),
            ("rectangle", "size", 0.0),
            ("rectangle", "size_y", 0.0),
            ("spot", "spot_blend", 1.1),
            ("spot", "spot_size", 0.0),
            ("spot", "spot_size", 3.2),
        ] {
            let mut light = json!({"type":"light","name":"key","shape":shape});
            light[field] = json!(value);
            let scene = crate::v2::from_test_value::<Scene>(
                json!({"version":2,"nodes":[{"type":"camera"},light]}),
            )?;
            let error = format!("{:#}", scene.validate().unwrap_err());
            assert!(error.contains(&format!("light \"key\": {field} ")), "{error}");
        }
        Ok(())
    }

    #[test]
    fn spot_size_accepts_a_full_half_turn() -> Result<()> {
        let scene = crate::v2::from_test_value::<Scene>(json!({
            "version":2,
            "nodes":[{"type":"camera"},{"type":"light","name":"key","shape":"spot","spot_size":std::f64::consts::PI}]
        }))?;
        scene.validate()
    }
}

#[cfg(test)]
mod orthographic_sensor_tests {
    use super::*;
    #[test]
    fn camera_without_program_reports_camera_context() {
        for name in ["eye", ""] {
            let value = serde_json::json!({"version":2,"nodes":[{"type":"camera","name":name,"material":{"inputs":{"lens":35}}}]});
            let scene = crate::v2::from_test_value::<Scene>(value).unwrap();
            let error = format!("{:#}", scene.validate().unwrap_err());
            assert!(error.contains("camera") && error.contains("std/camera"), "{error}");
            assert!(!error.contains("unknown OpenPBR"), "{error}");
        }
    }
    #[test]
    fn orthographic_cameras_use_fit_and_reject_old_names() -> Result<()> {
        for fit in ["auto", "vertical", "horizontal"] {
            let value = serde_json::json!({"version":2,"nodes":[{"type":"camera","material":{"program":"std/camera","inputs":{"projection":"ortho","ortho_scale":4,"fit":fit}}}]});
            crate::v2::from_test_value::<Scene>(value)?.validate()?;
        }
        for (key, fit) in [("sensor_fit", "vertical")] {
            let value = serde_json::json!({"version":2,"nodes":[{"type":"camera",key:fit,"material":{"program":"std/camera","inputs":{"projection":"ortho","ortho_scale":4}}}]});
            assert!(crate::v2::from_test_value::<Scene>(value).is_err(), "{key}={fit}");
        }
        let mut old = serde_json::json!({"version":2,"nodes":[{"type":"camera","material":{"program":"std/camera","inputs":{"projection":"persp"}}}]});
        old["nodes"][0]["sensor"] = serde_json::json!([36,24]);
        assert!(crate::v2::from_test_value::<Scene>(old).is_err());
        Ok(())
    }

}

#[cfg(test)]
mod group_alignment_tests {
    use super::*;
    #[test]
    fn empty_material_bindings_cover_every_geometry_slot() -> Result<()> {
        let mut scene = serde_json::json!({"version":2,
            "nodes":[{"type":"camera"},{"name":"mesh","type":"mesh","geometry":"g","materials":[]}],
            "materials":{"paint":{}},
            "buffers":{"p":{"type":"vec3","data":[[0,0,0],[1,0,0],[0,1,0]]}},
            "geometry":{"g":{"attributes":{"POSITION":"p"},"material_ranges":[{"start":0,"count":3,"material_index":1}]}}});
        crate::v2::from_test_value::<Scene>(scene.clone())?.validate()?;
        scene["nodes"][1]["materials"] = serde_json::json!(["paint"]);
        assert!(crate::v2::from_test_value::<Scene>(scene.clone())?.validate().is_err());
        scene["nodes"][1]["materials"] = serde_json::json!(["paint","paint"]);
        crate::v2::from_test_value::<Scene>(scene)?.validate()
    }
    #[test]
    fn groups_partition_whole_triangles_at_validation() -> Result<()> {
        let mut json = serde_json::json!({"version":2,"nodes":[{"type":"camera","material":{"program":"std/camera","inputs":{"projection":"persp"}}}],
            "buffers":{"p":{"type":"vec3","data":[[0,0,0],[1,0,0],[0,1,0],[0,0,0],[1,0,0],[0,1,0]]}},
            "geometry":{"g":{"attributes":{"POSITION":"p"},"material_ranges":[{"start":0,"count":3,"material_index":0},{"start":3,"count":3,"material_index":0}]}}});
        crate::v2::from_test_value::<Scene>(json.clone())?.validate()?;
        json["geometry"]["g"]["material_ranges"][0]["count"] = serde_json::json!(4);
        json["geometry"]["g"]["material_ranges"][1]["start"] = serde_json::json!(4);
        json["geometry"]["g"]["material_ranges"][1]["count"] = serde_json::json!(2);
        let error = crate::v2::from_test_value::<Scene>(json)?
            .validate()
            .unwrap_err();
        assert_eq!(error.to_string(), "geometry g: material_ranges require index starts and counts that are multiples of 3");
        Ok(())
    }
    #[test]
    fn a_clocked_movie_read_by_a_compositor_is_refused() -> Result<()> {
        // Named follow-up "one image under two clocks": the compositor reads scene time.
        let scene = |time: serde_json::Value, read: &str| -> Result<Scene> {
            Ok(crate::v2::from_test_value(serde_json::json!({"version":2,
                "nodes":[{"type":"camera","name":"cam","material":{"program":"std/camera","inputs":{"projection":"persp"}}},
                    {"name":"plate","time":time,"children":[{"name":"screen","type":"mesh","geometry":"g","materials":["screen"]}]}],
                "buffers":{"p":{"type":"vec3","data":[[0,0,0],[1,0,0],[0,1,0]]}},
                "geometry":{"g":{"attributes":{"POSITION":"p"}}},
                "images":{"ramp":{"file":"ramp.mp4"},"ramp_scene":{"file":"ramp.mp4"}},
                "programs":{"overlay":{"source":"import vork; struct Inputs {Image plate;}; float4 composite(CompositeContext c, Inputs i) {return compositor_sample(i.plate,c.uv);}"}},
                "materials":{"screen":{"inputs":{"base_color":{"image":"ramp"}}},"comp":{"program":"overlay","inputs":{"plate":{"image":read}}}},
                "composition":{"space":"3d","compositor":["comp"]},"render":{}}))?)
        };
        let error = scene(serde_json::json!({"offset":1}), "ramp")?.validate().unwrap_err();
        assert_eq!(format!("{error:#}"), "image \"ramp\" is shown under node \"plate\"'s clock and read by composition.compositor on scene time; give the compositor its own image");
        scene(serde_json::json!({"offset":1}), "ramp_scene")?.validate()?;
        scene(serde_json::Value::Null, "ramp")?.validate()?;
        Ok(())
    }
}

#[cfg(all(test, vork_private_tests))]
include!("validate_compute_validation_tests_private.rs");

#[cfg(test)]
mod environment_program_tests {
    use super::*;
    #[test]
    fn environment_program_references_and_sources() {
        let obsolete = serde_json::json!({"version":2,"nodes":[{"type":"camera"},
            {"type":"light","shape":"environment","program":"daylight"}]});
        let error = crate::v2::from_test_value::<Scene>(obsolete).unwrap_err().to_string();
        assert!(error.contains("program"), "{error}");

        let mut value = serde_json::json!({"version":2,"nodes":[{"type":"camera","name":"camera","material":{"program":"std/camera","inputs":{"projection":"persp"}}},{"type":"light","name":"world","shape":"environment","material":"daylight"}],"materials":{"daylight":{"program":"std/sky","inputs":{}}}});
        let check = |value: &serde_json::Value| {
            crate::v2::from_test_value::<Scene>(value.clone())
                .unwrap()
                .validate()
        };
        check(&value).unwrap();
        value["nodes"][1]["image"] = serde_json::json!("hdr");
        value["images"] = serde_json::json!({"hdr":{"file":"sky.hdr"}});
        assert!(
            check(&value)
                .unwrap_err()
                .to_string()
                .contains("ordinary program inputs")
        );
        value["nodes"][1].as_object_mut().unwrap().remove("image");
        value["nodes"][1]["material"] = serde_json::json!("missing");
        assert!(
            check(&value)
                .unwrap_err()
                .to_string()
                .contains("unknown environment material")
        );
        value["nodes"][1]["material"] = serde_json::json!("daylight");
        value["nodes"][1]["shape"] = serde_json::json!("point");
        assert!(
            check(&value)
                .unwrap_err()
                .to_string()
                .contains("only to environment")
        );
    }
}

#[cfg(test)]
mod cage_tests {
    use super::*;
    #[test]
    fn compute_bound_cage_diagnostic_is_independent_of_stage_order() {
        use serde_json::json;
        let base = json!({"materials":{"move":{"program":"move","inputs":{"p":{"buffer":"p"}}}},"version":2,"nodes":[{"type":"camera"}],
            "buffers":{"p":{"type":"vec3","data":[[0,0,0],[1,0,0],[0,1,0]]}},
            "programs":{"move":{"source":"struct Inputs {}; void compute(ComputeContext c,Inputs i){p_store(c.id.x,p_load(c.id.x));}",
                "schedule":"frame","dispatch":3}},
            "geometry":{"sea":{"attributes":{"POSITION":"p"}}}});
        for ordered in [false, true] {
            let mut value = base.clone();
            if ordered { value["geometry_stages"] = json!(["compute","deform","displace"]); }
            let check = |v| crate::v2::from_test_value::<Scene>(v).unwrap().validate();
            check(value.clone()).unwrap();
            value["geometry"]["sea"]["face_vertex_counts"] = json!([3]);
            let error = check(value.clone()).unwrap_err().to_string();
            assert!(error.contains("geometry \"sea\" field face_vertex_counts: triangulate"), "{error}");
            value["geometry"]["sea"]["subdivision"] = json!({"render_levels":1});
            let error = check(value).unwrap_err().to_string();
            assert!(error.contains("geometry \"sea\" field subdivision: subdivision of a compute-bound cage is unsupported. Pre-subdivide and triangulate"), "{error}");
        }
    }

    #[test]
    fn polygon_counts_and_crease_endpoints_are_validated() {
        let mut value = serde_json::json!({
            "version":2,"nodes":[{"type":"camera","name":"camera","material":{"program":"std/camera","inputs":{"projection":"persp"}}}],
            "buffers":{"p":{"type":"vec3","data":[[0,0,0],[1,0,0],[1,1,0],[0,1,0]]},
                "i":{"type":"u32","data":[0,1,2,3]}},
            "geometry":{"cage":{"attributes":{"POSITION":"p"},"indices":"i","face_vertex_counts":[4],
                "crease_edge":[{"vertices":[0,1],"crease":0.5}]}}
        });
        let check = |v: serde_json::Value| crate::v2::from_test_value::<Scene>(v).unwrap().validate();
        check(value.clone()).unwrap();
        value["geometry"]["cage"]["face_vertex_counts"] = serde_json::json!([3]);
        assert!(check(value.clone()).is_err());
        value["geometry"]["cage"]["face_vertex_counts"] = serde_json::json!([4]);
        value["geometry"]["cage"]["crease_edge"][0]["vertices"] = serde_json::json!([0,4]);
        assert!(check(value.clone()).is_err());
        value["geometry"]["cage"]["crease_edge"][0]["vertices"] = serde_json::json!([0,1]);
        value["geometry"]["cage"]["crease_edge"][0]["crease"] = serde_json::json!(10.);
        check(value.clone()).unwrap();
        value["geometry"]["cage"]["crease_edge"][0]["crease"] = serde_json::json!(-0.1);
        assert!(check(value).is_err());
    }
}


#[cfg(test)]
mod simulation_tests {
    use super::*;

    #[test]
    fn repeat_until_requires_a_single_u32_written_inside_the_range() -> Result<()> {
        use serde_json::json;
        let base = json!({
            "version":2, "nodes":[{"type":"camera"}],
            "buffers":{"stop":{"type":"u32","data":[7]},"other":{"type":"u32","data":[0]}},
            "programs":{
                "writer":{"stop_output":"stop","source":"struct Inputs {}; void compute(ComputeContext c, Inputs i) { publish_stop(7u); }","schedule":"simulation","dispatch":1},
                "other":{"source":"struct Inputs {}; void compute(ComputeContext c, Inputs i) {}","schedule":"simulation","dispatch":1}
            },
            "materials":{
                "writer":{"program":"writer","inputs":{"stop":{"buffer":"stop"}}},
                "other":{"program":"other","inputs":{"other":{"buffer":"other"}}}
            },
            "simulation":{"t0":0,"dt":0.01,"seed":0,"state":["stop","other"],
                "init":["writer"],"steps":["writer","other"],"repeats":[
                    {"start":0,"end":1,"iterations":32,"until":{"buffer":"stop","equals":7}}
                ]}
        });
        let validate = |value| crate::v2::from_test_value::<Scene>(value)?.validate();
        validate(base.clone())?;
        let mut missing = base.clone();
        missing["programs"]["writer"].as_object_mut().unwrap().remove("stop_output");
        let error = validate(missing).unwrap_err().to_string();
        assert!(error.contains("stop_output") && error.contains("publish_stop"), "{error}");
        let mut duplicate = base.clone();
        duplicate["materials"]["another"] = duplicate["materials"]["writer"].clone();
        assert!(validate(duplicate).unwrap_err().to_string().contains("found 2"));
        // Scene validation runs before the renderer rebuilds recorded solvers.
        // At this stage only the resolved bundled program identifies the pass.
        let mut rigid = base.clone();
        rigid["simulation"]["repeats"][0]["iterations"] = json!(771);
        rigid["programs"]["writer"].as_object_mut().unwrap().remove("source");
        rigid["programs"]["writer"]["program"] = json!("sim/rigid_advance_pose");
        Scene::from_json(&serde_json::to_vec(&rigid)?)?;
        rigid["programs"]["writer"] = base["programs"]["writer"].clone();
        let error = Scene::from_json(&serde_json::to_vec(&rigid)?).expect_err("accepted a long authored repeat");
        assert!(format!("{error:#}").contains("up to 255 with until"), "{error:#}");
        let mut long = base.clone();
        long["simulation"]["repeats"][0]["iterations"] = json!(255);
        validate(long.clone())?;
        long["simulation"]["repeats"][0].as_object_mut().unwrap().remove("until");
        let error = validate(long).expect_err("accepted 255 unrolled iterations");
        assert!(format!("{error:#}").contains("up to 255 with until"), "{error:#}");

        for (pointer, invalid, message) in [
            ("/simulation/repeats/0/until/buffer", json!("missing"), "is missing"),
            ("/buffers/stop/type", json!("f32"), "single-u32"),
            ("/buffers/stop/data", json!([7, 7]), "single-u32"),
            ("/simulation/steps", json!(["other", "writer"]), "exactly one pass with stop_output"),
        ] {
            let mut scene = base.clone();
            *scene.pointer_mut(pointer).unwrap() = invalid;
            let error = validate(scene).expect_err("accepted invalid repeat stop condition");
            assert!(format!("{error:#}").contains(message), "{error:#}");
        }
        Ok(())
    }

    #[test]
    fn smoke_force_rejects_aliased_velocity_generations() -> Result<()> {
        let mut scene = serde_json::json!({
            "version": 2,
            "nodes": [{"type": "camera"}],
            "buffers": {
                "velocity_in": {"type": "vec3", "dims": [2, 2, 2]},
                "velocity_out": {"type": "vec3", "dims": [2, 2, 2]}
            },
            "programs": {
                "force": {
                    "source": "struct Inputs {}; void compute(ComputeContext c, Inputs i) {}",
                    "schedule": "simulation",
                    "dispatch": 8,
                    "sim_callback": "smoke_force"
                }
            },
            "materials": {
                "force": {
                    "program": "force",
                    "inputs": {
                        "__vork_sim_v": {"buffer": "velocity_in"},
                        "__vork_sim_v2": {"buffer": "velocity_out"}
                    }
                }
            },
            "simulation": {
                "t0": 0,
                "dt": 0.01,
                "seed": 0,
                "state": ["velocity_in", "velocity_out"],
                "init": ["force"],
                "steps": ["force"]
            }
        });
        crate::v2::from_test_value::<Scene>(scene.clone())?.validate()?;
        scene["materials"]["force"]["inputs"]["__vork_sim_v2"]["buffer"] = "velocity_in".into();
        let error = crate::v2::from_test_value::<Scene>(scene)?
            .validate()
            .expect_err("force input and output must use separate velocity grids");
        assert!(
            error.to_string().contains(
                "callback input __vork_sim_v reads buffer velocity_in while __vork_sim_v2 writes it"
            ),
            "{error:#}"
        );
        Ok(())
    }

    #[test]
    fn simulation_rejects_invalid_clocks_passes_and_shared_writers() -> Result<()> {
        let base=serde_json::json!({"materials":{"step":{"program":"step","inputs":{"state":{"buffer":"state"}}}},"version":2,"nodes":[{"type":"camera"}],
            "buffers":{"state":{"type":"u32","data":[0]}},
            "programs":{"step":{"source":"struct Inputs {}; void compute(ComputeContext c,Inputs i) {}","schedule":"simulation","dispatch":1}},
            "simulation":{"t0":0,"dt":0.01,"seed":7,"state":["state"],"init":["step"],"steps":["step"]}});
        let valid=|v:serde_json::Value|->Result<()> {crate::v2::from_test_value::<Scene>(v)?.validate()};
        valid(base.clone())?;
        for dt in [0.,-0.01,1e-100,1e100] {
            let mut v=base.clone();v["simulation"]["dt"]=serde_json::json!(dt);assert!(valid(v).is_err());
        }
        for key in ["state","init","steps"] {
            let mut v=base.clone();v["simulation"][key]=serde_json::json!(["missing"]);assert!(valid(v).is_err());
            let mut v=base.clone();v["simulation"][key]=serde_json::json!([]);assert!(valid(v).is_err());
        }
        let mut v = base.clone();
        v["programs"]["other"] = serde_json::json!({
            "source": "struct Inputs {}; void compute(ComputeContext c, Inputs i) { uint value = state_load(0); }",
            "schedule": "frame", "dispatch": 1
        });
        v["materials"]["other"] = serde_json::json!({"program":"other","inputs":{"state":{"buffer":"state"}}});
        let frame: Scene = crate::v2::from_test_value(v.clone())?;
        frame.validate()?;
        assert!(!frame.compute_binding_writable("other", "state"));

        v["programs"]["other"]["schedule"] = "install".into();
        let error = valid(v).expect_err("install programs cannot bind simulation state");
        assert!(error.to_string().contains("simulation state has a single writer schedule"), "{error:#}");

        // Simulation passes may read immutable non-state buffers, but not buffers written by a frame pass.
        let mut ro = base.clone();
        ro["buffers"]["const_data"] = serde_json::json!({"type":"u32","data":[42]});
        ro["materials"]["step"]["inputs"]["const_data"] = serde_json::json!({"buffer":"const_data"});
        let ro_scene: Scene = crate::v2::from_test_value(ro.clone())?;
        ro_scene.validate()?;
        assert!(!ro_scene.compute_binding_writable("step", "const_data"));
        assert!(!ro_scene.writes_buffer("const_data"));
        ro["programs"]["frame_writer"] = serde_json::json!({
            "source": "struct Inputs {}; void compute(ComputeContext c, Inputs i) { const_data_store(0, 1u); }",
            "schedule": "frame", "dispatch": 1
        });
        ro["materials"]["frame_writer"] = serde_json::json!({"program":"frame_writer","inputs":{"const_data":{"buffer":"const_data"}}});
        let err = valid(ro).expect_err("simulation pass must not read a frame-written buffer");
        assert!(err.to_string().contains("cannot be written by a frame pass"), "{err:#}");

        let mut v=base;v.as_object_mut().unwrap().remove("simulation");assert!(valid(v).is_err());
        Ok(())
    }
}

#[cfg(test)]
mod dense_grid_tests {
    use super::*;
    #[test]
    fn tile_velocity_requires_an_explicit_domain_size() -> Result<()> {
        let scene: Scene = crate::v2::from_test_value(serde_json::json!({
            "version": 2, "nodes": [{"type": "camera"}],
            "buffers": {"keys": {"type":"u32","dims":[1,1,1]}, "count": {"type":"u32","dims":[1,1,1]},
                "v": {"type":"vec3","dims":[512,1,1]}},
            "simulation": {"t0":0,"dt":1,"seed":0,"state":["keys","count","v"],"init":[],"steps":[],
                "repeats":[{"start":0,"end":1,"iterations":1,"grow":{"count":"count","buffers":["keys","v"]}}]},
            "geometry": {"g": {"topology": "volume", "attributes": {"velocity": "v"},
                "tile_grid": {"dimensions": [8, 8, 8], "keys": "keys", "count": "count"}}}
        }))?;
        let mut geometry = scene.geometry["g"].clone();
        let check = |g: &Geometry| scene.validate_geometry("g", g, &|name| scene.buffers.get(name).context("missing buffer"));
        let error = check(&geometry).unwrap_err();
        assert!(error.to_string().contains("tile_grid.domain_size"), "{error}");
        for extent in [0., f32::from_bits(1), -1.] {
            geometry.tile_grid.as_mut().unwrap().domain_size = Some([1., extent, 2.]);
            assert!(check(&geometry).is_err());
        }
        geometry.tile_grid.as_mut().unwrap().domain_size = Some([1., 3., 2.]);
        check(&geometry)?;
        Ok(())
    }

    #[test]
    fn dense_fields_stay_on_volume_geometry() -> Result<()> {
        let mut value = serde_json::json!({"version":2,"nodes":[{"type":"camera"}],
            "buffers":{"d":{"type":"vec3","dims":[1,1,3]}},
            "geometry":{"g":{"topology":"volume","attributes":{"density":"d"}}}});
        let scene: Scene = crate::v2::from_test_value(value.clone())?;
        scene.validate()?;
        value["geometry"]["g"]["topology"] = "triangles".into();
        value["geometry"]["g"]["attributes"] = serde_json::json!({"POSITION":"d"});
        let scene: Scene = crate::v2::from_test_value(value)?;
        assert!(scene.validate().unwrap_err().to_string().contains("grid buffers require volume topology"));
        Ok(())
    }
    #[test]
    fn dense_grid_shape_type_and_storage_contract() -> Result<()> {
        let base=serde_json::json!({"version":2,"nodes":[{"type":"camera"}],"buffers":{"d":{"type":"f32","dims":[2,3,4]}}});
        let check=|v|->Result<Scene>{let s:Scene=crate::v2::from_test_value(v)?;s.validate()?;Ok(s)};
        assert_eq!(check(base.clone())?.buffers["d"].len(),Some(24));
        for value in [serde_json::json!([0,3,4]),serde_json::json!([u32::MAX,2,4])] {let mut v=base.clone();v["buffers"]["d"]["dims"]=value;assert!(check(v).is_err());}
        for (key,value) in [("count",serde_json::json!(24)),("data",serde_json::json!([0]))] {let mut v=base.clone();v["buffers"]["d"][key]=value;assert!(check(v).is_err());}
        let mut file = base.clone();
        file["buffers"]["d"]["file"] = "field.bin".into();
        assert_eq!(check(file.clone())?.buffers["d"].len(), Some(24));
        file["buffers"]["d"]["offset"] = 16.into();
        file["buffers"]["d"]["count"] = 24.into();
        check(file.clone())?;
        for (key, value) in [("count", serde_json::json!(23)), ("data", serde_json::json!(vec![0; 24])), ("grid", serde_json::json!("density")), ("offset", serde_json::json!(3))] {
            let mut invalid = file.clone(); invalid["buffers"]["d"][key] = value;
            assert!(check(invalid).is_err());
        }
        for kind in ["f32","i32","u32","vec2","vec3","vec4","uvec4","mat4"] {
            let mut v=base.clone();v["buffers"]["d"]["type"]=kind.into();
            assert_eq!(check(v.clone())?.buffers["d"].len(),Some(24));
            v["geometry"]=serde_json::json!({"g":{"topology":"volume","attributes":{"density":"d"}}});
            assert_eq!(check(v).is_ok(),matches!(kind,"f32"|"vec3"));
        }
        Ok(())
    }
}


#[cfg(test)]
mod media_index_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn geometry_does_not_own_footage_unless_a_placement_can_read_pixels() -> Result<()> {
        let mut scene: Scene = serde_json::from_value(json!({"version":2,
            "composition":{"space":"2d"}, "images":{"clip":{"file":"clip.mp4"}},
            "nodes":[{"name":"shape","type":"path","d":"M0 0H1V1Z","fill":{"image":"clip"}},
                     {"name":"reader","clip-path":"shape"}]}))?;
        assert!(scene.media_readers().pixel_media(&scene.nodes[0]).is_empty());
        scene.nodes[1].mask = Some("shape".into());
        assert_eq!(scene.media_readers().pixel_media(&scene.nodes[0]), ["clip"]);
        Ok(())
    }

    #[test]
    fn paint_material_footage_is_discovered_through_authored_and_keyed_runs() -> Result<()> {
        let scene: Scene = serde_json::from_value(json!({
            "version":2, "composition":{"space":"2d"},
            "images":{"film":{"file":"part-%02d.png"},"other":{"file":"other.mp4"}},
            "materials":{"a":{"program":"p","inputs":{"plate":{"image":"film"}}},
                         "b":{"program":"p","inputs":{"plate":{"image":"other"}}}},
            "nodes":[{"type":"text","name":"title","font":"font.ttf",
                      "content":[{"content":"A","fill":{"material":"a"}}]},
                     {"type":"path","name":"path","d":"M0 0H1Z","fill":{"image":"other"}}],
            "animation":[{"tracks":[{"path":["nodes","title","fill"],
                                     "keys":[[0,"red"],[1,{"material":"b"}]]}]}]
        }))?;
        let media = scene.media_readers();
        let sources: std::collections::BTreeSet<_> = media.node_media_at(0, &scene.nodes[0]).into_iter().collect();
        assert_eq!(sources, ["film".to_string(),"other".to_string()].into_iter().collect());
        assert!(media.direct_paint_media(0).is_empty());
        assert_eq!(media.direct_paint_media(1), ["other"]);
        Ok(())
    }

    #[test]
    fn media_index_is_shared_by_readers_and_rebuilt_after_scene_edits() -> Result<()> {
        let mut scene: Scene = serde_json::from_value(json!({"version":2,
            "composition":{"space":"2d"},
            "images":{"a":{"file":"a.mp4"},"b":{"file":"b.mp4"},"still":{"file":"still.png"}},
            "nodes":[
                {"name":"owner","animation":[{"tracks":[
                    {"path":["children","p","stroke"],"keys":[[0,"red"],[1,{"image":"b"}]]}
                ]}],"children":[{"name":"p","type":"path","d":"M0 0H1V1Z","fill":{"image":"a"}}]},
                {"name":"t","type":"text","content":"X","font":"font.ttf"},
                {"name":"plain","type":"path","d":"M0 0H1V1Z","fill":{"image":"still"}}
            ],
            "animation":[{"tracks":[
                {"path":["nodes","t","glyphs","0","fill"],"keys":[[0,"red"],[1,{"image":"a"}]]}
            ]}]
        }))?;
        {
            let media = scene.media_readers();
            assert!(scene.paint_reads.get().is_none());
            assert_eq!(media.node_media_at(1, &scene.nodes[0].children[0]), ["a", "b"]);
            let index = scene.paint_reads.get().unwrap() as *const _;
            assert_eq!(media.node_media_at(2, &scene.nodes[1]), ["a"]);
            assert!(media.node_media_at(3, &scene.nodes[2]).is_empty());
            assert_eq!(media.media_sources(&scene.nodes[0]), ["a".into(), "b".into()].into_iter().collect());
            assert_eq!(index, scene.paint_reads.get().unwrap() as *const _);
        }
        scene.animation.clear();
        let media = scene.media_readers();
        assert!(media.node_media_at(2, &scene.nodes[1]).is_empty());
        assert_eq!(media.node_media_at(1, &scene.nodes[0].children[0]), ["a", "b"]);
        Ok(())
    }

    #[test]
    fn still_images_do_not_resolve_media_tracks() -> Result<()> {
        let scene: Scene = serde_json::from_value(json!({"version":2,
            "images":{"still":{"file":"still.png"}},
            "nodes":[{"type":"path","name":"p","d":"M0 0H1V1Z","fill":{"image":"still"}}]
        }))?;
        let media = scene.media_readers();
        assert!(media.node_media_at(0, &scene.nodes[0]).is_empty());
        assert!(scene.paint_reads.get().is_none());
        Ok(())
    }
}

#[cfg(test)]
mod point_shape_tests {
    use super::*;

    fn check(geometry: serde_json::Value) -> Result<()> {
        let scene: Scene = crate::v2::from_test_value(serde_json::json!({
            "version": 2, "nodes": [{"type": "camera"}],
            "buffers": {
                "p": {"type": "vec3", "data": [[0, 0, 0]]},
                "n": {"type": "vec3", "data": [[0, 0, 1]]},
                "w": {"type": "f32", "data": [0.1]},
            },
            "geometry": {"g": geometry},
        }))?;
        let lookup = |name: &str| scene.buffers.get(name).context("missing buffer");
        scene.validate_geometry("g", &scene.geometry["g"], &lookup)
    }

    #[test]
    fn point_shape_is_explicit_and_discs_need_normals() {
        let points = |shape: Option<&str>, normal: bool| {
            let mut g = serde_json::json!({"topology": "points", "attributes": {"POSITION": "p"}, "widths": "w"});
            if let Some(shape) = shape { g["point_shape"] = shape.into(); }
            if normal { g["attributes"]["NORMAL"] = "n".into(); }
            g
        };
        check(points(Some("disc"), true)).unwrap();
        check(points(None, false)).unwrap();
        check(points(Some("sphere"), false)).unwrap();
        let missing = check(points(Some("disc"), false)).unwrap_err().to_string();
        assert!(missing.contains("requires attributes.NORMAL"), "{missing}");
        // A normal alone never changes the shape.
        let implicit = check(points(None, true)).unwrap_err().to_string();
        assert!(implicit.contains("point_shape: disc"), "{implicit}");
        let triangles = check(serde_json::json!({"attributes": {"POSITION": "p"}, "point_shape": "disc"})).unwrap_err().to_string();
        assert!(triangles.contains("point_shape requires points"), "{triangles}");
    }

    #[test]
    fn instance_take_validation_admits_custom_fixed_and_counted_instancers() {
        let doc = |instances: serde_json::Value| {
            let scene: Scene = crate::v2::from_test_value(serde_json::json!({
                "version": 2,
                "buffers": {
                    "p": {"type": "vec3", "data": [[0, 0, 0], [1, 0, 0], [0, 1, 0]]},
                    "t": {"type": "vec3", "data": [[0, 0, 0], [1, 0, 0]]},
                    "r": {"type": "vec4", "data": [[0, 0, 0, 1], [0, 0, 0, 1]]},
                    "s": {"type": "vec3", "data": [[1, 1, 1], [1, 1, 1]]},
                    "c": {"type": "vec3", "data": [[0, 0, 0], [1, 0, 0]]},
                    "w": {"type": "vec3", "data": [[0, 0, 0], [0, 0, 0]]},
                    "heat": {"type": "f32", "data": [1.0, 2.0]},
                    "ids": {"type": "u32", "data": [0, 1]},
                    "count": {"type": "u32", "data": [2]},
                },
                "geometry": {"g": {"attributes": {"POSITION": "p"}}},
                "nodes": [
                    {"name": "inst", "type": "mesh", "geometry": "g", "instances": instances},
                    {"type": "camera"},
                ],
            }))
            .unwrap();
            scene.validate()
        };
        // Custom fixed-count compute instancer (no ids, no count, no rigid POSITION/turn).
        doc(serde_json::json!({
            "take": "pyro.vtake", "generation": "gen", "output": "spark_streaks",
            "attributes": {"TRANSLATION": "t", "ROTATION": "r", "SCALE": "s", "heat": "heat"},
        }))
        .unwrap();
        // Custom counted compute instancer without ids.
        doc(serde_json::json!({
            "take": "pyro.vtake", "generation": "gen", "output": "sparks",
            "count": "count", "attributes": {"TRANSLATION": "t", "heat": "heat"},
        }))
        .unwrap();
        // Rigid pose take with turn passes; omitting turn on rigid pose take still fails.
        doc(serde_json::json!({
            "take": "rigid.vtake", "generation": "gen", "output": "pieces",
            "ids": "ids", "attributes": {"TRANSLATION": "t", "ROTATION": "r", "POSITION": "c", "turn": "w"},
        }))
        .unwrap();
        let err = doc(serde_json::json!({
            "take": "rigid.vtake", "generation": "gen", "output": "pieces",
            "ids": "ids", "attributes": {"TRANSLATION": "t", "ROTATION": "r", "POSITION": "c"},
        }))
        .unwrap_err()
        .to_string();
        assert!(err.contains("recorded per-tick turn"), "{err}");
    }
}
