use super::{
    Builder, Graph, NumericType, Operation, Port, Stop,
    check::{Checked, Type},
    encode,
};
use crate::v2::{Image, Input, OPENPBR, Table};
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, serde::Serialize)]
pub enum Resource {
    Image(String),
    Attribute(String, NumericType),
}
#[derive(Clone, Debug, serde::Serialize)]
pub struct Program {
    /// Whether any reachable closure can require filtered hit coverage.
    pub opacity: bool,
    pub transmission: bool,
    pub subsurface: bool,
    pub coat: bool,
    pub film: bool,
    pub fuzz: bool,
    pub anisotropy: bool,
    pub coat_anisotropy: bool,
    pub dispersive: bool,
    /// Brightest reachable emission strength. Unknown varying strengths
    /// receive unit sampling weight, like unbounded custom emission.
    pub emission_guide: f32,
    pub words: Vec<u32>,
    pub resources: Vec<Resource>,
}

// Record IDs are the interface with the fixed evaluator.
#[repr(u16)]
#[derive(Clone, Copy)]
enum Op {
    Constant = 1,
    Position,
    Normal,
    Texcoord,
    Attribute,
    Image,
    Noise,
    Ramp,
    Add,
    Subtract,
    Multiply,
    Divide,
    Min,
    Max,
    Power,
    Mix,
    Luminance,
    Normalize,
    Dot,
    Bump,
    SetField,
    Blend,
    ViewDirection,
    WhiteNoise,
    Cellular,
    Extract,
    Combine2,
    Combine3,
    Magnitude = 31,
    Rotate,
    Abs,
    Sign,
    Round,
    Fract,
    Sin,
    Saturate,
    SmoothStep,
    SmootherStep,
    Greater,
    Less,
    PingPong,
    Modulo,
    SafePower,
    Snap,
    SmoothMin,
    SmoothMax,
    SafeDivide,
    Overlay,
    LinearLight,
    SoftLight,
    BSpline,
}

// A single-use result can be transformed before it leaves the numeric
// instruction. The low byte selects the operation and the high byte
// selects one final transform. Never change a shared producer.
fn fuse_results(code: &mut Vec<super::Instruction<'_>>) {
    let mut uses = vec![0usize; code.len()];
    for op in code.iter() {
        for &src in &op.sources {
            uses[src] += 1;
        }
    }
    let mut ids = vec![0; code.len()];
    let mut len = 0;
    for id in 0..code.len() {
        let opcode = code[id].opcode;
        if [Op::Saturate, Op::Abs, Op::Luminance]
            .iter()
            .any(|&op| opcode == op as u16)
        {
            let src = code[id].sources[0];
            let producer = &mut code[ids[src]];
            if uses[src] == 1
                && producer.opcode <= 255
                && producer.storage != super::Storage::Literal
            {
                producer.opcode |= opcode << 8;
                producer.storage = super::Storage::Scalar;
                ids[id] = ids[src];
                continue;
            }
        }
        for src in &mut code[id].sources {
            *src = ids[*src];
        }
        ids[id] = len;
        code.swap(len, id);
        len += 1;
    }
    code.truncate(len);
}

type Offset = (u32, u32);
type Key<'a> = (&'a str, Offset);
const CENTRE: Offset = (0, 0);

fn number(op: &Operation, key: &str, default: f32) -> f32 {
    match op.ports.get(key) {
        Some(Port::Literal(Input::Number(x))) => *x,
        _ => default,
    }
}

fn neighbours(op: &Operation, (x, y): Offset) -> [Offset; 2] {
    let step = number(op, "step", 1.);
    [
        ((f32::from_bits(x) + step).to_bits(), y),
        (x, (f32::from_bits(y) + step).to_bits()),
    ]
}

struct Lower<'a> {
    graph: &'a Graph,
    checked: &'a Checked<'a>,
    builder: Builder<'a>,
    remaining: usize,
    values: BTreeMap<Key<'a>, usize>,
    resources: Vec<Resource>,
    indices: BTreeMap<Resource, u32>,
}

fn literal(v: &Input) -> Vec<u32> {
    let mut words = match v {
        Input::Number(x) => vec![x.to_bits(); 4],
        Input::Bool(b) => vec![if *b { 1f32.to_bits() } else { 0 }; 4],
        Input::Vector(v) => v.iter().map(|x| x.to_bits()).collect(),
        _ => unreachable!("validated numeric literal"),
    };
    words.resize(4, 0);
    words
}

fn token<'a>(op: &'a Operation, key: &str) -> &'a str {
    let Port::Literal(Input::Token(s)) = &op.ports[key] else {
        unreachable!("validated token")
    };
    s
}

impl<'a> Lower<'a> {
    fn resource(&mut self, r: Resource) -> u32 {
        *self.indices.entry(r).or_insert_with_key(|r| {
            let id = self.resources.len() as u32;
            self.resources.push(r.clone());
            id
        })
    }

    fn constant(&mut self, path: &'a str, v: &Input, ty: NumericType) -> Result<usize, String> {
        let id = self
            .builder
            .value(path, 0, ty, Op::Constant as u16, vec![], literal(v))?;
        self.builder.code[id].storage = super::Storage::Literal;
        Ok(id)
    }

    // Iterate the dependency walk so deeply nested authored graphs never
    // consume the host call stack. A bump evaluates only its height neighbours.
    fn resolve(&mut self, name: &'a str) -> Result<usize, String> {
        let mut stack = vec![((name, CENTRE), false)];
        while let Some((key @ (id, (x, y)), ready)) = stack.pop() {
            if self.values.contains_key(&key) {
                continue;
            }
            let op = &self.graph.nodes[id];
            let path = self.checked.paths[id].as_str();
            // Charge once on discovery, before expanding neighbours. The
            // checked graph is acyclic, so a pending parent cannot be
            // discovered again until its value has been memoized.
            if !ready {
                let knots = match op.ports.get("knots") {
                    Some(Port::Knots(stops)) => stops.len(),
                    _ => 0,
                };
                self.remaining = self.remaining.checked_sub(1 + knots).ok_or_else(|| {
                    format!("{path}: material graph exceeds 65535 expanded node evaluations and ramp knots; simplify nested bump or texture coordinates")
                })?;
            }
            let Type::Numeric(ty) = self.checked.types[id] else {
                unreachable!("validated numeric wire")
            };
            if let Some(v) = self.checked.constants.get(id) {
                let slot = self.constant(path, v, ty)?;
                self.values.insert(key, slot);
                continue;
            }
            if let Some(&target) = self.checked.aliases.get(id) {
                let source = (target, (x, y));
                if ready {
                    self.values.insert(key, self.values[&source]);
                } else {
                    stack.push((key, true));
                    stack.push((source, false));
                }
                continue;
            }
            if !ready {
                stack.push((key, true));
                let mut deps = Vec::new();
                for (port, target) in op.wires() {
                    deps.push(((target, (x, y)), false));
                    if matches!(
                        (op.op.as_str(), port),
                        ("bump", "height") | ("image", "texcoord")
                    ) {
                        for at in neighbours(op, (x, y)) {
                            deps.push(((target, at), false));
                        }
                    }
                }
                stack.extend(deps.into_iter().rev());
                continue;
            }
            let slot = self.emit(op, path, ty, (x, y))?;
            self.values.insert(key, slot);
        }
        Ok(self.values[&(name, CENTRE)])
    }

    fn emit(
        &mut self,
        op: &'a Operation,
        path: &'a str,
        ty: NumericType,
        offset: Offset,
    ) -> Result<usize, String> {
        use NumericType::*;
        let (x, y) = offset;
        let mut data = vec![];
        let mut args = Vec::new();
        let types = &self.checked.types;
        let mut arg = |key: &str, t: NumericType, at: Offset| -> Result<(), String> {
            let id = match op.ports.get(key) {
                Some(Port::Wire(w)) => self.values[&(w.node.as_str(), at)],
                Some(Port::Literal(v)) => self.constant(path, v, t)?,
                None => match key {
                    "position" => self.builder.value(
                        path,
                        0,
                        Vector3,
                        Op::Position as u16,
                        vec![],
                        vec![x, y],
                    )?,
                    "texcoord" => self.builder.value(
                        path,
                        0,
                        Vector2,
                        Op::Texcoord as u16,
                        vec![],
                        vec![at.0, at.1, 0],
                    )?,
                    "normal" => self.builder.value(
                        path,
                        0,
                        Vector3,
                        Op::Normal as u16,
                        vec![],
                        vec![x, y],
                    )?,
                    "w" => self.constant(path, &Input::Number(0.), Float)?,
                    "scale" | "strength" => self.constant(path, &Input::Number(1.), Float)?,
                    _ => unreachable!("validated required input"),
                },
                _ => unreachable!("validated numeric input"),
            };
            args.push(id);
            Ok(())
        };
        let opcode = match op.op.as_str() {
            "position" => {
                data.extend([x, y]);
                Op::Position
            }
            "normal" => {
                data.extend([x, y]);
                Op::Normal
            }
            "texcoord" => {
                let index = match op.ports.get("index") {
                    Some(Port::Literal(Input::Number(i))) => *i as u32,
                    _ => 0,
                };
                data.extend([x, y, index]);
                Op::Texcoord
            }
            "geompropvalue" => {
                data.extend([
                    x,
                    y,
                    self.resource(Resource::Attribute(token(op, "geomprop").into(), ty)),
                ]);
                Op::Attribute
            }
            "image" => {
                for at in std::iter::once(offset).chain(neighbours(op, offset)) {
                    arg("texcoord", Vector2, at)?;
                }
                data.extend([
                    x,
                    y,
                    self.resource(Resource::Image(token(op, "image").into())),
                ]);
                Op::Image
            }
            "noise3d" | "cellnoise3d" => {
                arg("position", Vector3, offset)?;
                arg("scale", Float, offset)?;
                let noise = op.op == "noise3d";
                data.push(u32::from(ty == Color3));
                data.extend(
                    [
                        number(op, "detail", if noise { 2. } else { 0. }),
                        number(op, "roughness", 0.5),
                        number(op, "lacunarity", 2.),
                    ]
                    .map(f32::to_bits),
                );
                if noise {
                    arg("w", Float, offset)?;
                    data.extend([
                        number(op, "distortion", 0.).to_bits(),
                        number(op, "dimensions", 3.) as u32,
                    ]);
                    Op::Noise
                } else {
                    data.extend([
                        number(op, "smoothness", 1.).to_bits(),
                        number(op, "randomness", 1.).to_bits(),
                    ]);
                    Op::Cellular
                }
            }
            "viewdirection" => Op::ViewDirection,
            "whitenoise3d" => {
                arg("position", Vector3, offset)?;
                Op::WhiteNoise
            }
            "extract" => {
                arg(
                    "in",
                    match &op.ports["in"] {
                        Port::Wire(w) => match types[w.node.as_str()] {
                            Type::Numeric(ty) => ty,
                            _ => unreachable!(),
                        },
                        Port::Literal(Input::Vector(v)) if v.len() == 2 => Vector2,
                        _ => Vector3,
                    },
                    offset,
                )?;
                data.push(number(op, "index", 0.) as u32);
                Op::Extract
            }
            "combine2" | "combine3" => {
                arg("in1", Float, offset)?;
                arg("in2", Float, offset)?;
                if ty == Vector2 {
                    Op::Combine2
                } else {
                    arg("in3", Float, offset)?;
                    Op::Combine3
                }
            }
            "magnitude" => {
                arg("in", Vector3, offset)?;
                Op::Magnitude
            }
            "rotate3d" => {
                for key in ["in", "center", "axis"] {
                    arg(key, Vector3, offset)?;
                }
                arg("amount", Float, offset)?;
                Op::Rotate
            }
            name @ ("broadcast" | "abs" | "sign" | "round" | "fract" | "sin" | "saturate"
            | "smoothstep" | "smootherstep") => {
                arg("in", Float, offset)?;
                match name {
                    "broadcast" => return Ok(args[0]),
                    "abs" => Op::Abs,
                    "sign" => Op::Sign,
                    "round" => Op::Round,
                    "fract" => Op::Fract,
                    "sin" => Op::Sin,
                    "saturate" => Op::Saturate,
                    "smoothstep" => Op::SmoothStep,
                    _ => Op::SmootherStep,
                }
            }
            "ramp" => {
                arg("in", Float, offset)?;
                let Port::Knots(stops) = &op.ports["knots"] else {
                    unreachable!("validated knots")
                };
                data.push(stops.len() as u32);
                for (p, v) in stops {
                    data.push(p.to_bits());
                    data.extend(match v {
                        Stop::Scalar(x) => [x.to_bits(); 3],
                        Stop::Color(rgb) => rgb.map(f32::to_bits),
                    });
                }
                if matches!(op.ports.get("interpolation"),Some(Port::Literal(Input::Token(t))) if t=="bspline")
                {
                    Op::BSpline
                } else {
                    Op::Ramp
                }
            }
            "mix" => {
                arg("bg", ty, offset)?;
                arg("fg", ty, offset)?;
                arg("mix", Float, offset)?;
                Op::Mix
            }
            "luminance" => {
                arg("in", Color3, offset)?;
                Op::Luminance
            }
            "normalize" => {
                arg("in", Vector3, offset)?;
                Op::Normalize
            }
            "bump" => {
                for at in std::iter::once(offset).chain(neighbours(op, offset)) {
                    arg("height", Float, at)?;
                }
                arg("scale", Float, offset)?;
                arg("strength", Float, offset)?;
                arg("normal", Vector3, offset)?;
                data.push(number(op, "step", 1.).to_bits());
                Op::Bump
            }
            name => {
                let input = if name == "dotproduct" { Vector3 } else { ty };
                arg("in1", input, offset)?;
                arg("in2", input, offset)?;
                match name {
                    "add" => Op::Add,
                    "subtract" => Op::Subtract,
                    "multiply" => Op::Multiply,
                    "divide" => Op::Divide,
                    "min" => Op::Min,
                    "max" => Op::Max,
                    "power" => Op::Power,
                    "dotproduct" => Op::Dot,
                    "greater" => Op::Greater,
                    "less" => Op::Less,
                    "pingpong" => Op::PingPong,
                    "modulo" => Op::Modulo,
                    "safe_power" => Op::SafePower,
                    "snap" => Op::Snap,
                    "safe_divide" => Op::SafeDivide,
                    "smooth_min" | "smooth_max" => {
                        arg("radius", Float, offset)?;
                        if name == "smooth_min" {
                            Op::SmoothMin
                        } else {
                            Op::SmoothMax
                        }
                    }
                    "overlay" => Op::Overlay,
                    "linear_light" => Op::LinearLight,
                    "soft_light" => Op::SoftLight,
                    _ => unreachable!("validated numeric operation"),
                }
            }
        };
        // Scalar reads already replicate x across the vector, including
        // literals, packed lanes and the result held by the evaluator.
        if matches!(opcode, Op::Combine3) && args[0] == args[1] && args[1] == args[2] {
            return Ok(args[0]);
        }
        // Offsets enter leaf payloads. Pure arithmetic shares exactly when its
        // typed operands match, including identical constants across offsets.
        self.builder.value(path, 0, ty, opcode as u16, args, data)
    }

    fn write(
        &mut self,
        path: &'a str,
        opcode: Op,
        port: &'a Port,
        mut payload: Vec<u32>,
    ) -> Result<(), String> {
        let mut sources = vec![];
        match port {
            Port::Wire(w) => sources.push(self.resolve(&w.node)?),
            Port::Literal(v) => payload.extend(literal(v)),
            _ => unreachable!("validated terminal port"),
        }
        self.builder.write(path, opcode as u16, sources, payload)
    }

    fn closure(&mut self, name: &'a str, op: &'a Operation, index: u32) -> Result<(), String> {
        let path = self.checked.paths[name].as_str();
        for (key, port) in &op.ports {
            let field = OPENPBR
                .iter()
                .position(|p| p.name == key)
                .expect("validated field");
            self.write(path, Op::SetField, port, vec![index, field as u32])?;
        }
        Ok(())
    }
}

impl Graph {
    pub fn lower(&self, path: &str, images: &Table<Image>) -> Result<Program, String> {
        let checked = self.checked(path, images)?;
        let mut lower = Lower {
            graph: self,
            checked: &checked,
            builder: Builder::default(),
            remaining: u16::MAX as usize,
            values: BTreeMap::new(),
            resources: vec![],
            indices: BTreeMap::new(),
        };
        let name = checked.root;
        let root = self.surface_op(name);
        let mut closures = vec![];
        if root.op == "mix_surfaces" {
            for (i, key) in ["bg", "fg"].iter().enumerate() {
                let Port::Wire(w) = &root.ports[*key] else {
                    unreachable!("validated closure")
                };
                closures.push(&self.nodes[&w.node]);
                lower.closure(&w.node, &self.nodes[&w.node], i as u32)?;
            }
            lower.write(&checked.paths[name], Op::Blend, &root.ports["mix"], vec![])?;
        } else {
            closures.push(root);
            lower.closure(name, root, 0)?;
        }
        // The evaluator implements every closure field, but an opaque
        // graph must not run its whole numeric stream for alpha tests.
        let mut opacity = false;
        let mut transmission = false;
        let mut subsurface = false;
        let mut coat = false;
        let mut film = false;
        let mut fuzz = false;
        let mut anisotropy = false;
        let mut coat_anisotropy = false;
        let mut dispersive = false;
        for op in &closures {
            let differs = |field: &str, default: f32| match op.ports.get(field) {
                None => false,
                Some(Port::Literal(Input::Number(x))) => *x != default,
                Some(Port::Wire(w)) => {
                    !matches!(checked.constants.get(&w.node), Some(Input::Number(x)) if *x == default)
                }
                _ => true,
            };
            opacity |= differs("geometry_opacity", 1.) || differs("alpha_cutoff", -1.);
            subsurface |= differs("subsurface_weight", 0.);
            coat |= differs("coat_weight", 0.);
            film |= differs("thin_film_weight", 0.);
            fuzz |= differs("fuzz_weight", 0.);
            anisotropy |= differs("specular_roughness_anisotropy", 0.);
            coat_anisotropy |= differs("coat_roughness_anisotropy", 0.);
            let transmits = differs("transmission_weight", 0.);
            transmission |= transmits;
            dispersive |= transmits && differs("transmission_dispersion_scale", 0.);
        }
        let emission_guide = closures
            .into_iter()
            .map(|op| match op.ports.get("emission_luminance") {
                None => 0.,
                Some(Port::Literal(Input::Number(x))) => x.abs(),
                Some(Port::Wire(w)) => match checked.constants.get(&w.node) {
                    Some(Input::Number(x)) => x.abs(),
                    _ => 1.,
                },
                _ => unreachable!("validated emission strength"),
            })
            .fold(0f32, f32::max);
        Ok(Program {
            opacity,
            transmission,
            subsurface,
            coat,
            film,
            fuzz,
            anisotropy,
            coat_anisotropy,
            dispersive,
            emission_guide,
            words: {
                let mut code = lower.builder.finish();
                fuse_results(&mut code);
                encode(&code)?
            },
            resources: lower.resources,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn folded_weights_drop_dead_resources_and_closure_features() {
        for (weight, bg, fg) in [(0, "paint", "glass"), (1, "glass", "paint")] {
            let graph: Graph = serde_json::from_value(json!({
                "nodes":{
                    "mask":{"op":"geompropvalue","type":"float","geomprop":"mask"},
                    "zero":{"op":"multiply","in1":{"node":"mask"},"in2":0},
                    "weight":{"op":"add","in1":{"node":"zero"},"in2":weight},
                    "glass":{"op":"open_pbr_surface","transmission_weight":1,"emission_luminance":{"node":"mask"}},
                    "paint":{"op":"open_pbr_surface","base_weight":{"node":"zero"}}
                },
                "surface":{"op":"mix_surfaces","bg":{"node":bg},"fg":{"node":fg},"mix":{"node":"weight"}}
            })).unwrap();
            let program = graph.lower("graph", &Table::new()).unwrap();
            assert!(program.resources.is_empty());
            assert!(!program.transmission);
            assert_eq!(program.emission_guide, 0.);
            let native = graph
                .openpbr_inputs("graph", &Table::new())
                .unwrap()
                .unwrap();
            assert_eq!(native["base_weight"], Input::Number(0.));
        }
    }

    #[test]
    fn nested_bump_offsets_are_bounded_during_expansion() {
        let mut nodes = json!({"h0":{"op":"geompropvalue","type":"float","geomprop":"height"}});
        for i in 0..16 {
            nodes[format!("b{i}")] = json!({
                "op":"bump","scale":0.1,"step":1u32 << i,"height":{"node":format!("h{i}")}
            });
            nodes[format!("h{}", i + 1)] = json!({
                "op":"extract","in":{"node":format!("b{i}")},"index":0
            });
        }
        let graph: Graph = serde_json::from_value(json!({
            "nodes":nodes,"surface":{"op":"open_pbr_surface","geometry_normal":{"node":"b15"}}
        }))
        .unwrap();
        let error = graph
            .lower("materials.paint.graph", &Table::new())
            .unwrap_err();
        assert!(
            error.contains("materials.paint.graph.nodes.") && error.contains("expanded"),
            "{error}"
        );
    }

    #[test]
    fn hit_coverage_uses_both_closures_and_preserves_unknowns() {
        for (opacity, filtered) in [
            (json!(1), false),
            (json!(0.5), true),
            (json!({"node":"noise"}), true),
        ] {
            let graph: Graph = serde_json::from_value(json!({
                "nodes": {
                    "noise":{"op":"noise3d"},
                    "a":{"op":"open_pbr_surface"},
                    "b":{"op":"open_pbr_surface","geometry_opacity":opacity,"subsurface_weight":{"node":"noise"},"coat_weight":0.5},
                    "unused":{"op":"open_pbr_surface","transmission_weight":1}
                },
                "surface":{"op":"mix_surfaces","bg":{"node":"a"},"fg":{"node":"b"},"mix":0.5}
            }))
            .unwrap();
            let p = graph.lower("materials.paint.graph", &Table::new()).unwrap();
            assert_eq!(p.opacity, filtered);
            assert!(!p.transmission);
            assert!(p.subsurface && p.coat);
            assert!(!p.film && !p.fuzz && !p.anisotropy && !p.coat_anisotropy);
        }
    }

    #[test]
    fn transforms_preserve_other_uses_and_broadcast_the_scalar_result() {
        for shared in [false, true] {
            let mut graph = json!({
                "nodes":{
                    "rgb":{"op":"noise3d","type":"color3"},
                    "y":{"op":"luminance","in":{"node":"rgb"}},
                    "gray":{"op":"broadcast","in":{"node":"y"}}
                },
                "surface":{"op":"open_pbr_surface","base_color":{"node":"gray"}}
            });
            if shared {
                graph["surface"]["emission_color"] = json!({"node":"rgb"});
            }
            let graph: Graph = serde_json::from_value(graph).unwrap();
            let program = graph.lower("materials.test.graph", &Table::new()).unwrap();
            let words = &program.words;
            let records = words[4..words[2] as usize].chunks_exact(4);
            let find = |op: Op| records.clone().find(|r| r[0] as u8 == op as u8);
            let noise = find(Op::Noise).unwrap();
            let gray = if shared {
                assert_eq!(noise[0] as u16, Op::Noise as u16);
                find(Op::Luminance).unwrap()
            } else {
                assert_eq!((noise[0] >> 8) as u8, Op::Luminance as u8);
                noise
            };
            let slot = gray[1] & 65535;
            assert!((32..160).contains(&slot));
            assert!(
                records
                    .clone()
                    .any(|r| r[0] as u16 == Op::SetField as u16 && r[1] >> 16 == slot)
            );
        }
    }

    #[test]
    fn projections_reuse_the_selected_scalar_and_prune_other_channels() {
        let lower = |name| {
            let graph: Graph = serde_json::from_value(json!({
                "nodes":{
                    "x":{"op":"noise3d"},
                    "rgb":{"op":"broadcast","in":{"node":"x"}},
                    "g":{"op":"extract","in":{"node":"rgb"},"index":1},
                    "dead":{"op":"geompropvalue","type":"float","geomprop":"other"},
                    "pair":{"op":"combine2","in1":{"node":"dead"},"in2":{"node":"g"}},
                    "y":{"op":"extract","in":{"node":"pair"},"index":1}
                },
                "surface":{"op":"open_pbr_surface","base_metalness":{"node":name}}
            }))
            .unwrap();
            let p = graph.lower("materials.paint.graph", &Table::new()).unwrap();
            assert!(p.resources.is_empty());
            p.words
        };
        assert_eq!(lower("y"), lower("x"));
    }

    #[test]
    fn uniform_vector_chain_feeds_emission_without_scratch() {
        let graph: Graph = serde_json::from_value(json!({
            "nodes":{
                "f":{"op":"fract","in":-0.25},
                "z":{"op":"safe_divide","in1":1,"in2":0},
                "c":{"op":"combine3","in1":{"node":"z"},"in2":{"node":"f"},"in3":0},
                "v":{"op":"convert","type":"vector3","in":{"node":"c"}},
                "x":{"op":"extract","in":{"node":"v"},"index":1}
            },
            "surface":{"op":"open_pbr_surface","emission_luminance":{"node":"x"}}
        }))
        .unwrap();
        let p = graph.lower("materials.lamp.graph", &Table::new()).unwrap();
        assert_eq!(p.emission_guide, 0.75);
        assert!(
            p.words[4..p.words[2] as usize]
                .chunks_exact(4)
                .all(|r| r[1] as u16 == u16::MAX)
        );
    }

    #[test]
    fn independent_height_samples_share_a_resource_and_feed_both_closures() {
        let graph: Graph = serde_json::from_value(json!({
            "nodes":{
                "dead":{"op":"geompropvalue","type":"float","geomprop":"other"},
                "h":{"op":"geompropvalue","type":"float","geomprop":"height"},
                "n":{"op":"bump","height":{"node":"h"},"scale":0.1},
                "a":{"op":"open_pbr_surface","geometry_normal":{"node":"n"}},
                "b":{"op":"open_pbr_surface","geometry_normal":{"node":"n"},"base_metalness":1}
            },"surface":{"op":"mix_surfaces","bg":{"node":"a"},"fg":{"node":"b"},"mix":{"node":"h"}}
        }))
        .unwrap();
        let p = graph.lower("materials.paint.graph", &Table::new()).unwrap();
        assert_eq!(
            p.resources,
            [Resource::Attribute("height".into(), NumericType::Float)]
        );
        let base = p.words[2] as usize;
        let mut slots = BTreeMap::new();
        let mut normals = vec![];
        let mut bump = None;
        for record in p.words[4..base].chunks_exact(4) {
            let opcode = record[0] as u16;
            let data = &p.words[base + record[3] as usize..];
            let dest = record[1] as u16;
            let src = (record[1] >> 16) as u16;
            if opcode == Op::Attribute as u16 {
                slots.insert(
                    (
                        f32::from_bits(data[0]) as u32,
                        f32::from_bits(data[1]) as u32,
                    ),
                    dest,
                );
            } else if opcode == Op::Bump as u16 {
                assert_eq!(
                    [src, record[2] as u16, (record[2] >> 16) as u16],
                    [slots[&CENTRE], slots[&(1, 0)], slots[&(0, 1)]]
                );
                assert_ne!(dest, slots[&CENTRE]);
                bump = Some(dest);
            } else if opcode == Op::SetField as u16 && record[0] >> 16 == 1 {
                normals.push((data[0], src));
            } else if opcode == Op::Blend as u16 {
                assert_eq!(src, slots[&CENTRE]);
            }
        }
        let n = bump.unwrap();
        assert_eq!(normals, [(0, n), (1, n)]);
    }
}

#[test]
fn dispersion_requires_transmission_on_the_same_closure() {
    use serde_json::json;
    for (weight, want) in [(0., false), (1., true)] {
        let graph: Graph=serde_json::from_value(json!({"nodes":{
            "weight":{"op":"add","in1":weight,"in2":0},
            "glass":{"op":"open_pbr_surface","transmission_weight":1},
            "paint":{"op":"open_pbr_surface","transmission_weight":{"node":"weight"},"transmission_dispersion_scale":1}},
            "surface":{"op":"mix_surfaces","bg":{"node":"glass"},"fg":{"node":"paint"},"mix":0.5}})).unwrap();
        assert_eq!(
            graph
                .lower("materials.g.graph", &Table::new())
                .unwrap()
                .dispersive,
            want
        );
    }
}

#[test]
fn guide_tracks_folded_and_varying_emission_across_both_closures() {
    use serde_json::json;
    for (strength, expected) in [
        (json!({"op":"multiply","in1":0,"in2":4}), 0.),
        (json!({"op":"multiply","in1":3,"in2":4}), 12.),
        (json!({"op":"noise3d"}), 1.),
    ] {
        let graph: Graph = serde_json::from_value(json!({
            "nodes":{
                "strength":strength,
                "dark":{"op":"open_pbr_surface"},
                "lamp":{"op":"open_pbr_surface","emission_luminance":{"node":"strength"}},
                "unused":{"op":"open_pbr_surface","emission_luminance":100}
            },
            "surface":{"op":"mix_surfaces","bg":{"node":"dark"},"fg":{"node":"lamp"},"mix":0.5}
        }))
        .unwrap();
        let program = graph.lower("materials.lamp.graph", &Table::new()).unwrap();
        assert_eq!(program.emission_guide, expected);
    }
}
