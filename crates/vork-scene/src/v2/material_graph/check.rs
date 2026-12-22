use super::{Graph, NumericType, Operation, Port, Stop, Surface};
use crate::v2::{Image, Input, OpenPbrKind, OpenPbrParam, Table};
use NumericType::*;
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Type {
    Numeric(NumericType),
    Closure,
    Blend,
}
use Type::*;

struct Inputs<'a> {
    path: String,
    op: &'a Operation,
    types: &'a BTreeMap<&'a str, Type>,
}

impl Inputs<'_> {
    fn only(&self, names: &[&str]) -> Result<(), String> {
        for key in self.op.ports.keys() {
            if !names.contains(&key.as_str()) {
                return Err(format!(
                    "{}.{key}: unknown input for {}",
                    self.path, self.op.op
                ));
            }
        }
        Ok(())
    }

    fn port(&self, key: &str) -> Result<&Port, String> {
        self.op
            .ports
            .get(key)
            .ok_or_else(|| format!("{}.{key}: missing input", self.path))
    }

    fn token(&self, key: &str) -> Result<&str, String> {
        match self.port(key)? {
            Port::Literal(Input::Token(s)) if !s.is_empty() => Ok(s),
            _ => Err(format!("{}.{key}: expected a nonempty name", self.path)),
        }
    }

    fn require(&self, key: &str, expected: Type) -> Result<(), String> {
        let valid = match self.port(key)? {
            Port::Wire(w) => self.types[w.node.as_str()] == expected,
            Port::Literal(Input::Number(x)) => expected == Numeric(Float) && x.is_finite(),
            Port::Literal(Input::Vector(v)) => {
                v.iter().all(|x| x.is_finite())
                    && match expected {
                        Numeric(Vector2) => v.len() == 2,
                        Numeric(Vector3 | Color3) => v.len() == 3,
                        _ => false,
                    }
            }
            _ => false,
        };
        if !valid {
            return Err(format!("{}.{key}: expected {expected:?}", self.path));
        }
        Ok(())
    }

    fn optional(&self, key: &str, ty: NumericType) -> Result<(), String> {
        if self.op.ports.contains_key(key) {
            self.require(key, Numeric(ty))?;
        }
        Ok(())
    }

    fn pair(&self, a: &str, b: &str) -> Result<Type, String> {
        // A wire fixes the semantic type even when the other operand is a literal.
        let mut ty = None;
        for key in [a, b] {
            if let Port::Wire(w) = self.port(key)? {
                let Numeric(t) = self.types[w.node.as_str()] else {
                    return Err(format!("{}.{key}: expected numeric input", self.path));
                };
                ty = Some(t);
                break;
            }
        }
        let expected = Numeric(match (ty, self.port(a)?) {
            (Some(t), _) => t,
            (_, Port::Literal(Input::Vector(v))) if v.len() == 2 => Vector2,
            (_, Port::Literal(Input::Vector(_))) => Color3,
            _ => Float,
        });
        self.require(a, expected)?;
        self.require(b, expected)?;
        Ok(expected)
    }

    fn number(&self, key: &str) -> Result<f32, String> {
        match self.port(key)? {
            Port::Literal(Input::Number(v)) if v.is_finite() => Ok(*v),
            _ => Err(format!("{}.{key}: expected finite number", self.path)),
        }
    }

    fn check(&self, images: &Table<Image>) -> Result<Type, String> {
        let path = &self.path;
        Ok(match self.op.op.as_str() {
            "position" | "normal" => {
                self.only(&[])?;
                Numeric(Vector3)
            }
            "texcoord" => {
                self.only(&["index"])?;
                if let Some(value) = self.op.ports.get("index") {
                    if !matches!(value,Port::Literal(Input::Number(x)) if *x==0. || *x==1.) {
                        return Err(format!("{path}.index: expected UV set 0 or 1"));
                    }
                }
                Numeric(Vector2)
            }
            "geompropvalue" => {
                self.only(&["geomprop", "type"])?;
                self.token("geomprop")?;
                Numeric(match self.token("type")? {
                    "float" => Float,
                    "vector2" => Vector2,
                    "vector3" => Vector3,
                    "color3" => Color3,
                    _ => {
                        return Err(format!(
                            "{path}.type: expected float, vector2, vector3 or color3"
                        ));
                    }
                })
            }
            "image" => {
                self.only(&["image", "texcoord"])?;
                let name = self.token("image")?;
                if !images.contains_key(name) {
                    return Err(format!("{path}.image: unknown image {name}"));
                }
                self.optional("texcoord", Vector2)?;
                Numeric(Color3)
            }
            "viewdirection" => {
                self.only(&[])?;
                Numeric(Vector3)
            }
            "noise3d" | "cellnoise3d" => {
                let noise = self.op.op == "noise3d";
                if noise {
                    self.only(&[
                        "position",
                        "scale",
                        "type",
                        "dimensions",
                        "detail",
                        "roughness",
                        "lacunarity",
                        "distortion",
                        "w",
                    ])?;
                    if self.op.ports.contains_key("dimensions")
                        && !matches!(self.number("dimensions")?, 1. | 2. | 3. | 4.)
                    {
                        return Err(format!("{path}.dimensions: expected 1, 2, 3 or 4"));
                    }
                    self.optional("w", Float)?;
                } else {
                    self.only(&[
                        "position",
                        "scale",
                        "type",
                        "detail",
                        "roughness",
                        "lacunarity",
                        "smoothness",
                        "randomness",
                    ])?;
                }
                self.optional("position", Vector3)?;
                self.optional("scale", Float)?;
                for key in [
                    "detail",
                    "roughness",
                    "lacunarity",
                    "distortion",
                    "smoothness",
                    "randomness",
                ] {
                    if self.op.ports.contains_key(key) {
                        self.number(key)?;
                    }
                }
                if self.op.ports.contains_key("type") {
                    match self.token("type")? {
                        "color3" => Numeric(Color3),
                        "float" => Numeric(Float),
                        _ => return Err(format!("{path}.type: expected float or color3")),
                    }
                } else {
                    Numeric(Float)
                }
            }
            "whitenoise3d" => {
                self.only(&["position"])?;
                self.require("position", Numeric(Vector3))?;
                Numeric(Float)
            }
            "abs" | "sign" | "round" | "fract" | "sin" | "saturate" | "smoothstep"
            | "smootherstep" | "broadcast" => {
                self.only(&["in"])?;
                self.require("in", Numeric(Float))?;
                Numeric(if self.op.op == "broadcast" {
                    Color3
                } else {
                    Float
                })
            }
            "greater" | "less" | "pingpong" | "modulo" | "safe_power" | "snap" | "smooth_min"
            | "smooth_max" => {
                if matches!(self.op.op.as_str(), "smooth_min" | "smooth_max") {
                    self.only(&["in1", "in2", "radius"])?;
                    self.require("radius", Numeric(Float))?;
                } else {
                    self.only(&["in1", "in2"])?;
                }
                for key in ["in1", "in2"] {
                    self.require(key, Numeric(Float))?;
                }
                Numeric(Float)
            }
            "overlay" | "linear_light" | "soft_light" => {
                self.only(&["in1", "in2"])?;
                for key in ["in1", "in2"] {
                    self.require(key, Numeric(Color3))?;
                }
                Numeric(Color3)
            }
            "convert" => {
                self.only(&["in", "type"])?;
                let ty = match self.token("type")? {
                    "color3" => Color3,
                    "vector3" => Vector3,
                    _ => return Err(format!("{path}.type: expected vector3 or color3")),
                };
                self.require("in", Numeric(if ty == Color3 { Vector3 } else { Color3 }))?;
                Numeric(ty)
            }
            "extract" => {
                self.only(&["in", "index"])?;
                let width = match self.port("in")? {
                    Port::Wire(w) => match self.types[w.node.as_str()] {
                        Numeric(Vector2) => 2,
                        Numeric(Vector3 | Color3) => 3,
                        _ => 0,
                    },
                    Port::Literal(Input::Vector(v)) if v.iter().all(|x| x.is_finite()) => v.len(),
                    _ => 0,
                };
                if !matches!(width, 2 | 3) {
                    return Err(format!("{path}.in: expected a vector or colour"));
                }
                let index = self.number("index")?;
                if index < 0. || index.fract() != 0. || index >= width as f32 {
                    return Err(format!("{path}.index: outside {width} components"));
                }
                Numeric(Float)
            }
            "combine2" | "combine3" => {
                let keys = if self.op.op == "combine2" {
                    &["in1", "in2"][..]
                } else {
                    &["in1", "in2", "in3"][..]
                };
                self.only(keys)?;
                for key in keys {
                    self.require(key, Numeric(Float))?;
                }
                Numeric(if keys.len() == 2 { Vector2 } else { Color3 })
            }
            "rotate3d" => {
                self.only(&["in", "center", "axis", "amount"])?;
                for key in ["in", "center", "axis"] {
                    self.require(key, Numeric(Vector3))?;
                }
                self.require("amount", Numeric(Float))?;
                Numeric(Vector3)
            }
            "magnitude" => {
                self.only(&["in"])?;
                self.require("in", Numeric(Vector3))?;
                Numeric(Float)
            }
            "ramp" => {
                self.only(&["in", "knots", "interpolation"])?;
                self.require("in", Numeric(Float))?;
                let Port::Knots(knots) = self.port("knots")? else {
                    return Err(format!("{path}.knots: expected position/value pairs"));
                };
                if knots.len() < 2 {
                    return Err(format!("{path}.knots: expected at least two stops"));
                }
                let color = matches!(knots[0].1, Stop::Color(_));
                if self.op.ports.contains_key("interpolation") {
                    match self.token("interpolation")? {
                        "linear" => (),
                        "bspline" if knots.len() == 2 && color => (),
                        _ => {
                            return Err(format!(
                                "{path}.interpolation: expected linear or bspline for two colour stops"
                            ));
                        }
                    }
                }
                for (i, (x, v)) in knots.iter().enumerate() {
                    if !x.is_finite() || i > 0 && *x <= knots[i - 1].0 {
                        return Err(format!(
                            "{path}.knots[{i}][0]: positions must be finite and strictly increasing"
                        ));
                    }
                    let valid = match v {
                        Stop::Scalar(f) => !color && f.is_finite(),
                        Stop::Color(rgb) => color && rgb.iter().all(|f| f.is_finite()),
                    };
                    if !valid {
                        return Err(format!(
                            "{path}.knots[{i}][1]: expected finite values of the same type"
                        ));
                    }
                }
                Numeric(if color { Color3 } else { Float })
            }
            "add" | "subtract" | "multiply" | "safe_divide" | "divide" | "min" | "max"
            | "power" => {
                self.only(&["in1", "in2"])?;
                self.pair("in1", "in2")?
            }
            "mix" | "mix_surfaces" => {
                self.only(&["bg", "fg", "mix"])?;
                self.require("mix", Numeric(Float))?;
                if self.op.op == "mix_surfaces" {
                    self.require("bg", Closure)?;
                    self.require("fg", Closure)?;
                    Blend
                } else {
                    self.pair("bg", "fg")?
                }
            }
            "luminance" | "normalize" => {
                self.only(&["in"])?;
                let luma = self.op.op == "luminance";
                self.require("in", Numeric(if luma { Color3 } else { Vector3 }))?;
                Numeric(if luma { Float } else { Vector3 })
            }
            "dotproduct" => {
                self.only(&["in1", "in2"])?;
                for key in ["in1", "in2"] {
                    self.require(key, Numeric(Vector3))?;
                }
                Numeric(Float)
            }
            "bump" => {
                self.only(&["height", "scale", "normal", "strength", "step"])?;
                self.optional("normal", Vector3)?;
                self.optional("strength", Float)?;
                if self.op.ports.contains_key("step") && self.number("step")? <= 0. {
                    return Err(format!("{path}.step: expected positive sample distance"));
                }
                for key in ["height", "scale"] {
                    self.require(key, Numeric(Float))?;
                }
                Numeric(Vector3)
            }
            "open_pbr_surface" => {
                for (key, port) in &self.op.ports {
                    let p = OpenPbrParam::find(key)
                        .filter(|p| p.supported)
                        .ok_or_else(|| format!("{path}.{key}: unknown OpenPBR input"))?;
                    if !p.closure && key != "alpha_cutoff" {
                        return Err(format!(
                            "{path}.{key}: unsupported by the graph surface closure"
                        ));
                    }
                    match p.kind {
                        OpenPbrKind::Bool if !matches!(port, Port::Literal(Input::Bool(_))) => {
                            return Err(format!("{path}.{key}: expected boolean"));
                        }
                        OpenPbrKind::Bool => (),
                        kind => self.require(
                            key,
                            Numeric(match kind {
                                OpenPbrKind::Color3 => Color3,
                                OpenPbrKind::Vector3 => Vector3,
                                _ => Float,
                            }),
                        )?,
                    }
                    if let Port::Literal(v) = port {
                        crate::v2::validate::validate_openpbr_value(p, v)
                            .map_err(|e| format!("{path}.{e}"))?;
                    }
                }
                Closure
            }
            op => return Err(format!("{path}.op: unknown operation {op}")),
        })
    }
}

pub(super) struct Checked<'a> {
    pub types: BTreeMap<&'a str, Type>,
    pub constants: Table<Input>,
    pub aliases: BTreeMap<&'a str, &'a str>,
    pub paths: BTreeMap<&'a str, String>,
    pub root: &'a str,
}

impl Graph {
    pub(super) fn surface_op(&self, name: &str) -> &Operation {
        match &self.surface {
            Surface::Inline(op) if name.is_empty() => op,
            _ => &self.nodes[name],
        }
    }

    /// Return a native record only when every live field has the same meaning
    /// in the OpenPBR table. In particular a graph normal is in shading space,
    /// while a native normal binding describes a tangent-space map.
    pub fn openpbr_inputs(
        &self,
        path: &str,
        images: &Table<Image>,
    ) -> Result<Option<Table<Input>>, String> {
        use crate::v2::{Channel, TextureBinding};
        let checked = self.checked(path, images)?;
        let root = self.surface_op(checked.root);
        if root.op != "open_pbr_surface" {
            return Ok(None);
        }
        let mut inputs = Table::new();
        for (field, port) in &root.ports {
            let param = OpenPbrParam::find(field).expect("checked field");
            if param.approximated || param.kind == OpenPbrKind::Vector3 {
                return Ok(None);
            }
            let value = match port {
                Port::Knots(_) => return Ok(None),
                Port::Literal(value) => value.clone(),
                Port::Wire(w) if checked.constants.contains_key(&w.node) => {
                    checked.constants[&w.node].clone()
                }
                Port::Wire(w) => {
                    let mut op = &self.nodes[checked
                        .aliases
                        .get(w.node.as_str())
                        .copied()
                        .unwrap_or(&w.node)];
                    let mut channel = None;
                    if op.op == "extract" {
                        let Port::Wire(source) = &op.ports["in"] else {
                            return Ok(None);
                        };
                        let Port::Literal(Input::Number(i)) = op.ports["index"] else {
                            return Ok(None);
                        };
                        channel = Some([Channel::R, Channel::G, Channel::B][i as usize].clone());
                        op = &self.nodes[&source.node];
                    }
                    if op.op != "image" {
                        return Ok(None);
                    }
                    if let Some(uv) = op.ports.get("texcoord") {
                        let Port::Wire(w) = uv else { return Ok(None) };
                        let uv = &self.nodes[&w.node];
                        if uv.op != "texcoord"
                            || !matches!(
                                uv.ports.get("index"),
                                None | Some(Port::Literal(Input::Number(0.)))
                            )
                        {
                            return Ok(None);
                        }
                    }
                    let Port::Literal(Input::Token(image)) = &op.ports["image"] else {
                        return Ok(None);
                    };
                    // A graph extracts from the decoded colour. A native
                    // scalar binding instead requires a data channel.
                    if param.kind != OpenPbrKind::Color3
                        && !images[image].supports_data_read(channel.as_ref())
                    {
                        return Ok(None);
                    }
                    Input::Texture(TextureBinding {
                        image: image.clone(),
                        channel,
                        factor: None,
                        attribute: None,
                    })
                }
            };
            inputs.insert(field.clone(), value);
        }
        Ok(Some(inputs))
    }

    pub fn validate(&self, path: &str, images: &Table<Image>) -> Result<(), String> {
        self.lower(path, images).map(|_| ())
    }

    /// Validate all components and return the uniform numeric results by node name.
    pub fn constants(&self, path: &str, images: &Table<Image>) -> Result<Table<Input>, String> {
        Ok(self.checked(path, images)?.constants)
    }
    pub(super) fn checked<'a>(
        &'a self,
        path: &str,
        images: &Table<Image>,
    ) -> Result<Checked<'a>, String> {
        let mut paths = BTreeMap::new();
        let mut constants = Table::new();
        let mut aliases = BTreeMap::new();
        for name in self.nodes.keys() {
            if name.is_empty()
                || !name.bytes().enumerate().all(|(i, c)| {
                    c == b'_' || c.is_ascii_alphabetic() || i > 0 && c.is_ascii_digit()
                })
            {
                return Err(format!("{path}.nodes.{name}: expected local identifier"));
            }
        }
        let mut types = BTreeMap::new();
        for (name, op) in self.ordered(path)? {
            let location = if name.is_empty() {
                format!("{path}.surface")
            } else {
                format!("{path}.nodes.{name}")
            };
            let ty = Inputs {
                path: location.clone(),
                op,
                types: &types,
            }
            .check(images)?;
            // Resolve projections after type checking, before visiting live
            // resources. A selected channel can be constant even when its
            // siblings depend on textures or geometry.
            let alias = match (op.op.as_str(), op.ports.get("in")) {
                ("convert", input) => input,
                ("mix" | "mix_surfaces", _) => {
                    let weight = match &op.ports["mix"] {
                        Port::Literal(v) => Some(v),
                        Port::Wire(w) => constants.get(&w.node),
                        _ => None,
                    };
                    match weight {
                        Some(Input::Number(0.)) => op.ports.get("bg"),
                        Some(Input::Number(1.)) => op.ports.get("fg"),
                        _ => None,
                    }
                }
                ("extract", Some(Port::Wire(w))) => {
                    let source = &self.nodes[aliases
                        .get(w.node.as_str())
                        .copied()
                        .unwrap_or(w.node.as_str())];
                    let Port::Literal(Input::Number(index)) = &op.ports["index"] else {
                        unreachable!()
                    };
                    match source.op.as_str() {
                        "broadcast" => source.ports.get("in"),
                        "combine2" | "combine3" => {
                            source.ports.get(["in1", "in2", "in3"][*index as usize])
                        }
                        _ => None,
                    }
                }
                _ => None,
            };
            let folded = match alias {
                Some(Port::Literal(v)) => Some(v.clone()),
                Some(Port::Wire(w)) => {
                    let target = aliases
                        .get(w.node.as_str())
                        .copied()
                        .unwrap_or(w.node.as_str());
                    aliases.insert(name, target);
                    constants.get(target).cloned()
                }
                _ => super::fold::constant(op, &constants),
            };
            if let Some(value) = folded {
                if !super::fold::finite(&value) {
                    return Err(format!("{location}: non-finite constant result"));
                }
                constants.insert(name.to_owned(), value);
            }
            if op.op == "open_pbr_surface" {
                for (key, target) in op.wires() {
                    if let Some(value) = constants.get(target) {
                        let param = OpenPbrParam::find(key).expect("validated surface input");
                        crate::v2::validate::validate_openpbr_value(param, value)
                            .map_err(|e| format!("{location}.{e}"))?;
                    }
                }
            }
            paths.insert(name, location);
            types.insert(name, ty);
        }
        let root = match &self.surface {
            Surface::Named(w) => w.node.as_str(),
            Surface::Inline(_) => "",
        };
        if !matches!(types[root], Closure | Blend) {
            return Err(format!("{path}.surface: expected a surface closure"));
        }
        Ok(Checked {
            types,
            constants,
            root: aliases.get(root).copied().unwrap_or(root),
            aliases,
            paths,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::v2::Material;
    use serde_json::json;

    #[test]
    fn native_surface_requires_matching_coordinates_and_fields() {
        let images =
            serde_json::from_value(json!({"wall":{"file":"wall.png","color_space":"Non-Color"}}))
                .unwrap();
        let mut graph = json!({
            "nodes":{
                "uv":{"op":"texcoord","index":0},
                "paint":{"op":"image","image":"wall","texcoord":{"node":"uv"}},
                "green":{"op":"extract","in":{"node":"paint"},"index":1},
                "metal":{"op":"multiply","in1":0.5,"in2":0.25},
                "finish":{"op":"open_pbr_surface","base_color":{"node":"paint"},
                    "specular_roughness":{"node":"green"},"base_metalness":{"node":"metal"}}
            },"surface":{"node":"finish"}
        });
        let pack = |value: &serde_json::Value| {
            let graph: Graph = serde_json::from_value(value.clone()).unwrap();
            graph.openpbr_inputs("materials.m.graph", &images).unwrap()
        };
        let srgb = serde_json::from_value(json!({"wall":{"file":"wall.png"}})).unwrap();
        let surface: Graph = serde_json::from_value(graph.clone()).unwrap();
        assert!(
            surface
                .openpbr_inputs("materials.m.graph", &srgb)
                .unwrap()
                .is_none()
        );
        let inputs = pack(&graph).unwrap();
        assert_eq!(inputs["base_metalness"], Input::Number(0.125));
        assert_eq!(
            serde_json::to_value(&inputs["base_color"]).unwrap(),
            json!({"image":"wall"})
        );
        assert_eq!(
            serde_json::to_value(&inputs["specular_roughness"]).unwrap(),
            json!({"image":"wall","channel":"g"})
        );
        graph["nodes"]["uv"]["index"] = json!(1);
        assert!(pack(&graph).is_none());
        graph["nodes"]["paint"]
            .as_object_mut()
            .unwrap()
            .remove("texcoord");
        assert_eq!(pack(&graph).unwrap(), inputs);
        graph["nodes"]["finish"]["geometry_normal"] = json!([0., 0., 1.]);
        assert!(pack(&graph).is_none());
    }

    #[test]
    fn binding_selection_precedes_defaults() {
        let default: Material = serde_json::from_value(json!({})).unwrap();
        assert_eq!(default.program, "std/openpbr");
        let mut value = json!({"graph":{"surface":{"op":"open_pbr_surface"}},"priority":5,"double_sided":false});
        let m: Material = serde_json::from_value(value.clone()).unwrap();
        assert!(m.graph.is_some() && !m.double_sided && m.priority == 5);
        let saved = serde_json::to_value(&m).unwrap();
        assert!(saved.get("program").is_none() && saved.get("inputs").is_none());
        assert_eq!(serde_json::from_value::<Material>(saved).unwrap(), m);
        for (key, v) in [
            ("program", json!("std/openpbr")),
            ("inputs", json!({})),
            ("program", json!("paint")),
        ] {
            value[key] = v;
            assert!(serde_json::from_value::<Material>(value.clone()).is_err());
            value.as_object_mut().unwrap().remove(key);
        }
    }

    #[test]
    fn check_entire_dictionary() {
        for (op, field) in [
            (json!({"op":"image","image":"missing"}), "image"),
            (json!({"op":"noise3d","seed":1}), "seed"),
            (json!({"op":"add","in1":0}), "in2"),
            (json!({"op":"unknown"}), "op"),
            (
                json!({"op":"ramp","in":0,"knots":[[0,1],[0,2]]}),
                "knots[1][0]",
            ),
            (
                json!({"op":"ramp","in":0,"knots":[[0,1],[1,[1,1,1]]]}),
                "knots[1][1]",
            ),
            (
                json!({"op":"open_pbr_surface","base_metalness":2}),
                "base_metalness",
            ),
            (
                json!({"op":"open_pbr_surface","base_color":{"node":"n"}}),
                "base_color",
            ),
            (
                json!({"op":"mix_surfaces","bg":{"node":"both"},"fg":{"node":"a"},"mix":0.5}),
                "bg",
            ),
        ] {
            let graph: Graph = serde_json::from_value(json!({"nodes":{
                "n":{"op":"normal"},"a":{"op":"open_pbr_surface"},
                "both":{"op":"mix_surfaces","bg":{"node":"a"},"fg":{"node":"a"},"mix":0.3},
                "bad":op},"surface":{"node":"both"}}))
            .unwrap();
            let err = graph
                .validate("materials.oak.graph", &Table::new())
                .unwrap_err();
            assert!(
                err.contains(&format!("materials.oak.graph.nodes.bad.{field}")),
                "{err}"
            );
        }
    }
}
