//! Evaluate pure numeric nodes in dependency order. Keep the original wires
//! so an edit can change a constant node back into a varying expression.
use super::{Operation, Port, Stop};
use crate::v2::{Input, Table};

fn components(input: &Input) -> Option<&[f32]> {
    match input {
        Input::Number(x) => Some(std::slice::from_ref(x)),
        Input::Vector(v) => Some(v),
        _ => None,
    }
}

fn stop(value: &Stop) -> &[f32] {
    match value {
        Stop::Scalar(x) => std::slice::from_ref(x),
        Stop::Color(rgb) => rgb,
    }
}

fn interpolate(a: &[f32], b: &[f32], t: f32) -> Vec<f32> {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| x * (1. - t) + y * t)
        .collect()
}

fn ramp(knots: &[(f32, Stop)], x: f32) -> Vec<f32> {
    let i = knots.partition_point(|(position, _)| *position <= x);
    if i == 0 {
        return stop(&knots[0].1).to_vec();
    }
    let (a, lo) = &knots[i - 1];
    let Some((b, hi)) = knots.get(i) else {
        return stop(lo).to_vec();
    };
    interpolate(stop(lo), stop(hi), (x - a) / (b - a))
}

/// Called after signature checking, including widths, stop order and types.
/// None means the expression still depends on a shading context.
pub(super) fn constant(op: &Operation, known: &Table<Input>) -> Option<Input> {
    let get = |key: &str| match op.ports.get(key)? {
        Port::Literal(v) => components(v),
        Port::Wire(w) => components(known.get(&w.node)?),
        _ => None,
    };
    if op.op == "multiply" {
        for key in ["in1", "in2"] {
            if let Some(v) = get(key)
                && v.iter().all(|&x| x == 0.)
            {
                return Some(if v.len() == 1 {
                    Input::Number(0.)
                } else {
                    Input::Vector(v.to_vec())
                });
            }
        }
    }
    let result = match op.op.as_str() {
        "add" | "subtract" | "multiply" | "divide" | "safe_divide" | "min" | "max" | "power" => {
            let f: fn(f32, f32) -> f32 = match op.op.as_str() {
                "add" => |a, b| a + b,
                "subtract" => |a, b| a - b,
                "multiply" => |a, b| a * b,
                "divide" => |a, b| a / b,
                "safe_divide" => |a, b| if b == 0. { 0. } else { a / b },
                "min" => f32::min,
                "max" => f32::max,
                _ => f32::powf,
            };
            get("in1")?
                .iter()
                .zip(get("in2")?)
                .map(|(&a, &b)| f(a, b))
                .collect()
        }
        "broadcast" => vec![get("in")?[0]; 3],
        "extract" => vec![get("in")?[get("index")?[0] as usize]],
        "combine2" => vec![get("in1")?[0], get("in2")?[0]],
        "combine3" => vec![get("in1")?[0], get("in2")?[0], get("in3")?[0]],
        "magnitude" => vec![get("in")?.iter().map(|x| x * x).sum::<f32>().sqrt()],
        "abs" => vec![get("in")?[0].abs()],
        "sign" => {
            let x = get("in")?[0];
            vec![if x == 0. { 0. } else { x.signum() }]
        }
        "round" => vec![(get("in")?[0] + 0.5).floor()],
        "fract" => {
            let x = get("in")?[0];
            vec![x - x.floor()]
        }
        "sin" => vec![get("in")?[0].sin()],
        "saturate" | "smoothstep" | "smootherstep" => {
            let x = get("in")?[0].clamp(0., 1.);
            vec![match op.op.as_str() {
                "smoothstep" => x * x * (3. - 2. * x),
                "smootherstep" => x * x * x * (x * (x * 6. - 15.) + 10.),
                _ => x,
            }]
        }
        "greater" => vec![u8::from(get("in1")?[0] > get("in2")?[0]) as f32],
        "less" => vec![u8::from(get("in1")?[0] < get("in2")?[0]) as f32],
        "safe_power" | "snap" | "pingpong" | "modulo" | "smooth_min" | "smooth_max" => {
            let (a, b) = (get("in1")?[0], get("in2")?[0]);
            vec![match op.op.as_str() {
                "safe_power" if b == 0. => 1.,
                "safe_power" if a > 0. => a.powf(b),
                "safe_power" if a < 0. && b.trunc() == b => {
                    let magnitude = (-a).powf(b);
                    if b % 2. == 0. { magnitude } else { -magnitude }
                }
                "safe_power" => 0.,
                "smooth_min" | "smooth_max" => {
                    let radius = get("radius")?[0];
                    let t = if radius > 0. {
                        (1. - (a - b).abs() / radius).clamp(0., 1.)
                    } else {
                        0.
                    };
                    let delta = t * t * t * radius / 6.;
                    if op.op == "smooth_min" {
                        a.min(b) - delta
                    } else {
                        a.max(b) + delta
                    }
                }
                _ if b == 0. => 0.,
                "snap" => (a / b).floor() * b,
                "modulo" => a % b,
                _ => {
                    let t = (a - b) / (2. * b);
                    ((t - t.floor()) * 2. * b - b).abs()
                }
            }]
        }
        "mix" => interpolate(get("bg")?, get("fg")?, get("mix")?[0]),
        "luminance" => vec![
            get("in")?
                .iter()
                .zip(crate::v2::output::LUMINANCE_REC709)
                .map(|(a, b)| a * b)
                .sum(),
        ],
        "normalize" => {
            let v = get("in")?;
            let length = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            v.iter().map(|x| x / length).collect()
        }
        "dotproduct" => vec![
            get("in1")?
                .iter()
                .zip(get("in2")?)
                .map(|(a, b)| a * b)
                .sum(),
        ],
        "ramp" if !matches!(op.ports.get("interpolation"), Some(Port::Literal(Input::Token(t))) if t == "bspline") =>
        {
            let Port::Knots(knots) = &op.ports["knots"] else {
                return None;
            };
            ramp(knots, get("in")?[0])
        }
        _ => return None,
    };
    Some(if result.len() == 1 {
        Input::Number(result[0])
    } else {
        Input::Vector(result)
    })
}

pub(super) fn finite(input: &Input) -> bool {
    components(input).is_some_and(|xs| xs.iter().all(|x| x.is_finite()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::v2::material_graph::Graph;
    use serde_json::json;

    #[test]
    fn guarded_arithmetic_and_explicit_linear_ramps_fold_at_boundaries() {
        let graph: Graph = serde_json::from_value(json!({"nodes":{
            "odd":{"op":"safe_power","in1":-2,"in2":-3},
            "fraction":{"op":"safe_power","in1":-4,"in2":0.5},
            "zero":{"op":"safe_power","in1":0,"in2":0},
            "snap":{"op":"snap","in1":-1.5,"in2":1},
            "modulo":{"op":"modulo","in1":-3,"in2":2},
            "wave":{"op":"pingpong","in1":-0.25,"in2":1},
            "low":{"op":"smooth_min","in1":2,"in2":2,"radius":3},
            "high":{"op":"smooth_max","in1":2,"in2":2,"radius":0},
            "r":{"op":"ramp","in":{"node":"wave"},"interpolation":"linear","knots":[[0,0],[1,2]]}
        },"surface":{"op":"open_pbr_surface"}}))
        .unwrap();
        let values = graph.constants("materials.m.graph", &Table::new()).unwrap();
        for (key, value) in [
            ("odd", -0.125),
            ("fraction", 0.),
            ("zero", 1.),
            ("snap", -2.),
            ("modulo", -1.),
            ("wave", 0.25),
            ("low", 1.5),
            ("high", 2.),
            ("r", 0.5),
        ] {
            assert_eq!(values[key], Input::Number(value), "{key}");
        }
    }

    #[test]
    fn fold_chains_again_after_edits() {
        let mut graph:Graph=serde_json::from_value(json!({"nodes":{
            "t":{"op":"divide","in1":1,"in2":4},
            "paint":{"op":"ramp","in":{"node":"t"},"knots":[[0,[1,0,0]],[1,[0,0,1]]]},
            "grain":{"op":"noise3d","scale":{"node":"t"}}
        },"surface":{"op":"open_pbr_surface","base_color":{"node":"paint"},"specular_roughness":{"node":"grain"}}})).unwrap();
        for (x, want) in [
            (1., vec![0.75, 0., 0.25]),
            (6., vec![0., 0., 1.]),
            (-1., vec![1., 0., 0.]),
        ] {
            graph
                .nodes
                .get_mut("t")
                .unwrap()
                .ports
                .insert("in1".into(), Port::Literal(Input::Number(x)));
            let values = graph.constants("materials.m.graph", &Table::new()).unwrap();
            assert_eq!(values["paint"], Input::Vector(want));
            assert!(!values.contains_key("grain"));
        }
    }

    #[test]
    fn invalid_constant_names_its_node() {
        let graph: Graph =
            serde_json::from_value(json!({"nodes":{"bad":{"op":"divide","in1":1,"in2":0}},
            "surface":{"op":"open_pbr_surface"}}))
            .unwrap();
        assert!(
            graph
                .validate("materials.m.graph", &Table::new())
                .unwrap_err()
                .contains("materials.m.graph.nodes.bad")
        );
    }
}
