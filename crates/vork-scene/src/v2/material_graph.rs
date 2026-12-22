//! Dependency ordering for named nodes and live storage for the folded graph.
use std::collections::BTreeMap;

pub struct Node<'a> {
    pub name: &'a str,
    /// (input port, local node name), in operation signature order.
    pub wires: Vec<(&'a str, &'a str)>,
}

/// Include disconnected components so that pruning cannot hide invalid wires.
pub fn dependency_order(path: &str, nodes: &[Node<'_>]) -> Result<Vec<usize>, String> {
    let mut names = BTreeMap::new();
    for (id, node) in nodes.iter().enumerate() {
        if names.insert(node.name, id).is_some() {
            return Err(format!("{path}.nodes.{}: duplicate node", node.name));
        }
    }
    let mut done = vec![false; nodes.len()];
    let mut active = vec![None; nodes.len()];
    let mut order = Vec::with_capacity(nodes.len());
    let mut stack = Vec::new();
    for root in 0..nodes.len() {
        if done[root] {
            continue;
        }
        stack.push((root, 0));
        active[root] = Some(0usize);
        while let Some(&mut (id, ref mut next)) = stack.last_mut() {
            let node = &nodes[id];
            let Some(&(port, target)) = node.wires.get(*next) else {
                done[id] = true;
                active[id] = None;
                order.push(id);
                stack.pop();
                continue;
            };
            *next += 1;
            let edge = || format!("{path}.nodes.{}.{port}.node", node.name);
            let Some(&child) = names.get(target) else {
                return Err(format!("{}: unknown node {target}", edge()));
            };
            if done[child] {
                continue;
            }
            if let Some(start) = active[child] {
                let cycle = stack[start..]
                    .iter()
                    .map(|&(i, _)| nodes[i].name)
                    .chain([target])
                    .collect::<Vec<_>>()
                    .join(" -> ");
                return Err(format!("{}: cycle {cycle}", edge()));
            }
            active[child] = Some(stack.len());
            stack.push((child, 0));
        }
    }
    Ok(order)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Storage {
    Vector,
    Scalar,
    Literal,
    Write,
}

pub struct Instruction<'a> {
    pub path: &'a str,
    pub sources: Vec<usize>,
    pub opcode: u16,
    pub payload: Vec<u32>,
    /// Closure writes consume operands without allocating a numeric value.
    pub storage: Storage,
}

#[derive(Debug)]
pub struct Layout {
    pub destinations: Vec<Option<u16>>,
    pub width: usize,
}

/// Input is already folded, shared and pruned. Each source names a prior
/// instruction. Keep destinations indexed by instruction even after reuse.
pub fn layout(code: &[Instruction<'_>]) -> Result<Layout, String> {
    let mut remaining = vec![0usize; code.len()];
    for (id, op) in code.iter().enumerate() {
        for &source in &op.sources {
            if source >= id || code[source].storage == Storage::Write {
                return Err(format!("{}: invalid numeric source {source}", op.path));
            }
            remaining[source] += 1;
        }
    }
    // Values below 32 address full registers. The next 128 addresses select
    // individual lanes. Higher addresses index immutable float4 payloads.
    let mut free = Vec::new();
    let mut partial = std::collections::BTreeSet::new();
    let mut masks = Vec::<u8>::new();
    let mut locations: Vec<Option<(usize, u8)>> = Vec::with_capacity(code.len());
    let mut destinations = Vec::with_capacity(code.len());
    let mut peak = "";
    let mut literal = 160usize;
    for (id, op) in code.iter().enumerate() {
        for &source in &op.sources {
            remaining[source] -= 1;
            if remaining[source] == 0
                && let Some((slot, mask)) = locations[source]
            {
                masks[slot] &= !mask;
                if masks[slot] == 0 {
                    partial.remove(&slot);
                    free.push(slot);
                } else {
                    partial.insert(slot);
                }
            }
        }
        let mut location = None;
        let dest = match op.storage {
            Storage::Write => None,
            Storage::Literal => {
                if literal >= u16::MAX as usize || op.payload.len() != 4 || !op.sources.is_empty() {
                    return Err(format!("{}: graph literal cannot be encoded", op.path));
                }
                literal += 1;
                Some((literal - 1) as u16)
            }
            kind => {
                let lane = kind == Storage::Scalar;
                let slot = if lane { partial.pop_first() } else { None }
                    .or_else(|| free.pop())
                    .unwrap_or_else(|| {
                        peak = op.path;
                        masks.push(0);
                        masks.len() - 1
                    });
                let component = masks[slot].trailing_ones() as usize;
                let mask = if lane { 1 << component } else { 15 };
                if remaining[id] > 0 {
                    masks[slot] |= mask;
                    location = Some((slot, mask));
                }
                if masks[slot] == 0 {
                    free.push(slot);
                } else if masks[slot] != 15 {
                    partial.insert(slot);
                }
                Some(if lane {
                    32 + 4 * slot + component
                } else {
                    slot
                } as u16)
            }
        };
        destinations.push(dest);
        locations.push(location);
    }
    let width = masks.len();
    if width > 32 {
        return Err(format!(
            "{peak}: graph needs {width} live float4 slots, maximum 32"
        ));
    }
    Ok(Layout {
        destinations,
        width,
    })
}

/// Version two uses word offsets relative to the payload. Extra source
/// indices precede the operation parameters as exact float32 values.
pub fn encode(code: &[Instruction<'_>]) -> Result<Vec<u32>, String> {
    let slots = layout(code)?;
    let count = u32::try_from(
        code.iter()
            .filter(|op| op.storage != Storage::Literal)
            .count(),
    )
    .map_err(|_| "too many graph instructions")?;
    let base = count
        .checked_mul(4)
        .and_then(|n| n.checked_add(4))
        .ok_or("graph records exceed 32-bit addressing")?;
    let mut words = vec![2, count, base, slots.width as u32];
    let mut payload: Vec<_> = code
        .iter()
        .filter(|op| op.storage == Storage::Literal)
        .flat_map(|op| op.payload.iter().copied())
        .collect();
    // A value consumed only by the next numeric record can stay in a
    // loop-carried local. Literal definitions emit no records. Writes run
    // in a separate loop, so their operands always use durable storage.
    let mut uses = vec![0usize; code.len()];
    for op in code {
        for &source in &op.sources {
            uses[source] += 1;
        }
    }
    let mut forwarded = vec![false; code.len()];
    let mut next: Option<&Instruction<'_>> = None;
    for (id, op) in code.iter().enumerate().rev() {
        if op.storage == Storage::Literal {
            continue;
        }
        forwarded[id] = uses[id] == 1
            && next.is_some_and(|consumer| {
                consumer.storage != Storage::Write
                    && consumer.sources.iter().take(3).any(|&src| src == id)
            });
        next = Some(op);
    }
    for (id, op) in code.iter().enumerate() {
        let destination = if forwarded[id] {
            Some(if op.storage == Storage::Scalar {
                161
            } else {
                160
            })
        } else {
            slots.destinations[id]
        };
        if op.storage == Storage::Literal {
            continue;
        }
        let arity = u16::try_from(op.sources.len())
            .map_err(|_| format!("{}: too many operands", op.path))?;
        let mut sources = op.sources.iter().map(|&id| {
            if forwarded[id] {
                u16::MAX
            } else {
                slots.destinations[id].expect("validated numeric source")
            }
        });
        let mut operands: [u16; 3] = std::array::from_fn(|_| sources.next().unwrap_or(u16::MAX));
        let mut dest = destination.unwrap_or(u16::MAX);
        let mut parameter = payload.len() as u32;
        // Arithmetic with no parameters has a spare word. Carry one
        // replicated literal there to avoid a dependent payload load.
        if destination.is_some() && op.payload.is_empty() && arity <= 3 {
            for (index, &source) in op.sources.iter().enumerate() {
                let literal = &code[source];
                if literal.storage == Storage::Literal
                    && literal.payload.iter().all(|&x| x == literal.payload[0])
                {
                    parameter = literal.payload[0];
                    operands[index] = u16::MAX;
                    dest |= 1 << (8 + index);
                    break;
                }
            }
        }
        let [a, b, c] = operands;
        let pair = |lo: u16, hi: u16| u32::from(lo) | (u32::from(hi) << 16);
        words.extend([pair(op.opcode, arity), pair(dest, a), pair(b, c), parameter]);
        payload.extend(sources.map(|slot| f32::from(slot).to_bits()));
        payload.extend_from_slice(&op.payload);
        if payload.len() > (u32::MAX - base) as usize {
            return Err(format!(
                "{}: graph payload exceeds 32-bit addressing",
                op.path
            ));
        }
    }
    words.extend(payload);
    Ok(words)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disconnected_cycle_names_closing_edge() {
        let mut nodes = [
            Node {
                name: "root",
                wires: vec![],
            },
            Node {
                name: "x",
                wires: vec![("in", "y")],
            },
            Node {
                name: "y",
                wires: vec![("fg", "x")],
            },
        ];
        let path = "materials.oak.graph";
        let err = dependency_order(path, &nodes).unwrap_err();
        assert!(err.contains("materials.oak.graph.nodes.y.fg.node"));
        assert!(err.contains("x -> y -> x"));
        nodes[2].wires[0].1 = "missing";
        assert!(
            dependency_order(path, &nodes)
                .unwrap_err()
                .contains("missing")
        );
        nodes[2].wires.clear();
        assert_eq!(dependency_order(path, &nodes).unwrap(), [0, 2, 1]);
    }

    fn value(sources: Vec<usize>) -> Instruction<'static> {
        Instruction {
            path: "graph.nodes.x",
            opcode: 1,
            payload: vec![],
            sources,
            storage: Storage::Vector,
        }
    }

    #[test]
    fn scalar_lanes_survive_neighbour_reuse_and_literals_need_no_scratch() {
        let scalar = |sources| Instruction {
            storage: Storage::Scalar,
            ..value(sources)
        };
        let code = [
            Instruction {
                storage: Storage::Literal,
                payload: vec![1f32.to_bits(); 4],
                ..value(vec![])
            },
            scalar(vec![0]),
            scalar(vec![0]),
            scalar(vec![1, 1]),
            value(vec![0]),
            Instruction {
                storage: Storage::Write,
                ..value(vec![2, 3, 4, 0])
            },
        ];
        let slots = layout(&code).unwrap();
        assert_eq!(slots.width, 2);
        assert_eq!(
            slots.destinations,
            [Some(160), Some(32), Some(33), Some(32), Some(1), None]
        );
        let words = encode(&code).unwrap();
        assert_eq!(&words[..4], &[2, 5, 24, 2]);
        assert_eq!(&words[24..28], &[1f32.to_bits(); 4]);
        assert_eq!(f32::from_bits(words[28]), 160.);
    }

    #[test]
    fn repeated_operand_released_once_and_closure_inputs_preserved() {
        let code = [
            value(vec![]),
            value(vec![]),
            value(vec![1, 1]),
            value(vec![]),
            Instruction {
                path: "graph.surface",
                opcode: 2,
                payload: vec![],
                sources: vec![0, 2, 3],
                storage: Storage::Write,
            },
        ];
        let slots = layout(&code).unwrap();
        assert_eq!(slots.width, 3);
        assert_eq!(
            slots.destinations,
            [Some(0), Some(1), Some(1), Some(2), None]
        );
    }

    #[test]
    fn limit_counts_live_values_including_extra_operands() {
        for width in [32, 33, 40] {
            let mut code = (0..width).map(|_| value(vec![])).collect::<Vec<_>>();
            code.push(value((0..width).collect()));
            let result = layout(&code);
            if width == 32 {
                assert_eq!(result.unwrap().width, width);
            } else {
                assert!(result.unwrap_err().contains(&width.to_string()));
            }
        }
    }

    #[test]
    fn forward_only_to_the_next_numeric_record_across_literals() {
        let code = [
            Instruction {
                storage: Storage::Scalar,
                ..value(vec![])
            },
            Instruction {
                storage: Storage::Literal,
                payload: vec![0; 4],
                ..value(vec![])
            },
            value(vec![1, 0]),
            value(vec![2, 2]),
            Instruction {
                storage: Storage::Write,
                ..value(vec![3])
            },
        ];
        let words = encode(&code).unwrap();
        assert_eq!(words[5] & 65535, 161);
        assert_eq!(words[10] & 65535, 65535);
        assert!(words[9] & 255 < 32);
        assert_eq!(words[9] & 0xff00, 0x100);
        assert_eq!(words[11], 0);
        assert!(words[13] & 65535 < 32);
        assert_eq!(words[17] >> 16, words[13] & 65535);
    }

    #[test]
    fn extra_sources_precede_parameters_and_reuse_their_slot() {
        let mut last = value(vec![0, 1, 2, 3, 3]);
        last.payload = vec![9];
        let mut first = value(vec![]);
        first.payload = vec![7];
        let code = [first, value(vec![]), value(vec![]), value(vec![]), last];
        let words = encode(&code).unwrap();
        assert_eq!(&words[..4], &[2, 5, 24, 4]);
        assert_eq!(&words[20..24], &[1 | (5 << 16), 3, 1 | (2 << 16), 1]);
        assert_eq!(&words[24..], &[7, 3f32.to_bits(), 3f32.to_bits(), 9]);
    }
}

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Graph {
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub nodes: BTreeMap<String, Operation>,
    pub surface: Surface,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum Surface {
    Named(Wire),
    Inline(Operation),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Wire {
    pub node: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Operation {
    pub op: String,
    #[serde(flatten)]
    pub ports: BTreeMap<String, Port>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum Port {
    Wire(Wire),
    Knots(#[serde(deserialize_with = "super::numeric")] Vec<(f32, Stop)>),
    Literal(super::material::Input),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum Stop {
    Scalar(#[serde(deserialize_with = "super::numeric")] f32),
    Color(#[serde(deserialize_with = "super::numeric")] [f32; 3]),
}

impl Operation {
    fn wires(&self) -> impl Iterator<Item = (&str, &str)> {
        self.ports.iter().filter_map(|(port, value)| match value {
            Port::Wire(w) => Some((port.as_str(), w.node.as_str())),
            _ => None,
        })
    }
}

impl Graph {
    /// Walk only the surface dependencies for source capture and installation.
    /// Admission checks disconnected components separately.
    pub fn dependencies(&self) -> impl Iterator<Item = &Operation> {
        let mut seen = std::collections::BTreeSet::new();
        let mut pending = Vec::new();
        match &self.surface {
            Surface::Inline(op) => pending.push(op),
            Surface::Named(w) => pending.extend(self.nodes.get(&w.node)),
        }
        std::iter::from_fn(move || {
            let op = pending.pop()?;
            for (_, name) in op.wires() {
                if seen.insert(name) {
                    pending.extend(self.nodes.get(name));
                }
            }
            Some(op)
        })
    }

    /// Validate references before resolving operation signatures. The inline
    /// terminal cannot be referenced by other nodes and always comes last.
    pub fn ordered<'a>(&'a self, path: &str) -> Result<Vec<(&'a str, &'a Operation)>, String> {
        let nodes: Vec<_> = self
            .nodes
            .iter()
            .map(|(name, op)| Node {
                name,
                wires: op.wires().collect(),
            })
            .collect();
        let ops: Vec<_> = self
            .nodes
            .iter()
            .map(|(name, op)| (name.as_str(), op))
            .collect();
        let mut result: Vec<_> = dependency_order(path, &nodes)?
            .into_iter()
            .map(|id| ops[id])
            .collect();
        match &self.surface {
            Surface::Named(w) => {
                if !self.nodes.contains_key(&w.node) {
                    return Err(format!("{path}.surface.node: unknown node {}", w.node));
                }
            }
            Surface::Inline(op) => {
                for (port, target) in op.wires() {
                    if !self.nodes.contains_key(target) {
                        return Err(format!("{path}.surface.{port}.node: unknown node {target}"));
                    }
                }
                result.push(("", op));
            }
        }
        Ok(result)
    }
}

#[cfg(test)]
mod authoring_tests {
    use super::*;
    #[cfg(vork_private_tests)]
    include!("material_graph_design_tests_private.rs");

    #[test]
    fn root_references_are_local() {
        for (root, port) in [
            (r#"{"node":"lost"}"#, "surface.node"),
            (
                r#"{"op":"open_pbr_surface","base_color":{"node":"lost"}}"#,
                "surface.base_color.node",
            ),
        ] {
            let graph: Graph = serde_json::from_str(&format!(r#"{{"surface":{root}}}"#)).unwrap();
            let err = graph.ordered("materials.paint.graph").unwrap_err();
            assert!(err.contains(&format!("materials.paint.graph.{port}")));
        }
    }
}

/// Numeric operations are pure in a particular shading context. Context
/// identities distinguish the centre and neighbouring samples of a bump
/// evaluation, including the normal and image gradients at that sample.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
pub enum NumericType {
    Float,
    Vector2,
    Vector3,
    Color3,
}

#[derive(Default)]
pub struct Builder<'a> {
    code: Vec<Instruction<'a>>,
    shared: BTreeMap<Expression, usize>,
}

#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct Expression {
    context: usize,
    ty: NumericType,
    opcode: u16,
    sources: Vec<usize>,
    payload: Vec<u32>,
}

impl<'a> Builder<'a> {
    pub fn value(
        &mut self,
        path: &'a str,
        context: usize,
        ty: NumericType,
        opcode: u16,
        sources: Vec<usize>,
        payload: Vec<u32>,
    ) -> Result<usize, String> {
        self.check_sources(path, &sources)?;
        let expression = Expression {
            context,
            ty,
            opcode,
            sources,
            payload,
        };
        let entry = self.shared.entry(expression);
        Ok(*entry.or_insert_with_key(|expr| {
            let id = self.code.len();
            self.code.push(Instruction {
                path,
                opcode,
                sources: expr.sources.clone(),
                payload: expr.payload.clone(),
                storage: if ty == NumericType::Float {
                    Storage::Scalar
                } else {
                    Storage::Vector
                },
            });
            id
        }))
    }

    fn check_sources(&self, path: &str, sources: &[usize]) -> Result<(), String> {
        for id in sources {
            if !self
                .code
                .get(*id)
                .is_some_and(|op| op.storage != Storage::Write)
            {
                return Err(format!("{path}: invalid numeric source {id}"));
            }
        }
        Ok(())
    }

    /// Emit only writes belonging to the selected surface after folding.
    pub fn write(
        &mut self,
        path: &'a str,
        opcode: u16,
        sources: Vec<usize>,
        payload: Vec<u32>,
    ) -> Result<(), String> {
        self.check_sources(path, &sources)?;
        self.code.push(Instruction {
            path,
            opcode,
            sources,
            payload,
            storage: Storage::Write,
        });
        Ok(())
    }

    pub fn finish(self) -> Vec<Instruction<'a>> {
        // Reverse dependency order visits all uses before their producer.
        let mut live = vec![false; self.code.len()];
        for (id, op) in self.code.iter().enumerate().rev() {
            if op.storage == Storage::Write || live[id] {
                live[id] = true;
                for &source in &op.sources {
                    live[source] = true;
                }
            }
        }
        let mut ids = vec![0; live.len()];
        let mut result = Vec::new();
        // Writes cannot feed numeric operations. Schedule them last so the
        // evaluator constructs closures after the arithmetic loop, and the
        // allocator keeps their varying operands live through that boundary.
        let mut terminals = Vec::new();
        for (id, mut op) in self.code.into_iter().enumerate() {
            if live[id] {
                ids[id] = result.len();
                for source in &mut op.sources {
                    *source = ids[*source];
                }
                if op.storage == Storage::Write {
                    terminals.push(op);
                } else {
                    result.push(op);
                }
            }
        }
        result.extend(terminals);
        result
    }
}

#[test]
fn share_by_context_and_type_then_prune_orphans() {
    use NumericType::*;
    let mut b = Builder::default();
    let unused = b.value("dead", 0, Float, 1, vec![], vec![42]).unwrap();
    b.value("dead2", 0, Float, 2, vec![unused], vec![]).unwrap();
    let x = b.value("x", 0, Color3, 3, vec![], vec![]).unwrap();
    let same = b.value("same", 0, Color3, 3, vec![], vec![]).unwrap();
    let dx = b.value("dx", 1, Color3, 3, vec![], vec![]).unwrap();
    let v = b.value("v", 0, Vector3, 3, vec![], vec![]).unwrap();
    b.write("surface", 4, vec![x, same, dx, v], vec![]).unwrap();
    let code = b.finish();
    assert_eq!(code.last().unwrap().sources, [0, 0, 1, 2]);
    assert_eq!(layout(&code).unwrap().width, 3);
}
mod check;
mod fold;
mod lower;
pub use lower::{Program, Resource};
