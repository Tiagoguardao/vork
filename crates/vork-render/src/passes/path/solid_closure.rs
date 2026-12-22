//! Topology and authoring diagnostics for one dielectric mesh, across material ranges.
use super::{BoundaryRange, BoundaryRangeKey};
use crate::install::Draw;
use glam::{DVec3, Vec3};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::hash::Hash;
use std::sync::{Arc, OnceLock};

type Welds = HashMap<usize, OnceLock<Vec<[u32; 3]>>>;

#[derive(Clone, Copy, Default)]
pub(crate) struct OpenEdges {
    pub count: usize,
    pub samples: [[[f32; 3]; 2]; 3],
}

impl OpenEdges {
    pub fn merge(&mut self, other: Self) {
        let start = self.count.min(self.samples.len());
        let n = other.count.min(self.samples.len() - start);
        self.samples[start..start + n].copy_from_slice(&other.samples[..n]);
        self.count += other.count;
    }
}

#[derive(Default)]
pub(crate) struct GlassIssues {
    pub open: Option<OpenEdges>,
    pub ambiguous_edge: Option<(u32, [[f32; 3]; 2])>,
    pub cavity_unverified: bool,
    pub inverted_at: Option<[f32; 3]>,
}

#[derive(Clone, Default)]
pub(crate) struct SolidClosure {
    pub closed: bool,
    pub missing_ranges: bool,
    issues: Option<Arc<BTreeMap<BoundaryRangeKey, Vec<Arc<GlassIssues>>>>>,
}

impl SolidClosure {
    pub(crate) fn has_issues(&self) -> bool {
        self.issues.is_some()
    }
    pub(crate) fn issues_on(&self, draw: &Draw) -> Option<&Vec<Arc<GlassIssues>>> {
        self.issues
            .as_ref()?
            .get(&BoundaryRange::for_draw(draw, false)?.key())
    }
}

struct Face {
    triangle: usize,
    range: usize,
}

struct Shell {
    faces: Vec<usize>,
    ranges: BTreeSet<usize>,
    origin: DVec3,
    lo: Vec3,
    hi: Vec3,
    volume6: f64,
    closed: bool,
    ambiguous_edge: Option<(u32, [[f32; 3]; 2])>,
    open: Vec<usize>,
    openings: usize,
}

fn root(parents: &mut [usize], mut i: usize) -> usize {
    while parents[i] != i {
        parents[i] = parents[parents[i]];
        i = parents[i];
    }
    i
}

fn analyze<K: Ord + Copy + Hash>(
    ranges: &[BoundaryRange<'_>],
    key: impl Fn(usize, usize, u32) -> K,
    preserve: Option<&mut Vec<Vec<bool>>>,
) -> SolidClosure {
    let mut parents = Vec::new();
    let mut faces = Vec::new();
    // First incident triangle corner, incidence count and directed balance.
    let mut edges = HashMap::<[K; 2], (usize, u32, i32)>::new();
    let mut closed = true;
    for (range_id, range) in ranges.iter().enumerate() {
        for (triangle, tri) in range.triangles().enumerate() {
            let keys = tri.map(|i| key(range_id, triangle, i));
            let Some(face_edges) = crate::geometry::triangle_edges(keys) else {
                closed = false;
                continue;
            };
            let face = faces.len();
            parents.push(face);
            faces.push(Face {
                triangle,
                range: range_id,
            });
            for (i, (edge, winding)) in face_edges.into_iter().enumerate() {
                let entry = edges.entry(edge).or_insert((3 * face + i, 0, 0));
                if entry.1 != 0 {
                    let left = root(&mut parents, face);
                    let right = root(&mut parents, entry.0 / 3);
                    parents[left] = right;
                }
                entry.1 += 1;
                entry.2 += winding;
            }
        }
    }
    closed &= edges
        .values()
        .all(|&(_, count, balance)| (count, balance) == (2, 0));
    // Weld attribute splits only in components with unresolved indexed edges.
    // Authored, independently closed shells may touch at identical positions.
    if let Some(preserve) = preserve
        && !closed
    {
        let mut sealed = vec![true; faces.len()];
        for &(corner, count, balance) in edges.values() {
            if (count, balance) != (2, 0) {
                sealed[root(&mut parents, corner / 3)] = false;
            }
        }
        for (id, face) in faces.iter().enumerate() {
            if sealed[root(&mut parents, id)] {
                if preserve.is_empty() {
                    preserve.extend(ranges.iter().map(|r| vec![false; (r.end - r.start) / 3]));
                }
                preserve[face.range][face.triangle] = true;
            }
        }
        return SolidClosure::default();
    }
    let positions = |face: &Face| {
        let r = &ranges[face.range];
        let start = r.start + face.triangle * 3;
        [0, 1, 2].map(|k| r.position(r.geometry.indices[start + k]))
    };
    let mut shells = BTreeMap::new();
    for (id, face) in faces.iter().enumerate() {
        let component = root(&mut parents, id);
        parents[id] = component;
        let points = positions(face).map(Vec3::from_array);
        let shell = shells.entry(component).or_insert_with(|| Shell {
            faces: Vec::new(),
            ranges: BTreeSet::new(),
            origin: points[0].as_dvec3(),
            lo: points[0],
            hi: points[0],
            volume6: 0.,
            closed: true,
            ambiguous_edge: None,
            open: Vec::new(),
            openings: 0,
        });
        shell.faces.push(id);
        shell.ranges.insert(face.range);
        let [a, b, c] = points.map(|p| {
            shell.lo = shell.lo.min(p);
            shell.hi = shell.hi.max(p);
            p.as_dvec3() - shell.origin
        });
        shell.volume6 += a.dot(b.cross(c));
    }
    for (_, (corner, count, balance)) in edges {
        let (id, edge) = (corner / 3, corner % 3);
        if (count, balance) == (2, 0) {
            continue;
        }
        let shell = shells.get_mut(&parents[id]).unwrap();
        shell.closed = false;
        let points = positions(&faces[id]);
        let ends = [points[edge], points[(edge + 1) % 3]];
        if count == 1 {
            shell.openings += 1;
            // Retain the earliest examples in authored order, preferring
            // glass faces over opaque trim regardless of hash iteration order.
            let rank = |c: usize| (!ranges[faces[c / 3].range].transmitting, c);
            let slot = shell.open.partition_point(|&c| rank(c) < rank(corner));
            if slot < 3 {
                shell.open.insert(slot, corner);
                shell.open.truncate(3);
            }
        } else {
            shell.ambiguous_edge.get_or_insert((count, ends));
        }
    }
    // Only a closed component that actually carries transmission can be
    // another glass wall. Opaque faces may still complete a mixed shell.
    let stable_glass = |s: &Shell| {
        s.ranges
            .iter()
            .any(|&i| ranges[i].transmitting || ranges[i].possible_glass)
            && s.ranges.iter().all(|&i| ranges[i].static_for_diagnostics)
    };
    let mut glass: Vec<_> = shells
        .values()
        .filter(|s| s.closed && stable_glass(s))
        .collect();
    let nesting = (glass.iter().any(|s| s.volume6 < 0.) && glass.iter().any(|s| s.volume6 > 0.))
        .then(|| ShellIndex::build(&mut glass));
    // Bound optional cavity proofs across the mesh, including overlapping bounds.
    // When proof is inconclusive, report the authored orientation with cavity guidance.
    let mut budget = faces.len().saturating_mul(64);
    // An excluded glass range can be an enclosing wall. Never diagnose a
    // definite inversion from a partial set of dielectric boundaries.
    let incomplete_glass = shells
        .values()
        .any(|s| s.ranges.iter().any(|&i| ranges[i].transmitting) && !stable_glass(s));
    let mut issues = BTreeMap::<_, Vec<Arc<GlassIssues>>>::new();
    for shell in shells.values().filter(|s| {
        s.ranges.iter().any(|&i| ranges[i].transmitting)
            && s.ranges
                .iter()
                .all(|&i| ranges[i].static_for_diagnostics || ranges[i].authored_mesh)
    }) {
        let inward = shell.closed && shell.volume6 < 0.;
        let winding = if incomplete_glass {
            None
        } else if inward && let Some(index) = &nesting {
            index.winding(shell, &glass, &mut budget, &|id| positions(&faces[id]))
        } else {
            Some(0)
        };
        let inverted = inward && winding != Some(1);
        if !inverted && shell.open.is_empty() && shell.ambiguous_edge.is_none() {
            continue;
        }
        let issue = Arc::new(GlassIssues {
            open: (!shell.open.is_empty()).then(|| {
                let mut edges = OpenEdges {
                    count: shell.openings,
                    ..Default::default()
                };
                for (sample, &corner) in edges.samples.iter_mut().zip(&shell.open) {
                    let p = positions(&faces[corner / 3]);
                    *sample = [p[corner % 3], p[(corner + 1) % 3]];
                }
                edges
            }),
            ambiguous_edge: shell.ambiguous_edge,
            cavity_unverified: winding.is_none(),
            inverted_at: inverted.then(|| shell.origin.as_vec3().to_array()),
        });
        for &range in &shell.ranges {
            issues
                .entry(ranges[range].key())
                .or_default()
                .push(issue.clone());
        }
    }
    SolidClosure {
        closed,
        missing_ranges: false,
        issues: (!issues.is_empty()).then(|| Arc::new(issues)),
    }
}

/// A bounds hierarchy over glass shells. Only shells whose bounds enclose
/// the entire query shell can contain it.
struct ShellIndex {
    lo: Vec3,
    hi: Vec3,
    children: Option<Box<[ShellIndex; 2]>>,
}
impl ShellIndex {
    fn build(shells: &mut [&Shell]) -> Self {
        let lo = shells
            .iter()
            .fold(Vec3::splat(f32::INFINITY), |v, s| v.min(s.lo));
        let hi = shells
            .iter()
            .fold(Vec3::splat(f32::NEG_INFINITY), |v, s| v.max(s.hi));
        let children = (shells.len() > 4).then(|| {
            let extent = hi.as_dvec3() - lo.as_dvec3();
            let axis = if extent.x >= extent.y && extent.x >= extent.z {
                0
            } else if extent.y >= extent.z {
                1
            } else {
                2
            };
            let mid = shells.len() / 2;
            let center = |s: &Shell| f64::from(s.lo[axis]) + f64::from(s.hi[axis]);
            shells.select_nth_unstable_by(mid, |a, b| center(a).total_cmp(&center(b)));
            let (left, right) = shells.split_at_mut(mid);
            Box::new([Self::build(left), Self::build(right)])
        });
        Self { lo, hi, children }
    }
    fn winding(
        &self,
        query: &Shell,
        shells: &[&Shell],
        budget: &mut usize,
        triangle: &impl Fn(usize) -> [[f32; 3]; 3],
    ) -> Option<i64> {
        *budget = budget.checked_sub(1)?;
        if self.lo.cmpgt(query.hi).any() || self.hi.cmplt(query.lo).any() {
            return Some(0);
        }
        if let Some(children) = &self.children {
            let (left, right) = shells.split_at(shells.len() / 2);
            return Some(
                children[0].winding(query, left, budget, triangle)?
                    + children[1].winding(query, right, budget, triangle)?,
            );
        }
        let mut total = 0;
        for &other in shells {
            if std::ptr::eq(other, query)
                || other.lo.cmpgt(query.hi).any()
                || other.hi.cmplt(query.lo).any()
            {
                continue;
            }
            let contains_query = other.lo.cmple(query.lo).all() && other.hi.cmpge(query.hi).all();
            let (inner, outer) = if contains_query {
                (query, other)
            } else {
                (other, query)
            };
            let center = (inner.lo.as_dvec3() + inner.hi.as_dvec3()) * 0.5;
            let radius = (inner.hi.as_dvec3() - center).length();
            *budget = budget.checked_sub(outer.faces.len())?;
            // Prove that the connected query wall cannot cross any face
            // before using a single point to classify the whole wall.
            for &id in &outer.faces {
                let tri = triangle(id).map(|p| Vec3::from_array(p).as_dvec3());
                if crate::mesh_obstruction::clears_emitter(
                    center,
                    tri,
                    glam::DMat4::IDENTITY,
                    radius,
                ) {
                    continue;
                }
                let [a, b, c] = tri;
                let normal = (b - a).cross(c - a);
                // Project the inner bounds onto the face normal. A finely
                // tessellated flat wall still takes constant work per triangle.
                let half = inner.hi.as_dvec3() - center;
                if normal.dot(center - a).abs() > normal.abs().dot(half) {
                    continue;
                }
                *budget = budget.checked_sub(inner.faces.len())?;
                let side = normal.dot(inner.origin - a).signum();
                if !inner.faces.iter().all(|&face| {
                    triangle(face)
                        .into_iter()
                        .all(|p| normal.dot(Vec3::from_array(p).as_dvec3() - a) * side > 0.)
                }) {
                    return None;
                }
            }
            if !contains_query {
                continue;
            }
            // The oriented solid angle of a closed surface sums to 4π
            // per turn. No ray direction can graze a shared edge or vertex.
            let mut angle = 0.;
            for &id in &other.faces {
                let [a, b, c] = triangle(id)
                    .map(|p| (Vec3::from_array(p).as_dvec3() - query.origin).normalize());
                angle += 2. * a.dot(b.cross(c)).atan2(1. + a.dot(b) + b.dot(c) + c.dot(a));
            }
            total += (angle / (2. * std::f64::consts::TAU)).round() as i64;
        }
        Some(total)
    }
}

pub(super) fn boundary_closure(ranges: &[BoundaryRange<'_>], welds: &Welds) -> SolidClosure {
    let mut result = if ranges.iter().any(|r| r.unknown) {
        // A displaced or variable draw cannot certify transport. Only
        // inspect the base topology once, for the authoring diagnostics.
        SolidClosure::default()
    } else {
        closure_for_ranges(ranges, welds)
    };
    if ranges.iter().any(|r| r.transmitting)
        && ranges.iter().any(|r| r.deform)
        && ranges
            .iter()
            .any(|r| r.transmitting && (r.static_for_diagnostics || r.authored_mesh))
    {
        // An unrelated moving or displaced draw defeats the transport proof.
        // Keep its authored connectivity, and diagnose the base mesh wherever its positions are available.
        let mut rigid = ranges.to_vec();
        for r in &mut rigid {
            r.deform = false;
        }
        result.issues = closure_for_ranges(&rigid, welds).issues;
    }
    result
}

fn closure_for_ranges(ranges: &[BoundaryRange<'_>], welds: &Welds) -> SolidClosure {
    let diagnose = ranges.iter().any(|r| r.transmitting) && !ranges.iter().any(|r| r.deform);
    // Dynamic boundaries and render-only transmission candidates need only
    // the original closure proof, with local u32 indices one geometry at a time.
    let mut preserve = Vec::new();
    let indices = if !diagnose {
        let closed = ranges
            .chunk_by(|a, b| std::ptr::eq(a.geometry, b.geometry))
            .all(|group| super::closed_edges(group.iter().flat_map(BoundaryRange::triangles)));
        SolidClosure {
            closed,
            missing_ranges: false,
            issues: None,
        }
    } else if ranges
        .iter()
        .all(|r| std::ptr::eq(r.geometry, ranges[0].geometry))
    {
        analyze(ranges, |_, _, i| i, Some(&mut preserve))
    } else {
        analyze(
            ranges,
            |r, _, i| (ranges[r].key().0, i),
            Some(&mut preserve),
        )
    };
    if indices.closed {
        return indices;
    }
    // Resolve the shared position table once per range, outside the corner loop.
    let positions: Vec<&[[u32; 3]]> = ranges
        .iter()
        .map(|range| {
            if range.deform {
                return &[][..];
            }
            welds[&range.weld_address()]
                .get_or_init(|| {
                    (0..range.geometry.vertices.len())
                        .map(|i| crate::geometry::weld_key(range.position(i as u32)))
                        .collect()
                })
                .as_slice()
        })
        .collect();
    if diagnose && preserve.is_empty() {
        return analyze(ranges, |r, _, i| positions[r][i as usize], None);
    }
    let issues = if diagnose {
        analyze(
            ranges,
            |r, tri, i| {
                let address = ranges[r].key().0;
                if preserve[r][tri] {
                    (address, [i, 0, 0])
                } else {
                    (0, positions[r][i as usize])
                }
            },
            None,
        )
        .issues
    } else {
        None
    };
    // Transport retains its original globally welded closure criterion.
    let closed = super::closed_edges(ranges.iter().zip(&positions).flat_map(|(r, keys)| {
        r.triangles().map(move |tri| {
            tri.map(|i| {
                let address = r.key().0;
                if r.deform {
                    (address, [i, 0, 0])
                } else {
                    (0, keys[i as usize])
                }
            })
        })
    }));
    SolidClosure {
        closed,
        issues,
        missing_ranges: false,
    }
}
