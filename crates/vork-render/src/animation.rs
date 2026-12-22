//! Immutable glTF tracks; only poses and morph weights are sampled per frame.
use super::*;
#[cfg(test)]
use glam::Quat;
use std::borrow::Cow;
use std::sync::Arc;
mod tracks;
mod retarget;
pub(crate) mod fk;
pub(crate) mod ik;
pub(crate) mod style;
use tracks::Combine;
use tracks::{Curve, Interpolation};
pub(crate) use tracks::{blend, fold_material_inputs, fold_material_inputs_in,ClockNode,MaterialBinding, NodeTracks, Plan, Sample, Samples, BindingPlan, Gain, GainTile, SoundClock, SoundScratch, SoundPlan};
pub(crate) use tracks::Combine as BlendKind;
pub(crate) use tracks::numeric_buffer;

pub(crate) fn seed_morph_weights(scene: &vork_scene::Scene, nodes: &mut [EvalNode]) {
    for node in nodes {
        if let vork_scene::NodeKind::Mesh { geometry, morph_weights, .. } = &mut node.node.kind
            && let Some(geometry) = scene.geometry.get(geometry.as_str())
        {
            for name in geometry.morphs.keys() {
                morph_weights.entry(name.clone()).or_insert(0.);
            }
        }
    }
}

/// Per node: its parent, its canonical bind locals, its rest morph weights,
/// and the exact local matrix its channels cannot express (see `fk`).
type BindNodes = Vec<(Option<usize>, vork_scene::Transform, Vec<f32>, Option<Mat4>)>;
type SkinBindings = Vec<Vec<(usize, Mat4)>>;
type ClipFile = (gltf::Document, Vec<gltf::buffer::Data>);
#[derive(Default)]
pub(super) struct SourceCache {
    inputs: crate::asset_revision::SourceFiles,
    binds: std::collections::HashMap<String, (Arc<BindNodes>, Arc<SkinBindings>)>,
    clips: std::collections::HashMap<(String, Option<PathBuf>, usize, bool), Arc<Vec<Track>>>,
    files: std::collections::HashMap<PathBuf, Arc<ClipFile>>,
}

impl SourceCache {
    pub(super) fn new(inputs: crate::asset_revision::SourceFiles) -> Self {
        Self { inputs, ..Default::default() }
    }
}

#[derive(Clone)]
pub(super) struct Asset {
    fbx: bool,
    rig: Vec<ik::Record>,
    pub(crate) owner: usize,
    retargets: std::collections::BTreeMap<usize, Arc<retarget::Map>>,
    layers: Arc<Vec<Layer>>,
    native: Option<(Arc<Plan>, usize)>,
    native_asset: Option<usize>,
    pub active: bool,
    /// Immutable install-time pose for assets without animation.
    bind_pose: Option<Arc<Pose>>,
    nodes: Arc<BindNodes>,
    visibility: Vec<vork_scene::Visibility>,
    skins: Arc<SkinBindings>,
}
/// One clip layer of the scene plan, by plan layer index, and its decoded channels.
struct Layer {
    layer: usize,
    tracks: Arc<Vec<Track>>,
}
struct Track {
    node: usize,
    property: gltf::animation::Property,
    curve: Arc<Curve>,
}
pub(super) struct Pose {
    pub collapsed: Vec<bool>,
    /// Affine worlds W, relative to the asset node (see `fk`).
    pub worlds: Vec<Mat4>,
    pub weights: Vec<Vec<f32>>,
    pub visibility: Vec<u32>,
}
pub(super) fn rest_weights<'a>(node: &gltf::Node<'a>) -> Cow<'a, [f32]> {
    let Some(mesh) = node.mesh() else {
        return Cow::Borrowed(&[]);
    };
    let count = mesh.primitives().next().map_or(0, |p| p.morph_targets().len());
    let defaults = node.weights().or_else(|| mesh.weights()).unwrap_or(&[]);
    if let Some(weights) = defaults.get(..count) {
        return Cow::Borrowed(weights);
    }
    let mut weights = defaults.to_vec();
    weights.resize(count, 0.);
    Cow::Owned(weights)
}

fn clip_node_indices(doc: &gltf::Document, fbx: bool) -> std::collections::HashMap<std::borrow::Cow<'_, str>, Option<usize>> {
    let mut nodes = std::collections::HashMap::new();
    for node in doc.nodes() {
        if let Some(name) = crate::import::identity::clip_node_name(node.name(), fbx) {
            nodes.entry(name).and_modify(|index| *index = None).or_insert(Some(node.index()));
        }
    }
    nodes
}

impl Asset {
    /// Bind and clip data for one asset node; `clips` are the plan's clip layers
    /// that target it, by layer index. Templates share decoded bindings and tracks.
    pub fn cached(
        doc: &gltf::Document,
        buffers: &[gltf::buffer::Data],
        clips: &[(usize, &vork_scene::Clip)],
        base: &Path,
        source_key: &str,
        cache: &mut SourceCache,
    ) -> Result<Self> {
        let nodes: Arc<BindNodes> = if let Some((nodes, _)) = cache.binds.get(source_key) {
            Arc::clone(nodes)
        } else {
            let mut nodes: Vec<_> = doc
                .nodes()
                .map(|n| {
                    let imported = fk::gltf_local(&n);
                    (None, imported.local, rest_weights(&n).into_owned(), imported.exact)
                })
                .collect();
            for n in doc.nodes() {
                for c in n.children() {
                    nodes[c.index()].0 = Some(n.index());
                }
            }
            Arc::new(nodes)
        };
        let mut layers = Vec::new();
        let mut retargets = std::collections::BTreeMap::new();
        for &(index, clip) in clips {
            let external_path = clip.file.as_ref().map(|p| base.join(p));
            let external = external_path
                .as_ref()
                .map(|path| {
                    if let Some(file) = cache.files.get(path) {
                        return Ok(Arc::clone(file));
                    }
                    // Parse an external clip file once, even when its clips/playbacks differ.
                    let gltf = if crate::import::usd::is_file(path) {
                        crate::import::open_published(path, Some(&cache.inputs))
                    } else {
                        crate::import::open_with(path, || cache.inputs.source(path).open_regular())
                    }
                        .with_context(|| format!("load clip {}", path.display()))?;
                    let buffers = crate::import::buffers_in(&gltf.document, path.parent(), gltf.blob, &cache.inputs)?;
                    let file = Arc::new((gltf.document, buffers));
                    cache.files.insert(path.clone(), Arc::clone(&file));
                    Ok::<_, anyhow::Error>(file)
                })
                .transpose()?;
            let (source_doc, buffers) = external
                .as_deref()
                .map_or((doc, buffers), |(d, b)| (d, b.as_slice()));
            let count = source_doc.animations().len();
            let selected = if let Some(name) = &clip.name {
                ensure!(count > 0, "clip.name {name:?}: asset has no clips");
                let matches = source_doc
                    .animations()
                    .filter(|a| a.name() == Some(name))
                    .count();
                ensure!(
                    matches > 0,
                    "{}",
                    ::vork_scene::v2::diagnostics::unknown(
                        "animation clip",
                        name,
                        source_doc.animations().filter_map(|a| a.name())
                    )
                );
                ensure!(
                    matches == 1,
                    "animation clip name {name:?} is ambiguous ({matches} matches); select clip.index"
                );
                source_doc.animations().find(|a| a.name() == Some(name))
            } else {
                let index = clip.index.unwrap_or(0) as usize;
                ensure!(count > 0, "clip.index {index}: asset has no clips");
                ensure!(
                    index < count,
                    "clip.index {index} does not exist; asset has {count} clips (indices 0..{count})"
                );
                source_doc.animations().nth(index)
            };
            let external_fbx = external_path.as_deref().is_some_and(crate::import::fbx::is_file);
            let mapped = clip.retarget.is_some();
            if let Some(record) = &clip.retarget {
                let target_fbx = crate::import::fbx::is_file(source_key.as_ref());
                let map = retarget::Map::bind(record, source_doc, if external.is_some() {external_fbx} else {target_fbx}, doc, target_fbx)
                    .with_context(|| match &clip.file {
                        Some(file) => format!("clip retarget from {file:?} onto {:?}", clip.target),
                        None => format!("clip retarget on {:?}", clip.target),
                    })?;
                retargets.insert(index, Arc::new(map));
            }
            let clip = selected.expect("clip selection was checked");
            let clip_key = (source_key.to_owned(), external_path, clip.index(), mapped);
            if let Some(tracks) = cache.clips.get(&clip_key) {
                layers.push(Layer {
                    layer: index,
                    tracks: Arc::clone(tracks),
                });
                continue;
            }
            let names = external.as_ref().filter(|_| !mapped).map(|_| (
                clip_node_indices(source_doc, external_fbx),
                clip_node_indices(doc, crate::import::fbx::is_file(source_key.as_ref())),
            ));
            let mut tracks = Vec::new();
            for c in clip.channels() {
                if mapped && c.target().property() == gltf::animation::Property::MorphTargetWeights { continue; }
                let target = if let Some((sources, targets)) = &names {
                    let name = crate::import::identity::clip_node_name(c.target().node().name(), external_fbx)
                        .context("external animation target needs a node name")?;
                    ensure!(sources.get(&name).copied().flatten().is_some(), "ambiguous external animation node {name}");
                    targets.get(&name).copied().flatten().with_context(||
                        format!("external animation target {name} must match exactly one named node")
                    )?
                } else {
                    c.target().node().index()
                };
                if !mapped && c.target().property() != gltf::animation::Property::MorphTargetWeights && nodes[target].3.is_some() {
                    anyhow::bail!("{}", fk::exact_edit(doc.nodes().nth(target).and_then(|n| n.name()).unwrap_or("<unnamed>"), "clip channel"));
                }
                let reader = c.reader(|b| Some(&buffers[b.index()]));
                let times: Vec<_> = reader.read_inputs().context("animation inputs")?.collect();
                let property = c.target().property();
                let values: Vec<f32> = match reader.read_outputs().context("animation outputs")? {
                    gltf::animation::util::ReadOutputs::Translations(v) => v.flatten().collect(),
                    gltf::animation::util::ReadOutputs::Rotations(v) => {
                        v.into_f32().flatten().collect()
                    }
                    gltf::animation::util::ReadOutputs::Scales(v) => v.flatten().collect(),
                    gltf::animation::util::ReadOutputs::MorphTargetWeights(v) => {
                        v.into_f32().collect()
                    }
                };
                let interpolation = c.sampler().interpolation();
                ensure!(!times.is_empty(), "empty animation track");
                let width = values.len()
                    / times.len()
                    / if interpolation == gltf::animation::Interpolation::CubicSpline {
                        3
                    } else {
                        1
                    };
                let expected = match property {
                    gltf::animation::Property::Translation | gltf::animation::Property::Scale => 3,
                    gltf::animation::Property::Rotation => 4,
                    gltf::animation::Property::MorphTargetWeights => {
                        let mesh = doc.nodes().nth(target).unwrap().mesh()
                            .context("weights animation requires mesh")?;
                        let expected = mesh.primitives().next()
                            .context("weights animation requires primitive")?.morph_targets().len();
                        ensure!(mesh.primitives().all(|p| p.morph_targets().len() == expected),
                            "animation target mesh primitives have inconsistent morph counts");
                        expected
                    },
                };
                ensure!(
                    width == expected
                        && width > 0
                        && values.len()
                            == width
                                * times.len()
                                * if interpolation == gltf::animation::Interpolation::CubicSpline {
                                    3
                                } else {
                                    1
                                },
                    "animation output shape mismatch"
                );
                ensure!(
                    times.iter().all(|t| t.is_finite() && *t >= 0.)
                        && times.windows(2).all(|t| t[0] < t[1])
                        && values.iter().all(|v| v.is_finite()),
                    "invalid animation keys"
                );
                tracks.push(Track {
                    node: target,
                    property,
                    curve: Arc::new(Curve {
                        times: times.into(),
                        values: values.into(),
                        width,
                        rotation: property == gltf::animation::Property::Rotation,
                        euler: false,
                        interpolation: match interpolation {
                            gltf::animation::Interpolation::Step => Interpolation::Step,
                            gltf::animation::Interpolation::Linear => Interpolation::Linear,
                            gltf::animation::Interpolation::CubicSpline => Interpolation::Cubic,
                        },
                    }),
                });
            }
            let tracks = Arc::new(tracks);
            cache.clips.insert(clip_key, Arc::clone(&tracks));
            layers.push(Layer {
                layer: index,
                tracks,
            });
        }
        let skins: Arc<SkinBindings> = if let Some((_, skins)) = cache.binds.get(source_key) {
            Arc::clone(skins)
        } else {
            Arc::new(
                doc.skins()
                    .map(|s| {
                        let inverse: Vec<_> = s
                            .reader(|b| Some(&buffers[b.index()]))
                            .read_inverse_bind_matrices()
                            .map(|v| v.map(|m| Mat4::from_cols_array_2d(&m)).collect())
                            .unwrap_or_else(|| vec![Mat4::IDENTITY; s.joints().len()]);
                        s.joints()
                            .zip(inverse)
                            .map(|(j, m)| (j.index(), m))
                            .collect()
                    })
                    .collect(),
            )
        };
        cache
            .binds
            .entry(source_key.to_owned())
            .or_insert_with(|| (Arc::clone(&nodes), Arc::clone(&skins)));
        let mut asset = Self {
            fbx: crate::import::fbx::is_file(source_key.as_ref()),
            rig: Vec::new(), owner: 0,
            retargets,
            layers: Arc::new(layers),
            native: None,
            native_asset: None,
            active: false,
            bind_pose: None,
            visibility: vec![Default::default(); nodes.len()],
            nodes,
            skins,
        };
        asset.bind_pose = Some(Arc::new(asset.evaluate_sampled(None, None)));
        Ok(asset)
    }
    /// Registers this asset in the one scene plan; freeze/attach it after all imports.
    pub fn register_native(
        mut self,
        plan: &mut Plan,
        doc: &gltf::Document,
        root: &str,
        asset: usize,
        overrides: &vork_scene::Table<vork_scene::AssetNodeOverrides>,
    ) -> Result<Self> {
        self.visibility = doc.nodes().map(|node| crate::buffers::imported_override(overrides, node.index(), node.name().unwrap_or(""))
            .and_then(|value| value.visibility.clone()).unwrap_or_default()).collect();
        self.bind_pose = Some(Arc::new(self.evaluate_sampled(None, None)));
        let mut active = plan.bind_asset(doc, root, asset, self.fbx)?;
        for imported in self.layers.iter() {
            for track in imported.tracks.iter() {
                plan.add_clip_curve(
                    imported.layer,
                    Arc::clone(&track.curve),
                    tracks::AssetTarget {
                        asset,
                        node: track.node,
                        property: track.property,
                        component: None,
                    },
                );
                active = true;
            }
        }
        if active {
            self.native_asset = Some(asset);
        }
        Ok(self)
    }
    /// Bind each record's joints. Goals and poles bind later, from the target
    /// plan, once the complete scene name table exists.
    pub fn bind_rig(
        mut self,
        doc: &gltf::Document,
        owner: usize,
        node: &vork_scene::Node,
    ) -> Result<Self> {
        self.owner = owner;
        if node.rig.is_empty() {
            return Ok(self);
        }
        let ids = crate::import::identity::nodes(doc, self.fbx)?;
        for (index, record) in node.rig.iter().enumerate() {
            let bound = (|| {
                let bound = ik::Record::bind(index, &node.name, record, |j| self.nodes[j].0, |selector| {
                    ids.resolve(selector).with_context(|| format!(
                        "IK joint {selector:?}: use a joint selector relative to the asset"
                    ))
                })?;
                if let Some(&joint) = bound.joints.iter().find(|&&j| self.nodes[j].3.is_some()) {
                    let name = doc.nodes().nth(joint).and_then(|n| n.name()).unwrap_or("<unnamed>");
                    anyhow::bail!("{}", fk::exact_edit(name, "ik"));
                }
                Ok(bound)
            })().with_context(|| match &record.name {
                Some(name) => format!("asset {:?} rig {name:?}", node.name),
                None => format!("asset {:?} rig[{index}]", node.name),
            })?;
            self.rig.push(bound);
        }
        // A chain solves after every chain above it, as native chains do in
        // world order; records sharing a root keep their authored order.
        let depth = |mut j: usize| {
            let mut depth = 0;
            while let Some(p) = self.nodes[j].0 {
                (j, depth) = (p, depth + 1);
            }
            depth
        };
        self.rig.sort_by_key(|r| depth(r.joints[0]));
        Ok(self)
    }
    pub(crate) fn bind_rig_inputs(&mut self, plan: &crate::targets::Plan) {
        let owner = self.owner;
        self.rig.retain_mut(|r| plan.bind_rig_inputs(owner, r));
    }
    pub fn attach_plan(&mut self, plan: Arc<Plan>) {
        if let Some(asset) = self.native_asset {
            self.native = Some((plan, asset));
        }
    }
    pub fn animated(&self) -> bool {
        self.native_asset.is_some() || !self.layers.is_empty() || !self.rig.is_empty()
    }
    #[cfg(test)]
    pub fn pose(&self, time: f32) -> Arc<Pose> {
        if let Some((plan, _)) = &self.native {
            let mut samples = plan.samples();
            plan.sample_into(time, &mut samples);
            self.pose_sampled(&samples)
        } else {
            Arc::new(self.evaluate_sampled(None, None))
        }
    }
    #[cfg(test)]
    pub fn pose_sampled(&self, samples: &Samples) -> Arc<Pose> {
        if !self.animated() {
            return Arc::clone(self.bind_pose.as_ref().expect("installed bind pose"));
        }
        Arc::new(self.evaluate_sampled(Some(samples), self.native.as_ref().map(|(plan, _)| plan.as_ref())))
    }
    pub(crate) fn pose_with_plan(&self, samples: &Samples, plan: &Plan) -> Arc<Pose> {
        if !self.animated() { return Arc::clone(self.bind_pose.as_ref().expect("installed bind pose")); }
        Arc::new(self.evaluate_sampled(Some(samples), Some(plan)))
    }
    fn sample_local_inputs(&self, sampled: Option<&Samples>, plan: Option<&Plan>)
        -> (Vec<vork_scene::Transform>, Vec<Vec<f32>>, Vec<vork_scene::Visibility>) {
        let mut transforms: Vec<_> = self.nodes.iter().map(|n| n.1.clone()).collect();
        let mut weights: Vec<_> = self.nodes.iter().map(|n| n.2.clone()).collect();
        let mut visibility = self.visibility.clone();
        if let Some((plan, asset)) = plan.zip(self.native_asset) {
            let apply =
                |transforms: &mut [vork_scene::Transform], weights: &mut Vec<Vec<f32>>, target: tracks::AssetTarget, sample: &tracks::Sample, weight, additive| {
                    let tracks::Sample::Numeric(sample) = sample else {
                        return;
                    };
                    use gltf::animation::Property;
                    let node = target.node;
                    match target.property {
                        Property::Translation => tracks::blend(
                            &mut transforms[node].translation,
                            sample,
                            weight,
                            additive,
                            Combine::Add,
                        ),
                        Property::Scale => tracks::blend(
                            &mut transforms[node].scale,
                            sample,
                            weight,
                            additive,
                            Combine::Multiply,
                        ),
                        Property::Rotation => tracks::blend(
                            transforms[node].rotation_mut(),
                            sample,
                            weight,
                            additive,
                            Combine::Rotation,
                        ),
                        Property::MorphTargetWeights => {
                            if let Some(component) = target.component {
                                tracks::blend(
                                    &mut weights[node][component..component + 1],
                                    sample,
                                    weight,
                                    additive,
                                    Combine::Add,
                                );
                            } else {
                                tracks::blend(
                                    &mut weights[node],
                                    sample,
                                    weight,
                                    additive,
                                    Combine::Add,
                                );
                            }
                        }
                    }
                };
            if let Some(samples) = sampled {
                if self.retargets.is_empty() {
                    plan.apply_asset(asset, samples, |t,v,w,a| apply(&mut transforms,&mut weights,t,v,w,a));
                } else {
                    plan.apply_asset_layers(asset, samples, |layer, inputs, weight, additive| {
                        if let Some(map) = self.retargets.get(&layer) {
                            map.apply(inputs, &mut transforms, weight, additive);
                        } else {
                            for &(t,v) in inputs { apply(&mut transforms,&mut weights,t,v,weight,additive); }
                        }
                    });
                }
                plan.apply_asset_visibility(asset, samples, &mut visibility);
            }
        }
        (transforms, weights, visibility)
    }
    pub(crate) fn scene_pose(
        &self,
        samples: &Samples,
        plan: &Plan,
        worlds: &[Mat4],
        owner: &vork_scene::Node,
    ) -> Arc<Pose> {
        self.scene_pose_with_rig_misses(samples, plan, worlds, owner, None)
    }

    pub(crate) fn scene_pose_with_rig_misses(
        &self,
        samples: &Samples,
        plan: &Plan,
        worlds: &[Mat4],
        owner: &vork_scene::Node,
        misses: Option<&mut [Option<f32>]>,
    ) -> Arc<Pose> {
        if self.rig.is_empty() {
            return self.pose_with_plan(samples, plan);
        }
        let (locals, weights, visibility) = self.sample_local_inputs(Some(samples), Some(plan));
        Arc::new(
            self.solve_pose(locals, weights, visibility, worlds, owner, |i| plan.absent(samples, i), misses)
                .1,
        )
    }
    pub(crate) fn scene_locals(
        &self,
        samples: &Samples,
        plan: &Plan,
        worlds: &[Mat4],
        owner: &vork_scene::Node,
    ) -> Vec<vork_scene::Transform> {
        let (locals, weights, visibility) = self.sample_local_inputs(Some(samples), Some(plan));
        if self.rig.is_empty() {
            return locals;
        }
        self.solve_pose(locals, weights, visibility, worlds, owner, |i| plan.absent(samples, i), None)
            .0
    }
    fn solve_pose(
        &self,
        mut locals: Vec<vork_scene::Transform>,
        weights: Vec<Vec<f32>>,
        visibility: Vec<vork_scene::Visibility>,
        worlds: &[Mat4],
        owner: &vork_scene::Node,
        absent: impl Fn(usize) -> bool,
        mut misses: Option<&mut [Option<f32>]>,
    ) -> (Vec<vork_scene::Transform>, Pose) {
        let mut pose = self.forward(&locals, weights, &visibility);
        for rig in &self.rig {
            let parent = worlds[self.owner]
                * self.nodes[rig.joints[0]].0.map_or(Mat4::IDENTITY, |p| pose.worlds[p]);
            let incoming: Vec<_> = rig.joints.iter().map(|&j| locals[j].clone()).collect();
            let rest: Vec<_> = rig
                .joints
                .iter()
                .map(|&j| glam::Quat::from_array(self.nodes[j].1.resolved_rotation()))
                .collect();
            let weight = owner.rig[rig.index].weight;
            let miss = misses.as_deref_mut().map(|rows| &mut rows[rig.index]);
            let Some(rotations) = rig.solve(parent, &incoming, &rest, worlds, &absent, weight, miss) else {
                continue;
            };
            for (&j, q) in rig.joints.iter().zip(rotations) {
                locals[j].rotation = Some(q.to_array());
            }
            pose = self.forward(&locals, pose.weights, &visibility);
        }
        (locals, pose)
    }
    fn evaluate_sampled(&self, sampled: Option<&Samples>, plan: Option<&Plan>) -> Pose {
        let (locals,weights,visibility)=self.sample_local_inputs(sampled,plan);
        self.forward(&locals,weights,&visibility)
    }
    fn forward(&self,transforms:&[vork_scene::Transform],weights:Vec<Vec<f32>>,visibility:&[vork_scene::Visibility]) -> Pose {
        let parents: Vec<_> = self.nodes.iter().map(|n| n.0).collect();
        let (worlds, _) = fk::walk(&parents, transforms, |i| self.nodes[i].3);
        let mut masks = vec![constants::RAY_VISIBILITY_ALL; self.nodes.len()];
        let mut collapsed = vec![false; self.nodes.len()];
        let mut visited = vec![false; self.nodes.len()];
        let mut pending = Vec::new();
        // The document has already been checked for cycles. Walk up to a
        // computed ancestor, then evaluate the pending nodes parent-first.
        for index in 0..self.nodes.len() {
            let mut next = Some(index);
            while let Some(node) = next.filter(|&node| !visited[node]) {
                pending.push(node);
                next = parents[node];
            }
            while let Some(node) = pending.pop() {
                let parent = parents[node];
                masks[node] = parent.map_or(constants::RAY_VISIBILITY_ALL, |p| masks[p])
                    & crate::lights::object_visibility_mask(&visibility[node]);
                collapsed[node] = self.nodes[node].3.map_or(transforms[node].scale.contains(&0.), |m| {
                    !fk::valid(glam::Mat3::from_mat4(m))
                }) || parent.is_some_and(|p| collapsed[p]);
                visited[node] = true;
            }
        }
        Pose {
            worlds,
            weights,
            visibility: masks,
            collapsed,
        }
    }

    /// Whether a node keeps an exact imported matrix its channels cannot
    /// express; it takes no edits, so the matrix is its local at every sample.
    pub(crate) fn exact_local(&self, node: usize) -> Option<Mat4> {
        self.nodes[node].3
    }

    pub fn rest_pose(&self) -> &Pose {
        self.bind_pose.as_deref().expect("installed bind pose")
    }

    pub fn matrices(&self, pose: &Pose, node: usize, skin: Option<usize>) -> Vec<Mat4> {
        skin.map_or_else(
            || vec![pose.worlds[node]],
            |s| {
                self.skins[s]
                    .iter()
                    .map(|(j, b)| pose.worlds[*j] * *b)
                    .collect()
            },
        )
    }
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
#[allow(non_snake_case)]
pub(super) struct Influence {
    pub JOINTS_0: [u32; 4],
    pub WEIGHTS_0: [f32; 4],
}
#[derive(Clone)]
pub(super) struct Deform {
    // Temporary source coordinates for install diagnostics when glTF bakes a placement.
    pub diagnostic_primitive: Option<usize>,
    pub diagnostic_positions: Option<Arc<Vec<[f32; 3]>>>,
    pub cpu: Option<Arc<crate::subdivision::CpuDeform>>,
    pub native: Option<Arc<crate::geometry::NativeDeform>>,
    pub job: usize,
    pub leader: usize,
    pub asset: Option<usize>,
    pub node: usize,
    pub skin: Option<usize>,
    // Per joint: rest-position interval followed by each morph-position interval.
    pub bounds: Arc<Vec<Vec<(Vec3, Vec3)>>>,
    pub source: wgpu::Buffer,
    pub influences: wgpu::Buffer,
    pub morphs: wgpu::Buffer,
    pub count: u32,
    pub targets: usize,
    pub joints: usize,
}
#[derive(Clone)]
pub(super) struct FrameDeform {
    pub leader: usize,
    pub chained: Option<crate::passes::deform::Chained>,
    /// Current pose, in the pool ray hits read (hit.slang).
    pub output: crate::geometry::VertexStream,
    /// A zero-length stream has no reader in the installed graph.
    pub previous_output: crate::geometry::VertexStream,
    pub params: wgpu::Buffer,
    pub previous_params: wgpu::Buffer,
    pub bind: wgpu::BindGroup,
}

impl FrameDeform {
    pub(crate) fn pose_rows(&self) -> u32 {
        if self.previous_output.size == 0 { 1 } else { 3 }
    }
}

/// An installed asset named "actor" with the scene's clip layers and tracks.
#[cfg(test)]
pub(crate) fn actor(
    doc: &gltf::Document,
    buffers: &[gltf::buffer::Data],
    scene: serde_json::Value,
    cache: &mut SourceCache,
) -> Result<(Asset, Arc<Plan>)> {
    actor_with_source(doc, buffers, scene, cache, "fixture.gltf")
}

#[cfg(test)]
fn actor_with_source(
    doc: &gltf::Document,
    buffers: &[gltf::buffer::Data],
    scene: serde_json::Value,
    cache: &mut SourceCache,
    source_key: &str,
) -> Result<(Asset, Arc<Plan>)> {
    let mut scene = scene;
    scene["version"] = 2.into();
    scene["nodes"] = serde_json::json!([{"type":"asset","name":"actor","file":"fixture.gltf"}]);
    let input: ::vork_scene::v2::Scene = serde_json::from_value(scene)?;
    let mut plan = Plan::compile(&input, Path::new("."))?;
    let clips: Vec<_> = input
        .animation
        .iter()
        .enumerate()
        .filter_map(|(index, layer)| layer.clip.as_ref().map(|clip| (index, clip)))
        .collect();
    let mut asset = Asset::cached(doc, buffers, &clips, Path::new("."), source_key, cache)?
        .register_native(&mut plan, doc, "actor", 0, &Default::default())?;
    plan.finish_asset_bindings()?;
    plan.validate_reverse_clips()?;
    let plan = Arc::new(plan);
    asset.attach_plan(Arc::clone(&plan));
    Ok((asset, plan))
}

#[cfg(test)]
mod sharing_tests {
    use super::*;
    #[test]
    fn external_clips_bind_all_named_nodes_and_validate_morph_widths() -> Result<()> {
        let original: serde_json::Value = serde_json::from_str(include_str!("../tests/goldens/skinned-box.gltf"))?;
        for morph in [false, true] {
            let mut source = original.clone();
            source["nodes"][1]["name"] = "RootMotion".into();
            if morph {
                source["nodes"][1]["mesh"] = 0.into();
                let position = source["meshes"][0]["primitives"][0]["attributes"]["POSITION"].clone();
                source["meshes"][0]["primitives"][0]["targets"] = serde_json::json!([
                    {"POSITION":position},{"POSITION":position},{"POSITION":position}]);
                source["animations"][0]["channels"][0]["target"]["path"] = "weights".into();
                source["accessors"][6]["type"] = "SCALAR".into();
                source["accessors"][6]["count"] = 6.into();
            }
            let (external_doc, external_buffers, _) = gltf::import_slice(serde_json::to_vec(&source)?)?;
            let mut target = source.clone();
            target.as_object_mut().unwrap().remove("skins");
            target["nodes"][0].as_object_mut().unwrap().remove("skin");
            target["nodes"].as_array_mut().unwrap().insert(0, serde_json::json!({"name":"padding"}));
            target["animations"][0]["channels"][0]["target"]["node"] = 2.into();
            let (doc, buffers, _) = gltf::import_slice(serde_json::to_vec(&target)?)?;
            let mut cache = SourceCache::default();
            cache.files.insert(Path::new(".").join("external.gltf"), Arc::new((external_doc, external_buffers)));
            let (embedded, _) = actor(&doc, &buffers, serde_json::json!({"animation":[{"clip":{"target":"actor"}}]}), &mut cache)?;
            let external_scene = serde_json::json!({"animation":[{"clip":{"target":"actor","file":"external.gltf"}}]});
            let (external, _) = actor(&doc, &buffers, external_scene.clone(), &mut cache)?;
            for time in [0., 0.5, 1., 0.] {
                assert_eq!(embedded.pose(time).worlds, external.pose(time).worlds);
                assert_eq!(embedded.pose(time).weights, external.pose(time).weights);
            }
            // A separate target document must not reuse bindings for another asset.
            for missing in [false, true] {
                let mut invalid = target.clone();
                invalid["nodes"][if missing {2} else {0}]["name"] = if missing {"other"} else {"RootMotion"}.into();
                let (invalid, buffers, _) = gltf::import_slice(serde_json::to_vec(&invalid)?)?;
                cache.clips.clear(); cache.binds.clear();
                let error = actor(&invalid, &buffers, external_scene.clone(), &mut cache).err().context("ambiguous or missing target accepted")?;
                assert!(format!("{error:#}").contains("exactly one named node"));
            }
            if morph {
                target["meshes"][0]["primitives"][0]["targets"].as_array_mut().unwrap().pop();
                target["animations"] = serde_json::json!([]);
                let (invalid, buffers, _) = gltf::import_slice(serde_json::to_vec(&target)?)?;
                cache.clips.clear(); cache.binds.clear();
                let error = actor(&invalid, &buffers, external_scene, &mut cache).err().context("mismatched morph width accepted")?;
                assert!(format!("{error:#}").contains("animation output shape mismatch"));
            }
        }
        Ok(())
    }
    #[test]
    fn external_fbx_clip_binds_an_escaped_name_under_a_different_parent() -> Result<()> {
        let mut fixture: serde_json::Value = serde_json::from_str(include_str!("../tests/goldens/skinned-box.gltf"))?;
        fixture["nodes"][1]["name"] = "/Walk/Foot%2FL".into();
        let (source, source_buffers, _) = gltf::import_slice(serde_json::to_vec(&fixture)?)?;
        fixture["nodes"][1]["name"] = "Foot/L".into();
        let (target, buffers, _) = gltf::import_slice(serde_json::to_vec(&fixture)?)?;
        let mut cache = SourceCache::default();
        cache.files.insert(Path::new(".").join("walk.fbx"), Arc::new((source, source_buffers)));
        let (external, _) = actor(&target, &buffers, serde_json::json!({"animation":[{"clip":{"target":"actor","file":"walk.fbx"}}]}), &mut cache)?;
        let (embedded, _) = actor(&target, &buffers, serde_json::json!({"animation":[{"clip":{"target":"actor"}}]}), &mut cache)?;
        assert!(external.pose(0.5).worlds[1].abs_diff_eq(embedded.pose(0.5).worlds[1], 1e-5));
        Ok(())
    }

    #[test]
    fn imported_visible_keys_gate_subtrees_and_restore_static_refinements() -> Result<()> {
        let doc = gltf::Gltf::from_slice(br#"{"asset":{"version":"2.0"},"nodes":[{"name":"parent","children":[1]},{"name":"child"},{"name":"sibling"}]}"#)?;
        let mut scene: vork_scene::Scene = serde_json::from_value(serde_json::json!({"version":2,
            "nodes":[{"type":"asset","name":"actor","file":"fixture.gltf","nodes":{"parent":{"visible":false},"child":{"visible_glossy":false}}}],
            "animation":[{"tracks":[{"path":["nodes","actor","nodes","parent","visible"],"keys":[[0,false],[1,true]]}]}]
        }))?;
        let mut plan = Plan::compile(&scene, Path::new("."))?;
        let vork_scene::NodeKind::Asset {nodes:overrides,..} = &scene.nodes[0].kind else {unreachable!()};
        let mut asset = Asset::cached(&doc.document,&[],&[],Path::new("."),"visible",&mut SourceCache::default())?
            .register_native(&mut plan,&doc.document,"actor",0,overrides)?;
        plan.finish_asset_bindings()?;
        // Installation samples imported poses before final program-word binding
        // freezes and attaches the plan.
        let mut samples = plan.samples();
        plan.sample_into(1., &mut samples);
        assert_eq!(asset.pose_with_plan(&samples, &plan).visibility[0], constants::RAY_VISIBILITY_ALL);
        plan.sample_into(0., &mut samples);
        assert_eq!(asset.pose_with_plan(&samples, &plan).visibility[0], 0);
        asset.attach_plan(Arc::new(plan));
        for (time,shown) in [(0.,false),(0.99,false),(1.,true),(0.5,false)] {
            let pose = asset.pose(time);
            assert_eq!(pose.visibility[0], if shown {constants::RAY_VISIBILITY_ALL} else {0});
            assert_eq!(pose.visibility[1], if shown {constants::RAY_VISIBILITY_ALL & !constants::RAY_SPECULAR} else {0});
            assert_eq!(pose.visibility[2],constants::RAY_VISIBILITY_ALL);
        }
        // Index selectors use the same binding as names.
        scene.animation[0].tracks.as_mut().unwrap()[0].path[3] = "#0".into();
        let mut plan = Plan::compile(&scene,Path::new("."))?;
        assert!(plan.bind_asset(&doc.document,"actor",0,false)?);
        Ok(())
    }
    #[test]
    fn static_pose_is_shared_across_sample_times_and_instance_offsets() -> Result<()> {
        let doc = gltf::Gltf::from_slice(
            br#"{"asset":{"version":"2.0"},"nodes":[{"translation":[1,2,3]}]}"#,
        )?;
        let (asset, plan) = actor(
            &doc.document,
            &[],
            serde_json::json!({}),
            &mut SourceCache::default(),
        )?;
        let samples = plan.samples();
        assert!(!asset.animated());
        let a = asset.pose_sampled(&samples);
        let b = asset.pose_sampled(&samples);
        let c = asset.pose_sampled(&samples);
        assert!(Arc::ptr_eq(&a, &b) && Arc::ptr_eq(&a, &c));
        assert_eq!(a.worlds[0].w_axis.truncate(), Vec3::new(1., 2., 3.));
        Ok(())
    }
    #[test]
    fn playback_variants_share_bindings_and_tracks_but_not_poses() -> Result<()> {
        let (doc, buffers, _) =
            gltf::import_slice(include_bytes!("../tests/goldens/skinned-box.gltf"))?;
        let mut cache = SourceCache::default();
        let (a, _) = actor(
            &doc,
            &buffers,
            serde_json::json!({"animation":[{"clip":{"target":"actor"}}]}),
            &mut cache,
        )?;
        let (b, _) = actor(
            &doc,
            &buffers,
            serde_json::json!({"animation":[{"clip":{"target":"actor"},"speed":2}]}),
            &mut cache,
        )?;
        assert!(Arc::ptr_eq(&a.nodes, &b.nodes));
        assert!(Arc::ptr_eq(&a.skins, &b.skins));
        assert!(Arc::ptr_eq(&a.layers[0].tracks, &b.layers[0].tracks));
        assert_ne!(a.pose(0.25).worlds, b.pose(0.25).worlds);
        Ok(())
    }
}

#[cfg(test)]
mod native_tests {
    use super::*;
    #[test]
    fn authored_joint_track_uses_weighted_layers_without_joint_target_nodes() -> Result<()> {
        let (doc, buffers, _) =
            gltf::import_slice(include_bytes!("../tests/goldens/skinned-box.gltf"))?;
        let joint = doc.skins().next().unwrap().joints().next().unwrap();
        let name = joint.name().context("fixture joint needs name")?;
        let (actor, _) = actor(
            &doc,
            &buffers,
            serde_json::json!({"animation":[
                {"tracks":[{"path":["nodes","actor","nodes",name,"translation"],"keys":[[0,[0,0,0]],[2,[0,4,0]]]}],"weight":0.5},
                {"tracks":[{"path":["nodes","actor","nodes",name,"translation"],"keys":[[0,[0,0,0]],[2,[0,2,0]]]}],"blend":"combine"}
            ]}),
            &mut SourceCache::default(),
        )?;
        assert!(actor.animated());
        let local = actor.pose(1.).worlds[joint.index()].w_axis.y;
        assert!(
            (local - 2.).abs() < 1e-6,
            "joint should replace half then add: {local}"
        );
        Ok(())
    }
}

#[cfg(test)]
mod unified_pose_tests {
    use super::*;
    #[test]
    fn named_morph_at_nonzero_index_without_default_weights() -> Result<()> {
        let mut source: serde_json::Value =
            serde_json::from_str(include_str!("../tests/goldens/skinned-box.gltf"))?;
        source["nodes"][0]["name"] = "Face".into();
        source["meshes"][0]["extras"] = serde_json::json!({"targetNames":["blink","smile"]});
        let position = source["meshes"][0]["primitives"][0]["attributes"]["POSITION"].clone();
        source["meshes"][0]["primitives"][0]["targets"] =
            serde_json::json!([{"POSITION":position},{"POSITION":position}]);
        let (doc, buffers, _) = gltf::import_slice(serde_json::to_vec(&source)?)?;
        let (actor, plan) = actor(
            &doc,
            &buffers,
            serde_json::json!({"animation":[{"tracks":[{"path":["nodes","actor","nodes","Face","morph_weights","smile"],"keys":[[0,0],[1,1]]}]}]}),
            &mut SourceCache::default(),
        )?;
        let mut sampled = plan.samples();
        plan.sample_into(0.75, &mut sampled);
        assert_eq!(actor.pose_sampled(&sampled).weights[0], [0., 0.75]);
        Ok(())
    }
    #[test]
    fn clip_weight_and_additive_authored_pose_use_the_same_layer_order() -> Result<()> {
        let (doc, buffers, _) =
            gltf::import_slice(include_bytes!("../tests/goldens/skinned-box.gltf"))?;
        let (clip_only, _) = actor(
            &doc,
            &buffers,
            serde_json::json!({"animation":[{"clip":{"target":"actor"}}]}),
            &mut SourceCache::default(),
        )?;
        let reference = clip_only.pose(0.5).worlds[1].w_axis.truncate() * 0.5 + Vec3::Y * 0.5;
        let (actor, plan) = actor(
            &doc,
            &buffers,
            serde_json::json!({"animation":[
                {"tracks":[{"path":["animation","walk","weight"],"keys":[[0,0],[1,1]]}]},
                {"name":"walk","clip":{"target":"actor","index":0}},
                {"blend":"combine","weight":0.5,"tracks":[{"path":["nodes","actor","nodes","joint","translation"],"keys":[[0,[0,1,0]]]},{"path":["nodes","actor","nodes","joint","rotation"],"keys":[[0,Quat::from_rotation_y(0.8).to_array()]]}]}
            ]}),
            &mut SourceCache::default(),
        )?;
        let mut sampled = plan.samples();
        plan.sample_into(0.5, &mut sampled);
        let pose = actor.pose_sampled(&sampled);
        assert!((pose.worlds[1].w_axis.truncate() - reference).length() < 1e-6);
        let (_, rotation, _) = pose.worlds[1].to_scale_rotation_translation();
        assert!(rotation.dot(Quat::from_rotation_y(0.4)).abs() > 0.99999);
        Ok(())
    }
}

#[cfg(test)]
mod clip_layer_binding_tests {
    use super::*;

    #[test]
    fn reverse_clips_use_the_bound_owner_clock_and_step_switches() -> Result<()> {
        use crate::ask::evaluation::CpuScene;
        use serde_json::json;

        let dir = tempfile::tempdir()?;
        let mut source: serde_json::Value =
            serde_json::from_str(include_str!("../tests/goldens/skinned-box.gltf"))?;
        for interpolation in ["LINEAR", "STEP"] {
            source["animations"][0]["samplers"][0]["interpolation"] = json!(interpolation);
            std::fs::write(dir.path().join("actor.gltf"), serde_json::to_vec(&source)?)?;
            let clip = |owner_offset: f32, layer_offset: f32| {
                let scene = vork_scene::v2::from_test_value(json!({
                    "version": 2,
                    "nodes": [{"name": "owner", "time": {"offset": owner_offset},
                        "children": [{"type": "asset", "name": "actor", "file": "actor.gltf",
                            "animation": [{"speed": -1, "offset": layer_offset,
                                "clip": {"target": "actor"}}]}]}]
                }))?;
                CpuScene::new(Arc::new(scene), dir.path(), Default::default(), None)
            };
            let frozen = if interpolation == "STEP" {
                [(0., 0.5), (2., 2.75)]
            } else {
                [(2., 1.), (3., 3.)]
            };
            for (owner, offset) in frozen {
                let error = clip(owner, offset).err().context("frozen reverse clip was accepted")?;
                let message = format!("{error:#}");
                assert!(message.contains("clip on \"actor\"") && message.contains("holds a single pose"), "{message}");
            }
            for (owner, offset) in [(0., 1.), (2., 3.)] {
                let cpu = clip(owner, offset)?;
                let joint = cpu.node("actor/joint")?;
                let at = |time| Ok::<_, anyhow::Error>(cpu.sample(&vork_time::Request::Numeric(time))?.worlds[joint]);
                assert_ne!(at(0.)?, at(0.25)?, "{interpolation}, owner offset {owner}");
            }
        }
        Ok(())
    }

    #[test]
    fn reverse_clips_play_backwards_or_refuse_a_clock_that_holds_the_first_pose() -> Result<()> {
        let (doc, buffers, _) =
            gltf::import_slice(include_bytes!("../tests/goldens/skinned-box.gltf"))?;
        let clip = |settings: serde_json::Value, cache: &mut SourceCache| {
            let mut layer = settings;
            layer["clip"] = serde_json::json!({"target":"actor"});
            actor(&doc, &buffers, serde_json::json!({"animation":[layer]}), cache)
        };
        let mut cache = SourceCache::default();
        for settings in [serde_json::json!({"speed":-1}), serde_json::json!({"speed":-2,"offset":-0.5})] {
            let error = clip(settings, &mut cache).err().context("frozen reverse clip was accepted")?;
            assert!(format!("{error:#}").contains("negative speed with offset"), "{error:#}");
        }
        let (forward, _) = clip(serde_json::json!({}), &mut cache)?;
        let end = forward.layers[0].tracks.iter().map(|track| track.curve.duration())
            .max_by(f32::total_cmp).context("test clip needs keys")?;
        let (reverse, _) = clip(serde_json::json!({"speed":-1,"offset":end}), &mut cache)?;
        let (looped, _) = clip(serde_json::json!({"speed":-1,"loop":true}), &mut cache)?;
        for time in [end * 0.25, end * 0.75] {
            let expected = forward.pose(end - time);
            assert_ne!(expected.worlds, forward.pose(0.).worlds);
            for actual in [reverse.pose(time), looped.pose(time)] {
                for (actual, expected) in actual.worlds.iter().zip(&expected.worlds) {
                    assert!(actual.abs_diff_eq(*expected, 1e-6));
                }
            }
        }
        Ok(())
    }

    #[test]
    fn two_clips_keep_their_layer_indices_and_reject_later_bad_joint_shape() -> Result<()> {
        let mut source: serde_json::Value =
            serde_json::from_str(include_str!("../tests/goldens/skinned-box.gltf"))?;
        source["animations"][0]["name"] = "Walk".into();
        let mut second = source["animations"][0].clone();
        second["name"] = "Idle".into();
        source["animations"].as_array_mut().unwrap().push(second);
        let (doc, buffers, _) = gltf::import_slice(serde_json::to_vec(&source)?)?;
        let (actor_pose, _) = actor(
            &doc,
            &buffers,
            serde_json::json!({"animation":[
                {"tracks":[{"path":["animation","idle","weight"],"keys":[[0,0],[1,1]]}]},
                {"name":"walk","clip":{"target":"actor","name":"Walk"}},
                {"name":"idle","clip":{"target":"actor","name":"Idle"},"speed":0,"weight":0}
            ]}),
            &mut SourceCache::default(),
        )?;
        let start = actor_pose.pose(0.);
        let midpoint = actor_pose.pose(0.5);
        let end = actor_pose.pose(1.);
        assert_eq!(
            end.worlds, start.worlds,
            "the second clip's lower-layer keyed weight must reach one"
        );
        assert_ne!(
            midpoint.worlds, start.worlds,
            "clip layers must not collapse to the rest pose"
        );
        let joint = doc.skins().next().unwrap().joints().next().unwrap();
        let name = joint.name().unwrap();
        assert!(
            actor(
                &doc,
                &buffers,
                serde_json::json!({"animation":[
                    {"tracks":[{"path":["nodes","actor","nodes",name,"translation"],"keys":[[0,[0,0,0]]]}]},
                    {"tracks":[{"path":["nodes","actor","nodes",name,"translation"],"keys":[[0,[0,0]]]}]}
                ]}),
                &mut SourceCache::default(),
            )
            .is_err()
        );
        Ok(())
    }
}

#[cfg(test)]
mod fbx_file_gate {
    use super::*;
    use glam::Vec3;

    // Compare the actual weighted mesh positions. Exporters may split UV seams
    // differently, so vertex indices do not correspond between the two files.
    fn skinned_points(
        doc: &gltf::Document,
        buffers: &[gltf::buffer::Data],
        asset: &Asset,
        pose: &Pose,
    ) -> Vec<Vec3> {
        let mut points = Vec::new();
        for node in doc.nodes().filter(|n| n.skin().is_some()) {
            let matrices = asset.matrices(pose, node.index(), node.skin().map(|s| s.index()));
            for primitive in node.mesh().unwrap().primitives() {
                let reader = primitive.reader(|b| Some(&buffers[b.index()]));
                let positions: Vec<_> = reader.read_positions().unwrap().map(Vec3::from).collect();
                let mut skinned = vec![Vec3::ZERO; positions.len()];
                for set in 0.. {
                    let Some(joints) = reader.read_joints(set) else { break; };
                    let weights = reader.read_weights(set).unwrap().into_f32();
                    for (vertex, (joints, weights)) in joints.into_u16().zip(weights).enumerate() {
                        for (j, w) in joints.into_iter().zip(weights) {
                            skinned[vertex] += matrices[j as usize].transform_point3(positions[vertex]) * w;
                        }
                    }
                }
                points.extend(skinned);
            }
        }
        points
    }

    #[test]
    fn skin_comparison_includes_the_fifth_influence() -> Result<()> {
        let mut bytes = Vec::new();
        let mut views = Vec::new();
        let mut accessors = Vec::new();
        let mut attribute = |data: &[u8], kind, component| {
            let offset = bytes.len();
            bytes.extend_from_slice(data);
            views.push(serde_json::json!({"buffer":0,"byteOffset":offset,"byteLength":data.len()}));
            accessors.push(serde_json::json!({"bufferView":views.len()-1,"count":1,"type":kind,"componentType":component}));
        };
        attribute(&[0; 12], "VEC3", 5126);
        attribute(&[0,1,2,3], "VEC4", 5121);
        attribute(bytemuck::cast_slice(&[0.2_f32; 4]), "VEC4", 5126);
        attribute(&[4,0,0,0], "VEC4", 5121);
        attribute(bytemuck::cast_slice(&[0.2_f32,0.,0.,0.]), "VEC4", 5126);
        accessors[0]["min"] = serde_json::json!([0,0,0]);
        accessors[0]["max"] = serde_json::json!([0,0,0]);
        let doc = gltf::Document::from_json(serde_json::from_value(serde_json::json!({
            "asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0,1,2,3,4,5]}],
            "nodes":[{"skin":0,"mesh":0},{},{},{},{},{"translation":[5,0,0]}],
            "skins":[{"joints":[1,2,3,4,5]}],
            "meshes":[{"primitives":[{"mode":0,"attributes":{"POSITION":0,"JOINTS_0":1,"WEIGHTS_0":2,"JOINTS_1":3,"WEIGHTS_1":4}}]}],
            "accessors":accessors,"bufferViews":views,"buffers":[{"byteLength":bytes.len()}]
        }))?)?;
        let buffers = [gltf::buffer::Data(bytes)];
        let (asset, _) = actor(&doc, &buffers, serde_json::json!({}), &mut Default::default())?;
        let points = skinned_points(&doc, &buffers, &asset, asset.rest_pose());
        assert_eq!(points.len(), 1);
        assert!(points[0].abs_diff_eq(Vec3::X, 1e-6));
        Ok(())
    }

    fn skinned_fbx(skinning_type: &str, rig_parent: &str, clip_name: Option<&str>) -> String {
        let ticks = 46_186_158_000_i64;
        let blend_weights = if skinning_type == "Blend" {
            "\n  Indexes: *3 { a: 0,1,2 }\n  BlendWeights: *3 { a: 0,0.5,1 }"
        } else {
            ""
        };
        let (anim_objects, anim_connections) = match clip_name {
            Some(name) => (
                format!(
                    r#"
 AnimationStack: 110,"AnimStack::{name}","" {{ Properties70: {{
  P: "LocalStart","KTime","Time","",0
  P: "LocalStop","KTime","Time","",{ticks}
 }} }}
 AnimationLayer: 111,"AnimLayer::Base","" {{ }}
 AnimationCurveNode: 112,"AnimCurveNode::T","" {{ Properties70: {{
  P: "d|X","Number","","A",100
  P: "d|Y","Number","","A",0
  P: "d|Z","Number","","A",0
 }} }}
 AnimationCurve: 113,"AnimCurve::TY","" {{
  KeyTime: *2 {{ a: 0,{ticks} }}
  KeyValueFloat: *2 {{ a: 0,100 }}
  KeyAttrFlags: *1 {{ a: 4 }}
  KeyAttrDataFloat: *4 {{ a: 0,0,0,0 }}
  KeyAttrRefCount: *1 {{ a: 2 }}
 }}
 AnimationCurveNode: 114,"AnimCurveNode::R","" {{ Properties70: {{
  P: "d|X","Number","","A",0
  P: "d|Y","Number","","A",0
  P: "d|Z","Number","","A",0
 }} }}
 AnimationCurve: 115,"AnimCurve::RZ","" {{
  KeyTime: *2 {{ a: 0,{ticks} }}
  KeyValueFloat: *2 {{ a: 0,90 }}
  KeyAttrFlags: *1 {{ a: 4 }}
  KeyAttrDataFloat: *4 {{ a: 0,0,0,0 }}
  KeyAttrRefCount: *1 {{ a: 2 }}
 }}"#
                ),
                r#"
 C: "OO",111,110
 C: "OO",112,111
 C: "OP",112,21,"Lcl Translation"
 C: "OP",113,112,"d|Y"
 C: "OO",114,111
 C: "OP",114,21,"Lcl Rotation"
 C: "OP",115,114,"d|Z""#,
            ),
            None => (String::new(), ""),
        };
        format!(
            r#"; FBX 7.4.0 project file
FBXHeaderExtension: {{ FBXHeaderVersion: 1003
 FBXVersion: 7400
}}
GlobalSettings: {{
 Properties70: {{
  P: "UpAxis","int","","",1
  P: "UpAxisSign","int","","",1
  P: "FrontAxis","int","","",2
  P: "FrontAxisSign","int","","",1
  P: "CoordAxis","int","","",0
  P: "CoordAxisSign","int","","",1
  P: "UnitScaleFactor","double","","",1
 }}
}}
Objects: {{
 Model: 10,"Model::{rig_parent}","Null" {{ }}
 Model: 20,"Model::Root","LimbNode" {{ }}
 Model: 21,"Model::Arm","LimbNode" {{ Properties70: {{
  P: "Lcl Translation","Lcl Translation","","A",100,0,0
 }} }}
 Model: 30,"Model::Body","Mesh" {{ }}
 Geometry: 42,"Geometry::Body","Mesh" {{
  Vertices: *9 {{ a: 0,0,0,100,0,0,200,100,0 }}
  PolygonVertexIndex: *3 {{ a: 0,1,-3 }}
 }}
 Deformer: 104,"Deformer::Skin","Skin" {{
  SkinningType: "{skinning_type}"{blend_weights}
 }}
 Deformer: 105,"SubDeformer::Root","Cluster" {{
  Indexes: *2 {{ a: 0,1 }}
  Weights: *2 {{ a: 1,0.5 }}
  Transform: *16 {{ a: 1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1 }}
  TransformLink: *16 {{ a: 1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1 }}
 }}
 Deformer: 106,"SubDeformer::Arm","Cluster" {{
  Indexes: *2 {{ a: 1,2 }}
  Weights: *2 {{ a: 0.5,1 }}
  Transform: *16 {{ a: 1,0,0,0,0,1,0,0,0,0,1,0,-100,0,0,1 }}
  TransformLink: *16 {{ a: 1,0,0,0,0,1,0,0,0,0,1,0,100,0,0,1 }}
 }}{anim_objects}
}}
Connections: {{
 C: "OO",10,0
 C: "OO",20,10
 C: "OO",21,20
 C: "OO",30,0
 C: "OO",42,30
 C: "OO",104,42
 C: "OO",105,104
 C: "OO",20,105
 C: "OO",106,104
 C: "OO",21,106{anim_connections}
}}
"#
        )
    }

    #[test]
    fn external_fbx_clip_matches_embedded_skin_and_seek() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let embedded_path = dir.path().join("embedded.fbx");
        let character_path = dir.path().join("character.fbx");
        let walk_path = dir.path().join("walk.fbx");
        std::fs::write(
            &embedded_path,
            skinned_fbx("Linear", "Armature", Some("Walk_forwards")),
        )?;
        std::fs::write(&character_path, skinned_fbx("Linear", "Armature", None))?;
        std::fs::write(
            &walk_path,
            skinned_fbx("Linear", "WalkRig", Some("Walk_forwards")),
        )?;

        let embedded_source = crate::import::open(&embedded_path)?;
        let embedded_buffers = crate::import::buffers(
            &embedded_source.document,
            embedded_path.parent(),
            embedded_source.blob,
        )?;
        let (embedded_asset, _) = actor_with_source(
            &embedded_source.document,
            &embedded_buffers,
            serde_json::json!({"animation":[{"clip":{"target":"actor","name":"Walk_forwards"}}]}),
            &mut SourceCache::default(),
            embedded_path.to_str().unwrap(),
        )?;

        let ext_source = crate::import::open(&character_path)?;
        let ext_buffers = crate::import::buffers(
            &ext_source.document,
            character_path.parent(),
            ext_source.blob,
        )?;
        let (ext_asset, _) = actor_with_source(
            &ext_source.document,
            &ext_buffers,
            serde_json::json!({"animation":[{"clip":{"target":"actor","file":walk_path,"name":"Walk_forwards"}}]}),
            &mut SourceCache::default(),
            character_path.to_str().unwrap(),
        )?;

        let mut worst_surface = 0.0_f32;
        for time in [0.0, 0.2, 0.37, 0.65, 1.0] {
            let embedded_pts = skinned_points(
                &embedded_source.document,
                &embedded_buffers,
                &embedded_asset,
                &embedded_asset.pose(time),
            );
            let ext_pts = skinned_points(
                &ext_source.document,
                &ext_buffers,
                &ext_asset,
                &ext_asset.pose(time),
            );
            assert_eq!(embedded_pts.len(), 3);
            assert_eq!(ext_pts.len(), 3);
            for (a, b) in embedded_pts.iter().zip(&ext_pts) {
                worst_surface = worst_surface.max(a.distance(*b));
            }
        }
        assert!(worst_surface < 1e-5, "external vs embedded drift: {worst_surface} m");

        // Confirm real non-rigid skinning deformation at full animation.
        let rest_pts = skinned_points(
            &ext_source.document,
            &ext_buffers,
            &ext_asset,
            &ext_asset.pose(0.0),
        );
        let end_pts = skinned_points(
            &ext_source.document,
            &ext_buffers,
            &ext_asset,
            &ext_asset.pose(1.0),
        );
        assert!(rest_pts[0].abs_diff_eq(Vec3::ZERO, 1e-5));
        assert!(end_pts[0].abs_diff_eq(Vec3::ZERO, 1e-5));
        assert!(rest_pts[2].abs_diff_eq(Vec3::new(2.0, 1.0, 0.0), 1e-5));
        assert!(end_pts[2].abs_diff_eq(Vec3::new(0.0, 2.0, 0.0), 1e-5));

        // Direct seek must match incremental frame-by-frame playback.
        let direct = ext_asset.pose(0.37);
        let plan = &ext_asset.native.as_ref().unwrap().0;
        let mut samples = plan.samples();
        for i in 0..=37 {
            plan.sample_into(i as f32 / 100., &mut samples);
        }
        let played = ext_asset.pose_sampled(&samples);
        assert!(
            direct
                .worlds
                .iter()
                .zip(&played.worlds)
                .all(|(a, b)| a.abs_diff_eq(*b, 1e-5))
        );
        Ok(())
    }

    #[test]
    fn dual_quaternion_animates_with_linear_weights() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut baseline: Option<(Vec<Vec3>, Vec<Vec3>)> = None;
        for (mode, expects_warning) in [
            ("Linear", false),
            ("Blend", true),
            ("DualQuaternion", true),
        ] {
            let path = dir.path().join(format!("character_{mode}.fbx"));
            std::fs::write(&path, skinned_fbx(mode, "Armature", Some("Take 001")))?;
            let warnings = crate::warnings::Collector::quiet();
            let _scope = warnings.enter();
            let source = crate::import::open(&path)?;
            let buffers = crate::import::buffers(&source.document, path.parent(), source.blob)?;
            assert!(
                source.document.nodes().any(|n| n.skin().is_some()),
                "{mode} skin was dropped"
            );
            let (asset, _) = actor_with_source(
                &source.document,
                &buffers,
                serde_json::json!({"animation":[{"clip":{"target":"actor","name":"Take 001"}}]}),
                &mut SourceCache::default(),
                path.to_str().unwrap(),
            )?;
            let start = skinned_points(&source.document, &buffers, &asset, &asset.pose(0.25));
            let end = skinned_points(&source.document, &buffers, &asset, &asset.pose(0.75));
            assert_eq!(start.len(), 3);
            let delta = start
                .iter()
                .zip(&end)
                .map(|(a, b)| (a.distance(start[0]) - b.distance(end[0])).abs())
                .fold(0.0_f32, f32::max);
            assert!(delta > 1e-2, "{mode} did not deform non-rigidly: {delta}");
            if let Some((ref expected_start, ref expected_end)) = baseline {
                for (a, b) in start.iter().zip(expected_start.iter()) {
                    assert!(a.abs_diff_eq(*b, 1e-5), "{mode} start {a} != {b}");
                }
                for (a, b) in end.iter().zip(expected_end.iter()) {
                    assert!(a.abs_diff_eq(*b, 1e-5), "{mode} end {a} != {b}");
                }
            } else {
                baseline = Some((start, end));
            }
            let saw_dq_warning = warnings.snapshot().iter().any(|w| {
                w.dropped
                    .contains("dual-quaternion skinning shown as linear blend")
            });
            assert_eq!(
                saw_dq_warning, expects_warning,
                "{mode} unexpected DQ fallback warning state"
            );
        }
        Ok(())
    }

    #[test]
    fn progressive_morph_matches_source_poses() -> Result<()> {
        let ticks = 46_186_158_000_i64;
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("progressive_morph.fbx");
        let fbx = format!(
            r#"; FBX 7.4.0 project file
FBXHeaderExtension: {{ FBXHeaderVersion: 1003
 FBXVersion: 7400
}}
GlobalSettings: {{
 Properties70: {{
  P: "UpAxis","int","","",1
  P: "UpAxisSign","int","","",1
  P: "FrontAxis","int","","",2
  P: "FrontAxisSign","int","","",1
  P: "CoordAxis","int","","",0
  P: "CoordAxisSign","int","","",1
  P: "UnitScaleFactor","double","","",1
 }}
}}
Objects: {{
 Model: 10,"Model::Panel","Mesh" {{ }}
 Geometry: 42,"Geometry::Panel","Mesh" {{
  Vertices: *9 {{ a: 0,0,0,100,0,0,100,100,0 }}
  PolygonVertexIndex: *3 {{ a: 0,1,-3 }}
 }}
 Deformer: 101,"Deformer::Shape","BlendShape" {{ }}
 Deformer: 102,"SubDeformer::Lift","BlendShapeChannel" {{
  FullWeights: *2 {{ a: 50,100 }}
 }}
 Geometry: 103,"Geometry::LiftMid","Shape" {{
  Indexes: *1 {{ a: 0 }}
  Vertices: *3 {{ a: 0,50,100 }}
 }}
 Geometry: 104,"Geometry::LiftFull","Shape" {{
  Indexes: *1 {{ a: 0 }}
  Vertices: *3 {{ a: 0,0,200 }}
 }}
 AnimationStack: 110,"AnimStack::Take 001","" {{ Properties70: {{
  P: "LocalStart","KTime","Time","",0
  P: "LocalStop","KTime","Time","",{ticks}
 }} }}
 AnimationLayer: 111,"AnimLayer::Base","" {{ }}
 AnimationCurveNode: 112,"AnimCurveNode::DeformPercent","" {{ Properties70: {{
  P: "d|DeformPercent","Number","","A",0
 }} }}
 AnimationCurve: 113,"AnimCurve::","" {{
  KeyTime: *2 {{ a: 0,{ticks} }}
  KeyValueFloat: *2 {{ a: 0,100 }}
  KeyAttrFlags: *1 {{ a: 4 }}
  KeyAttrDataFloat: *4 {{ a: 0,0,0,0 }}
  KeyAttrRefCount: *1 {{ a: 2 }}
 }}
}}
Connections: {{
 C: "OO",10,0
 C: "OO",42,10
 C: "OO",101,42
 C: "OO",102,101
 C: "OO",103,102
 C: "OO",104,102
 C: "OO",111,110
 C: "OO",112,111
 C: "OP",112,102,"DeformPercent"
 C: "OP",113,112,"d|DeformPercent"
}}
"#
        );
        std::fs::write(&path, fbx)?;
        let source = crate::import::open(&path)?;
        let buffers = crate::import::buffers(&source.document, path.parent(), source.blob)?;
        let (actor, _) = actor_with_source(
            &source.document,
            &buffers,
            serde_json::json!({"animation":[{"clip":{"target":"actor","name":"Take 001"}}]}),
            &mut SourceCache::default(),
            path.to_str().unwrap(),
        )?;
        let node = source
            .document
            .nodes()
            .find(|n| n.mesh().is_some())
            .unwrap();
        let expected_v0 = [
            (0.00_f32, Vec3::new(0.0, 0.00, 0.0)),
            (0.25_f32, Vec3::new(0.0, 0.25, 0.5)),
            (0.50_f32, Vec3::new(0.0, 0.50, 1.0)),
            (0.75_f32, Vec3::new(0.0, 0.25, 1.5)),
            (1.00_f32, Vec3::new(0.0, 0.00, 2.0)),
        ];
        for (time, expected_tip) in expected_v0 {
            let pose = actor.pose(time);
            let mut actual = Vec::new();
            for primitive in node.mesh().unwrap().primitives() {
                let reader = primitive.reader(|b| Some(&buffers[b.index()]));
                let mut positions: Vec<_> =
                    reader.read_positions().unwrap().map(Vec3::from).collect();
                for ((delta, _, _), &w) in
                    reader.read_morph_targets().zip(&pose.weights[node.index()])
                {
                    for (p, d) in positions.iter_mut().zip(delta.unwrap()) {
                        *p += w * Vec3::from(d);
                    }
                }
                actual.extend(
                    positions
                        .iter()
                        .map(|&p| pose.worlds[node.index()].transform_point3(p)),
                );
            }
            let expected = [
                expected_tip,
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(1.0, 1.0, 0.0),
            ];
            assert_eq!(actual.len(), expected.len());
            for (a, b) in actual.iter().zip(&expected) {
                let err = a.distance(*b);
                assert!(err < 1e-4, "time {time}: {a} != {b} (err {err})");
            }
        }

        // Also exercise per-vertex offset_weights scaling from Blender FBX exports.
        let weighted_path = dir.path().join("weighted_morph.fbx");
        let weighted_fbx = r#"; FBX 7.4.0 project file
FBXHeaderExtension: { FBXHeaderVersion: 1003
 FBXVersion: 7400
 Creator: "Blender (stable FBX IO) - 4.0.0"
}
GlobalSettings: {
 Properties70: {
  P: "UpAxis","int","","",1
  P: "UpAxisSign","int","","",1
  P: "FrontAxis","int","","",2
  P: "FrontAxisSign","int","","",1
  P: "CoordAxis","int","","",0
  P: "CoordAxisSign","int","","",1
  P: "UnitScaleFactor","double","","",1
 }
}
Objects: {
 Model: 10,"Model::Panel","Mesh" { }
 Geometry: 42,"Geometry::Panel","Mesh" {
  Vertices: *9 { a: 0,0,0,100,0,0,100,100,0 }
  PolygonVertexIndex: *3 { a: 0,1,-3 }
 }
 Deformer: 101,"Deformer::Shape","BlendShape" { }
 Deformer: 102,"SubDeformer::Lift","BlendShapeChannel" {
  DeformPercent: 100
  FullWeights: *2 { a: 50,25 }
 }
 Geometry: 103,"Geometry::Lift","Shape" {
  Indexes: *2 { a: 0,1 }
  Vertices: *6 { a: 0,0,100,0,0,200 }
 }
}
Connections: {
 C: "OO",10,0
 C: "OO",42,10
 C: "OO",101,42
 C: "OO",102,101
 C: "OO",103,102
}
"#;
        std::fs::write(&weighted_path, weighted_fbx)?;
        let weighted = crate::import::open(&weighted_path)?;
        let primitive = weighted.document.meshes().next().unwrap().primitives().next().unwrap();
        let reader = primitive.reader(|_| weighted.blob.as_deref());
        let (delta, _, _) = reader.read_morph_targets().next().unwrap();
        let deltas: Vec<_> = delta.unwrap().map(Vec3::from).collect();
        assert!(deltas[0].abs_diff_eq(Vec3::new(0.0, 0.0, 0.5), 1e-5), "{deltas:?}");
        assert!(deltas[1].abs_diff_eq(Vec3::new(0.0, 0.0, 0.5), 1e-5), "{deltas:?}");
        assert!(deltas[2].abs_diff_eq(Vec3::ZERO, 1e-5), "{deltas:?}");
        Ok(())
    }
}

#[cfg(test)]
mod rig_transform_tests {
    use super::*;

    #[test]
    fn imported_ik_refuses_unresolved_chain_and_limit_selectors() -> Result<()> {
        let source = serde_json::json!({"asset":{"version":"2.0"},"scenes":[{"nodes":[0]}],"nodes":[
            {"name":"Root","children":[1]}, {"name":"Middle","children":[2],"translation":[0,1,0]},
            {"name":"Tip","translation":[0,1,0]}]});
        let (doc, buffers, _) = gltf::import_slice(serde_json::to_vec(&source)?)?;
        let (actor, _) = actor(&doc, &buffers, serde_json::json!({}), &mut SourceCache::default())?;
        let owner = |ik, limits| -> serde_json::Result<vork_scene::Node> {
            vork_scene::v2::from_test_value(serde_json::json!({
                "type":"asset","name":"actor","file":"fixture.gltf",
                "rig":[{"name":"plant","ik":ik,"target":"goal","limits":limits}]
            }))
        };
        let chain = ["Root", "Middle", "Tip"];
        let empty = || serde_json::json!({});
        for (owner, selector) in [
            (owner(["actor/Root", "Middle", "Tip"], empty())?, "actor/Root"),
            (owner(chain, serde_json::json!({"Missing":{"axis":[1,0,0],"swing":1,"twist":[-1,1]}}))?, "Missing"),
        ] {
            let error = actor.clone().bind_rig(&doc, 0, &owner).err().context("unresolved joint was accepted")?;
            let message = format!("{error:#}");
            assert!(message.contains("asset \"actor\" rig \"plant\""), "{message}");
            assert!(message.contains(&format!("IK joint {selector:?}")), "{message}");
        }
        let bound = actor.bind_rig(&doc, 0, &owner(chain, empty())?)?;
        assert_eq!(bound.rig[0].joints, [0, 1, 2]);
        Ok(())
    }

    /// Root stretched along X, a matrix-only local with shear, a leaf, and
    /// an optional clip turning the sheared joint.
    fn sheared(clip: bool) -> serde_json::Value {
        let mut doc = serde_json::json!({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[
            {"name":"Root","scale":[2,1,1],"children":[1]},
            {"name":"Shear","matrix":[1,0,0,0, 0.5,1,0,0, 0,0,1,0, 0,1,0,1],"children":[2]},
            {"name":"Leaf","translation":[0,1,0]}]});
        if clip {
            doc["buffers"] = serde_json::json!([{"byteLength":40,"uri":"data:application/octet-stream;base64,AAAAAAAAgD8AAAAAAAAAAAAAAAAAAIA/AAAAAAAAAAAV78M+XoNsPw=="}]);
            doc["bufferViews"] = serde_json::json!([{"buffer":0,"byteLength":8},{"buffer":0,"byteOffset":8,"byteLength":32}]);
            doc["accessors"] = serde_json::json!([
                {"bufferView":0,"componentType":5126,"count":2,"type":"SCALAR","min":[0],"max":[1]},
                {"bufferView":1,"componentType":5126,"count":2,"type":"VEC4"}]);
            doc["animations"] = serde_json::json!([{"channels":[{"sampler":0,"target":{"node":1,"path":"rotation"}}],
                "samplers":[{"input":0,"output":1}]}]);
        }
        doc
    }

    #[test]
    fn a_sheared_imported_local_plays_exactly_and_refuses_edits_naming_the_joint() -> Result<()> {
        // Design import boundary: matrix-only local shear is carried for
        // geometry exactly; an edit that would rewrite its channels refuses.
        let (doc, buffers, _) = gltf::import_slice(serde_json::to_vec(&sheared(false))?)?;
        let mut cache = SourceCache::default();
        let (asset, _) = actor(&doc, &buffers, serde_json::json!({}), &mut cache)?;
        let pose = asset.pose(0.);
        let shear = Mat4::from_cols_array(&[1., 0., 0., 0., 0.5, 1., 0., 0., 0., 0., 1., 0., 0., 1., 0., 1.]);
        let expected = Mat4::from_scale(Vec3::new(2., 1., 1.)) * shear;
        assert_eq!(pose.worlds[1], expected);
        assert!(pose.worlds[2].abs_diff_eq(expected * Mat4::from_translation(Vec3::Y), 1e-6));
        assert!(asset.exact_local(1).is_some() && asset.exact_local(0).is_none());
        // A scene track on the joint.
        let mut cache = SourceCache::default();
        let track = serde_json::json!({"animation":[{"tracks":[{"path":["nodes","actor","nodes","Shear","rotation"],
            "keys":[[0,[0,0,0,1]],[1,[0,0,0.38268343,0.9238795]]]}]}]});
        let error = actor(&doc, &buffers, track, &mut cache).err().context("a track on a sheared joint was accepted")?;
        assert!(format!("{error:#}").contains("imported joint \"Shear\""), "{error:#}");
        // A clip channel on the joint.
        let (doc, buffers, _) = gltf::import_slice(serde_json::to_vec(&sheared(true))?)?;
        let mut cache = SourceCache::default();
        let clip = serde_json::json!({"animation":[{"clip":{"target":"actor"}}]});
        let error = actor(&doc, &buffers, clip, &mut cache).err().context("a clip on a sheared joint was accepted")?;
        assert!(format!("{error:#}").contains("imported joint \"Shear\""), "{error:#}");
        // IK through the joint refuses the edit and names the joint.
        let (doc, buffers, _) = gltf::import_slice(serde_json::to_vec(&sheared(false))?)?;
        let mut cache = SourceCache::default();
        let (asset, _) = actor(&doc, &buffers, serde_json::json!({}), &mut cache)?;
        let owner: vork_scene::Node = vork_scene::v2::from_test_value(serde_json::json!(
            {"type":"asset","name":"actor","file":"fixture.gltf","rig":[{"ik":["Root","Shear","Leaf"],"target":"actor"}]}))?;
        let error = asset.bind_rig(&doc, 0, &owner).err().context("IK on a sheared joint was accepted")?;
        assert!(format!("{error:#}").contains("imported joint \"Shear\""), "{error:#}");
        Ok(())
    }

    #[test]
    fn a_unit_shear_beside_a_large_stretch_keeps_its_matrix_and_refuses_edits() -> Result<()> {
        // Audit 366-8: columns (100000,0,0), (1,1,0), (0,0,1). A tolerance from
        // the longest column passed the rebuilt Y column (0,√2,0), dropping the
        // shear: the leaf moved a unit in X and edits were permitted.
        let doc = serde_json::json!({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[
            {"name":"Wide","matrix":[100000,0,0,0, 1,1,0,0, 0,0,1,0, 0,0,0,1],"children":[1]},
            {"name":"Leaf","translation":[0,1,0]}]});
        let (doc, buffers, _) = gltf::import_slice(serde_json::to_vec(&doc)?)?;
        let mut cache = SourceCache::default();
        let (asset, _) = actor(&doc, &buffers, serde_json::json!({}), &mut cache)?;
        assert!(asset.exact_local(0).is_some());
        let leaf = asset.pose(0.).worlds[1].w_axis.truncate();
        assert!(leaf.abs_diff_eq(Vec3::new(1., 1., 0.), 1e-5), "leaf at {leaf}");
        let track = serde_json::json!({"animation":[{"tracks":[{"path":["nodes","actor","nodes","Wide","rotation"],
            "keys":[[0,[0,0,0,1]],[1,[0,0,0.38268343,0.9238795]]]}]}]});
        let error = actor(&doc, &buffers, track, &mut cache).err().context("an edit of the sheared joint was accepted")?;
        assert!(format!("{error:#}").contains("imported joint \"Wide\""), "{error:#}");
        Ok(())
    }

    #[test]
    fn matrix_locals_decode_once_for_binding_playback_and_retarget() -> Result<()> {
        // A mirrored matrix-only local: canonical channels put the odd sign
        // on X, and the asset's bind locals, its pose and a retarget skeleton
        // all read that same decode.
        let q = Quat::from_rotation_z(0.6);
        let m = Mat4::from_scale_rotation_translation(Vec3::new(1., -2., 1.), q, Vec3::new(0., 1., 0.));
        let doc = serde_json::json!({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[
            {"name":"Mirror","matrix":m.to_cols_array(),"children":[1]},{"name":"Leaf","translation":[1,0,0]}]});
        let (doc, buffers, _) = gltf::import_slice(serde_json::to_vec(&doc)?)?;
        let mut cache = SourceCache::default();
        let (asset, _) = actor(&doc, &buffers, serde_json::json!({}), &mut cache)?;
        let local = &asset.nodes[0].1;
        assert!(local.scale[0] < 0. && local.scale[1] > 0. && local.scale[2] > 0., "{local:?}");
        assert!(asset.nodes[0].3.is_none());
        assert_eq!(local, &fk::gltf_local(&doc.nodes().next().unwrap()).local);
        let pose = asset.pose(0.);
        assert!(pose.worlds[0].abs_diff_eq(m, 1e-5));
        let locals: Vec<_> = asset.nodes.iter().map(|n| n.1.clone()).collect();
        let parents: Vec<_> = asset.nodes.iter().map(|n| n.0).collect();
        let (worlds, frames) = fk::walk(&parents, &locals, |i| asset.nodes[i].3);
        assert!(worlds[0].abs_diff_eq(pose.worlds[0], 1e-6));
        assert!(frames[0].determinant() < 0.);
        Ok(())
    }
}
