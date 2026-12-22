//! Compositions on nodes (END-STATE-API §7): a node with `composition: {space: "3d"}` inside a canvas is a
//! closed 3D world, rendered to one picture and placed in the canvas; a node with `composition: {space: "2d"}`
//! inside a 3D world is a canvas, seen in the world through a picture of it (`images.X.render.root`). A
//! `{space: "2d"}` node inside a canvas paints its children to one picture, inline.
//!
//! Each such part is a document of its own, drawn by its own renderer: [`Scene::composition_scene`] is the
//! part (its children as the nodes, its tracks, the shared resources), and [`Scene::without_compositions`] the
//! document around it, where the part's node stays, empty, with its own fields and clock. Tracks move with the
//! nodes they key: the scene's tracks on nodes inside a part, and the part node's own layers that key its
//! children. Everything inside a part reads the part node's local time (§8 rule 7).
use super::*;
use std::collections::BTreeSet;

impl Scene {
    /// The space the document's own nodes are in.
    fn own_space(&self) -> Space {
        if self.is_canvas() { Space::Canvas } else { Space::World }
    }
    /// The nodes that start a part of another space, outermost first (not those inside another part). In a canvas
    /// these are worlds; in a world, canvases.
    pub fn composition_parts(&self) -> Vec<&Node> {
        let mut parts = Vec::new();
        self.visit_space_nodes(|node, part| { if part { parts.push(node); } });
        parts
    }
    /// Visit the document's own nodes. A node starting another space is reported
    /// as a part, whose children belong to that part's document.
    pub fn visit_space_nodes<'a>(&'a self, mut visit: impl FnMut(&'a Node, bool)) {
        walk_space(&self.nodes, self.own_space(), false, &mut |node, boundary, _| visit(node, boundary));
    }
    /// Whether some part still holds its nodes (a part emptied by `without_compositions` holds none).
    pub fn has_composition_parts(&self) -> bool {
        self.composition_parts().iter().any(|node| !node.children.is_empty())
    }
    /// The node named `name` and its ancestors, outermost first.
    fn node_with_ancestors(&self, name: &str) -> Option<(&Node, Vec<&Node>)> {
        fn visit<'a>(nodes: &'a [Node], name: &str, chain: &mut Vec<&'a Node>) -> Option<&'a Node> {
            for node in nodes {
                if node.name == name { return Some(node); }
                chain.push(node);
                if let Some(found) = visit(&node.children, name, chain) { return Some(found); }
                chain.pop();
            }
            None
        }
        let mut chain = Vec::new();
        visit(&self.nodes, name, &mut chain).map(|node| (node, chain))
    }
    /// Whether `name` is a node whose composition makes it a 2D canvas.
    pub fn is_canvas_node(&self, name: &str) -> bool {
        self.node_with_ancestors(name).is_some_and(|(node, _)| node.composition.as_ref().is_some_and(|c| c.space == Space::Canvas))
    }
    /// Whether `name` is a node whose composition makes it a closed 3D world.
    #[cfg(test)]
    pub fn is_world_node(&self, name: &str) -> bool {
        self.node_with_ancestors(name).is_some_and(|(node, _)| node.composition.as_ref().is_some_and(|c| c.space == Space::World))
    }
    /// The images that are pictures of a canvas node (`render.root` names it), with that node's name.
    pub fn canvas_pictures(&self) -> Vec<(&str, &str)> {
        let canvases: BTreeSet<_> = self.composition_parts().into_iter()
            .filter(|node| node.composition.as_ref().is_some_and(|c| c.space == Space::Canvas))
            .map(|node| node.name.as_str()).collect();
        self.images.iter().filter_map(|(name, image)| {
            let root = image.render.as_ref()?.root.as_deref()?;
            canvases.contains(root).then_some((name.as_str(), root))
        }).collect()
    }

    /// The document without the inside of its parts: each part's node keeps its own fields, clock and the layers
    /// that key it, and loses its children and the tracks that key them. A document that has no part, and no
    /// material reading an image it does not hold, is that document already and is lent, not copied.
    pub fn without_compositions(&self) -> Result<std::borrow::Cow<'_, Scene>> {
        let reads_held_images = |material: &Material| material.image_names()
            .all(|name| self.images.contains_key(name));
        if self.composition_parts().is_empty() && self.materials.values().all(reads_held_images) {
            return Ok(std::borrow::Cow::Borrowed(self));
        }
        let mut inside = BTreeSet::new();
        let readers = self.media_readers();
        let mut boundaries = Vec::new();
        walk_space(&self.nodes, self.own_space(), false, &mut |node, boundary, clocked| {
            if boundary { boundaries.push(Boundary::new(self, &readers, node, clocked)); }
        });
        let (animation, parts) = self.partition(boundaries, Projection::Parent)?;
        let mut placement = BTreeMap::new();
        let mut canvases = BTreeSet::new();
        for part in parts {
            inside.extend(part.inside);
            if part.node.composition.as_ref().unwrap().space == Space::Canvas { canvases.insert(part.node.name.clone()); }
            placement.insert(part.node.name.as_str(), part.placement);
        }
        fn hollow(nodes: &[Node], placement: &mut BTreeMap<&str, Vec<NodeLayer>>) -> Vec<Node> {
            nodes.iter().map(|node| {
                if let Some(layers) = placement.remove(node.name.as_str()) {
                    node.clone_with(Vec::new(), layers)
                } else {
                    node.clone_with(hollow(&node.children, placement), node.animation.clone())
                }
            }).collect()
        }
        let mut out = self.clone_with(hollow(&self.nodes, &mut placement), animation);
        for image in out.images.values_mut() {
            if let Some(root) = image.render.as_ref().and_then(|r| r.root.clone()).filter(|root| canvases.contains(root)) {
                image.render = None;
                image.picture_of = Some(root);
            }
        }
        // Pictures wholly inside another composition are installed by that composition.
        out.images.retain(|_, image| image.render.as_ref().and_then(|r| r.root.as_ref()).is_none_or(|root| !inside.contains(root)));
        let fields = out.fields_mut();
        let images = &fields.images;
        fields.materials.retain(|_, material| material.image_names().all(|name| images.contains_key(name)));
        Ok(std::borrow::Cow::Owned(out))
    }

    /// The part that starts at node `name`, as a document of its own: the node's children as its nodes, drawn at
    /// `resolution` px. A canvas keeps the node's `viewBox`; a world is drawn with the document's render
    /// settings through its selected camera, with transparent film by default. Its tracks are the document's
    /// tracks on its nodes and the part node's own layers that key them (paths from the node become paths from
    /// the scene). A part under a node clock reads that clock, so the document's tracks on its nodes, in scene
    /// seconds, are refused there.
    pub fn composition_scene(&self, name: &str, resolution: [u32; 2]) -> Result<Scene> {
        let (node, ancestors) = self.node_with_ancestors(name).with_context(|| format!("no node {name:?}"))?;
        let composition = node.composition.as_ref().with_context(|| format!("node {name:?} has no composition"))?;
        let clocked = node.has_clock() || ancestors.iter().any(|a| a.has_clock());
        let (_, mut parts) = self.partition(vec![Boundary::new(self, &self.media_readers(), node, clocked)], Projection::Child)?;
        let Boundary { inside, animation, uses_world_render, .. } = parts.pop().unwrap();
        let mut part = self.clone_with(node.children.clone(), animation);
        // Pictures of nodes outside the part, and what reads them, stay outside.
        part.images.retain(|_, image| image.render.as_ref().and_then(|r| r.root.as_ref()).is_none_or(|root| inside.contains(root)));
        let fields = part.fields_mut();
        let images = &fields.images;
        fields.materials.retain(|_, material| material.image_names().all(|name| images.contains_key(name)));
        part.render = Render {
            resolution, fps: self.render.fps, duration: self.render.duration.clone(),
            camera: composition.camera.clone(), background: composition.background.clone().unwrap_or(Background::Mode(BackgroundMode::Transparent)), settings: self.render.settings.clone(), ..Render::default()
        };
        if uses_world_render {
            part.render.motion_blur = self.render.motion_blur.clone();
            part.render.aovs.clone_from(&self.render.aovs);
        }
        match composition.space {
            Space::Canvas => {
                part.composition = Some(composition.clone());
                part.simulation = None;
            }
            Space::World => {
                let mut local = composition.clone();
                local.camera = None;
                local.background = None;
                part.composition = Some(local);
            }
        }
        Ok(part)
    }

    /// The checks of a document with parts: node names are unique across all of it, the document around the parts
    /// is checked as a document, and so is every part. A world in a canvas selects its own camera; a canvas in a world
    /// is seen through a picture of it.
    pub(super) fn validate_parts(&self, require_camera: bool, require_selection: bool) -> Result<()> {
        fn names<'a>(nodes: &'a [Node], seen: &mut BTreeSet<&'a str>) -> Result<()> {
            for node in nodes {
                ensure!(node.name.is_empty() || seen.insert(&node.name), "duplicate node name {:?}; node names must be unique", node.name);
                names(&node.children, seen)?;
            }
            Ok(())
        }
        names(&self.nodes, &mut BTreeSet::new())?;
        self.without_compositions()?.validate_with_camera(require_camera, require_selection)?;
        for node in self.composition_parts() {
            let name = &node.name;
            ensure!(!name.is_empty(), "a node with a composition needs a name");
            let space = node.composition.as_ref().expect("a part has a composition").space;
            let resolution = match space {
                Space::World => {
                    let [_, _, w, h] = self.canvas_view_box();
                    [w.round().max(1.) as u32, h.round().max(1.) as u32]
                }
                Space::Canvas => {
                    let pictures: Vec<&Image> = self.images.values().filter(|image| image.render.as_ref().and_then(|r| r.root.as_deref()) == Some(name.as_str())).collect();
                    ensure!(!pictures.is_empty(), "node {name:?}: a canvas in a 3D world is seen through a picture of it; name it in an image's render.root");
                    pictures[0].render.as_ref().expect("a picture renders").resolution
                }
            };
            let part = match space { Space::World => self.world_part(name, resolution)?, Space::Canvas => self.composition_scene(name, resolution)? };
            part.validate_content(true).with_context(|| format!("node {name:?}"))?;
        }
        Ok(())
    }
    /// The world that starts at node `name` (a node with `composition: {space: "3d"}` in a canvas), drawn at
    /// `resolution` px through its selected camera.
    pub fn world_part(&self, name: &str, resolution: [u32; 2]) -> Result<Scene> {
        let part = self.composition_scene(name, resolution)?;
        let count = part.unselected_camera_count(&part.render);
        ensure!(count != Some(0), "node {name:?}: the world picture needs a camera in this world");
        if let Some(count) = count {
            ensure!(count <= 1,
            "node {name:?}: this world has {count} cameras; choose composition.camera or key it on the world node");
        }
        Ok(part)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Projection {
    Parent,
    Child,
}

/// A projection borrows the source tracks so routing never clones keys that belong
/// exclusively to another destination. Capture the loop domain once, before filtering.
struct AuthoredLayer<'a> {
    settings: Layer,
    tracks: &'a [Track],
    span: PartitionSpan,
}

impl<'a> AuthoredLayer<'a> {
    fn new(settings: Layer, tracks: &'a [Track]) -> Result<Self> {
        let span = settings.track_partition_span(tracks)?;
        Ok(Self { settings, tracks, span })
    }

    fn project(&self, tracks: Vec<Track>, keep_clip: bool) -> Option<Layer> {
        let clip = self.settings.clip.is_some() && keep_clip;
        if tracks.is_empty() && !clip { return None; }
        let mut layer = self.settings.clone();
        if tracks.len() != self.tracks.len() { layer.partition_span = self.span.clone(); }
        layer.tracks = (!clip).then_some(tracks);
        Some(layer)
    }
}

/// Track destinations and lowered paths are decided together. Both projections of
/// a document use this operation, including the placement layers left on its nodes.
struct Boundary<'a> {
    node: &'a Node,
    inside: BTreeSet<String>,
    resources: BTreeMap<&'static str, BTreeSet<String>>,
    reads_any: bool,
    uses_world_render: bool,
    clocked: bool,
    animation: Vec<Layer>,
    placement: Vec<NodeLayer>,
    scene_targets: BTreeSet<Vec<String>>,
}

impl<'a> Boundary<'a> {
    fn new(scene: &Scene, readers: &MediaReaders<'_>, node: &'a Node, clocked: bool) -> Self {
        let space = node.composition.as_ref().unwrap().space;
        let mut inside = BTreeSet::new();
        descendants(&node.children, &mut inside);
        let mut resources = BTreeMap::<_, BTreeSet<_>>::new();
        let mut reads_any = space == Space::World;
        readers.visit_pixels(node, |drawing| {
            let boundary = drawing.composition.as_ref().is_some_and(|c| c.space != space);
            reads_any |= boundary;
            readers.drawing_reads(drawing, |read| {
                let (table, name) = read.resource();
                resources.entry(table).or_default().insert(name.to_owned());
            });
            !boundary
        });
        let mut uses_world_render = space == Space::World;
        if !uses_world_render && (scene.render.motion_blur.is_some() || !scene.render.aovs.is_empty()) {
            walk_space(&node.children, space, false, &mut |_, boundary, _| uses_world_render |= boundary);
        }
        Self { node, inside, resources, reads_any, uses_world_render, clocked, animation: vec![], placement: vec![], scene_targets: Default::default() }
    }

    fn camera(&self, path: &[String]) -> bool {
        self.node.composition.as_ref().unwrap().space == Space::World && path == ["composition","camera"]
    }

    fn relative_path(&self, path: &[String]) -> Result<Option<Vec<String>>> {
        if self.camera(path) { return Ok(Some(vec!["render".into(),"camera".into()])); }
        let mut remaining = path;
        let mut at = self.node;
        while remaining.first().is_some_and(|s| s == "children") {
            let name = remaining.get(1).with_context(|| format!("track {}: name a child node", display_path(path)))?;
            at = at.children.iter().find(|n| n.name == *name)
                .with_context(|| format!("track {}: node {:?} has no child {name:?}", display_path(path), at.name))?;
            remaining = &remaining[2..];
        }
        Ok((remaining.len() != path.len()).then(|| ["nodes".into(),at.name.clone()].into_iter().chain(remaining.iter().cloned()).collect()))
    }

    fn owned_layers(&mut self, scene: &Scene, projection: Projection) -> Result<()> {
        for layer in &self.node.animation {
            scene.validate_owned_layer(self.node, layer)?;
            let source = AuthoredLayer::new(Layer::from_node(layer), layer.tracks.as_deref().unwrap_or_default())?;
            let mut child = Vec::new();
            let mut parent = Vec::new();
            for track in source.tracks {
                if let Some(path) = self.relative_path(&track.path)? {
                    if self.scene_targets.contains(&path) { return Err(targets::owner_conflict(display_path(&path))); }
                    if projection == Projection::Child {
                        let mut moved = track.clone();
                        moved.path = path;
                        child.push(moved);
                    }
                } else if projection == Projection::Parent {
                    parent.push(track.clone());
                }
            }
            let moved_clip = layer.clip.as_ref().is_some_and(|clip| self.inside.contains(&clip.target));
            if let Some(clip) = &layer.clip {
                if self.scene_targets.contains(&vec!["clip".into(),clip.target.clone()]) {
                    return Err(targets::owner_conflict(format!("clip {:?}",clip.target)));
                }
            }
            match projection {
                Projection::Child => {
                    if let Some(mut part) = source.project(child, moved_clip) {
                        // Node layer names are local to their authored owner.
                        part.name = None;
                        self.animation.push(part);
                    }
                }
                Projection::Parent => {
                    if let Some(part) = source.project(parent, !moved_clip) {
                        self.placement.push(NodeLayer {
                            partition_span: part.partition_span, name: part.name, tracks: part.tracks,
                            clip: part.clip, weight: part.weight, blend: part.blend, offset: part.offset,
                            speed: part.speed, looping: part.looping,
                        });
                    }
                }
            }
        }
        Ok(())
    }
}

impl Scene {
    fn partition<'a>(
        &'a self, mut parts: Vec<Boundary<'a>>, projection: Projection,
    ) -> Result<(Vec<Layer>, Vec<Boundary<'a>>)> {
        let mut parent = Vec::new();
        let mut named = BTreeMap::<&str, Vec<bool>>::new();
        // Weight controls can only refer forward. Walking backwards gives each
        // controller all destinations of its target, including transitive controls.
        for layer in self.animation.iter().rev() {
            ensure!(layer.tracks.is_some() != layer.clip.is_some(), "layer requires exactly one of tracks or clip");
            let settings = Layer {
                tracks: None, name: layer.name.clone(), clip: layer.clip.clone(), blend: layer.blend,
                weight: layer.weight, offset: layer.offset, speed: layer.speed, looping: layer.looping,
                source_span: layer.source_span, source_clock_span: layer.source_clock_span.clone(),
                partition_span: layer.partition_span.clone(),
            };
            let source = AuthoredLayer::new(settings, layer.tracks.as_deref().unwrap_or_default())?;
            if let Some(name) = &layer.name { validate_name(name)?; }
            let mut outer = Vec::new();
            let mut children = vec![Vec::new(); parts.len()];
            let mut destinations = vec![false; parts.len() + 1];
            let mut keep_outer = false;
            for track in source.tracks {
                let weights = match track.path.as_slice() {
                    [a,name,w] if a == "animation" && w == "weight" => {
                        let destinations = named.get(name.as_str());
                        ensure!(destinations.is_some() || !self.animation.iter().any(|l| l.name.as_ref() == Some(name)),
                            "track {}: layer weight must be keyed from a lower layer (earlier in animation)", display_path(&track.path));
                        destinations
                    }
                    _ => None,
                };
                let mut keep = weights.is_none_or(|dest| dest[parts.len()]);
                for (i, part) in parts.iter_mut().enumerate() {
                    let path = &track.path;
                    let name = &part.node.name;
                    let camera = matches!(path.as_slice(), [table,n,tail @ ..] if table == "nodes" && n == name && part.camera(tail));
                    let local = camera || keys_node_in(path, &part.inside);
                    let shared = matches!(path.as_slice(), [table,n,..] if part.resources.get(table.as_str()).is_some_and(|s| s.contains(n)))
                        || (part.reads_any && matches!(path.first().map(String::as_str),Some("materials" | "images")));
                    let shutter = part.uses_world_render && keys_shutter(track);
                    if !local && !shared && !shutter && !weights.is_some_and(|dest| dest[i]) { continue; }
                    if part.clocked {
                        let path = display_path(path);
                        if shutter { bail!("track {path}: node {name:?} has its own clock; use a static shutter for worlds in this composition"); }
                        if shared { bail!("track {path}: a material or image keyed in scene seconds inside node {name:?}, which has its own clock, is not built yet"); }
                        bail!("track {path}: node {name:?} has its own clock, which everything in its composition reads; key this from the node's animation");
                    }
                    let target = if camera { vec!["render".into(),"camera".into()] } else { path.clone() };
                    if projection == Projection::Child {
                        let mut moved = track.clone();
                        moved.path = target.clone();
                        children[i].push(moved);
                    }
                    part.scene_targets.insert(target);
                    destinations[i] = true;
                    if local || (shutter && self.is_canvas()) { keep = false; }
                }
                keep_outer |= keep;
                if keep && projection == Projection::Parent { outer.push(track.clone()); }
            }
            let mut outer_clip = true;
            for (i, (part, tracks)) in parts.iter_mut().zip(children).enumerate() {
                let clip = layer.clip.as_ref().filter(|c| part.inside.contains(&c.target));
                if let Some(c) = clip {
                    let name = &part.node.name;
                    ensure!(!part.clocked, "track a clip: node {name:?} has its own clock, which everything in its composition reads; key this from the node's animation");
                    part.scene_targets.insert(vec!["clip".into(),c.target.clone()]);
                    outer_clip = false;
                }
                destinations[i] |= clip.is_some();
                if projection == Projection::Child {
                    part.animation.extend(source.project(tracks, clip.is_some()));
                }
            }
            let empty = layer.tracks.as_ref().is_some_and(Vec::is_empty);
            destinations[parts.len()] = keep_outer || empty || (outer_clip && layer.clip.is_some());
            if projection == Projection::Parent {
                parent.extend(source.project(outer, outer_clip).or_else(|| empty.then(|| layer.clone())));
            }
            if let Some(name) = &layer.name {
                ensure!(named.insert(name, destinations).is_none(), "duplicate animation layer name {name:?}; layer names must be unique");
            }
        }
        parent.reverse();
        for part in &mut parts {
            part.animation.reverse();
            part.owned_layers(self, projection)?;
        }
        Ok((parent, parts))
    }
}

/// Visit each drawing node, stopping at a crossing to a different space.
fn walk_space<'a>(nodes: &'a [Node], space: Space, parent_clock: bool, visit: &mut impl FnMut(&'a Node, bool, bool)) {
    for node in nodes {
        let boundary = node.composition.as_ref().is_some_and(|c| c.space != space);
        let clocked = parent_clock || node.has_clock();
        visit(node, boundary, clocked);
        if !boundary { walk_space(&node.children, space, clocked, visit); }
    }
}

/// Every named node under `nodes`.
fn descendants(nodes: &[Node], out: &mut BTreeSet<String>) {
    for node in nodes {
        if !node.name.is_empty() { out.insert(node.name.clone()); }
        descendants(&node.children, out);
    }
}
/// Whether a scene track path keys a node in `names`.
fn keys_node_in(path: &[String], names: &BTreeSet<String>) -> bool {
    path.first().map(String::as_str) == Some("nodes") && path.get(1).is_some_and(|name| names.contains(name))
}
fn keys_shutter(track: &Track) -> bool {
    track.path == ["render", "motion_blur", "shutter"]
}

#[cfg(test)]
mod tests {
    use super::*;
    fn scene(value: serde_json::Value) -> std::result::Result<Scene, String> {
        Scene::from_json(&serde_json::to_vec(&value).unwrap()).map_err(|e| format!("{e:#}"))
    }
    fn world() -> serde_json::Value {
        serde_json::json!({"name":"shot","composition":{"space":"3d"},"time":{"speed":2},"children":[
            {"type":"camera","name":"cam","translation":[0,0,5]},
            {"name":"spin","children":[{"type":"mesh","name":"box","geometry":"g"}]}],
            "animation":[{"tracks":[{"path":["children","spin","rotation"],"keys":[[0,{"euler":[0,0,0]}],[1,{"euler":[0,1,0]}]]},
                {"path":["opacity"],"keys":[[0,0],[1,1]]}]}]})
    }
    #[test]
    fn extraction_only_copies_keys_for_the_retained_destination() {
        use super::super::animation::CLONED_INLINE_KEYS;
        use serde_json::json;
        const KEYS: usize = 4096;
        for worlds in [32, 1] {
            let nodes: Vec<_> = (0..worlds).map(|i| json!({
                "name":format!("shot{i}"), "composition":{"space":"3d"},
                "children":[{"type":"camera","name":format!("camera{i}")}]
            })).collect();
            let keys: Vec<_> = (0..KEYS).map(|i| json!([i, i as f32 / KEYS as f32])).collect();
            let doc = scene(json!({
                "version":2, "composition":{"space":"2d"}, "nodes":nodes,
                "materials":{"shared":{"inputs":{"specular_roughness":0.5}}},
                "animation":[{"tracks":[{"path":["materials","shared","inputs","specular_roughness"],"keys":keys}]}]
            })).unwrap();
            CLONED_INLINE_KEYS.set(0);
            let parent = doc.without_compositions().unwrap();
            let parent_copies = CLONED_INLINE_KEYS.get();
            CLONED_INLINE_KEYS.set(0);
            let child = doc.composition_scene("shot0", [64, 32]).unwrap();
            let child_copies = CLONED_INLINE_KEYS.get();
            assert_eq!(parent.animation.len(), 1);
            assert_eq!(child.animation.len(), 1);
            println!("{worlds} worlds: {parent_copies} parent keys copied, {child_copies} child keys copied");
            assert!(parent_copies <= KEYS && child_copies <= KEYS, "{worlds} worlds: {parent_copies} parent keys copied, {child_copies} child keys copied");
        }
    }

    fn geometry() -> serde_json::Value {
        serde_json::json!({"p":{"type":"vec3","data":[[0,0,0],[1,0,0],[0,1,0]]}})
    }
    #[test]
    fn canvas_worlds_keep_the_scene_shutter_aovs_and_resolved_profile() {
        let mut document = serde_json::json!({
            "version": 2, "composition": {"space": "2d"},
            "render": {"motion_blur": {"shutter": 0.75, "position": "end"},
                "aovs": [{"name": "mask", "type": "value"}]},
            "animation": [
                {"tracks": [{"path": ["animation", "shutter", "weight"], "keys": [[0, 1], [1, 0.5]]}]},
                {"name": "shutter", "tracks": [{"path": ["render", "motion_blur", "shutter"],
                    "keys": [[0, 0.75], [1, 0.25]]}]}
            ],
            "nodes": [{"name": "shot", "composition": {"space": "3d"},
                "children": [{"name": "cam", "type": "camera"}]}]
        });
        let mut canvas = scene(document.clone()).unwrap();
        let mut profile = Profile::load("std/path").unwrap();
        profile.blocks.sampling.noise_target = None;
        let settings = profile.resolve(&Default::default()).unwrap();
        canvas.apply_settings(settings.clone()).unwrap();

        let world = canvas.world_part("shot", [64, 32]).unwrap();
        assert_eq!(world.render.motion_blur, canvas.render.motion_blur);
        assert_eq!(world.render.aovs, canvas.render.aovs);
        assert_eq!(world.render.settings, settings);
        assert!(!world.render.settings.integrator.path().unwrap().quality.adaptive.enabled);
        assert_eq!(world.animation[0].tracks.as_ref().unwrap()[0].path, ["animation", "shutter", "weight"]);
        assert!(keys_shutter(&world.animation[1].tracks.as_ref().unwrap()[0]));
        assert!(canvas.without_compositions().unwrap().animation.is_empty());
        let previs = Profile::load("std/previs").unwrap();
        let settings = previs.resolve(&Default::default()).unwrap();
        for keys in [None, Some(serde_json::json!([[0, 0], [1, 0]])), Some(document["animation"][1]["tracks"][0]["keys"].clone())] {
            let mut document = document.clone();
            if let Some(keys) = keys {
                document["render"]["motion_blur"]["shutter"] = serde_json::json!(0);
                document["animation"][1]["tracks"][0]["keys"] = keys;
            } else {
                document.as_object_mut().unwrap().remove("animation");
            }
            let mut canvas = scene(document).unwrap();
            canvas.apply_settings(settings.clone()).unwrap();
            let world = canvas.world_part("shot", [64, 32]).unwrap();
            assert!(world.render.settings.pinhole_instant);
            assert_eq!(world.render.motion_blur, canvas.render.motion_blur);
        }

        document["nodes"][0]["time"] = serde_json::json!({"speed": 2});
        assert!(scene(document.clone()).unwrap_err().contains("use a static shutter for worlds in this composition"));
        document["nodes"] = serde_json::json!([]);
        assert!(scene(document.clone()).unwrap_err().contains("the 2D canvas has no shutter"));
        document.as_object_mut().unwrap().remove("animation");
        document["render"].as_object_mut().unwrap().remove("motion_blur");
        assert!(scene(document).unwrap_err().contains("the 2D canvas has only a color channel"));
    }

    #[test]
    fn composition_view_named_inline_and_default_on_root_and_nested_worlds() {
        for view in [serde_json::Value::Null, serde_json::json!("grade"),
            serde_json::json!({"program":"std/standard","inputs":{"exposure":1}})] {
            for nested in [false, true] {
                let mut doc = serde_json::json!({"version":2,
                    "materials":{"grade":{"program":"std/standard","inputs":{"exposure":2}}},
                    "buffers":geometry(),"geometry":{"g":{"attributes":{"POSITION":"p"}}}});
                if nested {
                    let mut node = world();
                    if !view.is_null() { node["composition"]["view"] = view.clone(); }
                    node["composition"]["color_space"] = serde_json::json!("Linear Rec.709");
                    doc["composition"] = serde_json::json!({"space":"2d"});
                    doc["nodes"] = serde_json::json!([node]);
                } else {
                    doc["composition"] = serde_json::json!({"space":"3d","color_space":"Linear Rec.709"});
                    if !view.is_null() { doc["composition"]["view"] = view.clone(); }
                    doc["nodes"] = serde_json::json!([{"type":"camera"}]);
                }
                let loaded = scene(doc).unwrap();
                loaded.validate().unwrap();
                // Serialization must retain the authored choice without exposing render.display.
                let serialized = serde_json::to_vec(&loaded.content_json().unwrap()).unwrap();
                assert!(!String::from_utf8_lossy(&serialized).contains("\"display\""));
                let loaded = if nested { loaded } else { Scene::from_json(&serialized).unwrap() };
                let part = if nested { loaded.composition_scene("shot", [320,180]).unwrap() } else { loaded };
                let part = Scene::from_json(&serde_json::to_vec(&part.content_json().unwrap()).unwrap()).unwrap();
                let (name, material) = part.view_material().unwrap();
                assert_eq!(material.program, if view.is_null() { "std/agx" } else { "std/standard" });
                if view.is_string() { assert_eq!(name.as_deref(), Some("grade")); }
            }
        }
        let default = scene(serde_json::json!({"version":2,"nodes":[{"type":"camera"}]})).unwrap();
        assert_eq!(default.view_material().unwrap().1.program, "std/agx");
        let canvas = scene(serde_json::json!({"version":2,"composition":{"space":"2d"},
            "buffers":geometry(),"geometry":{"g":{"attributes":{"POSITION":"p"}}},"nodes":[world()]})).unwrap();
        assert_eq!(canvas.view_material().unwrap().1.program, "std/standard");
        assert_eq!(canvas.composition_scene("shot", [32,32]).unwrap().view_material().unwrap().1.program, "std/agx");
    }

    #[test]
    fn a_canvas_takes_every_working_space_and_keeps_it_through_extraction() {
        for space in ["sRGB", "Display P3", "Linear Rec.709", "Linear Rec.2020", "ACEScg"] {
            let expected = serde_json::from_value::<WorkingColorSpace>(serde_json::json!(space)).unwrap();
            let root = scene(serde_json::json!({"version":2,"composition":{"space":"2d","color_space":space},
                "nodes":[{"type":"path","d":"M0 0H8V8H0Z","fill":"red"}]})).unwrap();
            assert_eq!(root.composition.as_ref().unwrap().working_space(), expected);
            // A canvas shown in a world keeps its own space through extraction.
            let world = scene(serde_json::json!({"version":2,"buffers":geometry(),"geometry":{"g":{"attributes":{"POSITION":"p"}}},
                "images":{"ui":{"render":{"root":"panel","resolution":[256,128]}}},
                "materials":{"screen":{"inputs":{"emission_color":{"image":"ui"}}}},
                "nodes":[{"type":"camera","name":"cam"},{"type":"mesh","name":"tv","geometry":"g","materials":["screen"]},
                    {"name":"panel","composition":{"space":"2d","color_space":space},"children":[
                        {"name":"label","type":"path","d":"M0 0H10V10Z","fill":"red"}]}]})).unwrap();
            assert_eq!(world.composition_scene("panel", [256, 128]).unwrap().composition.as_ref().unwrap().working_space(), expected);
            // A canvas inside a canvas paints inline in its parent, in the parent's encoding.
            let inline = scene(serde_json::json!({"version":2,"composition":{"space":"2d"},
                "nodes":[{"name":"inner","composition":{"space":"2d","color_space":space}}]}))
                .and_then(|s| s.validate().map_err(|e| format!("{e:#}"))).unwrap_err();
            assert!(inline.contains("composition.color_space on a canvas inside a canvas is not built yet"), "{inline}");
        }
        // Omitted, a canvas is sRGB.
        let default = scene(serde_json::json!({"version":2,"composition":{"space":"2d"},"nodes":[]})).unwrap();
        assert_eq!(default.composition.as_ref().unwrap().working_space(), WorkingColorSpace::Srgb);
    }

    #[test]
    fn composition_view_refuses_unsupported_spaces_bindings_and_old_spellings() {
        for nested in [false, true] {
            for (field, value, expected) in [
                ("view", serde_json::json!("missing"), "unknown material missing"),
                ("color_space", serde_json::json!("ACEScg"), "this working space is not built yet"),
                ("display", serde_json::Value::Null, "use composition.view"),
                ("viewBox", serde_json::json!([0,0,1,1]), "a world is framed by its camera"),
            ] {
                let mut composition = serde_json::json!({"space":"3d"});
                composition[field] = value;
                let doc = if nested {
                    let mut node = world(); node["composition"] = composition;
                    serde_json::json!({"version":2,"composition":{"space":"2d"},"nodes":[node],
                        "buffers":geometry(),"geometry":{"g":{"attributes":{"POSITION":"p"}}}})
                } else { serde_json::json!({"version":2,"composition":composition,"nodes":[{"type":"camera"}]}) };
                let error = scene(doc).and_then(|s| s.validate().map_err(|e| format!("{e:#}"))).unwrap_err();
                assert!(error.contains(expected), "{error}");
            }
        }
        for field in ["output", "outputs"] {
            let error = scene(serde_json::json!({"version":2,field:{"display":"Rec.2100-PQ"}})).unwrap_err();
            assert!(error.contains("outputs are render-call destinations"), "{error}");
        }
        for field in ["display", "view"] {
            let error = scene(serde_json::json!({"version":2,"render":{field:null}})).unwrap_err();
            assert!(error.ends_with("use composition.view; see vork help upgrade"), "{error}");
        }
        let error = scene(serde_json::json!({"version":2,"composition":{"space":"2d","view":null}})).unwrap_err();
        assert!(error.contains("null is not a view"));
    }

    #[test]
    fn a_world_in_a_canvas_is_a_document_of_its_own() {
        let doc = serde_json::json!({"version":2,"composition":{"space":"2d"},"render":{"resolution":[320,180]},
            "buffers":geometry(),"geometry":{"g":{"attributes":{"POSITION":"p"}}},"nodes":[world()]});
        let canvas = scene(doc.clone()).unwrap();
        let outer = canvas.without_compositions().unwrap();
        assert!(outer.nodes[0].children.is_empty() && outer.is_world_node("shot"));
        // The node keeps the layer keying its own opacity; the one keying its child moves into the world.
        assert_eq!(outer.nodes[0].animation[0].tracks.as_ref().unwrap().len(), 1);
        let inner = canvas.composition_scene("shot", [320, 180]).unwrap();
        assert!(!inner.is_canvas() && inner.nodes.len() == 2);
        assert_eq!(inner.animation[0].tracks.as_ref().unwrap()[0].path, ["nodes", "spin", "rotation"]);
        assert!(inner.render.background.transparent());
        // A scene track on a node inside a clocked world is refused in one line; two cameras are refused.
        let mut keyed = doc.clone();
        keyed["animation"] = serde_json::json!([{"tracks":[{"path":["nodes","box","translation"],"keys":[[0,[0,0,0]]]}]}]);
        let error = scene(keyed).unwrap_err();
        assert!(error.contains("node \"shot\" has its own clock") && error.lines().count() == 1, "{error}");
        let mut two = doc.clone();
        two["nodes"][0]["children"].as_array_mut().unwrap().push(serde_json::json!({"type":"camera","name":"cam2"}));
        assert!(scene(two).unwrap_err().contains("this world has 2 cameras; choose composition.camera"));
    }
    #[test]
    fn world_pictures_select_cameras_in_their_own_scope() {
        let mut document = serde_json::json!({"version":2,"composition":{"space":"2d"},"nodes":[
            {"name":"first","composition":{"space":"3d","background":"environment"},"children":[
                {"type":"camera","name":"a"},{"type":"camera","name":"b"}],
             "animation":[{"tracks":[{"path":["composition","camera"],"keys":[[0,"a"],[1,"b"]]}]}]},
            {"name":"second","composition":{"space":"3d","camera":"c","background":[0.1,0.2,0.3]},
             "children":[{"type":"camera","name":"c"}]}]});
        let canvas = scene(document.clone()).unwrap();
        let first = canvas.world_part("first", [64,32]).unwrap();
        assert_eq!(first.render.background, Background::Mode(BackgroundMode::Environment));
        assert_eq!(first.animation[0].tracks.as_ref().unwrap()[0].path, ["render","camera"]);
        let second = canvas.world_part("second", [64,32]).unwrap();
        assert_eq!(second.render.camera.as_deref(), Some("c"));
        assert_eq!(second.render.background, Background::Color([0.1,0.2,0.3]));
        document["nodes"][1]["composition"]["camera"] = "a".into();
        assert!(scene(document).unwrap_err().contains("camera node"));
    }
    #[test]
    fn a_canvas_in_a_world_is_seen_through_a_picture() {
        let doc = serde_json::json!({"version":2,"buffers":geometry(),"geometry":{"g":{"attributes":{"POSITION":"p"}}},
            "images":{"ui":{"render":{"root":"panel","resolution":[256,128]}}},
            "materials":{"screen":{"inputs":{"emission_color":{"image":"ui"}}}},
            "nodes":[{"type":"camera","name":"cam"},{"type":"mesh","name":"tv","geometry":"g","materials":["screen"]},
                {"name":"panel","composition":{"space":"2d","viewBox":[0,0,512,256]},"children":[
                    {"name":"label","type":"path","d":"M0 0H10V10Z","fill":"red","active":[0,1]}]}]});
        let world = scene(doc.clone()).unwrap();
        assert_eq!(world.canvas_pictures(), vec![("ui", "panel")]);
        assert!(world.image_order(None).unwrap().is_empty(), "a canvas's picture is not a 3D capture");
        let canvas = world.composition_scene("panel", [256, 128]).unwrap();
        assert!(canvas.is_canvas() && canvas.canvas_view_box() == [0., 0., 512., 256.]);
        let mut unseen = doc.clone();
        unseen["images"] = serde_json::json!({});
        unseen["materials"] = serde_json::json!({});
        unseen["nodes"][1]["materials"] = serde_json::json!([]);
        assert!(scene(unseen).unwrap_err().contains("a canvas in a 3D world is seen through a picture of it"));
        let mut camera = doc;
        camera["images"]["ui"]["render"]["camera"] = "cam".into();
        assert!(scene(camera).unwrap_err().contains("images.ui.render.camera: a canvas's picture has no camera"));
    }
    #[test]
    fn nested_pictures_belong_to_their_own_world() {
        let doc = serde_json::json!({"version":2,
            "render":{"motion_blur":{"shutter":0.75},"aovs":[{"name":"mask","type":"value"}]},
            "animation":[{"tracks":[{"path":["render","motion_blur","shutter"],"keys":[[0,0.75],[1,0.25]]}]}],
            "images":{"outer":{"render":{"root":"panel","resolution":[64,32]}},
                      "inner":{"render":{"root":"inner_panel","resolution":[64,32]}}},
            "materials":{"inner_material":{"inputs":{"emission_color":{"image":"inner"}}},
                "paint":{"graph":{"nodes":{"texture":{"op":"image","image":"inner"}},
                    "surface":{"op":"open_pbr_surface","base_color":{"node":"texture"}}}}},
            "nodes":[{"type":"camera","name":"camera"},
                {"name":"panel","composition":{"space":"2d"},"children":[
                    {"name":"world","composition":{"space":"3d"},"children":[
                        {"type":"camera","name":"inner_camera"},
                        {"name":"inner_panel","composition":{"space":"2d"},"children":[
                            {"name":"another_world","composition":{"space":"3d"},"children":[
                                {"type":"camera","name":"deep_camera"}]}]}]}]}]});
        let world = scene(doc).unwrap();
        assert_eq!(world.canvas_pictures(), vec![("outer", "panel")]);
        let outer = world.without_compositions().unwrap();
        assert!(!outer.images.contains_key("inner"));
        assert!(!outer.materials.contains_key("inner_material"));
        assert!(!outer.materials.contains_key("paint"));
        let canvas = world.composition_scene("panel", [64,32]).unwrap();
        let inner = canvas.world_part("world", [64,32]).unwrap();
        assert_eq!(inner.canvas_pictures(), vec![("inner", "inner_panel")]);
        assert!(inner.materials.contains_key("paint"));
        let panel = inner.composition_scene("inner_panel", [64, 32]).unwrap();
        let deep = panel.world_part("another_world", [64, 32]).unwrap();
        assert!(!deep.materials.contains_key("paint"));
        assert_eq!(deep.render.motion_blur, world.render.motion_blur);
        assert_eq!(deep.render.aovs, world.render.aovs);
        assert!(keys_shutter(&deep.animation[0].tracks.as_ref().unwrap()[0]));
    }

    #[test]
    fn a_part_keeps_the_material_tracks_it_or_a_world_inside_it_reads() {
        // world → canvas `panel` → world → canvas `inner_panel`, whose view is the keyed material `lift`.
        let doc = serde_json::json!({"version":2,
            "images":{"outer":{"render":{"root":"panel","resolution":[64,32]}},
                      "inner":{"render":{"root":"inner_panel","resolution":[64,32]}},
                      "plain":{"render":{"root":"plain_panel","resolution":[64,32]}}},
            "materials":{"inner_material":{"inputs":{"emission_color":{"image":"inner"}}},
                         "lift":{"program":"std/standard","inputs":{"exposure":0}}},
            "nodes":[{"type":"camera","name":"camera"},
                {"name":"plain_panel","composition":{"space":"2d"},"children":[{"name":"mark","type":"path","d":"M0 0H10V10Z","fill":"red"}]},
                {"name":"panel","composition":{"space":"2d"},"children":[
                    {"name":"world","composition":{"space":"3d"},"children":[
                        {"type":"camera","name":"inner_camera"},
                        {"name":"inner_panel","composition":{"space":"2d","view":"lift"},"children":[
                            {"name":"label","type":"path","d":"M0 0H10V10Z","fill":"red"}]}]}]}],
            "animation":[{"tracks":[{"path":["materials","lift","inputs","exposure"],"keys":[[0,0],[1,1]]}]}]});
        let world = scene(doc).unwrap();
        let keyed = |part: &Scene| part.animation.iter().flat_map(|layer| layer.tracks.iter().flatten())
            .any(|track| track.path.iter().map(String::as_str).eq(["materials", "lift", "inputs", "exposure"]));
        // The outer canvas binds no view of its own, but the world inside it reads the track's material.
        let canvas = world.composition_scene("panel", [64,32]).unwrap();
        assert!(keyed(&canvas));
        let inner = canvas.world_part("world", [64,32]).unwrap();
        assert!(keyed(&inner));
        let viewed = inner.composition_scene("inner_panel", [64,32]).unwrap();
        assert!(keyed(&viewed) && viewed.view_material().unwrap().0.as_deref() == Some("lift"));
        // A canvas with no world inside and no view of that name reads no material.
        assert!(world.composition_scene("plain_panel", [64,32]).unwrap().animation.is_empty());
    }

    #[test]
    fn canvas_keeps_inputs_of_authored_and_keyed_path_paints() {
        let doc = serde_json::json!({"version":2,
            "images":{"screen":{"render":{"root":"canvas","resolution":[64,48]}}},
            "programs":{"shade":{"source":"struct Inputs {float gain;}; float4 paint(PaintContext c, Inputs i) { return i.gain.xxxx; }"}},
            "materials":{"first":{"program":"shade","inputs":{"gain":0}},"later":{"program":"shade","inputs":{"gain":0}}},
            "nodes":[{"type":"camera","name":"cam"},{"name":"canvas","composition":{"space":"2d"},"children":[
                {"name":"ink","type":"path","d":"M0 0H10V10Z","fill":{"material":"first"},
                 "animation":[{"tracks":[{"path":["fill"],"keys":[[0,{"material":"first"}],[1,{"material":"later"}]]}]}]}]}],
            "animation":[{"tracks":[{"path":["materials","first","inputs","gain"],"keys":[[0,0],[1,1]]},
                                   {"path":["materials","later","inputs","gain"],"keys":[[0,0],[1,1]]}]}]});
        let world = scene(doc).unwrap();
        let canvas = world.composition_scene("canvas", [64,48]).unwrap();
        assert_eq!(canvas.animation[0].tracks.as_ref().unwrap().len(), 2);
    }

    #[test]
    fn canvas_extraction_keeps_static_and_keyed_run_materials() {
        let world = scene(serde_json::json!({
            "version":2, "nodes":[{"type":"camera","name":"camera"}, {"name":"panel",
                "composition":{"space":"2d"},"children":[{"type":"text","name":"label","font":"font.ttf",
                    "content":[{"content":"A","fill":{"material":"ink"}}]}]}],
            "images":{"panelimg":{"render":{"root":"panel","resolution":[64,32]}}},
            "materials":{"ink":{"program":"brush","inputs":{"x":0}},
                         "other":{"program":"brush","inputs":{"x":0}}},
            "programs":{"brush":{"source":"struct Inputs { float x; }; float4 paint(PaintContext c,Inputs i){return float4(i.x,0,0,1);}"}},
            "animation":[{"tracks":[
                {"path":["materials","ink","inputs","x"],"keys":[[0,0],[1,1]]},
                {"path":["materials","other","inputs","x"],"keys":[[0,0],[1,1]]},
                {"path":["nodes","label","glyphs",0,"fill"],"keys":[[0,{"material":"other"}]]}
            ]}]
        })).unwrap();
        let canvas = world.composition_scene("panel", [64,32]).unwrap();
        let tracks = |scene: &Scene| scene.animation[0].tracks.as_ref().unwrap().iter()
            .map(|track| track.path.clone()).collect::<Vec<_>>();
        assert_eq!(tracks(&canvas), tracks(&world));
    }

    #[test]
    fn movie_paint_time_tracks_follow_the_canvas_resource() {
        let mut doc = serde_json::json!({"version":2,
            "images":{"outer":{"render":{"root":"panel","resolution":[64,32]}},"clip":{"file":"clip.mp4"}},
            "nodes":[{"type":"camera","name":"camera"},
                {"name":"panel","composition":{"space":"2d"},"children":[
                    {"name":"movie","type":"path","d":"M0 0H64V32H0Z","fill":{"image":"clip","fit":"fill"}}]}],
            "animation":[{"tracks":[{"path":["images","clip","time"],"keys":[[0,2],[1,0]]}]}]});
        for node in [
            serde_json::json!({"name":"movie","type":"path","d":"M0 0H64V32H0Z","fill":{"image":"clip","fit":"fill"}}),
            serde_json::json!({"name":"movie","type":"text","content":"A","font":"font.ttf","fill":{"image":"clip"}}),
            serde_json::json!({"name":"movie","type":"text","font":"font.ttf","content":[{"content":"A","stroke":{"image":"clip"}}]}),
        ] {
            doc["nodes"][1]["children"][0] = node;
            let world = scene(doc.clone()).unwrap();
            let canvas = world.composition_scene("panel", [64,32]).unwrap();
            assert_eq!(canvas.animation.len(), 1);
            assert_eq!(canvas.media_readers().node_media_at(0, &canvas.nodes[0]), vec!["clip"]);
        }
    }

}
