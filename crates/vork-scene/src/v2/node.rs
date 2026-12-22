use super::*;
use serde::de::{DeserializeSeed, MapAccess, Visitor, value::{MapAccessDeserializer, StringDeserializer}};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum MaskType {
    #[default]
    Luminance,
    Alpha,
}

impl MaskType {
    fn is_luminance(&self) -> bool { *self == Self::Luminance }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "kebab-case")]
pub enum MixBlendMode {
    #[default]
    Normal,
    Multiply, Screen, Overlay, Darken, Lighten, ColorDodge, ColorBurn,
    HardLight, SoftLight, Difference, Exclusion, Hue, Saturation, Color, Luminosity,
}

impl MixBlendMode {
    fn is_normal(&self) -> bool { *self == Self::Normal }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum Isolation {
    #[default]
    Auto,
    Isolate,
}

impl Isolation {
    fn is_auto(&self) -> bool { *self == Self::Auto }
}

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(remote = "Self")]
pub struct Node {
    #[serde(default)]
    #[schemars(extend("x-source" = "vork (explicit contract/technique choice)", "x-help-path" = "node.name", "x-help" = "string; globally unique, including imported nodes"))]
    pub name: String,
    #[serde(skip)]
    #[schemars(skip)]
    session_view: bool,
    /// glTF node TRS, written directly on the node (`translation`, `rotation`, `scale`).
    #[serde(default, flatten)]
    pub transform: Transform,
    #[schemars(extend("x-source" = "Blender Track To constraint (vork target shorthand)", "x-help-path" = "node.target", "x-help" = "node-name|[x,y,z]|null; aims -Z, world Y up; rotation is an offset on top; camera point targets are animatable in world space; for named targets animate the named node's translation"))]
    pub target: Option<AimTarget>,
    #[serde(default)]
    #[schemars(extend("x-source" = "vork (explicit contract/technique choice)", "x-help-path" = "node.children", "x-help" = "node[]"))]
    pub children: Vec<Node>,
    #[serde(default, flatten)]
    pub visibility: Visibility,
    #[serde(default)]
    #[schemars(extend("x-source" = "vork (explicit contract/technique choice)", "x-help-path" = "node.light_link_tags", "x-help" = "string[]; matched by light illuminates/shadowed_by; inherited"))]
    pub light_link_tags: Vec<String>,
    #[schemars(extend("x-source" = "vork (explicit contract/technique choice)", "x-help-path" = "node.pass_index", "x-help" = format!("u32|null; {MIN_OBJECT_ID}..{MAX_OBJECT_ID}; object ID")))]
    pub pass_index: Option<u32>,
    /// Cycles holdout: transparent black on transparent film; opaque black otherwise.
    #[serde(default)]
    #[schemars(extend("x-source" = "Blender Cycles Object.is_holdout", "x-help-path" = "node.is_holdout", "x-help" = "bool; RGB 0; alpha 0 on transparent background, 1 on opaque background"))]
    pub is_holdout: bool,
    /// Cycles shadow catcher. Combined treats this surface as a holdout.
    #[serde(default)]
    #[schemars(extend("x-source" = "Blender Cycles Object.is_shadow_catcher", "x-help-path" = "node.is_shadow_catcher", "x-help" = concat!(
        "bool; shadow_catcher channel is material light with CG / without CG, unclamped; zero baseline gives neutral 1; CG light on an otherwise unlit catcher cannot be represented. ",
        "In fog, the shadow ratio matches the change in light on a real surface under the same conditions. ",
        "The plate drawn on opaque film can look too bright because it skips dimming by fog in front of the catcher. ",
        "Composite over the photograph or use a real surface for the final picture. ",
        "Bounded fog shadows the catcher like any other rendered object. ",
        "For haze already in the photograph, set `is_shadow_catcher: true` on the fog's carrier node to include it on both sides of the ratio, like world fog, and avoid adding its shadow to the plate"
    )))]
    pub is_shadow_catcher: bool,
    /// 2D canvas only: the node's whole picture, children included, placed once (CSS opacity).
    #[serde(default = "canvas::one", skip_serializing_if = "canvas::is_one", deserialize_with = "super::numeric")]
    #[schemars(extend("default" = 1.0, "x-source" = "CSS opacity", "x-help-path" = "node.opacity", "x-help" = "number; 2D; 0..1; the node's picture, children included, placed once"))]
    pub opacity: f32,
    /// 2D canvas only: the named node's shape clips this node, drawn in this node's coordinates (SVG
    /// clip-path, userSpaceOnUse).
    #[serde(default, rename = "clip-path", skip_serializing_if = "Option::is_none")]
    #[schemars(extend("x-source" = "SVG 2 / CSS Masking clip-path", "x-help-path" = "node.clip-path", "x-help" = "node-name|null; 2D; that node's shape, in this node's coordinates, clips this node; it is not painted itself"))]
    pub clip_path: Option<String>,
    /// 2D canvas only: the named node's picture masks this node, drawn in this node's
    /// coordinates (SVG mask, userSpaceOnUse).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("x-source" = "SVG 2 / CSS Masking mask", "x-help-path" = "node.mask", "x-help" = "node-name|null; 2D; that node's picture, in this node's coordinates, masks this node; it is not painted itself"))]
    pub mask: Option<String>,
    /// How this picture supplies coverage when another node references it as a mask.
    #[serde(default, rename = "mask-type", skip_serializing_if = "MaskType::is_luminance")]
    #[schemars(extend("default" = "luminance", "x-source" = "CSS Masking mask-type", "x-help-path" = "node.mask-type", "x-help" = "luminance|alpha"))]
    pub mask_type: MaskType,
    #[serde(default, rename = "mix-blend-mode", skip_serializing_if = "MixBlendMode::is_normal")]
    #[schemars(extend("default" = "normal", "x-source" = "CSS Compositing and Blending mix-blend-mode", "x-help-path" = "node.mix-blend-mode", "x-help" = "normal|multiply|screen|overlay|darken|lighten|color-dodge|color-burn|hard-light|soft-light|difference|exclusion|hue|saturation|color|luminosity"))]
    pub mix_blend_mode: MixBlendMode,
    #[serde(default, skip_serializing_if = "Isolation::is_auto")]
    #[schemars(extend("default" = "auto", "x-source" = "CSS Compositing and Blending isolation", "x-help-path" = "node.isolation", "x-help" = "auto|isolate"))]
    pub isolation: Isolation,
    /// 2D canvas only: CSS filter functions over the node's picture, in order.
    /// The blur length is the Gaussian standard deviation before transforms.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("x-source" = "CSS Filter Effects filter", "x-help-path" = "node.filter", "x-help" = "string|null; 2D; blur(), brightness(), contrast(), drop-shadow(), grayscale(), hue-rotate(), invert(), opacity(), saturate(), sepia(); nonzero lengths require px; blur length is the Gaussian standard deviation before transforms"))]
    pub filter: Option<String>,
    /// Sound source and gain over this node's complete subtree mix.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("x-source" = "Web Audio (gain); vork sound", "x-help-path" = "node.audio", "x-help" = "{file,gain}|null; file relative to scene; gain defaults to 1 and scales source plus children; active mutes, visible does not; node time controls playback and pitch"))]
    pub audio: Option<Audio>,
    /// When the node exists, in parent seconds. Off: no picture, no sound, no evaluation, children included.
    #[serde(default, skip_serializing_if = "Active::is_default")]
    #[schemars(extend("x-source" = "vork (node existence; Unity active)", "x-help-path" = "node.active", "x-help" = "true|false|[start,end); parent seconds; false removes picture and sound, children included; a window starts the clock at start; a boolean is keyable (step)"))]
    pub active: Active,
    /// The clock for node-owned animation and media: local = offset + (parent - start) * speed, wrapped or held in the trimmed section.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("x-source" = "vork (node clock)", "x-help-path" = "node.time", "x-help" = "{start,offset,duration,speed,loop}|null; node-owned animation/media clock; time-reading programs, conflicting movie clocks and scene-time tracks inside retimed compositions refuse; null inherits parent/active-window clock"))]
    pub time: Option<NodeClock>,
    /// Layers evaluated on this node's clock; paths start at this node.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    #[schemars(extend("x-source" = "vork (node-owned animation)", "x-help-path" = "node.animation", "x-help" = "layer[]; tracks on this node's clock in content seconds; paths start here; a property has one owner; the clock cannot key itself"))]
    pub animation: Vec<NodeLayer>,
    /// Ordered positional IK constraints evaluated after animation.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    #[schemars(extend("x-help-path" = "node.rig", "x-help" = "ordered IK records; target and optional pole are scene nodes"))]
    pub rig: Vec<Rig>,
    /// `{space: "2d"}`: a canvas whose children paint to one picture; `{space: "3d"}`, in a canvas: a closed
    /// 3D world rendered to one picture and placed in the canvas (END-STATE-API §7).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("x-source" = "END-STATE-API §7", "x-help-path" = "node.composition", "x-help" = "composition|null; 2d: a canvas, its children painted to one picture; in a 3D world seen through an image's render.root; 3d: in a canvas, a world picture the size of the canvas's box; composition.camera selects its camera (infer the only camera), composition.background defaults to transparent"))]
    pub composition: Option<Composition>,
    /// Tool data: any JSON object, kept with the node and read back by `ask`. Rendering ignores it,
    /// so serializing the typed scene (its identity and every session comparison) leaves it out.
    #[serde(default, skip_serializing)]
    #[schemars(extend("x-source" = "glTF 2.0 extras", "x-help-path" = "node.extras", "x-help" = "object|null; free-form JSON for tools, such as their own IDs; rendering ignores it; read back with ask field nodes.NAME.extras; a session open that changes only extras keeps the installation (reuse: reused)"))]
    pub extras: Option<serde_json::Map<String, serde_json::Value>>,
    #[serde(flatten)]
    pub kind: NodeKind,
}

impl Clone for Node {
    fn clone(&self) -> Self {
        self.clone_with(self.children.clone(), self.animation.clone())
    }
}

impl Node {
    /// Internal camera and material identities cannot match authored names.
    #[doc(hidden)]
    pub const SESSION_VIEW_NAME: &str = "/~view";
    #[doc(hidden)]
    pub const SESSION_VIEW_MATERIAL: &str = "__vork_view";

    #[doc(hidden)]
    pub fn session_view(transform: Transform) -> Result<Self, serde_json::Error> {
        let mut node: Self = serde_json::from_value(serde_json::json!({
            "type": "camera", "name": Self::SESSION_VIEW_NAME, "material": Self::SESSION_VIEW_MATERIAL
        }))?;
        node.transform = transform;
        node.session_view = true;
        Ok(node)
    }

    #[doc(hidden)]
    pub fn is_session_view(&self) -> bool {
        self.session_view && self.name == Self::SESSION_VIEW_NAME
    }

    pub(super) fn clone_with(&self, children: Vec<Node>, animation: Vec<NodeLayer>) -> Self {
        Self {
            name: self.name.clone(),
            session_view: self.session_view,
            transform: self.transform.clone(),
            target: self.target.clone(),
            children,
            visibility: self.visibility.clone(),
            light_link_tags: self.light_link_tags.clone(),
            pass_index: self.pass_index,
            is_holdout: self.is_holdout,
            is_shadow_catcher: self.is_shadow_catcher,
            opacity: self.opacity,
            clip_path: self.clip_path.clone(),
            mask: self.mask.clone(),
            mask_type: self.mask_type,
            mix_blend_mode: self.mix_blend_mode,
            isolation: self.isolation,
            filter: self.filter.clone(),
            audio: self.audio.clone(),
            active: self.active.clone(),
            time: self.time.clone(),
            animation,
            rig: self.rig.clone(),
            composition: self.composition.clone(),
            extras: self.extras.clone(),
            kind: self.kind.clone(),
        }
    }
}

impl<'de> Deserialize<'de> for Node {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct NodeVisitor;

        impl<'de> Visitor<'de> for NodeVisitor {
            type Value = Node;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a node object")
            }

            fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Node, A::Error> {
                let mut fields = NodeFields { map, camera_authored: false };
                let mut node = Node::deserialize(MapAccessDeserializer::new(&mut fields))?;
                if !fields.camera_authored {
                    node.visibility.camera = match &node.kind {
                        NodeKind::Light { shape, radius, angle, .. } => match shape {
                            LightShape::Point | LightShape::Spot => *radius == 0.,
                            LightShape::Sun => *angle == 0.,
                            LightShape::Rectangle | LightShape::Ellipse | LightShape::Environment => true,
                        },
                        _ => true,
                    };
                }
                Ok(node)
            }
        }

        deserializer.deserialize_map(NodeVisitor)
    }
}

// Observe the flat visibility key while the derived reader decodes the values.
// In particular, it reads children directly as nodes, without buffering their subtrees.
struct NodeFields<A> {
    map: A,
    camera_authored: bool,
}

impl<'de, A: MapAccess<'de>> MapAccess<'de> for NodeFields<A> {
    type Error = A::Error;

    fn next_key_seed<K: DeserializeSeed<'de>>(&mut self, seed: K) -> Result<Option<K::Value>, A::Error> {
        let Some(key) = self.map.next_key::<String>()? else { return Ok(None); };
        self.camera_authored |= key == "visible_camera";
        seed.deserialize(StringDeserializer::new(key)).map(Some)
    }

    fn next_value_seed<V: DeserializeSeed<'de>>(&mut self, seed: V) -> Result<V::Value, A::Error> {
        self.map.next_value_seed(seed)
    }
}

impl Serialize for Node {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        Node::serialize(self, serializer)
    }
}

// Keep the strict derived variant fields; omission alone selects a plain group.
impl<'de> Deserialize<'de> for NodeKind {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let mut value = serde_json::Value::deserialize(deserializer)?;
        // Node-kind values are numeric program inputs, not scene clocks.
        super::lower_numeric_json(&mut value).map_err(serde::de::Error::custom)?;
        if let Some(object) = value.as_object_mut() {
            object.entry("type").or_insert_with(|| serde_json::json!("node"));
        }
        NodeKind::deserialize(value).map_err(serde::de::Error::custom)
    }
}
impl Serialize for NodeKind {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        NodeKind::serialize(self, serializer)
    }
}
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
/// Visibility is ANDed with ancestors. Reflections and diffuse transport query
/// scene geometry independently of camera visibility. Diffuse visibility controls AO
/// and indirect occlusion; specular visibility controls reflected appearance.
pub struct Visibility {
    #[schemars(extend("x-source" = "vork visibility primitive", "x-help-path" = "node.visible", "x-help" = "bool; false hides the subtree and disables its lights; animatable (step)"))]
    pub visible: bool,
    #[schemars(extend("x-source" = "Blender Object.visible_camera", "x-help-path" = "node.visible_camera", "x-help" = "bool"))]
    #[serde(rename = "visible_camera")]
    pub camera: bool,
    #[schemars(extend("x-source" = "Blender Object.visible_shadow", "x-help-path" = "node.visible_shadow", "x-help" = "bool; lights must stay true (a light without shadows: shadowed_by [])"))]
    #[serde(rename = "visible_shadow")]
    pub shadow: bool,
    #[schemars(extend("x-source" = "Blender Object.visible_diffuse", "x-help-path" = "node.visible_diffuse", "x-help" = "bool"))]
    #[serde(rename = "visible_diffuse")]
    pub diffuse: bool,
    #[schemars(extend("x-source" = "Blender Object.visible_glossy", "x-help-path" = "node.visible_glossy", "x-help" = "bool"))]
    #[serde(rename = "visible_glossy")]
    pub glossy: bool,
    #[schemars(extend("x-source" = "Blender Object.visible_transmission", "x-help-path" = "node.visible_transmission", "x-help" = "bool; object visibility to transmission rays; lights must stay true"))]
    #[serde(rename = "visible_transmission")]
    pub transmission: bool,
}
impl Default for Visibility {
    fn default() -> Self {
        Self {
            visible: true,
            camera: true,
            shadow: true,
            diffuse: true,
            glossy: true,
            transmission: true,
        }
    }
}
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(remote = "Self", tag = "type", rename_all = "snake_case", deny_unknown_fields)]
#[schemars(extend("x-help-path" = "node", "x-help-extra" = "node.type: node|mesh|asset|camera|light|text|path; default \"node\"\nasset (glTF cameras): addressed as <asset>/<node-name|#index>"))]
pub enum NodeKind {
    #[schemars(title = "TransformNode")]
    Node {
        /// Fixed placement columns for a 3D subtree. Each row is applied before the children's local transforms.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(extend("x-help-path" = "node.node.instances", "x-help" = "instances|null; fixed TRANSLATION, ROTATION and SCALE buffers place a static 3D subtree"))]
        instances: Option<Instances>,
    },
    #[schemars(title = "MeshNode")]
    Mesh {
        #[schemars(extend("x-source" = "vork (explicit contract/technique choice)", "x-help-path" = "node.mesh.geometry", "x-help" = "geometry-name|inline geometry"))]
        #[schemars(with = "NameOr<Geometry>")]
        geometry: String,
        #[serde(default)]
        #[schemars(extend("x-source" = "OpenPBR Surface 1.1.1", "x-help-path" = "node.mesh.materials", "x-help" = "(material-name|inline material)[]; empty = default std/openpbr with roughness 0.3"))]
        #[schemars(with = "Vec<NameOr<Material>>")]
        materials: Vec<String>,
        #[schemars(extend("x-source" = "vork (explicit contract/technique choice)", "x-help-path" = "node.mesh.instances", "x-help" = "instances|null"))]
        instances: Option<Instances>,
        #[schemars(extend("x-source" = "vork (explicit contract/technique choice)", "x-help-path" = "node.mesh.skin", "x-help" = "skin|null"))]
        skin: Option<Skin>,
        #[serde(default)]
        #[schemars(extend("x-source" = "vork (explicit contract/technique choice)", "x-help-path" = "node.mesh.morph_weights", "x-help" = "{name:number}"))]
        morph_weights: Table<f32>,
    },
    #[schemars(title = "AssetNode")]
    Asset {
        #[schemars(extend("x-source" = "vork (explicit contract/technique choice)", "x-help-path" = "node.asset.file", "x-help" = "file-path"))]
        file: String,
        #[serde(default)]
        #[schemars(extend("x-source" = "vork (explicit contract/technique choice)", "x-help-path" = "node.asset.materials", "x-help" = "Imported material bindings (named or inline). See vork help nodes."))]
        #[schemars(with = "Table<NameOr<Material>>")]
        materials: Table<String>,
        #[serde(default)]
        #[schemars(extend("x-source" = "vork (explicit contract/technique choice)", "x-help-path" = "node.asset.nodes", "x-help" = "Imported node overrides. See vork help nodes."))]
        nodes: Table<AssetNodeOverrides>,
    },
    #[schemars(title = "CameraNode")]
    Camera {
        #[serde(default)]
        #[schemars(extend("x-source" = "vork (programmable camera and sensor)", "x-help-path" = "camera.material", "x-help" = "material-name|inline material|null; omitted = std/camera; optics are program inputs"))]
        #[schemars(with = "Option<NameOr<Material>>")]
        material: Option<String>,
        #[serde(default)]
        #[schemars(extend("x-source" = "Blender CameraDOFSettings.focus_object", "x-help-path" = "camera.focus_object", "x-help" = "node-name|null; camera-axis depth supplied to the program at sample time"))]
        focus_object: Option<String>,
    },
    #[schemars(title = "LightNode")]
    Light {
        #[schemars(extend("x-source" = "vork (explicit contract/technique choice)", "x-help-path" = "light.shape", "x-help" = "sun|point|spot|rectangle|ellipse|environment"))]
        shape: LightShape,
        /// None: LightShape::default_color (white, or Blender's world colour for an
        /// environment without an image).
        #[schemars(extend("x-source" = "Blender 5.2.1 Light.color (Add Light default)", "x-help-path" = "light.color", "x-help" = "RGB"))]
        color: Option<[f32; 3]>,
        /// None: `color` alone. Some(kelvin): `color` × std.color blackbody(kelvin).
        #[schemars(extend("x-source" = "Blender 5.2.1 Light.temperature with use_temperature", "x-help-path" = "light.temperature", "x-help" = "number|null; K; multiplies color; not environment"))]
        temperature: Option<f32>,
        #[schemars(extend("x-source" = "Blender 5.2.1 Light.energy (Add Light default)", "x-help-path" = "light.energy", "x-help" = "number|null; sun W/m²; local W; environment multiplier"))]
        energy: Option<f32>,
        #[serde(default = "constants::sun_angle")]
        #[schemars(extend("x-source" = "Blender 5.2.1 SunLight.angle (Add Light default)", "x-help-path" = "light.angle", "x-help" = "number; sun full angular diameter in radians; 0 = sharp shadows"))]
        angle: f32,
        #[serde(default)]
        #[schemars(extend("x-source" = "Blender 5.2.1 Light.shadow_soft_size (Add Light default)", "x-help-path" = "light.radius", "x-help" = "number; point/spot emitter radius (shadow softness)"))]
        radius: f32,
        #[serde(default)]
        #[schemars(extend("x-source" = "Blender Light Falloff Smooth", "x-help-path" = "light.falloff_smooth", "x-help" = "nonnegative squared scene distance; local emission scales by d²/(d²+falloff_smooth) at sampled distance d"))]
        falloff_smooth: f32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(extend("x-source" = "vork finite local light geometry", "x-help-path" = "light.emitter_shape", "x-help" = "outward_sphere|two_sided_sphere|receiver_facing_disk; finite point and spot emitters; omitted uses profile default"))]
        emitter_shape: Option<EmitterShape>,
        #[serde(default = "constants::spot_size")]
        #[schemars(extend("x-source" = "Blender 5.2.1 SpotLight.spot_size", "x-help-path" = "light.spot_size", "x-help" = "number; full cone angle"))]
        spot_size: f32,
        #[serde(default = "constants::spot_blend")]
        #[schemars(extend("x-source" = "Blender 5.2.1 SpotLight.spot_blend", "x-help-path" = "light.spot_blend", "x-help" = "number; 0..1"))]
        spot_blend: f32,
        #[serde(default = "constants::area_spread")]
        #[schemars(extend("x-source" = "Blender AreaLight.spread", "x-help-path" = "light.spread", "x-help" = "full emission angle in radians for rectangle and ellipse lights; narrowing preserves power and softens the edge"))]
        spread: f32,
        #[serde(default = "constants::area_dimension")]
        #[schemars(extend("x-source" = "Blender 5.2.1 AreaLight.size (Add Light default)", "x-help-path" = "light.size", "x-help" = "number; only rectangle or ellipse lights; rectangle full side, ellipse diameter; size_y sets the second axis"))]
        size: f32,
        #[schemars(extend("x-source" = "Blender 5.2.1 AreaLight square/disk sizing", "x-help-path" = "light.size_y", "x-help" = "number|null; only rectangle or ellipse lights; second side/diameter; omitted = size (square/disk)"))]
        size_y: Option<f32>,
        #[schemars(extend("x-source" = "vork (explicit contract/technique choice)", "x-help-path" = "light.image", "x-help" = "image-name|inline image|null; LM-63 Type C IES (path only); non-environment lights; emits -Z, no peak normalization"))]
        #[schemars(with = "Option<NameOr<Image>>")]
        image: Option<String>,
        /// Scene-linear RGB filter across a rectangle emitter.
        #[schemars(extend("x-source" = "USD Lux RectLight texture:file", "x-help-path" = "light.face_image", "x-help" = "image-name|inline image|null; still image file filtering rectangle emission in scene-linear RGB"))]
        #[schemars(with = "Option<NameOr<Image>>")]
        face_image: Option<String>,
        /// Physical world fog material on an environment light.
        #[schemars(extend("x-source" = "vork (physical medium)", "x-help-path" = "light.medium", "x-help" = "material-name|inline material|null; environment only; authored medium program for world fog"))]
        #[schemars(with = "Option<NameOr<Material>>")]
        medium: Option<String>,
        /// Environment radiance material instance.
        #[schemars(extend("x-source" = "vork (explicit contract/technique choice)", "x-help-path" = "light.material", "x-help" = "material-name|inline material|null; environment program; omitted = uniform color × energy radiance"))]
        #[schemars(with = "Option<NameOr<Material>>")]
        material: Option<String>,
        #[schemars(extend("x-source" = "vork (explicit contract/technique choice)", "x-help-path" = "light.illuminates", "x-help" = "light-link-tag[]|null; receivers with any tag; null=all; []=none"))]
        illuminates: Option<Vec<String>>,
        #[schemars(extend("x-source" = "vork (explicit contract/technique choice)", "x-help-path" = "light.shadowed_by", "x-help" = "light-link-tag[]|null; casters with any tag; null=all; []=none"))]
        shadowed_by: Option<Vec<String>>,
        /// Source light group name for `lightgroup:NAME` passes on `std/path`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(extend("x-source" = "Blender Light.lightgroup", "x-help-path" = "light.lightgroup", "x-help" = "string|null; [A-Za-z_][A-Za-z0-9_]* (not ungrouped); omit for lightgroup:ungrouped"))]
        lightgroup: Option<String>,
    },
    /// 2D canvas only (END-STATE-API §7, text): CSS's names for the properties of text; the origin
    /// is the top-left of the text box; the glyph outlines take SVG's fill, stroke and stroke-width.
    #[schemars(title = "TextNode")]
    Text {
        #[schemars(extend("x-source" = "END-STATE-API §7 (content)", "x-help-path" = "node.content (text)", "x-help" = "string|run[]; position by the text box's top-left; switch content with STEP keys; runs set font and paint; white-space controls newlines"))]
        content: Content,
        #[schemars(extend("x-source" = "END-STATE-API §7 (a font file or a list of files)", "x-help-path" = "node.font (text)", "x-help" = "file-path|file-path[]; scene-relative .ttf/.otf/.ttc/.otc; bundled Aileron Bold (Aileron-Bold.otf) in the vork install's examples/2d/assets/; a list tries families in first-appearance order for each text cluster; font-weight and font-style select a face within each family"))]
        font: FontFiles,
        #[serde(rename = "font-size", default = "text::font_size")]
        #[schemars(extend("default" = 16.0, "x-source" = "CSS font-size", "x-help-path" = "node.font-size (text)", "x-help" = "number; px"))]
        font_size: f32,
        #[serde(rename = "font-weight", default)]
        #[schemars(extend("default" = "normal", "x-source" = "CSS font-weight", "x-help-path" = "node.font-weight (text)", "x-help" = "number|normal|bold"))]
        font_weight: FontWeight,
        #[serde(rename = "font-style", default)]
        #[schemars(extend("x-source" = "CSS font-style", "x-help-path" = "node.font-style (text)", "x-help" = "normal|italic|oblique"))]
        font_style: FontStyle,
        #[serde(rename = "font-variation-settings", default = "text::normal", skip_serializing_if = "text::is_normal")]
        #[schemars(extend("default" = "normal", "x-source" = "CSS font-variation-settings", "x-help-path" = "node.font-variation-settings (text)", "x-help" = "string"))]
        font_variation_settings: String,
        #[serde(rename = "font-feature-settings", default = "text::normal", skip_serializing_if = "text::is_normal")]
        #[schemars(extend("default" = "normal", "x-source" = "CSS font-feature-settings", "x-help-path" = "node.font-feature-settings (text)", "x-help" = "string"))]
        font_feature_settings: String,
        #[serde(rename = "letter-spacing", default)]
        #[schemars(extend("x-source" = "CSS letter-spacing", "x-help-path" = "node.letter-spacing (text)", "x-help" = "number; px"))]
        letter_spacing: f32,
        #[serde(rename = "word-spacing", default)]
        #[schemars(extend("x-source" = "CSS word-spacing", "x-help-path" = "node.word-spacing (text)", "x-help" = "number; px; only 0 is built"))]
        word_spacing: f32,
        #[serde(rename = "line-height", default)]
        #[schemars(extend("default" = "normal", "x-source" = "CSS line-height", "x-help-path" = "node.line-height (text)", "x-help" = "normal|number; a multiple of the font size"))]
        line_height: LineHeight,
        #[serde(rename = "text-align", default)]
        #[schemars(extend("x-source" = "CSS text-align", "x-help-path" = "node.text-align (text)", "x-help" = "start|end|left|right|center|justify"))]
        text_align: TextAlign,
        #[serde(default)]
        #[schemars(extend("x-source" = "CSS direction", "x-help-path" = "node.direction (text)", "x-help" = "ltr|rtl"))]
        direction: Direction,
        #[serde(rename = "white-space", default)]
        #[schemars(extend("x-source" = "CSS white-space", "x-help-path" = "node.white-space (text)", "x-help" = "normal|nowrap|pre-line|pre|pre-wrap; pre and pre-wrap preserve spaces, tabs and line breaks"))]
        white_space: WhiteSpace,
        #[serde(rename = "tab-size", default)]
        #[schemars(extend("default" = 8, "x-source" = "CSS tab-size", "x-help-path" = "node.tab-size (text)", "x-help" = "nonnegative number of space advances or a CSS px length; applies in pre and pre-wrap"))]
        tab_size: TabSize,
        #[serde(rename = "word-break", default)]
        #[schemars(extend("x-source" = "CSS word-break", "x-help-path" = "node.word-break (text)", "x-help" = "normal; the others are not built"))]
        word_break: WordBreak,
        #[serde(rename = "line-break", default)]
        #[schemars(extend("x-source" = "CSS line-break", "x-help-path" = "node.line-break (text)", "x-help" = "auto; the others are not built"))]
        line_break: LineBreak,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(extend("x-source" = "END-STATE-API §7 (width to wrap)", "x-help-path" = "node.width (text)", "x-help" = "number|null; px; lines wrap and align in it; null = no wrapping"))]
        width: Option<f32>,
        #[serde(default = "canvas::black")]
        #[schemars(extend("default" = "#000", "x-source" = "SVG 2 fill; CSS Color 4", "x-help-path" = "node.fill (text)", "x-help" = "\"none\"|CSS colour|CSS gradient|{image, fit: contain|cover|fill|none|null}|{material}"))]
        fill: Paint,
        #[serde(default = "canvas::no_paint")]
        #[schemars(extend("default" = "none", "x-source" = "SVG 2 stroke; CSS Color 4", "x-help-path" = "node.stroke (text)", "x-help" = "\"none\"|CSS colour|CSS gradient|{image, fit: contain|cover|fill|none|null}|{material}; the glyph outlines"))]
        stroke: Paint,
        #[serde(rename = "stroke-width", default = "text::one")]
        #[schemars(extend("default" = 1.0, "x-source" = "SVG 2 stroke-width", "x-help-path" = "node.stroke-width (text)", "x-help" = "number; px"))]
        stroke_width: f32,
    },
    /// 2D canvas only (END-STATE-API §7, path): SVG 2's path data and paint properties, with SVG's
    /// names and meanings; colours are CSS colours.
    #[schemars(title = "PathNode")]
    Path {
        #[serde(default = "canvas::no_path")]
        #[schemars(extend("default" = "none", "x-source" = "SVG 2 path d", "x-help-path" = "node.d (path)", "x-help" = "string; SVG path data, px; \"none\" or empty paints nothing"))]
        d: String,
        #[serde(default = "canvas::black")]
        #[schemars(extend("default" = "#000", "x-source" = "SVG 2 fill; CSS colour and gradient", "x-help-path" = "node.fill (path)", "x-help" = "paint; \"none\"|CSS colour|CSS linear-/radial-/conic-gradient()|{image, fit: contain|cover|fill|none|null}|{material}"))]
        fill: Paint,
        #[serde(rename = "fill-rule", default)]
        #[schemars(extend("x-source" = "SVG 2 fill-rule", "x-help-path" = "node.fill-rule (path)", "x-help" = "nonzero|evenodd"))]
        fill_rule: FillRule,
        #[serde(rename = "fill-opacity", default = "canvas::one")]
        #[schemars(extend("default" = 1.0, "x-source" = "SVG 2 fill-opacity", "x-help-path" = "node.fill-opacity (path)", "x-help" = "number; 0..1"))]
        fill_opacity: f32,
        #[serde(default = "canvas::no_paint")]
        #[schemars(extend("default" = "none", "x-source" = "SVG 2 stroke; CSS colour and gradient", "x-help-path" = "node.stroke (path)", "x-help" = "paint; \"none\"|CSS colour|CSS linear-/radial-/conic-gradient()|{image, fit: contain|cover|fill|none|null}|{material}"))]
        stroke: Paint,
        #[serde(rename = "stroke-width", default = "constants::stroke_width")]
        #[schemars(extend("default" = 1.0, "x-source" = "SVG 2 stroke-width", "x-help-path" = "node.stroke-width (path)", "x-help" = "number; px; 0 paints nothing"))]
        stroke_width: f32,
        #[serde(rename = "stroke-linecap", default)]
        #[schemars(extend("x-source" = "SVG 2 stroke-linecap", "x-help-path" = "node.stroke-linecap (path)", "x-help" = "butt|round|square"))]
        stroke_linecap: LineCap,
        #[serde(rename = "stroke-linejoin", default)]
        #[schemars(extend("x-source" = "SVG 2 stroke-linejoin", "x-help-path" = "node.stroke-linejoin (path)", "x-help" = "miter|round|bevel"))]
        stroke_linejoin: LineJoin,
        #[serde(rename = "stroke-miterlimit", default = "constants::miter_limit")]
        #[schemars(extend("default" = 4.0, "x-source" = "SVG 2 stroke-miterlimit", "x-help-path" = "node.stroke-miterlimit (path)", "x-help" = "number; at least 1"))]
        stroke_miterlimit: f32,
        #[serde(rename = "stroke-dasharray", default)]
        #[schemars(extend("default" = "none", "x-source" = "SVG 2 stroke-dasharray", "x-help-path" = "node.stroke-dasharray (path)", "x-help" = "\"none\"|number[]; px; an odd count repeats; scaled by pathLength"))]
        stroke_dasharray: DashArray,
        #[serde(rename = "stroke-dashoffset", default)]
        #[schemars(extend("x-source" = "SVG 2 stroke-dashoffset", "x-help-path" = "node.stroke-dashoffset (path)", "x-help" = "number; px"))]
        stroke_dashoffset: f32,
        #[serde(rename = "stroke-opacity", default = "canvas::one")]
        #[schemars(extend("default" = 1.0, "x-source" = "SVG 2 stroke-opacity", "x-help-path" = "node.stroke-opacity (path)", "x-help" = "number; 0..1"))]
        stroke_opacity: f32,
        #[serde(rename = "pathLength", default, skip_serializing_if = "Option::is_none")]
        #[schemars(extend("x-source" = "SVG 2 pathLength", "x-help-path" = "node.pathLength (path)", "x-help" = "number|null; the author's total length of d; dash lengths and offset scale by computed/pathLength"))]
        path_length: Option<f32>,
        #[serde(rename = "paint-order", default)]
        #[schemars(with = "String", extend("default" = "normal", "x-source" = "SVG 2 paint-order", "x-help-path" = "node.paint-order (path)", "x-help" = "string; normal, or the layers to paint first out of fill, stroke, markers (\"stroke\" puts the stroke under the fill)"))]
        paint_order: PaintOrder,
    },
}
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(extend("x-help-extra" = "node.asset.nodes.<name>.visible: bool; default true\nnode.asset.nodes.<name>.visible_camera: bool; default true\nnode.asset.nodes.<name>.visible_shadow: bool; default true\nnode.asset.nodes.<name>.visible_diffuse: bool; default true\nnode.asset.nodes.<name>.visible_glossy: bool; default true\nnode.asset.nodes.<name>.visible_transmission: bool; default true"))]
pub struct AssetNodeOverrides {
    #[serde(default, skip_serializing_if = "Table::is_empty")]
    #[schemars(with = "Table<NameOr<Material>>", extend("x-source" = "vork (explicit contract/technique choice)", "x-help-path" = "node.asset.nodes.<name>.materials", "x-help" = "Material bindings on this imported mesh node. They take precedence over asset.materials."))]
    pub materials: Table<String>,
    #[serde(default, flatten)]
    pub visibility: Option<Visibility>,
    #[schemars(extend("x-source" = "vork (explicit contract/technique choice)", "x-help-path" = "node.asset.nodes.<name>.light_link_tags", "x-help" = "string[]|null; replaces inherited tags"))]
    pub light_link_tags: Option<Vec<String>>,
    #[schemars(extend("x-source" = "vork (explicit contract/technique choice)", "x-help-path" = "node.asset.nodes.<name>.pass_index", "x-help" = format!("u32|null; {MIN_OBJECT_ID}..{MAX_OBJECT_ID}; object ID")))]
    pub pass_index: Option<u32>,
}
impl AssetNodeOverrides {
    pub fn material_names<'a>(materials: &'a Table<String>, nodes: &'a Table<Self>) -> impl Iterator<Item = &'a String> {
        materials.values().chain(nodes.values().flat_map(|node| node.materials.values()))
    }
}

/// Aiming references a node origin or a fixed point in world coordinates.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum AimTarget {
    Node(String),
    Point(#[serde(deserialize_with="super::numeric")] [f32; 3]),
}
/// Translation, rotation and scale (glTF node TRS), flat on the node. Rotation is
/// stored as a quaternion; an authored `{"euler": [x,y,z]}` converts losslessly.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct Transform {
    #[schemars(extend("x-source" = "glTF 2.0", "x-help-path" = "node.translation", "x-help" = "[x,y,z]; parent frame"))]
    #[serde(deserialize_with="super::numeric")]
    pub translation: [f32; 3],
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "authored_rotation")]
    #[schemars(with = "Rotation", extend("default" = [0., 0., 0., 1.]))]
    #[schemars(extend("x-source" = "glTF 2.0 (quaternion); Blender XYZ Euler", "x-help-path" = "node.rotation", "x-help" = "[x,y,z,w] quaternion | {euler:[x,y,z]} radians (Blender XYZ)"))]
    // Preserve omission so targets can reject even an authored identity.
    pub rotation: Option<[f32; 4]>,
    #[schemars(extend("x-source" = "glTF 2.0", "x-help-path" = "node.scale", "x-help" = "[x,y,z]; any zero world-scale component hides geometry, including children"))]
    #[serde(deserialize_with="super::numeric")]
    pub scale: [f32; 3],
}
/// An authored rotation: a glTF quaternion or a tagged Euler triple.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged, deny_unknown_fields)]
pub enum Rotation {
    Quaternion(#[serde(deserialize_with="super::numeric")] [f32; 4]),
    Euler {
        /// Radians about X, then Y, then Z (fixed parent axes; Blender XYZ).
        #[serde(deserialize_with="super::numeric")]
        euler: [f32; 3],
    },
}
impl Rotation {
    /// Error text when an authored rotation is neither `[x,y,z,w]` nor `{"euler": [x,y,z]}`.
    pub const FORMAT_ERROR: &'static str =
        "rotation must be [x,y,z,w] (unit quaternion) or {\"euler\": [x,y,z]} (radians, X then Y then Z)";

    /// Parse an authored rotation (`[x,y,z,w]` or `{"euler": [x,y,z]}`) into an XYZW quaternion.
    pub fn parse<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<[f32; 4], D::Error> {
        Self::deserialize(deserializer)
            .map(Self::quaternion)
            .map_err(|_| serde::de::Error::custom(Self::FORMAT_ERROR))
    }

    /// XYZW quaternion; Euler XYZ is R = Rz * Ry * Rx.
    pub fn quaternion(self) -> [f32; 4] {
        match self {
            Self::Quaternion(q) => q,
            Self::Euler { euler: [x, y, z] } => (glam::Quat::from_rotation_z(z)
                * glam::Quat::from_rotation_y(y)
                * glam::Quat::from_rotation_x(x)).to_array(),
        }
    }
}
impl Default for Transform {
    fn default() -> Self {
        Self {
            translation: [0.; 3],
            rotation: None,
            scale: [1.; 3],
        }
    }
}
fn authored_rotation<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<Option<[f32; 4]>, D::Error> {
    Rotation::parse(deserializer).map(Some)
}
impl Transform {
    pub fn resolved_rotation(&self) -> [f32; 4] {
        self.rotation.unwrap_or([0., 0., 0., 1.])
    }
    pub fn rotation_mut(&mut self) -> &mut [f32; 4] {
        self.rotation.get_or_insert([0., 0., 0., 1.])
    }
    pub fn matrix(&self) -> glam::Mat4 {
        glam::Mat4::from_scale_rotation_translation(
            self.scale.into(),
            glam::Quat::from_array(self.resolved_rotation()).normalize(),
            self.translation.into(),
        )
    }
}
/// Testing aid: replace a node document's whole transform (`translation`, `rotation`, `scale`).
#[doc(hidden)]
pub fn set_transform(node: &mut serde_json::Value, trs: serde_json::Value) {
    let Some(node) = node.as_object_mut() else { return };
    for key in ["translation", "rotation", "scale"] { node.remove(key); }
    node.extend(trs.as_object().into_iter().flatten().map(|(k, v)| (k.clone(), v.clone())));
}
impl NodeKind {
    /// Whether this light permits shadow casters.
    pub fn casts_shadows(&self) -> bool {
        matches!(self, Self::Light { shadowed_by, .. } if !shadowed_by.as_ref().is_some_and(Vec::is_empty))
    }
}
macro_rules! kind_style_fields {
    ($field:ident, $access:ident; $($name:literal => $slot:ident),* $(,)?) => {
        match $field {
            $($name => $access!(*$slot, kind),)*
            _ => Err(<serde_json::Error as serde::de::Error>::custom(format!("unknown field `{}`", $field))),
        }
    };
}

// The renderer reads and writes the same typed slots. Authoring documents can omit defaults.
macro_rules! style_fields {
    ($node:ident, $field:ident, $access:ident; $($borrow:tt)*) => {
        match $field {
            // The node's own fields are read from the document as they stand.
            "filter" => $access!($node.filter, node),
            "clip-path" => $access!($node.clip_path, node),
            "isolation" => $access!($node.isolation, node),
            "mix-blend-mode" => $access!($node.mix_blend_mode, node),
            "mask-type" => $access!($node.mask_type, node),
            "mask" => $access!($node.mask, node),
            _ => match &$($borrow)* $node.kind {
                NodeKind::Text { content, font, font_size, font_weight, font_style, font_variation_settings, font_feature_settings,
                    letter_spacing, word_spacing, line_height, text_align, direction, white_space, tab_size, word_break, line_break, width,
                    fill, stroke, stroke_width } => kind_style_fields!($field, $access;
                    "content" => content, "font" => font, "font-size" => font_size, "font-weight" => font_weight,
                    "font-style" => font_style, "font-variation-settings" => font_variation_settings,
                    "font-feature-settings" => font_feature_settings, "letter-spacing" => letter_spacing,
                    "word-spacing" => word_spacing, "line-height" => line_height, "text-align" => text_align,
                    "direction" => direction, "white-space" => white_space, "tab-size" => tab_size, "word-break" => word_break,
                    "line-break" => line_break, "width" => width, "fill" => fill, "stroke" => stroke,
                    "stroke-width" => stroke_width,
                ),
                NodeKind::Path { d, fill, fill_rule, fill_opacity, stroke, stroke_width, stroke_linecap, stroke_linejoin,
                    stroke_miterlimit, stroke_dasharray, stroke_dashoffset, stroke_opacity, path_length, paint_order } => kind_style_fields!($field, $access;
                    "d" => d, "fill" => fill, "fill-rule" => fill_rule, "fill-opacity" => fill_opacity, "stroke" => stroke,
                    "stroke-width" => stroke_width, "stroke-linecap" => stroke_linecap, "stroke-linejoin" => stroke_linejoin,
                    "stroke-miterlimit" => stroke_miterlimit, "stroke-dasharray" => stroke_dasharray,
                    "stroke-dashoffset" => stroke_dashoffset, "stroke-opacity" => stroke_opacity, "pathLength" => path_length,
                    "paint-order" => paint_order,
                ),
                _ => Err(<serde_json::Error as serde::de::Error>::custom(format!("unknown field `{}`", $field))),
            },
        }
    };
}

impl Node {
    /// Write an authored value into one field of this node: a style field a track keys (`fill`, `font-size`,
    /// `d`, `filter`, ...). The value is read as that field reads it from a scene document, numbers included,
    /// and nothing else of the node is touched or read again. `field` is the authored name. A field the node's
    /// kind does not have, or a value the field does not take, is refused and leaves the node as it was.
    pub fn set_field(&mut self, field: &str, value: &serde_json::Value) -> std::result::Result<(), serde_json::Error> {
        // A field of a node kind, read as the kind's reader reads it: the kind's numbers are lowered to `f64`
        // (`NodeKind`'s `Deserialize`), and the kind is a tagged record, whose fields serde reads from a buffer
        // in which a number is already an `f64` or an integer. An `f32` field is therefore that `f64` narrowed,
        // not the nearest `f32` to the number's text; the two differ at a tie. Reading the value as the one
        // field of a tagged record here goes through the same buffer.
        #[derive(Deserialize)]
        #[serde(tag = "record")]
        enum Tagged<T> {
            Field { value: T },
        }
        fn read<T: serde::de::DeserializeOwned>(value: &serde_json::Value) -> std::result::Result<T, serde_json::Error> {
            let mut value = value.clone();
            super::lower_numeric_json(&mut value).map_err(<serde_json::Error as serde::de::Error>::custom)?;
            let mut record = serde_json::Map::new();
            record.insert("record".into(), "Field".into());
            record.insert("value".into(), value);
            let Tagged::Field { value } = serde_json::from_value::<Tagged<T>>(serde_json::Value::Object(record))?;
            Ok(value)
        }
        macro_rules! write {
            ($slot:expr, node) => {{
                $slot = serde_json::from_value(value.clone())?;
                Ok(())
            }};
            ($slot:expr, kind) => {{
                $slot = read(value)?;
                Ok(())
            }};
        }
        style_fields!(self, field, write; mut)
    }

    /// Read one canvas style value, including typed defaults omitted on disk.
    pub fn field_value(&self, field: &str) -> Result<serde_json::Value, serde_json::Error> {
        macro_rules! read {
            ($slot:expr, $owner:ident) => { serde_json::to_value(&$slot) };
        }
        style_fields!(self, field, read;)
    }

    /// This node without its subtree (the renderer flattens the tree once).
    pub fn without_children(&self) -> Self {
        Self {
            name: self.name.clone(),
            session_view: self.session_view,
            transform: self.transform.clone(),
            target: self.target.clone(),
            children: Vec::new(),
            visibility: self.visibility.clone(),
            light_link_tags: self.light_link_tags.clone(),
            pass_index: self.pass_index,
            is_holdout: self.is_holdout, is_shadow_catcher: self.is_shadow_catcher,
            opacity: self.opacity,
            clip_path: self.clip_path.clone(),
            mask: self.mask.clone(),
            mask_type: self.mask_type,
            isolation: self.isolation,
            mix_blend_mode: self.mix_blend_mode,
            filter: self.filter.clone(),
            audio: self.audio.clone(),
            active: self.active.clone(),
            time: self.time.clone(),
            animation: self.animation.clone(),
            rig: self.rig.clone(),
            composition: self.composition.clone(),
            extras: self.extras.clone(),
            kind: self.kind.clone(),
        }
    }
}


#[cfg(test)]
mod field_write_tests {
    use super::*;
    /// A value written into one field gives the node that reading the whole node with that value gives, and is
    /// refused exactly when that reading is.
    #[test]
    fn a_field_written_alone_is_the_node_read_whole_with_it() {
        use serde_json::json;
        let nodes = [
            json!({"type":"path","name":"p","d":"M0 0H16V16H0Z","fill":"#38bdf8","stroke":"red","stroke-width":2,"translation":[0.1,2,0],"opacity":0.3}),
            json!({"type":"text","name":"t","content":"Hi there","font":"a.ttf","font-size":18.5,"width":120,"filter":"blur(2px)"}),
            json!({"name":"g","clip-path":"p"}),
        ];
        let keys = [
            ("fill", json!("blue")), ("fill", json!("none")), ("fill", json!({"image":"i"})), ("fill", json!(3)), ("fill", json!(null)),
            ("stroke", json!("linear-gradient(red, blue)")), ("stroke-width", json!(0.1)), ("stroke-width", json!(3)), ("stroke-width", json!("x")),
            ("fill-opacity", json!(0.30000001192092896)), ("stroke-opacity", json!(1e-7)), ("fill-rule", json!("evenodd")), ("fill-rule", json!("odd")),
            ("stroke-linecap", json!("round")), ("stroke-linejoin", json!("bevel")), ("stroke-miterlimit", json!(2.5)),
            ("stroke-dasharray", json!([4, 2.5])), ("stroke-dasharray", json!("none")), ("stroke-dashoffset", json!(-3)),
            ("pathLength", json!(null)), ("pathLength", json!(100)), ("paint-order", json!("stroke")), ("paint-order", json!("normal")),
            ("d", json!("M0 0L1 1")), ("d", json!(7)),
            ("content", json!("Other")), ("content", json!([{"content":"a"},{"content":"b","fill":"red","font-size":1.0000000596046448,"letter-spacing":1.0000000596046448}])),
            ("content", json!([{"content":"a","stroke":{"image":"i"}}])), ("content", json!([{"text":"a"},{"text":"b","fill":"red"}])), ("content", json!(5)),
            ("font", json!("b.otf")), ("font", json!(["a.ttf","b.ttf"])), ("font-size", json!(12.5)), ("font-size", json!("big")),
            ("font-weight", json!("bold")), ("font-weight", json!(650)), ("font-style", json!("italic")),
            ("font-variation-settings", json!("\"wght\" 500")), ("font-feature-settings", json!("normal")),
            ("letter-spacing", json!(0.1)), ("word-spacing", json!(0)), ("line-height", json!(1.2)), ("line-height", json!("normal")),
            ("text-align", json!("center")), ("direction", json!("rtl")), ("white-space", json!("nowrap")), ("word-break", json!("normal")),
            ("line-break", json!("auto")), ("width", json!(null)), ("width", json!(64.25)),
            ("filter", json!("blur(4px)")), ("filter", json!(null)), ("filter", json!(2)), ("clip-path", json!("t")), ("mask", json!(null)),
            // A number whose `f64` is the tie between two `f32`s, as text above the tie: the kind's reader narrows
            // the `f64` (to even), where reading the text as an `f32` rounds up.
            ("font-size", json!(1.0000000596046448)), ("stroke-width", json!(1.0000000596046448)), ("width", json!(1.0000000596046448)),
            ("pathLength", json!(1.0000000596046448)), ("stroke-miterlimit", json!(1.0000000596046448)), ("letter-spacing", json!(1.0000000596046448)),
            ("fill-opacity", json!(1.0000000596046448)), ("stroke-dasharray", json!([1.0000000596046448, 3])), ("line-height", json!(1.0000000596046448)),
            ("font-weight", json!(400.00001525878906)),
            ("nope", json!(1)), ("opacity", json!(0.5)),
        ];
        let text = |node: &Node| serde_json::to_string(node).unwrap();
        for node in &nodes {
            let base: Node = crate::v2::from_test_value(node.clone()).unwrap();
            for (field, value) in &keys {
                let mut whole = serde_json::to_value(&base).unwrap();
                whole[*field] = value.clone();
                let whole = serde_json::from_value::<Node>(whole);
                let mut alone = base.clone();
                let written = alone.set_field(field, value);
                // `opacity` and the like are the node's own fields but not style fields: a whole read takes them,
                // this write is for style fields only.
                if *field == "opacity" { assert!(written.is_err()); continue; }
                assert_eq!(written.is_ok(), whole.is_ok(), "{node} {field} {value}: {:?} against {:?}", written.as_ref().err(), whole.as_ref().err());
                match whole {
                    Ok(whole) => assert_eq!(text(&alone), text(&whole), "{node} {field} {value}"),
                    Err(_) => assert_eq!(text(&alone), text(&base), "{node} {field} {value}: a refused write leaves the node"),
                }
            }
        }
    }
}
#[cfg(test)]
mod visibility_tests {
    use super::*;
    #[test]
    fn camera_visibility_defaults_by_light_shape_and_size() {
        use serde_json::json;
        for (mut value, default) in [
            (json!({"type":"light","shape":"point","radius":0.2}), false),
            (json!({"type":"light","shape":"spot","radius":0.2}), false),
            (json!({"type":"light","shape":"point","radius":0}), true),
            (json!({"type":"light","shape":"spot"}), true),
            (json!({"type":"light","shape":"sun"}), false),
            (json!({"type":"light","shape":"sun","angle":0}), true),
            (json!({"type":"light","shape":"rectangle"}), true),
            (json!({"type":"light","shape":"ellipse"}), true),
            (json!({"type":"light","shape":"environment"}), true),
            (json!({"type":"mesh","geometry":"quad"}), true),
        ] {
            for authored in [None, Some(true), Some(false)] {
                if let Some(flag) = authored {
                    value["visible_camera"] = json!(flag);
                }
                let node: Node = serde_json::from_value(value.clone()).unwrap();
                assert_eq!(node.visibility.camera, authored.unwrap_or(default), "{value}");
                assert!(node.visibility.shadow && node.visibility.diffuse && node.visibility.glossy && node.visibility.transmission);
            }
            value["visible_camera"] = json!(null);
            assert!(serde_json::from_value::<Node>(value).is_err());
        }
    }

    #[test]
    fn camera_visibility_presence_is_local_in_a_deep_scene() {
        scene_thread().spawn(|| {
            let groups = 64;
            let mut source = String::from(r#"{"version":2,"nodes":[{"type":"camera","name":"camera"},"#);
            for depth in 0..groups {
                source.push_str(&format!(r#"{{"name":"group{depth}","children":["#));
            }
            source.push_str(r#"
                {"type":"light","name":"area_default","shape":"rectangle"},
                {"type":"light","name":"area_on","shape":"rectangle","visible_camera":true},
                {"type":"light","name":"area_off","shape":"rectangle","visible_camera":false},
                {"type":"light","name":"point_default","shape":"point","radius":0.2},
                {"type":"light","name":"point_on","shape":"point","radius":0.2,"visible_camera":true},
                {"type":"light","name":"point_off","shape":"point","radius":0.2,"visible_camera":false},
                {"type":"light","name":"sun_default","shape":"sun"},
                {"type":"light","name":"sun_on","shape":"sun","visible_camera":true},
                {"type":"light","name":"sun_off","shape":"sun","visible_camera":false}
            "#);
            for depth in (0..groups).rev() {
                source.push_str(if depth % 2 == 0 { r#"],"visible_camera":false}"# } else { "]}" });
            }
            source.push_str("]}");

            let scene = Scene::from_json(source.as_bytes()).unwrap();
            let mut group = &scene.nodes[1];
            for depth in 0..groups {
                assert_eq!(group.visibility.camera, depth % 2 == 1, "{}", group.name);
                if depth + 1 < groups {
                    group = &group.children[0];
                }
            }
            assert_eq!(group.children.iter().map(|node| node.visibility.camera).collect::<Vec<_>>(),
                [true, true, false, false, true, false, false, true, false]);
        }).unwrap().join().unwrap();
    }

    #[test]
    fn omitted_type_is_a_strict_group_node() {
        let node: Node = crate::v2::from_test_value(serde_json::json!({"name":"group","children":[{}]})).unwrap();
        assert!(matches!(node.kind, NodeKind::Node { instances: None }));
        assert!(matches!(node.children[0].kind, NodeKind::Node { instances: None }));
        for value in [serde_json::json!({"geometry":"g"}), serde_json::json!({"lens":50}),
            serde_json::json!({"energy":10}), serde_json::json!({"file":"a.glb"}),
            serde_json::json!({"typo":true}), serde_json::json!({"type":"meshh"}),
            serde_json::json!({"type":null}), serde_json::json!({"type":1})] {
            assert!(crate::v2::from_test_value::<Node>(value.clone()).is_err(), "{value}");
        }
        assert_eq!(serde_json::to_value(node).unwrap()["type"], "node");
        let scene = Scene::from_json(br#"{"version":2,"nodes":[{"name":"group","children":[{"type":"camera","name":"camera"}]}]}"#).unwrap();
        assert!(matches!(scene.nodes[0].kind, NodeKind::Node { instances: None }));
    }

    #[test]
    fn flat_rna_visibility_round_trips_on_nodes_and_imported_overrides() {
        let value = serde_json::json!({"version":2,"nodes":[{
            "type":"asset","file":"model.glb","visible_camera":false,
            "nodes":{"Wheel":{"visible_shadow":false}}
        }]});
        let scene: Scene = crate::v2::from_test_value(value).unwrap();
        assert!(!scene.nodes[0].visibility.camera);
        assert!(scene.nodes[0].visibility.shadow);
        let NodeKind::Asset { nodes, .. } = &scene.nodes[0].kind else { panic!() };
        let visibility = nodes["Wheel"].visibility.as_ref().unwrap();
        assert!(!visibility.shadow);
        assert!(visibility.camera);
        let value = serde_json::to_value(scene).unwrap();
        assert_eq!(value["nodes"][0]["visible_camera"], false);
        assert_eq!(value["nodes"][0]["nodes"]["Wheel"]["visible_shadow"], false);
        assert!(value["nodes"][0].get("visibility").is_none());
        assert!(crate::v2::from_test_value::<Scene>(serde_json::json!({"version":2,"nodes":[{
            "type":"node","visibility":{"camera":false}
        }]})).is_err());
    }
}

#[cfg(test)]
mod fit_defaults_tests {
    use super::*;
    #[test]
    fn omitted_area_height_stays_linked_to_size() {
        let scene = Scene::from_json(br#"{"version":2,"nodes":[{"type":"light","shape":"rectangle","size":4},{"type":"camera"}]}"#).unwrap();
        let NodeKind::Light { size, size_y, .. } = &scene.nodes[0].kind else { panic!() };
        assert_eq!(*size, 4.);
        assert_eq!(*size_y, None);
        assert_eq!(size_y.unwrap_or(*size), 4.);
    }
}
/// Sound attached to any node. Omit file for a group gain.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Audio {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("x-source" = "vork sound source", "x-help-path" = "node.audio.file", "x-help" = "file-path|null; mono/stereo; relative to scene; omitted = movie soundtracks and children"))]
    pub file: Option<String>,
    #[serde(default = "canvas::one", deserialize_with = "super::numeric")]
    #[schemars(extend("x-source" = "Web Audio GainNode", "x-help-path" = "node.audio.gain", "x-help" = "number; linear amplitude over source plus children; default 1; keyable"))]
    pub gain: f32,

}

#[cfg(test)]
mod audio_tests {
    use super::*;
    #[test]
    fn removed_clock_pitch_names_the_edit() {
        for pitch in ["follow", "keep"] {
            let error = super::super::Scene::from_json(&serde_json::to_vec(&serde_json::json!({
                "version":2,"composition":{"space":"2d"},"nodes":[{"time":{"speed":2,"pitch":pitch}}]
            })).unwrap()).unwrap_err().to_string();
            assert!(error.contains("remove time.pitch; audio pitch follows clock speed"), "{error}");
            assert_eq!(error.lines().count(), 1, "{error}");
        }
    }
    #[test]
    fn old_audio_pitch_spellings_refuse() {
        for spelling in ["preservesPitch", "preserves_pitch"] {
            for value in [false, true] {
                let error = super::super::Scene::from_json(&serde_json::to_vec(&serde_json::json!({
                    "version":2,"composition":{"space":"2d"},"nodes":[{"children":[{"audio":{spelling:value}}]}]
                })).unwrap()).unwrap_err().to_string();
                assert!(error.contains("unknown field") && error.contains(spelling), "{error}");
                assert!(error.contains("vork help upgrade"), "{error}");
                assert_eq!(error.lines().count(), 1, "{error}");
            }
        }
    }
    #[test]
    fn audio_is_a_node_field_and_survives_flattening() {
        for kind in ["node", "camera", "light", "path"] {
            let mut value = serde_json::json!({"type":kind,"audio":{"file":"track.wav"}});
            if kind == "light" {
                value["shape"] = "point".into();
            }
            if kind == "path" {
                value["d"] = "M0 0L1 0L1 1Z".into();
            }
            let node: Node = super::super::from_test_value(value).unwrap();
            let flat = node.without_children();
            assert_eq!(flat.audio.as_ref().unwrap().gain, 1.);
            assert_eq!(flat.audio.unwrap().file.as_deref(), Some("track.wav"));
        }
    }
}
