/** Generated from vork-scene Rust input types. Run npm run generate; do not edit. */

export type Layer = TrackLayer | ClipLayer;
export type Blend = "replace" | "combine";
export type Interpolation = "STEP" | "LINEAR" | "CUBICSPLINE";
/**
 * Keyframes inline as `[time, value]` pairs, or two buffers for bulk data.
 */
export type Keys =
  | unknown[][]
  | {
      times: NameOr3;
      values: NameOr3;
    };
/**
 * A resource name or inline definition.
 */
export type NameOr3 = string | Buffer;
export type Buffer = InlineBuffer | FileBuffer | DenseBuffer | DenseFileBuffer;
/**
 * Inline numeric elements. Matrices contain 16 column-major components.
 */
export type InlineDataSchema = number[] | number[][];
export type BufferType =
  "f32" | "i32" | "u32" | "vec2" | "vec3" | "vec4" | "ivec2" | "ivec3" | "ivec4" | "uvec2" | "uvec3" | "uvec4" | "mat4";
/**
 * A track path segment: a name, or a zero-based index (`["nodes", "title", "glyphs", 3, "opacity"]`).
 */
export type PathSegment = string | number;
export type Background = [number, number, number] | BackgroundMode | string;
export type BackgroundMode = "environment" | "transparent";
/**
 * An ordered image-graph step. Resource names remain shorthand for an unnamed step.
 */
export type CompositeEntry = NameOr | CompositeNode;
/**
 * A resource name or inline definition.
 */
export type NameOr = string | Material;
/**
 * A program instance or a local surface graph.
 */
export type Material = ProgramMaterial | GraphMaterial;
/**
 * A material input value. Resources are explicit tagged objects; a plain string is
 * only ever an enum token of the program's reflected input type.
 */
export type Input =
  | number
  | number[]
  | boolean
  | BufferBinding
  | GeometryBinding
  | GeometryArrayBinding
  | TextureBinding
  | AttributeBinding
  | GridBinding
  | AovBinding
  | CoverageBinding
  | ChannelBinding
  | StepBinding
  | string;
export type Channel = "r" | "g" | "b" | "a" | "rgb";
export type Factor = number | number[];
/**
 * A resource name or inline definition.
 */
export type NameOr4 = string | Image;
/**
 * Blender colour space names, verbatim.
 */
export type ColorSpace = "sRGB" | "Linear Rec.709" | "Linear Rec.2020" | "ACEScg" | "Display P3" | "Non-Color";
export type MagFilter = "nearest" | "linear";
export type MinFilter =
  | "nearest"
  | "linear"
  | "nearest_mipmap_nearest"
  | "linear_mipmap_nearest"
  | "nearest_mipmap_linear"
  | "linear_mipmap_linear";
export type Clock = number | string;
export type Wrap = "repeat" | "clamp_to_edge" | "mirrored_repeat";
export type KernelChannel =
  | (
      | "color"
      | "noisy_image"
      | "depth"
      | "view_normal"
      | "object_index"
      | "object_index_coverage"
      | "motion"
      | "shadow_catcher"
    )
  | string;
export type AovResolve = "coverage";
export type Opacity = "coverage" | "transmittance";
/**
 * A resource name or inline definition.
 */
export type NameOr2 = string | Program;
export type Program = FileProgram | SourceProgram | NamedProgram;
/**
 * Number of threads, independent of the internal workgroup size.
 */
export type ComputeDispatch = number | [number, number, number];
export type ComputeSchedule = ("frame" | "install") | "simulation";
export type SimCallback =
  "smoke_source" | "smoke_modifier" | "smoke_force" | "rigid_force" | "particle_force" | "particle_source";
export type SimReceipt = "rigid" | "smoke_open_floor";
export type Port = Wire | [unknown, unknown][] | Input;
export type Surface = Wire | Operation;
export type CompositeResolution = [number, number] | number;
/**
 * `2d`: a canvas. `3d`: a closed world (on a node in a canvas).
 */
export type Space = "2d" | "3d";
export type Geometry = BufferGeometry | StdGeometry | TerrainGeometry | BooleanGeometry | BevelGeometry;
export type CurveBasis = "centripetal" | "linear";
/**
 * The surface each `topology: points` row draws. Shape is always explicit:
 * a NORMAL attribute alone never makes a disc.
 */
export type PointShape = "sphere" | "disc";
export type SubdivisionType = "catmull_clark" | "simple";
export type Topology = ("triangles" | "points" | "curves") | "volume" | "implicit";
export type TerrainCliffs = boolean | CliffSettings;
export type GeometryOperand =
  | string
  | {
      geometry: string;
      rotation?: Rotation;
      /**
       * @minItems 3
       * @maxItems 3
       */
      scale?: [number, number, number];
      /**
       * @minItems 3
       * @maxItems 3
       */
      translation?: [number, number, number];
    };
/**
 * An authored rotation: a glTF quaternion or a tagged Euler triple.
 */
export type Rotation =
  | [number, number, number, number]
  | {
      /**
       * Radians about X, then Y, then Z (fixed parent axes; Blender XYZ).
       *
       * @minItems 3
       * @maxItems 3
       */
      euler: [number, number, number];
    };
export type BooleanOperation = "union" | "difference" | "intersection";
/**
 * Native deformation (including subdivision), geometry compute, and displacement.
 */
export type GeometryStage = "deform" | "compute" | "displace";
/**
 * Translation, rotation and scale (glTF node TRS), flat on the node. Rotation is
 * stored as a quaternion; an authored `{"euler": [x,y,z]}` converts losslessly.
 */
export type Node = TransformNode | MeshNode | AssetNode | CameraNode | LightNode | TextNode | PathNode;
/**
 * An animation layer owned by a node: tracks on this node's clock, paths starting at the node.
 * Like a scene layer it keeps its own clock: source time = offset + node time * speed.
 */
export type NodeLayer = NodeTrackLayer | NodeClipLayer;
export type Isolation = "auto" | "isolate";
export type MixBlendMode =
  | "normal"
  | "multiply"
  | "screen"
  | "overlay"
  | "darken"
  | "lighten"
  | "color-dodge"
  | "color-burn"
  | "hard-light"
  | "soft-light"
  | "difference"
  | "exclusion"
  | "hue"
  | "saturation"
  | "color"
  | "luminosity";
/**
 * Aiming references a node origin or a fixed point in world coordinates.
 */
export type AimTarget = string | [number, number, number];
/**
 * A resource name or inline definition.
 */
export type NameOr5 = string | Geometry;
/**
 * Geometry of a finite point or spot emitter, as seen by the receiver.
 */
export type EmitterShape = "outward_sphere" | "two_sided_sphere" | "receiver_facing_disk";
export type LightShape = "sun" | "point" | "spot" | "rectangle" | "ellipse" | "environment";
/**
 * `content`: a string, or styled runs laid out as one text.
 */
export type Content = string | Run[];
/**
 * Path or text fill or stroke. Material paints shade the existing coverage.
 */
export type Paint = NoPaint | string | ImagePaint | MaterialPaint;
/**
 * The string `"none"` (SVG `fill="none"`): nothing is painted.
 */
export type NoPaint = "none";
/**
 * CSS `object-fit`.
 */
export type Fit = "contain" | "cover" | "fill" | "none";
/**
 * `font`: a font file (.ttf/.otf/.ttc/.otc), or a list of files.
 */
export type FontFiles = string | string[];
/**
 * CSS `font-style`.
 */
export type FontStyle = "normal" | "italic" | "oblique";
/**
 * CSS `font-weight`: a numeric weight, `normal` (400) or `bold` (700).
 */
export type FontWeight = FontWeightKeyword | number;
export type FontWeightKeyword = "normal" | "bold";
/**
 * CSS `direction`.
 */
export type Direction = "ltr" | "rtl";
/**
 * CSS `line-break`.
 */
export type LineBreak = "auto" | "loose" | "normal" | "strict" | "anywhere";
/**
 * CSS `line-height`: `normal` (the font's own line metrics) or a multiple of the font size.
 */
export type LineHeight = LineHeightNormal | number;
export type LineHeightNormal = "normal";
/**
 * CSS `tab-size`, as a space-advance multiple or a CSS length in px.
 */
export type TabSize = number | string;
/**
 * CSS `text-align`.
 */
export type TextAlign = "start" | "end" | "left" | "right" | "center" | "justify";
/**
 * CSS `white-space`.
 */
export type WhiteSpace = "normal" | "nowrap" | "pre" | "pre-wrap" | "pre-line" | "break-spaces";
/**
 * CSS `word-break`.
 */
export type WordBreak = "normal" | "break-all" | "keep-all" | "break-word";
/**
 * SVG `fill-rule`.
 */
export type FillRule = "nonzero" | "evenodd";
/**
 * SVG `stroke-dasharray`: `"none"` (solid) or the dash and gap lengths in px; an odd count repeats.
 */
export type DashArray = NoDash | number[];
/**
 * The string `"none"`: a solid stroke.
 */
export type NoDash = "none";
/**
 * SVG `stroke-linecap`.
 */
export type LineCap = "butt" | "round" | "square";
/**
 * SVG `stroke-linejoin`; SVG 2's `miter-clip` and `arcs` are refused as not built.
 */
export type LineJoin = "miter" | "round" | "bevel";
export type AovType = "value" | "color";
/**
 * Output rate: decimal number or reduced rational string (frames per second).
 */
export type Time = number | string;
export type MistFalloff = "quadratic" | "linear" | "inverse_quadratic";
export type MotionBlurPosition = "start" | "center" | "end";
export type Auto = "auto";
/**
 * RGB encodings with pinned primaries and white points.
 */
export type WorkingColorSpace = "Linear Rec.709" | "Linear Rec.2020" | "ACEScg" | "sRGB" | "Display P3";
/**
 * Display encoding owned by a destination, resolved together with composition.view.
 */
export type OutputDisplay = "sRGB" | "Display P3" | "Rec.2100-PQ" | "Rec.2100-HLG";

export interface Scene {
  /**
   * Editor JSON Schema address; metadata only, never fetched by the renderer.
   */
  $schema?: string | null;
  animation?: Layer[];
  buffers?: {
    [k: string]: Buffer;
  };
  /**
   * `{space: "2d"}`: the document is a 2D canvas. Absent: a 3D world.
   */
  composition?: Composition | null;
  geometry?: {
    [k: string]: Geometry;
  };
  /**
   * Ordered geometry lowerings; compute contains ordinary geometry programs.
   */
  geometry_stages?: GeometryStage[];
  images?: {
    [k: string]: Image;
  };
  materials?: {
    [k: string]: Material;
  };
  nodes: Node[];
  programs?: {
    [k: string]: Program;
  };
  /**
   * Authored straight segments inside a world-space box.
   */
  propagation?: Propagation | null;
  render?: Render;
  /**
   * Fixed-clock retained compute state, independent of output FPS.
   */
  simulation?: Simulation | null;
  version: 2;
}
export interface TrackLayer {
  blend?: Blend;
  clip?: null;
  loop?: boolean;
  name?: string | null;
  offset?: number;
  speed?: number;
  tracks: Track[];
  weight?: number;
}
/**
 * A keyed property.
 */
export interface Track {
  interpolation?: Interpolation | null;
  keys: Keys;
  /**
   * Segments naming the keyed property, e.g. ["nodes","Bone.001","rotation"].
   */
  path: PathSegment[];
}
export interface InlineBuffer {
  count?: number | null;
  data: InlineDataSchema;
  dims?: null;
  file?: null;
  /**
   * OpenVDB/NanoVDB field name; buffer.type describes voxel values.
   */
  grid?: string | null;
  offset?: number;
  type: BufferType;
}
export interface FileBuffer {
  count?: number | null;
  data?: null;
  dims?: null;
  file: string;
  /**
   * OpenVDB/NanoVDB field name; buffer.type describes voxel values.
   */
  grid?: string | null;
  offset?: number;
  type: BufferType;
}
export interface DenseBuffer {
  count?: null;
  data?: InlineDataSchema | null;
  /**
   * Dense typed array, x contiguous. Initially zero unless data or a binary file is supplied.
   * Field consumers interpret cell centres in local [-1,1]³.
   *
   * @minItems 3
   * @maxItems 3
   */
  dims: [number, number, number];
  file?: null;
  grid?: null;
  offset?: number;
  type: BufferType;
}
export interface DenseFileBuffer {
  count?: number | null;
  data?: null;
  /**
   * Dense typed array, x contiguous. Initially zero unless data or a binary file is supplied.
   * Field consumers interpret cell centres in local [-1,1]³.
   *
   * @minItems 3
   * @maxItems 3
   */
  dims: [number, number, number];
  file: string;
  grid?: null;
  offset?: number;
  type: BufferType;
}
export interface ClipLayer {
  blend?: Blend;
  clip: Clip;
  loop?: boolean;
  name?: string | null;
  offset?: number;
  speed?: number;
  tracks?: null;
  weight?: number;
}
export interface Clip {
  file?: string | null;
  index?: number | null;
  name?: string | null;
  /**
   * Transfer the sampled source performance in aligned character coordinates.
   */
  retarget?: Retarget | null;
  target: string;
}
export interface Retarget {
  bone_map: {
    [k: string]: string;
  };
  root: string;
  source_pose?: {
    /**
     * @minItems 4
     * @maxItems 4
     */
    [k: string]: [number, number, number, number];
  };
  target_pose?: {
    /**
     * @minItems 4
     * @maxItems 4
     */
    [k: string]: [number, number, number, number];
  };
}
/**
 * `composition`: on the scene, `{space: "2d"}` makes the document a canvas; on a node, a canvas or a world (compose.rs).
 */
export interface Composition {
  /**
   * Film background for a world placed in a canvas. Omission gives transparent film.
   */
  background?: Background | null;
  /**
   * Camera for a world placed in a canvas.
   */
  camera?: string | null;
  /**
   * Working RGB encoding; omitted: Linear Rec.709 for worlds, sRGB for canvases.
   */
  color_space?: "Linear Rec.709" | "Linear Rec.2020" | "ACEScg" | "sRGB" | "Display P3";
  /**
   * This composition's image graph, run in its working space before its view.
   */
  compositor?: CompositeEntry[];
  /**
   * SVG 2 `preserveAspectRatio`; omitted means `xMidYMid meet`; unsupported on a canvas inside a canvas.
   */
  preserveAspectRatio?: string | null;
  space?: Space;
  /**
   * Local view material. Omission selects AgX for worlds, Standard for canvases; never inherited.
   */
  view?: string | Material;
  /**
   * SVG 2 `viewBox`: min-x, min-y, width, height of the canvas's own coordinates; unsupported on a canvas inside a canvas.
   *
   * @minItems 4
   * @maxItems 4
   */
  viewBox?: [number, number, number, number] | null;
}
export interface ProgramMaterial {
  double_sided?: boolean;
  /**
   * Upper bound on absorption plus scattering over all positions, shutter times and channels.
   */
  extinction_majorant?: number | null;
  graph?: never;
  inputs?: {
    [k: string]: Input;
  };
  /**
   * Source light group name for an emitting surface, hair or medium material on `std/path`.
   */
  lightgroup?: string | null;
  /**
   * Meaning of geometry_opacity; the renderer owns its integration method.
   */
  opacity?: Opacity | null;
  /**
   * Discrete compositing index. Equal authored indices select materials together.
   */
  pass_index?: number | null;
  /**
   * Highest priority owns an overlapping dielectric region. Equal priorities
   * use the most recently entered solid; simultaneous entries use solid order.
   */
  priority?: number;
  program?: NameOr2;
}
/**
 * A named scene buffer selected by this program instance.
 */
export interface BufferBinding {
  buffer: NameOr3;
}
/**
 * Read-only evaluated geometry of a named mesh object, sampled by the compute clock.
 */
export interface GeometryBinding {
  geometry: string;
}
/**
 * Read-only evaluated geometry array of named mesh objects, sampled by the compute clock.
 */
export interface GeometryArrayBinding {
  geometries: string[];
}
/**
 * An image handle. Standard material inputs can multiply the sampled image by an attribute and a factor.
 */
export interface TextureBinding {
  /**
   * Named geometry or instance attribute to multiply with the image.
   */
  attribute?: string | null;
  /**
   * Selects the sampled image channel, including when multiplied by an attribute.
   */
  channel?: Channel | null;
  /**
   * Linear multiplier, with the width of the destination input.
   */
  factor?: Factor | null;
  image: NameOr4;
}
export interface Image {
  /**
   * Explicit input encoding; omitted uses embedded colour metadata, then the format fallback.
   */
  color_space?: ColorSpace | null;
  /**
   * A rendered image's composition: its image graph, run on the capture before it is published.
   */
  composition?: ImageComposition | null;
  file?: string | null;
  mag_filter?: MagFilter;
  min_filter?: MinFilter;
  render?: ImageRender | null;
  /**
   * Seconds into media; omitted follows scene time. EXR sequences honor
   * framesPerSecond metadata; other sequences use render.fps.
   */
  time?: Clock | null;
  wrap_s?: Wrap;
  wrap_t?: Wrap;
}
/**
 * `images.<name>.composition`: the image graph of a rendered image.
 */
export interface ImageComposition {
  compositor?: CompositeEntry[];
}
/**
 * Settings that a nested image may author. The parent owns transport and time;
 * a capture has a closed shutter and runs the automatic per-step compositor.
 */
export interface ImageRender {
  background?: Background;
  camera?: string | null;
  /**
   * @minItems 2
   * @maxItems 2
   */
  resolution?: [number, number];
  root?: string | null;
}
/**
 * Install-resolved named float vertex data. Custom programs declare Attribute<float>
 * through Attribute<float4>; read_attribute returns value, dx and dy. Missing or
 * incompatible streams on any bound geometry fail install.
 */
export interface AttributeBinding {
  attribute: string;
  channel?: Channel | null;
  factor?: Factor | null;
}
/**
 * A volume grid buffer for a FloatGrid or VectorGrid program input.
 */
export interface GridBinding {
  grid: NameOr3;
}
/**
 * A render.aovs write handle for surface and hair programs.
 */
export interface AovBinding {
  aov: string;
}
export interface CoverageBinding {
  coverage: ObjectCoverage;
}
export interface ObjectCoverage {
  object_index: number[];
}
/**
 * A render channel read by a compositor program (`color`, `noisy_image`, `aov:<name>`, `lightgroup:<name>`, or control channel).
 */
export interface ChannelBinding {
  channel: KernelChannel;
  resolve?: AovResolve | null;
}
/**
 * An earlier named compositor entry, local to this graph.
 */
export interface StepBinding {
  step: string;
}
export interface FileProgram {
  dispatch?: ComputeDispatch | null;
  file: string;
  program?: null;
  schedule?: ComputeSchedule | null;
  sim_callback?: SimCallback | null;
  sim_receipt?: SimReceipt | null;
  source?: null;
  source_origin?: null;
  /**
   * Writable single-u32 binding whose element zero is published by publish_stop.
   */
  stop_output?: string | null;
}
export interface SourceProgram {
  dispatch?: ComputeDispatch | null;
  file?: null;
  program?: null;
  schedule?: ComputeSchedule | null;
  sim_callback?: SimCallback | null;
  sim_receipt?: SimReceipt | null;
  source: string;
  source_origin?: string | null;
  /**
   * Writable single-u32 binding whose element zero is published by publish_stop.
   */
  stop_output?: string | null;
}
export interface NamedProgram {
  dispatch?: ComputeDispatch | null;
  file?: null;
  program: string;
  schedule?: ComputeSchedule | null;
  sim_callback?: SimCallback | null;
  sim_receipt?: SimReceipt | null;
  source?: null;
  source_origin?: null;
  /**
   * Writable single-u32 binding whose element zero is published by publish_stop.
   */
  stop_output?: string | null;
}
export interface GraphMaterial {
  double_sided?: boolean;
  /**
   * Upper bound on absorption plus scattering over all positions, shutter times and channels.
   */
  extinction_majorant?: number | null;
  graph: Graph;
  inputs?: never;
  /**
   * Source light group name for an emitting surface, hair or medium material on `std/path`.
   */
  lightgroup?: string | null;
  /**
   * Meaning of geometry_opacity; the renderer owns its integration method.
   */
  opacity?: Opacity | null;
  /**
   * Discrete compositing index. Equal authored indices select materials together.
   */
  pass_index?: number | null;
  /**
   * Highest priority owns an overlapping dielectric region. Equal priorities
   * use the most recently entered solid; simultaneous entries use solid order.
   */
  priority?: number;
  program?: never;
}
export interface Graph {
  nodes?: {
    [k: string]: Operation;
  };
  surface: Surface;
}
export interface Operation {
  op: string;
  [k: string]: Port;
}
export interface Wire {
  node: string;
}
export interface CompositeNode {
  material: NameOr;
  name?: string | null;
  resolution?: CompositeResolution | null;
}
export interface BufferGeometry {
  /**
   * Volume carriers require named f32 or vec3 grid buffers. Dense grids span local [-1,1]³.
   */
  attributes: {
    [k: string]: NameOr3;
  };
  basis?: CurveBasis | null;
  /**
   * Live point prefix within the installed POSITION/width capacity.
   */
  count?: NameOr3 | null;
  /**
   * Endpoint vertex indices and OpenSubdiv/USD edge sharpness. Used by std subdivision.
   */
  crease_edge?: EdgeCrease[];
  /**
   * Number of authored points in each strand, one u32 per strand.
   */
  curve_vertex_counts?: NameOr3 | null;
  /**
   * Corners per polygon in the index buffer (USD/OpenSubdiv cage); absent means triangles.
   */
  face_vertex_counts?: number[] | null;
  /**
   * Immutable publication identity.
   */
  generation?: string | null;
  /**
   * Temporal point identities; a changed identity is a birth, even when a row is reused.
   */
  ids?: NameOr3 | null;
  indices?: NameOr3 | null;
  material_ranges?: MaterialRange[];
  morphs?: {
    [k: string]: Morph;
  };
  /**
   * Named output within the published generation.
   */
  output?: string | null;
  /**
   * Points only: every row is a sphere (default) or a disc facing its attributes.NORMAL.
   */
  point_shape?: PointShape | null;
  /**
   * Solver-owned sticky failure receipt, collected with evaluated geometry.
   */
  status?: GeometryStatus | null;
  /**
   * Blender Subdivision Surface, evaluated after deformation and before displacement.
   */
  subdivision?: SubdivisionSurface | null;
  /**
   * Published take file or interchange export directory.
   */
  take?: string | null;
  tile_grid?: TileGrid | null;
  topology?: Topology;
  /**
   * USD-style diameter in metres, one f32 per control point.
   */
  widths?: NameOr3 | null;
}
/**
 * An undirected cage edge. Crease is OpenSubdiv sharpness: 0 is smooth; 10 or greater is infinitely sharp.
 */
export interface EdgeCrease {
  crease: number;
  /**
   * @minItems 2
   * @maxItems 2
   */
  vertices: [number, number];
}
export interface MaterialRange {
  count: number;
  material_index: number;
  start: number;
}
export interface Morph {
  NORMAL?: NameOr3 | null;
  POSITION: NameOr3;
}
export interface GeometryStatus {
  buffer: NameOr3;
  message: string;
}
export interface SubdivisionSurface {
  render_levels?: number;
  subdivision_type?: SubdivisionType;
  use_limit_surface?: boolean;
}
/**
 * A volume's attributes are cell columns in this committed simulation arena.
 */
export interface TileGrid {
  ambient_kelvin?: number | null;
  count: string;
  /**
   * Logical cell counts, including clipped boundary tiles.
   *
   * @minItems 3
   * @maxItems 3
   */
  dimensions: [number, number, number];
  /**
   * Physical extent of the solver domain, independent of its display instances.
   *
   * @minItems 3
   * @maxItems 3
   */
  domain_size?: [number, number, number] | null;
  /**
   * One x-contiguous coarse grid key per compact row.
   */
  keys: string;
}
/**
 * Authoring shorthand expanded by vork-std before kernel scene decoding.
 * Builder-specific options are validated by the selected standard-library builder.
 */
export interface StdGeometry {
  /**
   * Text font path, resolved relative to the scene.
   */
  font?: string | null;
  std: string;
  [k: string]: unknown;
}
export interface TerrainGeometry {
  /**
   * Use true for default cliff refinement, false to disable it, or an object to tune it. Omit to disable.
   */
  cliffs?: TerrainCliffs | null;
  /**
   * Hydraulic and thermal erosion settings. Omit to skip erosion.
   */
  erode?: TerrainErode | null;
  geo: "terrain";
  /**
   * Rectangular grid of heights in metres, at least 2 × 2, with rows along Z and columns along X.
   */
  height: number[][];
  /**
   * Heights in metres at which the smooth height mask is zero and one. Omit to skip the mask.
   *
   * @minItems 2
   * @maxItems 2
   */
  height_mask?: [number, number] | null;
  /**
   * Seeded simplex noise added to the sampled heights. Omit for no added noise.
   */
  noise?: TerrainNoise | null;
  /**
   * X/Z position of the first height sample, in metres.
   *
   * @minItems 2
   * @maxItems 2
   */
  origin?: [number, number];
  /**
   * Inclinations in radians at which the smooth slope mask is zero and one. Omit to skip the mask.
   *
   * @minItems 2
   * @maxItems 2
   */
  slope_mask?: [number, number] | null;
  /**
   * Positive distance between adjacent samples along either axis, in metres.
   */
  spacing: number;
  /**
   * Repeating rock beds with their erodibility and datum. Omit for homogeneous rock.
   */
  strata?: TerrainStrata | null;
}
export interface CliffSettings {
  /**
   * Two intersecting joint families. Omit to generate orientations and spacing by bed.
   *
   * @minItems 2
   * @maxItems 2
   */
  joints?: [JointFamily, JointFamily] | null;
  /**
   * Fraction of the fitted cliff block retreat to apply, from 0 to 1.
   */
  retreat?: number | null;
  /**
   * Nonnegative integer seed for the cliff block pattern.
   */
  seed?: number;
}
export interface JointFamily {
  /**
   * Positive distance between parallel joint traces, measured perpendicular to them in metres.
   */
  spacing: number;
  /**
   * Joint trace angle in radians measured from +X toward +Z.
   */
  strike: number;
}
export interface TerrainErode {
  /**
   * Nonnegative rain depth per step in metres. Zero runs thermal erosion only.
   */
  rain: number;
  /**
   * Thermal angle of repose in radians, greater than zero and less than π/2.
   */
  repose?: number;
  /**
   * Number of erosion steps, up to 4096. Zero skips erosion.
   */
  steps: number;
}
export interface TerrainNoise {
  /**
   * Amplitude of the simplex noise in metres.
   */
  amplitude: number;
  /**
   * Nonnegative integer seed for the noise pattern.
   */
  seed?: number;
  /**
   * Positive spatial wavelength of the noise in metres.
   */
  wavelength: number;
}
export interface TerrainStrata {
  /**
   * One or more beds in order from the datum upward. The sequence repeats.
   */
  beds: TerrainBed[];
  /**
   * Height of the reference bed boundary in metres, before dip and warp.
   */
  datum?: number;
  /**
   * X/Z gradients of bed height in metres of rise per metre of horizontal distance.
   *
   * @minItems 2
   * @maxItems 2
   */
  dip?: [number, number];
  /**
   * Simplex noise applied to the bed datum. Omit for no warp.
   */
  warp?: TerrainNoise | null;
}
export interface TerrainBed {
  /**
   * Positive relative erodibility. Values below 1 describe harder rock.
   */
  erodibility: number;
  /**
   * Positive bed thickness in metres.
   */
  thickness: number;
}
export interface BooleanGeometry {
  geo: "boolean";
  /**
   * @minItems 2
   */
  inputs: [GeometryOperand, GeometryOperand, ...GeometryOperand[]];
  operation: BooleanOperation;
}
export interface BevelGeometry {
  angle?: number;
  geo: "bevel";
  input: GeometryOperand;
  segments?: number;
  width: number;
}
export interface TransformNode {
  /**
   * When the node exists, in parent seconds. Off: no picture, no sound, no evaluation, children included.
   */
  active?: boolean | [Clock, Clock];
  /**
   * Layers evaluated on this node's clock; paths start at this node.
   */
  animation?: NodeLayer[];
  /**
   * Sound source and gain over this node's complete subtree mix.
   */
  audio?: Audio | null;
  children?: Node[];
  /**
   * 2D canvas only: the named node's shape clips this node, drawn in this node's coordinates (SVG
   * clip-path, userSpaceOnUse).
   */
  "clip-path"?: string | null;
  /**
   * `{space: "2d"}`: a canvas whose children paint to one picture; `{space: "3d"}`, in a canvas: a closed
   * 3D world rendered to one picture and placed in the canvas (END-STATE-API §7).
   */
  composition?: Composition | null;
  /**
   * Tool data: any JSON object, kept with the node and read back by `ask`. Rendering ignores it,
   * so serializing the typed scene (its identity and every session comparison) leaves it out.
   */
  extras?: {
    [k: string]: unknown;
  } | null;
  /**
   * 2D canvas only: CSS filter functions over the node's picture, in order.
   * The blur length is the Gaussian standard deviation before transforms.
   */
  filter?: string | null;
  /**
   * Fixed placement columns for a 3D subtree. Each row is applied before the children's local transforms.
   */
  instances?: Instances | null;
  /**
   * Cycles holdout: transparent black on transparent film; opaque black otherwise.
   */
  is_holdout?: boolean;
  /**
   * Cycles shadow catcher. Combined treats this surface as a holdout.
   */
  is_shadow_catcher?: boolean;
  isolation?: Isolation;
  light_link_tags?: string[];
  /**
   * 2D canvas only: the named node's picture masks this node, drawn in this node's
   * coordinates (SVG mask, userSpaceOnUse).
   */
  mask?: string | null;
  /**
   * How this picture supplies coverage when another node references it as a mask.
   */
  "mask-type"?: "luminance" | "alpha";
  "mix-blend-mode"?: MixBlendMode;
  name?: string;
  /**
   * 2D canvas only: the node's whole picture, children included, placed once (CSS opacity).
   */
  opacity?: number;
  pass_index?: number | null;
  /**
   * Ordered positional IK constraints evaluated after animation.
   */
  rig?: Rig[];
  rotation?: Rotation;
  /**
   * @minItems 3
   * @maxItems 3
   */
  scale?: [number, number, number];
  target?: AimTarget | null;
  /**
   * The clock for node-owned animation and media: local = offset + (parent - start) * speed, wrapped or held in the trimmed section.
   */
  time?: NodeClock | null;
  /**
   * @minItems 3
   * @maxItems 3
   */
  translation?: [number, number, number];
  type?: "node";
  visible?: boolean;
  visible_camera?: boolean;
  visible_diffuse?: boolean;
  visible_glossy?: boolean;
  visible_shadow?: boolean;
  visible_transmission?: boolean;
}
export interface NodeTrackLayer {
  blend?: Blend;
  clip?: null;
  loop?: boolean;
  name?: string | null;
  offset?: number;
  speed?: number;
  tracks: Track[];
  weight?: number;
}
export interface NodeClipLayer {
  blend?: Blend;
  clip: Clip;
  loop?: boolean;
  name?: string | null;
  offset?: number;
  speed?: number;
  tracks?: null;
  weight?: number;
}
/**
 * Sound attached to any node. Omit file for a group gain.
 */
export interface Audio {
  file?: string | null;
  gain?: number;
}
export interface Instances {
  attributes?: {
    [k: string]: NameOr3;
  };
  count?: NameOr3 | null;
  /**
   * Immutable publication identity.
   */
  generation?: string | null;
  ids?: NameOr3 | null;
  /**
   * Producer node name in the take.
   */
  output?: string | null;
  /**
   * Published native take file.
   */
  take?: string | null;
}
export interface Rig {
  ik: string[];
  limits?: {
    [k: string]: JointLimit;
  };
  name?: string | null;
  pole?: string | null;
  target: string;
  weight?: number;
}
export interface JointLimit {
  /**
   * @minItems 3
   * @maxItems 3
   */
  axis: [number, number, number];
  swing: number;
  /**
   * @minItems 2
   * @maxItems 2
   */
  twist: [number, number];
}
/**
 * The node clock: where in the content to begin, how much to use, how fast,
 * whether to repeat, and when on the parent's clock it starts.
 */
export interface NodeClock {
  /**
   * Content seconds used; omitted: the rest of the one source after `offset`.
   */
  duration?: Clock | null;
  loop?: boolean;
  offset?: Clock;
  speed?: Clock;
  /**
   * Parent seconds at which local time is `offset`; omitted: the window's start, else 0.
   */
  start?: Clock | null;
}
export interface MeshNode {
  /**
   * When the node exists, in parent seconds. Off: no picture, no sound, no evaluation, children included.
   */
  active?: boolean | [Clock, Clock];
  /**
   * Layers evaluated on this node's clock; paths start at this node.
   */
  animation?: NodeLayer[];
  /**
   * Sound source and gain over this node's complete subtree mix.
   */
  audio?: Audio | null;
  children?: Node[];
  /**
   * 2D canvas only: the named node's shape clips this node, drawn in this node's coordinates (SVG
   * clip-path, userSpaceOnUse).
   */
  "clip-path"?: string | null;
  /**
   * `{space: "2d"}`: a canvas whose children paint to one picture; `{space: "3d"}`, in a canvas: a closed
   * 3D world rendered to one picture and placed in the canvas (END-STATE-API §7).
   */
  composition?: Composition | null;
  /**
   * Tool data: any JSON object, kept with the node and read back by `ask`. Rendering ignores it,
   * so serializing the typed scene (its identity and every session comparison) leaves it out.
   */
  extras?: {
    [k: string]: unknown;
  } | null;
  /**
   * 2D canvas only: CSS filter functions over the node's picture, in order.
   * The blur length is the Gaussian standard deviation before transforms.
   */
  filter?: string | null;
  geometry: NameOr5;
  instances?: Instances | null;
  /**
   * Cycles holdout: transparent black on transparent film; opaque black otherwise.
   */
  is_holdout?: boolean;
  /**
   * Cycles shadow catcher. Combined treats this surface as a holdout.
   */
  is_shadow_catcher?: boolean;
  isolation?: Isolation;
  light_link_tags?: string[];
  /**
   * 2D canvas only: the named node's picture masks this node, drawn in this node's
   * coordinates (SVG mask, userSpaceOnUse).
   */
  mask?: string | null;
  /**
   * How this picture supplies coverage when another node references it as a mask.
   */
  "mask-type"?: "luminance" | "alpha";
  materials?: NameOr[];
  "mix-blend-mode"?: MixBlendMode;
  morph_weights?: {
    [k: string]: number;
  };
  name?: string;
  /**
   * 2D canvas only: the node's whole picture, children included, placed once (CSS opacity).
   */
  opacity?: number;
  pass_index?: number | null;
  /**
   * Ordered positional IK constraints evaluated after animation.
   */
  rig?: Rig[];
  rotation?: Rotation;
  /**
   * @minItems 3
   * @maxItems 3
   */
  scale?: [number, number, number];
  skin?: Skin | null;
  target?: AimTarget | null;
  /**
   * The clock for node-owned animation and media: local = offset + (parent - start) * speed, wrapped or held in the trimmed section.
   */
  time?: NodeClock | null;
  /**
   * @minItems 3
   * @maxItems 3
   */
  translation?: [number, number, number];
  type: "mesh";
  visible?: boolean;
  visible_camera?: boolean;
  visible_diffuse?: boolean;
  visible_glossy?: boolean;
  visible_shadow?: boolean;
  visible_transmission?: boolean;
}
export interface Skin {
  inverse_bind_matrices: NameOr3;
  joints: string[];
}
export interface AssetNode {
  /**
   * When the node exists, in parent seconds. Off: no picture, no sound, no evaluation, children included.
   */
  active?: boolean | [Clock, Clock];
  /**
   * Layers evaluated on this node's clock; paths start at this node.
   */
  animation?: NodeLayer[];
  /**
   * Sound source and gain over this node's complete subtree mix.
   */
  audio?: Audio | null;
  children?: Node[];
  /**
   * 2D canvas only: the named node's shape clips this node, drawn in this node's coordinates (SVG
   * clip-path, userSpaceOnUse).
   */
  "clip-path"?: string | null;
  /**
   * `{space: "2d"}`: a canvas whose children paint to one picture; `{space: "3d"}`, in a canvas: a closed
   * 3D world rendered to one picture and placed in the canvas (END-STATE-API §7).
   */
  composition?: Composition | null;
  /**
   * Tool data: any JSON object, kept with the node and read back by `ask`. Rendering ignores it,
   * so serializing the typed scene (its identity and every session comparison) leaves it out.
   */
  extras?: {
    [k: string]: unknown;
  } | null;
  file: string;
  /**
   * 2D canvas only: CSS filter functions over the node's picture, in order.
   * The blur length is the Gaussian standard deviation before transforms.
   */
  filter?: string | null;
  /**
   * Cycles holdout: transparent black on transparent film; opaque black otherwise.
   */
  is_holdout?: boolean;
  /**
   * Cycles shadow catcher. Combined treats this surface as a holdout.
   */
  is_shadow_catcher?: boolean;
  isolation?: Isolation;
  light_link_tags?: string[];
  /**
   * 2D canvas only: the named node's picture masks this node, drawn in this node's
   * coordinates (SVG mask, userSpaceOnUse).
   */
  mask?: string | null;
  /**
   * How this picture supplies coverage when another node references it as a mask.
   */
  "mask-type"?: "luminance" | "alpha";
  materials?: {
    [k: string]: NameOr;
  };
  "mix-blend-mode"?: MixBlendMode;
  name?: string;
  nodes?: {
    [k: string]: AssetNodeOverrides;
  };
  /**
   * 2D canvas only: the node's whole picture, children included, placed once (CSS opacity).
   */
  opacity?: number;
  pass_index?: number | null;
  /**
   * Ordered positional IK constraints evaluated after animation.
   */
  rig?: Rig[];
  rotation?: Rotation;
  /**
   * @minItems 3
   * @maxItems 3
   */
  scale?: [number, number, number];
  target?: AimTarget | null;
  /**
   * The clock for node-owned animation and media: local = offset + (parent - start) * speed, wrapped or held in the trimmed section.
   */
  time?: NodeClock | null;
  /**
   * @minItems 3
   * @maxItems 3
   */
  translation?: [number, number, number];
  type: "asset";
  visible?: boolean;
  visible_camera?: boolean;
  visible_diffuse?: boolean;
  visible_glossy?: boolean;
  visible_shadow?: boolean;
  visible_transmission?: boolean;
}
/**
 * Visibility is ANDed with ancestors. Reflections and diffuse transport query
 * scene geometry independently of camera visibility. Diffuse visibility controls AO
 * and indirect occlusion; specular visibility controls reflected appearance.
 */
export interface AssetNodeOverrides {
  light_link_tags?: string[] | null;
  materials?: {
    [k: string]: NameOr;
  };
  pass_index?: number | null;
  visible?: boolean;
  visible_camera?: boolean;
  visible_diffuse?: boolean;
  visible_glossy?: boolean;
  visible_shadow?: boolean;
  visible_transmission?: boolean;
}
export interface CameraNode {
  /**
   * When the node exists, in parent seconds. Off: no picture, no sound, no evaluation, children included.
   */
  active?: boolean | [Clock, Clock];
  /**
   * Layers evaluated on this node's clock; paths start at this node.
   */
  animation?: NodeLayer[];
  /**
   * Sound source and gain over this node's complete subtree mix.
   */
  audio?: Audio | null;
  children?: Node[];
  /**
   * 2D canvas only: the named node's shape clips this node, drawn in this node's coordinates (SVG
   * clip-path, userSpaceOnUse).
   */
  "clip-path"?: string | null;
  /**
   * `{space: "2d"}`: a canvas whose children paint to one picture; `{space: "3d"}`, in a canvas: a closed
   * 3D world rendered to one picture and placed in the canvas (END-STATE-API §7).
   */
  composition?: Composition | null;
  /**
   * Tool data: any JSON object, kept with the node and read back by `ask`. Rendering ignores it,
   * so serializing the typed scene (its identity and every session comparison) leaves it out.
   */
  extras?: {
    [k: string]: unknown;
  } | null;
  /**
   * 2D canvas only: CSS filter functions over the node's picture, in order.
   * The blur length is the Gaussian standard deviation before transforms.
   */
  filter?: string | null;
  focus_object?: string | null;
  /**
   * Cycles holdout: transparent black on transparent film; opaque black otherwise.
   */
  is_holdout?: boolean;
  /**
   * Cycles shadow catcher. Combined treats this surface as a holdout.
   */
  is_shadow_catcher?: boolean;
  isolation?: Isolation;
  light_link_tags?: string[];
  /**
   * 2D canvas only: the named node's picture masks this node, drawn in this node's
   * coordinates (SVG mask, userSpaceOnUse).
   */
  mask?: string | null;
  /**
   * How this picture supplies coverage when another node references it as a mask.
   */
  "mask-type"?: "luminance" | "alpha";
  material?: NameOr | null;
  "mix-blend-mode"?: MixBlendMode;
  name?: string;
  /**
   * 2D canvas only: the node's whole picture, children included, placed once (CSS opacity).
   */
  opacity?: number;
  pass_index?: number | null;
  /**
   * Ordered positional IK constraints evaluated after animation.
   */
  rig?: Rig[];
  rotation?: Rotation;
  /**
   * @minItems 3
   * @maxItems 3
   */
  scale?: [number, number, number];
  target?: AimTarget | null;
  /**
   * The clock for node-owned animation and media: local = offset + (parent - start) * speed, wrapped or held in the trimmed section.
   */
  time?: NodeClock | null;
  /**
   * @minItems 3
   * @maxItems 3
   */
  translation?: [number, number, number];
  type: "camera";
  visible?: boolean;
  visible_camera?: boolean;
  visible_diffuse?: boolean;
  visible_glossy?: boolean;
  visible_shadow?: boolean;
  visible_transmission?: boolean;
}
export interface LightNode {
  /**
   * When the node exists, in parent seconds. Off: no picture, no sound, no evaluation, children included.
   */
  active?: boolean | [Clock, Clock];
  angle?: number;
  /**
   * Layers evaluated on this node's clock; paths start at this node.
   */
  animation?: NodeLayer[];
  /**
   * Sound source and gain over this node's complete subtree mix.
   */
  audio?: Audio | null;
  children?: Node[];
  /**
   * 2D canvas only: the named node's shape clips this node, drawn in this node's coordinates (SVG
   * clip-path, userSpaceOnUse).
   */
  "clip-path"?: string | null;
  /**
   * None: LightShape::default_color (white, or Blender's world colour for an
   * environment without an image).
   *
   * @minItems 3
   * @maxItems 3
   */
  color?: [number, number, number] | null;
  /**
   * `{space: "2d"}`: a canvas whose children paint to one picture; `{space: "3d"}`, in a canvas: a closed
   * 3D world rendered to one picture and placed in the canvas (END-STATE-API §7).
   */
  composition?: Composition | null;
  emitter_shape?: EmitterShape | null;
  energy?: number | null;
  /**
   * Tool data: any JSON object, kept with the node and read back by `ask`. Rendering ignores it,
   * so serializing the typed scene (its identity and every session comparison) leaves it out.
   */
  extras?: {
    [k: string]: unknown;
  } | null;
  /**
   * Scene-linear RGB filter across a rectangle emitter.
   */
  face_image?: NameOr4 | null;
  falloff_smooth?: number;
  /**
   * 2D canvas only: CSS filter functions over the node's picture, in order.
   * The blur length is the Gaussian standard deviation before transforms.
   */
  filter?: string | null;
  illuminates?: string[] | null;
  image?: NameOr4 | null;
  /**
   * Cycles holdout: transparent black on transparent film; opaque black otherwise.
   */
  is_holdout?: boolean;
  /**
   * Cycles shadow catcher. Combined treats this surface as a holdout.
   */
  is_shadow_catcher?: boolean;
  isolation?: Isolation;
  light_link_tags?: string[];
  /**
   * Source light group name for `lightgroup:NAME` passes on `std/path`.
   */
  lightgroup?: string | null;
  /**
   * 2D canvas only: the named node's picture masks this node, drawn in this node's
   * coordinates (SVG mask, userSpaceOnUse).
   */
  mask?: string | null;
  /**
   * How this picture supplies coverage when another node references it as a mask.
   */
  "mask-type"?: "luminance" | "alpha";
  /**
   * Environment radiance material instance.
   */
  material?: NameOr | null;
  /**
   * Physical world fog material on an environment light.
   */
  medium?: NameOr | null;
  "mix-blend-mode"?: MixBlendMode;
  name?: string;
  /**
   * 2D canvas only: the node's whole picture, children included, placed once (CSS opacity).
   */
  opacity?: number;
  pass_index?: number | null;
  radius?: number;
  /**
   * Ordered positional IK constraints evaluated after animation.
   */
  rig?: Rig[];
  rotation?: Rotation;
  /**
   * @minItems 3
   * @maxItems 3
   */
  scale?: [number, number, number];
  shadowed_by?: string[] | null;
  shape: LightShape;
  size?: number;
  size_y?: number | null;
  spot_blend?: number;
  spot_size?: number;
  spread?: number;
  target?: AimTarget | null;
  /**
   * None: `color` alone. Some(kelvin): `color` × std.color blackbody(kelvin).
   */
  temperature?: number | null;
  /**
   * The clock for node-owned animation and media: local = offset + (parent - start) * speed, wrapped or held in the trimmed section.
   */
  time?: NodeClock | null;
  /**
   * @minItems 3
   * @maxItems 3
   */
  translation?: [number, number, number];
  type: "light";
  visible?: boolean;
  visible_camera?: boolean;
  visible_diffuse?: boolean;
  visible_glossy?: boolean;
  visible_shadow?: boolean;
  visible_transmission?: boolean;
}
/**
 * 2D canvas only (END-STATE-API §7, text): CSS's names for the properties of text; the origin
 * is the top-left of the text box; the glyph outlines take SVG's fill, stroke and stroke-width.
 */
export interface TextNode {
  /**
   * When the node exists, in parent seconds. Off: no picture, no sound, no evaluation, children included.
   */
  active?: boolean | [Clock, Clock];
  /**
   * Layers evaluated on this node's clock; paths start at this node.
   */
  animation?: NodeLayer[];
  /**
   * Sound source and gain over this node's complete subtree mix.
   */
  audio?: Audio | null;
  children?: Node[];
  /**
   * 2D canvas only: the named node's shape clips this node, drawn in this node's coordinates (SVG
   * clip-path, userSpaceOnUse).
   */
  "clip-path"?: string | null;
  /**
   * `{space: "2d"}`: a canvas whose children paint to one picture; `{space: "3d"}`, in a canvas: a closed
   * 3D world rendered to one picture and placed in the canvas (END-STATE-API §7).
   */
  composition?: Composition | null;
  content: Content;
  direction?: Direction;
  /**
   * Tool data: any JSON object, kept with the node and read back by `ask`. Rendering ignores it,
   * so serializing the typed scene (its identity and every session comparison) leaves it out.
   */
  extras?: {
    [k: string]: unknown;
  } | null;
  fill?: Paint;
  /**
   * 2D canvas only: CSS filter functions over the node's picture, in order.
   * The blur length is the Gaussian standard deviation before transforms.
   */
  filter?: string | null;
  font: FontFiles;
  "font-feature-settings"?: string;
  "font-size"?: number;
  "font-style"?: FontStyle;
  "font-variation-settings"?: string;
  "font-weight"?: FontWeight;
  /**
   * Cycles holdout: transparent black on transparent film; opaque black otherwise.
   */
  is_holdout?: boolean;
  /**
   * Cycles shadow catcher. Combined treats this surface as a holdout.
   */
  is_shadow_catcher?: boolean;
  isolation?: Isolation;
  "letter-spacing"?: number;
  light_link_tags?: string[];
  "line-break"?: LineBreak;
  "line-height"?: LineHeight;
  /**
   * 2D canvas only: the named node's picture masks this node, drawn in this node's
   * coordinates (SVG mask, userSpaceOnUse).
   */
  mask?: string | null;
  /**
   * How this picture supplies coverage when another node references it as a mask.
   */
  "mask-type"?: "luminance" | "alpha";
  "mix-blend-mode"?: MixBlendMode;
  name?: string;
  /**
   * 2D canvas only: the node's whole picture, children included, placed once (CSS opacity).
   */
  opacity?: number;
  pass_index?: number | null;
  /**
   * Ordered positional IK constraints evaluated after animation.
   */
  rig?: Rig[];
  rotation?: Rotation;
  /**
   * @minItems 3
   * @maxItems 3
   */
  scale?: [number, number, number];
  stroke?: Paint;
  "stroke-width"?: number;
  "tab-size"?: TabSize;
  target?: AimTarget | null;
  "text-align"?: TextAlign;
  /**
   * The clock for node-owned animation and media: local = offset + (parent - start) * speed, wrapped or held in the trimmed section.
   */
  time?: NodeClock | null;
  /**
   * @minItems 3
   * @maxItems 3
   */
  translation?: [number, number, number];
  type: "text";
  visible?: boolean;
  visible_camera?: boolean;
  visible_diffuse?: boolean;
  visible_glossy?: boolean;
  visible_shadow?: boolean;
  visible_transmission?: boolean;
  "white-space"?: WhiteSpace;
  width?: number | null;
  "word-break"?: WordBreak;
  "word-spacing"?: number;
}
/**
 * One styled run of `content`: its text and the CSS and SVG properties it sets; where it sets none, the
 * node's apply.
 */
export interface Run {
  content: string;
  fill?: Paint | null;
  font?: FontFiles | null;
  "font-feature-settings"?: string | null;
  "font-size"?: number | null;
  "font-style"?: FontStyle | null;
  "font-variation-settings"?: string | null;
  "font-weight"?: FontWeight | null;
  "letter-spacing"?: number | null;
  stroke?: Paint | null;
}
/**
 * An image as a paint: bound as every image is (`{image: name}`), drawn in the shape's bounding box
 * and clipped by the shape.
 */
export interface ImagePaint {
  fit?: Fit | null;
  image: string;
}
/**
 * A canvas fragment program, evaluated inside the fill or stroke coverage.
 */
export interface MaterialPaint {
  material: NameOr;
}
/**
 * 2D canvas only (END-STATE-API §7, path): SVG 2's path data and paint properties, with SVG's
 * names and meanings; colours are CSS colours.
 */
export interface PathNode {
  /**
   * When the node exists, in parent seconds. Off: no picture, no sound, no evaluation, children included.
   */
  active?: boolean | [Clock, Clock];
  /**
   * Layers evaluated on this node's clock; paths start at this node.
   */
  animation?: NodeLayer[];
  /**
   * Sound source and gain over this node's complete subtree mix.
   */
  audio?: Audio | null;
  children?: Node[];
  /**
   * 2D canvas only: the named node's shape clips this node, drawn in this node's coordinates (SVG
   * clip-path, userSpaceOnUse).
   */
  "clip-path"?: string | null;
  /**
   * `{space: "2d"}`: a canvas whose children paint to one picture; `{space: "3d"}`, in a canvas: a closed
   * 3D world rendered to one picture and placed in the canvas (END-STATE-API §7).
   */
  composition?: Composition | null;
  d?: string;
  /**
   * Tool data: any JSON object, kept with the node and read back by `ask`. Rendering ignores it,
   * so serializing the typed scene (its identity and every session comparison) leaves it out.
   */
  extras?: {
    [k: string]: unknown;
  } | null;
  fill?: Paint;
  "fill-opacity"?: number;
  "fill-rule"?: FillRule;
  /**
   * 2D canvas only: CSS filter functions over the node's picture, in order.
   * The blur length is the Gaussian standard deviation before transforms.
   */
  filter?: string | null;
  /**
   * Cycles holdout: transparent black on transparent film; opaque black otherwise.
   */
  is_holdout?: boolean;
  /**
   * Cycles shadow catcher. Combined treats this surface as a holdout.
   */
  is_shadow_catcher?: boolean;
  isolation?: Isolation;
  light_link_tags?: string[];
  /**
   * 2D canvas only: the named node's picture masks this node, drawn in this node's
   * coordinates (SVG mask, userSpaceOnUse).
   */
  mask?: string | null;
  /**
   * How this picture supplies coverage when another node references it as a mask.
   */
  "mask-type"?: "luminance" | "alpha";
  "mix-blend-mode"?: MixBlendMode;
  name?: string;
  /**
   * 2D canvas only: the node's whole picture, children included, placed once (CSS opacity).
   */
  opacity?: number;
  "paint-order"?: string;
  pass_index?: number | null;
  pathLength?: number | null;
  /**
   * Ordered positional IK constraints evaluated after animation.
   */
  rig?: Rig[];
  rotation?: Rotation;
  /**
   * @minItems 3
   * @maxItems 3
   */
  scale?: [number, number, number];
  stroke?: Paint;
  "stroke-dasharray"?: DashArray;
  "stroke-dashoffset"?: number;
  "stroke-linecap"?: LineCap;
  "stroke-linejoin"?: LineJoin;
  "stroke-miterlimit"?: number;
  "stroke-opacity"?: number;
  "stroke-width"?: number;
  target?: AimTarget | null;
  /**
   * The clock for node-owned animation and media: local = offset + (parent - start) * speed, wrapped or held in the trimmed section.
   */
  time?: NodeClock | null;
  /**
   * @minItems 3
   * @maxItems 3
   */
  translation?: [number, number, number];
  type: "path";
  visible?: boolean;
  visible_camera?: boolean;
  visible_diffuse?: boolean;
  visible_glossy?: boolean;
  visible_shadow?: boolean;
  visible_transmission?: boolean;
}
export interface Propagation {
  /**
   * World-space minimum and maximum in metres; rays leaving continue straight.
   *
   * @minItems 2
   * @maxItems 2
   */
  bounds: [[number, number, number], [number, number, number]];
  /**
   * Program exporting PropagationStep propagation(PropagationContext, Inputs).
   */
  program: string;
}
export interface Render {
  /**
   * Shader AOV declarations; color outputs contain scene-linear RGB.
   */
  aovs?: Aov[];
  background?: Background;
  camera?: string | null;
  /**
   * Cryptomatte rank count per pixel for `crypto_object`, `crypto_material` and `crypto_asset` on `std/path`.
   */
  cryptomatte_levels?: number;
  duration?: Clock;
  fps?: Time;
  mist?: Mist;
  motion_blur?: MotionBlur | null;
  /**
   * @minItems 2
   * @maxItems 2
   */
  resolution?: [number, number];
  root?: string | null;
}
export interface Aov {
  name: string;
  type: AovType;
}
export interface Mist {
  depth?: number;
  falloff?: MistFalloff;
  start?: number;
}
export interface MotionBlur {
  position?: MotionBlurPosition;
  shutter?: number;
}
/**
 * A deterministic fixed-clock schedule over ordinary typed named buffers.
 */
export interface Simulation {
  /**
   * Positive fixed tick duration, in seconds; independent of render FPS.
   */
  dt: number | string;
  /**
   * Ordered compute program names establishing S0.
   */
  init: string[];
  /**
   * Ordered, nonoverlapping ranges of tick passes with bounded iteration counts.
   */
  repeats?: SimulationRepeat[];
  /**
   * Simulation randomness is independent of image sampling randomness.
   */
  seed: number;
  /**
   * Bundled solvers as their builders recorded them. A recorded solver's
   * expanded resources and passes are a read-only view of this record.
   */
  solvers?: SolverRecord[];
  /**
   * Complete persistent state and scratch buffers used by these passes.
   */
  state: string[];
  /**
   * Ordered compute program names advancing Sn to Sn+1.
   */
  steps: string[];
  /**
   * Time of the initialized state S0, in seconds.
   */
  t0: number | string;
}
export interface SimulationRepeat {
  /**
   * Index of the first step after the block.
   */
  end: number;
  /**
   * Buffers grown together when the measured count exceeds their row capacity.
   */
  grow?: GrowableBuffers | null;
  /**
   * Maximum number of passes through the block.
   */
  iterations: number;
  /**
   * Index of the first step in the repeated block.
   */
  start: number;
  /**
   * Fixed u32[3] control: requested subdivision factor, substep index, substeps per tick.
   */
  substeps?: string | null;
  /**
   * A matching word at the end of a sweep declares all later sweeps no-ops.
   */
  until?: RepeatUntil | null;
}
export interface GrowableBuffers {
  /**
   * One-dimensional state buffers scaled together. The shortest declared length
   * is the initial row capacity. Other lengths must be whole multiples of it.
   */
  buffers: string[];
  /**
   * Fixed, single-u32 state buffer holding the number of required rows.
   */
  count: string;
}
export interface RepeatUntil {
  /**
   * Single-u32 simulation state buffer written within the repeated range.
   */
  buffer: string;
  /**
   * Word value that ends the repeat.
   */
  equals: number;
}
/**
 * One bundled solver's intent: the library and the options its builder took.
 */
export interface SolverRecord {
  /**
   * Bundled solver library, such as `sim/rigid`.
   */
  library: string;
  /**
   * The builder options, including the solver name.
   */
  options: {
    [k: string]: unknown;
  };
}
export interface ProfileFile {
  /**
   * Library name or file relative to this file. Objects merge before defaults.
   */
  base?: string;
  /**
   * Render defaults for delivery fields omitted by the scene and call.
   */
  delivery?: string | null;
  description?: string;
  /**
   * Replacement lighting layer evaluated relative to the shot camera.
   */
  fragment?: string | null;
  /**
   * Source of primary hits. Required after base inheritance.
   */
  primary?: "raster" | "ray";
  /**
   * Scene-linear reconstruction. Auto selects fast OIDN or native fallback.
   */
  reconstruct?: "auto" | "oidn" | "sequence" | "film" | "none";
  sampling?: Sampling;
  secondary?: Secondary;
  /**
   * Surface evaluation for primary hits.
   */
  shading?: "material" | "clay";
  version: number;
}
/**
 * Camera sample cap, optional relative noise target and deterministic seed.
 */
export interface Sampling {
  /**
   * Budget for automatic sampling with the preferred reconstruction.
   */
  auto_samples?: number;
  /**
   * Automatic budget with native reconstruction when fast denoising is unavailable.
   */
  fallback_samples?: number;
  noise_target?: number | null;
  samples?: number | Auto;
  seed?: number;
}
/**
 * Total and per-lobe bounds on transport after primary visibility.
 */
export interface Secondary {
  bounces?: number;
  diffuse?: Lobe;
  glossy?: Lobe;
  indirect_clamp?: number;
  transmission?: Lobe;
}
export interface Lobe {
  bounces?: number;
}
/**
 * A render-call destination. Raw destinations bypass the view and have no default display.
 */
export interface OutputDestination {
  color_space?: WorkingColorSpace;
  display?: OutputDisplay;
  file: string;
  peak_luminance?: number;
  reference_white?: number;
}
