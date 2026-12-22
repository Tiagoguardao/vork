# Generated from scene.schema.json; do not edit.
from __future__ import annotations
from typing import Any, Literal, Never, Union, TypedDict, Required

Active = Union[bool, list['Clock']]
AimTarget = Union[str, list[float]]
AovResolve = Literal['coverage']
AovType = Literal['value', 'color']
Auto = Literal['auto']
Background = Union[list[float], 'BackgroundMode', str]
BackgroundMode = Literal['environment', 'transparent']
Blend = Literal['replace', 'combine']
BooleanOperation = Literal['union', 'difference', 'intersection']
Buffer = Union['InlineBuffer', 'FileBuffer', 'DenseBuffer', 'DenseFileBuffer']
BufferType = Literal['f32', 'i32', 'u32', 'vec2', 'vec3', 'vec4', 'ivec2', 'ivec3', 'ivec4', 'uvec2', 'uvec3', 'uvec4', 'mat4']
Channel = Literal['r', 'g', 'b', 'a', 'rgb']
Choice = Union[int, 'Auto']
Clock = Union[float, str]
ColorSpace = Literal['sRGB', 'Linear Rec.709', 'Linear Rec.2020', 'ACEScg', 'Display P3', 'Non-Color']
CompositeEntry = Union['NameOr', 'CompositeNode']
CompositeResolution = Union[list[int], float]
ComputeDispatch = Union[int, list[int]]
ComputeSchedule = Union[Literal['frame', 'install'], Literal['simulation']]
Content = Union[str, list['Run']]
CurveBasis = Literal['centripetal', 'linear']
DashArray = Union['NoDash', list[float]]
DenoiseMode = Union[bool, 'DenoisePreset']
DenoisePreset = Literal['sequence']
Direction = Literal['ltr', 'rtl']
EmitterShape = Literal['outward_sphere', 'two_sided_sphere', 'receiver_facing_disk']
Factor = Union[float, list[float]]
FillRule = Literal['nonzero', 'evenodd']
Fit = Literal['contain', 'cover', 'fill', 'none']
FontFiles = Union[str, list[str]]
FontStyle = Literal['normal', 'italic', 'oblique']
FontWeight = Union['FontWeightKeyword', float]
FontWeightKeyword = Literal['normal', 'bold']
Geometry = Union['BufferGeometry', 'StdGeometry', 'TerrainGeometry', 'BooleanGeometry', 'BevelGeometry']
GeometryOperand = Union[str, 'GeometryOperand1']
GeometryStage = Literal['deform', 'compute', 'displace']
InlineDataSchema = Union[list[float], list[list[float]]]
Input = Union[float, list[float], bool, 'BufferBinding', 'GeometryBinding', 'GeometryArrayBinding', 'TextureBinding', 'AttributeBinding', 'GridBinding', 'AovBinding', 'CoverageBinding', 'ChannelBinding', 'StepBinding', str]
Interpolation = Literal['STEP', 'LINEAR', 'CUBICSPLINE']
Isolation = Literal['auto', 'isolate']
KernelChannel = Union[Literal['color', 'noisy_image', 'depth', 'view_normal', 'object_index', 'object_index_coverage', 'motion', 'shadow_catcher'], str, str]
Keys = Union[list[list[Any]], 'Keys1']
Layer = Union['TrackLayer', 'ClipLayer']
LightShape = Literal['sun', 'point', 'spot', 'rectangle', 'ellipse', 'environment']
LineBreak = Literal['auto', 'loose', 'normal', 'strict', 'anywhere']
LineCap = Literal['butt', 'round', 'square']
LineHeight = Union['LineHeightNormal', float]
LineHeightNormal = Literal['normal']
LineJoin = Literal['miter', 'round', 'bevel']
MagFilter = Literal['nearest', 'linear']
MaskType = Literal['luminance', 'alpha']
Material = Union['ProgramMaterial', 'GraphMaterial']
MinFilter = Literal['nearest', 'linear', 'nearest_mipmap_nearest', 'linear_mipmap_nearest', 'nearest_mipmap_linear', 'linear_mipmap_linear']
MistFalloff = Literal['quadratic', 'linear', 'inverse_quadratic']
MixBlendMode = Literal['normal', 'multiply', 'screen', 'overlay', 'darken', 'lighten', 'color-dodge', 'color-burn', 'hard-light', 'soft-light', 'difference', 'exclusion', 'hue', 'saturation', 'color', 'luminosity']
MotionBlurPosition = Literal['start', 'center', 'end']
NameOr = Union[str, 'Material']
NameOr2 = Union[str, 'Program']
NameOr3 = Union[str, 'Buffer']
NameOr4 = Union[str, 'Image']
NameOr5 = Union[str, 'Geometry']
NoDash = Literal['none']
NoPaint = Literal['none']
Node = Union['TransformNode', 'MeshNode', 'AssetNode', 'CameraNode', 'LightNode', 'TextNode', 'PathNode']
NodeLayer = Union['NodeTrackLayer', 'NodeClipLayer']
Opacity = Literal['coverage', 'transmittance']
Operation = dict[str, Union[str, 'Port']]
OutputDisplay = Literal['sRGB', 'Display P3', 'Rec.2100-PQ', 'Rec.2100-HLG']
Paint = Union['NoPaint', str, 'ImagePaint', 'MaterialPaint']
PathSegment = Union[str, int]
PointShape = Union[Literal['sphere'], Literal['disc']]
Port = Union['Wire', list[list[Any]], 'Input']
Primary = Literal['raster', 'ray']
Profile = 'ProfileFile'
Program = Union['FileProgram', 'SourceProgram', 'NamedProgram']
Reconstruction = Literal['auto', 'oidn', 'sequence', 'film', 'none']
Rotation = Union[list[float], 'Rotation1']
Shading = Literal['material', 'clay']
SimCallback = Literal['smoke_source', 'smoke_modifier', 'smoke_force', 'rigid_force', 'particle_force', 'particle_source']
SimReceipt = Literal['rigid', 'smoke_open_floor']
Space = Literal['2d', '3d']
Stop = Union[float, list[float]]
SubdivisionType = Literal['catmull_clark', 'simple']
Surface = Union['Wire', 'Operation']
TabSize = Union[float, str]
TerrainCliffs = Union[bool, 'CliffSettings']
TextAlign = Literal['start', 'end', 'left', 'right', 'center', 'justify']
Time = Union[float, str]
Topology = Union[Literal['triangles', 'points', 'curves'], Literal['volume'], Literal['implicit']]
WhiteSpace = Literal['normal', 'nowrap', 'pre', 'pre-wrap', 'pre-line', 'break-spaces']
WordBreak = Literal['normal', 'break-all', 'keep-all', 'break-word']
WorkingColorSpace = Literal['Linear Rec.709', 'Linear Rec.2020', 'ACEScg', 'sRGB', 'Display P3']
Wrap = Literal['repeat', 'clamp_to_edge', 'mirrored_repeat']
Aov = TypedDict('Aov', {'name': Required[str], 'type': Required['AovType']}, total=False)
AovBinding = TypedDict('AovBinding', {'aov': Required[str]}, total=False)
AssetNodeOverrides = TypedDict('AssetNodeOverrides', {'light_link_tags': Union[list[str], None], 'materials': dict[str, 'NameOr'], 'pass_index': Union[int, None], 'visible': bool, 'visible_camera': bool, 'visible_diffuse': bool, 'visible_glossy': bool, 'visible_shadow': bool, 'visible_transmission': bool}, total=False)
AttributeBinding = TypedDict('AttributeBinding', {'attribute': Required[str], 'channel': Union['Channel', None], 'factor': Union['Factor', None]}, total=False)
Audio = TypedDict('Audio', {'file': Union[str, None], 'gain': float}, total=False)
InlineBuffer = TypedDict('InlineBuffer', {'count': Union[int, None], 'data': Required[Union['InlineDataSchema']], 'dims': None, 'file': None, 'grid': Union[str, None], 'offset': int, 'type': Required['BufferType']}, total=False)
FileBuffer = TypedDict('FileBuffer', {'count': Union[int, None], 'data': None, 'dims': None, 'file': Required[Union[str]], 'grid': Union[str, None], 'offset': int, 'type': Required['BufferType']}, total=False)
DenseBuffer = TypedDict('DenseBuffer', {'count': None, 'data': Union['InlineDataSchema', None], 'dims': Required[list[int]], 'file': None, 'grid': None, 'offset': int, 'type': Required['BufferType']}, total=False)
DenseFileBuffer = TypedDict('DenseFileBuffer', {'count': Union[int, None], 'data': None, 'dims': Required[list[int]], 'file': Required[Union[str]], 'grid': None, 'offset': int, 'type': Required['BufferType']}, total=False)
BufferBinding = TypedDict('BufferBinding', {'buffer': Required['NameOr3']}, total=False)
ChannelBinding = TypedDict('ChannelBinding', {'channel': Required['KernelChannel'], 'resolve': Union['AovResolve', None]}, total=False)
CliffSettings = TypedDict('CliffSettings', {'joints': Union[list['JointFamily'], None], 'retreat': Union[float, None], 'seed': int}, total=False)
Clip = TypedDict('Clip', {'file': Union[str, None], 'index': Union[int, None], 'name': Union[str, None], 'retarget': Union['Retarget', None], 'target': Required[str]}, total=False)
CompositeNode = TypedDict('CompositeNode', {'material': Required['NameOr'], 'name': Union[str, None], 'resolution': Union['CompositeResolution', None]}, total=False)
Composition = TypedDict('Composition', {'background': Union['Background', None], 'camera': Union[str, None], 'color_space': 'WorkingColorSpace', 'compositor': list['CompositeEntry'], 'preserveAspectRatio': Union[str, None], 'space': 'Space', 'view': 'NameOr', 'viewBox': Union[list[float], None]}, total=False)
CoverageBinding = TypedDict('CoverageBinding', {'coverage': Required['ObjectCoverage']}, total=False)
EdgeCrease = TypedDict('EdgeCrease', {'crease': Required[float], 'vertices': Required[list[int]]}, total=False)
BufferGeometry = TypedDict('BufferGeometry', {'attributes': Required[dict[str, 'NameOr3']], 'basis': Union['CurveBasis', None], 'count': Union['NameOr3', None], 'crease_edge': list['EdgeCrease'], 'curve_vertex_counts': Union['NameOr3', None], 'face_vertex_counts': Union[list[int], None], 'generation': Union[str, None], 'ids': Union['NameOr3', None], 'indices': Union['NameOr3', None], 'material_ranges': list['MaterialRange'], 'morphs': dict[str, 'Morph'], 'output': Union[str, None], 'point_shape': Union['PointShape', None], 'status': Union['GeometryStatus', None], 'subdivision': Union['SubdivisionSurface', None], 'take': Union[str, None], 'tile_grid': Union['TileGrid', None], 'topology': 'Topology', 'widths': Union['NameOr3', None]}, total=False)
StdGeometry = TypedDict('StdGeometry', {'font': Union[str, None], 'std': Required[str]}, total=False)
TerrainGeometry = TypedDict('TerrainGeometry', {'cliffs': Union['TerrainCliffs', None], 'erode': Union['TerrainErode', None], 'geo': Required[Literal['terrain']], 'height': Required[list[list[float]]], 'height_mask': Union[list[float], None], 'noise': Union['TerrainNoise', None], 'origin': list[float], 'slope_mask': Union[list[float], None], 'spacing': Required[float], 'strata': Union['TerrainStrata', None]}, total=False)
BooleanGeometry = TypedDict('BooleanGeometry', {'geo': Required[Literal['boolean']], 'inputs': Required[list['GeometryOperand']], 'operation': Required['BooleanOperation']}, total=False)
BevelGeometry = TypedDict('BevelGeometry', {'angle': float, 'geo': Required[Literal['bevel']], 'input': Required['GeometryOperand'], 'segments': int, 'width': Required[float]}, total=False)
GeometryArrayBinding = TypedDict('GeometryArrayBinding', {'geometries': Required[list[str]]}, total=False)
GeometryBinding = TypedDict('GeometryBinding', {'geometry': Required[str]}, total=False)
GeometryOperand1 = TypedDict('GeometryOperand1', {'geometry': Required[str], 'rotation': 'Rotation', 'scale': list[float], 'translation': list[float]}, total=False)
GeometryStatus = TypedDict('GeometryStatus', {'buffer': Required['NameOr3'], 'message': Required[str]}, total=False)
Graph = TypedDict('Graph', {'nodes': dict[str, 'Operation'], 'surface': Required['Surface']}, total=False)
GridBinding = TypedDict('GridBinding', {'grid': Required['NameOr3']}, total=False)
GrowableBuffers = TypedDict('GrowableBuffers', {'buffers': Required[list[str]], 'count': Required[str]}, total=False)
Image = TypedDict('Image', {'color_space': Union['ColorSpace', None], 'composition': Union['ImageComposition', None], 'file': Union[str, None], 'mag_filter': 'MagFilter', 'min_filter': 'MinFilter', 'render': Union['ImageRender', None], 'time': Union['Clock', None], 'wrap_s': 'Wrap', 'wrap_t': 'Wrap'}, total=False)
ImageComposition = TypedDict('ImageComposition', {'compositor': list['CompositeEntry']}, total=False)
ImagePaint = TypedDict('ImagePaint', {'fit': Union['Fit', None], 'image': Required[str]}, total=False)
ImageRender = TypedDict('ImageRender', {'background': 'Background', 'camera': Union[str, None], 'resolution': list[int], 'root': Union[str, None]}, total=False)
Instances = TypedDict('Instances', {'attributes': dict[str, 'NameOr3'], 'count': Union['NameOr3', None], 'generation': Union[str, None], 'ids': Union['NameOr3', None], 'output': Union[str, None], 'take': Union[str, None]}, total=False)
JointFamily = TypedDict('JointFamily', {'spacing': Required[float], 'strike': Required[float]}, total=False)
JointLimit = TypedDict('JointLimit', {'axis': Required[list[float]], 'swing': Required[float], 'twist': Required[list[float]]}, total=False)
Keys1 = TypedDict('Keys1', {'times': Required['NameOr3'], 'values': Required['NameOr3']}, total=False)
TrackLayer = TypedDict('TrackLayer', {'blend': 'Blend', 'clip': None, 'loop': bool, 'name': Union[str, None], 'offset': float, 'speed': float, 'tracks': Required[Union[list['Track']]], 'weight': float}, total=False)
ClipLayer = TypedDict('ClipLayer', {'blend': 'Blend', 'clip': Required[Union['Clip']], 'loop': bool, 'name': Union[str, None], 'offset': float, 'speed': float, 'tracks': None, 'weight': float}, total=False)
Lobe = TypedDict('Lobe', {'bounces': int}, total=False)
ProgramMaterial = TypedDict('ProgramMaterial', {'double_sided': bool, 'extinction_majorant': Union[float, None], 'graph': Never, 'inputs': dict[str, 'Input'], 'lightgroup': Union[str, None], 'opacity': Union['Opacity', None], 'pass_index': Union[int, None], 'priority': int, 'program': 'NameOr2'}, total=False)
GraphMaterial = TypedDict('GraphMaterial', {'double_sided': bool, 'extinction_majorant': Union[float, None], 'graph': Required['Graph'], 'inputs': Never, 'lightgroup': Union[str, None], 'opacity': Union['Opacity', None], 'pass_index': Union[int, None], 'priority': int, 'program': Never}, total=False)
MaterialPaint = TypedDict('MaterialPaint', {'material': Required['NameOr']}, total=False)
MaterialRange = TypedDict('MaterialRange', {'count': Required[int], 'material_index': Required[int], 'start': Required[int]}, total=False)
Mist = TypedDict('Mist', {'depth': float, 'falloff': 'MistFalloff', 'start': float}, total=False)
Morph = TypedDict('Morph', {'NORMAL': Union['NameOr3', None], 'POSITION': Required['NameOr3']}, total=False)
MotionBlur = TypedDict('MotionBlur', {'position': 'MotionBlurPosition', 'shutter': float}, total=False)
TransformNode = TypedDict('TransformNode', {'active': 'Active', 'animation': list['NodeLayer'], 'audio': Union['Audio', None], 'children': list['Node'], 'clip-path': Union[str, None], 'composition': Union['Composition', None], 'extras': Union[dict[str, Any], None], 'filter': Union[str, None], 'instances': Union['Instances', None], 'is_holdout': bool, 'is_shadow_catcher': bool, 'isolation': 'Isolation', 'light_link_tags': list[str], 'mask': Union[str, None], 'mask-type': 'MaskType', 'mix-blend-mode': 'MixBlendMode', 'name': str, 'opacity': float, 'pass_index': Union[int, None], 'rig': list['Rig'], 'rotation': 'Rotation', 'scale': list[float], 'target': Union['AimTarget', None], 'time': Union['NodeClock', None], 'translation': list[float], 'type': Literal['node'], 'visible': bool, 'visible_camera': bool, 'visible_diffuse': bool, 'visible_glossy': bool, 'visible_shadow': bool, 'visible_transmission': bool}, total=False)
MeshNode = TypedDict('MeshNode', {'active': 'Active', 'animation': list['NodeLayer'], 'audio': Union['Audio', None], 'children': list['Node'], 'clip-path': Union[str, None], 'composition': Union['Composition', None], 'extras': Union[dict[str, Any], None], 'filter': Union[str, None], 'geometry': Required['NameOr5'], 'instances': Union['Instances', None], 'is_holdout': bool, 'is_shadow_catcher': bool, 'isolation': 'Isolation', 'light_link_tags': list[str], 'mask': Union[str, None], 'mask-type': 'MaskType', 'materials': list['NameOr'], 'mix-blend-mode': 'MixBlendMode', 'morph_weights': dict[str, float], 'name': str, 'opacity': float, 'pass_index': Union[int, None], 'rig': list['Rig'], 'rotation': 'Rotation', 'scale': list[float], 'skin': Union['Skin', None], 'target': Union['AimTarget', None], 'time': Union['NodeClock', None], 'translation': list[float], 'type': Required[Literal['mesh']], 'visible': bool, 'visible_camera': bool, 'visible_diffuse': bool, 'visible_glossy': bool, 'visible_shadow': bool, 'visible_transmission': bool}, total=False)
AssetNode = TypedDict('AssetNode', {'active': 'Active', 'animation': list['NodeLayer'], 'audio': Union['Audio', None], 'children': list['Node'], 'clip-path': Union[str, None], 'composition': Union['Composition', None], 'extras': Union[dict[str, Any], None], 'file': Required[str], 'filter': Union[str, None], 'is_holdout': bool, 'is_shadow_catcher': bool, 'isolation': 'Isolation', 'light_link_tags': list[str], 'mask': Union[str, None], 'mask-type': 'MaskType', 'materials': dict[str, 'NameOr'], 'mix-blend-mode': 'MixBlendMode', 'name': str, 'nodes': dict[str, 'AssetNodeOverrides'], 'opacity': float, 'pass_index': Union[int, None], 'rig': list['Rig'], 'rotation': 'Rotation', 'scale': list[float], 'target': Union['AimTarget', None], 'time': Union['NodeClock', None], 'translation': list[float], 'type': Required[Literal['asset']], 'visible': bool, 'visible_camera': bool, 'visible_diffuse': bool, 'visible_glossy': bool, 'visible_shadow': bool, 'visible_transmission': bool}, total=False)
CameraNode = TypedDict('CameraNode', {'active': 'Active', 'animation': list['NodeLayer'], 'audio': Union['Audio', None], 'children': list['Node'], 'clip-path': Union[str, None], 'composition': Union['Composition', None], 'extras': Union[dict[str, Any], None], 'filter': Union[str, None], 'focus_object': Union[str, None], 'is_holdout': bool, 'is_shadow_catcher': bool, 'isolation': 'Isolation', 'light_link_tags': list[str], 'mask': Union[str, None], 'mask-type': 'MaskType', 'material': Union['NameOr', None], 'mix-blend-mode': 'MixBlendMode', 'name': str, 'opacity': float, 'pass_index': Union[int, None], 'rig': list['Rig'], 'rotation': 'Rotation', 'scale': list[float], 'target': Union['AimTarget', None], 'time': Union['NodeClock', None], 'translation': list[float], 'type': Required[Literal['camera']], 'visible': bool, 'visible_camera': bool, 'visible_diffuse': bool, 'visible_glossy': bool, 'visible_shadow': bool, 'visible_transmission': bool}, total=False)
LightNode = TypedDict('LightNode', {'active': 'Active', 'angle': float, 'animation': list['NodeLayer'], 'audio': Union['Audio', None], 'children': list['Node'], 'clip-path': Union[str, None], 'color': Union[list[float], None], 'composition': Union['Composition', None], 'emitter_shape': Union['EmitterShape', None], 'energy': Union[float, None], 'extras': Union[dict[str, Any], None], 'face_image': Union['NameOr4', None], 'falloff_smooth': float, 'filter': Union[str, None], 'illuminates': Union[list[str], None], 'image': Union['NameOr4', None], 'is_holdout': bool, 'is_shadow_catcher': bool, 'isolation': 'Isolation', 'light_link_tags': list[str], 'lightgroup': Union[str, None], 'mask': Union[str, None], 'mask-type': 'MaskType', 'material': Union['NameOr', None], 'medium': Union['NameOr', None], 'mix-blend-mode': 'MixBlendMode', 'name': str, 'opacity': float, 'pass_index': Union[int, None], 'radius': float, 'rig': list['Rig'], 'rotation': 'Rotation', 'scale': list[float], 'shadowed_by': Union[list[str], None], 'shape': Required['LightShape'], 'size': float, 'size_y': Union[float, None], 'spot_blend': float, 'spot_size': float, 'spread': float, 'target': Union['AimTarget', None], 'temperature': Union[float, None], 'time': Union['NodeClock', None], 'translation': list[float], 'type': Required[Literal['light']], 'visible': bool, 'visible_camera': bool, 'visible_diffuse': bool, 'visible_glossy': bool, 'visible_shadow': bool, 'visible_transmission': bool}, total=False)
TextNode = TypedDict('TextNode', {'active': 'Active', 'animation': list['NodeLayer'], 'audio': Union['Audio', None], 'children': list['Node'], 'clip-path': Union[str, None], 'composition': Union['Composition', None], 'content': Required['Content'], 'direction': 'Direction', 'extras': Union[dict[str, Any], None], 'fill': 'Paint', 'filter': Union[str, None], 'font': Required['FontFiles'], 'font-feature-settings': str, 'font-size': float, 'font-style': 'FontStyle', 'font-variation-settings': str, 'font-weight': 'FontWeight', 'is_holdout': bool, 'is_shadow_catcher': bool, 'isolation': 'Isolation', 'letter-spacing': float, 'light_link_tags': list[str], 'line-break': 'LineBreak', 'line-height': 'LineHeight', 'mask': Union[str, None], 'mask-type': 'MaskType', 'mix-blend-mode': 'MixBlendMode', 'name': str, 'opacity': float, 'pass_index': Union[int, None], 'rig': list['Rig'], 'rotation': 'Rotation', 'scale': list[float], 'stroke': 'Paint', 'stroke-width': float, 'tab-size': 'TabSize', 'target': Union['AimTarget', None], 'text-align': 'TextAlign', 'time': Union['NodeClock', None], 'translation': list[float], 'type': Required[Literal['text']], 'visible': bool, 'visible_camera': bool, 'visible_diffuse': bool, 'visible_glossy': bool, 'visible_shadow': bool, 'visible_transmission': bool, 'white-space': 'WhiteSpace', 'width': Union[float, None], 'word-break': 'WordBreak', 'word-spacing': float}, total=False)
PathNode = TypedDict('PathNode', {'active': 'Active', 'animation': list['NodeLayer'], 'audio': Union['Audio', None], 'children': list['Node'], 'clip-path': Union[str, None], 'composition': Union['Composition', None], 'd': str, 'extras': Union[dict[str, Any], None], 'fill': 'Paint', 'fill-opacity': float, 'fill-rule': 'FillRule', 'filter': Union[str, None], 'is_holdout': bool, 'is_shadow_catcher': bool, 'isolation': 'Isolation', 'light_link_tags': list[str], 'mask': Union[str, None], 'mask-type': 'MaskType', 'mix-blend-mode': 'MixBlendMode', 'name': str, 'opacity': float, 'paint-order': str, 'pass_index': Union[int, None], 'pathLength': Union[float, None], 'rig': list['Rig'], 'rotation': 'Rotation', 'scale': list[float], 'stroke': 'Paint', 'stroke-dasharray': 'DashArray', 'stroke-dashoffset': float, 'stroke-linecap': 'LineCap', 'stroke-linejoin': 'LineJoin', 'stroke-miterlimit': float, 'stroke-opacity': float, 'stroke-width': float, 'target': Union['AimTarget', None], 'time': Union['NodeClock', None], 'translation': list[float], 'type': Required[Literal['path']], 'visible': bool, 'visible_camera': bool, 'visible_diffuse': bool, 'visible_glossy': bool, 'visible_shadow': bool, 'visible_transmission': bool}, total=False)
NodeClock = TypedDict('NodeClock', {'duration': Union['Clock', None], 'loop': bool, 'offset': 'Clock', 'speed': 'Clock', 'start': Union['Clock', None]}, total=False)
NodeTrackLayer = TypedDict('NodeTrackLayer', {'blend': 'Blend', 'clip': None, 'loop': bool, 'name': Union[str, None], 'offset': float, 'speed': float, 'tracks': Required[Union[list['Track']]], 'weight': float}, total=False)
NodeClipLayer = TypedDict('NodeClipLayer', {'blend': 'Blend', 'clip': Required[Union['Clip']], 'loop': bool, 'name': Union[str, None], 'offset': float, 'speed': float, 'tracks': None, 'weight': float}, total=False)
ObjectCoverage = TypedDict('ObjectCoverage', {'object_index': Required[list[int]]}, total=False)
OutputDestination = TypedDict('OutputDestination', {'color_space': 'WorkingColorSpace', 'display': 'OutputDisplay', 'file': Required[str], 'peak_luminance': float, 'reference_white': float}, total=False)
ProfileFile = TypedDict('ProfileFile', {'base': str, 'delivery': Union[str, None], 'description': str, 'fragment': Union[str, None], 'primary': 'Primary', 'reconstruct': 'Reconstruction', 'sampling': 'Sampling', 'secondary': 'Secondary', 'shading': 'Shading', 'version': Required[int]}, total=False)
FileProgram = TypedDict('FileProgram', {'dispatch': Union['ComputeDispatch', None], 'file': Required[Union[str]], 'program': None, 'schedule': Union['ComputeSchedule', None], 'sim_callback': Union['SimCallback', None], 'sim_receipt': Union['SimReceipt', None], 'source': None, 'source_origin': None, 'stop_output': Union[str, None]}, total=False)
SourceProgram = TypedDict('SourceProgram', {'dispatch': Union['ComputeDispatch', None], 'file': None, 'program': None, 'schedule': Union['ComputeSchedule', None], 'sim_callback': Union['SimCallback', None], 'sim_receipt': Union['SimReceipt', None], 'source': Required[Union[str]], 'source_origin': Union[str, None], 'stop_output': Union[str, None]}, total=False)
NamedProgram = TypedDict('NamedProgram', {'dispatch': Union['ComputeDispatch', None], 'file': None, 'program': Required[str], 'schedule': Union['ComputeSchedule', None], 'sim_callback': Union['SimCallback', None], 'sim_receipt': Union['SimReceipt', None], 'source': None, 'source_origin': None, 'stop_output': Union[str, None]}, total=False)
Propagation = TypedDict('Propagation', {'bounds': Required[list[list[float]]], 'program': Required[str]}, total=False)
Render = TypedDict('Render', {'aovs': list['Aov'], 'background': 'Background', 'camera': Union[str, None], 'cryptomatte_levels': int, 'duration': 'Clock', 'fps': 'Time', 'mist': 'Mist', 'motion_blur': Union['MotionBlur', None], 'resolution': list[int], 'root': Union[str, None]}, total=False)
RepeatUntil = TypedDict('RepeatUntil', {'buffer': Required[str], 'equals': Required[int]}, total=False)
Retarget = TypedDict('Retarget', {'bone_map': Required[dict[str, str]], 'root': Required[str], 'source_pose': dict[str, list[float]], 'target_pose': dict[str, list[float]]}, total=False)
Rig = TypedDict('Rig', {'ik': Required[list[str]], 'limits': dict[str, 'JointLimit'], 'name': Union[str, None], 'pole': Union[str, None], 'target': Required[str], 'weight': float}, total=False)
Rotation1 = TypedDict('Rotation1', {'euler': Required[list[float]]}, total=False)
Run = TypedDict('Run', {'content': Required[str], 'fill': Union['Paint', None], 'font': Union['FontFiles', None], 'font-feature-settings': Union[str, None], 'font-size': Union[float, None], 'font-style': Union['FontStyle', None], 'font-variation-settings': Union[str, None], 'font-weight': Union['FontWeight', None], 'letter-spacing': Union[float, None], 'stroke': Union['Paint', None]}, total=False)
Sampling = TypedDict('Sampling', {'auto_samples': int, 'fallback_samples': int, 'noise_target': Union[float, None], 'samples': Union[int, 'Auto'], 'seed': int}, total=False)
Secondary = TypedDict('Secondary', {'bounces': int, 'diffuse': 'Lobe', 'glossy': 'Lobe', 'indirect_clamp': float, 'transmission': 'Lobe'}, total=False)
Settings = TypedDict('Settings', {'denoise': 'DenoiseMode', 'samples': int, 'seed': int}, total=False)
Simulation = TypedDict('Simulation', {'dt': Required['Clock'], 'init': Required[list[str]], 'repeats': list['SimulationRepeat'], 'seed': Required[int], 'solvers': list['SolverRecord'], 'state': Required[list[str]], 'steps': Required[list[str]], 't0': Required['Clock']}, total=False)
SimulationRepeat = TypedDict('SimulationRepeat', {'end': Required[int], 'grow': Union['GrowableBuffers', None], 'iterations': Required[int], 'start': Required[int], 'substeps': Union[str, None], 'until': Union['RepeatUntil', None]}, total=False)
Skin = TypedDict('Skin', {'inverse_bind_matrices': Required['NameOr3'], 'joints': Required[list[str]]}, total=False)
SolverRecord = TypedDict('SolverRecord', {'library': Required[str], 'options': Required[dict[str, Any]]}, total=False)
StepBinding = TypedDict('StepBinding', {'step': Required[str]}, total=False)
SubdivisionSurface = TypedDict('SubdivisionSurface', {'render_levels': int, 'subdivision_type': 'SubdivisionType', 'use_limit_surface': bool}, total=False)
TerrainBed = TypedDict('TerrainBed', {'erodibility': Required[float], 'thickness': Required[float]}, total=False)
TerrainErode = TypedDict('TerrainErode', {'rain': Required[float], 'repose': float, 'steps': Required[int]}, total=False)
TerrainNoise = TypedDict('TerrainNoise', {'amplitude': Required[float], 'seed': int, 'wavelength': Required[float]}, total=False)
TerrainStrata = TypedDict('TerrainStrata', {'beds': Required[list['TerrainBed']], 'datum': float, 'dip': list[float], 'warp': Union['TerrainNoise', None]}, total=False)
TextureBinding = TypedDict('TextureBinding', {'attribute': Union[str, None], 'channel': Union['Channel', None], 'factor': Union['Factor', None], 'image': Required['NameOr4']}, total=False)
TileGrid = TypedDict('TileGrid', {'ambient_kelvin': Union[float, None], 'count': Required[str], 'dimensions': Required[list[int]], 'domain_size': Union[list[float], None], 'keys': Required[str]}, total=False)
Track = TypedDict('Track', {'interpolation': Union['Interpolation', None], 'keys': Required['Keys'], 'path': Required[list['PathSegment']]}, total=False)
Wire = TypedDict('Wire', {'node': Required[str]}, total=False)
Scene = TypedDict('Scene', {'$schema': Union[str, None], 'animation': list['Layer'], 'buffers': dict[str, 'Buffer'], 'composition': Union['Composition', None], 'geometry': dict[str, 'Geometry'], 'geometry_stages': list['GeometryStage'], 'images': dict[str, 'Image'], 'materials': dict[str, 'Material'], 'nodes': Required[list['Node']], 'programs': dict[str, 'Program'], 'propagation': Union['Propagation', None], 'render': 'Render', 'simulation': Union['Simulation', None], 'version': Required[Literal[2]]}, total=False)


def __getattr__(name: str) -> Never:
    if name == "TextPaint":
        raise ImportError("TextPaint was renamed to Paint in vork 0.7.0; use Paint")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
