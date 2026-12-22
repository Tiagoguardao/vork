MATERIALS
A 2D path or text node can bind a material to its fill or stroke. See vork help paint for the fragment entry and coordinates.
Use std/openpbr (the default) for constant, image and named attribute inputs.
Keep built-in std material programs for the looks they already provide. For a
procedural surface, use a material graph to feed noise, ramps, math,
mixes and sampled textures into OpenPBR. Use custom Slang when the graph cannot
express the required surface or stage. Standard Previs uses clay shading.
To see graph colours in a raster preview, use std/final or set shading to material in a custom profile.
Graphs avoid per-material Slang compilation. On Rex, replacing large procedural
programs cut the first picture from 471 s to 165 s on an L4 with no prebuilt shaders.
In a five-material benchmark, moving one noise-and-ramp surface to a graph
increased median frame time by about 4–5% across four GPU and driver configurations.
See vork help materials --all for graph syntax.
Instance attributes are equal-length columns in node.instances.attributes. Bind a column by name and read it with Attribute<T> using float, int or uint scalars or vectors of up to four components. Use the node.instances.ids u32 buffer to match surviving instances across row reordering and compaction. Each live ID must be unique. A birth uses its current pose for motion history. Omitting ids matches by row.
Bind material.inputs.impacts = {"buffer":"impacts"} to read impacts_load(i) and impacts_count in surface or lit.
OpenPBR names emission_luminance in cd/m², but vork uses its value directly as
scene-linear radiance. emission_color is linear RGB.
Coat absorption follows the refracted path. coat_color tints beneath the coat, including emission; coat_darkening reduces
reflected base light. Emission alone does not make a surface unlit. Preview
emissive-lighting coverage: vork help profiles.
base_color is linear RGB; base_metalness=1
makes metal; specular_roughness controls highlight width. Inputs and defaults:
vork help field material.inputs. For one input, use vork help field std/openpbr.specular_roughness.
For terrain material inputs and bindings, use vork help std/soil, std/stone or std/ground.
Image inputs bind {"image": name}; std/openpbr uses TEXCOORD_0 (the UV attribute exposed by std builders and imported assets), red for scalar inputs
and RGB for colour. Add attribute and/or factor to multiply their linear values, e.g. {"image":"cloth","attribute":"COLOR_0","factor":[1,0.8,0.6]}.
With an image, channel selects the sampled image component. With only an attribute, it selects the attribute component.
For tiled colour textures and rotated normal maps, see vork help images.
For true displacement, subdivide the mesh or supply a dense grid. Bind a height
image and UV attribute (e.g. TEXCOORD_0) to an authored program with surface and displace stages.
Return an object-local offset from displace. std/openpbr has no displacement input.
For glass panes use transmission_weight: 1 and geometry_thin_walled: true.
Use transmission_color for glass tint and subsurface_color for scattering colour.
Use std/path when refraction or indirect lighting is important.
Final omits higher-bounce illumination from emissive meshes and light scattered through thin translucent shades.
Profile coverage, emissive lighting and transport selection: vork help profiles.
OpenPBR diffuse roughness uses Lambert diffuse. On a static closed mesh under
std/path, set positive transmission_weight and transmission_depth, then set
transmission_scatter to scatter light inside the solid. transmission_color sets
the extinction at that depth and transmission_scatter_anisotropy controls the
Henyey–Greenstein phase. A depth of zero tints the interface. Final and previs
report the Beer-only approximation for scattering.

<!-- all -->
MATERIAL REFERENCE
Material graphs use material.graph in place of material.program and material.inputs.
Put named operations in graph.nodes and an open_pbr_surface terminal in graph.surface.
Set an input to {"node":"name"} to wire a node's result into it, or use a literal of
the port's type. Colours are linear RGB. noise3d uses undeformed object-local
position by default, so its pattern stays on a moving or deforming mesh.
Representable constant and direct UV0 image graphs use the native OpenPBR table.

Put this material at materials.mottled, assign "materials":["mottled"] on a mesh,
and render with --profile std/path. The ramp turns the noise into a base colour.
Roughness stays constant.

```text
{
  "graph": {
    "nodes": {
      "grain": {"op":"noise3d","scale":12},
      "tint": {"op":"ramp","in":{"node":"grain"},
               "knots":[[0,[0.04,0.02,0.01]],[1,[0.55,0.24,0.06]]]}
    },
    "surface": {"op":"open_pbr_surface","base_color":{"node":"tint"},
                "specular_roughness":0.45}
  }
}
```

Solid glass requires closed mesh boundaries; model hollow vessels with a shell.
Assign material.priority for overlapping solids (vork help field material.priority).
The owner supplies IOR/absorption; lower-priority boundaries pass through. In std/path,
each submerged lower-priority crossing shares the internal 64-crossing per-path transparent
safety limit (alongside cutouts and thin transparent sheets), while straight/matched solid
crossings use min(secondary.bounces, secondary.transmission.bounces) (12 in std/path);
grazing rays along overlapping liquid/glass shells can exhaust the 64-crossing submerged
limit and emit transparent_crossing_limit. Touching faces cross directly between media;
thin sheets have no interior.
With transmission_depth=0, a closed solid shows the authored transmission_color;
each thin sheet applies the full tint.
For paper, leaves and curtains, use geometry_thin_walled=true, transmission_weight=0 and
subsurface_weight=1. Set subsurface_color to the paper colour and leave
specular_color white for a highlight the colour of the light. Under that highlight,
the sheet scatters paper-coloured light to both sides. With subsurface_scatter_anisotropy
at zero, half returns to the lit side and half passes through. Increase it for
stronger backlighting, or decrease it for more front-lit colour. Lower
subsurface_weight to mix in opaque base_color. Radius has no effect on a sheet.
On thick meshes, transmission_weight mixes glass with the subsurface substrate.
Thick subsurface transport freezes homogeneous coefficients at entry and uses an
index-matched diffuse boundary; zero mean-free-path channels retain local response.
geometry_normal and geometry_coat_normal accept tangent-space XYZ vectors or
linear RGB textures. An omitted coat normal stays unperturbed by the base normal map.
Normal-map frames follow glTF/MikkTSpace (vork help geometry).
Raster ambient/GI reserves the same dielectric diffuse response as direct/path
shading, including mixed metals and thin subsurface. Raster transport remains an
approximation; use std/path to assess indirect lighting.
Use constant, texture or named attribute bindings for geometry_opacity and
alpha_cutoff; camera and ray hits share evaluation, preserving custom surface
programs and animation. To use one RGBA image for base_color and opacity, set
geometry_opacity to {"image":"foliage","channel":"a"} and use the same image
for base_color. Computed instance bindings: vork help buffers --all.
Numeric inputs animate with material tracks. Weighted/additive program tracks
start from the authored input, or zero when omitted. Untracked inputs retain
program initializers. Custom shading: vork help programs --all.
