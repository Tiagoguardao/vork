LIGHTS
Area lights emit along local -Z; target rotates the whole emitter. Check the whole transformed
emitter against walls/glazing, not just its centre.
Rectangle and ellipse `spread` is the full emission angle in radians (default π). Narrowing it preserves total power and fades the beam to zero at the edge.
On a rectangle, set `"face_image":{"file":"softbox.png"}` or name a still image file declared in the scene.
The image filters emission in scene-linear RGB at the sampled face point, using its magnification
filter and edge wrapping. Set `"mag_filter":"nearest"` on the image for a hard texel boundary. In std/path, covering half a white image with black
halves the emitted power and darkens that half of its reflection. Previs and final refuse this field.
A filtered power channel outside the normal 32-bit float range warns and uses zero below the range or the largest finite value above it. The first pixel lies at local
(+X,+Y). For photon caustics, keep the scene close enough to the world origin that single-precision
world coordinates can distinguish the light’s texels. Use `image` alongside `face_image` for an angular IES profile.
For point and spot lights with a positive radius, omit `emitter_shape` to use the profile default.
Use `outward_sphere` to light only receivers outside the sphere, `two_sided_sphere` to light
the inside too, or `receiver_facing_disk` for a disk that faces each receiver.
On local lights, `falloff_smooth` defaults to 0. Set it to a positive squared scene distance
to soften the light up close. At sampled distance d, the multiplier is d²/(d² + falloff_smooth).
For example, `falloff_smooth: 1` halves the contribution at one scene unit.
Point and spot lights with a radius and suns with an angular diameter are hidden
from the camera by default. Set `visible_camera: true` to show the emitter.
A hidden sphere can still light fog or appear through refracting glass. A straight
camera path through a null interface uses the sphere's camera visibility.
Use `visible_glossy: false` to suppress glossy reflections of the light.
Transmission visibility on lights is reserved. Setting `radius: 0` removes the
sphere image through glass and gives the light sharp shadows.
Use one environment for sky/HDR; render.background is camera-only. Without an
environment the world is dim grey (0.05). std/environment_image takes an Image.
Sun angle is full diameter in radians; 0 gives sharp shadows.
Energy: W for local lights, W/m² for sun, multiplier for environment. OpenPBR
names emission_luminance in cd/m², but vork uses its value directly as scene-linear radiance;
emission_color is linear RGB. AgX exposure defaults
to 0 stops (multiplier 2^exposure); no auto-exposure. See vork help render --all.
Typical levels at exposure 0 in std/path, for a 4 m room with light walls:
  point bulb near the ceiling     energy 25-50 (W)
  1 m² ceiling panel              emission_luminance 5-10
  1 m TV as the only light        emission_luminance 3-10
  1.2 m window, uniform sky       environment energy 3-10
Daylight from vork std sky (a sun of about 120-150 W/m²) needs exposure about -2 to -3 stops.
Sky helpers, emitter visibility and shadow linking: vork help lights --all.
<!-- all -->
For a static sun in a scene without participating media, disabling both
`visible_diffuse` and `visible_glossy` also hides the disc.
Emissive meshes take the same switches as lights: `visible_diffuse: false` stops the mesh
lighting diffuse surfaces and `visible_glossy: false` removes it from glossy reflections.
AgX turns very bright saturated emitters toward white by design (a bright red lamp reads white). To keep the
colour, lower the emission or the exposure until the emitter sits below the shoulder.
A sun shines along its local -Z: unrotated, it shines horizontally toward -Z, not down. With target, it shines
from its translation toward the target; only that direction matters.
Path lighting reads the environment from a 2048x1024 lat-long bake (an environment image's own size if larger);
the camera sees the sky at full detail. The bake size is fixed.
<!-- help-reference -->
vork std environment preprocesses HDR into environment + sun; vork std sky
declares atmosphere + sun. Helper inputs: vork help std --all.
vork std environment fps is positive numeric or rational; SDK options are numeric.
<!-- /help-reference -->
Use a separate output directory/stem; EXRs cannot alias sources, even by symlink.
Invalid rates and aliases refuse before frame writes.

std/sky sun direction, pointing toward the sun, is [cos(el)*sin(rot),sin(el),-cos(el)*cos(rot)] in radians;
Rotation matches Blender: rot 0 = -Z, pi/2 = +X.
`illuminates` selects receivers and `shadowed_by` selects casters. Each list matches any listed tag. Omit a
list to select all eligible objects or use `[]` to select none. Objects inherit tags from their parents.
Objects with no effective tags match no explicit list.
Naming a medium's carrier in `illuminates` includes its medium: to light world fog, tag the environment light
that carries it and list that tag; a mesh-carried medium follows its mesh's tags.
`visible_shadow: false` on a fog mesh keeps its medium out of lights' shadow rays, as it does for a surface;
the camera and bounce light still see the fog.
Environment lights do not take `shadowed_by`: sky light also arrives along bounce rays that escape the scene,
and those rays cannot skip chosen blockers. To keep an object from shadowing the sky, set `visible_diffuse:
false` on it (diffuse bounce light then passes through it too).
Declaring an environment light: one light node with "shape": "environment" lights the scene from every
direction. color (linear RGB) times energy (a multiplier) gives a uniform sky; a material with
std/environment_image gives an image sky, tinted by color. medium carries world fog; light_link_tags and
illuminates link it. For an image sky, add "images":{"sky":{"file":"sky.exr"}} at the scene root and:
<!-- help-example environment -->
  {"type":"light","name":"sky","shape":"environment","energy":1,
   "material":{"program":"std/environment_image","inputs":{"image":{"image":"sky"}}}}
<!-- /help-example -->
A transmissive thin pane (`geometry_thin_walled: true`, smooth or rough) passes tinted direct light in std/final and std/path. Ordinary
solid glass blocks the straight connection in `std/path`. `std/final` approximates
colored transmission through both and accounts for absorption through solid glass. To bypass a housing for one
lamp, set its `shadowed_by` to a tag on the intended casters and keep the housing outside that tag, including
inherited membership.
In `std/path` (and custom `primary: "ray"` profiles), automatic progressive photon caustics handle focused refractive and reflective caustics with no profile switch:
- Casters (static, animated or simulated): solid (`geometry_thin_walled: false`) transmissive non-metal dielectrics with `specular_roughness <= 0.25` or positive `transmission_dispersion_scale` (excluding clear index-matched `specular_ior: 1` glass without dispersion) for refractive caustics, and polished pure conductors (`base_metalness: 1`, `fuzz_weight: 0`, `specular_roughness <= 0.15`) or smooth solid dielectrics (`specular_roughness <= 0.15`) for reflective caustics.
- Receivers: non-hair surfaces with a diffuse or fuzz lobe (pure glass and pure metal do not gather).
- Lights: suns with `angle <= 0.25` rad, point or spot lights with `radius: 0` or `radius / distance <= 0.25`, rectangle or ellipse lights with `spread <= 0.35` rad or `area / distance² <= 0.15`, and compact constant-emission meshes (`π r² / distance² <= 0.25`). Each light must cast shadows, keep `visible_diffuse` and `visible_glossy` enabled, omit `illuminates` and `shadowed_by`, and have no finite range cutoff. Receiver-facing disks use ordinary path transport. For eligible smoothed lights, photons apply distance falloff at the first scatter. Compact two-sided spheres remain eligible when the caster lies outside the sphere. Broad sources (environments, large close area lights, wide suns) use ordinary path tracing.
- Parallel panes under sunlight: sunlight also refracts analytically through the parallel faces of a smooth solid OpenPBR pane.
- Profile limits and clamping: photon caustics respect `secondary.bounces` and the per-lobe bounce limits (`diffuse`, `glossy`, `transmission`), refine progressively with higher sample budgets, and bypass `secondary.indirect_clamp`.
- Fallback: photon caustics are disabled — falling back to ordinary path tracing with a `photon_caustics_unavailable` warning in the render receipt and `meta.json` `warnings` — when the scene uses participating media/fog, light groups, holdouts or shadow catchers, implicit fields, custom propagation, custom lit receivers, custom/sensor/spectral cameras, or spectral transport beyond glass dispersion. When photon caustics do not apply (or for windows where fast direct light is wanted), set `geometry_thin_walled: true`, use a broader emitter, or use `std/final` for approximate transmission. The optional `mask_caustic` EXR channel marks pixels receiving caustic contributions.
Set `lightgroup` (matching `[A-Za-z_][A-Za-z0-9_]*`, not `ungrouped`) on a light node (including `shape: "environment"`) or an emitting material to attribute its light to `lightgroup:NAME` on `std/path` (omitted sources go to `lightgroup:ungrouped`). Stored groups are an exact partition of the rendered `noisy_image.rgb`, but scaling or tinting them matches a new render with changed group intensity or colour only for unclamped transport: bundled `std/path` clamps indirect contributions (`secondary.indirect_clamp: 10`) before storage, so post-render scaling diverges from re-rendering when indirect samples hit the clamp (derive a profile with `secondary.indirect_clamp: 0` for unclamped relighting; moving a light, changing its size, shape or `spread`, or changing geometry or materials always needs a new render).
