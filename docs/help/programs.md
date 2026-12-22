PROGRAMS
For a canvas path or text fill or stroke, implement float4 paint(PaintContext c, Inputs i). See vork help paint.
Geometry builders (box, sphere, grid, cylinder, cone, torus, capsule, revolve,
sweep): vork help std --all. For surfaces, start with std programs, including
std/openpbr for data bindings. Use material graphs for procedural OpenPBR surfaces
in std/path (vork help materials). Use custom Slang for stages or surface behavior
that these options cannot express, including custom procedural surfaces in raster profiles.
For custom Slang stages, bindings and ABI use vork help programs --all.
All authored Slang stages get float PI (π) and TAU (2π) from `import vork;`.
A program may declare its own PI; it takes precedence.
A non-finite authored normal or tangent (base or coat) uses the unperturbed one. The
warning and render metadata identify the material, program and scene object.
For procedural noise, hash integer cell coordinates with an integer hash. Small
rounding differences in sine-based hashes can change the pattern.
Medium coefficients and admission: vork help fog.
<!-- all -->
PROGRAM REFERENCE
Imported Blender node semantics: vork help blender --all.
Use `import vork;` and one `struct Inputs {...}` with initializers as defaults.
Put values you intend to edit in Inputs. For example, declare `float phase = 0.;`,
read `inputs.phase` in the program, and set `"inputs": {"phase": 0.037}` on the
material. Materials with different phases can all name the same program.
Surface meshes need surface (lit/displace supplement it); medium-only carriers
need medium (vork help fog).
  Closure|Blend|Hair surface(ShadingContext, Inputs)
    OpenPBR emission, including unlit, is shared by hits and light samples and added to the shaded lit result.
    Light samples use zero differentials; hits retain their shading footprint.
  float3 displace(DisplacementContext, Inputs)       object-local offset after deformation/subdivision; fixed topology
    Use displacement on ordinary meshes with consistent assignments and attributes at shared vertices.
    Hair uses curve geometry and a surface stage only.
  void aov(ShadingContext, Inputs, inout AovOutputs) write_aov(output, inputs.a, value)
  Closure lit(ShadingContext, Inputs, Lighting)      shader-to-RGB: return unlit(rgb)
    Lighting.direct is the surface's reflected and transmitted RGB from scene
    lights, with material response and shadow visibility applied. It is zero
    when no scene light contributes. Environment and studio lighting are excluded.
    Lighting.color includes direct plus the environment, studio and indirect
    lighting evaluated for the surface before lit runs. It excludes the surface’s
    own emission and later image passes. It is zero with no lighting response,
    for example when surface returns unlit() under material shading.
    Both RGB terms are scene-linear outgoing radiance in renderer units. For a white
    Lambert surface, a head-on, unshadowed sun at pi W/m² gives direct about 1.
    Lighting.direct_direction is a world-space unit vector from the shading
    point toward the strongest linked scene sun, point, spot or area light.
    Unoccluded incident luminance ranks the lights using distance, falloff and
    spot cone. Ties follow scene light order. Suns use their central direction,
    and local lights use the emitter center. Environment, studio lights and
    emissive meshes supply no direction. The vector is zero if no eligible
    light supplies one. Use dot(ctx.NORMAL, light.direct_direction) for form
    bands and Lighting.direct for the combined shadowed light.
  MediumCoefficients medium(MediumContext, Inputs)  physical point coefficients; vork help fog
  float3 environment(EnvironmentContext, Inputs)    radiance
  float4 composite(CompositeContext, Inputs)         vork help compositor
  CameraRay camera(CameraContext, Inputs)           camera.material; vork help light-paths
  float3 sensor(SensorContext, Inputs)               per arriving contribution
  ViewResult view(ViewContext, Inputs)               view_from_xyz(XYZ D65 cd/m²) or view_from_codes(codes, ctx.display)
  void compute(ComputeContext, Inputs)               buffers: <binding>_load/_store/_count; dense grids also <binding>_dims (uint3)
Initialized read-only global tables (including static const arrays) are allowed.
Bind material.inputs.NAME = {"buffer":"..."} for NAME_load(i) and NAME_count in surface, lit and compute. Compute can also write its writable buffers.
Global resources and mutable globals are refused; use material inputs.
Compiler names beginning vork_ or __ and ## token pasting are unavailable to authored
programs. The VORK_ prefix is reserved except for VORK_ABI and compute writable-binding flags
VORK_BOUND_<name>. Supplied helper modules vork_sampling and vork_openpbr_constants remain importable.
Inputs bind numbers, bools and enum tokens directly; Image {"image"}, Aov {"aov"},
FloatGrid/VectorGrid {"grid"}, Attribute<float..float4> {"attribute"}.
[InputRange(min, max, min_closed, max_closed)] on numeric Inputs fields validates
bindings componentwise; booleans select inclusive endpoints. It does not clamp values.
Closure.geometry_normal is a world-space normal.
Closure c = {}; is OpenPBR defaults (fields are OpenPBR input names). blend(a,b,w) weights a by
1-w and b by w; add(a,b) keeps both; mix_closure(a,b,w) interpolates parameters (one lobe).
read_attribute(inputs.a, ctx) returns AttributeSample<T> (.value/.dx/.dy) for
ShadingContext and T directly for DisplacementContext; names and types must match
every bound geometry or instance column.
ShadingContext: time (s), instance_index (authored row), primitive_id, front_facing,
tangent_sign; wavelength (nm; 0 in RGB) is available in surface.
ShadingContext.rest_position is the shaded point in object-local space before deformation (skinning,
morph targets, computed geometry), so patterns driven by it stay on a bending or animated mesh; on an
undeformed mesh it equals the object-local position. rest_position_dx and rest_position_dy are its derivatives.
ShadingContext.POSITION is world-space metres; NORMAL, true_normal and TANGENT are world-space vectors, and incoming is the unit direction toward the preceding ray vertex. world_to_object converts a world position to
the shaded object's local coordinates.
world_normal_to_object normalizes after transforming to object space.
Use world_vector_to_object for world-space offsets and differentials. It includes instance scale and preserves the transformed length.
Use object_direction_to_world for local vectors and object_normal_to_world for local surface normals; both return unit world directions.
DisplacementContext has only undisplaced object-local POSITION, NORMAL and time (s).
Per-instance displacement values use bound Attribute<T> inputs.
For topology:"points", displace evaluates once per undisplaced object-local point centre and translates the whole sphere without changing its width; NORMAL and generated surface UV/tangent inputs are unavailable.

GEOMETRIC QUERIES (surface and compute)
TraceHit trace(float3 origin, float3 direction, float min_distance,
               float max_distance, uint mask=255u, uint object=0xffffffffu)
Closest geometric triangle boundary in world space; direction is normalized.
Finite distances require 0 <= min_distance <= max_distance. Invalid inputs miss.
Use ctx.POSITION and an explicit minimum distance to avoid self-intersection.
The query ignores opacity and materials, including normal maps and backface culling.
Hit fields: hit, distance, position, geometric_normal, shading_normal, object_id,
instance_index, primitive_id, barycentrics (three weights), uv (TEXCOORD_0), front_facing.
Object selection is exact public identity; mask selects the low eight AS visibility bits.
Miss: distance=-1, identities=0xffffffffu, other fields zero.
The exposure profile counts every reached call, including calls with unused results.
Raster installs ray resources on demand. Use finite loop bounds. For compute queries
select an immutable triangle collider by pass_index (object). Animated, computed
and self-dependent targets refuse. Ticks and replay use the installed snapshot.
Implicit queries are unqualified. Real-time queries require a qualified profile
and frame budget.

SIMULATION
Use scene.simulation with t0, positive dt, seed, state buffer names, and ordered init/steps
program names. Each named program uses schedule:"simulation" and ordinary bindings/dispatch.
S0 is initialized at t0; before t0 hold S0. Render subframes hold the preceding fixed tick
for ordinary compute outputs. Rigid shutter samples interpolate the centre of mass and
rotation over a single certified advance. Ticks with multiple advances, uncertified
penetration or a failed solve hold the preceding pose until the tick commits.
Tick inputs sample the left endpoint using ordinary numeric animation tracks. Passes have
GPU barriers; use separate generations for neighbour reads/writes. u32 bindings expose
_atomic_add/sub/min/max/and/or/xor/exchange(index,value) and
_atomic_compare_exchange(index,expected,desired). f32 bindings expose
_atomic_add(index,value). All return the previous value. Out-of-bounds does nothing
and returns zero (UINT_MAX for u32 min).
Seeking replays from initialization or a compatible bounded shared-cache checkpoint.
Floating atomic accumulation replays within float noise on the same backend.
Integer commutative reductions replay exactly with stable operands. Exchange/CAS
and returned prior values depend on invocation order. Keep other accesses race-free.
Computed placement rules: vork help buffers --all.
Bundled solvers (vork sim rigid) record their options in simulation.solvers. Their expanded
resources and passes are read-only: loading rebuilds them from the record and refuses any edit,
track on them or outside writer with "regenerate the solver". Re-run the builder with new options
under the same name to change one. Every other pass, including simulation steps before or after
the solver's own, binds its buffers read-only (loads, no stores). Force material inputs remain
editable, and buffers bound there are read-only. See vork help sim/rigid for the builder input list.

For an iterative solve, repeat a range of steps, for example
<!-- help-example iterative-steps -->
{"start":0,"end":2,"iterations":64,"until":{"buffer":"finished","equals":1}}.
<!-- /help-example -->
This runs steps 0 and 1 per sweep. Write the one-word u32 state buffer in the loop.
Once it matches, further sweeps must leave state unchanged because replay may run one extra.


GEOMETRY PROGRAM INPUTS
Geometry programs automatically receive read-only predecessor attributes. Reads cannot publish writes; there are no stores or atomics on these inputs. Built-in channels
use geometry_POSITION_load(index), geometry_NORMAL_load(index), and the other
present glTF semantics. All authored channels also have typed
geometry_attribute_N_load(index), numbered in attribute-name order, starting at zero;
this includes custom names that are not Slang identifiers. Each accessor has a _count.
geometry_vertex_capacity is the installed capacity; geometry_vertex_count()
returns predecessor membership. Authored point widths and IDs use
geometry_width_load(index) and geometry_id_load(index).
Native triangle morphs and skinning evaluate before these reads: simulation
initialization samples t0, and each tick samples its left endpoint, including replay.
Each object's input preserves authored vertex rows, including unreferenced rows.

Geometry inputs bind {geometry: mesh-node-name}. For an input named body, geometry_POSITION_load(inputs.body,i)
and geometry_NORMAL_load(inputs.body,i) read its local vertices;
geometry_to_world(inputs.body,p) applies its sampled placement.
geometry_vertex_count(inputs.body), geometry_triangle_count(inputs.body), and
geometry_triangle_load(inputs.body,triangle) expose fixed triangle connectivity.
geometry_source_vertex_load(inputs.body,i) retains authored vertex identity;
geometry_object_id(inputs.body) retains the installed object identity.
Colliders may move, morph, skin or displace: inputs sample at initialization and
each canonical tick, including replay. Disk checkpoints follow the colliders'
nodes, parents, tracks and rows, so camera, light and material edits reuse them;
a displaced or rigged collider, one a clip moves, or one under an unnamed or
repeated-name parent keeps checkpoints on the GPU and a new process replays from
t0; name the parents to keep them on disk. References are read-only and cannot form
cycles. Use one separately named native triangle object per collider instance;
imported, subdivided and compute-produced collider streams report their supported
proxy alternative. Static trace() queries retain their separate snapshot contract.

Binding counts and grid dimensions are runtime values and cannot be used as constant expressions.
Every compute binding also has previous_<binding>_load(index) and _count, with its
ordinary element type. These read the state before the whole scheduled tick, including
when several ordered simulation steps write that binding. Initialization reads the initial
buffer bytes; the first simulation step reads initialized S0. Frame schedules use nominal frame time. These accessors are read-only and use the
existing binding; they add no checkpoint state.

EnvironmentContext: normalized direction, time (seconds), camera (camera escape versus lighting).
Environment programs depend on direction and may sample file images. Camera rays
evaluate the program at every sample; lighting reads a baked lat-long copy.
Displacement may sample static file images. For points use POSITION, time and bound
attributes. Fixed computed triangles support displacement, including historical
vertex attributes; computed points and implicit fields need producer offsets or
pre-baked triangle geometry.

`scene.propagation={program,bounds}` selects `PropagationStep propagation(PropagationContext,Inputs)`; bounds are world-space `[min,max]` metres.
Context: `position` (metres), unit `direction`, `time` (seconds), `previous_distance` (metres; zero at launch). Step: `direction` (normalized), positive `distance` (metres), `absorbed=false`, `radiance=float3(1)` (multiplied at segment start).
Use std/path for authored propagation; use sampled shutter blur rather than motion channels.
Segments use ordinary ray transport; leaving bounds continues straight and samples the sky along the exit direction.

Programs own image channel selection, factors and UV transforms.
`std.texture` provides footprint filtering and tangent-frame normal mapping; `ShadingContext.sample_spread` retains sample-centre covariance, while UV derivatives remain geometric.
