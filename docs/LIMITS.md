# Release limits

This release renders headless stills, video and control passes from scene data.
These limits describe user-visible failures and approximations. Except where
separately attributed, capability and failure checks below were verified at
`0b983bcfd` (2026-11-05); lighting
measurements name their earlier revisions because they were not rerun at that tip.

## Fixed scene and output limits

<!-- generated-limits:start -->
Setup allows 300 seconds per required stage and for default GPU shader warmup. Exhaustive and CPU setup allow up to 90 minutes per shader warmup stage.
Scene JSON allows up to 2127 nested arrays and objects, supporting node hierarchies 1000 levels deep.
`--set samples=N` accepts 1 to 4096 camera samples.
Audio windows allow up to 3600 seconds. Spectrum queries accept power-of-two windows of 4 to 65536 samples.
One simulated buffer query batch can read up to 262144 scalar values.
Animated glTF export allows up to 100001 source frames and 1000000 node samples. GLB files can hold up to 4294967295 bytes.
Footage sequence padding allows up to 20 digits. Stream-copy MP4 allows up to 1000000 frames per second.
Object IDs range from 1 to 65535. Numeric font weights range from 1 to 1000.
Rec.2100 output peak luminance allows up to 10000 cd/m².
Point sphere expansion is checked against 4294967295 triangle instances before tessellation.
<!-- generated-limits:end -->

## GPUs

Supported targets are Apple Silicon with Metal, recent NVIDIA GPUs with Vulkan,
and AMD GPUs on Linux with Mesa RADV. Ray queries and storage buffer arrays are
required. AMD support was contributor-tested on an RX 7900 XTX with Mesa RADV
26.0.8; GPU denoising additionally needs ROCm (tested with ROCm 7). macOS renders
with Metal only: `WGPU_BACKEND=vulkan` is refused there.
Intel GPUs and adapters without the required features are unsupported release
targets. An unsupported adapter fails with an error rather than a lower quality
fallback. Run `vork setup` to check the adapter; see [installation](../README.md#install).

Mac packages need macOS 15.0 or newer: every packaged binary and library, the
bundled Slang compiler included, is built for that deployment target and checked
against it when the package is made. See [Mac installation](../README.md#mac-and-linux).

## Items in one canvas frame

Each canvas pass orders up to 335,544 slots in its 24-bit depth attachment. The renderer starts a new
pass at the next slot, preserving accumulated colour and clearing depth. A path, text or image usually takes
one slot. Blend intermediates and other expanded nodes can occupy several.

## Scene nesting

Each level of node children uses two JSON containers, the node object and its `children` array.
Commands enforce the container limit while reading the document. An inline scene in a session
request uses one additional container.

Depth is not free. A canvas's first frame costs more the deeper its nodes sit: one path under 1,000 nested
groups took 1.4 s to plan where the same path under 500 took 0.3 s (CPU, at `7b18b7965`), and 100,000 paths
under 60 groups took about three times as long to plan as the same paths flat. Commands need a 256 MiB stack
reservation. Each command runs on an independently allocated stack before reading input and through scene
teardown. Linux and macOS allocate that stack on the calling OS thread; other platforms use a scene thread.
Commands do not use the process's initial stack for scene walks or change inherited stack limits. A program
that links the renderer and reads scenes on a thread of its own starts that thread with
`vork_scene::scene_thread()`.

What was drawn at depth and compared with the same content unnested (at `5c909b217`, NVIDIA L4, exact match
required): fills, strokes, text, group opacity, `blur()` and `drop-shadow()` on a group at the top and in the
middle of the chain, `clip-path` and `mask` on the top group and on the leaf, gradients, image paints, content
partly and wholly off the canvas, a nested canvas, a 3D world, transforms on every group, and animated
translation over retained frames, each under up to 1,000 groups; and 3D mesh chains up to 1,061 groups deep.
460 of the 484 cases matched. The 24 that did not were one defect: opacity, `blur()` and `drop-shadow()` on a
group were wrong once more than 256 groups lay between that group and its content (the blur or shadow was
missing; opacity was off by one code value), because one ancestor walk in the 2D engine stopped at 256 levels.
That walk has had no fixed depth since the commit after that measurement. Every case at 256 groups or fewer
matched, which covers everything a scene could nest before.
Not drawn at depth: a filter, clip or mask on every level of a deep chain, and structural edits (visibility,
clip changes) between frames of a deep retained canvas.

## Fog, smoke and volumes

Participating media are absent from this release's API. The removed `std/fog` and
`blender/principled_volume` material programs fail with unknown-program errors,
including unused material definitions. The `blender.volume` module provides
numeric coefficient helpers; importing it does not enable medium rendering.
See `vork help fog` for the finite path-fog qualification boundary. Remove those definitions and
medium-only nodes/bindings; see `vork help upgrade`. Used medium bindings and
volume topology fail with a named alternative: bake an image plate and composite
it, or render the medium externally. Surface subsurface scattering is supported.
The transport implementation and its tests remain in the repository.

## Interior lighting

`std/final`, the default, is an approximation. It can lose indirect light,
including light reflected through glossy surfaces. More camera samples do not
restore omitted transport. In measured interiors it is darker than unclamped
path transport (NVIDIA L4/Vulkan measurements):

- Kitchen: **15.2% lower whole-image scene-linear luminance**, with a 0.13
  percentage-point pointwise 95% interval, at `94ea23ca5`. This comparison used
  raw 128-pixel-wide renders, three seeds and a 4096-sample, nonadaptive,
  unclamped path reference checked at bounce depths 24 and 64.
- Office-like interior: a controlled version without sun measured **15.6% lower**
  luminance (0.45877 versus 0.54329) at `c40a7c027`, against fixed-budget
  unclamped path with diffuse depth eight. The full office comparison at
  `c09c9986a` had a mean deficit of **19.0%**, but its reference noise was too
  large to establish that percentage as a reliable error bound.

Use `--profile std/path` when indirect lighting matters, and inspect the result.
The shipped path profile also uses finite bounce budgets, indirect radiance
clamping, adaptive sampling and denoising; it is not an unclamped physical oracle.
Profile agreement alone does not establish accuracy. See
[profile guidance](help/profiles.md).

## Glass and caustics

Use `--profile std/path` for caustics and angular transmission. The raster
transport in `std/final` does not trace refracted caustics. Its rough glass shadow
connections attenuate light along a straight line: roughness does **not** spread
the transmitted shadow with distance, illuminate off-axis receivers, or test
blockers along scattered directions. More samples reduce noise, not this bias.
See [materials](help/materials.md).

## Solid glass on Mac

On Apple Silicon, `std/final` now spreads solid glass (`transmission_weight`
above 0, not thin-walled, not metallic) across several GPU dispatches. Glass aborts that
were intermittent at any resolution stopped in testing: measured on an M2 Ultra at
`a845df3ae`, small and window glass scenes failed 0 of 40 runs, against 5 of 40 for the
same scenes without it, on a quiet machine. Those failure rates rose under load, to 45%
of runs in one small scene. An earlier build measured 1 of 68 with fewer dispatches at
draft. This costs about 15% to 20% more shading time on glass scenes, and images are
unchanged to within 1/255.

This is a reduction, not a guarantee. Heavy interiors can still abort in ambient occlusion:
a kitchen with many lights at 1080p failed 1 of 4 at `a845df3ae` and 5 of 10 under load
on "diffuse query reconstruction", and a copy with its glass removed failed 1 of 8. Long or deeply nested
glass has also not been ruled out. A failure exits with code 4 and "Impacting
Interactivity"; the machine stays usable. Lower resolution does not reliably help.

A retry often succeeds. For panes and other thin glass, `geometry_thin_walled: true` has no
refraction offset and traces less. `--profile std/path` also renders solid glass, and is
slower.

## Mac glass qualification

The full release sweep covers NVIDIA Vulkan, not Metal. On an M2 Ultra at `a845df3ae`, the
ordinary sweep, small and window glass scenes, 4K glass, animated glass and imported glTF
glass rendered, with the limits above. Dense imported transmitting geometry has not been
qualified on Metal. Test your glass shot on the target Mac before a batch. If it aborts
repeatedly or hangs, try thin-walled panes, then `std/path` or a supported NVIDIA GPU;
`std/path` is not a verified universal workaround: one 1080p kitchen did not finish within
five minutes on the M2 Ultra.

## Large point scenes and buffer limits

Point scenes can exhaust GPU memory. At `0b983bcfd`, a million-star scene failed
with exit code 4 and device loss while allocating a **1,620,000,000-byte** static
attribute buffer; smaller point fixtures rendered. There is no universal safe
point count: geometry expansion and attributes affect memory use. Reduce point
count and attribute data; lowering image resolution alone does not shrink static
scene attributes.

Individual buffers must fit both the device's maximum buffer size and maximum
storage binding size, as well as available memory. Errors can name the buffer,
required bytes and device limits. For image/sample working-buffer errors, follow
the reported resolution or profile advice; for scene buffers, simplify the scene.
Free VRAM alone does not remove a per-buffer binding limit.

## Named material attributes

In raster profiles (`std/final`, `std/previs`), a scene that draws meshes or
imported models binds named attributes as vertex inputs and inter-stage
varyings, whether or not each material is used. Up to eight need 20 vertex-input
locations and nothing more. Past eight, each name takes one vertex-input
location (20 plus the names past eight must fit the device's
`max_vertex_attributes`) and one inter-stage location (14 plus the names must
fit `max_inter_stage_shader_variables`). On Apple Silicon Metal both limits are
31, so the raster ceiling is **17 names**; 19 names were refused on an M2 Ultra
at `c8cf2b626` with the inter-stage limit. On Vulkan the device's own two limits
decide. The refusal names the limit that failed and how many names the device
fits.

In `std/path`, path transport reads named attributes from storage buffers rather
than raster vertex inputs or inter-stage varyings, so scenes with more than 17
named attributes (up to **255** distinct names per scene) render on both Vulkan
and Metal.

A Gaussian capture binds 1, 4, 9 or 16 names at SH degree 0, 1, 2 or 3. A scene of
Gaussian captures alone has no raster ceiling. A degree-3 capture beside meshes
leaves one more name in raster profiles on Metal. Bind fewer distinct names if
you need raster profiles.

## Large imported scenes and dense transparency

Import support does not guarantee that a large scene finishes. At `0b983bcfd`,
a kitchen with about **3.19 million triangles and 2,016 nodes** lost the device
in `std/final` at 640×602. Dense transmitting triangles caused long serial
transparency work; removing lights did not prevent failure. Even small image
sizes can accumulate many transparent surfaces at one pixel, so triangle count
or resolution alone is not a safety threshold.

Raster material classification and transparent composition repeatedly scan the
per-pixel surface lists, including nested scans. A single invocation can run for
seconds. Built-in OpenPBR materials reproduce the failure without fog or custom
programs. Distributing classification and transparency ordering across invocations
is required to retain every surface and sample within a bounded execution window;
fragment caps, quality reductions and smaller tiles do not fix that serial work.
This case has not been qualified on Metal, whose shorter execution window also
requires small per-invocation workloads.

**Use `--profile std/path`: the same kitchen rendered with all geometry,
materials, lights and resolution retained.** This is distinct from the indirect
lighting kitchen measurement above. It is not a guarantee for every imported
scene or GPU.

## Setup and first use

`vork setup` prepares the starter scene at the default profile. Path renders
compile missing scene pipelines on demand. On an NVIDIA L4, a first path render
takes about 8 s when vork ships that scene's shaders and about 40 s when it has to
compile them. Repeats take 1 to 3 s.
With a warm engine, supported scenes draw with it while any needed scene kernel compiles in a detached
background process; delivery and exit do not wait for it. Scenes the engine cannot draw
(authored programs or a participating medium, say) use their own scene kernel.
Use `vork setup --all` to prepare the
full bundled program/profile and built-in descriptor catalog. Other configurations,
authored programs and uncovered layouts compile on first use and reuse the cache
afterward. Setup does not guarantee instant first renders. Allow for first-use compilation when planning
batch jobs; those times are not steady-state rendering speeds.

## Hair with displacement

Displacement and lit stages on `Hair` are ignored with a warning. Strand positions
remain those authored in curve geometry.

## Curved propagation

Authored curved propagation needs path transport for the main view and render-image
captures; raster profiles refuse it at install, naming the program. Motion channels deliver zero motion
with a warning; sampled shutter blur remains available.

## Unsupported combinations

Named opacity/alpha-cutoff attributes on ray-visible OpenPBR materials use the
program default with a warning. Custom surfaces requiring these unsupported
resources use default OpenPBR. Computed geometry combined with skinning or transparent
surfaces uses the authored geometry snapshot; displacement on computed/implicit
geometry and normal-dependent point displacement is ignored. Computed instance
material attributes retain their authored values. Each case reports what it ignores.
Legacy spatial environments evaluate their directional radiance at the origin.
Additional environment lights and unsupported light shadow/transmission masks
are ignored with warnings. Environment programs sampling render images fall back
to the light colour.


CPU rendering is an explicit opt-in with `--gpu cpu` / `VORK_GPU=cpu`; see [CPU setup](BUILD.md#opt-in-cpu-rendering).
