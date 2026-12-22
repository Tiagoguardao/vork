LIMITS
Run vork setup to check the adapter. Supported: Apple Silicon Metal (macOS 15+),
recent NVIDIA Vulkan (Windows/Linux) and Linux AMD Vulkan with ray queries and storage buffer arrays
(tested: Mesa RADV, RDNA3). On Linux, any hardware GPU with all required renderer
features is eligible, including Intel. If the preferred GPU lacks a requirement,
vork prefers discrete fallback GPUs, then integrated GPUs, and chooses the one
with the most device memory within each class. Use --gpu or VORK_GPU to override.
For opt-in CPU rendering, see vork help limits --all.
Install scripts for GitHub releases: install.sh for macOS/Linux and install.ps1
for Windows x64.
See README.md (Install).

For device and scene limits, canvas queries and profile approximations, use vork help limits --all.
For nested canvas fields, see vork help nodes.

<!-- all -->
Device-limit errors name the failing resource, limit and remedy.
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

Canvas nodes support transform, bounds and screen. Canvas text and paths support size and length.
Canvas frames with more than 335,544 ordered items use additional depth passes.

Volume carriers, world media and fog transport limits: vork help fog.
Use one environment light; combine contributions in one program or precomposite maps.

For indirect-light omissions and profile budgets see vork help profiles. For glass shadows and photon caustics see vork help lights --all.
std/path still has finite depth, adaptive sampling and denoising. It clamps each
indirect contribution to mean absolute RGB 10 after accounting for bundled view
exposure. Custom views and render images use unit gain. Direct contributions and automatic photon caustics are unclamped. The clamp matches Cycles’ brightness measure and preserves
hue, but bright indirect light can lose energy.
With `render.root`, path transport renders the whole scene and reports the
omitted subtree selection. A reachable 3D capture with `image.render.root`
still requires raster transport because expanding it can create a feedback loop. For a subtree render without
physical-aperture depth of field, disable depth of field (`use_dof:false`) and
use a raster profile such as `--profile std/final`. To render the selected
content with physical-aperture depth of field, put it in a separate scene and
render with `--profile std/path` without `root`. Computed attributes and their
time/seek updates do not have a separate CPU restriction.
Non-finite camera/light samples mark affected pixels magenta. Output metadata
records the count and up to 32 coordinates per rendered view per frame.
Final's rough glass shadows follow straight connections: roughness does not spread
transmitted shadows, light off-axis receivers, or test scattered-direction blockers.

On Apple Silicon, solid glass and heavy interiors can abort with code 4
("Impacting Interactivity"). Retry, use geometry_thin_walled:true for thin panes,
or try std/path or a supported NVIDIA/AMD GPU. Path is slower and can also fail; lower resolution is not a reliable fix.
Dense imported transmission is unqualified on Metal; test the full shot before
batching. Dense std/final transparency can lose the device even at low resolution.

A scene that draws meshes or imported models can bind a limited number of distinct
attribute names across all its materials. Apple Silicon Metal fits 17. On Vulkan the
device's vertex-input and inter-stage limits decide; the refusal states the device's
limit and how many names it fits. A Gaussian capture binds 1, 4, 9 or 16 names at SH
degree 0 to 3, so a degree-3 capture beside meshes leaves one more name on Metal. A
scene of Gaussian captures alone has no such ceiling. Bind fewer distinct names.

Large point scenes and working buffers can exceed a device's per-buffer binding
limit even when total free VRAM is sufficient. Follow the error's resolution/profile
advice or simplify scene buffers. Scene import support does not guarantee rendering
at any size.

vork setup warms common raster and straight-ray path pipelines. Path renders use the staged engine and
compile missing shader units on first use. On Vulkan, --all also prepares the medium first-output pipeline used for auxiliary camera outputs in fog. Later renders reuse cached units.
Plain setup exits successfully at its time limit, including during required GPU/tool checks. Errors from those checks still fail setup. Shader warmup failures,
including driver compiler crashes, exit 4 and report the adapter and driver.
Default hardware warmup can defer compilation and still exit successfully. Reruns keep completed cache entries. --skip-warmup still
checks GPU/tools and installs OpenVDB support in packaged builds. --all warms bundled programs/profiles and built-in descriptors with up to
90 minutes per shader warmup stage.

Hair displacement and lit stages are ignored with a warning. Curved propagation
needs path transport (raster uses straight rays); motion channels are zero with a warning,
while sampled shutter blur remains available. Path-only features: vork help profiles.

Unsupported geometry effects refuse with the node and an authoring alternative.
Approximate effects can warn and render.
Spatial legacy environments evaluate at the origin. Unsupported light masks warn
and are ignored. Environments sampling render images use the light colour. Check
WARNING: REQUESTED EFFECT DROPPED and the structured warnings in meta.json and
SDK results; see vork help outputs.

The `subsurface_walk_cap` warning reports how many subsurface walks reached
the 4096-segment limit with residual weight. Their remaining transport was
approximated or discarded. The render receipt includes the affected walk count,
total walk count, and affected fraction across the render.

## Opt-in CPU rendering

On Linux, install recent Mesa Vulkan drivers (`mesa-vulkan-drivers` on
Debian/Ubuntu; `mesa-vulkan-drivers` or `vulkan-swrast` elsewhere), then run
`vork setup --gpu cpu` (or `VORK_GPU=cpu vork setup`) and `VORK_GPU=cpu vork render scene.json --out frame.png`.
CPU Vulkan needs ray queries and storage buffer arrays. It is slow and opt-in.
Setup warms the default starter with up to 90 minutes per warmup stage. First compile can
take minutes. The driver pipeline cache is disabled to avoid a lavapipe compiler crash; portable shaders and Mesa
disk caching can help later runs.
Lavapipe before Mesa 26.2 can crash when a shader reads a buffer in a branch no thread takes;
vork's shaders avoid that pattern.

macOS requires Apple Silicon; CPU mode is unavailable through Metal. Windows
requires a Vulkan loader and a recent Mesa lavapipe driver with its ICD manifest;
CPU rendering there has not been qualified.
