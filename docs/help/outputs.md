OUTPUTS
For a first motion-graphics clip, see vork help 2d.
Use --out shot.png for a still, a directory for PNG frames, or --out 'frames/%06d.exr' for EXR frames.
Use .mp4 for opaque video or .mov to keep alpha. Repeat --out for multiple destinations.
--channels selects data such as depth, normals and motion for every destination.
For channel decoding, output formats, display settings and sidecar paths, use vork help outputs --all.
<!-- all -->
OUTPUT ENCODINGS
.png RGBA still (keeps alpha; use render.background "transparent"); t=0 unless --at; other channels beside it as NAME.<channel>.png
<!-- generated-frame-field:start -->
PNG filename frame patterns (two or more # characters or printf-style %d/%04d) are usage errors; use a directory or %06d.exr for frames. Parent directories and other filename characters are literal.
directory (no extension or trailing /): NNNNNN.png frames plus channel PNGs
PATH/%06d.exr: one multilayer OpenEXR per frame, scene-linear premultiplied, before exposure (a 2D canvas: its picture after its view, below)
.mp4 H.264 (requires opaque final alpha on every composited frame); .mov ProRes 4444 RGBA (keeps final alpha)
--at SECONDS: one still to .png, a directory or EXR. For a 3D world, a movie
destination in the same call receives the whole clip. For a 2D canvas, render
the movie separately. EXR stills require %06d in the filename.
--frame-start/--frame-end N: inclusive absolute indices (default whole clip); incompatible with --at.
Sidecars: OUT/meta.json for directories; OUT.meta.json for files (fps, per-frame camera and depth unit, object_ids pass_index -> node,
exposure, warnings [{code,requested,dropped}] for omitted/substituted effects); camera.json in directories or OUT.camera.json for files when camera is a channel (videos always; vork help camera-json).
EXR sidecar names remove %06d and trailing ._- from its filename prefix, keeping
the extension. A filename of %06d.exr uses directory sidecars in its parent.
The same naming rule applies to camera.json and timings.json.
A --frame-start/--frame-end range of a directory or EXR sequence (a chunk) puts FIRST-LAST
where the frame number goes: OUT/000100-000149.meta.json, shot_000100-000149.exr.meta.json.
<!-- generated-frame-field:end -->
PNG channels: depth and object_index grayscale16 (depth metres per unit in meta.json
frames[].depth_unit_m); view_normal RGB8 = (v+1)/2; motion RGB16, RG = 0.5+0.5*offset in image
extents, clamped to ±1; shadow_catcher RGB16 linear, clamped 0..1; aov linear 16-bit, clamped 0..1.
EXR channels: R,G,B,A; noisy_image.R/G/B/A (raw combined before denoising or compositor); Z (metres, background 1e10); view_normal.X/Y/Z; object_index.X;
shadow_catcher.R/G/B (unclamped multiplicative light ratio); motion.X/Y (pixels, +Y down, current minus previous); aov <name>.X or <name>.R/G/B; lightgroup_<name>.R/G/B (std/path only, raw source group); crypto_object / crypto_material / crypto_asset as CryptoObject00..NN.R/G/B/A, CryptoMaterial00..NN.R/G/B/A, CryptoAsset00..NN.R/G/B/A (std/path only, Cryptomatte 1.2.0 float32); path lighting layers diffuse/diffuse_direct/diffuse_indirect/glossy/glossy_direct/glossy_indirect/transmission/transmission_direct/transmission_indirect/volume/volume_direct/volume_indirect/emission/environment (.R/G/B, std/path only, scene-linear summed layers, diffuse+glossy+transmission+volume+emission+environment=noisy_image.rgb on opaque film, or without environment on transparent film); variance.R/G/B (std/path only, online Welford variance of the sample mean M2/(N*(N-1))); denoising_albedo.R/G/B, denoising_normal.X/Y/Z, roughness.X, specular_hit_distance.X, bounce_albedo.R/G/B, bounce_normal.X/Y/Z, bounce_count.X, mask_caustic.X, mask_volume.X, mask_hair.X (std/path only, float32).
Surface splits include a matching diffuse_color, glossy_color or transmission_color layer.
For a raw rebuild in Nuke or Blender, work in scene-linear RGB before grading.
For diffuse, glossy and transmission, multiply each (direct + indirect) by its color once.
Add the three products, volume_direct, volume_indirect and emission. Add environment
only on opaque film. Copy alpha once from noisy_image. Lighting splits include noisy_image
automatically. Summed layers already include color and light groups partition the same light.
Adding either to the rebuild counts energy twice.
With denoising on, compare the rebuild to noisy_image. Only root color is denoised.
For external denoising request noisy_image,denoising_normal,denoising_albedo on std/path.
For a transparent CG plate use cg.rgb + plate.rgb * shadow_catcher.rgb * (1 - cg.a).
Holdouts cut alpha on transparent film. Render catcher or holdout shots separately
from lighting splits and light groups.
For std/final and std/previs use color, noisy_image, depth, view_normal, object_index,
material_index, motion and declared shader AOVs. All three profiles write material_index.X
to lossless EXR. It identifies the visible material slot at the object_index sample.
See material_ids in meta.json for the material addresses. Use std/path for lighting splits, light groups,
Cryptomatte, denoising guides and the following surface controls.
For std/path EXR request normal (Normal.X/Y/Z in world space), position (Position.X/Y/Z),
uv (UV.U/V/A), vector (Vector.X/Y/Z/W), ao (AO.R/G/B) or sample_count (.X).
sample_count.X gives the fraction of the sample budget traced at each pixel.
Request mist (Mist.Z) for a filtered distance mask. render.mist defaults to
{"start":5,"depth":25,"falloff":"quadratic"} in metres. Other falloffs are linear and inverse_quadratic.
Vector uses pixels with Y up. XY is previous minus current and ZW is current minus next.
Shutter blur produces zero Vector. Keep motion for two-component displacement with Y down.
Light groups: assign `lightgroup` on lights (including environment) or emitting materials, and request `lightgroup:NAME` plus `lightgroup:ungrouped` to lossless EXR on `std/path` (auto-includes `noisy_image`; only `color` is denoised). Stored groups are an exact partition of the rendered noisy image (`sum(groups) = noisy_image.rgb`, up to float rounding). Scaling or tinting stored groups matches a new render with changed group intensity or colour only for unclamped transport: bundled `std/path` clamps indirect contributions (`secondary.indirect_clamp: 10`) before storage, so post-render scaling diverges from re-rendering when indirect samples hit the clamp (for example, halving a stored group that reached the limit gives half the limit, whereas halving a neutral source at twice the limit before rendering still reaches the limit; derive a profile with `secondary.indirect_clamp: 0` for unclamped relighting, see `vork help profiles --all`). Moving a light, changing its size, shape or `spread`, or changing geometry or materials always needs a new render. `meta.json` lists each group's members and render-time emission under `light_groups` (when emission varies across a sequence, top-level varying members report `"emission": "animated"` and each frame carries its evaluated values in `frames[].light_groups`).
Cryptomatte: request `crypto_object`, `crypto_material` and/or `crypto_asset` to lossless EXR on `std/path` (`render.cryptomatte_levels` even integer 2..16, default 6 = 3 RGBA layers per type). Embeds Cryptomatte 1.2.0 `cryptomatte/<key>/{name,hash,conversion,manifest}` EXR attributes (`MurmurHash3_32`, `uint32_to_float32`) and preserves exact float32 ID bit patterns. Object names are canonical JSON-Pointer-escaped node paths; material names are canonical named material addresses (or node path + slot for inline materials); asset names are the highest parent node beneath the world root. Holdouts contribute background ID 0; opaque glass identifies the glass; transparent cutouts expose behind; v1 measures geometric surface visibility independently of medium scattering (fog does not become a surface ID or attenuate surface mattes). Rank truncation is reported in `meta.json` `frames[].cryptomatte` and warned; raise `render.cryptomatte_levels` if needed.
Depth, view_normal, object_index and material_index sample the pixel centre with calibrated cameras
and one filtered camera ray otherwise, at nominal frame time. Depth is measured
in metres along the view axis for calibrated cameras and along the generated ray otherwise.
--exr-codec none|rle|zips|zip|piz|pxr24|b44|b44a|dwaa|dwab (default zip; pxr24/dwa are lossy).
Timings: OUT/timings.json for directories; OUT.timings.json for files, beside meta.json.
For a world render, simulation_ms sums replay GPU time: 0 when nothing replayed,
null when the GPU could not time part of the replay.
take_load_ms measures host time opening take indexes and reading and staging
the requested samples. These times overlap other render timings.
meta.json records effective profile, samples, adaptive, denoise and seed in render_settings.

shadow_catcher follows Cycles: catcher material light with CG / without CG, including
shadows, bounce and reflections. A zero baseline component is neutral 1 without
division; light added by CG to an otherwise unlit catcher is not representable.
Combined always treats a catcher as transparent black on transparent film; opaque
film shows background times ratio. Holdouts are transparent black on transparent
film, opaque black on opaque film. Channel selection never changes combined.

meta.json is version 3: frame times are numeric evaluation seconds; fps is a
number or rational string. camera.json remains version 2.
A render replaces the output you name and retires superseded sequence receipts. Every other name it
writes is checked before rendering and again as it is replaced: meta.json only
when it is vork's receipt for this output, and any other file (frame, depth, AOV,
camera.json, timings.json) only when a vork record lists its current SHA-256.
Anything else refuses the render, naming the files: move them aside or choose
another output. Every other file stays, including frames, chunk records and sidecars of
earlier runs beyond this run's selection, and the leftovers of a failed run.
Trust a frame when one meta.json lists all its recorded channel files under files
and each file matches that receipt's SHA-256.
The rule: renders share a folder unless two would write the same frame, channel or
sidecar, which is refused ("another vork process is writing"); a --frame-start/--frame-end chunk
of a frame folder or EXR sequence writes its own frames and FIRST-LAST sidecars,
so disjoint chunks of one clip render at once into one sequence.
New sequences publish frames as they are written. When a render overlaps a completed
sequence, vork stages the replacement frames until publication. Each untouched
contiguous range keeps its original profile and frame digests in a FIRST-LAST.meta.json.
The superseded receipt is retired. Require success and the run's fresh meta.json
(a chunk's FIRST-LAST.meta.json) to confirm it finished; a chunked clip is
finished when its chunks' records cover it. Sidecars describe only this invocation.

After a stopped sequence render, check the expected range with
`vork status frames/ --frame-start 0 --frame-end 95`. The JSON `incomplete`
array lists indices without a receipt matching every numbered image file it
records for that frame. A frame with channels from two generations can be
incomplete even when each channel has a recorded digest. Repeat the interrupted
command to finish the replacement. Vork reuses its staged images when the command
and scene inputs still match and renders the incomplete frames.

--png-depth 8|16: PNG colour bits per component; default 8. Requires PNG colour
output for 16. Both depths use the same exposure and display transform. Standard
display dither scales to the output bit depth; control channels retain their depths.


OUTPUT DEVICES
Repeat --out with a path or JSON {file,display,peak_luminance,reference_white};
display defaults to sRGB. Display P3, Rec.2100-PQ and Rec.2100-HLG are built for PNG
stills and frame directories of a 3D world. The GPU encodes the view for the display. These PNGs use cICP instead of the sRGB chunk
(Display P3 12,13,0,1; PQ 9,16,0,1; HLG 9,18,0,1). meta.json records output_display
and a PNG's output_png_depth for every viewed output, sRGB included.
<!-- generated-limits:start -->
Rec.2100 writes 16-bit PNG whatever --png-depth says. peak_luminance (cd/m², default
1000, at most 10000) is the display's peak; reference_white (default 203) is where unit
white lands; meta.json records both, and omits the SDR exposure report.
<!-- generated-limits:end -->
std/standard and views that return XYZ take any luminances. std/agx renders these
displays with look none and the library lut (Blender's own views); its other looks
and an authored lut are sRGB renderings and refuse them. Its HDR view is for
peak_luminance 1000 with reference_white 203 or 100 (the view as published); other
luminances refuse. Omit luminance fields on all SDR displays; any value refuses.
Display P3 video (.mp4, .mov) carries the same code values, tagged with P3 primaries
(H.273 12) and the BT.709 transfer and matrix, as sRGB video is tagged BT.709.
Video is 8-bit; use 16-bit PNG frames for Rec.2100.
Mixed displays or luminances refuse; use separate calls. Canvas PNG/video takes
sRGB or Display P3 only.
EXR excludes display and luminances.
EXR takes {file,color_space}: its storage space. A world takes Linear Rec.709,
Linear Rec.2020 or ACEScg; omitted, the working space with the values as they are.
A 2D canvas writes EXR frames too: its picture after its view, display-referred, premultiplied float RGBA, not clamped or rounded.
Omitted color_space stores the canvas's working space (sRGB by default: its code values as they are); sRGB, Display P3, Linear Rec.709, Linear Rec.2020 and ACEScg are accepted (a linear space stores display-linear light).
A canvas EXR does not make the canvas float: an 8-bit canvas stores the codes its PNG has (premultiplied).
Beauty and colour AOVs are converted; alpha, data channels and shadow_catcher are not.
Every EXR names its colour: chromaticities, vork:color_space, vork:reference_domain (scene for a world, display for a canvas).
