SESSION
vork session [--gpu N|cpu] [--gpu-memory-mib MIB] keeps the GPU, pipelines and the open
scene between requests. Send one JSON request per line on stdin. On stdout, each request
ends with a JSON reply line containing ok, in request order. With "progress":true, open
and render can emit JSON progress event lines on stdout before that reply. Read through
the reply before consuming any binary payload. Ordinary diagnostics and warnings go to
stderr. This framing is a public, versioned contract for programs that drive vork.
SDK Session wraps it (vork help sdk). Edit semantics: vork help render --all (SESSION).
  {"id":1,"op":"hello"}
  {"id":1,"ok":true,"protocol":1,"vork":"0.8.0","features":["rgba8","supersedes","progressive","view"]}
Check protocol and features, not the vork version. The whole contract: vork help session --all.
<!-- all -->
VERSIONS
protocol is an integer. It changes only when a request or reply it describes changes
meaning or loses a field. Additions (an op, an optional request field, a reply field)
leave it alone and add a name to features. A listed feature keeps its meaning within a
protocol. A vork that predates hello refuses it with kind usage.
Ignore reply fields you do not know; fields that start with _ are private.
Features: jpeg (JPEG REPLY), rgba8 (RGBA8 REPLY), supersedes (SUPERSEDES), progressive (PROGRESSIVE),
view (VIEW), ray (ask rays: vork help ask), extras (node extras: vork help nodes),
object_index (OBJECT INDEX REPLY), clip (CLIP FACTS), progress (PROGRESS EVENTS), camera_view and camera_view_target (VIEW), error_codes and request_warnings (REPLIES), frame_budget (FRAME BUDGET).

REQUESTS
One JSON object per line with op; unknown fields refuse. id is any JSON value and is
echoed in the reply; supersedes and progressive renders need one. Requests run one at a
time in arrival order; a client may write the next before reading the reply.
  hello
  open    {"scene":PATH} or {"document":SCENE,"base":DIR}
  render  out, at, frame_start, frame_end, profile, set, view, channels, exr_codec,
          png_depth, provisional, supersedes, sample_budget, continue_from, frame_budget
  ask     {"questions":[...]} (vork help ask)
  close   ends the session after its reply.
render takes the vork render options as JSON: out is one destination or a list (a path,
{"file":PATH,...}, {"reply":"rgba8"}, {"reply":"jpeg","quality":85} or {"reply":"object_index"}), at seconds or a rational string, set the --set
keys (resolution as [W,H] or "WxH", camera a node name), profile a name or file.

PROGRESS EVENTS
After hello advertises "progress", send "progress":true on an open or render to
receive JSON lines before its reply. Each has the request id and "event":"progress".
The worker reports at start, about once per second during work, and at completion.
elapsed_ms is time since work began. phase describes the current operation and stage
is the nested install step when known. jobs_done/jobs_total count Slang invocations;
pipelines_done/pipelines_total count driver pipeline creations. Totals count work
discovered so far and may grow. Keep reading until the reply with ok, then consume
its binary payload as usual. Requests without the option retain one-line replies.

REPLIES
With request_warnings, a reply may carry a top-level warnings array. Each record
has code, message and subject (the affected object or value, or null for an
unscoped diagnostic). Records occur once in emission order. An absent array means
no warnings. The render result retains its existing warnings and stderr output.
Every reply has id and ok. A failure is
  {"id":2,"ok":false,"kind":"scene","error":"..."}
With feature error_codes, every refusal includes code. Its stable values are
invalid_request, invalid_view (view placement, inputs or selection), no_open_scene (render or ask
before an open scene exists), requires_3d_scene (a 3D question or option sent for a 2D canvas),
invalid_scene, invalid_buffer, output_conflict, io_failure, setup_failure, device_failure,
device_lost (terminal GPU loss), worker_lost (supervised worker lost; open the scene again) and
superseded.
The error field holds the human diagnostic. Replies carry
kind usage (the request), scene (the document or its files), io, device or
superseded. A reply with terminal_error means the GPU is lost: queued requests get the
same refusal and the process exits with code 4. Successful replies:
  hello   protocol, vork, features
  open    revision, reuse, changed
  render  revision, reuse, installs, provisional, device_reused, install_reused,
          result {warnings, exposure, sidecars, frames, samples?, pixels?, object_index?, frame_budget?},
          timing {wall_ms, device_ms, install_ms, ready_ms, first_frame_ms, loop_wall_ms}
  ask     revision, answers
  close   nothing else
reuse is reused, updated, reinstalled, reloaded, replaced or recompiled.

CLIP FACTS
  {"id":3,"op":"ask","questions":[{"clip":"info"}]}
answers[0] gives duration, fps, resolution, frame_count, first_frame, last_frame and
frame_duration for the open revision, before per-render overrides. Frames run from
zero through last_frame inclusive. Frame n starts at n times frame_duration seconds.
For frame_duration "1001/24000", send frame 2 at "2002/24000". A frame starting
before duration is included even if only part of it fits.

JPEG REPLY
  {"id":4,"op":"render","out":{"reply":"jpeg","quality":85}}

Read result.pixels.bytes bytes immediately after the reply newline. The pixels
descriptor reports format "jpeg" and the source width and height. Each payload
is a complete baseline JPEG. Quality accepts integers 1–100 and defaults to 85.
JPEG uses the display-encoded RGB channels and discards alpha. A colour still
can also go to a .jpg or .jpeg file at quality 85. Use rgba8 or PNG to keep alpha.

RGBA8 REPLY
out {"reply":"rgba8"}, alone, renders one colour still to stdout instead of a file:
  {"id":3,"op":"render","out":{"reply":"rgba8"},"profile":"std/previs","at":0.5,"set":{"resolution":[640,360]}}
The reply line carries result.pixels and exactly bytes raw bytes follow its newline:
  "pixels":{"format":"rgba8","width":640,"height":360,"bytes":921600}
bytes = width*height*4. Rows run top to bottom, pixels left to right, each R,G,B,A. The
bytes are those a PNG of the same render holds: the view's display encoding (sRGB
unless output.display says otherwise), straight alpha, 255 opaque. A failed render
sends no bytes. The still takes at (default 0) and refuses frame_start, frame_end,
channels, png_depth and gpu_only.

VIEW
Ask {"view":"camera","at":0.5} to get the active std/camera as a render view.
Pass answers[0] directly as view when rendering the same instant. Camera cuts,
world transforms, tracking and focus targets are evaluated at the requested time.
With camera_view_target, ask {"view":"camera","read":"target","at":0.5} (batched in
the same ask to share one pose evaluation) for the active camera's world-space aim
point [x,y,z] at that time, or null when the camera is not aimed.

view renders through a camera given in the request instead of a scene node:
  {"id":4,"op":"render","out":{"reply":"rgba8"},"view":{"translation":[0,1.6,4],"rotation":[0,0,0,1],"lens":35,"fit":"vertical","clip_start":0.05,"clip_end":200}}
translation [x,y,z] (metres) and rotation ([x,y,z,w] quaternion or {"euler":[x,y,z]})
place it in world space like a root node: Y-up, looking along local -Z. Every other field
is a std/camera input, with that program's names, units, checks and defaults (vork help
cameras): projection persp|ortho, fit auto|horizontal|vertical, lens, sensor_width and
sensor_height (mm), ortho_scale (metres; the full height with fit vertical), shift,
clip_start and clip_end (metres) and the depth-of-field inputs. Aspect is the render's.
For a vertical field of view f with fit vertical: lens = sensor_height/(2*tan(f/2)).
A view selects a request-local camera, including in a world with no authored cameras.
It suppresses camera cuts and appears as ~view in sidecars. Open and ask see the authored
document. A render refuses view with set.camera or on a 2D canvas.
The first view render after an installation without one installs; later ones move it in
place (reuse updated) when only translation, rotation, lens, focus_distance or aperture
inputs change and the installation proves the move, as for a camera edit through open.
Other changes, and a render without view after one with it, install again.

OBJECT INDEX REPLY
out {"reply":"object_index"}, alone or listed with a colour reply (rgba8 or jpeg), returns the still's
object IDs instead of a file, for picking what each pixel shows:
  {"id":5,"op":"render","out":[{"reply":"rgba8"},{"reply":"object_index"}],"view":{...},"set":{"resolution":[640,360]}}
The reply line carries result.object_index:
  "object_index":{"format":"u16","width":640,"height":360,"bytes":460800,"object_ids":[{"pass_index":1,"node_index":0,"name":"box"}]}
bytes = width*height*2 follow the line, after the colour payload when both are asked for:
one little-endian pass_index per pixel, rows top to bottom, 0 for the background.
object_ids maps each pass_index to its node as meta.json does (vork help outputs --all):
node_index and name, gltf_node_index and gltf_node_name for an imported node, and
instance_count for an instanced mesh. IDs sample the pixel centre (vork help outputs
--all). The still takes the RGBA8 reply's limits, refuses provisional and needs a 3D
world. The installation that draws it keeps the ID readback, so a render without it after
one with it installs again: a client that picks often asks for both on every render.

SUPERSEDES
{"id":6,"op":"render",...,"supersedes":5} stops render 5 if it is running or queued.
Render 5 then replies
  {"id":5,"ok":false,"kind":"superseded","superseded_by":6,"error":"render superseded by a later request"}
with no pixels and no files, or with its ordinary reply if it finished first; then 6
runs. Only a colour still (RGBA8 or JPEG reply, or PNG/JPEG files without channels, png_depth or
output settings) that passes the checks a request can get without the scene stops its
target early; anything else, or a render queued behind an open, waits its turn. A view
render can stop its target; one with set.camera cannot. A replacement refused by those
checks leaves its target running. A view input std/camera refuses (a negative lens) is
reported by the replacement after its target stopped.

PROGRESSIVE
An RGBA8 or JPEG still with "sample_budget":N and "set":{"samples":K} starts a fixed-seed exposure
of N samples and returns its first K (result.samples K). Then
  {"id":8,"op":"render","out":{"reply":"rgba8"},"continue_from":7,"set":{"samples":M}}
adds M samples to the exposure request 7 delivered and returns the accumulated picture
(result.samples K+M), equal to one render of that many samples. continue_from names the
last delivered exposure; repeat its other options or omit them, as any change refuses;
the total stays within N. A new exposure, an open or another delivered render ends it.
Progressive renders need an id and refuse provisional.

For a progressive std/path exposure, choose the filter on each colour reply delivery:
  {"id":7,"op":"render","profile":"std/path","sample_budget":64,"set":{"samples":8},"out":{"reply":"rgba8","denoise":true}}
  {"id":8,"op":"render","continue_from":7,"set":{"samples":8},"out":{"reply":"rgba8","denoise":false}}
The first reply filters 8 samples with the accumulated guides. The second shows all
16 samples unfiltered. Omit out.denoise to use the profile and initial settings.

FRAME BUDGET
Attach "frame_budget":{"target_ms":33.3} (plus optional "min_scale":0.25, default 0.25,
in (0,1]) to a single-still 3D render (std/final, std/previs, std/path, or a custom 3D
profile) to hold a target frame time while scrubbing or orbiting. On every budgeted request,
the engine drops secondary effects and denoising first and scales resolution on discrete
rungs (never below min_scale, holding one steady size through a movement), returning pixels
at the rendered width and height. During downscaling, the primary camera keeps the
requested film and aspect. Its UVs span the returned grid. Use target_resolution for
the film and resolution for pixel dimensions. The scale reports the chosen rung
before per-axis rounding and pixel floors, or 1 for a full-size grid.
Cold authored shaders render immediately with shipped
stand-ins while compiling on background threads, then swap in automatically.
Repeats and revisits keep the budget. At rest, send the same render once without
frame_budget for full resolution, effects, samples and denoising. A budgeted reply
reports refined only if it already delivered full quality with shaders ready.
Calibration, shader work and the minimum size can put a frame over target.
  {"id":9,"op":"render","out":{"reply":"rgba8"},"profile":"std/final","at":0.5,"set":{"resolution":[1920,1080]},"frame_budget":{"target_ms":33.3,"min_scale":0.25}}
Reply result.frame_budget reports target_ms, frame_ms, scale, resolution, target_resolution, tier
(direct, indirect or final), samples, target_samples, shaders_pending and refined.
frame_budget refuses 2D canvases, provisional, sample_budget, continue_from and object_index.
Requests without frame_budget are unchanged.
