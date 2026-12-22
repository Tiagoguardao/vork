---
name: vork
description: Make 2D motion graphics, 3D stills, animation and video with vork. Use for rendering, animating, lighting or filming scenes, product shots or visual effects, and vork commands or scene.json. Exclude unrelated code maintenance.
---

# vork

Start with `vork help`; use `vork init` for a new scene. Look up commands,
fields and defaults there. For parallel MP4 export, follow `vork help render`
and use the bundled [stitch script](scripts/chunk-export.py).
For parallel MP4 jobs, render numbered parts from frame zero with
`--no-audio` and pass them to the stitch script in filename order.

For titles, overlays or animated charts, start with `vork help 2d`. Use
`vork help captions` when timing subtitles from cues and `vork help sound`
when adding or mixing audio.

If `vork` is not installed, install it first: `curl -fsSL https://vork.world/install | sh`
(Windows PowerShell: `irm https://vork.world/install.ps1 | iex`).

Primitive-only stills are technical renders: do not open any reference. This
exception overrides the table. Otherwise read matching references before the first
scene edit, not after designing.

Check with the profile you intend to render. Keep an SDK Session open across look edits
(see `vork help sdk`). Inspect one cheap still after each change. If an edit is refused,
check the revision before judging the frame; the session can still draw the previous scene. Use std/previs for framing, blocking and AI-video reference clips.
Derive a profile with `{"version":1,"base":"std/final","sampling":{"samples":16}}`.
Judge materials and lighting with std/path, std/final or the scene’s own profile (`vork help profiles`). Inspect animation across a contact sheet; revise, approve a better-quality still,
then render the full output. Budget from measured render time. Save each render for comparison.

Use built-in std material programs for the looks they already provide, including
`std/openpbr` for direct constant, image and attribute bindings. In `std/path`,
write a material graph for procedural OpenPBR surfaces that use noise, ramps,
math, mixes or transformed textures. See `vork help materials --all`. Graphs
avoid per-material Slang compilation. Use custom Slang for stages or surface
behavior the graph cannot express, or when a custom surface must run in a raster profile.

Before approving a still, check it against each thing the request asked for, and
measure, do not trust your impression of your own picture: crop the subject and
compare its colour with the light it should carry (a face beside a red neon
sign reads red on that side), or describe the still in words first and only then
re-read the request and list what is missing.

Real things from nature (trees, rocks, ground, plants): use scanned or modelled
assets with a clear licence; a generated model is fine for an animal. Primitives
are for blocking and geometric styles.

For colliding bodies, smoke or a heightfield, start with `vork help sim/rigid`,
`vork help sim/smoke` or `vork help geo/terrain`. The terrain builder takes heights in
Z rows and X columns; `geo/scatter` places instances. For spray streaks in a still,
stretch each drop along its velocity in a displace stage. The streak works at one time sample.

Anything that stands on, holds or touches something: audit contact in code
before rendering. For every frame compute where feet, hands and props are, measured
in the frame of what they touch: a planted foot stays put on the floor, a hand
holding a prop moves with it, and nothing passes through anything else.

Fog: start at an optical depth of about 0.2 (density about 0.2 divided by the
fog's depth along the view in metres), expect to end between 0.2 and 0.6, and
compare with the same frame without fog. Shafts come from layout (a bright
source, dark surroundings, gaps that break the light), not from density.

Require exit zero and fresh metadata. Read warnings; report every omission or
substitution. Never silently drop a requested effect. Inspect actual outputs
before claiming quality. State what was checked, left unchecked, and whether playback was watched.

| Read when | Read |
|---|---|
| Before designing any shot a person will watch | [shot](references/shot.md) |
| Before using glass, fog, glow, hair or emissive light | [look](references/look.md) |
| Before building real-world objects from primitives; before choosing HDRIs, textures, models or fonts | [assets](references/assets.md) |
| Before planting feet, aiming a head, or baking joint-driven controls | [rig recipes](references/rig.md) |

### Cut an imported part

Inspect the model with `vork ask`, then name its closed static node in
`geo/boolean` or `geo/bevel`. This example selects `Housing` from the asset
placement `motor`. The cutter extends through the housing along Y.

```json
{
  "geometry": {
    "drill": {"std":"cylinder","radius":0.015,"height":0.2},
    "bored": {"geo":"boolean","operation":"difference",
              "inputs":["motor/Housing",{"geometry":"drill","translation":[0.05,0,0]}]}
  },
  "nodes": [
    {"name":"motor","type":"asset","file":"motor.glb","visible":false},
    {"name":"machined","type":"mesh","geometry":"bored","materials":["housing","bore"]}
  ]
}
```

Here `Housing` uses one material slot. Define `housing` and `bore` in the
scene material table. Use the asset override selector from `vork help nodes`
if the leaf name is ambiguous. The asset placement is already baked into
`bored`. Use the result node's identity transform to keep that placement.

### Mirrored pairs and arrays

Reuse a named geometry on nodes. For a bracket modelled around its local
origin, this Python scene recipe places a reflected pair across the X=0 plane.
The sign of the X scale reflects the bracket, including its asymmetric details.

```python
for side in (-1, 1):
    scene["nodes"].append({
        "name": f"bracket_{side}", "geometry": "bracket",
        "translation": [0.12 * side, 0, 0], "scale": [side, 1, 1],
    })
```

For a row of six slats centred on the origin at 80 mm pitch, reuse the same
geometry at each placement.

```python
count, pitch = 6, 0.08
for i in range(count):
    scene["nodes"].append({
        "name": f"slat_{i}", "geometry": "slat",
        "translation": [(i - (count - 1) / 2) * pitch, 0, 0],
    })
```
