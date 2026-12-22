EXAMPLES
Run from the unpacked release or source root. After installation, that is
~/.local/lib/vork on macOS and Linux, or %LOCALAPPDATA%\Programs\vork on Windows.
If you set PREFIX, use PREFIX/lib/vork on macOS and Linux, or PREFIX on Windows.
Each command writes a PNG. The motion examples show a frame at 0.625 seconds.

Product still — a blue sphere, a neutral floor, and a warm area light.
<!-- help-example product -->
  vork render examples/first-scene.json --profile examples/quickstart/preview.profile.json --set resolution=320x180 --out product.png
<!-- /help-example -->
Camera move — key the camera position while it tracks a fixed target.
<!-- help-example camera -->
  vork render examples/quickstart/camera-move.json --profile examples/quickstart/preview.profile.json --at 0.625 --out camera.png
<!-- /help-example -->
Stripes in std/previs — bind a Slang surface for the raster profile.
For procedural surfaces, see vork help materials for material graphs.
<!-- help-example stripes -->
  vork render examples/quickstart/striped-surface.json --profile examples/quickstart/preview.profile.json --out stripes.png
<!-- /help-example -->
Rigid-body drop — let a spinning box fall and collide with the floor. See vork help sim/rigid to rebuild the solver.
<!-- help-example rigid -->
  vork render examples/quickstart/rigid-drop.json --profile examples/quickstart/preview.profile.json --at 0.625 --out rigid.png
<!-- /help-example -->
Lower third — animate a 2D title panel with bundled Aileron Bold (Aileron-Bold.otf). See vork help 2d.
<!-- help-example title -->
  vork render examples/quickstart/lower-third.json --at 0.625 --out title.png
<!-- /help-example -->

<!-- help-example motion-frames -->
For motion, remove --at and give --out a directory path to write all eight frames.
<!-- /help-example -->
More scenes and assets are at https://github.com/voyager-so/vork-examples.
