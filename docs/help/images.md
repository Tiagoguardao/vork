IMAGES
For a first motion-graphics clip, see vork help 2d.
image.color_space overrides embedded colour tags. Untagged Radiance HDR (.hdr)
and OpenEXR (.exr) use Linear Rec.709. Untagged PNG and TIFF use sRGB at both
8 and 16 bits, and untagged JPEG uses sRGB. IES stores linear intensity.
Use Non-Color for data. An sRGB image's alpha stays linear, so std/openpbr can
read channel "a" as data from the same image that supplies colour.
Canvas PQ/HLG footage maps to SDR (100-nit nominal white) via FFmpeg’s clip tone map
in linear light before working-space conversion; requires zscale and tonemap. Other tagged HDR images and unsupported
wide-gamut footage need explicit color_space.
Camera textures inherit shot profile/timing. Worlds and canvases can nest; bind
a canvas picture via image.render.root and image.render.resolution to a mesh
material. Resolution is fixed.
For nested canvas fields, see vork help nodes.
Missing sampled images (including environments) warn with the filename and use one magenta texel;
corrupt images, IES and colour-transform data refuse. 16-bit integer and float
inputs skip block compression and use half-float precision.
Sequences without an EXR framesPerSecond rate select frames by image.time × render.fps. When render.fps changes, multiply their image.time key values by old fps / new fps to keep the same source frames. Keep the key values unchanged for EXR sequences timed by framesPerSecond metadata.
Texture transforms, footage and capture sampling: vork help images --all. Sound: vork help render --all.
<!-- all -->
To tile a texture, set wrap_s and wrap_t to repeat. In a material graph,
wire transformed UVs to an image node's texcoord input for colour textures.
For custom Slang, transform UVs and both UV derivatives. Pass them to
std.texture's texture_footprint and sample with texture_sample. For a rotated
Non-Color normal map, use texture_normal with derived=true to rebuild its
tangent frame from the transformed derivatives.
image.file supports .mov/.mp4/.mkv/.webm (ffmpeg and ffprobe come with the macOS and Linux packages), or %d/%04d
frame patterns. VP8/VP9 alpha uses FFmpeg libvpx.
<!-- generated-limits:start -->
A footage sequence field accepts a padding width of up to 20 digits.
<!-- generated-limits:end -->
Animate image.time (seconds into clip) at ["images",name,"time"]; default node
clock or scene time without one. Canvas fills and strokes use ordinary image binding.
Sequence time zero is the first file. Sequences use render.fps unless the first EXR supplies
framesPerSecond (must be finite and positive). Interior gaps refuse and name the missing frames. Video uses
displayed timestamps relative to its first displayed frame, honours edit lists
and rotation, and holds the last frame at or before time. Out of range holds
end frames.
Surface/environment footage uses the transport sample clock; final compositor
footage uses nominal frame time. Captures use parent sample pose/time with a
closed shutter and retain dependencies when the compositor replaces beauty.
Compositor sampling: vork help compositor.
