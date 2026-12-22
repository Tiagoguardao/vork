"""Compare public still renders with system decodes and analytic HDR expectations."""
import argparse
import json
import math
from fractions import Fraction
from pathlib import Path
import struct
import subprocess
import tempfile


def ffmpeg(*args):
    return subprocess.check_output(["ffmpeg", "-v", "error", "-nostdin", "-filter_threads", "1", *args])


def plate(case, folder, height):
    source = "color=c=0x689abd:s=64x32:r=30"
    decoder = []
    reference = []
    at = "0"
    if case in ("pq", "hlg"):
        transfer = {"pq": "smpte2084", "hlg": "arib-std-b67"}[case]
        # Two luminances, including an above-white patch. Encode the tagged samples losslessly.
        if height == 256:
            # Enough rows for two zscale slices. Coloured edges expose slice-dependent chroma.
            source = f"testsrc2=size=64x{height}:rate=30,format=yuv420p10le"
            # Keep chroma reconstruction overshoot within the domain of
            # the transfer functions, including at the coloured edges.
            source += ",lutyuv=y=256+val/2:u=256+val/2:v=256+val/2"
        else:
            source += ",drawbox=x=32:w=32:h=32:color=white:t=fill,format=yuv444p10le"
        path = folder / "plate.mkv"
        # FFmpeg 9 takes the tags of filtered frames over the encoder's options.
        source += f",setparams=color_primaries=bt2020:color_trc={transfer}:colorspace=bt2020nc"
        ffmpeg("-f", "lavfi", "-i", source, "-frames:v", "1", "-c:v", "ffv1", path)
    elif case in ("hevc10", "prores422", "prores4444"):
        if case == "hevc10":
            path = folder / "plate.mp4"
            source = "testsrc2=size=64x32,format=yuv420p10le"
            codec = ["-c:v", "libx265", "-x265-params", "pools=1:frame-threads=1:log-level=error"]
        else:
            path = folder / "plate.mov"
            fmt = "yuv422p10le" if case == "prores422" else "yuva444p10le"
            source = f"testsrc2=size=64x32,format={fmt}"
            if case == "prores4444":
                source += ",geq=lum=lum(X\\,Y):cb=cb(X\\,Y):cr=cr(X\\,Y):a=1023*X/(W-1)"
            codec = ["-c:v", "prores_ks", "-profile:v", "2" if case == "prores422" else "4"]
        ffmpeg("-f", "lavfi", "-i", source, "-frames:v", "1", "-threads", "1", *codec, path)
    elif case in ("webm", "alpha-mkv", "vp8-alpha"):
        path = folder / "plate.webm"
        source += ",format=yuva420p,geq=lum=lum(X\\,Y):cb=cb(X\\,Y):cr=cr(X\\,Y):a=255*X/(W-1)"
        codec = "libvpx" if case == "vp8-alpha" else "libvpx-vp9"
        options = ["-auto-alt-ref", "0"] if case == "vp8-alpha" else ["-lossless", "1"]
        ffmpeg("-f", "lavfi", "-i", source, "-frames:v", "1", "-c:v", codec, *options, path)
        if case == "alpha-mkv":
            remux = path.with_suffix(".mkv")
            ffmpeg("-i", path, "-c", "copy", remux)
            path = remux
        decoder = ["-c:v", codec]
    else:
        at = "17/30"
        path = folder / ("cut.mkv" if case == "rounded-pts" else "cut.mp4")
        ffmpeg("-f", "lavfi", "-i", "color=red:s=64x32:r=30",
               "-vf", "drawbox=color=blue:t=fill:enable=gte(n\\,17)", "-frames:v", "19",
               "-c:v", "libx264", path)
        probe = json.loads(subprocess.check_output([
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_frames",
            "-show_entries", "stream=time_base:frame=best_effort_timestamp", "-of", "json", path]))
        tick = Fraction(probe["streams"][0]["time_base"])
        pts = [int(f["best_effort_timestamp"]) for f in probe["frames"]]
        ordinal = max(i for i, t in enumerate(pts) if (t - pts[0]) * tick <= Fraction(at))
        assert ordinal == (16 if case == "rounded-pts" else 17)
        reference = [f"select=eq(n\\,{ordinal})"]
    return path, decoder, reference, at


def pq(v):
    # SMPTE ST 2084 EOTF, in units of 100 cd/m².
    p = max(0, v) ** (32 / 2523)
    return 100 * (max(0, p - 3424/4096) / (2413/128 - 2392/128 * p)) ** (16384/2610)


def hlg(sample):
    # ITU-R BT.2100-2 Table 5, reference black 0 cd/m². Undo the OETF
    # before computing BT.2020 scene luminance for the common OOTF gain.
    a = 0.17883277
    b = 1 - 4*a
    c = 0.5 - a*math.log(4*a)
    scene = tuple(v*v/3 if v <= 0.5 else (math.exp((v-c)/a) + b)/12 for v in sample)
    y = 0.2627*scene[0] + 0.6780*scene[1] + 0.0593*scene[2]
    # At 1000 cd/m² peak, gamma = 1.2 + 0.42 log10(1000/1000) = 1.2.
    gain = (1000/100) * y**(1.2 - 1)
    return tuple(gain*v for v in scene)


def srgb(v):
    return round(255 * (12.92*v if v <= 0.0031308 else 1.055*v**(1/2.4) - 0.055))


def hdr_reference(path, kind, height):
    # System FFmpeg only unpacks the tagged YCbCr into nonlinear BT.2020 RGB.
    planes = ffmpeg("-i", path, "-vf", "zscale=matrix=gbr:range=full",
                    "-frames:v", "1", "-pix_fmt", "gbrpf32le", "-f", "rawvideo", "-")
    green, blue, red = struct.iter_unpack(f"<{64 * height}f", planes)
    pixels = bytearray()
    for sample in zip(red, green, blue):
        r, g, b = hlg(sample) if kind == "hlg" else map(pq, sample)
        # Linear BT.2020 to BT.709, both D65.
        rgb = (1.660491*r - 0.587641*g - 0.072850*b,
               -0.124550*r + 1.132900*g - 0.008350*b,
               -0.018151*r - 0.100579*g + 1.118730*b)
        # docs/help/images.md specifies linear clip at 100 cd/m².
        # Preserve RGB ratios when the brightest channel exceeds white.
        peak = max(1, *rgb)
        pixels.extend(srgb(max(0, c) / peak) for c in rgb)
        pixels.append(255)
    return pixels


def compare(binary, case):
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        height = 256 if case in ("pq", "hlg") else 32
        kind = "pq" if case.startswith("pq-") else case
        path, decoder, reference, at = plate(kind, folder, height)
        scene = folder / "scene.json"
        document = {
            "version": 2, "composition": {"space": "2d"},
            "render": {"resolution": [64, height], "fps": 30, "duration": 1, "background": "transparent"},
            "images": {"plate": {"file": path.name}},
            "nodes": [{"type": "path", "d": f"M0 0H64V{height}H0Z", "fill": {"image": "plate"}}]}
        if case == "pq-override":
            document["images"]["plate"]["color_space"] = "sRGB"
        elif case == "pq-graph":
            document["composition"].update(color_space="Linear Rec.709", compositor=["copy"])
            document["nodes"] = []
            document["programs"] = {"copy": {"source":
                "import vork; public struct Inputs { Image plate; }; "
                "public float4 composite(CompositeContext c, Inputs i) { return compositor_sample(i.plate,c.uv); }"}}
            document["materials"] = {"copy": {"program": "copy", "inputs": {"plate": {"image": "plate"}}}}
        scene.write_text(json.dumps(document))
        output = folder / "still.png"
        subprocess.run([binary, "render", scene, "--at", at, "--out", output], check=True)
        actual = ffmpeg("-i", output, "-pix_fmt", "rgba", "-f", "rawvideo", "-")
        filters = ["-vf", ",".join(reference)] if reference else []
        if case in ("pq", "pq-graph", "hlg"):
            expected = hdr_reference(path, kind, height)
            assert len(actual) == len(expected)
            assert actual[3::4] == expected[3::4]
            # Two nearest 8-bit roundings cost at most 2*0.5 codes,
            # plus half an RGBA64 step = 255/(2*65535) = 1/514 code.
            # The integer difference must therefore be below 2.
            error = max(abs(a - b) for a, b in zip(actual, expected))
            assert error <= 1, (case, error)
            return
        deep = ffmpeg(*decoder, "-i", path, *filters, "-frames:v", "1", "-pix_fmt", "rgba64le",
                      "-f", "rawvideo", "-")
        expected = bytes((v + 128) // 257 for v, in struct.iter_unpack("<H", deep))
        assert len(actual) == len(expected) == 64 * height * 4
        if case in ("webm", "alpha-mkv", "vp8-alpha", "prores4444"):
            assert len(set(expected[3::4])) > 32
            assert actual[3::4] == expected[3::4]
            # PNG is straight alpha; the sRGB paint stores rounded associated 8-bit colours.
            def associated(data, i):
                return (data[i] * data[i | 3] + 127) // 255
            assert max(abs(associated(actual, i) - associated(expected, i))
                       for i in range(len(actual)) if i % 4 != 3) <= 1
        else:
            assert actual == expected, (case, actual[:4], expected[:4],
                                        max(abs(a - b) for a, b in zip(actual, expected)))


if __name__ == "__main__":
    cases = ("pq", "pq-override", "pq-graph", "hlg", "cut", "rounded-pts", "webm", "alpha-mkv", "vp8-alpha",
             "hevc10", "prores422", "prores4444")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("--case", choices=cases)
    args = parser.parse_args()
    for case in [args.case] if args.case else cases:
        compare(args.binary, case)
