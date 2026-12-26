#!/usr/bin/env python3
"""Make the small video files and the picture for `request_features.py --videos` (docs/api-checks.md).

    make_video_clips.py <vdec_check program> <folder>

Every clip shows the numbers 24, 58 and 35 above a moving strip: 24 pictures, 4 a second. Beside a clip `x.mp4` the folder
`x` holds its pictures as this engine's own decoder on the processor gives them, so that a server which decodes the file,
there or on the card, has to compute exactly what it computes from the pictures. VP9 has no decoder on the processor and
no such folder. Needs ffmpeg with libx264, libx265 and libvpx-vp9. No card. No H.264 file with CABAC: the card refuses
those.
"""
import os
import subprocess
import sys
import tempfile

from request_features import number_png, png

RATE, EACH, NUMBERS = 4, 8, ("24", "58", "35")
CLIPS = {
    "h264.mp4": "-c:v libx264 -preset medium -coder 0 -bf 2 -g 8 -crf 16",
    "hevc.mp4": "-c:v libx265 -preset medium -tag:v hvc1 -crf 16 -x265-params keyint=8:min-keyint=8:open-gop=0:bframes=2:log-level=error",
    "hevc-open.mp4": "-c:v libx265 -preset medium -tag:v hvc1 -crf 16 -x265-params keyint=8:min-keyint=8:open-gop=1:bframes=2:log-level=error",
    "vp9.webm": "-c:v libvpx-vp9 -crf 16 -b:v 0 -g 8",
}


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    program, out = sys.argv[1:]
    os.makedirs(out, exist_ok=True)
    ffmpeg = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(EACH * len(NUMBERS)):
            open(f"{tmp}/{i:03}.png", "wb").write(number_png(NUMBERS[i // EACH], 16))
        w, h = 512, 512     # a number is 512x448, the strip below it 64 high
        source = [*ffmpeg, "-framerate", str(RATE), "-i", f"{tmp}/%03d.png", "-f", "lavfi", "-i", f"testsrc2=size={w}x64:rate={RATE}",
                  "-filter_complex", "[0][1]vstack=shortest=1,format=yuv420p"]
        for name, how in CLIPS.items():
            subprocess.run([*source, *how.split(), "-an", f"{out}/{name}"], check=True)
            if name.endswith(".webm"):
                continue
            subprocess.run([program, "soft-track", f"{out}/{name}", f"{tmp}/rgb"], check=True)
            rgb, one = open(f"{tmp}/rgb", "rb").read(), 3 * w * h
            assert len(rgb) == one * EACH * len(NUMBERS), "other pictures than were put in"
            folder = f"{out}/{name.rsplit('.', 1)[0]}"
            os.makedirs(folder, exist_ok=True)
            for i in range(len(rgb) // one):
                open(f"{folder}/{i:03}.png", "wb").write(png(rgb[i * one:(i + 1) * one], w, h))
        open(f"{tmp}/n.png", "wb").write(number_png("4826", 16))
        subprocess.run([*ffmpeg, "-i", f"{tmp}/n.png", "-pix_fmt", "yuvj420p", "-q:v", "2", f"{out}/4826.jpg"], check=True)


if __name__ == "__main__":
    main()
