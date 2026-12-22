"""Reference values for transparent images on the Inkling 2 path.

For every image fixture of the host decoders (PNG, GIF, WebP, BMP; frame 0 of an animation,
as the loader opens it) the reference image library reports transparency data for, prints the
line the Rust test `transparent_stills_match_the_reference_composite` (vision/decode/mod.rs)
holds: the file, its size and the FNV-1a 64 hash of the RGB bytes the reference image
processor feeds the tower.
Files without transparency data are not listed: the processor takes their plain RGB.

What the reference does (Inkling 2's image processor, `do_convert_rgb`): an image with
transparency data is converted to RGBA and composited onto a grey checkerboard of 8-pixel
squares (204 where the square's row plus column is even, 153 elsewhere), each channel
`(c * a + bg * (255 - a) + 127) // 255`; any other image is converted to RGB. The loader turns
the image as its EXIF orientation asks first.

Run from the repository root with Pillow installed:
    python3 gaudium/tests/data/vision/inkling2/make_alpha_refs.py
"""

import os
import sys

from PIL import Image, ImageOps

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DIRS = ["png", "gif", "webp", "bmp"]


def fnv1a64(data):
    h = 0xCBF29CE484222325
    for b in data:
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def reference(path):
    im = Image.open(path)
    im = ImageOps.exif_transpose(im)
    alpha = im.has_transparency_data
    if not alpha:
        return im.size, False, bytes(im.convert("RGB").tobytes())
    rgba = im.convert("RGBA")
    w, h = rgba.size
    px = rgba.tobytes()
    out = bytearray(w * h * 3)
    for y in range(h):
        for x in range(w):
            bg = 204 if ((y // 8) + (x // 8)) % 2 == 0 else 153
            i = (y * w + x) * 4
            a = px[i + 3]
            for c in range(3):
                out[(y * w + x) * 3 + c] = (px[i + c] * a + bg * (255 - a) + 127) // 255
    return (w, h), True, bytes(out)


def main():
    for d in DIRS:
        for name in sorted(os.listdir(os.path.join(ROOT, d))):
            if name.endswith(".py"):
                continue
            path = os.path.join(ROOT, d, name)
            try:
                (w, h), alpha, rgb = reference(path)
            except Exception as e:  # the decoders' own tests cover these
                print(f"{d}/{name}: {e}", file=sys.stderr)
                continue
            if alpha:
                print(f'            ("{d}/{name}", {w}, {h}, 0x{fnv1a64(rgb):016x}),')


if __name__ == "__main__":
    main()
