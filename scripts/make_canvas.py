#!/usr/bin/env python3
"""
Join the NEAR tiles into one GIMP canvas (.xcf) for drawing across tile borders:

  python3 scripts/make_canvas.py                 # columns 6-60 → canvas/near_world.xcf
  python3 scripts/make_canvas.py --cols 20 30 --out canvas/part.xcf

Layers, bottom to top: "background" (locked), "graphics", "labels" (both empty).

The canvas is a Mercator map: 1024 px per column, and a vertical scale that
grows smoothly with latitude, so symbols keep their proportions on the globe.
See canvas_y() / tile_y() for the conversion; tiles themselves are linear in
latitude. Needs about 8 GB of RAM and GIMP 2.10.
"""
import argparse
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from common import ROOT, GRID, N, COLS, ROWS

Image.MAX_IMAGE_PIXELS = None

CAP   = GRID['polar_lat_cap']
DEG   = 180 / ROWS                        # degrees of latitude per tile
ROW0  = round((90 - CAP) / DEG)           # first row used
ROW1  = round((90 + CAP) / DEG)           # one past the last
R     = COLS * N / (2 * np.pi)            # Mercator radius in px
TOP   = R * np.arcsinh(np.tan(np.radians(CAP)))
HEIGHT = round(2 * TOP)
BASE  = ROOT / 'canvas' / 'near_base'     # original tiles, see cut_canvas.py


def tile_y(y):
    """Canvas y → position in rows of tiles (15.5 = middle of row 15)."""
    return (90 - np.degrees(np.arctan(np.sinh((TOP - np.asarray(y)) / R)))) / DEG


def canvas_y(row):
    """Position in rows of tiles → canvas y."""
    return TOP - R * np.arcsinh(np.tan(np.radians(90 - np.asarray(row) * DEG)))


def clean_tile(r, c):
    """The tile without drawings: cut_canvas.py keeps originals of those it changed."""
    kept = BASE / f'{r}_{c}.webp'
    return kept if kept.exists() else ROOT / f'tiles/near/{r}_{c}.webp'


def column(c, y0=0, y1=HEIGHT):
    """Canvas rows y0…y1 of one column of tiles, resampled to the canvas' scale."""
    s  = np.clip((tile_y(np.arange(y0, y1) + .5) - ROW0) * N - .5, 0, (ROW1 - ROW0) * N - 1)
    i  = np.minimum(s.astype(int), (ROW1 - ROW0) * N - 2)
    f  = (s - i).astype(np.float32)[:, None, None]
    r0, r1 = i[0] // N, (i[-1] + 1) // N
    src = np.concatenate([np.asarray(Image.open(clean_tile(ROW0 + r, c)).convert('RGB'))
                          for r in range(r0, r1 + 1)])
    i  = i - r0 * N
    return (src[i] * (1 - f) + src[i + 1] * f + .5).astype(np.uint8)


SCRIPT = '''
(let* ((image (car (gimp-file-load RUN-NONINTERACTIVE "{png}" "{png}")))
       (w (car (gimp-image-width image))) (h (car (gimp-image-height image)))
       (bg (car (gimp-image-get-active-layer image)))
       (add (lambda (name)
              (let ((l (car (gimp-layer-new image w h RGBA-IMAGE name 100 LAYER-MODE-NORMAL))))
                (gimp-image-insert-layer image l 0 0)
                (gimp-drawable-fill l FILL-TRANSPARENT)
                l))))
  (gimp-item-set-name bg "background")
  (gimp-item-set-lock-content bg TRUE)
  (gimp-item-set-lock-position bg TRUE)
  (add "graphics")
  (gimp-image-set-active-layer image (begin (add "labels")
    (car (gimp-image-get-layer-by-name image "graphics"))))
  (gimp-image-attach-parasite image (list "near-first-col" 1 "{first}"))
  (gimp-xcf-save 0 image bg "{xcf}" "{xcf}"))
'''


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cols', type=int, nargs=2, default=(6, 60), metavar=('FIRST', 'LAST'))
    ap.add_argument('--out', type=Path, default=ROOT / 'canvas' / 'near_world.xcf')
    ap.add_argument('--force', action='store_true', help='overwrite an existing canvas')
    a = ap.parse_args()
    out = a.out.resolve()
    if out.exists() and not a.force:
        ap.error(f'{out} exists and may hold your drawings; use --force to overwrite it')
    out.parent.mkdir(parents=True, exist_ok=True)

    first, last = a.cols
    canvas = np.empty((HEIGHT, (last - first + 1) * N, 3), np.uint8)

    def put(c):
        canvas[:, (c - first) * N:(c - first + 1) * N] = column(c)
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(put, range(first, last + 1)))
    print(f'canvas {canvas.shape[1]} x {HEIGHT} px, columns {first}-{last}, rows {ROW0}-{ROW1 - 1}')

    with tempfile.TemporaryDirectory() as tmp:
        png, part = f'{tmp}/canvas.png', out.with_name(out.stem + '.part.xcf')
        Image.fromarray(canvas).save(png, compress_level=1)
        del canvas
        try:
            # a separate quit command, so that GIMP also closes after an error
            subprocess.run(['gimp', '-n', '-i', '-d', '-f',
                            '-b', SCRIPT.format(png=png, xcf=part, first=first),
                            '-b', '(gimp-quit 0)'],
                           check=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
            if not part.exists():
                raise SystemExit('GIMP did not write the file')
            part.replace(out)
        finally:
            part.unlink(missing_ok=True)
    print(f'{out}  {out.stat().st_size / 2**30:.2f} GB')


if __name__ == '__main__':
    main()
