#!/usr/bin/env python3
"""
Cut the GIMP canvas of the FAR view (see mono_world.py) into the 32 tiles of tiles/far:

  python3 scripts/cut_far.py                        # canvas/monochrome_far.xcf → tiles/far
  python3 scripts/cut_far.py canvas/other.xcf --out /tmp/far

All visible layers are merged. Save the canvas in GIMP first; this script only
reads it. Like the NEAR canvas it is a Mercator map from 60 N to 60 S, here of the
whole world and with SCALE px for one px of a tile. What lies beyond, under the
polar caps, is left as it is in the tiles.
"""
import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from common import COLS, FAR_COLS, FAR_ROWS, N, ROOT
from make_canvas import DEG, HEIGHT, ROW0, ROW1, canvas_y

Image.MAX_IMAGE_PIXELS = None
SCALE = 2
RATIO = FAR_COLS * SCALE / COLS            # this canvas against the NEAR canvas

SCRIPT = '''
(let* ((image (car (gimp-file-load RUN-NONINTERACTIVE "{xcf}" "{xcf}"))))
  (gimp-image-undo-disable image)
  (let ((l (car (gimp-image-flatten image))))
    (file-png-save RUN-NONINTERACTIVE image l "{png}" "{png}" 0 1 0 0 0 0 0)))
'''


def far_height():
    return round(HEIGHT * RATIO)


def export(xcf, tmp):
    """The visible layers of the canvas as one RGB array."""
    png, rc = Path(tmp) / 'far.png', Path(tmp) / 'gimprc'
    rc.write_text('(tile-cache-size 8G)\n')
    run = subprocess.run(['gimp', '-n', '-i', '-d', '-f', '--gimprc', str(rc),
                          '-b', SCRIPT.format(xcf=xcf, png=png), '-b', '(gimp-quit 0)'],
                         text=True, capture_output=True, stdin=subprocess.DEVNULL)
    if not png.exists():
        raise SystemExit('GIMP failed:\n' + (run.stdout + run.stderr)[-1500:])
    return np.asarray(Image.open(png).convert('RGB'))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('canvas', type=Path, nargs='?', default=ROOT / 'canvas' / 'monochrome_far.xcf')
    ap.add_argument('--out', type=Path, default=ROOT / 'tiles' / 'far')
    ap.add_argument('--webp-quality', type=int, default=90)
    a = ap.parse_args()
    if not a.canvas.exists():
        ap.error(f'{a.canvas} does not exist')
    with tempfile.TemporaryDirectory() as tmp:
        canvas = export(a.canvas.resolve(), tmp)
    size = (far_height(), FAR_COLS * N * SCALE)
    if canvas.shape[:2] != size:
        raise SystemExit(f'The canvas is not {size[1]} x {size[0]} px: was it cropped or scaled, or is it a NEAR canvas?')

    # every row of the tiles is the average of the canvas rows it covers
    rows  = FAR_ROWS * N
    edges = np.clip(canvas_y(np.clip(np.arange(rows + 1) / rows * 180 / DEG, ROW0, ROW1)) * RATIO, 0, size[0])
    step  = np.diff(edges)
    total = np.zeros((size[0] + 1, FAR_COLS * N, 3))
    total[1:] = canvas.reshape(size[0], FAR_COLS * N, SCALE, 3).mean(2, dtype=np.float32).cumsum(0, dtype=np.float64)
    i  = np.minimum(edges.astype(int), size[0] - 1)
    f  = (edges - i)[:, None, None]
    at = total[i] * (1 - f) + total[i + 1] * f
    a.out.mkdir(parents=True, exist_ok=True)
    for r in range(FAR_ROWS):
        part = slice(r * N, (r + 1) * N)
        ok   = step[part] > .01
        new  = np.diff(at[r * N:(r + 1) * N + 1], axis=0)[ok] / step[part][ok][:, None, None]
        for c in range(FAR_COLS):
            name = f'{r}_{c}.webp'
            tile = np.array(Image.open(ROOT / 'tiles' / 'far' / name).convert('RGB').resize((N, N)))
            tile[ok] = new[:, c * N:(c + 1) * N].round().clip(0, 255)
            Image.fromarray(tile).save(a.out / name, quality=a.webp_quality, method=6)
    print(f'{FAR_ROWS * FAR_COLS} tiles → {a.out}')


if __name__ == '__main__':
    main()
