#!/usr/bin/env python3
"""
Put the road network on a monochrome NEAR canvas as a new layer "roads", in place of the old one:

  python3 scripts/add_roads.py canvas/monochrome.xcf [--above-trees]

scripts/roads.json has "connections", the pairs of cities joined by a road on the maps of RESOURCES, "added",
the ways made up for cities that have none there (each leads to the nearest city or joins the nearest road
over land, then written as "A – B"), and "lines", the whole network in px of the near canvas, cut at cities
and junctions. Every line leads to a city or to a junction with other lines. A name that occurs twice in
cities.json is NAME#2 the second time.
It lies right below the trees, so that roads show through between them; with --above-trees right above them.
All other layers stay as they are. Width grows towards the poles, as with rivers.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cairo
import numpy as np
from PIL import Image
from scipy import ndimage as nd

from add_cities import HERE, WIDTH, stretch
from make_canvas import HEIGHT

# colour, width at the equator in px, opacity: the dark edge, then the light middle
STROKES = [((88, 63, 30), 9.5, .6), ((242, 225, 184), 5.6, .95)]
STEP, PAD = 1024, 40


def stroke(lines, x0, y0, w, h, wide):
    surface = cairo.ImageSurface(cairo.FORMAT_A8, w, h)
    ctx = cairo.Context(surface)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.set_line_join(cairo.LINE_JOIN_ROUND)
    ctx.set_line_width(wide * stretch(y0 + h / 2))
    for c in lines:
        ctx.move_to(*(c[0] - (x0, y0)))
        for p in c[1:]:
            ctx.line_to(*(p - (x0, y0)))
    ctx.stroke()                                          # all at once: no seams where lines meet
    surface.flush()
    a = np.ndarray((h, surface.get_stride()), np.uint8, surface.get_data())[:, :w] / np.float32(255)
    return nd.gaussian_filter(a, .9)[..., None]


def block(lines, x0, y0, w, h):
    """Straight RGBA of one block."""
    out = np.zeros((h + 2 * PAD, w + 2 * PAD, 4), np.float32)
    for colour, wide, alpha in STROKES:
        a = stroke(lines, x0 - PAD, y0 - PAD, w + 2 * PAD, h + 2 * PAD, wide) * alpha
        out = out * (1 - a) + a * np.array([*colour, 255], np.float32) / 255
    out = out[PAD:-PAD, PAD:-PAD]
    rgb = out[..., :3] / np.maximum(out[..., 3:], 1e-6)
    out = (np.dstack([rgb, out[..., 3]]) * 255).round().clip(0, 255).astype(np.uint8)
    out[out[..., 3] == 0] = 0
    return out


def painted(lines):
    page = np.zeros((HEIGHT, WIDTH, 4), np.uint8)
    low, high = np.array([c.min(0) for c in lines]), np.array([c.max(0) for c in lines])
    for y0 in range(0, HEIGHT, 256):                       # low blocks: the width depends on y
        for x0 in range(0, WIDTH, STEP):
            w, h = min(STEP, WIDTH - x0), min(256, HEIGHT - y0)
            hit = ((high > (x0 - PAD, y0 - PAD)) & (low < (x0 + w + PAD, y0 + h + PAD))).all(1)
            if hit.any():
                page[y0:y0 + h, x0:x0 + w] = block([c for c, k in zip(lines, hit) if k], x0, y0, w, h)
    return page


SCRIPT = '''
(let* ((image (car (gimp-file-load RUN-NONINTERACTIVE "{xcf}" "{xcf}")))
       (old (car (gimp-image-get-layer-by-name image "roads")))
       (trees (car (gimp-image-get-layer-by-name image "trees")))
       (l (car (gimp-file-load-layer RUN-NONINTERACTIVE image "{tmp}/roads.png"))))
  (gimp-image-undo-disable image)
  (if (<> old -1) (gimp-image-remove-layer image old))
  (gimp-image-insert-layer image l 0 (+ {below} (car (gimp-image-get-item-position image trees))))
  (gimp-item-set-name l "roads")
  (gimp-xcf-save 0 image l "{part}" "{part}"))
'''


def main():
    above = '--above-trees' in sys.argv
    args  = [a for a in sys.argv[1:] if a != '--above-trees']
    if len(args) != 1:
        sys.exit(__doc__)
    xcf   = Path(args[0]).resolve()
    part  = xcf.with_name(xcf.stem + '.part.xcf')
    roads = json.loads((HERE / 'roads.json').read_text())
    with tempfile.TemporaryDirectory(dir=xcf.parent) as tmp:
        page = painted([np.array(c, float) for c in roads['lines']])
        Image.fromarray(page).save(f'{tmp}/roads.png', compress_level=1)
        del page
        rc = Path(tmp) / 'gimprc'
        rc.write_text('(tile-cache-size 10G)\n')
        try:
            run = subprocess.run(['gimp', '-n', '-i', '-d', '-f', '--gimprc', str(rc),
                                  '-b', SCRIPT.format(below=int(not above), tmp=tmp, xcf=xcf, part=part), '-b', '(gimp-quit 0)'],
                                 stdin=subprocess.DEVNULL, capture_output=True, text=True)
            log = run.stdout + run.stderr
            if not part.exists() or 'batch command experienced an execution error' in log:
                raise SystemExit('GIMP failed:\n' + log[-1500:])
            part.replace(xcf)
        finally:
            part.unlink(missing_ok=True)
    print(f'{xcf}  {len(roads["connections"]) + len(roads["added"])} connections')


if __name__ == '__main__':
    main()
