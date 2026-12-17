#!/usr/bin/env python3
"""
Put the rivers on a monochrome canvas as a new layer "rivers", in place of the old one:

  python3 scripts/add_rivers.py canvas/monochrome.xcf               # NEAR: all of them
  python3 scripts/add_rivers.py --far canvas/monochrome_far.xcf     # FAR: the long ones

scripts/rivers.json has "rivers", each a line in px of the near canvas from its spring to its mouth (in the sea,
in a lake or on another river), the width at each point in px at the equator, which grows with the water gathered
on the way, and whether FAR shows it; and "channel", the lower course of the Szabla at Memel: rows
[y, x from, x to) of water that the land of make_monochrome.py lacks. The channel is cut out of the layer "land",
with the same inked banks as any coast, and gets the water of a wide river on "shallows".
All other layers stay as they are.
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

from add_cities import FIRST, HERE, WIDTH, stretch
from common import COLS, FAR_COLS, N
from cut_far import RATIO, far_height
from make_canvas import HEIGHT
from make_monochrome import INK, RIVER, RIVER_DEEP, SHALLOW

Image.MAX_IMAGE_PIXELS = None
ALPHA     = .85
FAR_WIDTH = .4 / RATIO       # a river is so many times wider on FAR than one drawn to scale
STEP, PAD = 1024, 40


def curves(rivers, far):
    """[(points, widths)] in px of the canvas, the widths already stretched towards the poles."""
    out = []
    for r in rivers:
        if far and not r['far']:
            continue
        p, w = np.array(r['line'], float), np.array(r['width'], float)
        w = w * np.array([float(stretch(y)) for y in p[:, 1]])
        if far:
            p, w = (p + (FIRST * N, 0)) * RATIO, np.maximum(w * RATIO * FAR_WIDTH, 1.5)
        out.append((p, w))
    return out


def block(lines, x0, y0, w, h):
    """Opacity of one block."""
    w, h, x0, y0 = w + 2 * PAD, h + 2 * PAD, x0 - PAD, y0 - PAD
    surface = cairo.ImageSurface(cairo.FORMAT_A8, w, h)
    ctx = cairo.Context(surface)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    for p, wide in lines:
        q = p - (x0, y0)
        near = ((q > -PAD) & (q < (w + PAD, h + PAD))).all(1)
        for i in np.nonzero(near[:-1] | near[1:])[0]:
            # halves of the way to the points beside it, bent at the point itself
            ctx.set_line_width((wide[i] + wide[i + 1]) / 2)
            a, b = (q[max(i - 1, 0)] + q[i]) / 2 if i else q[0], (q[i] + q[i + 1]) / 2
            ctx.move_to(*a)
            ctx.curve_to(*(a + (q[i] - a) * 2 / 3), *(b + (q[i] - b) * 2 / 3), *b)
            if i == len(q) - 2:
                ctx.line_to(*q[-1])
            ctx.stroke()
    surface.flush()
    a = np.ndarray((h, surface.get_stride()), np.uint8, surface.get_data())[:, :w] / np.float32(255)
    return nd.gaussian_filter(a, .7)[PAD:-PAD, PAD:-PAD]


def painted(lines, land):
    """The layer; nothing of it on water. land = opacity of the land."""
    high, wide = land.shape
    page = np.zeros((high, wide, 4), np.uint8)
    lo, hi = np.array([p.min(0) for p, _ in lines]), np.array([p.max(0) for p, _ in lines])
    for y0 in range(0, high, 256):
        for x0 in range(0, wide, STEP):
            w, h = min(STEP, wide - x0), min(256, high - y0)
            hit = ((hi > (x0 - PAD, y0 - PAD)) & (lo < (x0 + w + PAD, y0 + h + PAD))).all(1)
            if hit.any():
                a = block([c for c, k in zip(lines, hit) if k], x0, y0, w, h)
                a = (a * ALPHA * land[y0:y0 + h, x0:x0 + w]).round().astype(np.uint8)
                page[y0:y0 + h, x0:x0 + w] = np.where(a[..., None] > 0, np.dstack([*(np.full_like(a, v) for v in RIVER), a]), 0)
    return page


def edges(land):
    """Distance to the coast inside and outside of the land."""
    return (nd.distance_transform_edt(m)[..., None].astype(np.float32) for m in (land, ~land))


def carve(land, shallows, cut, s, k):
    """
    Parts of the layers land and shallows (RGBA) with the water `cut` taken out, drawn as in block() of
    make_monochrome.py. s = stretch of the map there, k = scale of the strokes.
    """
    def ink(inside, outside):
        d = inside - outside
        return 1 - (1 - np.exp(-((d - 1) / (2.5 * s * k)) ** 2) * .88) * (1 - np.exp(-np.abs(d) / (6 * s * k)) * .28)

    before = land[..., 3] > 127
    after  = before & ~cut
    in0, out0 = edges(before)
    in1, out1 = edges(after)
    i0, i1 = ink(in0, out0), ink(in1, out1)
    gap    = nd.distance_transform_edt(~cut)[..., None]
    dark   = np.array(INK, np.float32) / 255

    old   = land.astype(np.float32) / 255
    more  = ((i1 - i0) / (1 - i0 + 1e-3)).clip(0, 1)                     # ink that the new bank adds
    shade = 1 - .16 * (np.exp(-in1 / (16 * s * k)) - np.exp(-in0 / (16 * s * k))).clip(0, 1)
    earth = np.dstack([old[..., :3] * shade * (1 - more) + dark * more, np.ones(cut.shape, np.float32)])
    water = np.dstack([np.broadcast_to(dark, earth[..., :3].shape), i1])
    new   = np.where((gap < 45 * s * k) & ((i1 > i0 - .02) | cut[..., None]), np.where(after[..., None], earth, water), old)

    among = nd.gaussian_filter(after.astype(np.float32), 52 * s * k)[..., None]
    deep  = np.interp(among, (.52, .74), (0, .8))
    wash  = np.clip(1 - out1 / (95 * s * k), 0, 1) ** 1.4 * .85 * (1 - deep)
    a     = wash * (1 - deep) + deep
    rgb   = wash * (1 - deep) * np.array(SHALLOW) / 255 + deep * np.array(RIVER_DEEP) / 255
    t     = nd.gaussian_filter((gap[..., 0] < 30 * s * k).astype(np.float32), 8 * k)[..., None] * (in1 <= 4)
    o     = shallows.astype(np.float32) / 255
    alpha = o[..., 3:] * (1 - t) + a * t
    rgb   = (o[..., :3] * o[..., 3:] * (1 - t) + rgb * t) / np.maximum(alpha, 1e-4)
    return [(v * 255).round().clip(0, 255).astype(np.uint8) for v in (new, np.concatenate([rgb, alpha], -1))]


def channel(runs, far):
    """Box of the canvas around the channel and the mask of its water in there."""
    runs = np.array(runs)
    y0, y1, x0, x1 = runs[:, 0].min(), runs[:, 0].max() + 1, runs[:, 1].min(), runs[:, 2].max()
    mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
    for y, a, b in runs:
        mask[y - y0, a - x0:b - x0] = 255
    if far:
        # 1 px wider on each side, or the ink of the banks fills it
        fx0, fx1, fy0, fy1 = ((v * RATIO) for v in (x0 + FIRST * N, x1 + FIRST * N, y0, y1))
        box  = [int(fx0), int(fy0), int(fx1) + 1, int(fy1) + 1]
        size = (box[2] - box[0], box[3] - box[1])
        mask = Image.fromarray(mask).transform(size, Image.AFFINE, (1 / RATIO, 0, (box[0] - fx0) / RATIO,
                                                                   0, 1 / RATIO, (box[1] - fy0) / RATIO), Image.BILINEAR)
        mask, x0, y0 = np.asarray(mask), box[0], box[1]
    pad  = 100 if far else 400
    mask = np.pad(mask > 127, pad)
    if far:
        mask = nd.binary_dilation(mask)
    return (int(x0) - pad, int(y0) - pad), mask


EXPORT = '''
(let* ((image (car (gimp-file-load RUN-NONINTERACTIVE "{xcf}" "{xcf}"))))
  (gimp-image-undo-disable image)
  (for-each (lambda (n)
      (file-png-save2 RUN-NONINTERACTIVE image (car (gimp-image-get-layer-by-name image n))
                      (string-append "{tmp}/old_" n ".png") "" 0 1 0 0 0 0 0 0 0))
    '("land" "shallows")))
'''
SCRIPT = '''
(let* ((image (car (gimp-file-load RUN-NONINTERACTIVE "{xcf}" "{xcf}")))
       (old (car (gimp-image-get-layer-by-name image "rivers")))
       (l (car (gimp-file-load-layer RUN-NONINTERACTIVE image "{tmp}/rivers.png"))))
  (gimp-image-undo-disable image)
  (if (<> old -1) (gimp-image-remove-layer image old))
  (gimp-image-insert-layer image l 0 (car (gimp-image-get-item-position image (car (gimp-image-get-layer-by-name image "land")))))
  (gimp-item-set-name l "rivers")
  (for-each (lambda (n)
      (let ((under (car (gimp-image-get-layer-by-name image n)))
            (patch (car (gimp-file-load-layer RUN-NONINTERACTIVE image (string-append "{tmp}/" n ".png")))))
        (gimp-item-set-lock-content under FALSE)
        (gimp-item-set-lock-position under FALSE)
        (gimp-image-select-rectangle image CHANNEL-OP-REPLACE {x} {y} {w} {h})
        (gimp-drawable-edit-clear under)
        (gimp-selection-none image)
        (gimp-image-insert-layer image patch 0 (car (gimp-image-get-item-position image under)))
        (gimp-layer-set-offsets patch {x} {y})
        (let ((m (car (gimp-image-merge-down image patch CLIP-TO-BOTTOM-LAYER))))
          (gimp-item-set-name m n)
          (gimp-item-set-lock-content m TRUE)
          (gimp-item-set-lock-position m TRUE))))
    '({patches}))
  (gimp-image-set-active-layer image l)
  (gimp-xcf-save 0 image l "{part}" "{part}"))
'''


def gimp(tmp, script, result):
    rc = Path(tmp) / 'gimprc'
    rc.write_text('(tile-cache-size 10G)\n')
    run = subprocess.run(['gimp', '-n', '-i', '-d', '-f', '--gimprc', str(rc), '-b', script, '-b', '(gimp-quit 0)'],
                         stdin=subprocess.DEVNULL, capture_output=True, text=True)
    log = run.stdout + run.stderr
    if not result.exists() or 'batch command experienced an execution error' in log:
        raise SystemExit('GIMP failed:\n' + log[-1500:])


def main():
    far  = '--far' in sys.argv
    args = [a for a in sys.argv[1:] if a != '--far']
    if len(args) != 1:
        sys.exit(__doc__)
    xcf  = Path(args[0]).resolve()
    part = xcf.with_name(xcf.stem + '.part.xcf')
    data = json.loads((HERE / 'rivers.json').read_text())
    size = (FAR_COLS * N * round(RATIO * COLS / FAR_COLS), far_height()) if far else (WIDTH, HEIGHT)
    with tempfile.TemporaryDirectory(dir=xcf.parent) as tmp:
        gimp(tmp, EXPORT.format(tmp=tmp, xcf=xcf), Path(tmp) / 'old_shallows.png')
        land = Image.open(f'{tmp}/old_land.png')
        if land.size != size:
            raise SystemExit(f'{xcf} is {land.size}, not {size}: is it a {"FAR" if far else "NEAR"} canvas?')
        alpha = np.asarray(land.getchannel('A')).copy()
        (x, y), cut = channel(data['channel'], far)
        h, w = cut.shape
        box, patches = np.s_[y:y + h, x:x + w], ''
        if (alpha[box][cut] > 250).mean() > .2:            # not cut out yet
            old = [np.asarray(Image.open(f'{tmp}/old_{n}.png').crop((x, y, x + w, y + h))) for n in ('land', 'shallows')]
            # in the middle of the channel: the stretch changes little along it
            for n, p in zip(('land', 'shallows'), carve(*old, cut, float(stretch((y + h / 2) / (RATIO if far else 1))), .5 if far else 1)):
                Image.fromarray(p).save(f'{tmp}/{n}.png')
                if n == 'land':
                    alpha[box] = p[..., 3]
            patches = '"land" "shallows"'
        lines = curves(data['rivers'], far)
        page  = painted(lines, ((alpha / np.float32(255) - .5) * 2).clip(0, 1) * 255)
        Image.fromarray(page).save(f'{tmp}/rivers.png', compress_level=1)
        del page, alpha
        try:
            gimp(tmp, SCRIPT.format(tmp=tmp, xcf=xcf, part=part, x=x, y=y, w=w, h=h, patches=patches), part)
            part.replace(xcf)
        finally:
            part.unlink(missing_ok=True)
    print(f'{xcf}  {len(lines)} rivers' + (', channel of the Szabla' if patches else ''))


if __name__ == '__main__':
    main()
