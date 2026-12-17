#!/usr/bin/env python3
"""
What make_monochrome.py leaves out, in the same style:

  python3 scripts/mono_world.py blank --work DIR     # white NEAR tiles beside the canvas, and both polar caps
  python3 scripts/mono_world.py far   --work DIR     # canvas/monochrome_far.xcf with fewer and larger symbols

--work is the folder filled by make_monochrome.py --work DIR.
cut_far.py cuts the FAR canvas into tiles/far. blank --out DIR writes to DIR/near and
DIR/polar_*.webp instead of tiles/; far --out FILE.xcf writes another canvas.
"""
import argparse
import tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as nd

import make_monochrome as mm
from common import COLS, FAR_COLS, FAR_ROWS, GRID, N, ROOT
from cut_canvas import squeeze, strip
from cut_far import SCALE, far_height
from make_canvas import ROW0, ROW1

Image.MAX_IMAGE_PIXELS = None
FINE  = 4                                  # FAR is painted this many times larger
F     = FAR_COLS * FINE / COLS             # that canvas against the NEAR canvas
BLEND = 2                                  # degrees, BLEND_DEG of index.html


def save(rgb, path, quality=90):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(rgb).round().clip(0, 255).astype(np.uint8)).save(path, quality=quality, method=6)


# ---------------------------------------------------------------- white paper

def blank(job):
    r, c, out = job
    y0, y1 = strip(r)
    x = np.arange(N) + (c - mm.FIRST) * N
    save(squeeze(mm.paper(np.arange(y0, y1), x), r), out / 'near' / f'{r}_{c}.webp')


def cap(seed, path):
    """Polar cap; the paper has the grain of the NEAR tiles next to it."""
    n, big = 2048, 3
    rng  = np.random.default_rng(seed)
    unit = n / 2 / np.tan(np.radians(90 - GRID['polar_lat_cap'] + BLEND))      # px per radian at the pole
    k    = unit * big / (COLS * N / 2 / np.pi) * 2                             # against the canvas at 60 degrees
    total = np.zeros((n, n), np.float32)
    for g, a in mm.GRAINS:
        # average of as many px of the canvas as fall on one px of the cap
        soft = nd.gaussian_filter(g, .5 / k * big, mode='wrap')
        at   = (np.arange(n) * big / k).astype(int) + rng.integers(0, len(g))
        total += soft[np.ix_(at % len(g), at % len(g))] * a * .62
    for s, a in ((256, .5), (768, .8), (2880, .9)):
        s = s * k / big
        m = nd.zoom(nd.gaussian_filter(rng.standard_normal((n // 4 + 1,) * 2), s / 4), n / (n // 4 + 1), order=1)[:n, :n]
        total += m / m.std() * a * 1.7 / 1.3
    save(np.array(mm.WHITE, np.float32) * (1 + total[..., None] / 100), path)


# ---------------------------------------------------------------- FAR

def shrink(work, out):
    """Land and kinds of ground of the NEAR canvas on the grid of the FAR canvas, the whole world wide."""
    mask = np.load(work / 'mask.npy', mmap_mode='r')
    w, h = FAR_COLS * FINE * N, round(mm.HEIGHT * F)
    a, b = 6 * N * F, 6 * N * F + mask.shape[1] * F                # where the canvas lies
    x0, x1 = int(np.ceil(a)), int(b)
    box  = ((x0 - a) / F, 0, (x1 - a) / F, mask.shape[0])
    im   = Image.fromarray(np.asarray(mask).view(np.uint8) * 255).resize((x1 - x0, h), Image.BOX, box=box)
    land = np.zeros((h, w), bool)
    land[:, x0:x1] = nd.gaussian_filter(np.asarray(im, np.float32), 2.2) > 112       # a simpler coast
    # no specks
    label, n = nd.label(land)
    size = np.bincount(label.ravel())
    land &= size[label] > 90
    label, n = nd.label(~land)
    size = np.bincount(label.ravel())
    land |= size[label] < 260
    np.save(out / 'mask.npy', land)
    kinds = np.load(work / 'kinds.npy').astype(np.float32)
    q = mm.Q
    gy = (np.arange(-(-h // q)) + .5) / F - .5
    gx = ((np.arange(w // q) + .5) * q / F - 6 * N) / q - .5
    np.save(out / 'kinds.npy', np.stack([
        nd.map_coordinates(nd.gaussian_filter(k, .8), np.meshgrid(gy, gx, indexing='ij'), order=1, mode='nearest')
        for k in kinds]).astype(np.float16))
    np.save(out / 'unmapped.npy', mm.unmapped(work))


def far(work, out):
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        shrink(work, tmp)
        # from here on make_monochrome paints the FAR canvas
        mm.F, mm.R, mm.TOP, mm.HEIGHT = F, mm.R * F, mm.TOP * F, round(mm.HEIGHT * F)
        curves = np.load(work / 'lines.npy', allow_pickle=True)[0]
        mm.prepare(tmp, curves, first=0, shortest=330)
        pages = mm.paint(0, FAR_COLS * FINE - 1, 0, mm.HEIGHT, tmp)

        k = FINE // SCALE
        width, height = FAR_COLS * N * SCALE, far_height()
        for i, name in enumerate(mm.LAYERS):
            small = np.zeros((height, width, pages[name].shape[2]), np.uint8)
            for y in range(0, height, 256):
                a = np.asarray(pages[name][y * k:(y + 256) * k], np.float32)
                a = np.pad(a, ((0, -len(a) % k), (0, 0), (0, 0)), mode='edge')
                if i:
                    a[..., :3] *= a[..., 3:] / 255
                a = a.reshape(len(a) // k, k, width, k, -1).mean((1, 3))
                if i:
                    a[..., :3] *= 255 / np.maximum(a[..., 3:], 1e-3)
                small[y:y + 256] = a.round().clip(0, 255)[:height - y]
            Image.fromarray(small).save(tmp / f'{i}.png', compress_level=1)
        mm.assemble(tmp, out, 0)
    print(f'{out}  {width} x {height} px  {out.stat().st_size / 2**30:.2f} GB')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('what', choices=['blank', 'far'])
    ap.add_argument('--work', type=Path, required=True)
    ap.add_argument('--out', type=Path)
    ap.add_argument('--force', action='store_true', help='overwrite an existing canvas')
    a = ap.parse_args()
    if a.out is None:
        a.out = ROOT / ('canvas/monochrome_far.xcf' if a.what == 'far' else 'tiles')
    a.out = a.out.resolve()
    if a.what == 'far' and a.out.exists() and not a.force:
        ap.error(f'{a.out} exists and may hold your drawings; use --force to overwrite it')
    if a.what == 'far':
        far(a.work, a.out)
    else:
        mm.prepare(a.work, {'rivers': [], 'roads': []})
        columns = [c for c in range(COLS) if not 6 <= c < 6 + mm.WIDTH // N]
        jobs = [(r, c, a.out) for r in range(ROW0, ROW1) for c in columns]
        with Pool(12) as p:
            p.map(blank, jobs, chunksize=4)
        cap(21, a.out / 'polar_n.webp')
        cap(22, a.out / 'polar_s.webp')
        print(len(jobs), 'tiles and 2 caps →', a.out)
