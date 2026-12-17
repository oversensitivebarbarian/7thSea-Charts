#!/usr/bin/env python3
"""
Make a GIMP canvas with coastlines and colours taken straight from
RESOURCES/AGA60001MAP.png, which is finer than the masks made from Terra.png.
Théah comes from an even finer map of its own, see theah.py; the ground of Ifri,
some islands and lakes, and Numa from another one, see ifri.py; Aztlan
from two more, see newworld.py and, for the north, woven.py;
the ground from Persis to Fuso and Kammerra from one more and from AGA, see khitai.py:

  python3 scripts/make_aga_canvas.py                        # → canvas/near_aga.xcf
  python3 scripts/make_aga_canvas.py --preview 22 9 3 x.png # columns 22-24, rows 9-11

Same size and scale as near_world.xcf, so cut_canvas.py cuts it as well.
Layers, bottom to top: "background" (sea and the white edge of the world),
"land" (ground colours, coastline), "graphics", "labels". The first two are
locked. No labels or icons are copied from AGA. Takes a few minutes, 10 GB RAM.
"""
import argparse
import subprocess
import tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as nd

from aga_ground import PALETTE, classify
from common import ROOT, N, COLS, ROWS, far_mosaic
from make_canvas import HEIGHT, tile_y
from ifri import Ifri
import khitai
from newworld import NewWorld
from theah import Theah
from woven import Woven
from render_near import CREAM, GRAIN, HALO, OUTLINE, PAPER

Image.MAX_IMAGE_PIXELS = None

# Terra.png px = AGA px * scale + offset, fitted by matching the two coastlines
TERRA = (8192, 4096)
SCALE = (0.6051843747929886, 0.605032420177322)
SHIFT = (721.756026585602, 645.1987243078561)

# x0, y0, x1, y1 in AGA px: here scraps of shallow sea are left around the islands
SEA_SCRAPS = (1230, 1630, 1530, 1870)

# the same for lakes of Nahuacan, where FAR has no colour of water
PALE_LAKES = (690, 1225, 960, 1640)

SCRIBBLE = (350, 1090, 566, 1216)       # a hand-drawn line west of Nahuacan

COAST_BLUR = .65     # AGA px; hides the pixel steps, more would close narrow straits
MIN_ISLAND = 12      # AGA px; smaller specks are dirt
MIN_HILLS  = 110     # px at 1/Q size
PAD        = 24      # canvas px around a block, for coastlines
Q          = 4       # ground colours are worked out at 1/Q of the AGA size


def land_mask(rgb):
    """Clean land mask: no dirt in the sea, no holes left by white lettering."""
    land = ~(rgb > 245).all(-1)

    x0, y0, x1, y1 = SEA_SCRAPS          # keep only what has a drawn coastline
    box  = np.s_[y0:y1, x0:x1]
    ring = nd.binary_closing(land[box] & (rgb[box].mean(-1) < 125), np.ones((3, 3)))
    solid = nd.binary_fill_holes(ring)
    warm = land[box] & (rgb[box][..., 0].astype(int) >= rgb[box][..., 1].astype(int) - 8)
    land[box] = solid | nd.binary_opening(warm, np.ones((3, 3)))

    label, _ = nd.label(land)
    size = np.bincount(label.ravel())
    size[0] = 0
    land = size[label] >= MIN_ISLAND

    # a hole is a lake only if the hand-cleaned Terra.png has water there too
    h, w  = land.shape
    terra = np.asarray(Image.open(ROOT / 'Terra.png').convert('L')) > 128
    ty = ((np.arange(h) + .5) * SCALE[1] + SHIFT[1]).astype(int).clip(0, TERRA[1] - 1)
    tx = ((np.arange(w) + .5) * SCALE[0] + SHIFT[0]).astype(int).clip(0, TERRA[0] - 1)
    label, _ = nd.label(~land)
    size  = np.bincount(label.ravel())
    water = np.bincount(label.ravel(), ~terra[np.ix_(ty, tx)].ravel())
    lake  = (size >= 5) & (water > .5 * size) | (size >= 2000)
    lake[0] = False
    return ~lake[label]


def ground(rgb, land):
    """RGBA ground colours at 1/Q size, reaching right up to the coast."""
    r, g, b = (rgb[..., i].astype(int) for i in range(3))
    hand  = (r - g > 110) & (r - b > 110) | nd.binary_opening(r + g + b < 30, np.ones((6, 6)))
    coast = land & ~nd.binary_erosion(land, iterations=4, border_value=1)
    good  = land & ~nd.binary_dilation(hand, iterations=3) & ~(coast & (r + g + b < 330))
    h, w  = (s // Q * Q for s in land.shape)

    def shrink(a):
        return a[:h, :w].astype(np.float32).reshape(h // Q, Q, w // Q, Q).mean((1, 3))
    n     = shrink(good)
    small = np.dstack([shrink(rgb[..., i] * good) / np.maximum(n, 1e-6) for i in range(3)])
    near  = nd.distance_transform_edt(n < .3, return_distances=False, return_indices=True)
    small = small[tuple(near)]           # the sea takes the colour of the nearest land
    # the median removes labels and icons, the blur evens out the paper
    smooth = [nd.gaussian_filter(nd.median_filter(small[..., i], size=9), 2.5) for i in range(3)]

    rgb_, weight = np.zeros((*n.shape, 3), np.float32), np.zeros(n.shape, np.float32)
    for name, m in classify(*smooth).items():
        m = nd.binary_opening(m, iterations=2)
        if name in ('brown', 'grey'):    # small dark spots are town names, not mountains
            label, _ = nd.label(m)
            size = np.bincount(label.ravel())
            size[0] = 0
            m = size[label] >= MIN_HILLS
        p = nd.gaussian_filter(m.astype(np.float32), 2.2)
        rgb_   += p[..., None] * np.array(PALETTE[name], np.float32)
        weight += p
    return np.dstack([rgb_ * .9, weight * .9 * 255]).astype(np.float32)   # premultiplied


def prepare():
    global COAST, GROUND, SEA, DIST, THEAH, IFRI, AZTLAN, WOVEN, KHITAI
    rgb   = np.asarray(Image.open(ROOT / 'RESOURCES/AGA60001MAP.png').convert('RGB'))
    land  = land_mask(rgb)
    x0, y0, x1, y1 = SCRIBBLE
    land[y0:y1, x0:x1] = False
    land, rivers_ = khitai.rivers(rgb, land)
    KHITAI = khitai.Khitai(rgb, land)
    COAST = nd.spline_filter(nd.gaussian_filter(land.astype(np.float32), COAST_BLUR), output=np.float32)
    GROUND = ground(rgb, land)
    DIST  = np.where(land, nd.distance_transform_edt(land) - .5, .5 - nd.distance_transform_edt(~land))
    DIST  = nd.gaussian_filter(DIST.astype(np.float32), .8).clip(-80, 80)
    THEAH = Theah()
    IFRI  = Ifri(land)
    AZTLAN = NewWorld(land)
    WOVEN  = Woven()
    sea   = far_mosaic('far', 'water_tint').copy()
    h, w  = sea.shape[:2]
    to_sea = lambda x, y: (int((x * SCALE[0] + SHIFT[0]) / TERRA[0] * w), int((y * SCALE[1] + SHIFT[1]) / TERRA[1] * h))
    (x0, y0), (x1, y1) = to_sea(*PALE_LAKES[:2]), to_sea(*PALE_LAKES[2:])
    x, y  = to_sea(1500, 2000)           # open water in the Atabean Sea
    blue  = np.median(sea[y - 20:y + 20, x - 20:x + 20], axis=(0, 1))
    sea[y0:y1, x0:x1] = blue
    # the blur removes the steps between FAR maps; the map is wide enough not to wrap
    SEA   = np.dstack([nd.gaussian_filter(sea[..., i], 14, mode=('nearest', 'wrap')) for i in range(4)])
    inner = WOVEN.inland(land.shape)     # lakes of the north were pale as well
    at    = np.meshgrid(((np.arange(h) + .5) / h * TERRA[1] - SHIFT[1]) / SCALE[1] - .5,
                        ((np.arange(w) + .5) / w * TERRA[0] - SHIFT[0]) / SCALE[0] - .5, indexing='ij')
    x0, y0 = khitai.WINDOW[:2]           # and so are some rivers of Khitai
    box   = np.s_[y0:y0 + rivers_.shape[0], x0:x0 + rivers_.shape[1]]
    inner[box] = np.maximum(inner[box], (nd.gaussian_filter((nd.distance_transform_edt(~rivers_) < 9)
                                                           .astype(np.float32), 3)))
    inner = nd.map_coordinates(inner, at, order=1, mode='constant')[..., None]
    SEA   = (SEA * (1 - inner) + blue * inner).astype(np.float32)
    return land


def sample(layer, y, x):
    yy, xx = np.meshgrid(y, x, indexing='ij')
    return np.dstack([nd.map_coordinates(layer[..., i], [yy, xx], order=1, mode='nearest')
                      for i in range(layer.shape[2])])


def block(job):
    """Canvas block: RGB sea and RGBA land. y0, x0, h in px, x0 from column 0."""
    y0, x0, h, w = job
    y  = tile_y(np.arange(y0 - PAD, y0 + h + PAD) + .5) / ROWS          # 0…1 of the world
    x  = (np.arange(x0 - PAD, x0 + w + PAD) + .5) / (COLS * N)
    ay = (y * TERRA[1] - SHIFT[1]) / SCALE[1] - .5
    ax = (x * TERRA[0] - SHIFT[0]) / SCALE[0] - .5
    cut = np.s_[PAD:-PAD]

    grain = GRAIN[np.ix_(np.arange(y0, y0 + h) % N, np.arange(x0, x0 + w) % N)]
    tint  = sample(SEA, y[cut] * SEA.shape[0] - .5, x[cut] * SEA.shape[1] - .5)
    sea   = (255 - tint[..., 3:] + tint[..., :3]) * PAPER / 255 * (1 + .02 * grain)
    sea   = sea.clip(0, 255).astype(np.uint8)

    i0, i1 = int(ay[0]) - 3, int(ay[-1]) + 4
    j0, j1 = int(ax[0]) - 3, int(ax[-1]) + 4
    if i1 <= 0 or j1 <= 0 or i0 >= COAST.shape[0] or j0 >= COAST.shape[1]:
        return job, sea, None
    L = nd.map_coordinates(COAST, np.meshgrid(ay, ax, indexing='ij'), order=3, mode='nearest',
                           prefilter=False) > .5
    # Théah and Aztlan come from finer maps; on the border one coast turns into the other
    finer = [m.at(ay, ax) for m in (THEAH, WOVEN, AZTLAN) if m.touches(ay, ax)]
    finer = [f for f in finer if f]
    if finer:
        both = nd.map_coordinates(DIST, np.meshgrid(ay, ax, indexing='ij'), order=1, mode='nearest')
        for w_, dist, *_ in finer:
            w_, dist = w_[..., 0], dist[..., 0]
            both = both * (1 - w_) + dist.clip(-80, 80) * w_
            L = np.where(w_ > 0, both > 0, L)
    if IFRI.touches(ay, ax):
        L = IFRI.coast(ay, ax, L)
    if not L.any():
        return job, sea, None
    d = np.where(L, nd.distance_transform_edt(L), nd.distance_transform_edt(~L)) if not L.all() \
        else np.full(L.shape, 99.)
    m = nd.gaussian_filter(L.astype(np.float32), .7)
    d, m, L = (a[cut, cut, None] for a in (d, m, L))

    tint  = sample(GROUND, (ay[cut] + .5) / Q - .5, (ax[cut] + .5) / Q - .5)
    if KHITAI.touches(ay, ax):
        tint = KHITAI.paint(ay[cut], ax[cut], tint)
    for *_, colour, w_ in finer:
        tint = tint * (1 - w_[cut, cut]) + colour[cut, cut]
    if IFRI.touches(ay, ax):
        tint = IFRI.paint(ay[cut], ax[cut], tint)
    earth = (CREAM * (1 - tint[..., 3:] / 255) + tint[..., :3]) * (1 + .035 * grain)
    halo  = np.where(L, 0, np.clip(1 - d / 14, 0, 1) * .35)
    line  = np.clip(1 - np.abs(d - .5) / 2.2, 0, 1) * .85
    # halo, land and outline laid over each other, premultiplied
    alpha = halo * (1 - m) + m
    col   = HALO * halo * (1 - m) + earth * m
    alpha, col = alpha * (1 - line) + line, col * (1 - line) + OUTLINE * line
    rgb   = col / np.maximum(alpha, 1e-6)
    out   = np.dstack([rgb, alpha * 255]).round().clip(0, 255).astype(np.uint8)
    out[out[..., 3] == 0] = 0
    return job, sea, out


def paint(first, last, y0, y1, folder):
    """Render columns first…last, canvas rows y0…y1, into two arrays on disk."""
    w   = (last - first + 1) * N
    sea  = np.lib.format.open_memmap(f'{folder}/sea.npy', 'w+', np.uint8, (y1 - y0, w, 3))
    land = np.lib.format.open_memmap(f'{folder}/land.npy', 'w+', np.uint8, (y1 - y0, w, 4))
    jobs = [(y, c * N, min(N, y1 - y), N) for y in range(y0, y1, N) for c in range(first, last + 1)]
    with Pool(12) as p:
        for k, ((y, x, h, w_), s, l) in enumerate(p.imap_unordered(block, jobs), 1):
            at = np.s_[y - y0:y - y0 + h, x - first * N:x - first * N + w_]
            sea[at] = s
            if l is not None:
                land[at] = l
            if k % 200 == 0 or k == len(jobs):
                print(f'  {k}/{len(jobs)}', flush=True)
    return sea, land


SCRIPT = '''
(let* ((image (car (gimp-file-load RUN-NONINTERACTIVE "{tmp}/sea.png" "sea")))
       (w (car (gimp-image-width image))) (h (car (gimp-image-height image)))
       (bg (car (gimp-image-get-active-layer image)))
       (land (car (gimp-file-load-layer RUN-NONINTERACTIVE image "{tmp}/land.png")))
       (lock (lambda (l)
               (gimp-item-set-lock-content l TRUE)
               (gimp-item-set-lock-position l TRUE)))
       (add (lambda (name)
              (let ((l (car (gimp-layer-new image w h RGBA-IMAGE name 100 LAYER-MODE-NORMAL))))
                (gimp-image-insert-layer image l 0 0)
                (gimp-drawable-fill l FILL-TRANSPARENT)))))
  (gimp-image-undo-disable image)
  (gimp-image-insert-layer image land 0 0)
  (gimp-item-set-name bg "background")
  (gimp-item-set-name land "land")
  (lock bg) (lock land)
  (add "graphics") (add "labels")
  (gimp-image-set-active-layer image (car (gimp-image-get-layer-by-name image "graphics")))
  (gimp-image-attach-parasite image (list "near-first-col" 1 "{first}"))
  (gimp-xcf-save 0 image bg "{xcf}" "{xcf}"))
'''


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cols', type=int, nargs=2, default=(6, 60), metavar=('FIRST', 'LAST'))
    ap.add_argument('--out', type=Path, default=ROOT / 'canvas' / 'near_aga.xcf')
    ap.add_argument('--force', action='store_true', help='overwrite an existing canvas')
    ap.add_argument('--preview', nargs=4, metavar=('COL', 'ROW', 'COUNT', 'PNG'),
                    help='only save a picture of COUNT x COUNT tiles')
    a = ap.parse_args()
    out = a.out.resolve()
    if not a.preview and out.exists() and not a.force:
        ap.error(f'{out} exists and may hold your drawings; use --force to overwrite it')
    prepare()

    with tempfile.TemporaryDirectory() as tmp:
        if a.preview:
            from make_canvas import canvas_y
            c, r, n = map(int, a.preview[:3])
            y0, y1 = (int(v) for v in np.clip(canvas_y(np.array([r, r + n])), 0, HEIGHT))
            sea, land = paint(c, c + n - 1, y0, y1, tmp)
            im = Image.fromarray(np.asarray(sea)).convert('RGBA')
            im.alpha_composite(Image.fromarray(np.asarray(land)))
            im.convert('RGB').save(a.preview[3])
            return
        sea, land = paint(*a.cols, 0, HEIGHT, tmp)
        print('saving layers', flush=True)
        for name, layer in (('sea', sea), ('land', land)):
            Image.fromarray(np.asarray(layer)).save(f'{tmp}/{name}.png', compress_level=1)
        del sea, land, layer
        for f in Path(tmp).glob('*.npy'):
            f.unlink()

        out.parent.mkdir(parents=True, exist_ok=True)
        part, rc = out.with_name(out.stem + '.part.xcf'), Path(tmp) / 'gimprc'
        rc.write_text('(tile-cache-size 8G)\n')
        try:
            run = subprocess.run(['gimp', '-n', '-i', '-d', '-f', '--gimprc', str(rc),
                                  '-b', SCRIPT.format(tmp=tmp, xcf=part, first=a.cols[0]),
                                  '-b', '(gimp-quit 0)'],
                                 stdin=subprocess.DEVNULL, capture_output=True, text=True)
            if not part.exists():
                raise SystemExit('GIMP failed:\n' + (run.stdout + run.stderr)[-1500:])
            part.replace(out)
        finally:
            part.unlink(missing_ok=True)
    print(f'{out}  {out.stat().st_size / 2**30:.2f} GB')


if __name__ == '__main__':
    main()
