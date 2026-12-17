#!/usr/bin/env python3
"""
Cut the GIMP canvas (see make_canvas.py) back into NEAR tiles:

  python3 scripts/cut_canvas.py                       # canvas/near_world.xcf → tiles/near
  python3 scripts/cut_canvas.py canvas/other.xcf
  python3 scripts/cut_canvas.py --out /tmp/near       # only write the changed tiles there
  python3 scripts/cut_canvas.py --low-res-only        # no canvas: make tiles/low-res anew from tiles/near

Each tile is squeezed back from the canvas' Mercator scale to N × N. Two things
are taken from the canvas: what was repainted on the layer "background", and
all other visible layers laid over it. Tiles nobody touched are not written.
Save the canvas in GIMP first; this script only reads it.

Writing to tiles/near keeps the original of every changed tile in
canvas/near_base, so cutting again never stacks drawings or loses quality, and
a tile whose changes were undone gets its original back. Keep that folder.

Every tile is also written small, LOW_N x LOW_N px, to the folder low-res next to
the output folder (tiles/low-res). The page shows these first, while the full
tiles are still loading.
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as nd

from common import COLS, ROOT, N
from make_canvas import BASE, HEIGHT, ROW0, ROW1, canvas_y, clean_tile, column

TILES    = ROOT / 'tiles' / 'near'
MANIFEST = BASE / 'written.json'          # tile → hash of what this script wrote
LOW_N, LOW_QUALITY = 256, 35             # tiles of low-res: about 2 kB each
DEFAULT_WIDTH, DEFAULT_FIRST = 55 * N, 6  # canvases made before the column was stored

# exports every row of tiles as <tmp>/background_<row>.png and <tmp>/art_<row>.png
SCRIPT = '''
(let* ((image (car (gimp-file-load RUN-NONINTERACTIVE "{xcf}" "{xcf}")))
       (w (car (gimp-image-width image))) (h (car (gimp-image-height image)))
       (say (lambda (text)
              (let ((port (open-output-file "{tmp}/info.txt"))) (display text port) (close-output-port port))))
       (first (if (member "near-first-col" (cadr (gimp-image-get-parasite-list image)))
                  (caddr (car (gimp-image-get-parasite image "near-first-col"))) "?"))
       (unlock (lambda (l)
                 (gimp-item-set-lock-content l FALSE)
                 (gimp-item-set-lock-position l FALSE)))
       (bg (car (gimp-image-get-layer-by-name image "background")))
       (strips (lambda (layer name)
         (for-each (lambda (s)
             (gimp-image-select-rectangle image CHANNEL-OP-REPLACE 0 (cadr s) w (- (caddr s) (cadr s)))
             (gimp-edit-copy layer)
             (let* ((part (car (gimp-edit-paste-as-new-image)))
                    (file (string-append "{tmp}/" name "_" (number->string (car s)) ".png")))
               (file-png-save RUN-NONINTERACTIVE part (car (gimp-image-get-active-layer part))
                              file file 0 1 0 0 0 0 0)
               (gimp-image-delete part)))
           '({strips})))))
  (gimp-image-undo-disable image)
  (cond
    ((= bg -1) (say "The canvas has no layer named background"))
    ((not (= h {height})) (say "The canvas height is not {height} px: was it cropped or scaled?"))
    (else
      (unlock bg)
      (gimp-layer-resize-to-image-size bg)
      (strips bg "background")
      (gimp-image-remove-layer image bg)
      (let ((shown 0))
        (for-each (lambda (l) (if (= TRUE (car (gimp-item-get-visible l))) (set! shown (+ shown 1))))
                  (vector->list (cadr (gimp-image-get-layers image))))
        (for-each unlock
                  (vector->list (cadr (gimp-image-get-layers image))))
        (if (> shown 0)
            (let ((l (car (gimp-image-merge-visible-layers image CLIP-TO-IMAGE))))
              (gimp-layer-resize-to-image-size l)
              (strips l "art"))))
      (say (string-append "ok " first)))))
'''


def strip(r):
    """Whole canvas rows that cover tile row r."""
    y = np.clip(canvas_y(np.array([r, r + 1])), 0, HEIGHT)
    return int(y[0]), int(np.ceil(y[1]))


def export(xcf, tmp):
    """Write the strips to tmp; returns the stored first column or '?'."""
    rc = Path(tmp) / 'gimprc'
    rc.write_text('(tile-cache-size 3G)\n')
    strips = ' '.join(f'({r} {strip(r)[0]} {strip(r)[1]})' for r in range(ROW0, ROW1))
    code = SCRIPT.format(xcf=xcf, tmp=tmp, strips=strips, height=HEIGHT)
    # a separate quit command, so that GIMP also closes after an error
    run = subprocess.run(['gimp', '-n', '-i', '-d', '-f', '--gimprc', str(rc),
                          '-b', code, '-b', '(gimp-quit 0)'],
                         text=True, capture_output=True, stdin=subprocess.DEVNULL)
    info = Path(tmp) / 'info.txt'
    said = info.read_text() if info.exists() else 'GIMP failed:\n' + (run.stdout + run.stderr)[-1500:]
    if not said.startswith('ok '):
        raise SystemExit(said)
    return said[3:].strip()


def squeeze(a, r):
    """Strip of tile row r → N rows, averaged by area."""
    edges = np.clip(canvas_y(r + np.arange(N + 1) / N), 0, HEIGHT) - strip(r)[0]
    total = np.concatenate([np.zeros((1, *a.shape[1:])), a.cumsum(0, dtype=np.float64)])
    i  = np.minimum(edges.astype(int), len(a) - 1)
    f  = (edges - i)[:, None, None]
    at = total[i] * (1 - f) + total[i + 1] * f
    return np.diff(at, axis=0) / np.diff(edges)[:, None, None]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def low_res(tile):
    """Write the small version of a finished tile."""
    small = Image.open(tile).convert('RGB').resize((LOW_N, LOW_N), Image.LANCZOS)
    small.save(low_path(tile), quality=LOW_QUALITY, method=6)


def low_path(tile):
    return tile.parent.with_name('low-res') / tile.name


def low_res_all(every):
    """Small versions of all tiles in tiles/near, or only of those that have none; returns their number."""
    tiles = [TILES / f'{r}_{c}.webp' for r in range(ROW0, ROW1) for c in range(COLS)]
    tiles = [t for t in tiles if t.exists() and (every or not low_path(t).exists())]
    with ThreadPoolExecutor() as ex:
        list(ex.map(low_res, tiles))
    return len(tiles)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('canvas', type=Path, nargs='?', default=ROOT / 'canvas' / 'near_world.xcf')
    ap.add_argument('--out', type=Path, default=TILES)
    ap.add_argument('--first', type=int, help="canvas' first column, if the file does not say")
    ap.add_argument('--webp-quality', type=int, default=90)
    ap.add_argument('--low-res-only', action='store_true', help='only make tiles/low-res anew from tiles/near')
    a = ap.parse_args()
    if a.low_res_only:
        low_path(TILES / 'x').parent.mkdir(parents=True, exist_ok=True)
        print(f"{low_res_all(every=True)} small tiles → {low_path(TILES / 'x').parent}")
        return
    if not a.canvas.exists():
        ap.error(f'{a.canvas} does not exist')
    live = a.out.resolve() == TILES
    written = json.loads(MANIFEST.read_text()) if live and MANIFEST.exists() else {}
    count = {'written': 0, 'restored': 0}

    def cut(r, c, bg, art):
        """Returns 'written', 'restored' or None."""
        name, tile, kept = f'{r}_{c}', a.out / f'{r}_{c}.webp', BASE / f'{r}_{c}.webp'
        if live and kept.exists() and digest(tile) != written.get(name):
            kept.unlink()                 # the tile was replaced since: it is the new original
        change  = bg.astype(np.int16) - column(c, *strip(r))
        painted = art is not None and art[..., 3].any()
        if not painted and not change.any():
            if not (live and kept.exists()):
                return None
            shutil.copyfile(kept, tile)
            kept.unlink()
            low_res(tile)
            return 'restored'
        if live and not kept.exists():
            shutil.copyfile(tile, kept)
        # adding only the difference leaves untouched pixels exactly as they were
        rgb = np.asarray(Image.open(clean_tile(r, c)).convert('RGB')) + squeeze(change, r)
        if change.any():
            # but inside repainted areas a trace of the old coast would remain: take the canvas itself
            new = nd.uniform_filter(change.any(-1).astype(np.float32), 9)
            new = squeeze(((new - .6) / .3).clip(0, 1)[..., None], r)
            rgb = rgb * (1 - new) + squeeze(bg, r) * new
        if painted:
            over = art.astype(np.float32)
            over[..., :3] *= over[..., 3:] / 255
            over = squeeze(over, r)
            rgb  = rgb * (1 - over[..., 3:] / 255) + over[..., :3]
        Image.fromarray(rgb.round().clip(0, 255).astype(np.uint8)).save(
            tile, quality=a.webp_quality, method=6)
        low_res(tile)
        return 'written'

    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(6) as ex:
        stored = export(a.canvas.resolve(), tmp)
        width  = Image.open(f'{tmp}/background_{ROW0}.png').width
        if width % N:
            ap.error(f'the canvas width {width} is not a multiple of {N}: was it cropped or scaled?')
        if a.first is not None:
            first = a.first
        elif stored != '?':
            first = int(stored)
        elif width == DEFAULT_WIDTH:
            first = DEFAULT_FIRST
        else:
            ap.error('the canvas does not say which column it starts at; use --first')
        a.out.mkdir(parents=True, exist_ok=True)
        low_path(a.out / 'x').parent.mkdir(parents=True, exist_ok=True)
        if live:
            BASE.mkdir(parents=True, exist_ok=True)

        for r in range(ROW0, ROW1):
            size = (strip(r)[1] - strip(r)[0], width)
            bg   = np.asarray(Image.open(f'{tmp}/background_{r}.png').convert('RGB'))
            file = Path(tmp) / f'art_{r}.png'
            art  = np.asarray(Image.open(file).convert('RGBA')) if file.exists() else None
            if bg.shape[:2] != size or art is not None and art.shape[:2] != size:
                raise SystemExit(f'Row {r} was exported with a wrong size; nothing more is written')
            done = [(c, ex.submit(cut, r, c, bg[:, x:x + N], None if art is None else art[:, x:x + N]))
                    for c, x in ((first + k, k * N) for k in range(width // N))]
            for c, job in done:
                what = job.result()
                if what:
                    count[what] += 1
                if live and what == 'written':
                    written[f'{r}_{c}'] = digest(a.out / f'{r}_{c}.webp')
                elif live and what == 'restored':
                    written.pop(f'{r}_{c}', None)
            if live:
                MANIFEST.write_text(json.dumps(written, indent=0, sort_keys=True))
    if live:
        low_res_all(every=False)          # tiles that were never touched need a small version too
    print(f"{count['written']} tiles written, {count['restored']} restored → {a.out}")


if __name__ == '__main__':
    main()
