#!/usr/bin/env python3
"""
Turn the Wonderdraft sprites (PNG) into GIMP colour brushes (.gbr):

  python3 scripts/make_brushes.py        # → ~/.config/GIMP/2.10/brushes/7thSea/<set>/

It also makes animated brushes (.gih) in the set "Random", which stamp a random
tree or mountain each time.

Transparent margins are cropped, and pictures found in several sets become one
brush. Running it again overwrites the brushes it made before.
"""
import argparse
import re
import struct
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent

TREES, HILLS = 'Widman trees', 'Widman mountains'
RIDGES, RIDGES_COLOR = 'Widman mountain ridges', 'Widman mountain ridges color'
# pictures in the set of single mountains that show several
CHAINS = {391, 392, 406, 408, 418, 419, 433, 435, 438, 498, 499}

# random brush → (spacing in % of its size, does picture no. n of a set belong to it)
RANDOM = {
    'Random trees':                 (60, lambda g, n: g == TREES and n <= 303),
    'Random tree groups':           (50, lambda g, n: g == TREES and n > 303),
    'Random mountains':             (60, lambda g, n: g == HILLS and n not in CHAINS),
    'Random mountain ridges':       (50, lambda g, n: g == RIDGES or g == HILLS and n in CHAINS),
    'Random mountain ridges color': (50, lambda g, n: g == RIDGES_COLOR),
}


def title(text):
    text = re.sub(r'^(7thSea|widman)_', '', text)
    return re.sub(r'\s+', ' ', text.replace('_', ' ')).strip()


def gbr(im, name, spacing):
    label = name.encode() + b'\0'
    return (struct.pack('>5I4sI', 28 + len(label), 2, im.width, im.height, 4,
                                 b'GIMP', spacing) + label + im.tobytes())


def gih(ims, name, spacing):
    """Animated brush; all cells get one size, or GIMP would scale each differently."""
    w, h, n = max(i.width for i in ims), max(i.height for i in ims), len(ims)
    out = (f'{name}\n{n} ncells:{n} cellwidth:{w} cellheight:{h} step:{spacing} dim:1 cols:1 rows:1 '
           f'placement:constant rank0:{n} sel0:random\n').encode()
    for im in ims:
        cell = Image.new('RGBA', (w, h))
        cell.paste(im, ((w - im.width) // 2, (h - im.height) // 2))
        out += gbr(cell, name, spacing)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--src', type=Path, default=ROOT / 'Wonderdraft' / '7thSea' / 'sprites')
    ap.add_argument('--out', type=Path, default=Path.home() / '.config/GIMP/2.10/brushes/7thSea')
    ap.add_argument('--spacing', type=int, default=100, help='%% of the brush size between stamps')
    a = ap.parse_args()

    seen, sets, size = set(), {}, 0
    random = {name: [] for name in RANDOM}
    # symbols/ first: it holds the complete sets, the other folders mostly repeat them
    for p in sorted(a.src.rglob('*.png'), key=lambda p: ('symbols' not in p.parts, str(p))):
        im  = Image.open(p).convert('RGBA')
        box = im.getchannel('A').getbbox()
        if not box:
            print('empty, skipped:', p)
            continue
        im  = im.crop(box)
        key = im.size, im.tobytes()
        if hash(key) in seen:
            continue
        seen.add(hash(key))
        group = title(p.parent.name)
        out   = a.out / group / f'{p.stem}.gbr'
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(gbr(im, f'{group} - {title(p.stem)}', a.spacing))
        if number := re.search(r'_(\d+)$', p.stem):
            for name, (_, belongs) in RANDOM.items():
                if belongs(group, int(number[1])):
                    random[name].append(im)
        sets[group] = sets.get(group, 0) + 1
        size += out.stat().st_size
    for group, n in sets.items():
        print(f'{n:4}  {group}')
    print(f'{sum(sets.values())} brushes, {size / 2**20:.0f} MB → {a.out}')

    (a.out / 'Random').mkdir(parents=True, exist_ok=True)
    for name, ims in random.items():
        if ims:
            data = gih(ims, name, RANDOM[name][0])
            (a.out / 'Random' / f'{name}.gih').write_bytes(data)
            print(f'{len(ims):4}  {name} (animated)')


if __name__ == '__main__':
    main()
