#!/usr/bin/env python3
"""
Decide which NEAR tiles are covered by the map and which stay white,
based on the rendered tiles/far/*.webp. Writes near_classes.json:
  map   — land or sea on the whole tile
  edge  — map fading into white
  white — nothing but paper

Usage: python3 scripts/classify_near.py
"""
import json

import numpy as np
from PIL import Image
from scipy import ndimage as nd

from common import ROOT, MASKS, CLASSES, N, COLS, ROWS, FAR_COLS, FAR_ROWS, rc

Image.MAX_IMAGE_PIXELS = None
H, W = FAR_ROWS * N, FAR_COLS * N

far = np.zeros((H, W, 3), np.int16)
for r in range(FAR_ROWS):
    for c in range(FAR_COLS):
        far[r*N:(r+1)*N, c*N:(c+1)*N] = np.array(Image.open(ROOT / f'tiles/far/{r}_{c}.webp').convert('RGB'))

paper = (far.max(-1) - far.min(-1) < 20) & (far.mean(-1) > 185)
land  = np.array(Image.open(ROOT / 'Terra.png').convert('L').resize((W, H))) > 128
paper &= ~nd.binary_dilation(land, iterations=4)
# Only paper reaching the edge of the world counts; pale coasts do not
lab, _ = nd.label(paper)
size   = np.bincount(lab.ravel())
border = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
paper  = np.isin(lab, [i for i in border if i and size[i] > 5000])

out = {'map': [], 'edge': [], 'white': []}
for name in sorted((f.stem for f in MASKS.glob('*_*.png')), key=rc):
    r, c = rc(name)
    white = paper[round(r*H/ROWS):round((r+1)*H/ROWS), round(c*W/COLS):round((c+1)*W/COLS)].mean()
    out['white' if white > .995 else 'map' if white < .005 else 'edge'].append(name)

CLASSES.write_text(json.dumps(out, indent=1))
print({k: len(v) for k, v in out.items()}, '→', CLASSES)
