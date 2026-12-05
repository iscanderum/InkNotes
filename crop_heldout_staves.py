"""Crop a few staves from held-out philharmonic pages. Inference only, not for training."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, r"C:\Users\atuga\InkNotes-progress\pydeps")

import fitz
import numpy as np
from PIL import Image

RAW = Path(r"D:\InkNotes-data\philharmonic\raw")
HELD = Path(r"D:\InkNotes-data\philharmonic\heldout.txt")
OUT = Path(r"D:\InkNotes-data\eval\philharmonic-heldout")


def bands(gray: np.ndarray, count: int = 4):
    row = (gray < 160).mean(axis=1)
    smooth = np.convolve(row, np.ones(9) / 9, mode="same")
    active = smooth > 0.08
    raw = []
    start = None
    for index, flag in enumerate(active):
        if flag and start is None:
            start = index
        elif not flag and start is not None:
            if index - start > 8:
                raw.append((start, index))
            start = None
    if start is not None:
        raw.append((start, len(gray)))
    merged = []
    for top, bottom in raw:
        if merged and top - merged[-1][1] < 18:
            merged[-1] = (merged[-1][0], bottom)
        else:
            merged.append((top, bottom))
    staves = [
        (top, bottom)
        for top, bottom in merged
        if top > 100 and 36 < bottom - top < 90
    ]
    return staves[1 : 1 + count]


def main():
    pages = []
    for line in HELD.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, page = line.split("\t")
        pages.append((name, int(page)))
        if len(pages) == 2:
            break
    OUT.mkdir(parents=True, exist_ok=True)
    saved = 0
    for name, page in pages:
        doc = fitz.open(RAW / name)
        pix = doc[page - 1].get_pixmap(dpi=120)
        image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples).convert("L")
        gray = np.asarray(image)
        for index, (top, bottom) in enumerate(bands(gray), start=1):
            pad = 36
            crop = image.crop((0, max(0, top - pad), image.width, min(image.height, bottom + pad)))
            dest = OUT / f"p{page}-s{index}.png"
            crop.save(dest)
            saved += 1
            print(dest.name, crop.size, flush=True)
        doc.close()
    print("saved", saved, flush=True)


if __name__ == "__main__":
    main()
