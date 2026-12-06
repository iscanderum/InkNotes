"""Time one Smashcima page from a MusiCorpus train MusicXML. Writes no training data."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

import smashcima.assets.glyphs.mung.extraction.get_line_endpoints as gle
import smashcima.assets.glyphs.muscima_pp.get_symbols as gs
from smashcima.geometry.Point import Point


def _safe_endpoints(mask: np.ndarray):
    assert len(mask.shape) == 2
    assert mask.dtype == np.uint8
    mask = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    skeleton = cv2.ximgproc.thinning(mask * 255) // 255
    kernel = np.ones((3, 3), dtype=np.uint8)
    kernel[1, 1] = 0
    neighbor_count = cv2.filter2D(src=skeleton, ddepth=-1, kernel=kernel)
    neighbor_count[skeleton != 1] = 0
    neighbor_count[neighbor_count != 1] = 0
    found = cv2.findNonZero(neighbor_count)
    if found is None:
        return []
    pts = np.asarray(found)
    if pts.ndim == 3:
        pts = pts[:, 0, :]
    return [Point(int(x), int(y)) for x, y in pts]


gle.get_line_endpoints = _safe_endpoints
gs.get_line_endpoints = _safe_endpoints

import smashcima as sc

XML = next(Path(r"D:\InkNotes-data\train\musicorpus\train").glob("*.musicxml"))
LOG = Path(r"D:\InkNotes-data\logs\smashcima-bench.log")


def note(message: str) -> None:
    print(message, flush=True)
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(message + "\n")


def main():
    note(f"file {XML.name}")
    started = time.perf_counter()
    model = sc.orchestration.BaseHandwrittenModel()
    writers = [w for w in model.mpp_style_domain.all_writers if w <= 40]
    model.mpp_style_domain.all_styles = [str(w) for w in writers]
    note(f"writers {len(writers)} init_sec {time.perf_counter()-started:.1f}")
    t0 = time.perf_counter()
    scene = model(str(XML))
    note(
        f"synth_sec {time.perf_counter()-t0:.1f} pages {len(scene.pages)} "
        f"writer {scene.mpp_writer}"
    )
    t1 = time.perf_counter()
    bitmap = scene.render(scene.pages[0])
    note(f"render_sec {time.perf_counter()-t1:.1f} shape {tuple(bitmap.shape)}")


if __name__ == "__main__":
    main()
