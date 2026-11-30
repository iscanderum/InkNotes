"""Короткая проверка без скачивания: синтетический стан, наклон, командная строка."""

import shutil
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _entry in (str(ROOT), str(HERE)):
    while _entry in sys.path:
        sys.path.remove(_entry)
    sys.path.insert(0, _entry)

from page_detect import detect_staff_lines, match_lines

from classical import _rotate, estimate_skew, otsu_page, restore_classical
from degrade import degrade
from metrics import pixel_scores
from restore import restore_folder


def draw_score():
    """Два стана, тактовые черты, головки и штили. Линейки длинные, как на листе."""
    height, width, gap = 900, 1600, 28
    image = np.full((height, width), 255, np.uint8)
    for staff in range(2):
        top = 120 + staff * gap * 9
        for index in range(5):
            y = top + index * gap
            image[y : y + 2, 70 : width - 70] = 0
        for x in range(150, width - 80, 220):
            image[top : top + 4 * gap + 2, x : x + 3] = 0
        for x in range(190, width - 120, 55):
            cy = top + ((x // 55) % 5) * gap
            cv2.circle(image, (x, int(cy)), 11, 0, thickness=-1)
            image[cy - 46 : cy, x + 10 : x + 13] = 0
    return image


def line_recall(image, truth_centers):
    found = [0.5 * (top + bottom) for top, bottom in detect_staff_lines(np.asarray(image) < 128)]
    hits = match_lines(found, truth_centers, 6)
    return hits / len(truth_centers) if truth_centers else 0.0


def main():
    clean = draw_score()
    truth = [0.5 * (top + bottom) for top, bottom in detect_staff_lines(clean < 128)]
    if len(truth) < 10:
        raise SystemExit(f"Синтетический стан не собрался: линеек {len(truth)}")
    damaged = degrade(clean, np.random.default_rng(7), gap=28)
    otsu = otsu_page(damaged)
    restored, info = restore_classical(damaged, deskew=False)
    otsu_scores = pixel_scores(otsu, clean)
    restored_scores = pixel_scores(restored, clean)
    print(
        f"синтетика: Оцу F {otsu_scores['fmeasure']:.3f}, классика F {restored_scores['fmeasure']:.3f}, "
        f"промежуток {info['gap']:.1f}"
    )
    if restored_scores["fmeasure"] < otsu_scores["fmeasure"] + 0.1:
        raise SystemExit("Классика не обогнала Оцу на синтетике")
    if restored_scores["fmeasure"] < 0.85:
        raise SystemExit("Классика потеряла слишком много штриха")
    if line_recall(restored, truth) < 0.9:
        raise SystemExit("После очистки линейки стана не нашлись")

    for angle in (3.0, -2.5):
        rotated = _rotate(clean, angle, expand=False)
        error = abs(estimate_skew(rotated) + angle)
        print(f"наклон {angle:+.1f}° ошибка {error:.3f}°")
        if error > 0.75:
            raise SystemExit("Выравнивание наклона промахнулось")
    if abs(estimate_skew(clean)) > 0.2:
        raise SystemExit("Ровную страницу не надо было крутить")

    folder = Path(tempfile.mkdtemp(prefix="inknotes-restore-"))
    try:
        source = folder / "in"
        target = folder / "out"
        source.mkdir()
        Image.fromarray(damaged, mode="L").save(source / "page.png")
        restore_folder(source, target, method="classical")
        if not (target / "page.png").is_file():
            raise SystemExit("Команда не записала страницу")
    finally:
        shutil.rmtree(folder)
    print("проверка прошла")


if __name__ == "__main__":
    main()
