"""Страница PDF -> знаки слева направо, сверху вниз.

Печатает страницу в картинку, находит станы, снимает линейки
и режет оставшиеся чернила на отдельные знаки.
"""

from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image


def render_pdf(path, zoom=3):
    """Каждая страница PDF становится чёрно-белой картинкой."""
    document = pymupdf.open(path)
    pages = []
    matrix = pymupdf.Matrix(zoom, zoom)
    for page in document:
        pixmap = page.get_pixmap(matrix=matrix, colorspace=pymupdf.csGRAY, alpha=False)
        image = Image.frombytes("L", (pixmap.width, pixmap.height), pixmap.samples)
        pages.append(image)
    document.close()
    return pages


def _peaks(scores, min_score, min_gap):
    found = []
    for y in range(1, len(scores) - 1):
        if scores[y] < min_score:
            continue
        if scores[y] < scores[y - 1] or scores[y] < scores[y + 1]:
            continue
        if found and y - found[-1] < min_gap:
            if scores[y] > scores[found[-1]]:
                found[-1] = y
            continue
        found.append(y)
    return found


def find_staves(image):
    """Все пятилинейные станы на странице. Линейки тёмные и почти во всю ширину."""
    array = np.asarray(image.convert("L"))
    height, width = array.shape
    dark = array < 90
    row = dark.mean(axis=1)
    peaks = _peaks(row, min_score=0.35, min_gap=8)
    staves = []
    index = 0
    while index + 4 < len(peaks):
        group = peaks[index : index + 5]
        gaps = [group[i + 1] - group[i] for i in range(4)]
        if max(gaps) - min(gaps) <= max(3, int(0.35 * np.median(gaps))):
            staves.append(group)
            index += 5
        else:
            index += 1
    return staves, array


def erase_staff(array, lines):
    """Убирает линейку, но оставляет штиль, который её пересекает."""
    out = array.copy()
    height, width = out.shape
    for y in lines:
        above = array[max(0, y - 1)]
        below = array[min(height - 1, y + 1)]
        only_line = (array[y] < 140) & (above > 160) & (below > 160)
        out[y, only_line] = 255
    return out


def cut_symbols(array, lines, page_y0):
    """Режет стан на знаки по пустым промежуткам. Возвращает кропы и их x."""
    top, bottom = lines[0], lines[-1]
    gap = max(4, int(np.median(np.diff(lines))))
    y0 = max(0, top - gap * 4)
    y1 = min(array.shape[0], bottom + gap * 4)
    band = erase_staff(array[y0:y1], [y - y0 for y in lines])
    ink = (band < 80).sum(axis=0)
    columns = ink > 1
    crops = []
    x = 0
    width = len(columns)
    while x < width:
        if not columns[x]:
            x += 1
            continue
        start = x
        while x < width and columns[x]:
            x += 1
        end = x
        if end - start < max(3, gap // 3):
            continue
        crop = band[:, max(0, start - 2) : min(width, end + 2)]
        if (crop < 80).sum() < gap:
            continue
        crops.append(
            {
                "image": Image.fromarray(crop),
                "x": start,
                "staff_lines": [y - y0 for y in lines],
                "page_y0": y0,
            }
        )
    return crops


def pages_to_crops(path):
    """Все знаки PDF в порядке чтения."""
    found = []
    for page_no, page in enumerate(render_pdf(path), start=1):
        staves, array = find_staves(page)
        for staff_no, lines in enumerate(staves, start=1):
            for crop in cut_symbols(array, lines, lines[0]):
                crop["page"] = page_no
                crop["staff"] = staff_no
                found.append(crop)
    return found
