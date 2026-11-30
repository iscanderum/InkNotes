"""Классическое восстановление скана: наклон, фон, Sauvola, просвечивание.

Сеть сюда не входит. На выходе белая бумага и чёрные чернила — так страница
и хранится, и отдаётся поиску станов.
"""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


def read_gray(source):
    """Любой файл или массив -> серое uint8. Прозрачное считаем бумагой."""
    if isinstance(source, (str, Path)):
        image = Image.open(source)
        if image.mode == "RGBA":
            paper = Image.new("RGBA", image.size, (255, 255, 255, 255))
            image = Image.alpha_composite(paper, image)
        return np.asarray(image.convert("L"))
    array = np.asarray(source)
    if array.ndim == 2:
        if array.dtype == np.bool_:
            return np.where(array, np.uint8(0), np.uint8(255))
        return array.astype(np.uint8)
    if array.ndim == 3 and array.shape[2] == 4:
        rgb = array[:, :, :3].astype(np.float32)
        alpha = array[:, :, 3:4].astype(np.float32) / 255.0
        flat = rgb * alpha + 255.0 * (1.0 - alpha)
        return read_gray(flat.astype(np.uint8))
    if array.ndim == 3:
        return cv2.cvtColor(array.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    raise ValueError("Не понял изображение")


def _rotate(gray, angle, expand, border=None):
    height, width = gray.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), float(angle), 1.0)
    new_w, new_h = width, height
    if expand and abs(angle) >= 0.05:
        cos = abs(matrix[0, 0])
        sin = abs(matrix[0, 1])
        new_w = int(round(height * sin + width * cos))
        new_h = int(round(height * cos + width * sin))
        matrix[0, 2] += (new_w - width) / 2.0
        matrix[1, 2] += (new_h - height) / 2.0
    if border is None:
        border = 255 if gray.dtype != np.bool_ else 0
    return cv2.warpAffine(
        gray,
        matrix,
        (new_w, new_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border,
    )


def _alignment_score(ink):
    """Сколько чернил выживает в длинном горизонтальном окне.

    Линейка стана проходит, пятно и наклонная черта — нет. Поэтому максимум
    приходится на угол, где линейки легли горизонтально.
    """
    run = max(21, ink.shape[1] // 18)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (run, 1))
    opened = cv2.morphologyEx(ink, cv2.MORPH_OPEN, kernel)
    return float(opened.sum())


def _stroke_ink(gray):
    """Грубые штрихи для оценки наклона: широкие пятна почти не видны."""
    height, width = gray.shape
    scale = min(1.0, 1100.0 / max(height, width))
    small = cv2.resize(
        gray,
        (max(1, int(width * scale)), max(1, int(height * scale))),
        interpolation=cv2.INTER_AREA,
    )
    side = max(9, int(small.shape[1] / 40) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (side, side))
    hat = cv2.morphologyEx(small, cv2.MORPH_BLACKHAT, kernel)
    _, ink = cv2.threshold(hat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return ink


def estimate_skew(gray, max_angle=8.0):
    """Угол, на который надо повернуть страницу, чтобы линейки легли горизонтально.

    Уже ровная страница даёт ноль: поворот ничем не лучше, чем оставить как есть.
    """
    ink = _stroke_ink(gray)
    zero = _alignment_score(ink)

    def score(angle):
        if abs(angle) < 1e-6:
            return zero
        rotated = _rotate(ink, angle, expand=False, border=0)
        return _alignment_score(rotated)

    coarse = np.linspace(-max_angle, max_angle, int(max_angle * 8) + 1)
    coarse_scores = [score(angle) for angle in coarse]
    best = float(coarse[int(np.argmax(coarse_scores))])
    fine = np.linspace(best - 0.5, best + 0.5, 11)
    fine_scores = [score(angle) for angle in fine]
    angle = float(fine[int(np.argmax(fine_scores))])
    if score(angle) < zero * 1.04:
        return 0.0
    return angle


def estimate_gap(gray):
    """Промежуток между линейками стана, в пикселях. Если линеек не видно — оценка по ширине."""
    height, width = gray.shape
    scale = min(1.0, 1200.0 / max(width, 1))
    small = cv2.resize(
        gray,
        (max(1, int(width * scale)), max(1, int(height * scale))),
        interpolation=cv2.INTER_AREA,
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    hat = cv2.morphologyEx(small, cv2.MORPH_BLACKHAT, kernel)
    _, ink = cv2.threshold(hat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    projection = (ink > 0).sum(axis=1)
    if projection.size == 0 or projection.max() < 8:
        return float(np.clip(width / 110.0, 12.0, 64.0))
    hot = projection >= max(8, 0.35 * float(np.percentile(projection, 99)))
    centers = []
    start = None
    for index, flag in enumerate(hot):
        if flag and start is None:
            start = index
        elif not flag and start is not None:
            centers.append(0.5 * (start + index - 1))
            start = None
    if start is not None:
        centers.append(0.5 * (start + len(hot) - 1))
    if len(centers) < 4:
        return float(np.clip(width / 110.0, 12.0, 64.0))
    gaps = np.diff(centers)
    typical = float(np.median(gaps))
    staff_gaps = gaps[gaps < typical * 1.7]
    if staff_gaps.size == 0:
        gap = typical
    else:
        gap = float(np.median(staff_gaps))
    return float(np.clip(gap / max(scale, 1e-6), 8.0, 80.0))


def normalize_background(gray, gap):
    """Делим на местную «бумагу», чтобы ушёл неровный свет и крупные пятна светлее чернил."""
    height, width = gray.shape
    radius = int(np.clip(round(gap * 5.0), 21, 181))
    shrink = max(1, radius // 18)
    small = cv2.resize(
        gray,
        (max(1, width // shrink), max(1, height // shrink)),
        interpolation=cv2.INTER_AREA,
    )
    kernel_size = max(3, int(round(radius / shrink)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    closed = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel)
    background = cv2.resize(closed, (width, height), interpolation=cv2.INTER_LINEAR)
    background = cv2.GaussianBlur(background, (0, 0), sigmaX=max(1.0, gap / 4.0))
    norm = gray.astype(np.float32) / np.maximum(background.astype(np.float32), 1.0) * 255.0
    return np.clip(norm, 0, 255).astype(np.uint8)


def sauvola_threshold(gray, window, k=0.2, r_value=128.0):
    """Порог Sauvola: местное среднее, сдвинутое по местному разбросу."""
    window = int(window) | 1
    values = gray.astype(np.float32)
    mean = cv2.boxFilter(values, ddepth=-1, ksize=(window, window), borderType=cv2.BORDER_REFLECT)
    mean_sq = cv2.boxFilter(values * values, ddepth=-1, ksize=(window, window), borderType=cv2.BORDER_REFLECT)
    std = np.sqrt(np.maximum(mean_sq - mean * mean, 0.0))
    return mean * (1.0 + k * (std / r_value - 1.0))


def _component_mask(mask, norm, gap):
    """Оставить штрихи и выкинуть пятно, крошку и бледный отпечаток оборота."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if count <= 1:
        return np.zeros(mask.shape, dtype=bool)
    height, width = mask.shape
    paper = float(np.percentile(norm, 90))
    keep = np.zeros(mask.shape, dtype=bool)
    min_area = max(6, int(round(gap * 0.22)))
    for index in range(1, count):
        x, y, box_w, box_h, area = (int(stats[index, i]) for i in range(5))
        if area < min_area:
            continue
        component = labels == index
        darkness = paper - float(norm[component].mean())
        long_horizontal = box_w > 0.32 * width and box_h <= gap * 0.9
        long_vertical = box_h > 2.2 * gap and box_w <= gap * 1.3
        if long_horizontal or long_vertical:
            # Просвечивание линейки тянется так же далеко, но оно светлее чернил.
            if darkness >= 55:
                keep[component] = True
            continue
        bulky = (
            box_w > 2.6 * gap
            and box_h > 2.6 * gap
            and area > 18 * gap * gap
            and area / max(box_w * box_h, 1) > 0.32
        )
        if bulky and darkness < 90:
            continue
        if darkness < 28 and area > 6 * gap * gap:
            continue
        keep[component] = True
    return keep


def binarize(norm, gap):
    """Sauvola, затем выкидываем пятна и светлый отпечаток оборота."""
    window = int(np.clip(round(gap * 1.15), 15, 81)) | 1
    threshold = sauvola_threshold(norm, window=window, k=0.18, r_value=128.0)
    ink = norm.astype(np.float32) <= threshold
    # Кромка пятна и ореол вокруг штриха светлее настоящих чернил.
    # Если их оставить, поиск знаков режет ореол на лишние рамки.
    ink &= norm < 180
    return _component_mask(ink, norm, gap)


def restore_classical(image, deskew=True):
    """Скан -> чистая страница uint8 и короткие сведения (угол, промежуток линеек)."""
    gray = read_gray(image)
    angle = 0.0
    if deskew:
        angle = estimate_skew(gray)
        if abs(angle) >= 0.12:
            gray = _rotate(gray, angle, expand=True)
        else:
            angle = 0.0
    gap = estimate_gap(gray)
    norm = normalize_background(gray, gap)
    ink = binarize(norm, gap)
    cleaned = np.where(ink, np.uint8(0), np.uint8(255))
    return cleaned, {"angle": angle, "gap": gap}


def otsu_page(image):
    """Простой порог Оцу. Это «до очистки»: пятен он не отличает от чернил."""
    gray = read_gray(image)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary
