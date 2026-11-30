"""Синтетическая порча чистой страницы: пятна, выцветание, просвечивание, бумага.

Размеры пятен задаются в долях промежутка между линейками, а не в долях
кадра. Тогда и на целом листе, и на вырезке для сети порча одного масштаба.
"""

import cv2
import numpy as np


def _field(height, width, rng, cells):
    grid_h = max(2, int(cells))
    grid_w = max(2, int(cells * max(width / max(height, 1), 1)))
    coarse = rng.random((grid_h, grid_w), dtype=np.float32)
    smooth = cv2.resize(coarse, (width, height), interpolation=cv2.INTER_CUBIC)
    smooth -= float(smooth.min())
    peak = float(smooth.max())
    if peak < 1e-6:
        return np.zeros((height, width), np.float32)
    return smooth / peak


def degrade(clean, rng, gap=28.0):
    """Чистая страница (0 — чернила, 255 — бумага) -> серый «скан» uint8.

    Чернила остаются темнее пятен и просвечивания, иначе страницу уже
    не восстановить. Насколько темнее — случайно, от страницы к странице.
    """
    page = np.asarray(clean)
    if page.ndim != 2:
        raise ValueError("Ждала серую страницу")
    height, width = page.shape
    ink = page < 128
    gap = float(np.clip(gap, 8.0, 80.0))
    image = np.full((height, width), 255.0, np.float32)

    # Бумага сразу неровная: углы и полосы темнее середины.
    light = 0.62 + 0.38 * _field(height, width, rng, 3)
    image *= light

    # Пятна темнее бумаги и крупнее головки. Глобальный порог принимает их за чернила.
    stain = np.zeros((height, width), np.float32)
    yy, xx = np.ogrid[:height, :width]
    for _ in range(int(rng.integers(5, 12))):
        radius_y = float(rng.uniform(2.5 * gap, 16.0 * gap))
        radius_x = float(rng.uniform(2.5 * gap, 16.0 * gap))
        center_y = float(rng.uniform(-radius_y * 0.2, height + radius_y * 0.2))
        center_x = float(rng.uniform(-radius_x * 0.2, width + radius_x * 0.2))
        blob = ((yy - center_y) / radius_y) ** 2 + ((xx - center_x) / radius_x) ** 2
        stain = np.maximum(stain, np.clip(1.15 - blob, 0.0, 1.0) * float(rng.uniform(0.45, 1.0)))
    stain = cv2.GaussianBlur(stain, (0, 0), sigmaX=float(rng.uniform(0.3 * gap, 0.9 * gap)))
    peak = float(stain.max())
    if peak > 0:
        stain /= peak
    stain_color = float(rng.uniform(45.0, 115.0))
    image = image * (1.0 - stain) + stain_color * stain

    # Просвечивание: перевёрнутые линейки, темнее бумаги, светлее настоящих чернил.
    if rng.random() < 0.92:
        ghost = np.flipud(page) if rng.random() < 0.5 else np.fliplr(page)
        ghost = np.roll(ghost, int(rng.integers(-int(2 * gap), int(2 * gap) + 1)), axis=int(rng.integers(0, 2)))
        ghost_ink = ghost < 128
        layer = image.copy()
        bleed = float(rng.uniform(125.0, 175.0))
        layer[ghost_ink] = np.minimum(layer[ghost_ink], bleed)
        layer = cv2.GaussianBlur(layer, (0, 0), sigmaX=float(rng.uniform(0.6, 1.8)))
        alpha = float(rng.uniform(0.55, 0.9))
        # На настоящие чернила отпечаток кладём слабее, иначе штрих пропадает.
        image = np.where(ink, image * (1.0 - 0.25 * alpha) + layer * (0.25 * alpha), image * (1.0 - alpha) + layer * alpha)

    # Чернила поверх всего: часть листа выцвела, но штрих темнее и пятна, и оборота.
    fade = _field(height, width, rng, max(3, min(height, width) / (gap * 5)))
    ink_value = float(rng.uniform(18.0, 48.0)) * (1.0 - fade) + float(rng.uniform(85.0, 125.0)) * fade
    image[ink] = np.minimum(image[ink], ink_value[ink])

    grain = rng.normal(0.0, float(rng.uniform(3.0, 7.0)), (height, width)).astype(np.float32)
    grain = cv2.GaussianBlur(grain, (0, 0), sigmaX=0.55)
    image += grain
    specks = rng.random((height, width)) < 0.001
    image[specks] = float(rng.uniform(0.0, 30.0))
    image = cv2.GaussianBlur(image, (0, 0), sigmaX=float(rng.uniform(0.25, 0.65)))
    return np.clip(image, 0, 255).astype(np.uint8)
