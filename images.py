"""PNG -> тензор. Обучение и предсказание пользуются одной и той же функцией."""

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

from config import CLASS_SLUGS, IMAGE_DIR, IMAGE_SIZE


def open_grayscale(source):
    """Открыть картинку как ч/б. Прозрачный фон считаем белой бумагой."""
    image = Image.open(source)
    if image.mode == "RGBA":
        paper = Image.new("RGBA", image.size, (255, 255, 255, 255))
        image = Image.alpha_composite(paper, image)
    return image.convert("L")


def letterbox(image, size):
    """Вписать рисунок в квадрат, не растягивая его. Поля остаются белыми."""
    image = image.convert("L")
    width, height = image.size
    if width < 1 or height < 1:
        return Image.new("L", (size, size), 255)
    scale = size / max(width, height)
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    resized = image.resize((new_w, new_h), Image.Resampling.LANCZOS)
    canvas = Image.new("L", (size, size), 255)
    canvas.paste(resized, ((size - new_w) // 2, (size - new_h) // 2))
    return canvas


def load_image_tensor(source):
    """Картинка -> тензор формы (1, IMAGE_SIZE, IMAGE_SIZE), значения от 0 до 1.

    Чернила близки к 1, фон близок к 0. Если бумага светлая, картинку переворачиваем.
    """
    grayscale = open_grayscale(source)
    pixels = np.asarray(grayscale)
    border = np.concatenate((pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]))
    if np.median(border) < 128:
        grayscale = ImageOps.invert(grayscale)
    array = np.asarray(letterbox(grayscale, IMAGE_SIZE), dtype=np.float32)
    ink = 1.0 - array / 255.0
    return torch.from_numpy(ink).unsqueeze(0)


class NoteFolder(Dataset):
    """Папка data/images/<split>/<класс>/*.png."""

    def __init__(self, split, classes=None):
        self.classes = list(classes or CLASS_SLUGS)
        self.samples = []
        root = IMAGE_DIR / split
        for index, slug in enumerate(self.classes):
            folder = root / slug
            if not folder.is_dir():
                continue
            for path in sorted(folder.glob("*.png")):
                self.samples.append((path, index))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        return load_image_tensor(path), label


def require_images(split):
    folder = IMAGE_DIR / split
    if not folder.is_dir() or not any(folder.rglob("*.png")):
        raise SystemExit(
            f"Нет картинок в {folder}. Сначала выполните: python prepare_data.py"
        )
