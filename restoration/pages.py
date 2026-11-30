"""Чистые страницы CVC-MUSCIMA из масок MUSCIMA++ и пары DIBCO.

Писатели 41–50 в обучение не входят: ими только проверяем, как и этап 2.
Файлы датасетов остаются в data/ и в git не попадают.
"""

import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _entry in (str(ROOT), str(HERE)):
    while _entry in sys.path:
        sys.path.remove(_entry)
    sys.path.insert(0, _entry)

from muscima_hand import HOLDOUT_FROM, RAW, load_page, writer_number
from page_detect import render_ink

from classical import estimate_gap, read_gray

CACHE = ROOT / "data" / "restoration" / "muscima"
DIBCO_ROOT = ROOT / "data" / "raw" / "dibco" / "extracted"
_GT_SUFFIX = re.compile(r"(_estgt|_gt|-gt)$")


def music_xmls(split):
    if not RAW.is_dir():
        raise SystemExit(f"Нет разметки MUSCIMA++ в {RAW}")
    paths = []
    for path in sorted(RAW.glob("*.xml")):
        holdout = writer_number(path) >= HOLDOUT_FROM
        if split == "train" and holdout:
            continue
        if split == "holdout" and not holdout:
            continue
        paths.append(path)
    if not paths:
        raise SystemExit(f"В {RAW} нет страниц для части «{split}»")
    return paths


def ensure_music_pages(split):
    """Нарисовать чистые страницы один раз и сложить в data/restoration."""
    xmls = music_xmls(split)
    folder = CACHE / split
    folder.mkdir(parents=True, exist_ok=True)
    ready = sorted(folder.glob("*.png"))
    if len(ready) == len(xmls):
        return ready
    for path in xmls:
        destination = folder / f"{path.stem}.png"
        if destination.is_file():
            continue
        ink = render_ink(load_page(path))
        image = np.where(ink, np.uint8(0), np.uint8(255))
        Image.fromarray(image, mode="L").save(destination)
        print(f"страница {path.name}", flush=True)
    return sorted(folder.glob("*.png"))


def render_holdout(path):
    """Одна проверочная страница: массив, разметка, промежуток линеек."""
    nodes = load_page(path)
    ink = render_ink(nodes)
    clean = np.where(ink, np.uint8(0), np.uint8(255))
    return clean, nodes, estimate_gap(clean)


def _is_gt(path):
    if _GT_SUFFIX.search(path.stem.lower()):
        return True
    parent = path.parent.name.lower()
    return "gt" in parent and "orig" not in parent


def _pair_key(path):
    return _GT_SUFFIX.sub("", path.stem.lower())


def read_gt_ink(path):
    """Чернила на эталоне DIBCO. Бумаги больше, чем штриха: по этому узнаём полярность."""
    image = Image.open(path)
    if image.mode == "1":
        bits = np.array(image)
        return ~bits if float(bits.mean()) > 0.5 else bits
    gray = np.array(image.convert("L"))
    dark = gray < 128
    return dark if float(dark.mean()) <= 0.5 else ~dark


def dibco_pairs(root=None):
    """Пары (скан, эталон). H-DIBCO 2016 отдельно: её нет в обучении."""
    root = Path(root or DIBCO_ROOT)
    if not root.is_dir():
        return [], []
    images, truths = {}, {}
    for path in root.rglob("*"):
        if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}:
            continue
        bucket = truths if _is_gt(path) else images
        bucket.setdefault(_pair_key(path), []).append(path)
    train, test = [], []
    for key, gt_list in sorted(truths.items()):
        img_list = images.get(key)
        if not img_list:
            continue
        gt_path = gt_list[0]
        gt_size = Image.open(gt_path).size
        image_path = next((item for item in img_list if Image.open(item).size == gt_size), img_list[0])
        blob = str(image_path).lower()
        if "2016" in blob or "dipco2016" in blob:
            test.append((image_path, gt_path))
        else:
            train.append((image_path, gt_path))
    return train, test


class ImagePool:
    """Держит несколько страниц в памяти, остальные читает с диска по мере надобности."""

    def __init__(self, items, rng, limit=6):
        self.items = list(items)
        self.rng = rng
        self.limit = limit
        self.cache = {}

    def take(self):
        if not self.items:
            raise RuntimeError("Пул страниц пуст")
        for _ in range(8):
            key = self.items[int(self.rng.integers(0, len(self.items)))]
            if key not in self.cache:
                loaded = self.load(key)
                if loaded is None:
                    self.items = [item for item in self.items if item != key]
                    continue
                if len(self.cache) >= self.limit:
                    self.cache.pop(next(iter(self.cache)))
                self.cache[key] = loaded
            return self.cache[key]
        raise RuntimeError("Не удалось прочитать ни одну страницу")

    def load(self, key):
        raise NotImplementedError


def random_crop(gray, ink, rng, patch, tries=8):
    height, width = gray.shape
    if height < patch or width < patch:
        gray = np.pad(gray, ((0, max(0, patch - height)), (0, max(0, patch - width))), constant_values=255)
        ink = np.pad(ink, ((0, max(0, patch - ink.shape[0])), (0, max(0, patch - ink.shape[1]))), constant_values=False)
        height, width = gray.shape
    y = x = 0
    crop_ink = ink[:patch, :patch]
    for _ in range(tries):
        y = int(rng.integers(0, height - patch + 1))
        x = int(rng.integers(0, width - patch + 1))
        crop_ink = ink[y : y + patch, x : x + patch]
        fraction = float(crop_ink.mean())
        if 0.004 < fraction < 0.45:
            break
    crop_gray = gray[y : y + patch, x : x + patch]
    if rng.random() < 0.5:
        crop_gray = np.ascontiguousarray(np.flip(crop_gray, axis=1))
        crop_ink = np.ascontiguousarray(np.flip(crop_ink, axis=1))
    if rng.random() < 0.5:
        crop_gray = np.ascontiguousarray(np.flip(crop_gray, axis=0))
        crop_ink = np.ascontiguousarray(np.flip(crop_ink, axis=0))
    return crop_gray, crop_ink
