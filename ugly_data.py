"""Добрать из сети самые плохие картинки знаков и ещё их испортить.

Тест и проверка остаются чистым HOMUS: так видно, выжила ли сеть на нормальных почерках.
Грязные файлы кладём только в обучение, с префиксом bad_.
"""

import io
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from config import CLASS_SLUGS, IMAGE_DIR, IMAGE_SIZE, RAW_DIR, SEED
from images import letterbox
from prepare_data import zip_ok

BASE = "https://github.com/apacha/OMR-Datasets/releases/download/datasets"
# Папка внутри архива -> наш класс. Беру только целый знак, не отдельный штрих и не ключ.
DATASETS = [
    (
        "rebelo1",
        f"{BASE}/Rebelo-Music-Symbol-Dataset1.zip",
        {
            "Whole-Note": "whole",
            "Half-Note": "half",
            "Quarter-Note": "quarter",
            "Eighth-Note": "eighth",
            "Quarter-Rest": "quarter_rest",
        },
    ),
    (
        "rebelo2",
        f"{BASE}/Rebelo-Music-Symbol-Dataset2.zip",
        {
            "Whole-Note": "whole",
            "Half-Note": "half",
            "Quarter-Note": "quarter",
            "Eighth-Note": "eighth",
            "Quarter-Rest": "quarter_rest",
        },
    ),
    (
        "printed",
        f"{BASE}/PrintedMusicSymbolsDataset.zip",
        {
            "Whole-Note": "whole",
            "Half-Note": "half",
            "Quarter-Note": "quarter",
            "Eighth-Note": "eighth",
            "Quarter-Rest": "quarter_rest",
        },
    ),
]
META_PATH = IMAGE_DIR / "meta.json"


def download(url, dest):
    if zip_ok(dest):
        print(f"Архив уже есть: {dest.name}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    print(f"Скачиваю {url}")
    request = urllib.request.Request(url, headers={"User-Agent": "inknotes-learning/0.1"})
    with urllib.request.urlopen(request, timeout=120) as response, tmp.open("wb") as out:
        shutil.copyfileobj(response, out)
    if not zip_ok(tmp):
        tmp.unlink(missing_ok=True)
        raise SystemExit(f"Архив повреждён: {url}")
    tmp.replace(dest)


def paper_ink(image):
    """Тёмные чернила на светлой бумаге, как в остальных картинках проекта."""
    image = image.convert("L")
    if float(np.asarray(image).mean()) < 127:
        image = Image.eval(image, lambda p: 255 - p)
    return image


def uglify(image, rng):
    """Сильный jpeg, пиксели и царапины. Мелкие сканы портим слабее, иначе знак исчезнет."""
    image = paper_ink(image)
    width, height = image.size
    long_side = max(width, height, 1)
    if long_side >= 36:
        target = int(rng.integers(9, 17))
        scale = target / long_side
        small = image.resize(
            (max(1, int(width * scale)), max(1, int(height * scale))),
            Image.Resampling.BILINEAR,
        )
        image = small.resize((width, height), Image.Resampling.NEAREST)
        quality = int(rng.integers(4, 11))
        blur = float(rng.choice([0.0, 1.1, 1.6]))
    else:
        quality = int(rng.integers(7, 16))
        blur = float(rng.choice([0.0, 0.7]))
    if blur:
        image = image.filter(ImageFilter.GaussianBlur(radius=blur))
    pixels = np.asarray(image).astype(np.int16)
    pixels = pixels + rng.integers(-28, 29, pixels.shape)
    speckles = rng.random(pixels.shape) < 0.05
    pixels[speckles] = rng.choice([0, 255], size=int(speckles.sum()))
    image = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8), mode="L")
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    image = Image.open(buffer).convert("L")
    if rng.random() < 0.4:
        draw = ImageDraw.Draw(image)
        for _ in range(int(rng.integers(1, 4))):
            y = int(rng.integers(0, image.height))
            draw.line((0, y, image.width, y), fill=int(rng.integers(30, 170)), width=1)
    return letterbox(image, IMAGE_SIZE)


def class_folders(root, names):
    found = {name: [] for name in names}
    for path in root.rglob("*"):
        if path.is_dir() and path.name in found:
            found[path.name].append(path)
    return found


def iter_images(folder):
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tif", ".tiff"}:
            yield path


def add_ugly(force=False):
    meta = {}
    if META_PATH.is_file():
        meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    if meta.get("ugly", {}).get("done") and not force:
        print("Грязные картинки уже добавлены. Заново: python prepare_data.py --force")
        return meta

    if force:
        for slug in CLASS_SLUGS:
            folder = IMAGE_DIR / "train" / slug
            if not folder.is_dir():
                continue
            for path in folder.glob("bad_*.png"):
                path.unlink()

    rng = np.random.default_rng(SEED)
    raw = RAW_DIR / "ugly"
    raw.mkdir(parents=True, exist_ok=True)
    counts = {slug: 0 for slug in CLASS_SLUGS}
    skipped = 0
    for name, url, mapping in DATASETS:
        before = dict(counts)
        zip_path = raw / f"{name}.zip"
        download(url, zip_path)
        extracted = raw / name
        if force and extracted.exists():
            shutil.rmtree(extracted)
        if not extracted.exists():
            extracted.mkdir(parents=True)
            with zipfile.ZipFile(zip_path) as archive:
                archive.extractall(extracted)
        folders = class_folders(extracted, mapping)
        for folder_name, slug in mapping.items():
            paths = []
            for folder in folders.get(folder_name, []):
                paths.extend(iter_images(folder))
            # Сначала самые мелкие: это и есть худшие файлы.
            paths.sort(key=lambda p: p.stat().st_size)
            for index, path in enumerate(paths):
                try:
                    image = Image.open(path)
                    image.load()
                except Exception:
                    skipped += 1
                    continue
                if min(image.size) < 8:
                    skipped += 1
                    continue
                ugly = uglify(image, rng)
                out = IMAGE_DIR / "train" / slug / f"bad_{name}_{index:04d}.png"
                out.parent.mkdir(parents=True, exist_ok=True)
                ugly.save(out)
                counts[slug] += 1
        added = {slug: counts[slug] - before[slug] for slug in CLASS_SLUGS}
        print(f"{name}: " + ", ".join(f"{slug}={added[slug]}" for slug in CLASS_SLUGS))

    train_counts = {}
    for slug in CLASS_SLUGS:
        train_counts[slug] = len(list((IMAGE_DIR / "train" / slug).glob("*.png")))
    if "counts" not in meta:
        meta["counts"] = {}
    meta["counts"]["train"] = train_counts
    meta["ugly"] = {
        "done": True,
        "added": counts,
        "skipped": skipped,
        "sources": [name for name, _, _ in DATASETS],
        "where": "только train, тест HOMUS не менялся",
    }
    META_PATH.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    total = sum(counts.values())
    print(f"Грязных картинок: {total}, пропущено {skipped}")
    print("По классам:", ", ".join(f"{slug}={counts[slug]}" for slug in CLASS_SLUGS))
    return meta
