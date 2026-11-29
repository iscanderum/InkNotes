"""Скачать HOMUS, нарисовать штрихи в картинки 40×40 и разложить по папкам.

В датасете не фотографии, а траектории пера: в каждой строке точки одного штриха, «x,y;x,y;...».
"""

import json
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from PIL import Image, ImageDraw

from config import (
    CLASS_SLUGS,
    HOMUS_TO_SLUG,
    HOMUS_URLS,
    IMAGE_DIR,
    IMAGE_SIZE,
    RAW_DIR,
    SLUG_TO_RU,
)

META_PATH = IMAGE_DIR / "meta.json"
# Рисуем крупно и уменьшаем: линия получается мягкой, а не лесенкой из пикселей.
CANVAS = 160
LINE_WIDTH = 5


def zip_ok(path):
    if not Path(path).is_file():
        return False
    try:
        with zipfile.ZipFile(path) as archive:
            return archive.testzip() is None
    except zipfile.BadZipFile:
        return False


def download_homus():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = RAW_DIR / "HOMUS.zip"
    if zip_ok(zip_path):
        print(f"Архив уже скачан: {zip_path}")
        return zip_path, "cache"
    errors = []
    tmp = RAW_DIR / "HOMUS.zip.part"
    for url in HOMUS_URLS:
        print(f"Скачиваю {url}")
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "inknotes-learning/0.1"})
            with urllib.request.urlopen(request, timeout=120) as response, tmp.open("wb") as out:
                shutil.copyfileobj(response, out)
            if zip_ok(tmp):
                tmp.replace(zip_path)
                print(f"Сохранено: {zip_path}")
                return zip_path, url
            errors.append(f"{url}: архив повреждён")
            tmp.unlink(missing_ok=True)
        except Exception as exc:
            errors.append(f"{url}: {exc}")
            if tmp.exists():
                tmp.unlink()
    raise SystemExit("Не удалось скачать HOMUS:\n" + "\n".join(errors))


def extract_homus(zip_path):
    marker = RAW_DIR / "extracted"
    if marker.is_dir() and any(marker.rglob("*.txt")):
        return find_dataset_root(marker)
    if marker.exists():
        shutil.rmtree(marker)
    marker.mkdir(parents=True)
    print("Распаковываю архив...")
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(marker)
    return find_dataset_root(marker)


def find_dataset_root(folder):
    best = None
    best_count = 0
    for path in folder.rglob("*"):
        if not path.is_dir():
            continue
        count = sum(1 for _ in path.glob("*/*.txt"))
        if count > best_count:
            best, best_count = path, count
    if best is None:
        raise SystemExit(f"В {folder} нет папок со штрихами HOMUS.")
    return best


def parse_strokes(lines):
    strokes = []
    for line in lines:
        points = []
        for token in line.replace(" ", "").split(";"):
            if not token or "," not in token:
                continue
            left, right = token.split(",", 1)
            try:
                points.append((float(left), float(right)))
            except ValueError:
                continue
        if points:
            strokes.append(points)
    return strokes


def render_strokes(strokes):
    """Уложить знак в квадрат и вернуть картинку чёрным по белому."""
    xs = [point[0] for stroke in strokes for point in stroke]
    ys = [point[1] for stroke in strokes for point in stroke]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span = max(max_x - min_x, max_y - min_y, 1.0)
    inner = CANVAS * 0.76
    scale = inner / span
    offset_x = (CANVAS - (max_x - min_x) * scale) / 2 - min_x * scale
    offset_y = (CANVAS - (max_y - min_y) * scale) / 2 - min_y * scale

    image = Image.new("L", (CANVAS, CANVAS), 255)
    draw = ImageDraw.Draw(image)
    radius = LINE_WIDTH
    for stroke in strokes:
        mapped = [(x * scale + offset_x, y * scale + offset_y) for x, y in stroke]
        if len(mapped) == 1:
            x, y = mapped[0]
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=0)
            continue
        draw.line(mapped, fill=0, width=LINE_WIDTH, joint="curve")
    return image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.LANCZOS)


def collect_records(root):
    records = []
    for path in sorted(root.rglob("*.txt")):
        try:
            musician = int(path.parent.name)
        except ValueError:
            continue
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        if not lines:
            continue
        slug = HOMUS_TO_SLUG.get(lines[0].strip())
        if slug is None:
            continue
        records.append((musician, path, slug))
    if not records:
        raise SystemExit("Не нашёл файлов нужных классов. Проверьте архив HOMUS.")
    return records


def split_of(musician, musicians):
    """70% людей — обучение, 15% — проверка, остальные — тест. Один человек только в одной части."""
    n_train = int(len(musicians) * 0.70)
    n_val = int(len(musicians) * 0.15)
    if musician in musicians[:n_train]:
        return "train"
    if musician in musicians[n_train : n_train + n_val]:
        return "val"
    return "test"


def already_ready():
    if not META_PATH.is_file():
        return False
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    if meta.get("image_size") != IMAGE_SIZE or meta.get("classes") != CLASS_SLUGS:
        return False
    for split in ("train", "val", "test"):
        for slug in CLASS_SLUGS:
            if not any((IMAGE_DIR / split / slug).glob("*.png")):
                return False
    return True


def prepare(force=False):
    if already_ready() and not force:
        meta = json.loads(META_PATH.read_text(encoding="utf-8"))
        print("Картинки уже готовы. Чтобы нарисовать заново: python prepare_data.py --force")
        print_counts(meta["counts"])
        return meta

    zip_path, source = download_homus()
    root = extract_homus(zip_path)
    records = collect_records(root)
    musicians = sorted({musician for musician, _, _ in records})
    print(
        f"Музыкантов: {len(musicians)}. "
        f"Обучение {int(len(musicians) * 0.70)}, "
        f"проверка {int(len(musicians) * 0.15)}, "
        f"тест {len(musicians) - int(len(musicians) * 0.70) - int(len(musicians) * 0.15)}."
    )
    print("Один и тот же почерк не попадает сразу в обучение и в тест.")

    if IMAGE_DIR.exists():
        shutil.rmtree(IMAGE_DIR)
    counts = {split: {slug: 0 for slug in CLASS_SLUGS} for split in ("train", "val", "test")}
    skipped = 0
    for index, (musician, path, slug) in enumerate(records, start=1):
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        strokes = parse_strokes(lines[1:])
        if not strokes:
            skipped += 1
            continue
        split = split_of(musician, musicians)
        out_dir = IMAGE_DIR / split / slug
        out_dir.mkdir(parents=True, exist_ok=True)
        render_strokes(strokes).save(out_dir / f"{musician}_{path.stem}.png")
        counts[split][slug] += 1
        if index % 500 == 0:
            print(f"  нарисовано {index} из {len(records)}")

    meta = {
        "dataset": "HOMUS-2.0",
        "source": source,
        "image_size": IMAGE_SIZE,
        "classes": CLASS_SLUGS,
        "class_names_ru": SLUG_TO_RU,
        "musicians": {
            "train": [m for m in musicians if split_of(m, musicians) == "train"],
            "val": [m for m in musicians if split_of(m, musicians) == "val"],
            "test": [m for m in musicians if split_of(m, musicians) == "test"],
        },
        "counts": counts,
        "skipped_empty": skipped,
    }
    META_PATH.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Пустые файлы пропущены: {skipped}")
    print_counts(counts)
    print(f"Готово: {IMAGE_DIR}")
    return meta


def print_counts(counts):
    header = f"{'часть':<8}" + "".join(f"{slug:>14}" for slug in CLASS_SLUGS)
    print(header)
    for split in ("train", "val", "test"):
        row = counts[split]
        total = sum(row.values())
        body = "".join(f"{row[slug]:>14}" for slug in CLASS_SLUGS)
        print(f"{split:<8}{body}   всего {total}")


def main():
    force = "--force" in sys.argv
    prepare(force=force)
    # Плохие сканы из открытых наборов. Тестовых музыкантов это не касается.
    from ugly_data import add_ugly
    add_ugly(force=force)
    from garbage import add_garbage
    add_garbage(force=force)
    from music_school import add_school
    add_school(force=force)


if __name__ == "__main__":
    main()
