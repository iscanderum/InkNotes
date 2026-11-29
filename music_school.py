"""Рукописные знаки на стане: разные октавы и такт.

Класс остаётся прежним. Сдвиг по линейкам учит сеть, что высокая и низкая
четверть — один и тот же знак. Высоту звука она не называет.
"""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from config import CLASS_SLUGS, HOMUS_TO_SLUG, IMAGE_DIR, IMAGE_SIZE, RAW_DIR, SEED, SHIFT_SLUGS, SLUG_TO_RU
from prepare_data import find_dataset_root, parse_strokes, render_strokes

STAFF_TEST = IMAGE_DIR / "staff_test"
META_PATH = IMAGE_DIR / "meta.json"


def split_name(musician):
    if musician <= 70:
        return "train"
    if musician <= 85:
        return "val"
    return "test"


def find_homus():
    root = find_dataset_root(RAW_DIR / "extracted")
    return root


def paste_dark(canvas, symbol, x0, y0):
    piece = np.asarray(symbol)
    height, width = piece.shape
    x1, y1 = x0 + width, y0 + height
    cx0, cy0 = max(0, x0), max(0, y0)
    cx1, cy1 = min(canvas.shape[1], x1), min(canvas.shape[0], y1)
    if cx0 >= cx1 or cy0 >= cy1:
        return
    sx0, sy0 = cx0 - x0, cy0 - y0
    region = canvas[cy0:cy1, cx0:cx1]
    canvas[cy0:cy1, cx0:cx1] = np.minimum(region, piece[sy0 : sy0 + (cy1 - cy0), sx0 : sx0 + (cx1 - cx0)])


def fit_symbol(symbol, max_side):
    symbol = symbol.convert("L")
    width, height = symbol.size
    scale = max_side / max(width, height, 1)
    return symbol.resize((max(1, int(width * scale)), max(1, int(height * scale))), Image.Resampling.BILINEAR)


def on_staff(symbol, rng, shift):
    """Знак на пятилинейном стане. shift=True — случайная октава и иногда тактовая черта."""
    size = IMAGE_SIZE
    image = Image.new("L", (size, size), 255)
    draw = ImageDraw.Draw(image)
    gap = 5
    top = 16
    for index in range(5):
        y = top + index * gap
        draw.line((1, y, size - 2, y), fill=214, width=1)
    steps = int(rng.integers(-6, 7)) if shift else 0
    symbol = fit_symbol(symbol, 40 if shift else 48)
    ink = np.array(symbol)
    # Чернила знака делаем чернее линеек, иначе штиль сливается со станом.
    ink = np.where(ink < 170, 0, 255).astype(np.uint8)
    symbol = Image.fromarray(ink)
    dark = np.argwhere(ink < 200)
    anchor_y = int(dark[:, 0].mean()) if len(dark) else symbol.height // 2
    anchor_x = int(dark[:, 1].mean()) if len(dark) else symbol.width // 2
    target_y = top + 2 * gap + steps * (gap // 2)
    note_x = size // 2 - anchor_x
    note_y = target_y - anchor_y
    center = target_y
    staff_hi, staff_lo = top, top + 4 * gap
    if center < staff_hi - 1 or center > staff_lo + 1:
        ledger = center
        step = gap if center < staff_hi else -gap
        for _ in range(6):
            if staff_hi - 1 <= ledger <= staff_lo + 1:
                break
            draw.line((size // 2 - 8, ledger, size // 2 + 8, ledger), fill=214, width=1)
            ledger += step
    if shift and float(rng.random()) < 0.5:
        bar_x = 4 if note_x > 8 else size - 5
        draw.line((bar_x, top, bar_x, top + 4 * gap), fill=30, width=2)
    canvas = np.array(image)
    paste_dark(canvas, symbol, note_x, note_y)
    return Image.fromarray(canvas)


def render_new_classes(root):
    """Классы, которых не было в первой версии: их рисуем из штрихов HOMUS."""
    counts = {slug: 0 for slug in CLASS_SLUGS}
    existing = {"whole", "half", "quarter", "eighth", "quarter_rest"}
    needed = set(CLASS_SLUGS) - existing
    files = []
    for path in sorted(root.rglob("*.txt")):
        try:
            musician = int(path.parent.name)
        except ValueError:
            continue
        label = path.read_text(encoding="utf-8", errors="replace").splitlines()
        if not label:
            continue
        slug = HOMUS_TO_SLUG.get(label[0].strip())
        if slug not in needed:
            continue
        files.append((musician, path, slug, label))
    for musician, path, slug, label in files:
        strokes = parse_strokes(label[1:])
        if not strokes:
            continue
        split = split_name(musician)
        out = IMAGE_DIR / split / slug / f"{musician}_{path.stem}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        if not out.exists():
            render_strokes(strokes).save(out)
        counts[slug] += 1
    return counts


def build_staff_views(rng):
    """Для каждого чистого знака — вариант на стане. В тест кладём только чужих музыкантов."""
    made = {"train": 0, "val": 0, "staff_test": 0}
    for slug in CLASS_SLUGS:
        sources = []
        for split in ("train", "val", "test"):
            folder = IMAGE_DIR / split / slug
            if not folder.is_dir():
                continue
            for path in sorted(folder.glob("*.png")):
                if path.name.startswith(("bad_", "garbage_", "filth_", "staff_")):
                    continue
                sources.append((split, path))
        for split, path in sources:
            symbol = Image.open(path).convert("L")
            placed = on_staff(symbol, rng, shift=slug in SHIFT_SLUGS)
            if split == "test":
                dest = STAFF_TEST / slug / f"staff_{path.stem}.png"
                bucket = "staff_test"
            else:
                dest = IMAGE_DIR / split / slug / f"staff_{path.stem}.png"
                bucket = split
            dest.parent.mkdir(parents=True, exist_ok=True)
            placed.save(dest)
            made[bucket] += 1
    return made


# На стане сеть чаще путает эти три знака. Их бледных копий кладём больше.
WEAK_ON_STAFF = {"eighth", "sharp", "dot"}


def fade_ink(image, rng):
    """Бледная копия плохого скана. Форма остаётся, чернила становятся серыми."""
    arr = np.array(image.convert("L")).astype(np.float32)
    lift = float(rng.integers(48, 92))
    arr = arr + (255.0 - arr) * (lift / 255.0)
    pale = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "L")
    return pale.filter(ImageFilter.GaussianBlur(radius=0.45))


def add_pale():
    """Учебные рукописные знаки ещё раз, бледнее. Тест чужих музыкантов не трогаем."""
    rng = np.random.default_rng(SEED + 11)
    made = 0
    for slug in CLASS_SLUGS:
        folder = IMAGE_DIR / "train" / slug
        if not folder.is_dir():
            continue
        sources = [
            path
            for path in sorted(folder.glob("*.png"))
            if not path.name.startswith(("pale_", "bad_", "garbage_", "filth_"))
        ]
        copies = 2 if slug in WEAK_ON_STAFF else 1
        for path in sources:
            symbol = Image.open(path).convert("L")
            for copy in range(copies):
                dest = folder / f"pale_{path.stem}_{copy}.png"
                if dest.exists():
                    continue
                if path.name.startswith("staff_"):
                    placed = symbol
                else:
                    placed = on_staff(symbol, rng, shift=slug in SHIFT_SLUGS)
                fade_ink(placed, rng).save(dest)
                made += 1
    print(f"Бледных учебных копий: {made}")
    return made


def hold_noise():
    """Сильный шум мешал учить форму. Убираем его из обучения, файлы не стираем."""
    hold = IMAGE_DIR.parent / "hold"
    moved = 0
    for slug in CLASS_SLUGS:
        folder = IMAGE_DIR / "train" / slug
        if not folder.is_dir():
            continue
        for path in list(folder.glob("garbage_*.png")) + list(folder.glob("filth_*.png")):
            target = hold / slug
            target.mkdir(parents=True, exist_ok=True)
            path.replace(target / path.name)
            moved += 1
    return moved


def add_school(force=False):
    meta = {}
    if META_PATH.is_file():
        meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    if meta.get("school", {}).get("done") and not force:
        print("Знаки на стане уже собраны.")
        return meta
    if force and STAFF_TEST.exists():
        import shutil
        shutil.rmtree(STAFF_TEST)
        for split in ("train", "val"):
            for slug in CLASS_SLUGS:
                folder = IMAGE_DIR / split / slug
                if folder.is_dir():
                    for path in folder.glob("staff_*.png"):
                        path.unlink()
    root = find_homus()
    class_counts = render_new_classes(root)
    rng = np.random.default_rng(SEED + 3)
    staff_counts = build_staff_views(rng)
    moved = hold_noise()
    meta["school"] = {
        "done": True,
        "new_class_files": class_counts,
        "staff": staff_counts,
        "noise_moved_aside": moved,
    }
    if "counts" not in meta:
        meta["counts"] = {}
    meta["counts"]["train"] = {
        slug: len(list((IMAGE_DIR / "train" / slug).glob("*.png"))) for slug in CLASS_SLUGS
    }
    META_PATH.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Новые классы:", {k: v for k, v in class_counts.items() if v})
    print("На стане:", staff_counts, "| шум убран из обучения:", moved)
    return meta


def score_staff():
    import torch
    from images import load_image_tensor
    from model import load_trained

    model, checkpoint, device = load_trained()
    classes = checkpoint["classes"]
    correct = total = 0
    per = {slug: [0, 0] for slug in classes}
    for slug in classes:
        folder = STAFF_TEST / slug
        if not folder.is_dir():
            continue
        for path in sorted(folder.glob("*.png")):
            tensor = load_image_tensor(path).unsqueeze(0).to(device)
            with torch.no_grad():
                guess = classes[int(model(tensor).argmax(1))]
            total += 1
            per[slug][1] += 1
            if guess == slug:
                correct += 1
                per[slug][0] += 1
    print(f"Тест на стане (чужие музыканты): {correct / total:.1%} ({correct} из {total})" if total else "пусто")
    for slug in classes:
        hit, count = per[slug]
        if count:
            print(f"  {SLUG_TO_RU.get(slug, slug):<22} {hit / count:6.1%}  ({hit} из {count})")
    return correct, total
