"""Делает из нормального знака отвратительную картинку и учит сеть узнавать его всё равно.

Подпись класса не меняется: портится только картинка. Проверочных музыкантов не трогаем.
Отдельная папка garbage_test — те же люди, что в тесте, но картинки испорчены. В обучение она не входит.
"""

import io
import json

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from config import CLASS_SLUGS, IMAGE_DIR, IMAGE_SIZE, SEED, SLUG_TO_RU
from images import letterbox

META_PATH = IMAGE_DIR / "meta.json"
GARBAGE_TEST = IMAGE_DIR / "garbage_test"


def ruin(image, rng):
    """Сжимает знак в несколько пикселей, затем jpeg, шум, пятна и чужие линейки."""
    image = image.convert("L")
    if float(np.asarray(image).mean()) < 127:
        image = Image.eval(image, lambda p: 255 - p)
    width, height = image.size
    long_side = max(width, height, 1)
    target = int(rng.integers(6, 12))
    scale = target / long_side
    tiny = image.resize(
        (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
        Image.Resampling.BILINEAR,
    )
    image = tiny.resize((max(width, 24), max(height, 24)), Image.Resampling.NEAREST)
    image = image.rotate(float(rng.uniform(-18, 18)), resample=Image.Resampling.BILINEAR, fillcolor=255)
    blur = float(rng.choice([0.0, 0.8, 1.5, 2.2]))
    if blur:
        image = image.filter(ImageFilter.GaussianBlur(radius=blur))
    pixels = np.asarray(image).astype(np.int16)
    # Смыть контраст: чернила серые, бумага тоже серая.
    pixels = (pixels - 128) * float(rng.uniform(0.25, 0.55)) + float(rng.integers(150, 210))
    pixels += rng.integers(-40, 41, pixels.shape)
    speckles = rng.random(pixels.shape) < 0.08
    pixels[speckles] = rng.choice([0, 255], size=int(speckles.sum()))
    image = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8), mode="L")
    draw = ImageDraw.Draw(image)
    for _ in range(int(rng.integers(2, 6))):
        y = int(rng.integers(0, max(image.height, 1)))
        draw.line((0, y, image.width, y + int(rng.integers(-2, 3))), fill=int(rng.integers(80, 190)), width=1)
    for _ in range(int(rng.integers(1, 4))):
        x = int(rng.integers(0, max(image.width, 1)))
        y = int(rng.integers(0, max(image.height, 1)))
        r = int(rng.integers(2, 8))
        draw.ellipse((x - r, y - r, x + r, y + r), fill=int(rng.integers(40, 230)))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=int(rng.integers(3, 8)))
    image = Image.open(buffer).convert("L")
    image = letterbox(image, IMAGE_SIZE)
    # Фон оставляем светлым, иначе загрузчик перепутает чернила с бумагой.
    arr = np.asarray(image).astype(np.int16)
    if float(arr.mean()) < 165:
        arr += int(175 - arr.mean())
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="L")


def _sources(split):
    """Только исходный HOMUS, без уже испорченных bad_."""
    pairs = []
    for slug in CLASS_SLUGS:
        folder = IMAGE_DIR / split / slug
        if not folder.is_dir():
            continue
        for path in sorted(folder.glob("*.png")):
            if path.name.startswith("bad_") or path.name.startswith("garbage_"):
                continue
            pairs.append((slug, path))
    return pairs


def _write_split(pairs, dest_root, prefix, seed):
    rng = np.random.default_rng(seed)
    counts = {slug: 0 for slug in CLASS_SLUGS}
    for index, (slug, path) in enumerate(pairs):
        ruined = ruin(Image.open(path), rng)
        out = dest_root / slug / f"{prefix}{index:05d}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        ruined.save(out)
        counts[slug] += 1
    return counts


def add_garbage(force=False):
    meta = {}
    if META_PATH.is_file():
        meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    if meta.get("garbage", {}).get("done") and not force:
        print("Отвратительные копии уже есть. Заново: python prepare_data.py --force")
        return meta

    for slug in CLASS_SLUGS:
        train_dir = IMAGE_DIR / "train" / slug
        if train_dir.is_dir():
            for path in train_dir.glob("garbage_*.png"):
                path.unlink()
    if GARBAGE_TEST.exists():
        import shutil
        shutil.rmtree(GARBAGE_TEST)

    train_pairs = _sources("train")
    # Две разные порчи на каждый чистый учебный знак.
    doubled = train_pairs + train_pairs
    train_counts = _write_split(doubled, IMAGE_DIR / "train", "garbage_", SEED + 7)
    test_counts = _write_split(_sources("test"), GARBAGE_TEST, "garbage_", SEED + 99)
    if "counts" in meta and "train" in meta["counts"]:
        for slug in CLASS_SLUGS:
            meta["counts"]["train"][slug] = len(list((IMAGE_DIR / "train" / slug).glob("*.png")))
    meta["garbage"] = {
        "done": True,
        "train_copies": train_counts,
        "garbage_test": test_counts,
        "note": "подписи те же, картинка испорчена; garbage_test в обучение не входит",
    }
    META_PATH.parent.mkdir(parents=True, exist_ok=True)
    META_PATH.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        "В обучение добавлено испорченных копий:",
        sum(train_counts.values()),
        "| отдельный грязный тест:",
        sum(test_counts.values()),
    )
    return meta


def score_garbage():
    """Точность на грязном тесте. Этих картинок в обучении не было."""
    import torch
    from model import load_trained
    from images import load_image_tensor

    model, checkpoint, device = load_trained()
    classes = checkpoint["classes"]
    correct = 0
    total = 0
    per = {slug: [0, 0] for slug in classes}
    mistakes = []
    for index, slug in enumerate(classes):
        folder = GARBAGE_TEST / slug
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
            elif len(mistakes) < 8:
                mistakes.append((path.name, slug, guess))
    accuracy = correct / total if total else 0
    print(f"Грязный тест: {accuracy:.1%} ({correct} из {total})")
    for slug in classes:
        hit, count = per[slug]
        name = SLUG_TO_RU.get(slug, slug)
        if count:
            print(f"  {name:<20} {hit / count:6.1%}  ({hit} из {count})")
    if mistakes:
        print("Промахи:", ", ".join(f"{a}:{b}->{c}" for a, b, c in mistakes))
    return accuracy, correct, total
