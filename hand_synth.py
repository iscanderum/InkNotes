"""Синтетические рукописные станы шести почерков.

Smashcima сюда не ставится: ему нужны стили MUSCIMA++ и отдельная сборка.
Вместо этого стан рисуется пером с разным просветом, наклоном и дрожанием.
Ключи и знаки альтерации, когда папка Fornés на месте, берутся с настоящих
сканов знаков. Штрих HOMUS, если он нашёлся, заменяет геометрическую головку.
Подпись — ровно те токены, которые нарисованы. В тест такие станы не кладутся.
"""

import math
import random
from pathlib import Path

from PIL import Image, ImageDraw

WRITERS = [
    {"name": "прямой", "gap": 18, "thick": 2, "slant": 0.0, "rx": 7, "ry": 5, "jitter": 0.4, "wave": 0.4},
    {"name": "наклонный", "gap": 16, "thick": 2, "slant": -0.22, "rx": 8, "ry": 5, "jitter": 0.9, "wave": 0.7},
    {"name": "широкий", "gap": 22, "thick": 3, "slant": 0.06, "rx": 9, "ry": 6, "jitter": 0.5, "wave": 0.5},
    {"name": "мелкий", "gap": 14, "thick": 1, "slant": 0.14, "rx": 6, "ry": 4, "jitter": 1.1, "wave": 1.0},
    {"name": "дрожащий", "gap": 17, "thick": 2, "slant": -0.1, "rx": 7, "ry": 5, "jitter": 1.7, "wave": 1.5},
    {"name": "жирный", "gap": 19, "thick": 3, "slant": 0.02, "rx": 8, "ry": 6, "jitter": 0.3, "wave": 0.3},
]
CLEF_DIR = {"G": "CLEF_Trebble", "F": "CLEF_Bass", "C": "CLEF_Alto"}
ACC_DIR = {
    "sharp": "ACCIDENTAL_Sharp",
    "flat": "ACCIDENTAL_Flat",
    "natural": "ACCIDENTAL_Natural",
    "double_sharp": "ACCIDENTAL_DoubSharp",
}
HOMUS_CLASS = {
    "whole": "Whole-Note",
    "half": "Half-Note",
    "quarter": "Quarter-Note",
    "eighth": "Eighth-Note",
    "sixteenth": "Sixteenth-Note",
    "rest-quarter": "Quarter-Rest",
    "rest-eighth": "Eighth-Rest",
}


def _jitter(point, rng, amount):
    x, y = point
    return x + rng.uniform(-amount, amount), y + rng.uniform(-amount, amount)


def _glyph(folder, rng):
    if folder is None or not folder.is_dir():
        return None
    files = list(folder.glob("*.bmp")) + list(folder.glob("*.png"))
    if not files:
        return None
    image = Image.open(rng.choice(files)).convert("L")
    # На сканах Fornés чернила то чёрные, то белые.
    if image.resize((1, 1)).getpixel((0, 0)) < 128:
        image = image.point(lambda value: 255 - value)
    bbox = image.point(lambda value: 0 if value < 180 else 255).getbbox()
    if not bbox:
        return None
    return image.crop(bbox)


def _paste(canvas, glyph, box):
    if glyph is None:
        return False
    left, top, right, bottom = box
    width = max(1, right - left)
    height = max(1, bottom - top)
    resized = glyph.resize((width, height), Image.Resampling.BILINEAR)
    mask = resized.point(lambda value: 255 if value < 160 else 0)
    canvas.paste(0, box, mask)
    return True


def _homus_index(root, limit=4000):
    found = {}
    if root is None or not Path(root).is_dir():
        return found
    wanted = set(HOMUS_CLASS.values())
    seen = 0
    for path in Path(root).rglob("*.txt"):
        seen += 1
        if seen > limit or wanted.issubset(found):
            break
        try:
            first = path.open(encoding="utf-8", errors="replace").readline().strip()
        except OSError:
            continue
        if first in wanted and first not in found:
            found[first] = path
    return found


def _homus_strokes(path):
    strokes = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines()[1:]:
        line = line.strip().strip(";")
        if not line or "," not in line:
            continue
        points = []
        for pair in line.split(";"):
            if "," not in pair:
                continue
            x_text, y_text = pair.split(",", 1)
            try:
                points.append((float(x_text), float(y_text)))
            except ValueError:
                continue
        if len(points) >= 2:
            strokes.append(points)
    return strokes


def _paint_strokes(draw, strokes, box, width):
    if not strokes:
        return False
    xs = [point[0] for stroke in strokes for point in stroke]
    ys = [point[1] for stroke in strokes for point in stroke]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span_x = max(1.0, max_x - min_x)
    span_y = max(1.0, max_y - min_y)
    left, top, right, bottom = box
    for stroke in strokes:
        mapped = []
        for x, y in stroke:
            px = left + (x - min_x) / span_x * (right - left)
            py = top + (y - min_y) / span_y * (bottom - top)
            mapped.append((px, py))
        draw.line(mapped, fill=0, width=width)
    return True


def _phrase(rng, writer_index):
    """Монодия из токенов, которые уже есть у сети этапа 3."""
    clef = rng.choice(["G", "F", "C"])
    line = {"G": 2, "F": 4, "C": 3}[clef]
    low, high = {"G": (0, 8), "F": (0, 8), "C": (0, 8)}[clef]
    tokens = [f"clef.{clef}-L{line}", "digit.4-L4", "digit.4-L2"]
    plan = []
    for bar in range(4):
        left = 4
        while left > 0:
            if left >= 2 and rng.random() < 0.18:
                dur, beats = "half", 2
            elif left >= 1 and rng.random() < 0.15:
                dur, beats = "rest-quarter", 1
            elif left >= 1 and rng.random() < 0.35:
                dur, beats = "eighth-pair", 1
            else:
                dur, beats = "quarter", 1
            if beats > left:
                dur, beats = "quarter", 1
            left -= beats
            plan.append(dur)
        plan.append("bar")
    for item in plan:
        if item == "bar":
            tokens.append("barline-L1")
            continue
        if item == "rest-quarter":
            tokens.append("rest.quarter-L3")
            continue
        if item == "eighth-pair":
            positions = [rng.randint(low, high) for _ in range(2)]
            for offset, pos in enumerate(positions):
                side = "Right" if offset == 0 else "Left"
                if rng.random() < 0.2:
                    tokens.append(f"accidental.{rng.choice(['sharp', 'flat', 'natural'])}-{_pos(pos)}")
                tokens.append(f"note.beamed{side}1-{_pos(pos)}")
            continue
        pos = rng.randint(low, high)
        if item == "quarter" and rng.random() < 0.15:
            tokens.append(f"accidental.{rng.choice(['sharp', 'flat'])}-{_pos(pos)}")
        tokens.append(f"note.{item}-{_pos(pos)}")
        if item == "quarter" and rng.random() < 0.12:
            # Точка в словаре PrIMuS стоит на пробеле.
            tokens.append(f"dot-{_pos(pos + 1 if pos % 2 == 0 else pos)}")
    return tokens, writer_index


def _pos(index):
    kind = "L" if index % 2 == 0 else "S"
    return f"{kind}{index // 2 + 1}"


def _index_of(name):
    number = int(name[1:])
    base = 2 * (number - 1)
    return base + 1 if name[0] == "S" else base


def render(tokens, writer, rng, fornes, homus):
    gap = writer["gap"]
    bottom = gap * 10
    height = gap * 16
    width = 36 + 34 * max(8, len(tokens))
    image = Image.new("L", (width, height), 255)
    draw = ImageDraw.Draw(image)
    for line in range(5):
        y = bottom - line * gap
        points = []
        x = 6
        while x < width - 6:
            points.append(_jitter((x, y + math.sin((x + line) / 28) * writer["wave"]), rng, writer["wave"] * 0.3))
            x += 6
        draw.line(points, fill=0, width=max(1, writer["thick"] - 1))
    x = 28
    beam_from = None
    for token in tokens:
        if token.startswith("clef."):
            sign = token.split(".")[1].split("-")[0]
            glyph = _glyph(fornes / CLEF_DIR[sign], rng) if fornes else None
            top = bottom - 4 * gap - gap
            if not _paste(image, glyph, (int(x), int(top), int(x + gap * 2.2), int(top + gap * 4.4))):
                draw.line([(x + 4, bottom - 3 * gap), (x + 4, bottom + gap)], fill=0, width=writer["thick"] + 1)
            x += gap * 2.6
            continue
        if token.startswith("digit."):
            digit = token.split(".")[1].split("-")[0]
            draw.text((x, bottom - 3 * gap), digit, fill=0)
            x += gap * 1.1
            continue
        if token.startswith("barline"):
            draw.line([(x, bottom - 4 * gap), (x, bottom)], fill=0, width=writer["thick"])
            x += gap * 1.3
            beam_from = None
            continue
        if token.startswith("accidental."):
            kind = token.split(".")[1].split("-")[0]
            pos = token.rsplit("-", 1)[-1]
            index = _index_of(pos)
            y = bottom - index * (gap / 2)
            glyph = _glyph(fornes / ACC_DIR[kind], rng) if fornes and kind in ACC_DIR else None
            box = (int(x), int(y - gap), int(x + gap), int(y + gap))
            if not _paste(image, glyph, box):
                draw.line([(x + 2, y - gap), (x + 2, y + gap)], fill=0, width=writer["thick"])
            x += gap * 1.15
            continue
        if token.startswith("dot-"):
            pos = token.split("-", 1)[1]
            index = _index_of(pos)
            y = bottom - index * (gap / 2)
            r = max(1, writer["thick"])
            draw.ellipse((x, y - r, x + 2 * r, y + r), fill=0)
            x += gap * 0.7
            continue
        if token.startswith("rest."):
            y = bottom - 2 * gap
            kind = "rest-eighth" if "eighth" in token else "rest-quarter"
            strokes = _homus_strokes(homus[HOMUS_CLASS[kind]]) if kind in HOMUS_CLASS and HOMUS_CLASS[kind] in homus else None
            box = (int(x), int(y - gap), int(x + gap * 1.2), int(y + gap))
            if not strokes or not _paint_strokes(draw, strokes, box, writer["thick"]):
                draw.rectangle((x, y, x + gap * 0.7, y + max(2, writer["thick"])), fill=0)
            x += gap * 1.8
            continue
        if token.startswith("note."):
            pos = token.rsplit("-", 1)[-1]
            index = _index_of(pos)
            y = bottom - index * (gap / 2.0)
            slant = writer["slant"] * gap * 2
            cx = x + slant * 0.15
            cy = y
            rx, ry = writer["rx"], writer["ry"]
            dur = token.split(".", 1)[1].split("-")[0]
            homus_name = None
            if dur.startswith("beamed"):
                homus_name = "Eighth-Note"
                filled = True
            else:
                filled = dur in ("quarter", "eighth", "sixteenth")
                homus_name = HOMUS_CLASS.get(dur)
            box = (int(cx - rx), int(cy - ry), int(cx + rx), int(cy + ry))
            strokes = _homus_strokes(homus[homus_name]) if homus_name and homus_name in homus else None
            if strokes:
                _paint_strokes(draw, strokes, box, max(1, writer["thick"] - 1))
            elif filled:
                draw.ellipse(box, fill=0)
            else:
                draw.ellipse(box, outline=0, width=writer["thick"])
            if dur != "whole":
                stem_x = cx + rx - 1
                stem_top = cy - gap * 2.4
                draw.line([(stem_x, cy), (stem_x + slant, stem_top)], fill=0, width=writer["thick"])
                if "beamedRight" in dur:
                    beam_from = (stem_x + slant, stem_top)
                elif "beamedLeft" in dur and beam_from:
                    draw.line([beam_from, (stem_x + slant, stem_top)], fill=0, width=writer["thick"] + 1)
                    beam_from = None
            x += gap * 2.1
    return image


def generate(dest, count, fornes_dir=None, homus_dir=None, seed=42):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    fornes = Path(fornes_dir) if fornes_dir else None
    if homus_dir is None:
        guess = Path(__file__).resolve().parent / "data" / "raw" / "stage4" / "homus"
        homus_dir = guess if guess.is_dir() else None
    homus = _homus_index(homus_dir)
    rng = random.Random(seed)
    rows = []
    for number in range(count):
        writer = WRITERS[number % len(WRITERS)]
        tokens, _index = _phrase(rng, number % len(WRITERS))
        image = render(tokens, writer, rng, fornes, homus)
        path = dest / f"writer-{number % len(WRITERS):02d}-{number:04d}.png"
        image.save(path)
        ink = 1.0 - (sum(image.getdata()) / (255 * image.width * image.height))
        if ink < 0.01:
            raise SystemExit(f"пустой синтетический стан {path}")
        rows.append(
            {
                "id": f"synth-{path.stem}",
                "image": path,
                "tokens": tokens,
                "document": f"synth-{writer['name']}-{number:04d}",
            }
        )
    return rows
