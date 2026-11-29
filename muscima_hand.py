"""Рукописные знаки из MUSCIMA++ Яна Гайича.

Гайич не размечал «ноту» целиком. У него граф: головка, штиль, флажок,
балка. Ноту, которая выглядит как знак HOMUS, собираем по этому графу.
Балку в картинку не кладём: без флажка она неотличима от четверти,
а с чужой балкой это уже не один знак.

Писатели 41–50 в обучение не входят. Их картинки лежат в data/images/muscima.
Архив data/ не коммитится: у датасета лицензия CC-BY-NC-SA.
"""

import random
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from config import IMAGE_DIR

RAW = Path(__file__).resolve().parent / "data" / "raw" / "muscima" / "v1.0" / "data" / "cropobjects_withstaff"
HOLDOUT_FROM = 41
TRAIN_CAP = 1200
DIRECT = {
    "g-clef": "g_clef",
    "c-clef": "c_clef",
    "f-clef": "f_clef",
    "sharp": "sharp",
    "flat": "flat",
    "natural": "natural",
    "quarter_rest": "quarter_rest",
    "8th_rest": "eighth_rest",
    "thin_barline": "barline",
    "duration-dot": "dot",
}
NOTE_PARTS = {"stem", "8th_flag", "16th_flag", "ledger_line"}


def class_name(node):
    return node.findtext("ClassName") or node.findtext("MLClassName") or ""


def decode_rle(mask_string, height, width):
    """Раскладка маски так, как её пишет пакет mung: «1:5 0:11» и форма (высота, ширина)."""
    if not mask_string or ":" not in mask_string[:3]:
        return None
    flat = np.zeros(height * width, dtype=np.uint8)
    index = 0
    for piece in mask_string.split():
        kind, count = piece.split(":")
        count = int(count)
        if int(kind) == 1:
            flat[index : index + count] = 1
        index += count
    if index != height * width:
        return None
    return flat.reshape(height, width)


def load_page(path):
    nodes = {}
    for node in ET.parse(path).getroot().iter("CropObject"):
        cid = int(node.findtext("Id"))
        height = int(node.findtext("Height"))
        width = int(node.findtext("Width"))
        nodes[cid] = {
            "name": class_name(node),
            "top": int(node.findtext("Top")),
            "left": int(node.findtext("Left")),
            "height": height,
            "width": width,
            "out": [int(item) for item in (node.findtext("Outlinks") or "").split() if item],
            "mask": decode_rle(node.findtext("Mask") or "", height, width),
        }
    return nodes


def linked(nodes, ids):
    return [nodes[item] for item in ids if item in nodes]


def box_gap(a, b):
    """0, если рамки соприкасаются. Иначе зазор в пикселях по большей стороне."""
    dx = max(0, b["left"] - (a["left"] + a["width"]), a["left"] - (b["left"] + b["width"]))
    dy = max(0, b["top"] - (a["top"] + a["height"]), a["top"] - (b["top"] + b["height"]))
    return max(dx, dy)


def note_slug(nodes, head):
    """Длительность по связям Гайича. Балка, чужой флажок или штиль в стороне — не наш класс."""
    name = head["name"]
    if name not in ("notehead-full", "notehead-empty"):
        return None
    others = linked(nodes, head["out"])
    names = [item["name"] for item in others]
    stems = [item for item in others if item["name"] == "stem"]
    if any(item == "beam" for item in names):
        return None
    for stem in stems:
        if any(item["name"] == "beam" for item in linked(nodes, stem["out"])):
            return None
    flags = [item for item in names if item and item.endswith("_flag")]
    if any(item not in ("8th_flag", "16th_flag") for item in flags):
        return None
    if name == "notehead-empty" and not stems and not flags:
        return "whole"
    if len(stems) != 1 or box_gap(head, stems[0]) > 3:
        return None
    flag_nodes = [item for item in others if item["name"] in ("8th_flag", "16th_flag")]
    if any(box_gap(stems[0], item) > 4 for item in flag_nodes):
        return None
    if name == "notehead-empty" and not flags:
        return "half"
    if name != "notehead-full":
        return None
    if "16th_flag" in flags:
        return "sixteenth"
    if set(flags) == {"8th_flag"}:
        return "eighth"
    if not flags:
        return "quarter"
    return None


def glyph_parts(nodes, head, slug):
    if slug in DIRECT.values() and head["name"] in DIRECT:
        return [head]
    parts = [head]
    for item in linked(nodes, head["out"]):
        if item["name"] not in NOTE_PARTS:
            continue
        if item["name"] == "ledger_line" and box_gap(head, item) > 3:
            continue
        if slug == "quarter" and item["name"].endswith("_flag"):
            continue
        if slug == "eighth" and item["name"] == "16th_flag":
            continue
        parts.append(item)
    return parts


def render(parts, staff_lines):
    """Чёрные чернила на белой бумаге. Линейки стана только там, где они пересекают знак."""
    usable = [part for part in parts if part["mask"] is not None]
    if not usable:
        return None
    top = min(part["top"] for part in usable)
    left = min(part["left"] for part in usable)
    bottom = max(part["top"] + part["height"] for part in usable)
    right = max(part["left"] + part["width"] for part in usable)
    top -= 14
    bottom += 14
    left -= 8
    right += 8
    height = bottom - top
    width = right - left
    if height < 4 or width < 4 or height > 800 or width > 800:
        return None
    canvas = np.full((height, width), 255, dtype=np.uint8)

    def paint(part):
        mask = part["mask"]
        if mask is None:
            return
        y0 = part["top"] - top
        x0 = part["left"] - left
        y1 = min(height, y0 + part["height"])
        x1 = min(width, x0 + part["width"])
        my0 = max(0, -y0)
        mx0 = max(0, -x0)
        y0 = max(0, y0)
        x0 = max(0, x0)
        if y1 <= y0 or x1 <= x0:
            return
        piece = mask[my0 : my0 + (y1 - y0), mx0 : mx0 + (x1 - x0)]
        canvas[y0:y1, x0:x1][piece > 0] = 0

    for part in usable:
        paint(part)
    box_top, box_left = top, left
    box_bottom, box_right = bottom, right
    for line in staff_lines:
        if line["mask"] is None:
            continue
        if line["left"] + line["width"] < box_left or line["left"] > box_right:
            continue
        if line["top"] + line["height"] < box_top or line["top"] > box_bottom:
            continue
        paint(line)
    if int((canvas < 128).sum()) < 12:
        return None
    return Image.fromarray(canvas, mode="L")


def writer_number(path):
    match = re.search(r"W-(\d+)", path.name)
    return int(match.group(1)) if match else 0


def main():
    if not RAW.is_dir():
        raise SystemExit(f"Нет разметки MUSCIMA++ в {RAW}")
    for old in IMAGE_DIR.glob("**/mpp_*.png"):
        old.unlink()
    counts = defaultdict(int)
    for path in sorted(RAW.glob("*.xml")):
        writer = writer_number(path)
        split = "muscima" if writer >= HOLDOUT_FROM else "train"
        nodes = load_page(path)
        staff_lines = [node for node in nodes.values() if node["name"] == "staff_line"]
        page = path.stem
        for cid, node in nodes.items():
            slug = DIRECT.get(node["name"]) or note_slug(nodes, node)
            if slug is None:
                continue
            image = render(glyph_parts(nodes, node, slug), staff_lines)
            if image is None:
                continue
            folder = IMAGE_DIR / split / slug
            folder.mkdir(parents=True, exist_ok=True)
            image.save(folder / f"mpp_{page}_{cid}.png")
            counts[(split, slug)] += 1
        print(f"{path.name} писатель {writer} -> {split}", flush=True)

    rng = random.Random(42)
    for slug in sorted({item[1] for item in counts}):
        folder = IMAGE_DIR / "train" / slug
        files = list(folder.glob("mpp_*.png"))
        if len(files) <= TRAIN_CAP:
            continue
        rng.shuffle(files)
        for extra in files[TRAIN_CAP:]:
            extra.unlink()
        counts[("train", slug)] = TRAIN_CAP

    print("Собрано:")
    for split in ("train", "muscima"):
        print(f"  {split}")
        for slug in sorted(name for kind, name in counts if kind == split):
            print(f"    {slug:<16} {counts[(split, slug)]}")


if __name__ == "__main__":
    main()
