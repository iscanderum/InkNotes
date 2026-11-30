"""Страницы MUSCIMA++ и рамки знаков для детектора.

Берём 140 размеченных страниц CVC-MUSCIMA и XML MUSCIMA++ v2.0.
Писатели 41–50 в обучение не входят. Файлы лежат в data/ и в git не
коммитятся: у набора лицензия CC BY-NC-SA, только некоммерческое обучение.
Сканы филармонии сюда не кладём.
"""

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image

from config import RAW_DIR

IMAGES = RAW_DIR / "muscima" / "annotated" / "fulls"
ANNOTATIONS = RAW_DIR / "muscima" / "v2" / "v2.0" / "data" / "annotations"
MEASURES = RAW_DIR / "muscima" / "measures" / "json"

HOLDOUT_FROM = 41
VAL_FROM = 33

# Классы детектора. Текст отделён, чтобы буква не считалась нотным знаком.
CLASS_NAMES = [
    "notehead",
    "stem",
    "beam",
    "flag",
    "rest",
    "clef",
    "accidental",
    "barline",
    "dot",
    "slur",
    "group",
    "mark",
    "staff",
    "text",
]
STAFF_CLASS = CLASS_NAMES.index("staff")
TEXT_CLASS = CLASS_NAMES.index("text")
SYMBOL_CLASSES = [index for index, name in enumerate(CLASS_NAMES) if name not in {"staff", "text"}]

# Линейки и промежутки — не знаки. Их ищет отдельное правило по строкам.
SKIP = {"staffLine", "staffSpace"}

CLASS_OF = {
    "noteheadFull": 0,
    "noteheadHalf": 0,
    "noteheadWhole": 0,
    "noteheadFullSmall": 0,
    "graceNoteAcciaccatura": 0,
    "stem": 1,
    "beam": 2,
    "multipleNoteTremolo": 2,
    "flag8thDown": 3,
    "flag8thUp": 3,
    "flag16thUp": 3,
    "flag16thDown": 3,
    "rest8th": 4,
    "restQuarter": 4,
    "rest16th": 4,
    "restHalf": 4,
    "restWhole": 4,
    "multiMeasureRest": 4,
    "gClef": 5,
    "fClef": 5,
    "cClef": 5,
    "accidentalSharp": 6,
    "accidentalFlat": 6,
    "accidentalNatural": 6,
    "accidentalDoubleSharp": 6,
    "barline": 7,
    "barlineHeavy": 7,
    "measureSeparator": 7,
    "repeat": 7,
    "repeat1Bar": 7,
    "augmentationDot": 8,
    "repeatDot": 8,
    "slur": 9,
    "tie": 9,
    "staffGrouping": 10,
    "brace": 10,
    "bracket": 10,
    "legerLine": 11,
    "articulationStaccato": 11,
    "articulationAccent": 11,
    "articulationTenuto": 11,
    "keySignature": 11,
    "numeral0": 11,
    "numeral1": 11,
    "numeral2": 11,
    "numeral3": 11,
    "numeral4": 11,
    "numeral5": 11,
    "numeral6": 11,
    "numeral7": 11,
    "numeral8": 11,
    "timeSignature": 11,
    "timeSigCommon": 11,
    "ornamentTrill": 11,
    "ornament": 11,
    "fermataAbove": 11,
    "dynamicDiminuendoHairpin": 11,
    "dynamicCrescendoHairpin": 11,
    "tuple": 11,
    "tupleBracket": 11,
    "instrumentSpecific": 11,
    "glissando": 11,
    "unclassified": 11,
    "wiggleTrill": 11,
    "arpeggio": 11,
    "breathMark": 11,
    "horizontalSpanner": 11,
    "dottedHorizontalSpanner": 11,
    "otherNumericSign": 11,
    "volta": 11,
    "staff": 12,
}


def class_id(name):
    if name in SKIP:
        return None
    if name in CLASS_OF:
        return CLASS_OF[name]
    if name.startswith("character") or name.startswith("dynamicLetter") or name.endswith("Text"):
        return TEXT_CLASS
    raise KeyError(name)


def writer_number(path):
    return int(Path(path).stem.split("_W-")[1].split("_")[0])


def split_of(writer):
    if writer >= HOLDOUT_FROM:
        return "test"
    if writer >= VAL_FROM:
        return "val"
    return "train"


def load_boxes(path):
    boxes = []
    for node in ET.parse(path).getroot().iter("Node"):
        kind = class_id(node.findtext("ClassName"))
        if kind is None:
            continue
        boxes.append(
            (
                int(node.findtext("Left")),
                int(node.findtext("Top")),
                int(node.findtext("Width")),
                int(node.findtext("Height")),
                kind,
            )
        )
    return boxes


def catalog():
    """Все 140 страниц. Картинка и XML называются одинаково."""
    if not IMAGES.is_dir() or not ANNOTATIONS.is_dir():
        raise SystemExit(
            "Нет страниц MUSCIMA++. Нужны data/raw/muscima/annotated и v2, см. docs/DATA_SOURCES.md."
        )
    pages = []
    for xml_path in sorted(ANNOTATIONS.glob("*.xml")):
        image_path = IMAGES / f"{xml_path.stem}.png"
        if not image_path.is_file():
            raise SystemExit(f"Нет картинки для {xml_path.name}")
        writer = writer_number(xml_path)
        pages.append(
            {
                "stem": xml_path.stem,
                "image": image_path,
                "writer": writer,
                "split": split_of(writer),
                "boxes": load_boxes(xml_path),
            }
        )
    return pages


def open_page(path):
    return Image.open(path).convert("L")


def ink_array(image):
    """Чернила около 1, бумага около 0. В этих PNG ноты белые на чёрном поле."""
    gray = np.asarray(image, dtype=np.float32)
    if float(gray.mean()) < 128:
        return gray / 255.0
    return 1.0 - gray / 255.0
