"""Общие настройки проекта. Меняйте размер и классы здесь, а не по разным файлам."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
IMAGE_DIR = DATA_DIR / "images"
CHECKPOINT_DIR = ROOT / "checkpoints"
CHECKPOINT_PATH = CHECKPOINT_DIR / "note_cnn.pt"

# 64, чтобы на картинке поместились стан, добавочные линейки и сам знак.
IMAGE_SIZE = 64
SEED = 42

# Короткое имя папки, метка в файле HOMUS, название по-русски.
# Узкий алфавит рукописной грамоты: длительности, паузы, ключи, знаки, такт.
# Октава в класс не входит: та же четверть на любой линейке — всё ещё четверть.
CLASSES = [
    ("whole", "Whole-Note", "целая нота"),
    ("half", "Half-Note", "половинная нота"),
    ("quarter", "Quarter-Note", "четвертная нота"),
    ("eighth", "Eighth-Note", "восьмая нота"),
    ("sixteenth", "Sixteenth-Note", "шестнадцатая нота"),
    ("quarter_rest", "Quarter-Rest", "четвертная пауза"),
    ("eighth_rest", "Eighth-Rest", "восьмая пауза"),
    ("g_clef", "G-Clef", "скрипичный ключ"),
    ("c_clef", "C-Clef", "альтовый ключ"),
    ("f_clef", "F-Clef", "басовый ключ"),
    ("sharp", "Sharp", "диез"),
    ("flat", "Flat", "бемоль"),
    ("natural", "Natural", "бекар"),
    ("barline", "Barline", "тактовая черта"),
    ("dot", "Dot", "точка"),
]
# Эти знаки можно сдвигать по вертикали: смысл длительности не меняется.
SHIFT_SLUGS = {
    "whole",
    "half",
    "quarter",
    "eighth",
    "sixteenth",
    "quarter_rest",
    "eighth_rest",
    "sharp",
    "flat",
    "natural",
    "dot",
}

CLASS_SLUGS = [item[0] for item in CLASSES]
HOMUS_TO_SLUG = {item[1]: item[0] for item in CLASSES}
SLUG_TO_RU = {item[0]: item[2] for item in CLASSES}

# Зеркало на GitHub надёжнее исходного сайта. Вторую ссылку пробуем, если первая недоступна.
HOMUS_URLS = [
    "https://github.com/apacha/OMR-Datasets/releases/download/datasets/HOMUS-2.0.zip",
    "http://grfia.dlsi.ua.es/homus/HOMUS.zip",
]
