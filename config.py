"""Общие настройки проекта. Меняйте размер и классы здесь, а не по разным файлам."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
IMAGE_DIR = DATA_DIR / "images"
CHECKPOINT_DIR = ROOT / "checkpoints"
CHECKPOINT_PATH = CHECKPOINT_DIR / "note_cnn.pt"

# 40, а не 28: у восьмой ноты должен поместиться флажок.
IMAGE_SIZE = 40
SEED = 42

# Короткое имя папки, метка в файле HOMUS, название по-русски.
CLASSES = [
    ("whole", "Whole-Note", "целая нота"),
    ("half", "Half-Note", "половинная нота"),
    ("quarter", "Quarter-Note", "четвертная нота"),
    ("eighth", "Eighth-Note", "восьмая нота"),
    ("quarter_rest", "Quarter-Rest", "четвертная пауза"),
]

CLASS_SLUGS = [item[0] for item in CLASSES]
HOMUS_TO_SLUG = {item[1]: item[0] for item in CLASSES}
SLUG_TO_RU = {item[0]: item[2] for item in CLASSES}

# Зеркало на GitHub надёжнее исходного сайта. Вторую ссылку пробуем, если первая недоступна.
HOMUS_URLS = [
    "https://github.com/apacha/OMR-Datasets/releases/download/datasets/HOMUS-2.0.zip",
    "http://grfia.dlsi.ua.es/homus/HOMUS.zip",
]
