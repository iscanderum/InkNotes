"""Классифицировать один PNG с одним нарисованным знаком.

Пример: python predict.py data/images/test/quarter/86_86-89.png
Картинка может быть любого размера. Лучше светлый фон и без линеек стана.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from config import SLUG_TO_RU
from images import load_image_tensor
from model import load_trained


def main():
    parser = argparse.ArgumentParser(description="Узнать класс одного нотного знака на картинке")
    parser.add_argument("image", type=Path, help="путь к PNG")
    args = parser.parse_args()
    if not args.image.is_file():
        raise SystemExit(f"Нет файла: {args.image}")

    model, checkpoint, device = load_trained()
    classes = checkpoint.get("classes")
    tensor = load_image_tensor(args.image).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(tensor)
        # Здесь softmax нужен: хотим показать вероятности, а не сырые оценки.
        probs = torch.softmax(logits, dim=1)[0].cpu()

    order = sorted(range(len(classes)), key=lambda i: float(probs[i]), reverse=True)
    best = order[0]
    best_name = SLUG_TO_RU.get(classes[best], classes[best])
    print(f"Файл: {args.image}")
    print(f"Ответ: {best_name} ({classes[best]})  {float(probs[best]):.1%}")
    print("Все классы:")
    for index in order:
        slug = classes[index]
        name = SLUG_TO_RU.get(slug, slug)
        print(f"  {name:<20} {float(probs[index]):6.1%}")


if __name__ == "__main__":
    main()
