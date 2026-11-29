"""Рабочая проверка одного рукописного знака.

Вырежьте один знак из партии и передайте файл:
    python predict.py партия/знак.png
Папку с несколькими знаками тоже можно.
Высоту звука программа не называет: её читают по головке на стане.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from config import SLUG_TO_RU
from images import load_image_tensor
from model import load_trained


def report(path, model, classes, device):
    tensor = load_image_tensor(path).unsqueeze(0).to(device)
    with torch.no_grad():
        # Softmax переводит сырые оценки в доли, которые в сумме дают 1.
        probs = torch.softmax(model(tensor), dim=1)[0].cpu()
    order = sorted(range(len(classes)), key=lambda i: float(probs[i]), reverse=True)
    best, second = order[0], order[1]
    best_name = SLUG_TO_RU.get(classes[best], classes[best])
    second_name = SLUG_TO_RU.get(classes[second], classes[second])
    confidence = float(probs[best])
    print(f"Файл: {path}")
    print(f"Знак: {best_name}")
    print(f"Уверенность: {confidence:.0%}")
    print(f"Рядом по вероятности: {second_name} {float(probs[second]):.0%}")
    if confidence < 0.75:
        print("Мало уверенности. В партитуру так не ставьте, проверьте глазами.")
    print("Высоту звука здесь не смотрим. Её даёт положение головки на стане.")


def main():
    parser = argparse.ArgumentParser(description="Проверить рукописный нотный знак для работы")
    parser.add_argument("image", type=Path, help="PNG одного знака или папка с такими PNG")
    args = parser.parse_args()
    if not args.image.exists():
        raise SystemExit(f"Нет файла: {args.image}")
    files = sorted(args.image.glob("*.png")) if args.image.is_dir() else [args.image]
    if not files:
        raise SystemExit(f"В папке нет PNG: {args.image}")
    model, checkpoint, device = load_trained()
    classes = checkpoint["classes"]
    for path in files:
        report(path, model, classes, device)
        if len(files) > 1:
            print()


if __name__ == "__main__":
    main()
