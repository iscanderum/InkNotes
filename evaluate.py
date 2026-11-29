"""Точность на тестовых музыкантах. Этих людей не было в обучении."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from torch.utils.data import DataLoader

from config import CHECKPOINT_DIR, SLUG_TO_RU
from images import NoteFolder, require_images
from model import load_trained


@torch.no_grad()
def collect_confusion(model, loader, device, n_classes):
    """Строка — верный класс, столбец — ответ сети."""
    model.eval()
    matrix = torch.zeros(n_classes, n_classes, dtype=torch.long)
    for images, labels in loader:
        predicted = model(images.to(device)).argmax(dim=1).cpu()
        for true_label, guess in zip(labels.tolist(), predicted.tolist()):
            matrix[true_label, guess] += 1
    return matrix


def overall_accuracy(matrix):
    correct = int(matrix.diag().sum())
    total = int(matrix.sum())
    return correct, total


def report(matrix, classes):
    correct, total = overall_accuracy(matrix)
    accuracy = correct / total if total else 0.0
    print(f"Картинок: {total}")
    print(f"Точность: {accuracy:.1%} ({correct} из {total})")

    recalls = []
    per_class = {}
    print("По классам (доля верных среди картинок этого класса):")
    for index, slug in enumerate(classes):
        row = int(matrix[index].sum())
        hit = int(matrix[index, index])
        recall = hit / row if row else 0.0
        recalls.append(recall)
        per_class[slug] = {"hit": hit, "total": row, "recall": recall}
        name = SLUG_TO_RU.get(slug, slug)
        print(f"  {name:<20} {recall:6.1%}  ({hit} из {row})")
    macro = sum(recalls) / len(recalls) if recalls else 0.0
    print(f"Среднее по классам: {macro:.1%}")

    print("Матрица ошибок (строка — верный класс, столбец — ответ):")
    header = " ".join(f"{slug:>14}" for slug in classes)
    print(f"{'':<14}{header}")
    for index, slug in enumerate(classes):
        cells = " ".join(f"{int(matrix[index, column]):>14}" for column in range(len(classes)))
        print(f"{slug:<14}{cells}")
    return {
        "test_accuracy": accuracy,
        "correct": correct,
        "total": total,
        "macro_recall": macro,
        "per_class": per_class,
        "confusion": matrix.tolist(),
    }


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Точность на отложенных картинках")
    parser.add_argument("--split", default="test", help="папка в data/images, по умолчанию test")
    parser.add_argument("--checkpoint", default=None, help="файл весов, по умолчанию checkpoints/note_cnn.pt")
    args = parser.parse_args()
    require_images(args.split)
    model, checkpoint, device = load_trained(args.checkpoint)
    classes = checkpoint.get("classes")
    dataset = NoteFolder(args.split, classes=classes)
    if len(dataset) == 0:
        raise SystemExit(f"Папка {args.split} пуста.")
    loader = DataLoader(dataset, batch_size=64, shuffle=False, num_workers=0)
    if "val_accuracy" in checkpoint:
        print(
            f"Взята эпоха {checkpoint.get('epoch')}, "
            f"на проверке она давала {checkpoint['val_accuracy']:.1%}"
        )
    matrix = collect_confusion(model, loader, device, len(classes))
    stats = report(matrix, classes)
    stats["val_accuracy"] = checkpoint.get("val_accuracy")
    stats["epoch"] = checkpoint.get("epoch")
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    name = "metrics" if args.split == "test" else f"metrics_{args.split}"
    if args.checkpoint:
        name += "_" + Path(args.checkpoint).stem
    out = CHECKPOINT_DIR / f"{name}.json"
    out.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Цифры сохранены: {out}")


if __name__ == "__main__":
    main()
