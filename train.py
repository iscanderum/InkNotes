"""Обучение: картинки -> логиты -> потеря -> шаг весов.

Тестовых музыкантов здесь не смотрим. Их оценку печатает evaluate.py.
"""

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from config import CHECKPOINT_DIR, CHECKPOINT_PATH, CLASS_SLUGS, IMAGE_SIZE, SEED
# Та же матрица, что в evaluate.py. Здесь она смотрит только проверочную часть, не тест.
from evaluate import collect_confusion, overall_accuracy
from images import NoteFolder, require_images
from model import NoteCNN


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_loader(split, batch_size, shuffle):
    require_images(split)
    dataset = NoteFolder(split)
    generator = None
    if shuffle:
        generator = torch.Generator()
        generator.manual_seed(SEED)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=0,  # одинаково работает в Colab и на Windows
    ), len(dataset)


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    correct = 0
    seen = 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        logits = model(images)
        # Кросс-энтропия сама считает softmax. Передавать вероятности не нужно.
        loss = criterion(logits, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        seen += labels.size(0)
    return total_loss / seen, correct / seen


def main():
    parser = argparse.ArgumentParser(description="Обучить маленькую сеть узнавать нотные знаки")
    parser.add_argument("--epochs", type=int, default=10, help="сколько раз пройти по обучающим картинкам")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3, help="размер шага Adam")
    args = parser.parse_args()

    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = "видеокарта" if device.type == "cuda" else "процессор"
    print(f"Устройство: {device_name} ({device})")

    train_loader, n_train = make_loader("train", args.batch_size, shuffle=True)
    val_loader, n_val = make_loader("val", args.batch_size, shuffle=False)
    print(f"Обучение: {n_train} картинок, проверка: {n_val}")

    model = NoteCNN().to(device)
    params = sum(p.numel() for p in model.parameters())
    print(f"Параметров: {params}")
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    best = -1.0
    best_epoch = 0
    for epoch in range(1, args.epochs + 1):
        loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        matrix = collect_confusion(model, val_loader, device, len(CLASS_SLUGS))
        correct, total = overall_accuracy(matrix)
        val_acc = correct / total
        # «обучение» считается по ходу эпохи, пока веса ещё меняются, поэтому
        # эта доля иногда ниже проверки. Проверка — уже на готовых весах.
        print(
            f"Эпоха {epoch:2d}/{args.epochs}  "
            f"потеря {loss:.3f}  обучение {train_acc:.1%}  проверка {val_acc:.1%}"
        )
        if val_acc > best:
            best = val_acc
            best_epoch = epoch
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "classes": CLASS_SLUGS,
                    "image_size": IMAGE_SIZE,
                    "val_accuracy": val_acc,
                    "epoch": epoch,
                    "epochs_ran": args.epochs,
                    "lr": args.lr,
                    "batch_size": args.batch_size,
                },
                CHECKPOINT_PATH,
            )

    print(f"Лучшая проверка: {best:.1%} на эпохе {best_epoch}")
    print(f"Веса: {CHECKPOINT_PATH}")
    print("Тест здесь не считаем — его печатает python evaluate.py")


if __name__ == "__main__":
    main()
