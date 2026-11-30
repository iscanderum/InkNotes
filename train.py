"""Обучение: картинки -> логиты -> потеря -> шаг весов.

Тестовых музыкантов здесь не смотрим. Их оценку печатает evaluate.py.
"""

import argparse
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from config import CHECKPOINT_DIR, CHECKPOINT_PATH, CLASS_SLUGS, IMAGE_SIZE, SEED

LIVE_PATH = CHECKPOINT_DIR / "live.json"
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


class Jitter(Dataset):
    """Сдвиг и поворот плюс порча снимка.

    Контраст, мыло, крупные пиксели и грубые ступени яркости — по смыслу
    обучения oemer. Тень, смаз и зерно — по рецепту Camera-PrIMuS
    (Кальво-Сарагоса и Рисо): так они портили страницу, чтобы она стала
    похожа на снимок плохой камеры. На знаке 64×64 те же приёмы короче,
    чем на целой странице. Код свой.
    """

    def __init__(self, base):
        self.base = base

    def __len__(self):
        return len(self.base)

    def _photo(self, image):
        contrast = random.uniform(0.55, 1.35)
        image = (image * contrast).clamp(0, 1)
        kind = random.randrange(4)
        if kind == 1:
            image = F.avg_pool2d(image.unsqueeze(0), 3, stride=1, padding=1).squeeze(0)
        elif kind == 2:
            small = max(16, int(image.shape[-1] * random.uniform(0.45, 0.75)))
            tiny = F.interpolate(image.unsqueeze(0), size=small, mode="bilinear", align_corners=False)
            image = F.interpolate(tiny, size=image.shape[-1], mode="nearest").squeeze(0)
        elif kind == 3:
            levels = random.choice((6, 8, 12))
            image = (image * levels).round().clamp(0, levels) / levels
        return image

    def __getitem__(self, index):
        image, label = self.base[index]
        angle = random.uniform(-10, 10) * math.pi / 180
        scale = random.uniform(0.88, 1.12)
        shift_x = random.uniform(-0.08, 0.08)
        shift_y = random.uniform(-0.08, 0.08)
        cos = math.cos(angle) * scale
        sin = math.sin(angle) * scale
        theta = image.new_tensor([[cos, -sin, shift_x], [sin, cos, shift_y]]).unsqueeze(0)
        grid = F.affine_grid(theta, (1, 1, image.shape[1], image.shape[2]), align_corners=False)
        image = F.grid_sample(image.unsqueeze(0), grid, align_corners=False, padding_mode="zeros")
        image = self._camera(self._photo(image.squeeze(0)))
        return self._gap(image), label

    def _camera(self, image):
        """Тень, смаз и зерно. На странице Camera-PrIMuS это shade, motion-blur и noise."""
        if random.random() < 0.5:
            ramp = torch.linspace(random.uniform(0.55, 0.85), random.uniform(1.05, 1.3), image.shape[-1], device=image.device)
            if random.random() < 0.5:
                image = image * ramp.view(1, 1, -1)
            else:
                image = image * ramp.view(1, -1, 1)
            image = image.clamp(0, 1)
        if random.random() < 0.5:
            length = random.choice((3, 5))
            kernel = image.new_zeros(length, length)
            if random.randrange(3) == 0:
                for offset in range(length):
                    kernel[offset, offset] = 1
            elif random.randrange(2) == 0:
                kernel[length // 2, :] = 1
            else:
                kernel[:, length // 2] = 1
            kernel = kernel / kernel.sum()
            blurred = F.conv2d(image.unsqueeze(0), kernel.view(1, 1, length, length), padding=length // 2)
            image = blurred.squeeze(0).clamp(0, 1)
        if random.random() < 0.5:
            grain = torch.randn_like(image) * random.uniform(0.03, 0.08)
            image = (image + grain).clamp(0, 1)
        return image

    def _gap(self, image):
        """Дырка в штрихе. Так учат рукописный текст: буква читается, даже если кусок чернил пропал."""
        if random.random() > 0.5:
            return image
        _, height, width = image.shape
        gap_h = random.randint(max(2, height // 10), max(3, height // 4))
        gap_w = random.randint(max(2, width // 10), max(3, width // 4))
        y0 = random.randint(0, height - gap_h)
        x0 = random.randint(0, width - gap_w)
        image = image.clone()
        image[:, y0 : y0 + gap_h, x0 : x0 + gap_w] = 0
        return image


def make_loader(split, batch_size, shuffle, pin_memory=False, workers=0):
    require_images(split)
    dataset = NoteFolder(split)
    if shuffle:
        dataset = Jitter(dataset)
    generator = None
    if shuffle:
        generator = torch.Generator()
        generator.manual_seed(SEED)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=workers,
        pin_memory=pin_memory,
    ), len(dataset)


def train_one_epoch(model, loader, criterion, optimizer, device, on_batch=None):
    model.train()
    total_loss = 0.0
    correct = 0
    seen = 0
    total = len(loader.dataset)
    n_batches = len(loader)
    for batch_index, (images, labels) in enumerate(loader, start=1):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        # Кросс-энтропия сама считает softmax. Передавать вероятности не нужно.
        loss = criterion(logits, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        seen += labels.size(0)
        if on_batch and (batch_index == 1 or batch_index % 10 == 0 or batch_index == n_batches):
            on_batch(batch_index, n_batches, total_loss / seen, correct / seen, seen, total)
    return total_loss / seen, correct / seen


def main():
    parser = argparse.ArgumentParser(description="Обучить сеть узнавать рукописные нотные знаки")
    parser.add_argument("--epochs", type=int, default=16, help="сколько раз пройти по обучающим картинкам")
    parser.add_argument("--batch-size", type=int, default=None, help="по умолчанию 256 на видеокарте и 64 на процессоре")
    parser.add_argument("--lr", type=float, default=1e-3, help="размер шага Adam")
    parser.add_argument("--resume", action="store_true", help="продолжить с checkpoints/note_cnn.pt")
    parser.add_argument("--save", type=Path, default=CHECKPOINT_PATH, help="куда писать веса")
    parser.add_argument("--reset-best", action="store_true", help="не держаться за старую проверку")
    args = parser.parse_args()

    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        device_name = torch.cuda.get_device_name(0)
    else:
        device_name = "процессор"
    if args.batch_size is None:
        args.batch_size = 256 if device.type == "cuda" else 64
    workers = 2 if device.type == "cuda" else 0
    print(f"Устройство: {device_name} ({device}), пачка {args.batch_size}")

    train_loader, n_train = make_loader(
        "train", args.batch_size, shuffle=True, pin_memory=device.type == "cuda", workers=workers
    )
    val_loader, n_val = make_loader("val", args.batch_size, shuffle=False, pin_memory=device.type == "cuda")
    print(f"Обучение: {n_train} картинок, проверка: {n_val}")

    model = NoteCNN().to(device)
    previous = None
    if args.resume and CHECKPOINT_PATH.is_file():
        previous = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
        if previous.get("classes") != CLASS_SLUGS or previous.get("image_size") != IMAGE_SIZE:
            raise SystemExit("Классы или размер входа в весах не совпадают с config.py. Запустите без --resume.")
        model.load_state_dict(previous["state_dict"])
        print(f"Продолжаю с эпохи {previous.get('epoch')}, проверка тогда была {previous.get('val_accuracy', 0):.1%}")
    params = sum(p.numel() for p in model.parameters())
    print(f"Параметров: {params}")
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    if previous is not None and "optimizer" in previous and "scheduler" in previous:
        if previous["scheduler"].get("T_max") != args.epochs:
            raise SystemExit(
                f"Расписание в весах рассчитано на {previous['scheduler'].get('T_max')} эпох, "
                f"сейчас {args.epochs}. Запустите без --resume."
            )
        optimizer.load_state_dict(previous["optimizer"])
        scheduler.load_state_dict(previous["scheduler"])
        print("AdamW и расписание шага восстановлены из весов.")
    elif previous is not None:
        print("В файле весов нет состояния AdamW. Шаг и расписание начинаются заново.")

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    best = -1.0
    best_epoch = 0
    start_epoch = 1
    if previous is not None and not args.reset_best:
        # Не затирать уже сохранённую проверку более слабой эпохой.
        best = float(previous.get("val_accuracy", -1.0))
        best_epoch = int(previous.get("epoch") or 0)
        if "scheduler" in previous:
            start_epoch = best_epoch + 1
    history = []

    def publish(running):
        LIVE_PATH.write_text(
            json.dumps(
                {
                    "running": running,
                    "epochs": args.epochs,
                    "best_val": best,
                    "best_epoch": best_epoch,
                    "history": history,
                    "classes": len(CLASS_SLUGS),
                    "train_images": n_train,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    publish(True)
    if start_epoch > args.epochs:
        print(f"Уже сделано {start_epoch - 1} из {args.epochs}")
        return
    for epoch in range(start_epoch, args.epochs + 1):
        print(f"Эпоха {epoch}/{args.epochs} считается...", flush=True)

        def on_batch(batch_index, n_batches, run_loss, run_acc, seen, total):
            if batch_index == 1 or batch_index % 40 == 0 or batch_index == n_batches:
                print(f"    {seen}/{total}  потеря {run_loss:.3f}  обучение {run_acc:.1%}", flush=True)

        loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, on_batch=on_batch
        )
        matrix = collect_confusion(model, val_loader, device, len(CLASS_SLUGS))
        correct, total = overall_accuracy(matrix)
        val_acc = correct / total
        # «обучение» считается по ходу эпохи, пока веса ещё меняются, поэтому
        # эта доля иногда ниже проверки. Проверка — уже на готовых весах.
        history.append(
            {"epoch": epoch, "loss": round(loss, 4), "train_acc": train_acc, "val_acc": val_acc}
        )
        publish(True)
        print(
            f"Эпоха {epoch:2d}/{args.epochs}  "
            f"потеря {loss:.3f}  обучение {train_acc:.1%}  проверка {val_acc:.1%}"
        )
        scheduler.step()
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
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                },
                args.save,
            )

    publish(False)
    print(f"Лучшая проверка: {best:.1%} на эпохе {best_epoch}")
    print(f"Веса: {args.save}")
    print("Тест здесь не считаем — его печатает python evaluate.py")


if __name__ == "__main__":
    main()
