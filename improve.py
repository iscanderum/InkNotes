"""Сеть доучивается на своих ошибках и не забывает остальное.

Круг такой: проход по всем картинкам, потом список промахов,
потом новый проход, где ошибки встречаются чаще.
Список пишется в data/mistakes, следующий запуск продолжает с него.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from config import CHECKPOINT_DIR, CHECKPOINT_PATH, CLASS_SLUGS, DATA_DIR, IMAGE_SIZE, SEED
from images import NoteFolder, require_images
from model import NoteCNN
from train import Jitter, make_loader, set_seed, train_one_epoch
from evaluate import collect_confusion, overall_accuracy

MISTAKE_PATH = DATA_DIR / "mistakes" / "list.json"


class Review(Dataset):
    """Полная выборка плюс несколько лишних копий тех картинок, где сеть ошиблась."""

    def __init__(self, base, mistake_indices, copies):
        self.base = base
        self.order = list(range(len(base)))
        for index in mistake_indices:
            self.order.extend([index] * copies)

    def __len__(self):
        return len(self.order)

    def __getitem__(self, index):
        return self.base[self.order[index]]


def load_model(device):
    model = NoteCNN().to(device)
    best = -1.0
    if CHECKPOINT_PATH.is_file():
        previous = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
        if previous.get("classes") == CLASS_SLUGS and previous.get("image_size") == IMAGE_SIZE:
            model.load_state_dict(previous["state_dict"])
            best = float(previous.get("val_accuracy", -1))
            print(f"Беру уже обученные веса, проверка была {best:.1%}")
        else:
            print("Старые веса от другой задачи, учусь заново")
    return model, best


def find_mistakes(model, dataset, device):
    model.eval()
    bad = []
    loader = DataLoader(dataset, batch_size=128, shuffle=False, num_workers=0)
    offset = 0
    for images, labels in loader:
        predicted = model(images.to(device)).argmax(dim=1).cpu()
        for shift, (guess, truth) in enumerate(zip(predicted.tolist(), labels.tolist())):
            if guess != truth:
                path, _ = dataset.samples[offset + shift]
                bad.append(
                    {
                        "index": offset + shift,
                        "path": str(path),
                        "true": CLASS_SLUGS[truth],
                        "pred": CLASS_SLUGS[guess],
                    }
                )
        offset += len(labels)
    return bad


def save_mistakes(items, round_no):
    MISTAKE_PATH.parent.mkdir(parents=True, exist_ok=True)
    MISTAKE_PATH.write_text(
        json.dumps({"round": round_no, "count": len(items), "items": items}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def saved_indices(dataset):
    if not MISTAKE_PATH.is_file():
        return []
    stored = json.loads(MISTAKE_PATH.read_text(encoding="utf-8"))
    by_path = {str(path): index for index, (path, _) in enumerate(dataset.samples)}
    return [by_path[item["path"]] for item in stored.get("items", []) if item["path"] in by_path]


def validation_accuracy(model, loader, device):
    matrix = collect_confusion(model, loader, device, len(CLASS_SLUGS))
    correct, total = overall_accuracy(matrix)
    return correct / total if total else 0.0


def main():
    parser = argparse.ArgumentParser(description="Долгое обучение с доучиванием на ошибках")
    parser.add_argument("--rounds", type=int, default=4, help="сколько раз пересмотреть свои ошибки")
    parser.add_argument("--epochs", type=int, default=4, help="эпох в каждом круге")
    parser.add_argument("--copies", type=int, default=3, help="сколько лишних раз брать каждую ошибку")
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()

    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Устройство:", "видеокарта" if device.type == "cuda" else "процессор")
    require_images("train")
    plain = NoteFolder("train")
    val_loader, _n_val = make_loader("val", 64, shuffle=False)
    model, best = load_model(device)
    print(f"Параметров: {sum(p.numel() for p in model.parameters())}")
    print(f"Картинок: {len(plain)}")

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    lr = args.lr
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    mistake_indices = saved_indices(plain)
    stalled = 0
    print(f"Шаг обучения: {lr:.1e}")

    for round_no in range(1, args.rounds + 1):
        review = Jitter(Review(plain, mistake_indices, args.copies if mistake_indices else 0))
        loader = DataLoader(review, batch_size=64, shuffle=True, num_workers=0)
        print(
            f"Круг {round_no}/{args.rounds}: "
            f"в проходе {len(review)} картинок, из них ошибки ×{args.copies}: {len(mistake_indices)}"
        )
        for epoch in range(1, args.epochs + 1):
            print(f"  эпоха {epoch}/{args.epochs} считается...", flush=True)
            loss, train_acc = train_one_epoch(model, loader, criterion, optimizer, device)
            print(
                f"  эпоха {epoch}/{args.epochs} обучение готово: "
                f"потеря {loss:.3f}  обучение {train_acc:.1%}, проверяю...",
                flush=True,
            )
            val_acc = validation_accuracy(model, val_loader, device)
            print(
                f"  эпоха {epoch}/{args.epochs}  потеря {loss:.3f}  "
                f"обучение {train_acc:.1%}  проверка {val_acc:.1%}"
            )
            if val_acc > best:
                best = val_acc
                stalled = 0
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "state_dict": model.state_dict(),
                        "classes": CLASS_SLUGS,
                        "image_size": IMAGE_SIZE,
                        "val_accuracy": val_acc,
                        "round": round_no,
                        "epoch": epoch,
                    },
                    CHECKPOINT_PATH,
                )
            else:
                stalled += 1
                model.load_state_dict(best_state)
                lr = max(lr * 0.5, 1e-5)
                optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
                print(f"  проверка не выросла, вернул лучшие веса, шаг {lr:.1e}", flush=True)
        found = find_mistakes(model, plain, device)
        mistake_indices = [item["index"] for item in found]
        save_mistakes(found, round_no)
        print(f"Ошибок на учебных картинках: {len(found)} из {len(plain)}")
        if stalled >= args.epochs * 3 and round_no >= 3:
            print("Проверка больше не растёт, останавливаюсь")
            break

    print(f"Лучшая проверка: {best:.1%}")
    print(f"Веса: {CHECKPOINT_PATH}")
    print(f"Список ошибок: {MISTAKE_PATH}")


if __name__ == "__main__":
    main()
