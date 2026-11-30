"""Учить U-Net чистить страницу.

Большая часть шагов — синтетически испорченные страницы CVC-MUSCIMA,
писатели 1–40. Остальное — открытые сканы DIBCO 2009, 2011 и 2013.
H-DIBCO 2016 и писатели 41–50 в обучение не входят.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _entry in (str(ROOT), str(HERE)):
    while _entry in sys.path:
        sys.path.remove(_entry)
    sys.path.insert(0, _entry)

from classical import estimate_gap
from degrade import degrade
from model import UNet, WEIGHTS, device_of
from pages import ImagePool, dibco_pairs, ensure_music_pages, random_crop, read_gray, read_gt_ink


class MusicPool(ImagePool):
    def load(self, path):
        image = np.array(Image.open(path))
        return image, estimate_gap(image)


class DibcoPool(ImagePool):
    def load(self, pair):
        image_path, gt_path = pair
        gray = read_gray(image_path)
        ink = read_gt_ink(gt_path)
        if gray.shape != ink.shape:
            return None
        return gray, ink


def batch_from(music, dibco, rng, patch, batch, music_fraction):
    grays = []
    masks = []
    for _ in range(batch):
        use_music = music is not None and (dibco is None or rng.random() < music_fraction)
        if use_music:
            page, gap = music.take()
            context = int(min(page.shape[0], page.shape[1], patch * 2))
            y = int(rng.integers(0, page.shape[0] - context + 1))
            x = int(rng.integers(0, page.shape[1] - context + 1))
            clean = page[y : y + context, x : x + context]
            damaged = degrade(clean, rng, gap=gap)
            gray, ink = random_crop(damaged, clean < 128, rng, patch)
        else:
            loaded = None
            for _try in range(6):
                loaded = dibco.take()
                if loaded is not None:
                    break
            if loaded is None:
                continue
            gray, ink = random_crop(loaded[0], loaded[1], rng, patch)
        grays.append(np.ascontiguousarray(gray, dtype=np.float32) / 255.0)
        masks.append(np.ascontiguousarray(ink, dtype=np.float32))
    inputs = torch.from_numpy(np.stack(grays)[:, None])
    targets = torch.from_numpy(np.stack(masks)[:, None])
    return inputs, targets


def dice_loss(pred, target):
    pred = pred.flatten(1)
    target = target.flatten(1)
    overlap = (pred * target).sum(1)
    total = pred.sum(1) + target.sum(1)
    return (1.0 - (2.0 * overlap + 1.0) / (total + 1.0)).mean()


def main():
    parser = argparse.ArgumentParser(description="Обучить сеть очистки страницы")
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--patch", type=int, default=160)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--base", type=int, default=16)
    parser.add_argument("--music-fraction", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    args = parser.parse_args()

    torch.set_num_threads(4)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    device = device_of()
    print(f"Устройство: {device}", flush=True)

    music_paths = ensure_music_pages("train")
    music = MusicPool(music_paths, rng)
    train_pairs, test_pairs = dibco_pairs()
    dibco = DibcoPool(train_pairs, rng) if train_pairs else None
    print(
        f"Страниц нот: {len(music_paths)}. DIBCO в обучении: {len(train_pairs)}, отложено (2016): {len(test_pairs)}.",
        flush=True,
    )

    model = UNet(base=args.base).to(device)
    weights = sum(item.numel() for item in model.parameters() if item.requires_grad)
    print(f"Весов: {weights}", flush=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    bce = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([4.0], device=device))
    best = float("inf")
    smooth = None
    args.weights.parent.mkdir(parents=True, exist_ok=True)

    for step in range(1, args.steps + 1):
        model.train()
        inputs, targets = batch_from(music, dibco, rng, args.patch, args.batch, args.music_fraction)
        inputs = inputs.to(device)
        targets = targets.to(device)
        logits = model(inputs)
        loss = bce(logits, targets) + dice_loss(torch.sigmoid(logits), targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step > args.steps // 2:
            scale = 1.0 - (step - args.steps / 2) / (args.steps / 2)
            for group in optimizer.param_groups:
                group["lr"] = args.lr * max(scale, 0.05)
        value = float(loss.detach())
        smooth = value if smooth is None else 0.9 * smooth + 0.1 * value
        if smooth < best:
            best = smooth
        if step % 50 == 0 or step == args.steps:
            torch.save(
                {"state_dict": model.state_dict(), "base": args.base, "patch": args.patch, "step": step},
                args.weights,
            )
        if step == 1 or step % 50 == 0 or step == args.steps:
            print(f"шаг {step}/{args.steps}  потеря {value:.4f}  средняя {smooth:.4f}", flush=True)

    print(f"Веса: {args.weights}", flush=True)


if __name__ == "__main__":
    main()
