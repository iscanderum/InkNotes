"""Детектор знаков на целой рукописной странице.

Не режет чернила на куски. На уменьшенной странице сеть сама ставит рамку
на головку, штиль, ребро, ключ и остальные знаки по отдельности. Скоба и
текст — свои классы, они не прилипают к нотам.

Писатели 41–50 только для отчёта. Веса пишутся в checkpoints/ и в git не входят.
"""

import argparse
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw

from config import CHECKPOINT_DIR, SEED
from page_detect import detect, f1, match_boxes, match_lines
from symbol_pages import (
    CLASS_NAMES,
    MEASURES,
    STAFF_CLASS,
    SYMBOL_CLASSES,
    TEXT_CLASS,
    catalog,
    ink_array,
    open_page,
)

SYMBOL_SET = set(SYMBOL_CLASSES)

STRIDE = 4
SLOTS = 2
MAX_SIDE = 1600
CHECKPOINT = CHECKPOINT_DIR / "symbol_detector.pt"
N_CLASSES = len(CLASS_NAMES)


def _block(in_channels, out_channels, stride):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
        nn.GroupNorm(8, out_channels),
        nn.ReLU(inplace=True),
    )


class SymbolNet(nn.Module):
    """Сетка с шагом 4 пикселя. В клетке до двух знаков: объект, рамка, класс."""

    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(
            _block(1, 32, 2),
            _block(32, 48, 2),
            _block(48, 96, 1),
            _block(96, 128, 1),
        )
        self.head = nn.Conv2d(128, SLOTS * (1 + 4 + N_CLASSES), 1)
        nn.init.constant_(self.head.bias, 0.0)
        with torch.no_grad():
            width = 1 + 4 + N_CLASSES
            for slot in range(SLOTS):
                self.head.bias[slot * width] = -2.2

    def forward(self, image):
        raw = self.head(self.backbone(image))
        batch, _, height, width = raw.shape
        raw = raw.view(batch, SLOTS, 1 + 4 + N_CLASSES, height, width)
        return raw


def fit_page(image, boxes, scale=1.0):
    """Уменьшить длинную сторону до MAX_SIDE. Рамки в пикселях новой картинки."""
    width, height = image.size
    ratio = (MAX_SIDE * scale) / max(width, height)
    new_w = max(1, int(round(width * ratio)))
    new_h = max(1, int(round(height * ratio)))
    resized = image.resize((new_w, new_h), Image.Resampling.BILINEAR)
    pad_w = (STRIDE - new_w % STRIDE) % STRIDE
    pad_h = (STRIDE - new_h % STRIDE) % STRIDE
    ink = ink_array(resized)
    if pad_w or pad_h:
        ink = np.pad(ink, ((0, pad_h), (0, pad_w)))
    tensor = torch.from_numpy(ink).unsqueeze(0)
    scaled = []
    labels = []
    for left, top, box_w, box_h, kind in boxes:
        scaled.append((left * ratio, top * ratio, box_w * ratio, box_h * ratio))
        labels.append(kind)
    return tensor, scaled, labels, ratio


def build_targets(boxes, labels, feat_h, feat_w):
    obj = torch.zeros(SLOTS, feat_h, feat_w)
    geo = torch.zeros(SLOTS, 4, feat_h, feat_w)
    cls = torch.zeros(SLOTS, feat_h, feat_w, dtype=torch.long)
    cells = {}
    for box, label in zip(boxes, labels):
        left, top, box_w, box_h = box
        if box_w < 1 or box_h < 1:
            continue
        center_x = left + box_w / 2
        center_y = top + box_h / 2
        cell_x = int(center_x // STRIDE)
        cell_y = int(center_y // STRIDE)
        if not (0 <= cell_x < feat_w and 0 <= cell_y < feat_h):
            continue
        cells.setdefault((cell_y, cell_x), []).append((box_w * box_h, box, label, center_x, center_y))
    for (cell_y, cell_x), items in cells.items():
        items.sort()
        for slot, (_, box, label, center_x, center_y) in enumerate(items[:SLOTS]):
            _, _, box_w, box_h = box
            obj[slot, cell_y, cell_x] = 1.0
            geo[slot, 0, cell_y, cell_x] = center_x / STRIDE - cell_x
            geo[slot, 1, cell_y, cell_x] = center_y / STRIDE - cell_y
            geo[slot, 2, cell_y, cell_x] = math.log(max(box_w, 1.0) / STRIDE)
            geo[slot, 3, cell_y, cell_x] = math.log(max(box_h, 1.0) / STRIDE)
            cls[slot, cell_y, cell_x] = label
    return obj, geo, cls


def detection_loss(raw, obj, geo, cls, class_weight):
    obj_logit = raw[0, :, 0]
    geo_pred = raw[0, :, 1:5]
    cls_logit = raw[0, :, 5:]
    bce = F.binary_cross_entropy_with_logits(obj_logit, obj, reduction="none")
    prob = torch.sigmoid(obj_logit)
    pt = torch.where(obj > 0.5, prob, 1.0 - prob)
    loss_obj = ((1.0 - pt) ** 2 * bce).mean()
    positive = obj > 0.5
    if not bool(positive.any()):
        return loss_obj, loss_obj.detach(), obj.new_zeros(()), obj.new_zeros(())
    xy = torch.sigmoid(geo_pred[:, 0:2]).permute(0, 2, 3, 1)[positive]
    xy_true = geo[:, 0:2].permute(0, 2, 3, 1)[positive]
    wh = geo_pred[:, 2:4].permute(0, 2, 3, 1)[positive]
    wh_true = geo[:, 2:4].permute(0, 2, 3, 1)[positive]
    loss_box = F.smooth_l1_loss(xy, xy_true) + F.smooth_l1_loss(wh, wh_true)
    loss_cls = F.cross_entropy(cls_logit.permute(0, 2, 3, 1)[positive], cls[positive], weight=class_weight)
    return loss_obj + 2.0 * loss_box + loss_cls, loss_obj.detach(), loss_box.detach(), loss_cls.detach()


def class_weights(pages):
    counts = np.ones(N_CLASSES, dtype=np.float32)
    for page in pages:
        for *_, kind in page["boxes"]:
            counts[kind] += 1
    weight = 1.0 / np.sqrt(counts)
    weight /= weight.mean()
    return torch.from_numpy(weight)


def _nms(boxes, scores, threshold):
    if len(boxes) == 0:
        return []
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 0] + boxes[:, 2]
    y2 = boxes[:, 1] + boxes[:, 3]
    areas = np.maximum(boxes[:, 2], 0) * np.maximum(boxes[:, 3], 0)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        current = int(order[0])
        keep.append(current)
        rest = order[1:]
        if rest.size == 0:
            break
        xx1 = np.maximum(x1[current], x1[rest])
        yy1 = np.maximum(y1[current], y1[rest])
        xx2 = np.minimum(x2[current], x2[rest])
        yy2 = np.minimum(y2[current], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[current] + areas[rest] - inter
        order = rest[inter / np.maximum(union, 1e-6) < threshold]
    return keep


def predictions(model, image, boxes, threshold):
    """Рамки в исходных пикселях: x, y, w, h, класс, уверенность."""
    model.eval()
    tensor, _, _, ratio = fit_page(image, boxes, scale=1.0)
    with torch.inference_mode():
        raw = model(tensor.unsqueeze(0))[0]
    obj = torch.sigmoid(raw[:, 0])
    geo = raw[:, 1:5]
    cls_logit = raw[:, 5:]
    chosen = (obj > threshold).nonzero(as_tuple=False)
    if chosen.numel() == 0:
        return []
    scores = obj[chosen[:, 0], chosen[:, 1], chosen[:, 2]]
    if chosen.shape[0] > 1500:
        top = torch.topk(scores, 1500).indices
        chosen = chosen[top]
        scores = scores[top]
    slots = chosen[:, 0]
    cells_y = chosen[:, 1]
    cells_x = chosen[:, 2]
    tx = torch.sigmoid(geo[slots, 0, cells_y, cells_x])
    ty = torch.sigmoid(geo[slots, 1, cells_y, cells_x])
    tw = geo[slots, 2, cells_y, cells_x].clamp(-2, 6).exp()
    th = geo[slots, 3, cells_y, cells_x].clamp(-2, 6).exp()
    center_x = (cells_x.float() + tx) * STRIDE
    center_y = (cells_y.float() + ty) * STRIDE
    box_w = tw * STRIDE
    box_h = th * STRIDE
    kinds = cls_logit[slots, :, cells_y, cells_x].argmax(dim=1)
    confidence = scores.cpu().numpy()
    left = ((center_x - box_w / 2) / ratio).cpu().numpy()
    top = ((center_y - box_h / 2) / ratio).cpu().numpy()
    width = (box_w / ratio).cpu().numpy()
    height = (box_h / ratio).cpu().numpy()
    kinds = kinds.cpu().numpy()
    found = []
    for kind in range(N_CLASSES):
        index = np.flatnonzero(kinds == kind)
        if index.size == 0:
            continue
        rects = np.stack([left[index], top[index], width[index], height[index]], axis=1)
        keep = _nms(rects, confidence[index], 0.3)
        for item in keep:
            if rects[item, 2] < 1 or rects[item, 3] < 1:
                continue
            found.append(
                (
                    float(rects[item, 0]),
                    float(rects[item, 1]),
                    float(rects[item, 2]),
                    float(rects[item, 3]),
                    int(kind),
                    float(confidence[index][item]),
                )
            )
    found.sort(key=lambda item: item[5], reverse=True)
    return found[:1200]


def _truth(page, allowed):
    return [item[:4] for item in page["boxes"] if item[4] in allowed]


def rule_score(pages):
    """Старое правило: связные куски чернил после снятия линеек."""
    symbol_hit = symbol_found = symbol_true = 0
    staff_hit = staff_found = staff_true = 0
    for page in pages:
        ink = ink_array(open_page(page["image"])) > 0.5
        lines, staves, symbols = detect(ink)
        truth_symbols = _truth(page, set(SYMBOL_CLASSES))
        symbol_hit += match_boxes(symbols, truth_symbols)
        symbol_found += len(symbols)
        symbol_true += len(truth_symbols)
        found_centers = []
        for group in staves:
            centers = [0.5 * (top + bottom) for top, bottom in group]
            found_centers.append(sum(centers) / len(centers))
        truth_centers = [top + height / 2 for _, top, _, height, kind in page["boxes"] if kind == STAFF_CLASS]
        staff_hit += match_lines(found_centers, truth_centers, 40)
        staff_found += len(found_centers)
        staff_true += len(truth_centers)
    return {
        "symbols": (symbol_hit, symbol_found, symbol_true),
        "staves": (staff_hit, staff_found, staff_true),
    }


def _print_row(title, row):
    precision, recall, score = f1(*row)
    hit, found, truth = row
    print(
        f"  {title}: точность {precision:.1%}, полнота {recall:.1%}, F1 {score:.1%} "
        f"({hit} из {truth}, найдено {found})"
    )


def _symbol_row(pages, found_by_page, threshold):
    symbol_hit = symbol_found = symbol_true = 0
    for page, found in zip(pages, found_by_page):
        symbols = [item[:4] for item in found if item[4] in SYMBOL_SET and item[5] >= threshold]
        truth = _truth(page, SYMBOL_SET)
        symbol_hit += match_boxes(symbols, truth)
        symbol_found += len(symbols)
        symbol_true += len(truth)
    return symbol_hit, symbol_found, symbol_true


def pick_threshold(model, pages):
    """Один проход сети. Порог выбирается по проверке, не по писателям 41–50."""
    found_by_page = []
    for page in pages:
        found_by_page.append(predictions(model, open_page(page["image"]), page["boxes"], 0.15))
    best_threshold = 0.25
    best_score = -1.0
    best_row = None
    for threshold in (0.15, 0.25, 0.35, 0.5):
        row = _symbol_row(pages, found_by_page, threshold)
        score = f1(*row)[2]
        if score > best_score:
            best_threshold = threshold
            best_score = score
            best_row = row
    return best_threshold, best_row


def train(epochs, limit, resume=False, lr=1e-3):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    pages = catalog()
    splits = {name: [page for page in pages if page["split"] == name] for name in ("train", "val", "test")}
    if limit:
        splits["train"] = splits["train"][:limit]
    writers = {name: sorted({page["writer"] for page in rows}) for name, rows in splits.items()}
    print(
        f"страниц train {len(splits['train'])} (писатели {writers['train'][0]}–{writers['train'][-1]}), "
        f"val {len(splits['val'])}, test {len(splits['test'])} (писатели с {writers['test'][0]})"
    )
    if any(writer >= 41 for writer in writers["train"] + writers["val"]):
        raise SystemExit("Писатели 41–50 попали в обучение.")
    measures = len(list(MEASURES.glob('*.json'))) if MEASURES.is_dir() else 0
    print(f"тактовая разметка: {measures} json, в цели детектора не входит")
    weight = class_weights(splits["train"])
    model = SymbolNet()
    best = -1.0
    best_threshold = 0.25
    if resume and CHECKPOINT.is_file():
        blob = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
        model.load_state_dict(blob["model"])
        best = float(blob["val_f1"])
        best_threshold = float(blob["threshold"])
        print(f"продолжаю с val F1 {best:.1%}, шаг {lr}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    quiet = 0
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, epochs + 1):
        model.train()
        order = splits["train"][:]
        random.shuffle(order)
        totals = [0.0, 0.0, 0.0, 0.0]
        for page in order:
            image = open_page(page["image"])
            scale = random.uniform(0.92, 1.08)
            tensor, boxes, labels, _ = fit_page(image, page["boxes"], scale=scale)
            raw = model(tensor.unsqueeze(0))
            obj, geo, cls = build_targets(boxes, labels, raw.shape[-2], raw.shape[-1])
            loss, loss_obj, loss_box, loss_cls = detection_loss(raw, obj, geo, cls, weight)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            totals[0] += float(loss.detach())
            totals[1] += float(loss_obj)
            totals[2] += float(loss_box)
            totals[3] += float(loss_cls)
        count = max(1, len(order))
        threshold, row = pick_threshold(model, splits["val"])
        score = f1(*row)[2]
        print(
            f"эпоха {epoch}/{epochs}  loss {totals[0] / count:.3f} "
            f"(объект {totals[1] / count:.3f}, рамка {totals[2] / count:.3f}, класс {totals[3] / count:.3f})  "
            f"val знаки F1 {score:.1%} при пороге {threshold}",
            flush=True,
        )
        if score > best + 0.002:
            best = score
            best_threshold = threshold
            quiet = 0
            torch.save(
                {
                    "model": model.state_dict(),
                    "threshold": best_threshold,
                    "val_f1": best,
                    "classes": CLASS_NAMES,
                    "max_side": MAX_SIDE,
                },
                CHECKPOINT,
            )
        else:
            quiet += 1
            if quiet >= 4 and epoch >= 6:
                print("проверка четыре эпохи не растёт, останавливаюсь")
                break
    print(f"лучший val F1 {best:.1%}, порог {best_threshold}, файл {CHECKPOINT}")


def load_model():
    if not CHECKPOINT.is_file():
        raise SystemExit(f"Нет весов {CHECKPOINT}. Сначала: python symbol_detector.py train")
    blob = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    model = SymbolNet()
    model.load_state_dict(blob["model"])
    model.eval()
    return model, float(blob["threshold"])


def evaluate():
    pages = catalog()
    test = [page for page in pages if page["split"] == "test"]
    print(f"тест, писатели 41–50, страниц {len(test)}")
    print("правило по кускам чернил")
    rule = rule_score(test)
    _print_row("знаки, пересечение 0.5", rule["symbols"])
    hit, found, truth = rule["staves"]
    precision, recall, score = f1(hit, found, truth)
    print(
        f"  станы, допуск 40 пкс: точность {precision:.1%}, полнота {recall:.1%}, F1 {score:.1%} "
        f"({hit} из {truth}, найдено {found})"
    )
    model, threshold = load_model()
    print(f"сеть, порог {threshold}, подобран на писателях 33–40")
    cached = []
    for page in test:
        cached.append(predictions(model, open_page(page["image"]), page["boxes"], threshold))
    learned = {
        "symbols": _symbol_row(test, cached, threshold),
        "staves": _staff_row(test, cached),
    }
    _print_row("знаки, пересечение 0.5", learned["symbols"])
    _print_row("станы, пересечение 0.5", learned["staves"])
    print("знаки по классам (рамка должна совпасть и класс угадан)")
    for kind, name in enumerate(CLASS_NAMES):
        if kind in {STAFF_CLASS, TEXT_CLASS}:
            continue
        hit = found = truth = 0
        for page, guessed_all in zip(test, cached):
            guessed = [item[:4] for item in guessed_all if item[4] == kind]
            actual = _truth(page, {kind})
            hit += match_boxes(guessed, actual)
            found += len(guessed)
            truth += len(actual)
        precision, recall, score = f1(hit, found, truth)
        print(f"  {name}: точность {precision:.1%}, полнота {recall:.1%}, F1 {score:.1%} ({hit} из {truth})")
    return rule, learned


def _staff_row(pages, found_by_page):
    hit = found = truth = 0
    for page, boxes in zip(pages, found_by_page):
        staves = [item[:4] for item in boxes if item[4] == STAFF_CLASS]
        actual = _truth(page, {STAFF_CLASS})
        hit += match_boxes(staves, actual)
        found += len(staves)
        truth += len(actual)
    return hit, found, truth


def draw_overlay():
    pages = [page for page in catalog() if page["split"] == "test"]
    page = pages[0]
    model, threshold = load_model()
    image = open_page(page["image"]).convert("RGB")
    found = predictions(model, open_page(page["image"]), page["boxes"], threshold)
    draw = ImageDraw.Draw(image)
    for left, top, width, height, kind, _ in found:
        if kind == TEXT_CLASS:
            continue
        color = (40, 90, 220) if kind == STAFF_CLASS else (200, 40, 40)
        draw.rectangle((left, top, left + width, top + height), outline=color)
    path = CHECKPOINT_DIR / "symbol_overlay.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    print(f"{page['stem']} -> {path}")


def main():
    parser = argparse.ArgumentParser(description="Детектор знаков на странице MUSCIMA++")
    parser.add_argument("command", choices=("train", "eval", "overlay"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--limit", type=int, default=0, help="сколько учебных страниц взять, 0 — все")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()
    if args.command == "train":
        train(args.epochs, args.limit, resume=args.resume, lr=args.lr)
    elif args.command == "eval":
        evaluate()
    else:
        draw_overlay()


if __name__ == "__main__":
    main()
