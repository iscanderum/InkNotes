"""PSNR и F-measure для бинарной страницы, как в конкурсах DIBCO."""

import numpy as np


def as_ink(image):
    """Единица там, где чернила. На вход — bool или яркость 0…255 (чёрные чернила)."""
    array = np.asarray(image)
    if array.dtype == np.bool_:
        return array
    return array < 128


def as_page(ink):
    """Чёрные чернила на белой бумаге, uint8."""
    return np.where(as_ink(ink), np.uint8(0), np.uint8(255))


def pixel_scores(pred, truth):
    """Точность, полнота и F-measure по пикселям чернил."""
    pred_ink = as_ink(pred)
    true_ink = as_ink(truth)
    if pred_ink.shape != true_ink.shape:
        raise ValueError(f"Размеры не совпали: {pred_ink.shape} и {true_ink.shape}")
    tp = int(np.count_nonzero(pred_ink & true_ink))
    fp = int(np.count_nonzero(pred_ink & ~true_ink))
    fn = int(np.count_nonzero(~pred_ink & true_ink))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    if precision + recall == 0:
        fmeasure = 0.0
    else:
        fmeasure = 2 * precision * recall / (precision + recall)
    return {"precision": precision, "recall": recall, "fmeasure": fmeasure, "tp": tp, "fp": fp, "fn": fn}


def psnr(pred, truth):
    """PSNR между двумя страницами 0…255. Совпадение даёт 99 дБ, не бесконечность."""
    left = as_page(pred).astype(np.float64)
    right = as_page(truth).astype(np.float64)
    mse = float(np.mean((left - right) ** 2))
    if mse <= 1e-12:
        return 99.0
    return float(10.0 * np.log10((255.0 ** 2) / mse))


def accumulate(total, scores):
    for key in ("tp", "fp", "fn"):
        total[key] = total.get(key, 0) + scores[key]
    total["pages"] = total.get("pages", 0) + 1
    total["psnr_sum"] = total.get("psnr_sum", 0.0) + scores.get("psnr", 0.0)


def finish(total):
    precision = total["tp"] / (total["tp"] + total["fp"]) if total["tp"] + total["fp"] else 0.0
    recall = total["tp"] / (total["tp"] + total["fn"]) if total["tp"] + total["fn"] else 0.0
    fmeasure = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    pages = total.get("pages", 1)
    return {
        "precision": precision,
        "recall": recall,
        "fmeasure": fmeasure,
        "psnr": total.get("psnr_sum", 0.0) / pages,
        "pages": pages,
    }
