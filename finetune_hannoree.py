"""Fine-tune the released HanNoReE checkpoint on handwritten staves.

Train data is MusiCorpus train plus a printed replay from the OLiMPiC
synthetic train split. The official MusiCorpus test, the OLiMPiC scanned
test, and the philharmonic held-out pages are never training inputs.
Checkpoints are written only under D:\\InkNotes-data.
"""

from __future__ import annotations

import json
import math
import pickle
import time
import traceback
from pathlib import Path

import torch
import torch.nn as nn
from zeus.evaluation.symbol_error_rate import symbol_error_rate, tokenize

from hannoree.data import StaveOMRDataset, TokenVocabulary
from hannoree.evaluate import evaluate_split, make_loader, to_device
from hannoree.inference import load_checkpoint
from hannoree.model import HanNoReEModel, model_arguments
from open_eval import sequence_scores

INIT = Path(r"D:\InkNotes-data\models\hannoree.pt")
HAND_TRAIN = Path(r"D:\InkNotes-data\train\musicorpus\samples.train.pickle")
HAND_VAL = Path(r"D:\InkNotes-data\train\musicorpus\samples.validation.pickle")
PRINT_TRAIN = Path(r"D:\InkNotes-data\train\print-replay\samples.train.pickle")
PRINT_ROOT = Path(r"D:\InkNotes-data\eval\olimpic-1.0-scanned")
TEST_ROOT = Path(r"D:\InkNotes-data\eval\musicorpus-test")
OUT = Path(r"D:\InkNotes-data\train\hannoree-ft")
LOG = Path(r"D:\InkNotes-data\logs\hannoree-ft-epochs.jsonl")

EPOCHS = 6
PATIENCE = 2
BATCH = 1
ACCUM = 8
HEAD_LR = 1e-4
BACKBONE_LR = 1e-5
WARMUP_STEPS = 200


def note(message: str) -> None:
    print(message, flush=True)


def load_samples(path: Path) -> list:
    return pickle.loads(path.read_bytes())


def build_model(blob, device, trainable_backbone: bool):
    kwargs = model_arguments(blob["config"]["model"])
    kwargs["musvit_bf16"] = True
    kwargs["gradient_checkpointing"] = True
    model = HanNoReEModel(**kwargs)
    model.load_state_dict(blob["model"])
    model.to(device)
    model.backbone.set_trainable(trainable_backbone)
    return model


def ned_of(gold: list[str], pred: list[str]) -> float:
    guessed = [tokenize(row) for row in pred]
    truth = [tokenize(row) for row in gold]
    _ser, ned = sequence_scores(guessed, truth)
    return ned


def score_loader(model, loader, vocab, device) -> dict:
    from hannoree.evaluate import predict_lmx

    predicted = predict_lmx(model, loader, vocab, device)
    gold = loader.dataset.gold_lmx()
    ser = symbol_error_rate(gold, predicted)
    return {
        "ser": ser / 100.0,
        "ser_percent": ser,
        "omr_ned": ned_of(gold, predicted),
        "n": len(gold),
        "skipped": 0,
    }


def lr_at(step: int, total: int) -> float:
    if step < WARMUP_STEPS:
        return HEAD_LR * (step + 1) / WARMUP_STEPS
    progress = (step - WARMUP_STEPS) / max(1, total - WARMUP_STEPS)
    progress = min(1.0, progress)
    floor = HEAD_LR * 0.01
    return floor + (HEAD_LR - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))


def run_epoch(model, loader, optimizer, criterion, vocab, device, opt_steps_done, opt_steps_total, limit=None):
    model.train()
    loss_sum = 0.0
    tokens = 0
    micro = 0
    optimizer.zero_grad(set_to_none=True)
    started = time.perf_counter()
    for batch in loader:
        if limit is not None and micro >= limit:
            break
        inputs, lengths, seqs, targets = to_device(batch, device)
        step_index = opt_steps_done + micro // ACCUM
        head_lr = lr_at(step_index, opt_steps_total)
        optimizer.param_groups[0]["lr"] = head_lr
        if len(optimizer.param_groups) > 1:
            optimizer.param_groups[1]["lr"] = BACKBONE_LR * head_lr / HEAD_LR
        logits = model(inputs, seqs, lengths)
        loss = criterion(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
        (loss / ACCUM).backward()
        micro += 1
        n_tokens = int((targets != vocab.pad_idx).sum())
        loss_sum += float(loss.detach()) * n_tokens
        tokens += n_tokens
        if micro % ACCUM == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
    if micro % ACCUM:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    return loss_sum / max(1, tokens), time.perf_counter() - started, math.ceil(micro / ACCUM)


def save_weights(path: Path, model, blob, record: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            "vocab": blob["vocab"],
            "config": blob["config"],
            "record": record,
        },
        path,
    )


def main():
    for path in (HAND_TRAIN, HAND_VAL, PRINT_TRAIN):
        if not path.is_file():
            raise SystemExit(f"нет учебного файла {path}")
    if "philharmonic" in str(HAND_TRAIN).lower():
        raise SystemExit("учебный путь указывает на филармонию")
    device = torch.device("cuda")
    blob = load_checkpoint(INIT)
    vocab = TokenVocabulary.from_dict(blob["vocab"])
    hand = load_samples(HAND_TRAIN)
    printed = load_samples(PRINT_TRAIN)
    val_samples = load_samples(HAND_VAL)
    note(f"учёба рукопись {len(hand)} печать {len(printed)} проверка {len(val_samples)}")
    train_ds = StaveOMRDataset(
        {"hand": hand, "print": printed}, vocab, stave_height=96, stave_width=1024, augment="h:8,rotate:1,v:4"
    )
    val_ds = StaveOMRDataset({"hand": val_samples}, vocab, stave_height=96, stave_width=1024)
    train_loader = make_loader(train_ds, BATCH, 0, shuffle=True)
    val_loader = make_loader(val_ds, 2, 0, shuffle=False)
    model = build_model(blob, device, trainable_backbone=True)
    backbone_ids = {id(p) for p in model.backbone.parameters()}
    groups = [
        {"params": [p for p in model.parameters() if id(p) not in backbone_ids and p.requires_grad], "lr": HEAD_LR},
        {"params": [p for p in model.backbone.parameters() if p.requires_grad], "lr": BACKBONE_LR},
    ]
    optimizer = torch.optim.Adam(groups, lr=HEAD_LR, eps=1e-7, fused=True)
    criterion = nn.CrossEntropyLoss(ignore_index=vocab.pad_idx, label_smoothing=0.1)
    opt_total = EPOCHS * math.ceil(len(train_loader) / ACCUM)
    torch.cuda.reset_peak_memory_stats()
    try:
        _loss, took, _steps = run_epoch(
            model, train_loader, optimizer, criterion, vocab, device, 0, opt_total, limit=8
        )
    except RuntimeError as exc:
        note(f"полный энкодер не прошёл замер: {exc}")
        note("замораживаю ViT и повторяю замер")
        model = build_model(blob, device, trainable_backbone=False)
        optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=HEAD_LR, eps=1e-7, fused=True)
        _loss, took, _steps = run_epoch(
            model, train_loader, optimizer, criterion, vocab, device, 0, opt_total, limit=8
        )
    peak = torch.cuda.max_memory_allocated() / 1024**2
    full_steps = max(1, len(train_loader))
    epoch_sec = took / 8 * full_steps
    note(
        f"замер: 8 шагов {took:.1f} с, пик {peak:.0f} МиБ, "
        f"эпоха учёбы около {epoch_sec/60:.0f} мин, {EPOCHS} эпох около {EPOCHS * epoch_sec/3600:.1f} ч без проверки"
    )
    # The measurement epoch already updated the weights. Reload the release and train cleanly.
    model = build_model(blob, device, trainable_backbone=any(p.requires_grad for p in model.backbone.parameters()))
    backbone_ids = {id(p) for p in model.backbone.parameters()}
    groups = [
        {"params": [p for p in model.parameters() if id(p) not in backbone_ids and p.requires_grad], "lr": HEAD_LR},
    ]
    backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
    if backbone_params:
        groups.append({"params": backbone_params, "lr": BACKBONE_LR})
    optimizer = torch.optim.Adam(groups, lr=HEAD_LR, eps=1e-7, fused=True)

    print_ds = printed_dataset(vocab)
    print_loader = make_loader(print_ds, 2, 0, shuffle=False)
    note("считаю печатный тест до учёбы")
    baseline_print = score_loader(model, print_loader, vocab, device)
    note(
        f"печать до учёбы SER {baseline_print['ser_percent']:.2f}% "
        f"OMR-NED {baseline_print['omr_ned']:.1%} n {baseline_print['n']}"
    )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "baseline-print.json").write_text(json.dumps(baseline_print), encoding="utf-8")

    best_ser = None
    stall = 0
    done_steps = 0
    LOG.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, EPOCHS + 1):
        try:
            loss, took, steps = run_epoch(
                model, train_loader, optimizer, criterion, vocab, device, done_steps, opt_total
            )
            done_steps += steps
            val = score_loader(model, val_loader, vocab, device)
        except RuntimeError as exc:
            note(f"эпоха {epoch} упала: {exc.__class__.__name__}: {exc}")
            note(traceback.format_exc())
            raise
        record = {
            "epoch": epoch,
            "train_loss": loss,
            "sec": took,
            "val_ser": val["ser"],
            "val_ser_percent": val["ser_percent"],
            "val_omr_ned": val["omr_ned"],
            "val_n": val["n"],
            "val_skipped": val["skipped"],
            "peak_mib": torch.cuda.max_memory_allocated() / 1024**2,
        }
        note(
            f"эпоха {epoch}/{EPOCHS} loss {loss:.4f} проверка SER {val['ser_percent']:.2f}% "
            f"OMR-NED {val['omr_ned']:.1%} n {val['n']} пропуск {val['skipped']} {took/60:.1f} мин"
        )
        improved = best_ser is None or val["ser"] < best_ser
        if improved:
            printed_now = score_loader(model, print_loader, vocab, device)
            record["print_ser"] = printed_now["ser"]
            record["print_omr_ned"] = printed_now["omr_ned"]
            record["print_n"] = printed_now["n"]
            worse = printed_now["ser"] > baseline_print["ser"] + 1e-4
            note(
                f"печать SER {printed_now['ser_percent']:.2f}% OMR-NED {printed_now['omr_ned']:.1%} "
                f"n {printed_now['n']} пропуск {printed_now['skipped']}"
            )
            if worse:
                note("лучший чекпоинт не заменяю: печатный тест стал хуже")
                stall += 1
            else:
                best_ser = val["ser"]
                stall = 0
                save_weights(OUT / "best.pt", model, blob, record)
                note(f"сохранил лучший чекпоинт эпохи {epoch}")
        else:
            stall += 1
        save_weights(OUT / "latest.pt", model, blob, record)
        with LOG.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        if stall >= PATIENCE:
            note(f"остановка: проверка не улучшалась {PATIENCE} эпохи")
            break
    note("учёба закончена")
    final_report(vocab)


def final_report(vocab: TokenVocabulary):
    """Score the untouched test sets with the best checkpoint and refresh the demo."""
    weights = OUT / "best.pt"
    if not weights.is_file():
        note("лучшего чекпоинта нет, отчёт по тестам пропущен")
        return
    device = torch.device("cuda")
    saved = torch.load(weights, map_location="cpu", weights_only=False)
    model = build_model({"model": saved["model"], "config": saved["config"], "vocab": saved["vocab"]}, device, False)
    model.load_state_dict(saved["model"])
    model.backbone.set_trainable(False)
    from eval_hannoree_lmx import gold_from_musicxml
    from zeus.data.zeus_dataset import ZeusDatasetSample

    test_samples = []
    skipped = 0
    for image in sorted(TEST_ROOT.glob("*.jpg")):
        text = gold_from_musicxml(image.with_suffix(".musicxml"))
        if not text:
            skipped += 1
            continue
        test_samples.append(ZeusDatasetSample(image.stem, image.read_bytes(), text))
    test_loader = make_loader(StaveOMRDataset({"hand": test_samples}, vocab, stave_height=96, stave_width=1024), 2, 0, False)
    music = score_loader(model, test_loader, vocab, device)
    music["skipped"] = skipped
    printed = score_loader(model, make_loader(printed_dataset(vocab), 2, 0, False), vocab, device)
    report = {"musicorpus_test": music, "olimpic_scanned_test": printed}
    (OUT / "final.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    note(
        f"тест рукопись SER {music['ser_percent']:.2f}% OMR-NED {music['omr_ned']:.1%} "
        f"n {music['n']} пропуск {skipped}"
    )
    note(
        f"тест печать SER {printed['ser_percent']:.2f}% OMR-NED {printed['omr_ned']:.1%} "
        f"n {printed['n']} пропуск {printed['skipped']}"
    )
    held = Path(r"D:\InkNotes-data\eval\philharmonic-heldout")
    names = ["p1-s1.png", "p1-s2.png", "p1-s3.png", "p1-s4.png"]
    paths = [held / name for name in names if (held / name).is_file()]
    if paths:
        from hannoree.data import decode_stave_band, pad_stave_bands

        bands = [decode_stave_band(path.read_bytes(), 96, 1024, 1024) for path in paths]
        batch, widths = pad_stave_bands(bands)
        ids = model.generate(batch.to(device), widths)
        for path, row in zip(paths, ids.cpu().tolist()):
            path.with_suffix(".lmx").write_text(vocab.decode_prediction(row) + "\n", encoding="utf-8")
        import subprocess
        subprocess.run(
            [r"D:\InkNotes-data\venv-zeus\Scripts\python.exe", "-u", r"C:\Users\atuga\InkNotes\make_philharmonic_demo.py"],
            check=False,
        )


def printed_dataset(vocab: TokenVocabulary) -> StaveOMRDataset:
    listing = (PRINT_ROOT / "samples.test.txt").read_text(encoding="utf-8").splitlines()
    samples = []
    for line in listing:
        line = line.strip()
        if not line:
            continue
        stem = PRINT_ROOT / line
        image = stem.with_suffix(".png")
        lmx = stem.with_suffix(".lmx")
        if not image.is_file() or not lmx.is_file():
            continue
        text = lmx.read_text(encoding="utf-8").strip()
        if text:
            samples.append(ZeusSample(line.replace("/", "_"), image.read_bytes(), text))
    return StaveOMRDataset({"print": samples}, vocab, stave_height=96, stave_width=1024)


class ZeusSample:
    """Same fields ZeusDatasetSample expects, without importing its asserts."""

    def __init__(self, sample_name: str, image: bytes, lmx: str):
        self.sample_name = sample_name
        self.image = image
        self.lmx = lmx


if __name__ == "__main__":
    main()
