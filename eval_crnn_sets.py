"""Stage-3 CRNN on the same staff images used for the open-model comparison.

The score is PrIMuS agnostic tokens, not LMX. Empty gold is skipped.
The stage-3 weight file is only read.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

import staff_reader
import stage4_convert
from open_eval import sequence_scores

CKPT = Path(r"C:\Users\atuga\InkNotes\checkpoints\staff_crnn.pt")
OUT = Path(r"D:\InkNotes-data\eval\results-crnn.json")


def _run(items, vocab, model, device):
    ids = {token: index + 1 for index, token in enumerate(vocab)}
    guessed, truth = [], []
    skipped = 0
    too_long = 0
    batch = 8
    usable = []
    for item in items:
        tokens = item["tokens"]
        if not tokens:
            skipped += 1
            continue
        image = staff_reader.load_ink(item["image"])
        seq = [ids[token] for token in tokens if token in ids]
        if seq and staff_reader._conv_length(image.shape[-1]) < staff_reader.ctc_steps(seq):
            too_long += 1
        usable.append((image, tokens))
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(usable), batch):
            chunk = usable[start : start + batch]
            width = max(image.shape[-1] for image, _tokens in chunk)
            images = torch.zeros(len(chunk), 1, staff_reader.HEIGHT, width, device=device)
            lengths = []
            for row, (image, _tokens) in enumerate(chunk):
                images[row, :, :, : image.shape[-1]] = image.to(device)
                lengths.append(staff_reader._conv_length(int(image.shape[-1])))
            logits = model(images, lengths)
            pred = staff_reader.decode(logits.detach().cpu(), lengths)
            for row, (_image, gold) in zip(pred, chunk):
                guessed.append([vocab[index - 1] for index in row if 0 < index <= len(vocab)])
                truth.append(gold)
    ser, ned = sequence_scores(guessed, truth) if truth else (None, None)
    return {
        "ser": ser,
        "omr_ned": ned,
        "n": len(truth),
        "skipped": skipped,
        "ctc_too_long": too_long,
        "metric": "primus-agnostic",
    }


def musicorpus_items():
    root = Path(r"D:\InkNotes-data\eval\musicorpus-test")
    items = []
    for xml in sorted(root.glob("*.musicxml")):
        tokens = stage4_convert._musicorpus_tokens(xml.read_bytes()) or []
        items.append({"image": xml.with_suffix(".jpg"), "tokens": tokens})
    return items


def baro_items():
    root = Path(r"C:\Users\atuga\InkNotes\data\raw\stage4\baromuscima\src")
    items = []
    for image in sorted((root / "images" / "test").glob("*.png")):
        gt = root / "gt string" / "test" / f"{image.stem}.txt"
        tokens = stage4_convert._baro_tokens(gt) if gt.is_file() else []
        items.append({"image": image, "tokens": tokens})
    return items


def main():
    blob = torch.load(CKPT, map_location="cpu", weights_only=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = staff_reader.StaffCRNN(len(blob["vocab"]) + 1).to(device)
    model.load_state_dict(blob["model"])
    report = {
        "checkpoint": "staff_crnn.pt",
        "device": str(device),
        "musicorpus_test": _run(musicorpus_items(), blob["vocab"], model, device),
        "baro_test": _run(baro_items(), blob["vocab"], model, device),
    }
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    print("stage3_unchanged", CKPT.stat().st_size, flush=True)


if __name__ == "__main__":
    sys.exit(main())
