"""Zeus inference and LMX scores. Weights stay on D:; this file only reads them.

Gold LMX for MusiCorpus uses the same invisible-header normalization and
encoder as ``zeus musicorpus``. OLiMPiC gold is the published ``.lmx`` file.
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

from lmx.musicxml.io.read_musicxml_tree_from_file import read_musicxml_tree_from_file
from lmx.musicxml.omitted_staff_header.normalize_invisible_header_clef import (
    normalize_invisible_header_clef,
)
from lmx.musicxml.omitted_staff_header.normalize_invisible_key_signature import (
    normalize_invisible_key_signature,
)
from lmx.musicxml.omitted_staff_header.normalize_invisible_time_signature import (
    normalize_invisible_time_signature,
)
from lmx.musicxml.pitch.Clef import F_CLEF, G_CLEF
from lmx.tokenization.Encoder import Encoder
from zeus import InferenceOptions, Zeus
from zeus.evaluation.symbol_error_rate import symbol_error_rate

from open_eval import sequence_scores, tokens

MODELS = Path(r"D:\InkNotes-data\models")
OUT = Path(r"D:\InkNotes-data\eval")


def gold_from_musicxml(path: Path) -> str | None:
    try:
        tree = read_musicxml_tree_from_file(path)
        parts = tree.findall("part")
        if len(parts) != 1:
            return None
        part = parts[0]
        root = tree.getroot()
        root.remove(part)
        grand = part.findtext("measure/attributes/staves", "1") == "2"
        part = normalize_invisible_header_clef(
            part_element=part,
            desired_clef=[G_CLEF, F_CLEF] if grand else G_CLEF,
            when_clef_visible="dont-normalize",
        )
        part = normalize_invisible_key_signature(
            part_element=part,
            desired_key=0,
            when_key_visible="dont-normalize",
        )
        part = normalize_invisible_time_signature(
            part_element=part,
            desired_time=None,
            when_time_visible="dont-normalize",
        )
        root.append(part)
        encoder = Encoder(errout=io.StringIO(), fail_on_unknown_tokens=False)
        encoder.process_part(part)
        if len(encoder.output_tokens) < 2:
            return None
        return " ".join(encoder.output_tokens)
    except Exception:
        return None


def score(gold: list[str], pred: list[str]) -> dict:
    ser = symbol_error_rate(gold, pred)
    guessed = [tokens(row) for row in pred]
    truth = [tokens(row) for row in gold]
    _ser, ned = sequence_scores(guessed, truth)
    return {"ser": ser / 100.0, "ser_percent": ser, "omr_ned": ned, "n": len(gold)}


def predict_all(model, paths: list[Path], batch_size: int) -> list[str]:
    options = InferenceOptions(batch_size=batch_size)
    predicted: list[str] = []
    step = batch_size * 4
    for start in range(0, len(paths), step):
        chunk = paths[start : start + step]
        images = [path.read_bytes() for path in chunk]
        predicted.extend(model.predict(images, options, with_progress_bar=False))
        print(f"  predicted {len(predicted)}/{len(paths)}", flush=True)
    return predicted


def eval_musicorpus(model_dir: Path, name: str, batch_size: int) -> dict:
    root = OUT / "musicorpus-test"
    kept_paths: list[Path] = []
    gold: list[str] = []
    skipped = 0
    for image in sorted(root.glob("*.jpg")):
        text = gold_from_musicxml(image.with_suffix(".musicxml"))
        if not text:
            skipped += 1
            continue
        kept_paths.append(image)
        gold.append(text)
    print(f"{name} musicorpus gold {len(gold)} skipped {skipped}", flush=True)
    model = Zeus.load(model_dir)
    pred = predict_all(model, kept_paths, batch_size)
    result = score(gold, pred)
    result.update({"model": name, "set": "musicorpus-test-staves", "skipped": skipped, "metric": "lmx"})
    return result


def eval_olimpic(model_dir: Path, name: str, batch_size: int) -> dict:
    root = OUT / "olimpic-1.0-scanned"
    listing = (root / "samples.test.txt").read_text(encoding="utf-8").splitlines()
    kept_paths: list[Path] = []
    gold: list[str] = []
    skipped = 0
    for line in listing:
        line = line.strip()
        if not line:
            continue
        stem = root / line
        image = stem.with_suffix(".png")
        lmx = stem.with_suffix(".lmx")
        if not image.is_file() or not lmx.is_file() or not lmx.read_text(encoding="utf-8").strip():
            skipped += 1
            continue
        kept_paths.append(image)
        gold.append(lmx.read_text(encoding="utf-8"))
    print(f"{name} olimpic gold {len(gold)} skipped {skipped}", flush=True)
    model = Zeus.load(model_dir)
    pred = predict_all(model, kept_paths, batch_size)
    result = score(gold, pred)
    result.update({"model": name, "set": "olimpic-scanned-test", "skipped": skipped, "metric": "lmx"})
    return result


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    rows = []
    if which in ("ayce", "both", "musicorpus"):
        rows.append(
            eval_musicorpus(MODELS / "ayce-2026-08-03.model", "zeus-ayce-2026-08-03", 4)
        )
    if which in ("olimpic", "both"):
        rows.append(
            eval_olimpic(
                MODELS / "zeus-olimpic-1.0-2024-02-12.model",
                "zeus-olimpic-1.0-2024-02-12",
                2,
            )
        )
    dest = OUT / f"results-zeus-{which}.json"
    dest.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(rows, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
