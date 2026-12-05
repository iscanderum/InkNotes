"""HanNoReE inference on MusiCorpus test staves. No training, weights stay on D:."""

from __future__ import annotations

import io
import json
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

from hannoree import load_model
from open_eval import sequence_scores, tokens

ROOT = Path(r"D:\InkNotes-data\eval\musicorpus-test")
MODEL = Path(r"D:\InkNotes-data\models\hannoree.pt")
OUT = Path(r"D:\InkNotes-data\eval\results-hannoree.json")
LOG = Path(r"D:\InkNotes-data\logs\eval-hannoree-progress.txt")


def note(message: str) -> None:
    print(message, flush=True)
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(message + "\n")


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
        part = normalize_invisible_key_signature(part_element=part, desired_key=0, when_key_visible="dont-normalize")
        part = normalize_invisible_time_signature(
            part_element=part, desired_time=None, when_time_visible="dont-normalize"
        )
        root.append(part)
        encoder = Encoder(errout=io.StringIO(), fail_on_unknown_tokens=False)
        encoder.process_part(part)
        if len(encoder.output_tokens) < 2:
            return None
        return " ".join(encoder.output_tokens)
    except Exception:
        return None


def main():
    kept = []
    gold = []
    skipped = 0
    for image in sorted(ROOT.glob("*.jpg")):
        text = gold_from_musicxml(image.with_suffix(".musicxml"))
        if not text:
            skipped += 1
            continue
        kept.append(image)
        gold.append(text)
    note(f"gold {len(gold)} skipped {skipped}")
    model = load_model(MODEL, device="cuda", bf16=True)
    predicted = []
    step = 16
    for start in range(0, len(kept), step):
        chunk = kept[start : start + step]
        predicted.extend(model.transcribe(chunk, batch_size=2))
        note(f"predicted {len(predicted)}/{len(kept)}")
    guessed = [tokens(row) for row in predicted]
    truth = [tokens(row) for row in gold]
    edits = ned_edits = ref = hyp = 0
    from open_eval import levenshtein

    for pred, item in zip(guessed, truth):
        edits += levenshtein(pred, item, 1)
        ned_edits += levenshtein(pred, item, 2)
        ref += len(item)
        hyp += len(pred)
    result = {
        "model": "hannoree-v1.0.0",
        "set": "musicorpus-test-staves",
        "metric": "lmx",
        "ser": edits / ref if ref else None,
        "omr_ned": ned_edits / (ref + hyp) if ref + hyp else None,
        "n": len(gold),
        "skipped": skipped,
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    note(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
