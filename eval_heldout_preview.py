"""Transcribe four held-out philharmonic staves. Does not train and writes only under D:."""

from __future__ import annotations

from pathlib import Path

from zeus import InferenceOptions, Zeus

SRC = Path(r"D:\InkNotes-data\eval\philharmonic-heldout")
MODEL = Path(r"D:\InkNotes-data\models\ayce-2026-08-03.model")
OUT = Path(r"D:\InkNotes-data\eval\philharmonic-heldout")


def main():
    images = [SRC / name for name in ("p1-s1.png", "p1-s2.png", "p1-s3.png", "p1-s4.png")]
    model = Zeus.load(MODEL)
    predicted = model.predict(
        [path.read_bytes() for path in images],
        InferenceOptions(batch_size=1),
        with_progress_bar=False,
    )
    for path, text in zip(images, predicted):
        path.with_suffix(".lmx").write_text(text + "\n", encoding="utf-8")
        print(path.name, text[:180], flush=True)


if __name__ == "__main__":
    main()
