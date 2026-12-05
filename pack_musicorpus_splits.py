"""Turn extracted MusiCorpus train and validation staves into Zeus pickles.

Official test staves and philharmonic pages are not read.
"""

from __future__ import annotations

import pickle
from pathlib import Path

from zeus.data.zeus_dataset import ZeusDatasetSample

from eval_hannoree_lmx import gold_from_musicxml

ROOT = Path(r"D:\InkNotes-data\train\musicorpus")


def pack(split: str) -> None:
    folder = ROOT / split
    samples = []
    skipped = 0
    for image in sorted(folder.glob("*.jpg")):
        text = gold_from_musicxml(image.with_suffix(".musicxml"))
        if not text:
            skipped += 1
            continue
        samples.append(ZeusDatasetSample(image.stem, image.read_bytes(), text))
        if len(samples) % 500 == 0:
            print(f"{split} {len(samples)} skipped {skipped}", flush=True)
    dest = ROOT / f"samples.{split}.pickle"
    dest.write_bytes(pickle.dumps(samples, protocol=pickle.HIGHEST_PROTOCOL))
    print(f"{split} wrote {len(samples)} skipped {skipped} bytes {dest.stat().st_size}", flush=True)


def main():
    pack("train")
    pack("validation")


if __name__ == "__main__":
    main()
