"""Extract MusiCorpus train and validation staves only.

The official test split and the philharmonic held-out pages are not touched.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

ZIP = Path(r"C:\Users\atuga\InkNotes\data\raw\stage4\musicorpus\musicorpus_v1.0.zip")
OUT = Path(r"D:\InkNotes-data\train\musicorpus")
SUBSETS = ("CVC.Dolores", "UFAL.OmniOMR")
KEEP = ("train", "validation")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    archive = zipfile.ZipFile(ZIP)
    names = set(archive.namelist())
    wanted = {}
    for subset in SUBSETS:
        data = json.loads(archive.read(f"musicorpus_v1.0/{subset}/splits.json"))
        for split in KEEP:
            wanted.setdefault(subset, {})[split] = set(data[split])
            print(f"{subset} {split} pages {len(data[split])}", flush=True)
    counts = {split: 0 for split in KEEP}
    manifest = OUT / "manifest.jsonl"
    with manifest.open("w", encoding="utf-8") as handle:
        for name in names:
            parts = name.split("/")
            if len(parts) < 6 or parts[3] != "Staves" or parts[-1] != "transcription.musicxml":
                continue
            subset, page, staff = parts[1], parts[2], parts[4]
            splits = wanted.get(subset)
            if not splits:
                continue
            split = next((key for key, pages in splits.items() if page in pages), None)
            if split is None:
                continue
            image_name = "/".join(parts[:-1] + ["image.jpg"])
            if image_name not in names:
                continue
            stem = f"{subset}__{page}__{staff}"
            folder = OUT / split
            folder.mkdir(parents=True, exist_ok=True)
            (folder / f"{stem}.jpg").write_bytes(archive.read(image_name))
            (folder / f"{stem}.musicxml").write_bytes(archive.read(name))
            handle.write(json.dumps({"id": stem, "split": split, "subset": subset}) + "\n")
            counts[split] += 1
            if counts[split] % 400 == 0:
                print(f"  {split} {counts[split]}", flush=True)
    print("extracted", counts, flush=True)


if __name__ == "__main__":
    main()
