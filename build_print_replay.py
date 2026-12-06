"""A printed replay set from the OLiMPiC synthetic train split only.

Dev and test lists are not read. The philharmonic scans are not read.
"""

from __future__ import annotations

import pickle
import tarfile
from pathlib import Path

from zeus.data.zeus_dataset import ZeusDatasetSample

ARCHIVE = Path(r"D:\InkNotes-data\models\olimpic-1.0-synthetic.2024-02-12.tar.gz")
DEST = Path(r"D:\InkNotes-data\train\print-replay\samples.train.pickle")
PREFIX = "olimpic-1.0-synthetic/"
LIMIT = 800


def main():
    with tarfile.open(ARCHIVE, "r:gz") as archive:
        listing = archive.extractfile(PREFIX + "samples.train.txt").read().decode("utf-8").splitlines()
        listing = [line.strip() for line in listing if line.strip()]
        step = max(1, len(listing) // LIMIT)
        chosen = listing[::step][:LIMIT]
        wanted = {PREFIX + line + ".png": line for line in chosen}
        wanted_lmx = {PREFIX + line + ".lmx": line for line in chosen}
        images = {}
        texts = {}
        for member in archive:
            if member.name in wanted:
                images[wanted[member.name]] = archive.extractfile(member).read()
            elif member.name in wanted_lmx:
                texts[wanted_lmx[member.name]] = archive.extractfile(member).read().decode("utf-8").strip()
            if len(images) == len(chosen) and len(texts) == len(chosen):
                break
    samples = []
    skipped = 0
    for line in chosen:
        image = images.get(line)
        text = texts.get(line)
        if not image or not text or "\n" in text:
            skipped += 1
            continue
        samples.append(ZeusDatasetSample("print-" + line.replace("/", "_"), image, text.replace("\r", "")))
    DEST.parent.mkdir(parents=True, exist_ok=True)
    DEST.write_bytes(pickle.dumps(samples, protocol=pickle.HIGHEST_PROTOCOL))
    print(f"replay {len(samples)} skipped {skipped} of train list {len(listing)}", flush=True)


if __name__ == "__main__":
    main()
