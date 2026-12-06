"""Generate Smashcima train staves, then fine-tune. No console window."""

from __future__ import annotations

import subprocess
from pathlib import Path

PY = r"D:\InkNotes-data\venv-hannoree\Scripts\python.exe"
ROOT = Path(r"C:\Users\atuga\InkNotes")
LOG = Path(r"D:\InkNotes-data\logs\smashcima-pipeline.log")
NO_WINDOW = 0x08000000


def run(script: str) -> int:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(f"start {script}\n")
    result = subprocess.run(
        [PY, "-u", str(ROOT / script)],
        cwd=ROOT,
        creationflags=NO_WINDOW,
    )
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(f"exit {script} {result.returncode}\n")
    return result.returncode


def main() -> None:
    code = run("generate_smashcima.py")
    if code != 0:
        return
    run("finetune_hannoree.py")


if __name__ == "__main__":
    main()
