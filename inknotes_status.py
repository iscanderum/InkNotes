"""Publish training status. Numbers only, and only PROGRESS.md goes to git."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

STATUS = Path(r"D:\InkNotes-data\logs\smashcima-status.json")
LOOP = Path(r"D:\InkNotes-data\logs\progress-loop.pyw")


def write_status(payload: dict) -> None:
    STATUS.parent.mkdir(parents=True, exist_ok=True)
    temporary = STATUS.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(STATUS)


def publish_status(payload: dict) -> None:
    write_status(payload)
    try:
        spec = importlib.util.spec_from_file_location("ink_progress_loop", LOOP)
        if spec is None or spec.loader is None:
            return
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.publish()
    except Exception:
        return
