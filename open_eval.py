"""Score LMX transcriptions. No datasets, scans, or weights live in this file.

SER is the edit distance with substitution cost 1, divided by the number of
gold tokens. OMR-NED uses substitution cost 2 and divides by the sum of the
gold and hypothesis lengths (arXiv:2506.10488). Tokens are whitespace-separated
LMX tokens, not PrIMuS agnostic symbols.
"""

from __future__ import annotations

import json
from pathlib import Path


def levenshtein(left: list[str], right: list[str], sub_cost: int) -> int:
    if not left:
        return len(right)
    if not right:
        return len(left)
    previous = list(range(len(right) + 1))
    for i, item in enumerate(left, start=1):
        current = [i]
        for j, other in enumerate(right, start=1):
            replace = previous[j - 1] + (0 if item == other else sub_cost)
            insert = current[j - 1] + 1
            delete = previous[j] + 1
            current.append(min(replace, insert, delete))
        previous = current
    return previous[-1]


def sequence_scores(guessed: list[list[str]], truth: list[list[str]]) -> tuple[float, float]:
    edits = expanded = ref_len = hyp_len = 0
    for pred, gold in zip(guessed, truth):
        edits += levenshtein(pred, gold, 1)
        expanded += levenshtein(pred, gold, 2)
        ref_len += len(gold)
        hyp_len += len(pred)
    ser = edits / ref_len if ref_len else 0.0
    ned = expanded / (hyp_len + ref_len) if hyp_len + ref_len else 0.0
    return ser, ned


def tokens(text: str) -> list[str]:
    return [piece for piece in text.split() if piece]


def score_pairs(pairs: list[tuple[str, str]]) -> dict:
    guessed = [tokens(pred) for pred, _gold in pairs]
    truth = [tokens(gold) for _pred, gold in pairs]
    ser, ned = sequence_scores(guessed, truth)
    return {
        "ser": ser,
        "omr_ned": ned,
        "n": len(pairs),
        "gold_tokens": sum(len(row) for row in truth),
    }


def write_report(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
