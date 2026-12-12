"""Deterministic nutrition score to verdict mapping."""

from __future__ import annotations

from typing import Literal

VerdictCode = Literal[
    "baik_dikonsumsi",
    "batasi_konsumsi",
    "kurang_disarankan",
]

VERDICT_LABELS: dict[VerdictCode, str] = {
    "baik_dikonsumsi": "Baik Dikonsumsi",
    "batasi_konsumsi": "Batasi Konsumsi",
    "kurang_disarankan": "Kurang Disarankan",
}


def clamp_score(score: int) -> int:
    return max(0, min(100, int(score)))


def score_to_verdict(score: int) -> tuple[VerdictCode, str]:
    clamped = clamp_score(score)
    if clamped >= 70:
        code: VerdictCode = "baik_dikonsumsi"
    elif clamped >= 40:
        code = "batasi_konsumsi"
    else:
        code = "kurang_disarankan"
    return code, VERDICT_LABELS[code]
