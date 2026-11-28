"""Threshold sweeps for the verifier: how precision/recall move as the cutoff changes."""
from __future__ import annotations

from collections.abc import Sequence

from .stats import binary_report

DEFAULT_THRESHOLDS = [round(0.05 * i, 2) for i in range(1, 20)]


def sweep(scores: Sequence[float], labels: Sequence[bool],
          thresholds: Sequence[float] | None = None) -> list[dict]:
    rows = []
    for t in thresholds or DEFAULT_THRESHOLDS:
        pred = [s >= t for s in scores]
        rows.append({"threshold": t, **binary_report(pred, labels)})
    return rows


def best_threshold(rows: list[dict], metric: str = "f1",
                   min_precision: float | None = None) -> dict | None:
    """Pick the threshold with the best `metric`; optionally only among thresholds whose
    precision is at least `min_precision` (e.g. 0.9 when false 'supported' labels are costly)."""
    candidates = [r for r in rows if r.get(metric) is not None]
    if min_precision is not None:
        candidates = [r for r in candidates if (r.get("precision") or 0) >= min_precision]
    if not candidates:
        return None
    return max(candidates, key=lambda r: (r[metric], r["threshold"]))


def sweep_table(rows: list[dict]) -> str:
    def f(v):
        return "-" if v is None else f"{v:.3f}"
    lines = ["| threshold | precision | recall | F1 | accuracy |", "|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['threshold']:.2f} | {f(r['precision'])} | {f(r['recall'])} | "
                     f"{f(r['f1'])} | {f(r['accuracy'])} |")
    return "\n".join(lines)
