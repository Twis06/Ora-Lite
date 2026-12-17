"""Deterministic summaries of offline replay measurements. Standard library only."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

SPLITS = {"known": (306, 235), "shared": (306, 235), "official": (31, 155)}


def percentile(xs, p):
    """Linear interpolation of adjacent order statistics, including both endpoints."""
    data = sorted(xs)
    if (
        not data
        or not 0 <= p <= 1
        or not all(type(x) in (int, float) and math.isfinite(x) and x >= 0 for x in data)
    ):
        raise ValueError("Expected finite nonnegative measurements and 0 <= p <= 1")
    rank = (len(data) - 1) * p
    lo = int(rank)
    return data[lo] + (data[math.ceil(rank)] - data[lo]) * (rank - lo)


def stats(x, latency=False):
    res = dict(
        n=len(x),
        median=round(percentile(x, 0.5), 4),
        p95=round(percentile(x, 0.95), 4),
        maximum=round(max(x), 4),
    )
    if latency:
        res["within_167_ms"] = sum(t <= 167 for t in x)
    else:
        res["below_15_mm"] = sum(t < 15 for t in x)
    return res


def summarize(raw):
    """Pool timing samples by invocation. Keep the three scoring populations separate."""
    groups = raw["modes"]
    if raw["schema"] != 1 or set(groups) != set(SPLITS):
        raise ValueError("Invalid replay schema or split names")
    out = {}
    pooled = []
    for mode, (count, steps) in SPLITS.items():
        d = groups[mode]
        t = d["ms"]
        pooled.extend(t)
        if (
            len(t) != count
            or len(d["mm"]) != steps
            or type(d["grip_correct"]) is not int
            or not 0 <= d["grip_correct"] <= steps
        ):
            raise ValueError("Inconsistent measurements in " + mode)
        entry = dict(
            ms=stats(t, True),
            all_mm=stats(d["mm"]),
            grip_correct=d["grip_correct"],
            grip_steps=steps,
        )
        if mode != "official":
            if len(d["blue_mm"]) != 115 or len(d["blue_closed_mm"]) != 75:
                raise ValueError("Wrong blue subset length")
            entry.update(blue_mm=stats(d["blue_mm"]), blue_closed_mm=stats(d["blue_closed_mm"]))
        out[mode] = entry
    return {"source": raw["source"], "modes": out, "pooled_ms": stats(pooled, True)}


def reference():
    """Read the shipped, order-free numeric measurements and check their integrity."""
    f = Path(__file__).with_name("measurements.json")
    b = f.read_bytes()
    if hashlib.sha256(b).hexdigest() != f.with_suffix(".sha256").read_text().strip():
        raise ValueError("Digest mismatch for bundled measurements")
    raw = json.loads(b)
    report = summarize(raw)
    folds = raw["eight_fold_mm"]
    if len(folds["all"]) != 3210 or len(folds["blue"]) != 1590:
        raise ValueError("Wrong eight-fold sample counts")
    report["eight_fold_mm"] = {k: stats(folds[k]) for k in ("all", "blue")}
    return report
