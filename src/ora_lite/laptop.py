"""Recompute the recorded Mac deadline test with the standard library."""

from pathlib import Path
import json
import hashlib
from .metrics import percentile


def report():
    p = Path(__file__).with_name("laptop.json")
    contents = p.read_bytes()
    if hashlib.sha256(contents).hexdigest() != p.with_suffix(".sha256").read_text().strip():
        raise ValueError("Mac trace hash mismatch")
    raw = json.loads(contents)
    timings = raw.pop("ready_ms")
    if len(timings) != 306 or raw["schema"] != 1:
        raise ValueError("Incomplete trace")
    return {
        **raw,
        "n": len(timings),
        "median_ms": round(percentile(timings, 0.5), 4),
        "p95_ms": round(percentile(timings, 0.95), 4),
        "p99_ms": round(percentile(timings, 0.99), 4),
        "max_ms": round(max(timings), 4),
        "within_period": sum(x <= raw["period_ms"] for x in timings),
    }
