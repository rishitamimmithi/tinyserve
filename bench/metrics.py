"""Metric helpers: percentiles, median/IQR across repeats, per-request latency stats."""
from __future__ import annotations

import numpy as np


def pct(xs: list[float], p: float) -> float:
    return float(np.percentile(xs, p))


def median_iqr(xs: list[float]) -> tuple[float, float]:
    q1, med, q3 = np.percentile(xs, [25, 50, 75])
    return float(med), float(q3 - q1)


def summarise(records: list[dict], wall: float) -> dict:
    """records: one dict per request with arrival, first_token, finish (all in seconds on one clock) and n_out."""
    ttft = [r["first_token"] - r["arrival"] for r in records]
    lat = [r["finish"] - r["arrival"] for r in records]
    tpot = [(r["finish"] - r["first_token"]) / (r["n_out"] - 1) for r in records if r["n_out"] > 1]
    n_out = sum(r["n_out"] for r in records)
    return {"throughput_tok_s": n_out / wall, "wall_s": wall, "out_tokens": n_out,
            "ttft_p50": pct(ttft, 50), "ttft_p95": pct(ttft, 95),
            "tpot_p50": pct(tpot, 50) if tpot else None,
            "lat_p50": pct(lat, 50), "lat_p95": pct(lat, 95), "lat_p99": pct(lat, 99)}
