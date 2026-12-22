"""Benchmark runner for a one-request-at-a-time server (Phase 2).

We replay arrivals on a virtual clock instead of sleeping: a request starts at max(its arrival, the time the
server became free), and its real measured run time advances the clock. That is exactly what a single FCFS
server would experience, without waiting in real time. Queueing delay therefore shows up in TTFT and latency.
"""
from __future__ import annotations

from typing import Callable

from bench.metrics import summarise

# engine(prompt_ids, max_new) -> (tokens, per-token timestamps since start, kv cache bytes)
Engine = Callable[[list[int], int], tuple[list[int], list[float], int]]


def ordered(workload: dict) -> list[dict]:
    return sorted(workload["requests"], key=lambda r: r["arrival"])


def replay(workload: dict, results: list[tuple[list[int], list[float], int]]) -> tuple[dict, list[list[int]]]:
    """Turn measured per-request results (in `ordered` order) into server metrics on a virtual FCFS clock."""
    clock, records, outputs, peak_kv = 0.0, [], [], 0
    for r, (toks, stamps, kv_bytes) in zip(ordered(workload), results):
        start = max(clock, r["arrival"])
        clock = start + stamps[-1]
        records.append({"arrival": r["arrival"], "first_token": start + stamps[0], "finish": clock, "n_out": len(toks)})
        outputs.append(toks)
        peak_kv = max(peak_kv, kv_bytes)
    wall = clock - min(r["arrival"] for r in workload["requests"])
    s = summarise(records, wall)
    s["peak_kv_bytes"] = peak_kv
    return s, outputs


def run_sequential(workload: dict, engine: Engine) -> tuple[dict, list[list[int]]]:
    return replay(workload, [engine(r["prompt_ids"], r["max_new_tokens"]) for r in ordered(workload)])
