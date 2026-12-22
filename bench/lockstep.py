"""Interleaved A/B harness for server simulations (batch engines; reused in Phases 4-6).

bench/abtest.py pairs candidates per request, which only works for one-request-at-a-time engines. Here each
candidate is a server generator (bench/sim.py) that yields after every unit of real compute. In each round all
candidates run the same saved workload, and the harness always advances the candidate with the LEAST progress
(ties broken at random, seeded). So all candidates sweep through the workload together in wall time and share
the laptop's speed drift (2-5x over minutes), instead of one running while the machine is fast and another
while it is slow.

Keep rule for throughput decisions: the 25th percentile of the per-round throughput ratio vs the baseline is above
1.0 and an A/A copy of the baseline (when included) stays inside its own noise. Outputs are checked request by
request against the baseline (greedy equivalence).
"""
from __future__ import annotations

import json
import random
from typing import Callable

import numpy as np

from bench.abtest import _settle
from bench.metrics import median_iqr
from bench.sim import server_summary

# a candidate = (apply settings, make a server generator for a workload)
Candidate = tuple[Callable[[], None], Callable[[dict], object]]
METRICS = ("throughput_tok_s", "ttft_p50", "ttft_p95", "tpot_p50", "lat_p50", "lat_p95", "lat_p99",
           "peak_kv_bytes", "kv_slot_waste", "row_step_waste", "mean_batch")


def lockstep(cands: dict[str, Candidate], workload: dict, rounds: int, baseline: str, seed: int = 0,
             exact: dict[str, bool] | None = None, log=None, warmup_units: int = 2) -> dict:
    rng = random.Random(seed)
    for apply, make in cands.values():  # warm-up: a few units per candidate, not recorded
        apply(); _settle()
        g = make(workload)
        for _ in range(warmup_units):
            try:
                next(g)
            except StopIteration:
                break
        g.close()
    per = {n: [] for n in cands}
    for rd in range(rounds):
        gens = {n: make(workload) for n, (_, make) in cands.items()}
        progress = {n: 0.0 for n in cands}
        while gens:
            low = min(progress[n] for n in gens)
            name = rng.choice(sorted(n for n in gens if progress[n] == low))
            cands[name][0](); _settle()
            try:
                progress[name] = next(gens[name])
            except StopIteration as stop:
                per[name].append(stop.value)
                del gens[name]
        if log:
            for n in cands:
                r = per[n][-1]
                log.write(json.dumps({"candidate": n, "round": rd, "stream": server_summary(r, "stream"),
                                      "batch_return": server_summary(r, "batch-return"), "batches": r["batches"],
                                      "latency_s": {i: x["finish"] - x["arrival"] for i, x in r["records"].items()}}) + "\n")
            log.flush()
    _check_outputs(per, baseline, exact or {})
    return {"summary": summarise(per, baseline), "results": per}


def _check_outputs(per: dict, baseline: str, exact: dict) -> None:
    ref = {i: r["output"] for i, r in per[baseline][0]["records"].items()}
    for n, results in per.items():
        same = all({i: r["output"] for i, r in res["records"].items()} == ref for res in results)
        for res in results:
            res["outputs_match_baseline"] = same
        if exact.get(n, True):
            assert same, f"{n} changed greedy outputs"


def summarise(per: dict, baseline: str) -> list[dict]:
    rows = []
    for n, results in per.items():
        row = {"candidate": n, "rounds": len(results), "outputs_match_baseline": results[0]["outputs_match_baseline"]}
        for sem in ("stream", "batch-return"):
            ss = [server_summary(r, sem) for r in results]
            for k in METRICS:
                vals = [s[k] for s in ss if s[k] is not None]
                med, iqr = median_iqr(vals) if vals else (None, None)
                key = k if sem == "stream" else f"br_{k}"
                row[key], row[key + "_iqr"] = med, iqr
        base = [server_summary(r)["throughput_tok_s"] for r in per[baseline]]
        mine = [server_summary(r)["throughput_tok_s"] for r in results]
        ratios = [a / b for a, b in zip(mine, base)]
        row["speedup_median"], row["speedup_iqr"] = median_iqr(ratios)
        row["speedup_q1"] = float(np.percentile(ratios, 25))
        row["faster_rounds"] = sum(r > 1 for r in ratios)
        # per-request latency ratio (stream): baseline latency / this latency, same request, same round
        lat = [b["records"][i]["finish"] - b["records"][i]["arrival"] for b in per[baseline] for i in b["records"]]
        my = [m["records"][i]["finish"] - m["records"][i]["arrival"] for m in results for i in m["records"]]
        row["req_latency_ratio_median"] = float(np.median(np.array(lat) / np.array(my)))
        rows.append(row)
    return rows
