"""Interleaved A/B testing for a noisy CPU (reused by every phase).

This laptop's speed drifts by 2-5x over minutes (results/run_2026-12-22/microbench*.json). Running candidate A
for 5 passes and then B for 5 passes would mostly measure that drift, and even alternating whole passes
(~1 min each) left an A/A noise band of about +-18% (phase2_opts_pass_interleaved*). So candidates are
interleaved per REQUEST: for each request of the saved workload, every candidate runs it back to back, in a
seeded random order. (A fixed rotation always put the A/A copy right after the baseline and showed a +2.3% bias:
phase2_opts_summary.json.) Each candidate's measured timings are then replayed through the same virtual-clock server
(runner.replay), so the metrics mean exactly what they mean in run_sequential.

Caveat: the per-request pairs are rounds x requests and are not independent (the same 8 requests repeat each
round), and with 8 requests per round p95/p99 latency are close to the maximum.

Reported per candidate: median + IQR over rounds of each metric, and two paired speed-ups vs the baseline:
  - per round: throughput ratio (one value per pass over the workload)
  - per request: baseline time / candidate time for the same request in the same round (rounds x requests values)
A duplicate of the baseline ("A/A") shows what noise alone produces.
Decision rule used in every phase: keep an option only if the 25th percentile of the per-request speed-up is
above 1.0 (faster on at least 3 of 4 paired requests) AND its correctness tests pass.
"""
from __future__ import annotations

import json
import random
from typing import Callable

import numpy as np
import torch

from bench.metrics import median_iqr
from bench.runner import ordered, replay

# setup() applies the candidate's settings (threads, flags) and returns its engine function
Candidate = Callable[[], Callable]
_settle_a = torch.randn(256, 256)


def _settle():
    # after a thread-count change the first parallel op pays the pool start-up; do it outside the timer
    for _ in range(3):
        _settle_a @ _settle_a


def interleaved(cands: dict[str, Candidate], workload: dict, rounds: int, baseline: str,
                exact: dict[str, bool] | None = None, log=None, seed: int = 0) -> dict:
    names, reqs = list(cands), ordered(workload)
    rng = random.Random(seed)
    for n in names:  # warm-up: one full pass per candidate (not timed)
        eng = cands[n](); _settle()
        for r in reqs:
            eng(r["prompt_ids"], r["max_new_tokens"])
    per = {n: [] for n in names}  # per[n][round] = list of (tokens, stamps, kv) per request
    for rd in range(rounds):
        res = {n: [] for n in names}
        for r in reqs:
            for n in rng.sample(names, len(names)):
                eng = cands[n](); _settle()
                res[n].append(eng(r["prompt_ids"], r["max_new_tokens"]))
        for n in names:
            per[n].append(res[n])
    summaries, outputs = {}, {}
    for n in names:
        summaries[n], outputs[n] = [], []
        for rd, res in enumerate(per[n]):
            s, outs = replay(workload, res)
            s["round"] = rd
            summaries[n].append(s); outputs[n].append(outs)
            if log:
                log.write(json.dumps({"candidate": n, **s,
                                      "request_times_s": [st[-1] for _, st, _ in res]}) + "\n")
    ref = outputs[baseline][0]
    for n in names:
        same = all(o == ref for o in outputs[n])
        for s in summaries[n]:
            s["outputs_match_baseline"] = same
        if (exact or {}).get(n, True):
            assert same, f"{n} changed greedy outputs"
    if log:
        log.flush()
    return {"summary": summarise(summaries, per, baseline)}


def summarise(summaries: dict, per: dict, baseline: str) -> list[dict]:
    out = []
    for n, rs in summaries.items():
        row = {"candidate": n, "rounds": len(rs)}
        for key in ("throughput_tok_s", "tpot_p50", "ttft_p50", "lat_p95"):
            vals = [x[key] for x in rs if x[key] is not None]  # tpot is None if every request makes 1 token
            row[key], row[key + "_iqr"] = median_iqr(vals) if vals else (None, None)
        rr = [a["throughput_tok_s"] / b["throughput_tok_s"] for a, b in zip(rs, summaries[baseline])]
        req = [b[1][-1] / a[1][-1] for ra, rb in zip(per[n], per[baseline]) for a, b in zip(ra, rb)]
        row["round_speedup_median"], row["round_speedup_iqr"] = median_iqr(rr)
        row["req_speedup_median"], row["req_speedup_iqr"] = median_iqr(req)
        row["req_speedup_q1"] = float(np.percentile(req, 25))
        row["req_faster_frac"] = float(np.mean([x > 1 for x in req]))
        row["n_pairs"] = len(req)
        row["outputs_match_baseline"] = rs[0]["outputs_match_baseline"]
        out.append(row)
    return out
