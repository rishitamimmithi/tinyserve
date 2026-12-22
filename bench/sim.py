"""Server simulations on a virtual clock, written as generators.

Each `yield` comes right after one unit of REAL compute (one batch here; one iteration in Phase 4) and reports
progress (fraction of requests finished). A harness can therefore interleave several candidate servers unit by
unit on this noisy laptop (bench/lockstep.py). Arrival times and queueing are simulated: when the server is idle
the clock jumps to the next arrival instead of sleeping.
"""
from __future__ import annotations

from typing import Callable, Generator

import numpy as np

from bench.metrics import summarise
from bench.runner import ordered
from tinyserve.engine.batch import BatchResult
from tinyserve.engine.generate import generate_cached

RunBatch = Callable[[list[list[int]], list[int]], BatchResult]


def _cost(r: dict) -> int:
    return r["max_new_tokens"]  # decode steps dominate a request's cost


def choose(queue: list[dict], max_batch: int, policy: str) -> list[dict]:
    """Pick up to max_batch requests from the waiting queue (kept in arrival order).

    fcfs: the oldest requests.
    sjf: shortest jobs first (by requested output length). Good average latency; long jobs can starve.
    fcfs-similar: the oldest request plus the waiting requests closest to it in length: less padding and fewer
    wasted decode rows, while the oldest request is never passed over.
    """
    if policy == "fcfs":
        return queue[:max_batch]
    if policy == "sjf":
        return sorted(queue, key=_cost)[:max_batch]
    if policy == "fcfs-similar":
        head = queue[0]
        rest = sorted(queue[1:], key=lambda r: (abs(_cost(r) - _cost(head)),
                                                 abs(len(r["prompt_ids"]) - len(head["prompt_ids"]))))
        return [head] + rest[:max_batch - 1]
    raise ValueError(policy)


def static_server(workload: dict, run_batch: RunBatch, max_batch: int, policy: str = "fcfs") -> Generator[float, None, dict]:
    """Static batching: when the server is free, take up to max_batch waiting requests and run them to completion."""
    reqs, n = ordered(workload), len(workload["requests"])
    i, queue, clock = 0, [], 0.0
    records, batches = {}, []
    while i < n or queue:
        if not queue:
            clock = max(clock, reqs[i]["arrival"])  # idle: jump to the next arrival
        while i < n and reqs[i]["arrival"] <= clock:
            queue.append(reqs[i]); i += 1
        pick = choose(queue, max_batch, policy)
        for r in pick:
            queue.remove(r)
        res = run_batch([r["prompt_ids"] for r in pick], [r["max_new_tokens"] for r in pick])
        end = clock + max(s[-1] for s in res.stamps)
        for r, out, st in zip(pick, res.outputs, res.stamps):
            records[r["id"]] = {"arrival": r["arrival"], "first_token": clock + st[0], "finish": clock + st[-1],
                                "batch_end": end, "n_out": len(out), "output": out}
        batches.append({"size": len(pick), "start": clock, "end": end, "allocated_slots": res.allocated_slots,
                        "used_slots": res.used_slots, "kv_bytes": res.kv_bytes, "row_steps": res.row_steps,
                        "useful_row_steps": res.useful_row_steps})
        clock = end
        yield len(records) / n
    return {"records": records, "batches": batches}


def single_request_engine(model) -> RunBatch:
    """The Phase 2 engine (one request at a time) behind the same interface, as the baseline."""
    def run(prompts, max_new):
        assert len(prompts) == 1
        toks, stamps, kv = generate_cached(model, prompts[0], max_new[0])
        slots = len(prompts[0]) + max_new[0]
        return BatchResult([toks], [stamps], slots, slots, kv, max_new[0] - 1, max_new[0] - 1)
    return run


def server_summary(result: dict, semantics: str = "stream") -> dict:
    """stream: each request's tokens are delivered as they are made (TTFT = first token).
    batch-return: results leave only when the whole batch ends (request-level batching as Orca describes it)."""
    recs = list(result["records"].values())
    if semantics == "batch-return":
        recs = [{**r, "first_token": r["batch_end"], "finish": r["batch_end"]} for r in recs]
    wall = max(r["finish"] for r in recs) - min(r["arrival"] for r in recs)
    s = summarise(recs, wall)
    b = result["batches"]
    s.update(peak_kv_bytes=max(x["kv_bytes"] for x in b),
             kv_slot_waste=1 - sum(x["used_slots"] for x in b) / sum(x["allocated_slots"] for x in b),
             row_step_waste=1 - sum(x["useful_row_steps"] for x in b) / max(1, sum(x["row_steps"] for x in b)),
             mean_batch=float(np.mean([x["size"] for x in b])), n_batches=len(b),
             lat_p99=s["lat_p99"])
    return s
