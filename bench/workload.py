"""Workload generator: requests with varied prompt/output lengths and Poisson (or all-at-once) arrivals.

Prompts are random token ids (seeded). For timing this is equivalent to real text because GPT-2's cost
depends only on sequence length, not on the words. Output length is fixed per request (EOS is ignored)
so every engine does exactly the same amount of work.
"""
from __future__ import annotations

import json
import random
from pathlib import Path


def make_workload(n: int, rate: float | None, seed: int, prompt_len=(8, 64), out_len=(8, 32)) -> dict:
    """rate = requests per second (Poisson arrivals); None = everything arrives at t=0."""
    rng = random.Random(seed)
    t, reqs = 0.0, []
    for i in range(n):
        if rate:
            t += rng.expovariate(rate)  # exponential gaps => Poisson process
        plen = rng.randint(*prompt_len)
        reqs.append({"id": i, "arrival": round(t, 6), "prompt_ids": [rng.randrange(50257) for _ in range(plen)],
                     "max_new_tokens": rng.randint(*out_len)})
    return {"seed": seed, "rate": rate, "n": n, "prompt_len": prompt_len, "out_len": out_len, "requests": reqs}


def save(w: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(w))


def load(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def with_rate(w: dict, rate: float | None, seed: int) -> dict:
    """The same requests (same prompts and lengths) with new arrival times: Poisson at `rate` req/s, or all at
    t=0 if rate is None. Lets different arrival rates be compared on identical work."""
    rng = random.Random(seed)
    t, reqs = 0.0, []
    for r in w["requests"]:
        if rate:
            t += rng.expovariate(rate)
        reqs.append({**r, "arrival": round(t, 6)})
    return {**w, "rate": rate, "arrival_seed": seed, "requests": reqs}
