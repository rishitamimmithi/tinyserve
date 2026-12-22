"""Profile cached generation on the saved tuning workload (section 15B).

Writes the top ops by self CPU time (torch.profiler) and the top Python functions by own time (cProfile).
  python -m bench.profile_phase2 <label> <threads>
"""
import cProfile, io, json, pstats, sys, time
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

from bench.runner import run_sequential
from bench.workload import load
from tinyserve.engine.generate import generate_cached
from tinyserve.model.gpt2 import load_gpt2

OUT = Path("results/run_2026-12-22")


def main(label: str, threads: int):
    torch.set_num_threads(threads)
    model = load_gpt2("gpt2")
    w = load("results/workloads/tune_n8_allatonce_seed1.json")
    eng = lambda p, n: generate_cached(model, p, n)
    run_sequential(w, eng)  # warm-up

    # where does a request's time go: prefill (until first token) vs decode
    pre = dec = 0.0
    for r in w["requests"]:
        _, st, _ = eng(r["prompt_ids"], r["max_new_tokens"])
        pre += st[0]; dec += st[-1] - st[0]

    t = time.perf_counter()
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        run_sequential(w, eng)
    wall_prof = time.perf_counter() - t
    ka = prof.key_averages()
    table = ka.table(sort_by="self_cpu_time_total", row_limit=15)
    top = sorted(ka, key=lambda e: e.self_cpu_time_total, reverse=True)[:10]
    total_self = sum(e.self_cpu_time_total for e in ka) / 1e6

    pr = cProfile.Profile()
    pr.enable(); run_sequential(w, eng); pr.disable()
    s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(12)

    (OUT / f"phase2_profile_{label}.txt").write_text(
        f"threads={threads}\nprefill_s={pre:.3f} decode_s={dec:.3f}\n"
        f"profiled wall {wall_prof:.3f}s, sum of op self-time {total_self:.3f}s\n\n{table}\n\ncProfile (tottime):\n{s.getvalue()}")
    summary = {"label": label, "threads": threads, "prefill_s": pre, "decode_s": dec,
               "profiled_wall_s": wall_prof, "op_self_time_s": total_self,
               "top10": [{"op": e.key, "self_cpu_s": e.self_cpu_time_total / 1e6, "calls": e.count} for e in top]}
    (OUT / f"phase2_profile_{label}.json").write_text(json.dumps(summary, indent=1))
    print(table); print(json.dumps({k: v for k, v in summary.items() if k != "top10"}))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
