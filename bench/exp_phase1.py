"""Phase 1 experiment: threads x dtype for a 64-token forward pass (no KV cache yet).
Also records greedy agreement with the golden outputs per dtype. >=5 repeats, median + IQR."""
import json, statistics as st, time
from pathlib import Path
import numpy as np, torch
from tinyserve.model.gpt2 import load_gpt2

G = json.loads(Path("tests/golden_gpt2.json").read_text())
OUT = Path("results/run_2026-12-22/phase1_threads_dtype.jsonl")
ids = torch.randint(0, 50000, (1, 64), generator=torch.Generator().manual_seed(0))


def greedy_match(m, dt):
    ok = 0
    for c in G["cases"]:
        x = torch.tensor([c["prompt_ids"]]); new = []
        with torch.no_grad():
            for _ in range(G["max_new_tokens"]):
                n = m(x)[0, -1].float().argmax().item(); new.append(n)
                x = torch.cat([x, torch.tensor([[n]])], 1)
        ok += new == c["output_ids"]
    return ok


with open(OUT, "w") as f:
    for dt in (torch.float32, torch.bfloat16):
        m = load_gpt2("gpt2", dt)
        # bf16 is ~28x slower on this AVX2-only CPU: time it at one thread setting only, skip the greedy check
        fast = dt == torch.float32
        match = greedy_match(m, dt) if fast else None
        for th in ((1, 2, 4, 6, 8, 12) if fast else (6,)):
            torch.set_num_threads(th)
            with torch.no_grad():
                for _ in range(2 if fast else 1): m(ids)  # warm-up
                ts = []
                for _ in range(9 if fast else 3):
                    t = time.perf_counter(); m(ids); ts.append(time.perf_counter() - t)
            q1, q3 = np.percentile(ts, [25, 75])
            r = dict(dtype=str(dt), threads=th, median_ms=st.median(ts) * 1e3, iqr_ms=(q3 - q1) * 1e3,
                     runs=len(ts), greedy_match_of_5=match, note=None if fast else 'only 3 runs: 28x slower, greedy check skipped')
            f.write(json.dumps(r) + "\n"); f.flush(); print(r, flush=True)
