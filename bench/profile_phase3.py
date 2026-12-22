"""Profile batched decode (section 15B): top ops for batch sizes 1, 2 and 8, same context, 2 threads.
  python -m bench.profile_phase3          # before: normal matmuls
  python -m bench.profile_phase3 packed   # after: MKL-packed weights
"""
import json
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

from tinyserve.cache.contiguous import ContiguousKVCache
from tinyserve.model import packed
from tinyserve.model.gpt2 import load_gpt2

OUT = Path("results/run_2026-12-22")


def decode_profile(model, b, steps=20, ctx=48):
    cfg = model.cfg
    ids = torch.randint(0, 50000, (b, ctx), generator=torch.Generator().manual_seed(0))
    cache = ContiguousKVCache(cfg.n_layer, b, cfg.n_head, cfg.n_embd // cfg.n_head, ctx + steps + 3)
    with torch.inference_mode():
        model(ids, cache, last_only=True)
        for _ in range(2):
            model(ids[:, :1], cache, last_only=True)  # warm-up
        with profile(activities=[ProfilerActivity.CPU], record_shapes=True) as prof:
            for _ in range(steps):
                model(ids[:, :1], cache, last_only=True)
    ka = prof.key_averages(group_by_input_shape=True)
    total = sum(e.self_cpu_time_total for e in ka) / 1e6
    top = sorted(ka, key=lambda e: e.self_cpu_time_total, reverse=True)[:10]
    return {"batch": b, "steps": steps, "op_self_time_s": total, "ms_per_step": total / steps * 1e3,
            "top10": [{"op": e.key, "shapes": str(e.input_shapes)[:120], "self_cpu_ms_per_step": e.self_cpu_time_total / 1e3 / steps,
                       "calls_per_step": e.count / steps} for e in top]}


if __name__ == "__main__":
    torch.set_num_threads(2)
    m = load_gpt2("gpt2")
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "packed":  # "after": with packed weights for 2, 8, 32 rows
        packed.pack_weights(m, (2, 8, 32))
        res = [decode_profile(m, b) for b in (1, 2, 8, 32)]
        (OUT / "phase3_profile_decode_packed.json").write_text(json.dumps(res, indent=1))
    else:
        res = [decode_profile(m, b) for b in (1, 2, 8)]
        (OUT / "phase3_profile_decode.json").write_text(json.dumps(res, indent=1))
    for r in res:
        print(f"--- batch {r['batch']}: {r['ms_per_step']:.1f} ms/step of op time")
        for e in r["top10"][:6]:
            print(f"  {e['op']:28s} {e['self_cpu_ms_per_step']:7.2f} ms/step  x{e['calls_per_step']:.0f}  {e['shapes'][:70]}")
