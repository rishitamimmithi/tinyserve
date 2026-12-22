"""Phase 3 experiments: static batching.

  python -m bench.exp_phase3 stepmodel        # decode/prefill step time vs batch size (checks the cost model)
  python -m bench.exp_phase3 batch            # E3a: max batch size, all-at-once workload
  python -m bench.exp_phase3 packed           # E3f: MKL-packed weights vs normal matmul, per batch size
  python -m bench.exp_phase3 threads B        # E3b: thread count at batch size B
  python -m bench.exp_phase3 prefill B T      # E3c: padded vs ragged prefill
  python -m bench.exp_phase3 policy B T R     # E3d: fcfs vs sjf vs fcfs-similar (R = 1 for ragged prefill)
  python -m bench.exp_phase3 review B T R P   # E3e: end-of-phase review ideas
  python -m bench.exp_phase3 main B T R P     # Phase 2 engine vs best static batching, several arrival rates
Results: results/run_2026-12-22/phase3_<mode>.jsonl (every round) and phase3_<mode>_summary.json.
"""
import json, sys, time
from pathlib import Path

import torch

from bench.lockstep import lockstep
from bench.metrics import median_iqr
from bench.sim import single_request_engine, static_server
from bench.workload import load, make_workload, save, with_rate
from tinyserve.cache.contiguous import ContiguousKVCache
from tinyserve.engine.batch import generate_batch
from tinyserve.model import gpt2, packed as mklpack
from tinyserve.model.gpt2 import load_gpt2

OUT = Path("results/run_2026-12-22")
WL = Path("results/workloads")
ROUNDS = 5
TUNE = WL / "p3_tune_n48_allatonce_seed11.json"


def tune_workload():
    if not TUNE.exists():
        save(make_workload(48, None, seed=11, prompt_len=(8, 64), out_len=(16, 32)), TUNE)
    return load(TUNE)


def threads(t, packed=False):
    def apply():
        torch.set_num_threads(t)
        gpt2.FAST.mkl_packed = packed
    return apply


def static(model, b, ragged=False, policy="fcfs", compact=False):
    run = lambda ps, ns: generate_batch(model, ps, ns, ragged_prefill=ragged, compact=compact)
    return lambda w: static_server(w, run, b, policy)


def sequential(model):
    return lambda w: static_server(w, single_request_engine(model), 1)


def run(mode, cands, workload, baseline, rounds=ROUNDS):
    with open(OUT / f"phase3_{mode}.jsonl", "w") as log:
        res = lockstep(cands, workload, rounds, baseline, seed=3, log=log)
    rows = res["summary"]
    (OUT / f"phase3_{mode}_summary.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(f"{r['candidate']:30s} thr {r['throughput_tok_s']:6.1f} (IQR {r['throughput_tok_s_iqr']:4.1f}) "
              f"x{r['speedup_median']:.3f} q1 {r['speedup_q1']:.3f} [{r['faster_rounds']}/{r['rounds']}] | "
              f"ttft p50 {r['ttft_p50']:5.2f} lat p50 {r['lat_p50']:5.2f} p95 {r['lat_p95']:5.2f} | "
              f"br lat p95 {r['br_lat_p95']:5.2f} | kv waste {r['kv_slot_waste']:.0%} rows {r['row_step_waste']:.0%} "
              f"peak {r['peak_kv_bytes']/2**20:.0f}MB", flush=True)
    return rows


def stepmodel(model, t=2):
    """Time one decode step and one padded prefill per batch size; batch sizes interleaved over 7 rounds."""
    torch.set_num_threads(t)
    cfg, sizes, ctx = model.cfg, (1, 2, 4, 8, 16, 32), 48
    dec, pre = {b: [] for b in sizes}, {b: [] for b in sizes}
    g = torch.Generator().manual_seed(0)
    with torch.inference_mode():
        for rd in range(8):  # round 0 = warm-up
            for b in sizes:
                ids = torch.randint(0, 50000, (b, ctx), generator=g)
                cache = ContiguousKVCache(cfg.n_layer, b, cfg.n_head, cfg.n_embd // cfg.n_head, ctx + 6)
                s = time.perf_counter(); model(ids, cache, last_only=True); p = time.perf_counter() - s
                d = []
                for _ in range(5):
                    s = time.perf_counter(); model(ids[:, :1], cache, last_only=True); d.append(time.perf_counter() - s)
                if rd:
                    pre[b].append(p); dec[b] += d
    rows = []
    for b in sizes:
        (dm, di), (pm, pi) = median_iqr(dec[b]), median_iqr(pre[b])
        rows.append({"batch": b, "decode_step_ms": dm * 1e3, "decode_step_iqr_ms": di * 1e3,
                     "decode_ms_per_token": dm * 1e3 / b, "decode_tok_s": b / dm,
                     "prefill_ms": pm * 1e3, "prefill_iqr_ms": pi * 1e3, "prefill_ms_per_token": pm * 1e3 / (b * ctx)})
        print({k: round(v, 2) for k, v in rows[-1].items()}, flush=True)
    (OUT / "phase3_stepmodel.json").write_text(json.dumps({"threads": t, "context": ctx, "rows": rows}, indent=1))


def batch_sizes(model):
    cands = {"phase2 one-at-a-time": (threads(2), sequential(model))}
    for b in (1, 2, 4, 8, 16, 32):
        cands[f"static B={b}"] = (threads(2), static(model, b))
    run("batch", cands, tune_workload(), "phase2 one-at-a-time")


def packed_sweep(model):
    """E3f: MKL-packed weights (packed once for M = B rows) vs the normal matmul, per batch size."""
    sizes = (2, 4, 8, 16)
    mklpack.pack_weights(model, sizes)
    cands = {"B=8": (threads(2), static(model, 8)), "B=8 (A/A)": (threads(2), static(model, 8))}
    for b in sizes:
        if b != 8:
            cands[f"B={b}"] = (threads(2), static(model, b))
        cands[f"B={b} packed"] = (threads(2, packed=True), static(model, b))
    run("packed", cands, tune_workload(), "B=8")
    mklpack.unpack_weights(model)


def packed_big(model):
    """E3f-2: re-pick the batch size with packed weights (packing changed the curve)."""
    mklpack.pack_weights(model, (16, 32, 48))
    cands = {"B=16 packed": (threads(2, True), static(model, 16)), "B=16 packed (A/A)": (threads(2, True), static(model, 16)),
             "B=32 packed": (threads(2, True), static(model, 32)), "B=48 packed": (threads(2, True), static(model, 48)),
             "B=32": (threads(2), static(model, 32))}
    run("packed_big", cands, tune_workload(), "B=16 packed")
    mklpack.unpack_weights(model)


PACK_ROWS = (2, 4, 8, 16, 32)  # packed row counts used from E3b on (powers of two up to the chosen B=32)


def thread_counts(model, b):
    """E3b: threads at the chosen batch size, packed weights (decode is now compute-heavy)."""
    mklpack.pack_weights(model, PACK_ROWS)
    cands = {f"B={b} threads=2": (threads(2, True), static(model, b)),
             f"B={b} threads=2 (A/A)": (threads(2, True), static(model, b))}
    for t in (1, 4, 6, 8):
        cands[f"B={b} threads={t}"] = (threads(t, True), static(model, b))
    run("threads", cands, tune_workload(), f"B={b} threads=2")
    mklpack.unpack_weights(model)


def prefill(model, b, t):
    """E3c: padded vs ragged prefill (packed weights)."""
    mklpack.pack_weights(model, PACK_ROWS)
    cands = {"padded prefill": (threads(t, True), static(model, b)),
             "padded prefill (A/A)": (threads(t, True), static(model, b)),
             "ragged prefill": (threads(t, True), static(model, b, ragged=True))}
    run("prefill", cands, tune_workload(), "padded prefill")
    mklpack.unpack_weights(model)


def policy(model, b, t, ragged):
    """E3d: batch formation policy (packed weights)."""
    mklpack.pack_weights(model, PACK_ROWS)
    cands = {p: (threads(t, True), static(model, b, ragged, p)) for p in ("fcfs", "sjf", "fcfs-similar")}
    cands["fcfs (A/A)"] = (threads(t, True), static(model, b, ragged, "fcfs"))
    run("policy", cands, tune_workload(), "fcfs")
    mklpack.unpack_weights(model)


def review(model, b, t, ragged, pol):
    """E3e (section 15E): drop finished rows (compaction to packed sizes), with and without packing."""
    mklpack.pack_weights(model, PACK_ROWS)
    cands = {"chosen": (threads(t, True), static(model, b, ragged, pol)),
             "chosen (A/A)": (threads(t, True), static(model, b, ragged, pol)),
             "+compact": (threads(t, True), static(model, b, ragged, pol, compact=True)),
             "unpacked": (threads(t), static(model, b, ragged, pol)),
             "unpacked +compact (halving)": (threads(t), static(model, b, ragged, pol, compact=True))}
    run("review", cands, tune_workload(), "chosen")
    mklpack.unpack_weights(model)


def review2(model, b, t, ragged, pol):
    """E3e re-run: the first review run's A/A copy passed the keep rule (noise ~10%), so 9 rounds."""
    mklpack.pack_weights(model, PACK_ROWS)
    cands = {"chosen": (threads(t, True), static(model, b, ragged, pol)),
             "chosen (A/A)": (threads(t, True), static(model, b, ragged, pol)),
             "+compact": (threads(t, True), static(model, b, ragged, pol, compact=True))}
    run("review2", cands, tune_workload(), "chosen", rounds=9)
    mklpack.unpack_weights(model)


def review3(model, b, t, ragged, pol):
    """E3e-3 (second end-of-phase idea): decode masks as slices of a per-batch table."""
    from tinyserve.engine import batch as batch_mod
    mklpack.pack_weights(model, PACK_ROWS)
    def with_mask(flag):
        base = threads(t, True)
        def apply():
            base(); batch_mod.REUSE_DECODE_MASK = flag
        return apply
    cands = {"chosen": (with_mask(False), static(model, b, ragged, pol)),
             "chosen (A/A)": (with_mask(False), static(model, b, ragged, pol)),
             "+reuse decode mask": (with_mask(True), static(model, b, ragged, pol))}
    run("review3", cands, tune_workload(), "chosen", rounds=9)
    batch_mod.REUSE_DECODE_MASK = False
    mklpack.unpack_weights(model)


def main_bench(model, b, t, ragged, pol):
    """Phase 2 one-at-a-time engine vs the chosen static batching, same 48 requests at 4 arrival patterns."""
    mklpack.pack_weights(model, PACK_ROWS)
    base = load(WL / "p3_main_n48_seed12.json") if (WL / "p3_main_n48_seed12.json").exists() else None
    if base is None:
        base = make_workload(48, None, seed=12, prompt_len=(8, 64), out_len=(16, 32))
        save(base, WL / "p3_main_n48_seed12.json")
    for rate in (None, 4.0, 2.0, 1.0):
        w = with_rate(base, rate, seed=13)
        name = "allatonce" if rate is None else f"poisson{rate:g}"
        save(w, WL / f"p3_main_n48_seed12_{name}.json")
        cands = {"phase2 one-at-a-time": (threads(2), sequential(model)),
                 f"static B={b}": (threads(t, True), static(model, b, ragged, pol))}
        run(f"main_{name}", cands, w, "phase2 one-at-a-time")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    m = load_gpt2("gpt2")
    a = sys.argv[1:]
    {"stepmodel": lambda: stepmodel(m), "batch": lambda: batch_sizes(m), "packed": lambda: packed_sweep(m), "packedbig": lambda: packed_big(m),
     "threads": lambda: thread_counts(m, int(a[1])), "prefill": lambda: prefill(m, int(a[1]), int(a[2])),
     "policy": lambda: policy(m, int(a[1]), int(a[2]), a[3] == "1"),
     "review3": lambda: review3(m, int(a[1]), int(a[2]), a[3] == "1", a[4]),
     "review2": lambda: review2(m, int(a[1]), int(a[2]), a[3] == "1", a[4]),
     "review": lambda: review(m, int(a[1]), int(a[2]), a[3] == "1", a[4]),
     "main": lambda: main_bench(m, int(a[1]), int(a[2]), a[3] == "1", a[4])}[a[0]]()
