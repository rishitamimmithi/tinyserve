"""Phase 2 experiments and benchmark table.

  python -m bench.exp_phase2 tune            # (first sweep, run before the perf plan) threads x attention impl
  python -m bench.exp_phase2 opts            # E2a: each fast-path option alone vs baseline, interleaved
  python -m bench.exp_phase2 opts2           # E2a-2: marginal gain of each small option on top of fused_ops
  python -m bench.exp_phase2 threads         # E2b: thread count with the chosen options
  python -m bench.exp_phase2 split T         # E2c: prefill thread count != decode thread count
  python -m bench.exp_phase2 chunk T         # E2d: prefill chunk size
  python -m bench.exp_phase2 int8 T          # E2e: int8 dynamic quantisation of everything (approximate; accuracy measured)
  python -m bench.exp_phase2 int8layers      # E2e diagnosis: one layer type quantised at a time
  python -m bench.exp_phase2 int8sel T       # E2e-2: selective int8 (head fp32; with/without mlp.c_proj)
  python -m bench.exp_phase2 review T        # E2f: end-of-phase review ideas (empty KV alloc, reused step tensors)
  python -m bench.exp_phase2 scaling T       # step time vs context length, cache vs no cache
  python -m bench.exp_phase2 main T          # no cache vs kv cache, all-at-once and Poisson workloads
Results go to results/run_2026-12-22/phase2_<mode>.jsonl (every run) and phase2_<mode>_summary.json.
"""
import json, statistics as st, sys, time
from pathlib import Path

import torch

from bench.abtest import interleaved
from bench.metrics import median_iqr
from bench.runner import run_sequential
from bench.workload import load, make_workload, save
from tinyserve.cache.contiguous import ContiguousKVCache
from tinyserve.engine import generate as gen
from tinyserve.model import gpt2
from tinyserve.model.gpt2 import load_gpt2

OUT = Path("results/run_2026-12-22")
WL = Path("results/workloads")
ROUNDS = 7
TUNE_WL = WL / "tune_n8_allatonce_seed1.json"
# chosen from E2a + E2a-2 (fused_ops alone 1.16x; the other three together +8.9% on top, q1 1.039)
CHOSEN = dict(sdpa=True, fused_ops=True, skip_decode_mask=True, inference_mode=True)
CHOSEN_THREADS = 2  # E2b final: 2, 4, 6 tie (2 vs 6 = 1.010x, q1 0.936); 1 and 8 slower. 2 = fewer cores


def setup(model, threads, sdpa=False, fused_ops=False, skip_decode_mask=False, inference_mode=False,
          empty_kv=False, reuse_step_tensors=False, prefill_threads=None, chunk=None):
    def apply():
        gpt2.FAST.sdpa, gpt2.FAST.fused_ops, gpt2.FAST.skip_decode_mask = sdpa, fused_ops, skip_decode_mask
        gpt2.FAST.cached_positions = reuse_step_tensors  # same idea in the model: no per-step small tensor
        gen.OPTS.inference_mode, gen.OPTS.empty_kv = inference_mode, empty_kv
        gen.OPTS.reuse_step_tensors = reuse_step_tensors
        torch.set_num_threads(threads)
        return lambda p, n: gen.generate_cached(model, p, n, prefill_chunk=chunk, prefill_threads=prefill_threads)
    return apply


def run(mode, cands, workload, baseline, exact=None):
    with open(OUT / f"phase2_{mode}.jsonl", "w") as log:
        res = interleaved(cands, workload, ROUNDS, baseline, exact, log)
    (OUT / f"phase2_{mode}_summary.json").write_text(json.dumps(res["summary"], indent=1))
    for r in res["summary"]:
        print(f"{r['candidate']:26s} thr {r['throughput_tok_s']:6.2f} (IQR {r['throughput_tok_s_iqr']:5.2f}) "
              f"tpot {(r['tpot_p50'] or 0)*1e3:6.1f}ms ttft {r['ttft_p50']:5.2f}s | round x{r['round_speedup_median']:.3f} "
              f"| req x{r['req_speedup_median']:.3f} q1 {r['req_speedup_q1']:.3f} faster {r['req_faster_frac']:.0%}",
              flush=True)
    return res


def tune(model):
    """The first sweep (run before the performance plan, kept as the 'before' baseline).
    Sequential blocks, not interleaved, so it is sensitive to drift; see abtest.py."""
    w = make_workload(8, None, seed=1, prompt_len=(8, 64), out_len=(16, 32))
    save(w, TUNE_WL)
    with open(OUT / "phase2_tune.jsonl", "w") as f:
        for sdpa in (False, True):
            for th in (1, 2, 4, 6, 8):
                eng = setup(model, th, sdpa=sdpa)()
                run_sequential(w, eng)  # warm-up
                runs = [run_sequential(w, eng)[0] for _ in range(5)]
                r = dict(name=f"cached sdpa={sdpa} threads={th}", repeats=5, sdpa=sdpa, threads=th)
                for k in ("throughput_tok_s", "ttft_p50", "lat_p50", "lat_p95", "wall_s"):
                    r[k], r[k + "_iqr"] = median_iqr([x[k] for x in runs])
                r["peak_kv_bytes"] = runs[0]["peak_kv_bytes"]
                f.write(json.dumps(r) + "\n"); f.flush(); print(r, flush=True)


def opts(model):
    w = load(TUNE_WL)
    cands = {"baseline": setup(model, 6), "baseline (A/A copy)": setup(model, 6),
             "+skip_decode_mask": setup(model, 6, skip_decode_mask=True),
             "+fused_ops": setup(model, 6, fused_ops=True),
             "+sdpa": setup(model, 6, sdpa=True),
             "+inference_mode": setup(model, 6, inference_mode=True),
             "all four": setup(model, 6, True, True, True, True)}
    run("opts", cands, w, "baseline")


def opts2(model):
    """E2a-2: forward selection. Each small option's marginal gain on top of the E2a winner (fused_ops)."""
    w = load(TUNE_WL)
    f = dict(fused_ops=True)
    cands = {"fused": setup(model, 6, **f), "fused (A/A copy)": setup(model, 6, **f),
             "fused+skip_mask": setup(model, 6, skip_decode_mask=True, **f),
             "fused+sdpa": setup(model, 6, sdpa=True, **f),
             "fused+inference_mode": setup(model, 6, inference_mode=True, **f),
             "fused+all three": setup(model, 6, sdpa=True, skip_decode_mask=True, inference_mode=True, **f)}
    run("opts2", cands, w, "fused")


def review(model, t):
    """E2f (section 15E, end-of-phase review): two more small changes on top of the chosen settings."""
    w = load(TUNE_WL)
    cands = {"chosen": setup(model, t, **CHOSEN), "chosen (A/A copy)": setup(model, t, **CHOSEN),
             "+empty_kv": setup(model, t, empty_kv=True, **CHOSEN),
             "+reuse_step_tensors": setup(model, t, reuse_step_tensors=True, **CHOSEN),
             "+both": setup(model, t, empty_kv=True, reuse_step_tensors=True, **CHOSEN)}
    run("review", cands, w, "chosen")


def threads(model):
    w = load(TUNE_WL)
    cands = {f"threads={t}": setup(model, t, **CHOSEN) for t in (6, 1, 2, 4, 8)}
    cands["threads=6 (A/A copy)"] = setup(model, 6, **CHOSEN)
    run("threads", cands, w, "threads=6")


def split(model, t):
    w = load(TUNE_WL)
    cands = {f"all {t}": setup(model, t, **CHOSEN)}
    for p in (1, 2, 4, 6, 8):
        if p != t:
            cands[f"prefill {p} / decode {t}"] = setup(model, t, prefill_threads=p, **CHOSEN)
    run("split", cands, w, f"all {t}")


def chunk(model, t):
    w = load(TUNE_WL)
    cands = {"whole prompt": setup(model, t, **CHOSEN)}
    for c in (8, 16, 32):
        cands[f"chunk {c}"] = setup(model, t, chunk=c, **CHOSEN)
    run("chunk", cands, w, "whole prompt")


def int8_accuracy(model, q, golden):
    acc = {"greedy_identical_of_5": 0, "teacher_forced_top1_agree": [], "max_abs_logit_diff": 0.0}
    with torch.inference_mode():
        for c in golden["cases"]:
            out, _, _ = gen.generate_cached(q, c["prompt_ids"], golden["max_new_tokens"])
            acc["greedy_identical_of_5"] += out == c["output_ids"]
            seq = torch.tensor([c["prompt_ids"] + c["output_ids"]])
            a, b = model(seq), q(seq)
            acc["teacher_forced_top1_agree"].append((a.argmax(-1) == b.argmax(-1)).float().mean().item())
            acc["max_abs_logit_diff"] = max(acc["max_abs_logit_diff"], (a - b).abs().max().item())
    acc["teacher_forced_top1_agree"] = st.mean(acc["teacher_forced_top1_agree"])
    return acc


def int8(model, t, variant="all"):
    """E2e: int8 dynamic quantisation (approximate). 'all' = every Linear + head (first run, broken accuracy);
    'selective' = head kept fp32, with and without mlp.c_proj (the worst layer in the per-layer diagnosis)."""
    from tinyserve.model.quant import ALL_LAYERS, quantize_int8
    golden = json.loads(Path("tests/golden_gpt2.json").read_text())
    setup(model, t, **CHOSEN)()
    if variant == "all":
        qs = {"int8 dynamic": quantize_int8(model, ALL_LAYERS, head=True)}
    else:
        qs = {"int8 linears, fp32 head": quantize_int8(model, ALL_LAYERS),
              "int8 3 linears (no mlp.c_proj)": quantize_int8(model, ("c_attn", "attn.c_proj", "c_fc"))}
    tag = "int8_all" if variant == "all" else "int8_selective"
    accs = {}
    for name, q in qs.items():
        accs[name] = int8_accuracy(model, q, golden); print(name, accs[name], flush=True)
    (OUT / f"phase2_{tag}_accuracy.json").write_text(json.dumps(accs, indent=1))
    cands = {"fp32": setup(model, t, **CHOSEN), **{n: setup(q, t, **CHOSEN) for n, q in qs.items()}}
    run(tag, cands, load(TUNE_WL), "fp32", exact={n: False for n in qs})


def per_layer_int8(model):
    """Diagnosis: quantise ONE layer type at a time, report teacher-forced top-1 agreement with fp32."""
    from tinyserve.model.quant import quantize_int8
    golden = json.loads(Path("tests/golden_gpt2.json").read_text())
    rows = {}
    for which in ("c_attn", "attn.c_proj", "c_fc", "mlp.c_proj", "head"):
        q = quantize_int8(model, (which,) if which != "head" else (), head=which == "head")
        rows[which] = int8_accuracy(model, q, golden)["teacher_forced_top1_agree"]
        print(which, rows[which], flush=True)
    (OUT / "phase2_int8_per_layer.json").write_text(json.dumps(rows, indent=1))


def scaling(model, t):
    """Step time vs context length. Lengths are interleaved over 7 rounds (drift hits all lengths alike);
    each round times 5 cached decode steps and 1 no-cache forward per length."""
    setup(model, t, **CHOSEN)()
    cfg = model.cfg
    lens = (16, 128, 512, 1000)
    ids = {L: torch.randint(0, 50000, (1, L), generator=torch.Generator().manual_seed(L)) for L in lens}
    cached, nocache = {L: [] for L in lens}, {L: [] for L in lens}
    with torch.inference_mode():
        for rd in range(8):  # round 0 is warm-up
            for L in lens:
                cache = ContiguousKVCache(cfg.n_layer, 1, cfg.n_head, cfg.n_embd // cfg.n_head, L + 6)
                model(ids[L], cache, last_only=True)
                for _ in range(5):
                    s = time.perf_counter(); model(ids[L][:, :1], cache, last_only=True)
                    if rd: cached[L].append(time.perf_counter() - s)
                s = time.perf_counter(); model(ids[L], last_only=True)
                if rd: nocache[L].append(time.perf_counter() - s)
    rows = []
    for L in lens:
        (cm, ci), (nm, ni) = median_iqr(cached[L]), median_iqr(nocache[L])
        rows.append({"context": L, "cached_step_ms": cm * 1e3, "cached_step_iqr_ms": ci * 1e3, "cached_n": len(cached[L]),
                     "nocache_step_ms": nm * 1e3, "nocache_step_iqr_ms": ni * 1e3, "nocache_n": len(nocache[L])})
        print(rows[-1], flush=True)
    (OUT / "phase2_scaling.json").write_text(json.dumps({"threads": t, "rows": rows}, indent=1))


def main_bench(model, t):
    w1 = make_workload(8, None, seed=2, prompt_len=(8, 64), out_len=(16, 32))
    w2 = make_workload(8, 0.5, seed=2, prompt_len=(8, 64), out_len=(16, 32))
    save(w1, WL / "main_n8_allatonce_seed2.json"); save(w2, WL / "main_n8_poisson0.5_seed2.json")
    def nocache(threads):
        # no-cache recomputes the whole sequence each step (compute bound), so it also gets 6 threads,
        # the best setting for compute-bound prefill in Phase 1/E2b, to avoid a thread count tuned only for the cache
        return lambda: (setup(model, threads, **CHOSEN)(), lambda p, n: (*gen.generate_nocache(model, p, n), 0))[1]
    for name, w in (("allatonce", w1), ("poisson0.5", w2)):
        cands = {"no cache": nocache(t), "no cache, 6 threads": nocache(6), "kv cache": setup(model, t, **CHOSEN)}
        run(f"main_{name}", cands, w, "no cache")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    m = load_gpt2("gpt2")
    mode = sys.argv[1]
    t = int(sys.argv[2]) if len(sys.argv) > 2 else None
    {"tune": lambda: tune(m), "opts": lambda: opts(m), "opts2": lambda: opts2(m), "threads": lambda: threads(m), "split": lambda: split(m, t),
     "chunk": lambda: chunk(m, t), "int8": lambda: int8(m, t), "int8sel": lambda: int8(m, t, "selective"),
     "int8layers": lambda: per_layer_int8(m), "scaling": lambda: scaling(m, t),
     "main": lambda: main_bench(m, t), "review": lambda: review(m, t)}[mode]()
