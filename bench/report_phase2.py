"""Render the Phase 2 tables in RESULTS_LOG.md straight from the result files (no hand-copied numbers)."""
import json
from pathlib import Path

R = Path("results/run_2026-12-22")


def ab_table(name: str, title: str) -> str:
    rows = json.loads((R / f"phase2_{name}_summary.json").read_text())
    has_req = "req_speedup_median" in rows[0]
    out = [f"**{title}** — source `results/run_2026-12-22/phase2_{name}_summary.json` (per-run data: `phase2_{name}.jsonl`)\n"]
    if has_req:
        out.append("| candidate | rounds | throughput tok/s (median, IQR) | TPOT p50 ms | TTFT p50 s | per-request speed-up median (IQR) | q1 | faster on | outputs = baseline |")
        out.append("|---|---|---|---|---|---|---|---|---|")
        for r in rows:
            out.append(f"| {r['candidate']} | {r['rounds']} | {r['throughput_tok_s']:.2f} ({r['throughput_tok_s_iqr']:.2f}) | "
                       f"{r['tpot_p50']*1e3:.1f} | {r['ttft_p50']:.2f} | {r['req_speedup_median']:.3f} ({r['req_speedup_iqr']:.3f}) | "
                       f"{r['req_speedup_q1']:.3f} | {r['req_faster_frac']:.0%} of {r['n_pairs']} | {r['outputs_match_baseline']} |")
    else:  # whole-pass interleaving (first version of the harness)
        out.append("| candidate | rounds | throughput tok/s (median, IQR) | TPOT p50 ms | per-round speed-up median (IQR) | q1 | faster rounds |")
        out.append("|---|---|---|---|---|---|---|")
        for r in rows:
            out.append(f"| {r['candidate']} | {r['rounds']} | {r['throughput_tok_s']:.2f} ({r['throughput_tok_s_iqr']:.2f}) | "
                       f"{r['tpot_p50']*1e3:.1f} | {r['speedup_median']:.3f} ({r['speedup_iqr']:.3f}) | {r['speedup_q1']:.3f} | {r['faster_in_rounds']}/{r['rounds']} |")
    return "\n".join(out) + "\n"


def tune_table() -> str:
    out = ["**First sweep (sequential blocks, before the performance plan)** — source `results/run_2026-12-22/phase2_tune.jsonl`\n",
           "| attention | threads | throughput tok/s (median, IQR) | TTFT p50 s | latency p95 s |", "|---|---|---|---|---|"]
    for line in (R / "phase2_tune.jsonl").read_text().splitlines():
        r = json.loads(line)
        out.append(f"| {'sdpa' if r['sdpa'] else 'manual'} | {r['threads']} | {r['throughput_tok_s']:.2f} ({r['throughput_tok_s_iqr']:.2f}) | "
                   f"{r['ttft_p50']:.2f} | {r['lat_p95']:.2f} |")
    return "\n".join(out) + "\n"


def micro_table() -> str:
    out = ["**Machine micro-benchmarks, two runs ~2 min apart** — sources `microbench.json`, `microbench_repeat.json`\n",
           "| threads | read GB/s (run 1 / run 2) | GEMM 1024^3 GFLOP/s (1 / 2) | GEMV 768x3072 us (1 / 2) |", "|---|---|---|---|"]
    a = json.loads((R / "microbench.json").read_text()); b = json.loads((R / "microbench_repeat.json").read_text())
    for x, y in zip(a, b):
        out.append(f"| {x['threads']} | {x['read_GBps']} / {y['read_GBps']} | {x['gemm_GFLOPs']} / {y['gemm_GFLOPs']} | "
                   f"{x['gemv_768x3072_us']} / {y['gemv_768x3072_us']} |")
    return "\n".join(out) + "\n"


def int8_tables() -> str:
    out = ["**int8 accuracy** — sources `phase2_int8_all_accuracy.json`, `phase2_int8_selective_accuracy.json`, `phase2_int8_per_layer.json`\n",
           "| variant | greedy identical (of 5) | teacher-forced top-1 agreement with fp32 | max abs logit diff |", "|---|---|---|---|"]
    a = json.loads((R / "phase2_int8_all_accuracy.json").read_text())
    out.append(f"| int8 all Linear + head | {a['greedy_identical_of_5']} | {a['teacher_forced_top1_agree']:.1%} | {a['max_abs_logit_diff']:.1f} |")
    for n, v in json.loads((R / "phase2_int8_selective_accuracy.json").read_text()).items():
        out.append(f"| {n} | {v['greedy_identical_of_5']} | {v['teacher_forced_top1_agree']:.1%} | {v['max_abs_logit_diff']:.1f} |")
    out += ["", "| only this layer type in int8 | top-1 agreement |", "|---|---|"]
    for n, v in json.loads((R / "phase2_int8_per_layer.json").read_text()).items():
        out.append(f"| {n} | {v:.1%} |")
    return "\n".join(out) + "\n"


def scaling_table() -> str:
    d = json.loads((R / "phase2_scaling.json").read_text())
    out = [f"**Step time vs context length ({d['threads']} threads, lengths interleaved over 7 rounds)** — source `phase2_scaling.json`\n",
           "| context tokens | cached decode step ms (median, IQR, n) | no-cache step ms (median, IQR, n) | ratio |", "|---|---|---|---|"]
    for r in d["rows"]:
        out.append(f"| {r['context']} | {r['cached_step_ms']:.1f} ({r['cached_step_iqr_ms']:.1f}, {r['cached_n']}) | "
                   f"{r['nocache_step_ms']:.1f} ({r['nocache_step_iqr_ms']:.1f}, {r['nocache_n']}) | {r['nocache_step_ms']/r['cached_step_ms']:.1f}x |")
    return "\n".join(out) + "\n"


def profile_table(label: str) -> str:
    p = json.loads((R / f"phase2_profile_{label}.json").read_text())
    out = [f"**Profile `{label}`** ({p['threads']} threads) — source `phase2_profile_{label}.json` / `.txt`. "
           f"Prefill {p['prefill_s']:.2f} s, decode {p['decode_s']:.2f} s (unprofiled pass); profiled wall {p['profiled_wall_s']:.2f} s, "
           f"sum of op self-time {p['op_self_time_s']:.2f} s.\n", "| op | self CPU s | share of op time | calls |", "|---|---|---|---|"]
    for e in p["top10"]:
        out.append(f"| `{e['op']}` | {e['self_cpu_s']:.3f} | {e['self_cpu_s']/p['op_self_time_s']:.1%} | {e['calls']} |")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    parts = [micro_table(), profile_table("before"), tune_table(),
             ab_table("opts_pass_interleaved", "E2a, first harness (whole passes interleaved, 6 threads)"),
             ab_table("opts_rotation", "E2a, second harness (per-request interleaving, fixed rotating order: shows a +2.3% A/A order bias)"),
             ab_table("opts", "E2a (final, re-run after review): each option alone vs reference path (per-request, random order, 6 threads)"),
             ab_table("opts2", "E2a-2: marginal gain on top of fused_ops (random order, 6 threads)"),
             ab_table("threads_noAA", "E2b, first run (no A/A control)"),
             ab_table("threads", "E2b (final, re-run with A/A control after review): thread count with the chosen options"),
             ab_table("split", "E2c: separate prefill thread count (decode 2 threads)"),
             ab_table("chunk", "E2d: prefill chunk size (2 threads)"),
             ab_table("review", "E2f: end-of-phase review ideas (2 threads)"),
             ab_table("int8_all", "E2e: int8 everything (approximate, outputs differ)"),
             ab_table("int8_selective", "E2e-2: selective int8 (approximate, outputs differ)"),
             int8_tables(), scaling_table()]
    for extra in ("main_allatonce_v1", "main_poisson0.5_v1", "main_allatonce", "main_poisson0.5"):
        if (R / f"phase2_{extra}_summary.json").exists():
            parts.append(ab_table(extra, f"Main table{' (first run, no-cache only at 2 threads)' if extra.endswith('_v1') else ' (final)'}: no cache vs KV cache, workload `{extra.removeprefix('main_').removesuffix('_v1')}`"))
    if (R / "phase2_profile_after.json").exists():
        parts.append(profile_table("after"))
    Path("results/phase2_tables.md").write_text("\n".join(parts))
    print("wrote results/phase2_tables.md")
