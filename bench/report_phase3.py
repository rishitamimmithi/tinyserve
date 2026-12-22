"""Render the Phase 3 tables for RESULTS_LOG.md from the result files (no hand-copied numbers)."""
import json
from pathlib import Path

R = Path("results/run_2026-12-22")


def lock_table(name: str, title: str) -> str:
    rows = json.loads((R / f"phase3_{name}_summary.json").read_text())
    out = [f"**{title}** — source `results/run_2026-12-22/phase3_{name}_summary.json` (per-round data: `phase3_{name}.jsonl`)\n",
           "| candidate | rounds | throughput tok/s (median, IQR) | speed-up vs baseline (median, IQR) | q1 | faster rounds | "
           "TTFT p50 s | latency p50 / p95 / p99 s (stream) | latency p95 s (batch-return) | KV slot waste | wasted row-steps | peak KV MB | outputs = baseline |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r['candidate']} | {r['rounds']} | {r['throughput_tok_s']:.1f} ({r['throughput_tok_s_iqr']:.1f}) | "
                   f"{r['speedup_median']:.3f} ({r['speedup_iqr']:.3f}) | {r['speedup_q1']:.3f} | {r['faster_rounds']}/{r['rounds']} | "
                   f"{r['ttft_p50']:.2f} | {r['lat_p50']:.2f} / {r['lat_p95']:.2f} / {r['lat_p99']:.2f} | {r['br_lat_p95']:.2f} | "
                   f"{r['kv_slot_waste']:.0%} | {r['row_step_waste']:.0%} | {r['peak_kv_bytes'] / 2**20:.0f} | {r['outputs_match_baseline']} |")
    return "\n".join(out) + "\n"


def step_table() -> str:
    d = json.loads((R / "phase3_stepmodel.json").read_text())
    out = [f"**Step time vs batch size ({d['threads']} threads, context {d['context']}, sizes interleaved over 7 rounds)** — source `phase3_stepmodel.json`\n",
           "| batch | decode step ms (median, IQR) | decode ms per token | decode tok/s | padded prefill ms (median, IQR) | prefill ms per token |",
           "|---|---|---|---|---|---|"]
    for r in d["rows"]:
        out.append(f"| {r['batch']} | {r['decode_step_ms']:.1f} ({r['decode_step_iqr_ms']:.1f}) | {r['decode_ms_per_token']:.1f} | "
                   f"{r['decode_tok_s']:.1f} | {r['prefill_ms']:.0f} ({r['prefill_iqr_ms']:.0f}) | {r['prefill_ms_per_token']:.2f} |")
    return "\n".join(out) + "\n"


def profile_table() -> str:
    out = ["**Decode profile by batch size (2 threads, 20 steps, unpacked weights)** — source `phase3_profile_decode.json`\n",
           "| batch | op time ms/step | output head ms/step | c_fc (x12) ms/step | c_attn (x12) ms/step |", "|---|---|---|---|---|"]
    for r in json.loads((R / "phase3_profile_decode.json").read_text()):
        pick = lambda pre: next((e["self_cpu_ms_per_step"] for e in r["top10"] if pre in e["shapes"]), float("nan"))
        out.append(f"| {r['batch']} | {r['ms_per_step']:.1f} | {pick('50257'):.1f} | {pick('[3072], ['):.1f} | {pick('[2304]'):.1f} |")
    return "\n".join(out) + "\n"


def matmul_table() -> str:
    rows = json.loads((R / "phase3_matmul_paths.json").read_text())
    vs = list(dict.fromkeys(r["variant"] for r in rows))
    out = ["**Matmul paths vs rows M (2 threads, 8 interleaved rounds)** — source `phase3_matmul_paths.json` (times in microseconds)\n",
           "| shape | M | " + " | ".join(vs) + " |", "|---|---|" + "---|" * len(vs)]
    for shape in dict.fromkeys(r["shape"] for r in rows):
        for m in sorted({r["m"] for r in rows if r["shape"] == shape}):
            cell = {r["variant"]: r["median_us"] for r in rows if r["shape"] == shape and r["m"] == m}
            out.append(f"| {shape} | {m} | " + " | ".join(f"{cell[v]:.0f}" for v in vs) + " |")
    err = {v: max(r["max_abs_err"] for r in rows if r["variant"] == v) for v in vs}
    out.append("\nMax abs error vs float64: " + ", ".join(f"{v} {e:.1e}" for v, e in err.items()))
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    parts = [step_table(), profile_table(), matmul_table(),
             lock_table("batch", "E3a: max batch size (FCFS, padded prefill, unpacked, 2 threads), all-at-once tuning workload"),
             lock_table("packed", "E3f: MKL-packed weights vs normal matmul, per batch size"),
             lock_table("packed_big", "E3f-2: batch size again, with packed weights"),
             lock_table("threads", "E3b: threads at B=32, packed"),
             lock_table("prefill", "E3c: padded vs ragged prefill, B=32, packed"),
             lock_table("policy", "E3d: batch formation policy, B=32, packed"),
             lock_table("review", "E3e: end-of-phase review: drop finished rows (5 rounds; note the A/A row)"),
             lock_table("review2", "E3e re-run with 9 rounds"),
             lock_table("review3", "E3e-3: decode masks sliced from a per-batch table (9 rounds)")]
    for w in ("allatonce", "poisson4", "poisson2", "poisson1"):
        if (R / f"phase3_main_{w}_summary.json").exists():
            parts.append(lock_table(f"main_{w}", f"Main table: Phase 2 one-at-a-time vs static B=32 (packed), workload `{w}`"))
    Path("results/phase3_tables.md").write_text("\n".join(parts))
    print("wrote results/phase3_tables.md")
