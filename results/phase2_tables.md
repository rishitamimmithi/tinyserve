**Machine micro-benchmarks, two runs ~2 min apart** — sources `microbench.json`, `microbench_repeat.json`

| threads | read GB/s (run 1 / run 2) | GEMM 1024^3 GFLOP/s (1 / 2) | GEMV 768x3072 us (1 / 2) |
|---|---|---|---|
| 1 | 19.23 / 13.56 | 117.22 / 21.45 | 160.71 / 721.59 |
| 2 | 30.87 / 12.48 | 71.13 / 30.1 | 402.21 / 1130.16 |
| 4 | 18.66 / 15.7 | 32.94 / 36.09 | 2276.02 / 826.3 |
| 6 | 13.17 / 13.26 | 82.77 / 67.28 | 464.5 / 474.47 |
| 8 | 19.05 / 17.68 | 56.6 / 105.87 | 412.55 / 424.4 |
| 12 | 15.25 / 21.75 | 54.3 / 72.55 | 4396.11 / 8613.85 |

**Profile `before`** (6 threads) — source `phase2_profile_before.json` / `.txt`. Prefill 2.11 s, decode 25.53 s (unprofiled pass); profiled wall 20.48 s, sum of op self-time 9.54 s.

| op | self CPU s | share of op time | calls |
|---|---|---|---|
| `aten::addmm` | 4.494 | 47.1% | 9984 |
| `aten::mm` | 1.389 | 14.5% | 208 |
| `aten::bmm` | 0.295 | 3.1% | 4992 |
| `aten::add` | 0.235 | 2.5% | 20592 |
| `aten::var` | 0.210 | 2.2% | 5200 |
| `aten::mul` | 0.203 | 2.1% | 15184 |
| `aten::copy_` | 0.198 | 2.1% | 45456 |
| `aten::view` | 0.185 | 1.9% | 35584 |
| `aten::tanh` | 0.179 | 1.9% | 2496 |
| `aten::div_` | 0.139 | 1.5% | 10208 |

**First sweep (sequential blocks, before the performance plan)** — source `results/run_2026-12-22/phase2_tune.jsonl`

| attention | threads | throughput tok/s (median, IQR) | TTFT p50 s | latency p95 s |
|---|---|---|---|---|
| manual | 1 | 25.63 (11.84) | 3.59 | 7.80 |
| manual | 2 | 29.43 (17.04) | 3.32 | 6.77 |
| manual | 4 | 15.70 (4.96) | 6.37 | 12.65 |
| manual | 6 | 28.20 (0.16) | 3.26 | 7.02 |
| manual | 8 | 26.03 (0.71) | 3.56 | 7.61 |
| sdpa | 1 | 29.29 (3.54) | 3.28 | 6.75 |
| sdpa | 2 | 32.55 (0.92) | 2.89 | 6.08 |
| sdpa | 4 | 28.35 (0.90) | 3.29 | 6.99 |
| sdpa | 6 | 24.84 (2.70) | 3.55 | 7.99 |
| sdpa | 8 | 24.50 (4.40) | 3.86 | 8.10 |

**E2a, first harness (whole passes interleaved, 6 threads)** — source `results/run_2026-12-22/phase2_opts_pass_interleaved_summary.json` (per-run data: `phase2_opts_pass_interleaved.jsonl`)

| candidate | rounds | throughput tok/s (median, IQR) | TPOT p50 ms | per-round speed-up median (IQR) | q1 | faster rounds |
|---|---|---|---|---|---|---|
| baseline | 7 | 16.06 (4.95) | 51.2 | 1.000 (0.000) | 1.000 | 0/7 |
| baseline (A/A copy) | 7 | 15.27 (7.88) | 59.0 | 0.964 (0.211) | 0.815 | 2/7 |
| +skip_decode_mask | 7 | 20.29 (7.12) | 47.2 | 1.030 (0.598) | 0.753 | 4/7 |
| +fused_ops | 7 | 18.01 (2.60) | 43.0 | 1.077 (0.127) | 1.021 | 5/7 |
| +sdpa | 7 | 18.70 (9.81) | 50.2 | 0.937 (0.256) | 0.826 | 2/7 |
| +inference_mode | 7 | 18.09 (6.72) | 44.3 | 1.027 (0.212) | 0.962 | 4/7 |
| all four | 7 | 21.66 (12.37) | 41.2 | 1.219 (0.325) | 1.003 | 5/7 |

**E2a, second harness (per-request interleaving, fixed rotating order: shows a +2.3% A/A order bias)** — source `results/run_2026-12-22/phase2_opts_rotation_summary.json` (per-run data: `phase2_opts_rotation.jsonl`)

| candidate | rounds | throughput tok/s (median, IQR) | TPOT p50 ms | TTFT p50 s | per-request speed-up median (IQR) | q1 | faster on | outputs = baseline |
|---|---|---|---|---|---|---|---|---|
| baseline | 7 | 27.39 (2.67) | 33.9 | 3.40 | 1.000 (0.000) | 1.000 | 0% of 56 | True |
| baseline (A/A copy) | 7 | 27.41 (2.58) | 33.7 | 3.31 | 1.023 (0.131) | 0.973 | 62% of 56 | True |
| +skip_decode_mask | 7 | 27.22 (2.32) | 32.4 | 3.24 | 1.051 (0.170) | 0.980 | 71% of 56 | True |
| +fused_ops | 7 | 29.91 (1.49) | 30.7 | 3.04 | 1.158 (0.151) | 1.068 | 89% of 56 | True |
| +sdpa | 7 | 28.11 (1.54) | 32.8 | 3.28 | 1.040 (0.131) | 0.981 | 70% of 56 | True |
| +inference_mode | 7 | 27.34 (2.49) | 32.4 | 3.33 | 1.049 (0.129) | 0.980 | 73% of 56 | True |
| all four | 7 | 33.51 (1.86) | 27.9 | 2.75 | 1.251 (0.197) | 1.154 | 95% of 56 | True |

**E2a (final, re-run after review): each option alone vs reference path (per-request, random order, 6 threads)** — source `results/run_2026-12-22/phase2_opts_summary.json` (per-run data: `phase2_opts.jsonl`)

| candidate | rounds | throughput tok/s (median, IQR) | TPOT p50 ms | TTFT p50 s | per-request speed-up median (IQR) | q1 | faster on | outputs = baseline |
|---|---|---|---|---|---|---|---|---|
| baseline | 7 | 24.35 (1.13) | 38.4 | 3.91 | 1.000 (0.000) | 1.000 | 0% of 56 | True |
| baseline (A/A copy) | 7 | 23.09 (0.91) | 40.3 | 4.10 | 0.978 (0.101) | 0.928 | 41% of 56 | True |
| +skip_decode_mask | 7 | 23.50 (1.56) | 37.9 | 4.03 | 1.033 (0.150) | 0.943 | 57% of 56 | True |
| +fused_ops | 7 | 26.72 (1.13) | 34.1 | 3.56 | 1.122 (0.159) | 1.062 | 88% of 56 | True |
| +sdpa | 7 | 24.48 (1.52) | 38.6 | 3.88 | 1.037 (0.121) | 0.976 | 66% of 56 | True |
| +inference_mode | 7 | 25.07 (1.69) | 36.7 | 3.89 | 1.060 (0.121) | 0.989 | 70% of 56 | True |
| all four | 7 | 30.31 (1.63) | 30.8 | 3.08 | 1.283 (0.214) | 1.190 | 96% of 56 | True |

**E2a-2: marginal gain on top of fused_ops (random order, 6 threads)** — source `results/run_2026-12-22/phase2_opts2_summary.json` (per-run data: `phase2_opts2.jsonl`)

| candidate | rounds | throughput tok/s (median, IQR) | TPOT p50 ms | TTFT p50 s | per-request speed-up median (IQR) | q1 | faster on | outputs = baseline |
|---|---|---|---|---|---|---|---|---|
| fused | 7 | 23.97 (4.06) | 37.1 | 3.78 | 1.000 (0.000) | 1.000 | 0% of 56 | True |
| fused (A/A copy) | 7 | 23.14 (4.74) | 38.8 | 4.04 | 0.987 (0.134) | 0.921 | 45% of 56 | True |
| fused+skip_mask | 7 | 25.05 (2.71) | 36.5 | 3.79 | 1.023 (0.138) | 0.957 | 59% of 56 | True |
| fused+sdpa | 7 | 25.07 (3.41) | 35.8 | 3.59 | 1.041 (0.149) | 0.954 | 61% of 56 | True |
| fused+inference_mode | 7 | 26.03 (5.22) | 36.7 | 3.48 | 1.045 (0.164) | 0.987 | 68% of 56 | True |
| fused+all three | 7 | 25.98 (2.87) | 33.6 | 3.60 | 1.089 (0.154) | 1.039 | 82% of 56 | True |

**E2b, first run (no A/A control)** — source `results/run_2026-12-22/phase2_threads_noAA_summary.json` (per-run data: `phase2_threads_noAA.jsonl`)

| candidate | rounds | throughput tok/s (median, IQR) | TPOT p50 ms | TTFT p50 s | per-request speed-up median (IQR) | q1 | faster on | outputs = baseline |
|---|---|---|---|---|---|---|---|---|
| threads=6 | 7 | 31.65 (1.75) | 29.8 | 2.99 | 1.000 (0.000) | 1.000 | 0% of 56 | True |
| threads=1 | 7 | 32.22 (2.81) | 27.5 | 3.01 | 1.016 (0.137) | 0.955 | 57% of 56 | True |
| threads=2 | 7 | 36.36 (4.41) | 24.7 | 2.58 | 1.161 (0.262) | 1.020 | 80% of 56 | True |
| threads=4 | 7 | 31.80 (2.35) | 29.1 | 2.91 | 0.998 (0.137) | 0.939 | 50% of 56 | True |
| threads=8 | 7 | 29.94 (3.70) | 30.4 | 3.17 | 0.948 (0.163) | 0.858 | 32% of 56 | True |

**E2b (final, re-run with A/A control after review): thread count with the chosen options** — source `results/run_2026-12-22/phase2_threads_summary.json` (per-run data: `phase2_threads.jsonl`)

| candidate | rounds | throughput tok/s (median, IQR) | TPOT p50 ms | TTFT p50 s | per-request speed-up median (IQR) | q1 | faster on | outputs = baseline |
|---|---|---|---|---|---|---|---|---|
| threads=6 | 7 | 33.26 (1.92) | 27.8 | 2.84 | 1.000 (0.000) | 1.000 | 0% of 56 | True |
| threads=1 | 7 | 28.91 (1.08) | 30.2 | 3.31 | 0.874 (0.151) | 0.792 | 18% of 56 | True |
| threads=2 | 7 | 33.96 (0.81) | 26.6 | 2.82 | 1.010 (0.182) | 0.936 | 52% of 56 | True |
| threads=4 | 7 | 33.23 (3.05) | 27.5 | 2.87 | 0.993 (0.144) | 0.930 | 46% of 56 | True |
| threads=8 | 7 | 30.97 (11.84) | 30.3 | 3.06 | 0.931 (0.228) | 0.818 | 34% of 56 | True |
| threads=6 (A/A copy) | 7 | 32.88 (0.60) | 29.1 | 2.79 | 0.988 (0.161) | 0.921 | 48% of 56 | True |

**E2c: separate prefill thread count (decode 2 threads)** — source `results/run_2026-12-22/phase2_split_summary.json` (per-run data: `phase2_split.jsonl`)

| candidate | rounds | throughput tok/s (median, IQR) | TPOT p50 ms | TTFT p50 s | per-request speed-up median (IQR) | q1 | faster on | outputs = baseline |
|---|---|---|---|---|---|---|---|---|
| all 2 | 7 | 33.18 (3.09) | 27.5 | 2.77 | 1.000 (0.000) | 1.000 | 0% of 56 | True |
| prefill 1 / decode 2 | 7 | 31.27 (2.39) | 28.4 | 3.01 | 0.956 (0.159) | 0.883 | 36% of 56 | True |
| prefill 4 / decode 2 | 7 | 33.43 (3.30) | 26.3 | 2.94 | 1.008 (0.199) | 0.923 | 52% of 56 | True |
| prefill 6 / decode 2 | 7 | 31.73 (2.30) | 28.8 | 3.02 | 0.980 (0.210) | 0.892 | 46% of 56 | True |
| prefill 8 / decode 2 | 7 | 32.85 (3.11) | 26.9 | 2.92 | 1.008 (0.204) | 0.888 | 54% of 56 | True |

**E2d: prefill chunk size (2 threads)** — source `results/run_2026-12-22/phase2_chunk_summary.json` (per-run data: `phase2_chunk.jsonl`)

| candidate | rounds | throughput tok/s (median, IQR) | TPOT p50 ms | TTFT p50 s | per-request speed-up median (IQR) | q1 | faster on | outputs = baseline |
|---|---|---|---|---|---|---|---|---|
| whole prompt | 7 | 30.20 (2.47) | 30.2 | 3.18 | 1.000 (0.000) | 1.000 | 0% of 56 | True |
| chunk 8 | 7 | 26.22 (2.68) | 28.2 | 3.68 | 0.885 (0.193) | 0.778 | 20% of 56 | True |
| chunk 16 | 7 | 27.90 (2.07) | 28.7 | 3.36 | 0.907 (0.283) | 0.819 | 36% of 56 | True |
| chunk 32 | 7 | 28.50 (3.05) | 29.8 | 3.40 | 0.980 (0.207) | 0.864 | 46% of 56 | True |

**E2f: end-of-phase review ideas (2 threads)** — source `results/run_2026-12-22/phase2_review_summary.json` (per-run data: `phase2_review.jsonl`)

| candidate | rounds | throughput tok/s (median, IQR) | TPOT p50 ms | TTFT p50 s | per-request speed-up median (IQR) | q1 | faster on | outputs = baseline |
|---|---|---|---|---|---|---|---|---|
| chosen | 7 | 25.56 (2.53) | 34.1 | 3.64 | 1.000 (0.000) | 1.000 | 0% of 56 | True |
| chosen (A/A copy) | 7 | 26.02 (2.77) | 34.7 | 3.93 | 0.970 (0.300) | 0.881 | 48% of 56 | True |
| +empty_kv | 7 | 23.80 (3.68) | 35.0 | 3.47 | 0.936 (0.415) | 0.813 | 46% of 56 | True |
| +reuse_step_tensors | 7 | 24.95 (5.10) | 31.5 | 3.50 | 1.000 (0.319) | 0.891 | 50% of 56 | True |
| +both | 7 | 26.22 (3.05) | 32.8 | 3.77 | 0.982 (0.328) | 0.873 | 46% of 56 | True |

**E2e: int8 everything (approximate, outputs differ)** — source `results/run_2026-12-22/phase2_int8_all_summary.json` (per-run data: `phase2_int8_all.jsonl`)

| candidate | rounds | throughput tok/s (median, IQR) | TPOT p50 ms | TTFT p50 s | per-request speed-up median (IQR) | q1 | faster on | outputs = baseline |
|---|---|---|---|---|---|---|---|---|
| fp32 | 7 | 26.17 (4.91) | 35.5 | 3.31 | 1.000 (0.000) | 1.000 | 0% of 56 | True |
| int8 dynamic | 7 | 59.42 (16.34) | 14.5 | 1.84 | 2.209 (0.885) | 1.766 | 98% of 56 | False |

**E2e-2: selective int8 (approximate, outputs differ)** — source `results/run_2026-12-22/phase2_int8_selective_summary.json` (per-run data: `phase2_int8_selective.jsonl`)

| candidate | rounds | throughput tok/s (median, IQR) | TPOT p50 ms | TTFT p50 s | per-request speed-up median (IQR) | q1 | faster on | outputs = baseline |
|---|---|---|---|---|---|---|---|---|
| fp32 | 7 | 27.52 (7.35) | 31.6 | 3.66 | 1.000 (0.000) | 1.000 | 0% of 56 | True |
| int8 linears, fp32 head | 7 | 38.04 (11.78) | 20.3 | 2.39 | 1.604 (0.459) | 1.416 | 93% of 56 | False |
| int8 3 linears (no mlp.c_proj) | 7 | 31.80 (5.88) | 23.7 | 3.14 | 1.274 (0.447) | 1.088 | 77% of 56 | False |

**int8 accuracy** — sources `phase2_int8_all_accuracy.json`, `phase2_int8_selective_accuracy.json`, `phase2_int8_per_layer.json`

| variant | greedy identical (of 5) | teacher-forced top-1 agreement with fp32 | max abs logit diff |
|---|---|---|---|
| int8 all Linear + head | 0 | 3.4% | 387.9 |
| int8 linears, fp32 head | 0 | 73.1% | 376.3 |
| int8 3 linears (no mlp.c_proj) | 0 | 86.0% | 387.1 |

| only this layer type in int8 | top-1 agreement |
|---|---|
| c_attn | 93.6% |
| attn.c_proj | 97.0% |
| c_fc | 90.7% |
| mlp.c_proj | 78.5% |
| head | 0.4% |

**Step time vs context length (2 threads, lengths interleaved over 7 rounds)** — source `phase2_scaling.json`

| context tokens | cached decode step ms (median, IQR, n) | no-cache step ms (median, IQR, n) | ratio |
|---|---|---|---|
| 16 | 25.4 (6.5, 35) | 58.4 (17.9, 7) | 2.3x |
| 128 | 27.2 (7.9, 35) | 273.6 (79.2, 7) | 10.0x |
| 512 | 33.2 (12.5, 35) | 1025.1 (102.3, 7) | 30.9x |
| 1000 | 33.7 (9.8, 35) | 2113.6 (113.2, 7) | 62.8x |

**Main table (first run, no-cache only at 2 threads): no cache vs KV cache, workload `allatonce`** — source `results/run_2026-12-22/phase2_main_allatonce_v1_summary.json` (per-run data: `phase2_main_allatonce_v1.jsonl`)

| candidate | rounds | throughput tok/s (median, IQR) | TPOT p50 ms | TTFT p50 s | per-request speed-up median (IQR) | q1 | faster on | outputs = baseline |
|---|---|---|---|---|---|---|---|---|
| no cache | 7 | 8.91 (0.97) | 112.8 | 9.49 | 1.000 (0.000) | 1.000 | 0% of 56 | True |
| kv cache | 7 | 32.93 (1.89) | 28.3 | 2.70 | 3.643 (1.840) | 2.795 | 100% of 56 | True |

**Main table (first run, no-cache only at 2 threads): no cache vs KV cache, workload `poisson0.5`** — source `results/run_2026-12-22/phase2_main_poisson0.5_v1_summary.json` (per-run data: `phase2_main_poisson0.5_v1.jsonl`)

| candidate | rounds | throughput tok/s (median, IQR) | TPOT p50 ms | TTFT p50 s | per-request speed-up median (IQR) | q1 | faster on | outputs = baseline |
|---|---|---|---|---|---|---|---|---|
| no cache | 7 | 8.75 (1.37) | 109.1 | 8.15 | 1.000 (0.000) | 1.000 | 0% of 56 | True |
| kv cache | 7 | 18.27 (0.35) | 28.6 | 0.13 | 3.632 (1.095) | 3.014 | 100% of 56 | True |

**Main table (final): no cache vs KV cache, workload `allatonce`** — source `results/run_2026-12-22/phase2_main_allatonce_summary.json` (per-run data: `phase2_main_allatonce.jsonl`)

| candidate | rounds | throughput tok/s (median, IQR) | TPOT p50 ms | TTFT p50 s | per-request speed-up median (IQR) | q1 | faster on | outputs = baseline |
|---|---|---|---|---|---|---|---|---|
| no cache | 7 | 6.57 (1.57) | 128.5 | 11.54 | 1.000 (0.000) | 1.000 | 0% of 56 | True |
| no cache, 6 threads | 7 | 5.95 (2.64) | 134.3 | 12.92 | 0.964 (0.453) | 0.712 | 43% of 56 | True |
| kv cache | 7 | 23.82 (5.27) | 34.2 | 3.56 | 3.543 (2.254) | 2.282 | 96% of 56 | True |

**Main table (final): no cache vs KV cache, workload `poisson0.5`** — source `results/run_2026-12-22/phase2_main_poisson0.5_summary.json` (per-run data: `phase2_main_poisson0.5.jsonl`)

| candidate | rounds | throughput tok/s (median, IQR) | TPOT p50 ms | TTFT p50 s | per-request speed-up median (IQR) | q1 | faster on | outputs = baseline |
|---|---|---|---|---|---|---|---|---|
| no cache | 7 | 5.90 (0.92) | 153.1 | 12.98 | 1.000 (0.000) | 1.000 | 0% of 56 | True |
| no cache, 6 threads | 7 | 4.40 (0.99) | 186.5 | 23.49 | 0.855 (0.274) | 0.689 | 20% of 56 | True |
| kv cache | 7 | 17.41 (1.18) | 34.0 | 0.46 | 3.596 (1.334) | 2.907 | 100% of 56 | True |

**Profile `after`** (2 threads) — source `phase2_profile_after.json` / `.txt`. Prefill 0.81 s, decode 5.85 s (unprofiled pass); profiled wall 11.08 s, sum of op self-time 6.25 s.

| op | self CPU s | share of op time | calls |
|---|---|---|---|
| `aten::addmm` | 3.922 | 62.8% | 9984 |
| `aten::mm` | 1.445 | 23.1% | 208 |
| `aten::_scaled_dot_product_flash_attention_for_cpu` | 0.141 | 2.3% | 2496 |
| `aten::gelu` | 0.115 | 1.8% | 2496 |
| `aten::copy_` | 0.066 | 1.1% | 14976 |
| `aten::add` | 0.056 | 0.9% | 5200 |
| `aten::native_layer_norm` | 0.053 | 0.9% | 5200 |
| `aten::expand` | 0.048 | 0.8% | 10080 |
| `aten::as_strided` | 0.046 | 0.7% | 74352 |
| `aten::empty` | 0.035 | 0.6% | 24128 |
