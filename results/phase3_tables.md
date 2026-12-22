**Step time vs batch size (2 threads, context 48, sizes interleaved over 7 rounds)** — source `phase3_stepmodel.json`

| batch | decode step ms (median, IQR) | decode ms per token | decode tok/s | padded prefill ms (median, IQR) | prefill ms per token |
|---|---|---|---|---|---|
| 1 | 34.2 (8.0) | 34.2 | 29.3 | 180 (54) | 3.75 |
| 2 | 60.2 (8.6) | 30.1 | 33.2 | 321 (90) | 3.34 |
| 4 | 76.9 (18.1) | 19.2 | 52.0 | 628 (172) | 3.27 |
| 8 | 100.5 (23.6) | 12.6 | 79.6 | 1208 (109) | 3.15 |
| 16 | 125.6 (23.6) | 7.8 | 127.4 | 1995 (114) | 2.60 |
| 32 | 190.1 (31.8) | 5.9 | 168.4 | 3628 (111) | 2.36 |

**Decode profile by batch size (2 threads, 20 steps, unpacked weights)** — source `phase3_profile_decode.json`

| batch | op time ms/step | output head ms/step | c_fc (x12) ms/step | c_attn (x12) ms/step |
|---|---|---|---|---|
| 1 | 43.0 | 9.2 | 7.9 | 6.2 |
| 2 | 84.0 | 21.4 | 15.6 | 13.2 |
| 8 | 87.6 | 23.6 | 17.5 | 13.3 |

**Matmul paths vs rows M (2 threads, 8 interleaved rounds)** — source `phase3_matmul_paths.json` (times in microseconds)

| shape | M | addmm (current) | F.linear (out,in layout) | oneDNN prepacked | MKL packed |
|---|---|---|---|---|---|
| c_fc 768x3072 | 1 | 422 | 310 | 560 | 338 |
| c_fc 768x3072 | 2 | 795 | 921 | 1694 | 431 |
| c_fc 768x3072 | 4 | 877 | 855 | 1845 | 496 |
| c_fc 768x3072 | 8 | 1084 | 1173 | 1903 | 779 |
| c_fc 768x3072 | 16 | 1976 | 1860 | 2468 | 1523 |
| c_fc 768x3072 | 32 | 3484 | 3033 | 4002 | 2671 |
| head 768x50257 | 1 | 7816 | 7219 | 7855 | 8622 |
| head 768x50257 | 2 | 17892 | 16824 | 21386 | 8097 |
| head 768x50257 | 4 | 23533 | 22328 | 28629 | 10720 |
| head 768x50257 | 8 | 29145 | 33659 | 41357 | 18937 |
| head 768x50257 | 16 | 34067 | 32446 | 38284 | 24681 |
| head 768x50257 | 32 | 47029 | 54894 | 55067 | 43928 |

Max abs error vs float64: addmm (current) 1.1e-06, F.linear (out,in layout) 1.1e-06, oneDNN prepacked 3.4e-06, MKL packed 1.1e-06

**E3a: max batch size (FCFS, padded prefill, unpacked, 2 threads), all-at-once tuning workload** — source `results/run_2026-12-22/phase3_batch_summary.json` (per-round data: `phase3_batch.jsonl`)

| candidate | rounds | throughput tok/s (median, IQR) | speed-up vs baseline (median, IQR) | q1 | faster rounds | TTFT p50 s | latency p50 / p95 / p99 s (stream) | latency p95 s (batch-return) | KV slot waste | wasted row-steps | peak KV MB | outputs = baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| phase2 one-at-a-time | 5 | 30.9 (4.2) | 1.000 (0.000) | 1.000 | 0/5 | 17.64 | 18.17 / 33.73 / 35.57 | 33.73 | 0% | 0% | 6 | True |
| static B=1 | 5 | 30.5 (4.8) | 0.999 (0.011) | 0.989 | 2/5 | 18.20 | 18.78 / 34.34 / 36.04 | 34.34 | 0% | 0% | 6 | True |
| static B=2 | 5 | 31.9 (3.3) | 1.033 (0.036) | 1.023 | 4/5 | 17.32 | 18.57 / 33.26 / 34.84 | 33.34 | 14% | 11% | 13 | True |
| static B=4 | 5 | 47.7 (4.8) | 1.547 (0.050) | 1.520 | 5/5 | 11.47 | 12.66 / 23.07 / 23.28 | 23.34 | 22% | 18% | 26 | True |
| static B=8 | 5 | 66.9 (10.3) | 2.174 (0.084) | 2.167 | 5/5 | 7.95 | 9.43 / 16.38 / 16.57 | 16.66 | 26% | 24% | 52 | True |
| static B=16 | 5 | 79.6 (16.6) | 2.580 (0.138) | 2.475 | 5/5 | 6.51 | 8.40 / 13.78 / 13.95 | 14.00 | 29% | 28% | 105 | True |
| static B=32 | 5 | 91.7 (9.4) | 2.805 (0.285) | 2.734 | 5/5 | 4.14 | 7.19 / 11.97 / 12.10 | 12.14 | 29% | 28% | 198 | True |

**E3f: MKL-packed weights vs normal matmul, per batch size** — source `results/run_2026-12-22/phase3_packed_summary.json` (per-round data: `phase3_packed.jsonl`)

| candidate | rounds | throughput tok/s (median, IQR) | speed-up vs baseline (median, IQR) | q1 | faster rounds | TTFT p50 s | latency p50 / p95 / p99 s (stream) | latency p95 s (batch-return) | KV slot waste | wasted row-steps | peak KV MB | outputs = baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B=8 | 5 | 48.8 (1.9) | 1.000 (0.000) | 1.000 | 0/5 | 10.67 | 12.66 / 22.41 / 22.69 | 22.84 | 26% | 24% | 52 | True |
| B=8 (A/A) | 5 | 49.0 (2.8) | 0.973 (0.047) | 0.966 | 2/5 | 10.93 | 12.97 / 22.36 / 22.62 | 22.74 | 26% | 24% | 52 | True |
| B=2 | 5 | 25.5 (0.5) | 0.526 (0.026) | 0.502 | 0/5 | 21.51 | 23.02 / 41.44 / 43.58 | 41.54 | 14% | 11% | 13 | True |
| B=2 packed | 5 | 36.6 (2.0) | 0.729 (0.042) | 0.727 | 0/5 | 14.57 | 15.44 / 28.82 / 30.33 | 28.88 | 14% | 11% | 13 | True |
| B=4 | 5 | 36.4 (2.6) | 0.748 (0.004) | 0.746 | 0/5 | 14.79 | 16.24 / 30.18 / 30.51 | 30.60 | 22% | 18% | 26 | True |
| B=4 packed | 5 | 52.8 (2.4) | 1.049 (0.006) | 1.043 | 4/5 | 10.78 | 11.66 / 20.85 / 21.04 | 21.09 | 22% | 18% | 26 | True |
| B=8 packed | 5 | 62.9 (0.4) | 1.293 (0.090) | 1.243 | 5/5 | 8.86 | 10.19 / 17.39 / 17.61 | 17.71 | 26% | 24% | 52 | True |
| B=16 | 5 | 61.6 (0.9) | 1.255 (0.025) | 1.233 | 5/5 | 8.27 | 10.68 / 17.81 / 18.03 | 18.09 | 29% | 28% | 105 | True |
| B=16 packed | 5 | 69.9 (1.7) | 1.443 (0.023) | 1.421 | 5/5 | 7.41 | 9.69 / 15.71 / 15.88 | 15.93 | 29% | 28% | 105 | True |

**E3f-2: batch size again, with packed weights** — source `results/run_2026-12-22/phase3_packed_big_summary.json` (per-round data: `phase3_packed_big.jsonl`)

| candidate | rounds | throughput tok/s (median, IQR) | speed-up vs baseline (median, IQR) | q1 | faster rounds | TTFT p50 s | latency p50 / p95 / p99 s (stream) | latency p95 s (batch-return) | KV slot waste | wasted row-steps | peak KV MB | outputs = baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B=16 packed | 5 | 62.8 (2.2) | 1.000 (0.000) | 1.000 | 0/5 | 8.54 | 10.74 / 17.48 / 17.69 | 17.73 | 29% | 28% | 105 | True |
| B=16 packed (A/A) | 5 | 62.1 (2.1) | 1.006 (0.095) | 0.962 | 3/5 | 8.32 | 10.58 / 17.64 / 17.87 | 17.93 | 29% | 28% | 105 | True |
| B=32 packed | 5 | 65.1 (0.3) | 1.064 (0.042) | 1.036 | 5/5 | 5.08 | 10.08 / 16.88 / 17.06 | 17.12 | 29% | 28% | 198 | True |
| B=48 packed | 5 | 71.6 (2.4) | 1.137 (0.003) | 1.136 | 4/5 | 7.78 | 13.27 / 15.30 / 15.56 | 15.56 | 33% | 28% | 317 | True |
| B=32 | 5 | 59.8 (6.1) | 1.019 (0.097) | 0.956 | 3/5 | 4.57 | 9.45 / 18.33 / 18.57 | 18.63 | 29% | 28% | 198 | True |

**E3b: threads at B=32, packed** — source `results/run_2026-12-22/phase3_threads_summary.json` (per-round data: `phase3_threads.jsonl`)

| candidate | rounds | throughput tok/s (median, IQR) | speed-up vs baseline (median, IQR) | q1 | faster rounds | TTFT p50 s | latency p50 / p95 / p99 s (stream) | latency p95 s (batch-return) | KV slot waste | wasted row-steps | peak KV MB | outputs = baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B=32 threads=2 | 5 | 79.8 (11.9) | 1.000 (0.000) | 1.000 | 0/5 | 4.02 | 7.75 / 13.83 / 13.94 | 13.96 | 29% | 28% | 198 | True |
| B=32 threads=2 (A/A) | 5 | 83.2 (11.7) | 1.034 (0.058) | 0.986 | 3/5 | 4.17 | 7.81 / 13.18 / 13.34 | 13.38 | 29% | 28% | 198 | True |
| B=32 threads=1 | 5 | 65.1 (2.8) | 0.816 (0.075) | 0.743 | 1/5 | 5.35 | 9.71 / 16.86 / 17.07 | 17.11 | 29% | 28% | 198 | True |
| B=32 threads=4 | 5 | 83.1 (25.8) | 0.907 (0.239) | 0.881 | 2/5 | 3.50 | 6.93 / 13.07 / 13.34 | 13.41 | 29% | 28% | 198 | True |
| B=32 threads=6 | 5 | 88.4 (23.6) | 1.108 (0.222) | 0.957 | 3/5 | 3.65 | 6.44 / 12.37 / 12.55 | 12.61 | 29% | 28% | 198 | True |
| B=32 threads=8 | 5 | 74.4 (14.3) | 1.004 (0.321) | 0.719 | 3/5 | 4.48 | 8.37 / 14.82 / 14.94 | 14.97 | 29% | 28% | 198 | True |

**E3c: padded vs ragged prefill, B=32, packed** — source `results/run_2026-12-22/phase3_prefill_summary.json` (per-round data: `phase3_prefill.jsonl`)

| candidate | rounds | throughput tok/s (median, IQR) | speed-up vs baseline (median, IQR) | q1 | faster rounds | TTFT p50 s | latency p50 / p95 / p99 s (stream) | latency p95 s (batch-return) | KV slot waste | wasted row-steps | peak KV MB | outputs = baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| padded prefill | 5 | 105.6 (11.7) | 1.000 (0.000) | 1.000 | 0/5 | 3.34 | 5.97 / 10.41 / 10.52 | 10.55 | 29% | 28% | 198 | True |
| padded prefill (A/A) | 5 | 109.9 (8.9) | 0.983 (0.041) | 0.970 | 2/5 | 3.32 | 5.94 / 10.02 / 10.11 | 10.13 | 29% | 28% | 198 | True |
| ragged prefill | 5 | 103.4 (13.7) | 0.925 (0.083) | 0.912 | 0/5 | 2.51 | 6.09 / 10.61 / 10.74 | 10.77 | 29% | 28% | 198 | True |

**E3d: batch formation policy, B=32, packed** — source `results/run_2026-12-22/phase3_policy_summary.json` (per-round data: `phase3_policy.jsonl`)

| candidate | rounds | throughput tok/s (median, IQR) | speed-up vs baseline (median, IQR) | q1 | faster rounds | TTFT p50 s | latency p50 / p95 / p99 s (stream) | latency p95 s (batch-return) | KV slot waste | wasted row-steps | peak KV MB | outputs = baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fcfs | 5 | 92.7 (12.8) | 1.000 (0.000) | 1.000 | 0/5 | 3.17 | 6.05 / 11.86 / 11.99 | 12.02 | 29% | 28% | 198 | True |
| sjf | 5 | 105.9 (17.8) | 0.983 (0.280) | 0.969 | 2/5 | 3.32 | 6.02 / 10.46 / 10.52 | 10.52 | 26% | 16% | 184 | True |
| fcfs-similar | 5 | 93.4 (16.1) | 0.852 (0.179) | 0.826 | 2/5 | 4.30 | 7.66 / 11.82 / 11.92 | 11.92 | 31% | 22% | 202 | True |
| fcfs (A/A) | 5 | 82.6 (21.8) | 0.969 (0.105) | 0.891 | 1/5 | 4.11 | 7.53 / 13.24 / 13.44 | 13.49 | 29% | 28% | 198 | True |

**E3e: end-of-phase review: drop finished rows (5 rounds; note the A/A row)** — source `results/run_2026-12-22/phase3_review_summary.json` (per-round data: `phase3_review.jsonl`)

| candidate | rounds | throughput tok/s (median, IQR) | speed-up vs baseline (median, IQR) | q1 | faster rounds | TTFT p50 s | latency p50 / p95 / p99 s (stream) | latency p95 s (batch-return) | KV slot waste | wasted row-steps | peak KV MB | outputs = baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| chosen | 5 | 91.6 (48.2) | 1.000 (0.000) | 1.000 | 0/5 | 3.92 | 6.81 / 11.91 / 12.10 | 12.16 | 29% | 28% | 198 | True |
| chosen (A/A) | 5 | 100.0 (20.7) | 1.091 (0.406) | 1.034 | 4/5 | 3.29 | 6.13 / 10.98 / 11.11 | 11.14 | 29% | 28% | 198 | True |
| +compact | 5 | 73.3 (27.8) | 1.092 (0.164) | 0.959 | 3/5 | 4.16 | 7.92 / 15.14 / 15.19 | 15.20 | 29% | 9% | 13 | True |
| unpacked | 5 | 79.7 (14.9) | 0.924 (0.227) | 0.885 | 2/5 | 3.71 | 7.53 / 13.78 / 13.94 | 13.98 | 29% | 28% | 198 | True |
| unpacked +compact (halving) | 5 | 87.8 (4.9) | 0.998 (0.238) | 0.958 | 2/5 | 3.46 | 6.86 / 12.59 / 12.68 | 12.69 | 29% | 9% | 19 | True |

**E3e re-run with 9 rounds** — source `results/run_2026-12-22/phase3_review2_summary.json` (per-round data: `phase3_review2.jsonl`)

| candidate | rounds | throughput tok/s (median, IQR) | speed-up vs baseline (median, IQR) | q1 | faster rounds | TTFT p50 s | latency p50 / p95 / p99 s (stream) | latency p95 s (batch-return) | KV slot waste | wasted row-steps | peak KV MB | outputs = baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| chosen | 9 | 86.9 (9.4) | 1.000 (0.000) | 1.000 | 0/9 | 4.10 | 7.25 / 12.62 / 12.79 | 12.83 | 29% | 28% | 198 | True |
| chosen (A/A) | 9 | 87.4 (5.7) | 1.069 (0.186) | 0.906 | 5/9 | 3.47 | 6.69 / 12.51 / 12.69 | 12.74 | 29% | 28% | 198 | True |
| +compact | 9 | 95.9 (10.7) | 1.116 (0.193) | 0.986 | 6/9 | 3.74 | 7.19 / 11.52 / 11.60 | 11.62 | 29% | 9% | 198 | True |

**E3e-3: decode masks sliced from a per-batch table (9 rounds)** — source `results/run_2026-12-22/phase3_review3_summary.json` (per-round data: `phase3_review3.jsonl`)

| candidate | rounds | throughput tok/s (median, IQR) | speed-up vs baseline (median, IQR) | q1 | faster rounds | TTFT p50 s | latency p50 / p95 / p99 s (stream) | latency p95 s (batch-return) | KV slot waste | wasted row-steps | peak KV MB | outputs = baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| chosen | 9 | 101.3 (14.4) | 1.000 (0.000) | 1.000 | 0/9 | 3.56 | 6.51 / 10.85 / 10.96 | 10.99 | 29% | 28% | 198 | True |
| chosen (A/A) | 9 | 90.4 (9.1) | 0.924 (0.185) | 0.844 | 3/9 | 3.57 | 6.55 / 12.02 / 12.25 | 12.33 | 29% | 28% | 198 | True |
| +reuse decode mask | 9 | 96.4 (11.1) | 0.966 (0.179) | 0.920 | 4/9 | 3.51 | 6.38 / 11.34 / 11.51 | 11.55 | 29% | 28% | 198 | True |

**Main table: Phase 2 one-at-a-time vs static B=32 (packed), workload `allatonce`** — source `results/run_2026-12-22/phase3_main_allatonce_summary.json` (per-round data: `phase3_main_allatonce.jsonl`)

| candidate | rounds | throughput tok/s (median, IQR) | speed-up vs baseline (median, IQR) | q1 | faster rounds | TTFT p50 s | latency p50 / p95 / p99 s (stream) | latency p95 s (batch-return) | KV slot waste | wasted row-steps | peak KV MB | outputs = baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| phase2 one-at-a-time | 5 | 25.7 (0.2) | 1.000 (0.000) | 1.000 | 0/5 | 22.60 | 23.43 / 42.27 / 43.81 | 42.27 | 0% | 0% | 6 | True |
| static B=32 | 5 | 88.7 (3.8) | 3.362 (0.264) | 3.283 | 5/5 | 4.41 | 7.98 / 12.62 / 12.78 | 12.78 | 35% | 26% | 214 | True |

**Main table: Phase 2 one-at-a-time vs static B=32 (packed), workload `poisson4`** — source `results/run_2026-12-22/phase3_main_poisson4_summary.json` (per-round data: `phase3_main_poisson4.jsonl`)

| candidate | rounds | throughput tok/s (median, IQR) | speed-up vs baseline (median, IQR) | q1 | faster rounds | TTFT p50 s | latency p50 / p95 / p99 s (stream) | latency p95 s (batch-return) | KV slot waste | wasted row-steps | peak KV MB | outputs = baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| phase2 one-at-a-time | 5 | 25.6 (2.6) | 1.000 (0.000) | 1.000 | 0/5 | 16.70 | 17.69 / 31.26 / 32.58 | 31.26 | 0% | 0% | 6 | True |
| static B=32 | 5 | 64.9 (2.0) | 2.572 (0.210) | 2.433 | 5/5 | 4.10 | 6.15 / 8.05 / 9.31 | 8.77 | 34% | 25% | 106 | True |

**Main table: Phase 2 one-at-a-time vs static B=32 (packed), workload `poisson2`** — source `results/run_2026-12-22/phase3_main_poisson2_summary.json` (per-round data: `phase3_main_poisson2.jsonl`)

| candidate | rounds | throughput tok/s (median, IQR) | speed-up vs baseline (median, IQR) | q1 | faster rounds | TTFT p50 s | latency p50 / p95 / p99 s (stream) | latency p95 s (batch-return) | KV slot waste | wasted row-steps | peak KV MB | outputs = baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| phase2 one-at-a-time | 5 | 31.0 (1.4) | 1.000 (0.000) | 1.000 | 0/5 | 7.64 | 8.44 / 12.64 / 13.56 | 12.64 | 0% | 0% | 6 | True |
| static B=32 | 5 | 45.3 (0.3) | 1.462 (0.059) | 1.457 | 5/5 | 0.94 | 2.03 / 3.71 / 4.09 | 3.77 | 19% | 15% | 39 | True |

**Main table: Phase 2 one-at-a-time vs static B=32 (packed), workload `poisson1`** — source `results/run_2026-12-22/phase3_main_poisson1_summary.json` (per-round data: `phase3_main_poisson1.jsonl`)

| candidate | rounds | throughput tok/s (median, IQR) | speed-up vs baseline (median, IQR) | q1 | faster rounds | TTFT p50 s | latency p50 / p95 / p99 s (stream) | latency p95 s (batch-return) | KV slot waste | wasted row-steps | peak KV MB | outputs = baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| phase2 one-at-a-time | 5 | 23.9 (2.0) | 1.000 (0.000) | 1.000 | 0/5 | 0.69 | 1.37 / 3.77 / 4.20 | 3.77 | 0% | 0% | 6 | True |
| static B=32 | 5 | 23.9 (0.4) | 1.012 (0.019) | 1.001 | 4/5 | 0.41 | 1.16 / 2.66 / 2.88 | 2.74 | 10% | 7% | 24 | True |
