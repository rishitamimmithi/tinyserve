# PROGRESS.md

## Current phase
Phase 2 — KV cache + benchmark harness (complete; waiting for "next")

## Phase 0 plan / done
- [x] Python 3.11 venv, CPU torch 2.16.0, requirements.txt
- [x] Hardware report: `bench/hardware_report.py` -> `results/hardware.json` (i5-1235U, 6P/12T, 7.6 GB RAM, no GPU)
- [x] Golden outputs: `bench/golden.py` -> `tests/golden_gpt2.json` (HF gpt2, greedy, 5 prompts, 40 new tokens)
- [x] Private GitHub repo pushed (done after the user created the repo)

## Phase 2 plan (done)
- What: contiguous KV cache, cached greedy generation, workload generator (Poisson/all-at-once, saved JSON), benchmark runner with metrics, first table (no cache vs cache).
- Files: `tinyserve/cache/contiguous.py`, `tinyserve/model/gpt2.py` (cache arg, last-position head, optional SDPA), `tinyserve/engine/generate.py`, `bench/workload.py`, `bench/metrics.py`, `bench/runner.py`, `bench/exp_phase2.py`, tests.
- Tests: cached greedy == golden; cached logits == uncached logits; chunked prefill == full prefill; workload determinism; metric maths.
- Experiments: decode threads, manual vs SDPA attention; then no-cache vs cache on one saved workload, >=5 repeats.
- End of phase: independent sub-agent review (project brief section 11.4) -> AUDIT.md.

### Phase 2 performance plan (written before profiling; section 15A)
**Where will the time go? (estimates, to be checked by profiling)**
- Decode, batch 1, one token: ~0.25 GFLOP (85M non-embedding params x2 + 38.6M-param output head x2) but it must read all
  ~500 MB of fp32 weights from RAM once per token. A matrix-vector product does 2 FLOPs per 4 bytes, so decode is
  memory-bandwidth bound: expected ~10-25 ms/token if the machine streams 20-50 GB/s (bandwidth to be measured).
  Extra threads should help little in decode.
- Prefill (64 tokens): ~16 GFLOP with the head on all positions, compute bound. Measured Phase 1: ~0.3 s = ~50 GFLOP/s.
  With `last_only` the head costs 1/64 as much.
- Python overhead: ~25 layer-norm calls x ~7 ops + 12 x (attention ~20 ops, GELU ~8 ops, mask build) = a few hundred small
  ops per step, est. 2-4 ms/step (10-20% of a ~20 ms decode step).
- Allocations per step: 12 causal masks, attention scores, q/k/v views and copies from `transpose().reshape()`. KV buffer
  is preallocated once per request (zero-fill ~7 MB, negligible).
- No cache: cost per token grows with sequence length (n^2 overall) so the cache should win by roughly 5-15x on 8-64 token prompts + 16-32 new tokens.

**Candidates (expected gain / correctness risk / effort), in the order I will try them**
| # | Idea | Expected gain | Risk | Effort |
|---|---|---|---|---|
| 1 | Skip/cached causal mask (decode needs none, t=1) | 1-3% decode | none | tiny |
| 2 | `torch.inference_mode` instead of `no_grad` | 0-2% | none | tiny |
| 3 | Fused `F.layer_norm` / `F.gelu(approximate="tanh")` instead of op-by-op versions (manual versions kept as reference) | 3-8% decode | tiny float differences -> must re-check greedy | small |
| 4 | Separate thread counts for prefill (compute bound) and decode (bandwidth bound) | up to 1.5x prefill | none | small |
| 5 | SDPA vs manual attention; cache layout (strided view vs contiguous copy) | 0-10% | tiny float diff | small |
| 6 | Prefill chunk size | small, prompts are short | none | tiny |
| 7 | `torch.compile` (needs a C++ compiler; may not work) | unknown, 0-30% | float diffs | medium |
| 8 | int8 dynamic quantisation of the Linear layers | up to 2-3x decode (4x fewer bytes) | **changes outputs; will not meet greedy-equivalence** so can only be reported as an opt-in variant with measured token agreement | medium |

First: profile (section 15B), measure memory bandwidth, then 1-3 (cheap, sure), then 4-5, then 6-8 if time allows.
Note: the thread x SDPA sweep (`bench.exp_phase2 tune`) was started before section 15 was read; it is kept as the "before" baseline.

### Phase 2 hot-path review (section 15C)
Profile: `results/run_2026-12-22/phase2_profile_before.{txt,json}` (6 threads, tuning workload, cached decode).
| Function | Python loop -> tensor op? | Per-step allocation? | Copies / syncs | Fuse or skip? | Scaling |
|---|---|---|---|---|---|
| `GPT2.forward` | loop over 12 blocks (unavoidable, sequential) | `torch.arange` positions each step (tiny) | none | `last_only` already skips the head for 63/64 prefill rows | O(1) per step besides blocks |
| `Linear.forward` | no | output only | reshape/view are free | `addmm` already fuses bias | bandwidth-bound in decode: 340 MB of weights read per token (47% of op time) |
| output head `x @ wte.T` | no | logits (50257 floats) | transposed view, no copy | cannot skip: greedy needs all logits | 154 MB read per token (~15% of op time); only fewer bytes (int8) or batching helps |
| `Attention.forward` | no | causal mask built in every layer, every step (12 per token) | `transpose().reshape()` copy of a 768-float output (tiny) | skip the mask when t=1 (E2a); SDPA fuses scale+mask+softmax+2 matmuls (E2a) | scores grow O(context) per step; see scaling experiment |
| `LayerNorm.forward` (25 per step) | no | ~6 temporaries each | none | `F.layer_norm` = 1 op instead of ~8 (E2a) | O(dim) |
| `gelu_new` (12 per step) | no | ~6 temporaries | none | `F.gelu(approximate="tanh")` (E2a) | O(4*dim) |
| `ContiguousKVCache.update` | no | none (preallocated) | 2 small slice copies per layer (needed) | returned views stay strided per head, but batch/head strides collapse, so `bmm` needs no copy | O(1) write |
| `ContiguousKVCache.__init__` | no | `torch.zeros` of ~5-7 MB per request | zero-fill is never read | `torch.empty` would skip the fill (end-of-phase review) | O(max_len) once |
| `_generate_cached` loop | Python loop over tokens (unavoidable: each token depends on the last) | `torch.tensor([[nxt]])` per step | one `.item()` per token (needed for the stop/emit decision) | reuse a (1,1) buffer (end-of-phase review) | O(1) per step |

## Phase 1 done
- [x] `tinyserve/model/gpt2.py`, `tests/test_gpt2_reference.py` (11 tests pass), experiment `bench/exp_phase1.py`
- Max logit diff vs HF 6.1e-5; greedy 5/5 identical to golden

## Results so far
| Phase | Engine version | Workload | Throughput (tok/s) | TTFT p50 | Latency p95 | KV memory | Run date / file |
|---|---|---|---|---|---|---|---|
| 2 | no cache (2 threads) | main_n8_allatonce_seed2 | 6.57 | 11.55 s | 29.10 s | 0 (none) | 2026-12-22 `phase2_main_allatonce_summary.json` |
| 2 | contiguous KV cache (2 threads, fused ops + SDPA) | main_n8_allatonce_seed2 | 23.82 | 3.56 s | 7.80 s | peak per request, see `peak_kv_bytes` in the jsonl | 2026-12-22 `phase2_main_allatonce_summary.json` |
| 2 | no cache | main_n8_poisson0.5_seed2 | 5.90 | 12.98 s | 22.59 s | 0 | 2026-12-22 `phase2_main_poisson0.5_summary.json` |
| 2 | contiguous KV cache | main_n8_poisson0.5_seed2 | 17.41 (capped by arrival rate) | 0.46 s | 2.64 s | see jsonl | 2026-12-22 `phase2_main_poisson0.5_summary.json` |

## Gaps and shortcuts
- Phase 2: the first, noisy scaling run (sequential lengths) was overwritten by the interleaved re-run; only the re-run is saved.
- Phase 2: section 15 arrived mid-phase; the performance plan was written after the first thread x SDPA sweep had started (that sweep is kept as the "before" baseline, `phase2_tune.jsonl`).
- Phase 2: `torch.compile` not tried: no C++ compiler (g++) and installing one needs sudo.
- Phase 2: thread choice (2) is a tie-break between 2/4/6, not a measured win.
- Phase 2: workloads are small (8 requests): p95/p99 are close to the maximum and paired samples are not independent.
- Phase 2: SDPA, skip-decode-mask and inference_mode are kept as a bundle; none is measurable alone on this machine.
- Phase 2: empty-KV and reused-step-tensor switches left in the code, off by default (tried, no gain), for reproducibility.
- Phase 2: the machine's speed drifts 2-5x; absolute numbers from different tables are not comparable, only paired ratios within a table.
- Phase 1: thread-count experiment inconclusive (noisy laptop); bf16 greedy check skipped (35x slower).
- Phase 1: RESEARCH.md GPT-2 paper not re-read this session.
- Phase 1: the first, killed experiment run was not saved.
- Golden outputs were produced with transformers 5.27.1 / torch 2.16.0+cpu, 4 threads. Greedy argmax is thread-count independent in principle, but ties could differ across torch versions.

## Open questions
- Benchmark noise would drop if the laptop is plugged in with Windows power mode set to "Best performance" during runs (not required).
- GPU in WSL: none (`torch.cuda.is_available()` is False). CPU-only for the whole project.

## Session log
| Date | Phase | What we did |
|---|---|---|
| 2026-12-22 | 2 | KV cache, workload/runner/metrics, interleaved A/B harness, profiling, 10 experiments, independent review + fixes; KV cache 3.5-3.6x per request |
| 2026-12-22 | 1 | Wrote GPT-2 from scratch, matched HF logits and golden output, ran threads/dtype experiment |
| 2026-12-22 | 0 | Added commit-budget/autonomy/experiment rules to the project brief; venv, hardware report, golden outputs |
