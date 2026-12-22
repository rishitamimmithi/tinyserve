# PROGRESS.md

## Current phase
Phase 3 — Static batching (complete; waiting for "next")

## Phase 0 plan / done
- [x] Python 3.11 venv, CPU torch 2.16.0, requirements.txt
- [x] Hardware report: `bench/hardware_report.py` -> `results/hardware.json` (i5-1235U, 6P/12T, 7.6 GB RAM, no GPU)
- [x] Golden outputs: `bench/golden.py` -> `tests/golden_gpt2.json` (HF gpt2, greedy, 5 prompts, 40 new tokens)
- [x] Private GitHub repo pushed (done after the user created the repo)

## Phase 3 plan (done)
- What: run several requests as one batch. Left padding (all rows end in the same column, so one shared cache write
  index and the next token always comes from the last column), per-row position ids, a padding-aware causal mask,
  and a static batch scheduler (a batch is formed from the waiting queue, runs until its longest request is done,
  no one joins mid-way). Then benchmark against the Phase 2 one-at-a-time engine on the same saved workloads.
- Files: `tinyserve/model/gpt2.py` (pad-aware forward), `tinyserve/cache/contiguous.py` (row view for ragged
  prefill), `tinyserve/engine/batch.py` (`generate_batch`), `bench/sim.py` (scheduler simulations as generators),
  `bench/lockstep.py` (interleaved harness for batch engines), `bench/exp_phase3.py`, tests.
- Tests: a batch of the 5 golden prompts (different lengths) == golden; random mixed-length batches == one-at-a-time
  outputs; padded vs ragged prefill identical; no NaN from fully padded query rows; position ids; scheduler and harness
  logic with fake engines.
- Delivery semantics measured both ways from the same runs: "stream" (each row's tokens leave as they are made) and
  "batch-return" (results leave when the whole batch ends; how Orca describes request-level batching). Stream is
  primary because it is the generous baseline for Phase 4.

### Phase 3 performance plan (section 15A, before coding)
**Where will the time go?** (numbers from Phase 2: decode ~28-34 ms/token at batch 1, ~17 GB/s; prefill ~2.8 ms per
prompt token at 2 threads, i.e. ~90 GFLOP/s, `phase2_profile_after.json`)
- Decode step for a batch of B: weights are still read once (~494 MB, ~29 ms) but compute grows with B
  (~0.25 GFLOP/token, ~2.8 ms/token at 90 GFLOP/s) and KV reads grow with B x context (72 KB/token/row).
  Model: step ~ 29 ms + B x 2.8 ms (+ KV). Predicted tokens/s: B=1 ~31, B=4 ~89, B=8 ~130, B=16 ~170. Compute equals
  memory time around B ~ 10: beyond that decode becomes compute bound, so the thread count matters again (re-test).
- Prefill of a padded batch costs B x P_max token-rows. Prompts are 8-64 tokens, so ~40% of padded prefill rows are
  padding. For B=8: ~480 rows x 2.8 ms ~ 1.35 s padded vs ~0.81 s unpadded, about as long as the whole decode
  (32 steps x ~51 ms ~ 1.6 s). **Prefill padding is likely the biggest waste in static batching here.**
- Decode waste: a static batch runs max(max_new) steps; rows that finished keep computing. With outputs 16-32 tokens,
  ~25% of row-steps are wasted, but in the memory-bound regime an extra row costs only ~2.8 ms of a ~51 ms step.
- Python overhead per step is shared by all B rows (good). Mask building is once per forward pass, not per layer.
- KV memory: a batch reserves B x (P_max + N_max) slots; used slots are sum(p_i + n_i). Expected waste ~35-45%.
  (This is the contiguous-cache baseline that Phase 5's paged cache must beat.)

**Candidates (expected gain / risk / effort), in order**
| # | Idea | Expected gain | Correctness risk | Effort |
|---|---|---|---|---|
| 1 | Batch size limit B (1-32) | the main lever: 3-5x throughput | float differences between batch sizes could flip a near-tie argmax: must test | small |
| 2 | Ragged prefill: prefill each prompt alone, unpadded, straight into its row of the batch cache; decode batched | ~15-20% at B=8 (removes padded prefill rows) | low (same maths, no padding) | medium |
| 3 | Length-aware batch formation (group requests with similar output/prompt length) | 5-15% (less padding, fewer wasted decode rows) | none; fairness risk for long requests (p99) | small |
| 4 | Thread count at large B (compute bound now) | 0-30% | none | tiny |
| 5 | End-of-phase ideas: reuse the decode mask (slice a precomputed one), drop finished rows from the batch | 1-10% | low | small |
Try 1 first (it decides B for everything else), then 4, then 2 and 3, then 5.

### Phase 3 hot-path review (section 15C)
Profile: `phase3_profile_decode.json` (decode, 2 threads, batch 1/2/8) + `phase3_matmul_paths.json`.
| Function | Python loop -> tensor op? | Per-step allocation? | Copies / syncs | Fuse or skip? | Scaling with batch / length |
|---|---|---|---|---|---|
| `Linear.forward` / output head | no | output only | none | **the hot spot**: GEMM re-packs the weight every call at >= 2 rows; fixed with MKL-packed weights (E3f) | flat from 2 to 8 rows, then grows (compute bound by ~16-32 rows) |
| `padded_causal_mask` | no | (batch, 1, t, total) bool once per forward pass (not per layer) | none | could slice a precomputed table; ~5 tiny ops per step, not worth an experiment next to 100+ ms steps | O(batch x t x total) |
| `GPT2.forward` with `pad` | no | (batch, t) position ids per step | none | unpadded batches pass `pad=None` and keep the Phase 2 fast path | O(batch) |
| `_generate_batch` decode loop | per-row Python loop to append tokens (batch x steps iterations, ~1000 per batch) | `nxt.view` (no copy) | one `.tolist()` per step for the whole batch | finished rows keep computing: compaction tried (E3e) | row-step waste grows with the spread of output lengths |
| `RowView.update` (ragged prefill) | per-request prefill loop | none | slice writes | ragged prefill tried (E3c): slower, loses batching | O(batch) separate calls |
| `ContiguousKVCache.keep_rows` | no | one index_select copy of the whole buffer | 1 copy per shrink (<= log2(B) per batch) | only when the rows still running fit a smaller packed size | O(batch x length) |
| `bench.sim.choose` / `static_server` | queue scans (n=48) | none | none | not on the model's hot path | O(queue) per batch |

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
| 3 | Phase 2 engine (one at a time) | p3_main_n48_seed12_allatonce | 25.7 | 22.60 s | 42.27 s | 6 MB peak | 2026-12-22 `phase3_main_allatonce_summary.json` |
| 3 | static batching B=32, packed weights | p3_main_n48_seed12_allatonce | 88.7 | 4.41 s | 12.62 s | 214 MB peak, 35% slots unused | 2026-12-22 `phase3_main_allatonce_summary.json` |
| 3 | Phase 2 engine | p3_main_n48_seed12_poisson4 | 25.6 | 16.70 s | 31.26 s | 6 MB | 2026-12-22 `phase3_main_poisson4_summary.json` |
| 3 | static B=32, packed | p3_main_n48_seed12_poisson4 | 64.9 | 4.10 s | 8.05 s | 106 MB, 34% unused | 2026-12-22 `phase3_main_poisson4_summary.json` |
| 3 | Phase 2 engine | p3_main_n48_seed12_poisson2 | 31.0 | 7.64 s | 12.64 s | 6 MB | 2026-12-22 `phase3_main_poisson2_summary.json` |
| 3 | static B=32, packed | p3_main_n48_seed12_poisson2 | 45.3 | 0.94 s | 3.71 s | 39 MB, 19% unused | 2026-12-22 `phase3_main_poisson2_summary.json` |
| 3 | Phase 2 engine | p3_main_n48_seed12_poisson1 | 23.9 | 0.69 s | 3.77 s | 6 MB | 2026-12-22 `phase3_main_poisson1_summary.json` |
| 3 | static B=32, packed | p3_main_n48_seed12_poisson1 | 23.9 (arrival-capped) | 0.41 s | 2.66 s | 24 MB, 10% unused | 2026-12-22 `phase3_main_poisson1_summary.json` |
| 2 | contiguous KV cache | main_n8_poisson0.5_seed2 | 17.41 (capped by arrival rate) | 0.46 s | 2.64 s | see jsonl | 2026-12-22 `phase2_main_poisson0.5_summary.json` |

## Gaps and shortcuts
- Phase 3: packed weights use internal PyTorch ops (`torch.ops.mkl._mkl_linear`); Intel's docs on whether a packed copy may be used with a different row count could not be fetched (redirect to a 404), so each copy is only used for its own row count.
- Phase 3: packed copies cost +0.51-0.62 GB RAM each; 5 row counts ~2.5-3 GB on a 7.6 GB laptop. Batches whose size is not a power of two up to 32 use the slower normal path.
- Phase 3: thread count at B=32 not resolvable (2 kept); compaction (drop finished rows) not resolvable (off).
- Phase 3: experiments for B, threads, prefill, policy and compaction were each run on top of earlier choices (forward selection), not as a full grid.
- Phase 3: rounds at B=32 contain only 2 batches, so lockstep interleaving is coarse; one review run's A/A copy passed the keep rule (re-run with 9 rounds).
- Phase 3: the first E3e run recorded the wrong peak KV for compaction (measured after shrinking); fixed in code, re-run in E3e-2.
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
| 2026-12-22 | 3 | Padding-aware batched forward, static batch scheduler, lockstep harness, found and fixed the >=2-row matmul penalty with MKL-packed weights, 9 experiments; static B=32 3.36x vs Phase 2 all-at-once |
| 2026-12-22 | 2 | KV cache, workload/runner/metrics, interleaved A/B harness, profiling, 10 experiments, independent review + fixes; KV cache 3.5-3.6x per request |
| 2026-12-22 | 1 | Wrote GPT-2 from scratch, matched HF logits and golden output, ran threads/dtype experiment |
| 2026-12-22 | 0 | Added commit-budget/autonomy/experiment rules to the project brief; venv, hardware report, golden outputs |
