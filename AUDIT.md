# AUDIT.md

## Phase 1 audit (2026-12-22)
| Requirement (project brief) | Status | Evidence |
|---|---|---|
| GPT-2 embeddings, attention, MLP, layer norm written by us | done | `tinyserve/model/gpt2.py` (transformers used only in `load_gpt2` to read config; weights read via huggingface_hub + safetensors) |
| Logits match HF within stated tolerance | done | `tests/test_gpt2_reference.py::test_logits_match_hf`, tol 1e-4, measured 6.1e-5 |
| Greedy generation matches golden outputs exactly | done | `test_greedy_matches_golden`, 5/5, 40 tokens |
| Experiments (rule 14C): dtype, threads | partial | fp32 vs bf16 and thread sweep done; thread choice inconclusive, re-tested in Phase 2 |
| Weak tests flagged | note | Logit test uses only 5 short prompts, batch size 1; no batched/padded inputs until Phase 3. `huggingface_hub` is not in section 8's list but is a transformers dependency used only to download weights |
| RESEARCH.md entries | partial | Attention paper: abstract only. GPT-2 paper: not re-read this session |
| Push to GitHub | done | one commit for Phase 1, total on main checked before push |

## Phase 2 audit (2026-12-22)
| Requirement (project brief) | Status | Evidence |
|---|---|---|
| Contiguous KV cache | done | `tinyserve/cache/contiguous.py`; tests in `tests/test_kv_cache.py` |
| KV-cache generation matches golden outputs | done | `test_cached_greedy_matches_golden` 5/5; also every fast-path option alone / all / none |
| Workload generator: varied lengths, Poisson + all-at-once, fixed seeds, saved files | done | `bench/workload.py`, `results/workloads/*.json`, `tests/test_bench.py` |
| Benchmark runner + metrics (throughput, TTFT, TPOT, p50/p95/p99, KV memory) | done | `bench/runner.py`, `bench/metrics.py`; peak KV bytes recorded per run. Fragmentation: not meaningful yet (Phase 5) |
| First benchmark table (no cache vs cache) | done | `results/RESULTS_LOG.md` Phase 2, `phase2_main_*_summary.json` |
| >= 5 repeats, median + IQR, warm-up, fixed threads, hardware recorded | done | 7 rounds each, full warm-up pass, `results/hardware.json` |
| Section 14C experiments (threads, dtype, chunk size, ...) | done | E2a-E2f in RESULTS_LOG, losing results kept |
| Section 15A performance plan before coding | partial | written in PROGRESS.md after the first sweep had started (section 15 arrived mid-phase); the sweep is kept as the "before" baseline |
| Section 15B profile, top 10 ops recorded | done | `phase2_profile_before/after.{txt,json}`, tables in RESULTS_LOG |
| Section 15C hot-path review | done | table in PROGRESS.md |
| Section 15D each optimisation as an experiment | done | E2a, E2a-2, E2b-E2f; int8 and chunking rejected; torch.compile blocked (no g++) |
| Section 15E end-of-phase review, >= 2 more ideas tested | done | E2f: empty KV alloc, reused step tensors: neither helped |
| Independent review (section 11.4) | done | findings and fixes below |
| RESEARCH.md entries | partial | 3 papers, abstract only |

### Independent review findings (sub-agent that did not write the code) and what was done
| # | Finding | Severity | Action |
|---|---|---|---|
| 1 | int8 row in RESULTS_LOG cited the selective-variant numbers as "E2e" | nit | relabelled (E2e-2) |
| 2 | no-cache baseline ran at 2 threads, tuned for cached decode; it is compute-bound | fairness | main table re-run with an extra "no cache, 6 threads" candidate: it was not faster (0.964x / 0.855x per request), so the 2-thread baseline stands |
| 3 | E2b thread sweep had no A/A control; q1 1.020 is a thin margin | statistics | re-run with an A/A copy: **the 2-thread win did not reproduce** (1.010x, q1 0.936); 2/4/6 tie, 2 kept as tie-break and labelled marginal |
| 4 | E2a was produced by the fixed-rotation harness (+2.3% A/A bias), which the final code cannot regenerate | reproducibility | re-run with the random-order harness: same decision (fused_ops 1.122x, q1 1.062); old results kept as `phase2_opts_rotation*` |
| 5 | p95/p99 from 8 requests are ~the maximum; the 56 pairs are not independent | statistics | stated in `bench/abtest.py` and RESULTS_LOG; larger workloads planned for Phase 3+ |
| 6 | no test above ~50 tokens of context | weak test | added a 600-token teacher-forced cached-vs-uncached test (reference and all-options paths) |
| 7 | `quant.py` untested | weak test | added `tests/test_quant.py` (runs, agreement floor, original model untouched) |
| 8 | no check against the 1024-position limit | bug (edge) | `GPT2.forward` raises ValueError; tested |
| 9 | `max_new=0`, empty prompt, all-1-token requests crash | bug (edge) | input validation in the engine; None-safe TPOT in the harness; tested |
| 10 | `skip_decode_mask` assumes no padding | future risk | comment added; Phase 3 must handle it |
| 11 | `cached_positions` is bundled with `reuse_step_tensors` in E2f | nit | documented in RESULTS_LOG |
| 12 | warm-up was only 2 requests per candidate | nit | now a full untimed pass per candidate |

## Phase 3 audit (2026-12-22)
| Requirement (project brief) | Status | Evidence |
|---|---|---|
| Padding, attention masks, batch of requests together | done | `tinyserve/model/gpt2.py` (`pad`, `padded_causal_mask`), `tinyserve/engine/batch.py` |
| Batched outputs equal single-request outputs (greedy) | done | `tests/test_batch.py` (golden batch, random mixed-length batches, order invariance), `tests/test_packed.py`; every benchmark candidate checked request by request in `bench/lockstep.py` |
| Benchmark vs Phase 2 | done | `phase3_main_*_summary.json`, RESULTS_LOG Phase 3 main table (4 arrival patterns, same requests) |
| Section 14C experiments | done | E3a-E3f in RESULTS_LOG; losing results kept |
| Section 15A performance plan before coding | done | PROGRESS.md "Phase 3 performance plan" (its B=2 prediction was wrong; the profile explained why) |
| Section 15B profile, top ops recorded | done | `phase3_profile_decode.json` (before), `phase3_profile_decode_packed.json` (after) |
| Section 15C hot-path review | done | PROGRESS.md table |
| Section 15D each optimisation as an experiment | done | packing kept; ragged prefill, sjf, fcfs-similar, extra threads rejected |
| Section 15E end-of-phase review, >= 2 ideas | done | (1) compaction, tested twice (not resolvable, off); (2) decode masks sliced from a per-batch table (E3e-3, not resolvable, off) |
| RESEARCH.md | partial | Orca: abstract only; HF tutorial padding section read |
| Independent review | not required this phase (Phases 2, 5, 8) | — |
| Weak tests flagged | note | the harness and scheduler tests use fake engines; all golden-equivalence tests use real models. No test of very long batched contexts (> 600 tokens) |
