# PROGRESS.md

## Current phase
Phase 1 — GPT-2 from scratch (complete; waiting for "next")

## Phase 0 plan / done
- [x] Python 3.11 venv, CPU torch 2.16.0, requirements.txt
- [x] Hardware report: `bench/hardware_report.py` -> `results/hardware.json` (i5-1235U, 6P/12T, 7.6 GB RAM, no GPU)
- [x] Golden outputs: `bench/golden.py` -> `tests/golden_gpt2.json` (HF gpt2, greedy, 5 prompts, 40 new tokens)
- [x] Private GitHub repo pushed (done after the user created the repo)

## Phase 1 done
- [x] `tinyserve/model/gpt2.py`, `tests/test_gpt2_reference.py` (11 tests pass), experiment `bench/exp_phase1.py`
- Max logit diff vs HF 6.1e-5; greedy 5/5 identical to golden

## Results so far
| Phase | Engine version | Workload | Throughput (tok/s) | TTFT p50 | Latency p95 | KV memory | Run date / file |
|---|---|---|---|---|---|---|---|
| | | | | | | | |

## Gaps and shortcuts
- Phase 1: thread-count experiment inconclusive (noisy laptop); bf16 greedy check skipped (35x slower).
- Phase 1: RESEARCH.md GPT-2 paper not re-read this session.
- Phase 1: the first, killed experiment run was not saved.
- Golden outputs were produced with transformers 5.27.1 / torch 2.16.0+cpu, 4 threads. Greedy argmax is thread-count independent in principle, but ties could differ across torch versions.

## Open questions
- GPU in WSL: none (`torch.cuda.is_available()` is False). CPU-only for the whole project.

## Session log
| Date | Phase | What we did |
|---|---|---|
| 2026-12-22 | 1 | Wrote GPT-2 from scratch, matched HF logits and golden output, ran threads/dtype experiment |
| 2026-12-22 | 0 | Added commit-budget/autonomy/experiment rules to the project brief; venv, hardware report, golden outputs |
