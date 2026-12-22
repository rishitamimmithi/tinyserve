# PROGRESS.md

## Current phase
Phase 0 — Setup (code complete; push to GitHub blocked, see Open questions)

## Phase 0 plan / done
- [x] Python 3.11 venv, CPU torch 2.16.0, requirements.txt
- [x] Hardware report: `bench/hardware_report.py` -> `results/hardware.json` (i5-1235U, 6P/12T, 7.6 GB RAM, no GPU)
- [x] Golden outputs: `bench/golden.py` -> `tests/golden_gpt2.json` (HF gpt2, greedy, 5 prompts, 40 new tokens)
- [ ] Private GitHub repo `tinyserve` pushed (blocked: repo does not exist, no `gh` CLI / credentials here)

## Results so far
| Phase | Engine version | Workload | Throughput (tok/s) | TTFT p50 | Latency p95 | KV memory | Run date / file |
|---|---|---|---|---|---|---|---|
| | | | | | | | |

## Gaps and shortcuts
- Phase 0: GitHub push not done yet (needs the user's account; the remote `origin` points at a repo that does not exist).
- Golden outputs were produced with transformers 5.27.1 / torch 2.16.0+cpu, 4 threads. Greedy argmax is thread-count independent in principle, but ties could differ across torch versions.

## Open questions
- GPU in WSL: none (`torch.cuda.is_available()` is False). CPU-only for the whole project.

## Session log
| Date | Phase | What we did |
|---|---|---|
| 2026-12-22 | 0 | Added commit-budget/autonomy/experiment rules to the project brief; venv, hardware report, golden outputs |
