# RESULTS_LOG.md

All numbers come from the files named in the "Source" column. Hardware: `results/hardware.json`
(i5-1235U, 6P/12T, 7.6 GB, CPU-only, torch 2.16.0+cpu).

## Experiments

### Phase 1 — threads x dtype (one forward pass, batch 1, 64 tokens, no KV cache)
Source: `results/run_2026-12-22/phase1_threads_dtype.jsonl`, script `bench/exp_phase1.py`. Run 2026-12-22.
fp32: 2 warm-up + 9 timed runs per setting; bf16: 1 warm-up + 3 timed runs (too slow for more).

| dtype | threads | median ms | IQR ms | greedy == golden (of 5) |
|---|---|---|---|---|
| fp32 | 1 | 296.9 | 34.2 | 5 |
| fp32 | 2 | **217.6** | 67.4 | 5 |
| fp32 | 4 | 351.7 | 69.2 | 5 |
| fp32 | 6 | 310.6 | 72.1 | 5 |
| fp32 | 8 | 308.2 | 79.2 | 5 |
| fp32 | 12 | 440.4 | 955.1 | 5 |
| bf16 | 6 | 10738.7 | 447.0 | not run (too slow) |

Reading: bf16 is ~35x slower than fp32 at 6 threads here (the CPU has AVX2 only, no bf16 instructions),
so it is rejected. For fp32, 2 threads has the lowest median, but its IQR overlaps 1, 4, 6 and 8 threads, and 12
threads (all logical cores) is the worst and by far the noisiest. A first run of the same sweep (7 repeats, killed
before finishing, not saved) also had 2 threads fastest. The laptop is noisy, so the thread count is only a provisional choice and is re-tested on
decode and batched workloads in Phase 2. Raw first-run numbers were not kept.

## Correctness
- Max abs logit difference vs HF gpt2, batch 2 x 100 random tokens, fp32: 6.1e-05 (ad-hoc run 2026-12-22, not saved to a file; the test threshold is 1e-4 in `tests/test_gpt2_reference.py`).
- Greedy generation matches golden outputs on 5/5 prompts (`pytest tests`, 2026-12-22).
