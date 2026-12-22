# NOTES.md — Design decisions

| Date | Decision | Alternatives considered | Why |
|---|---|---|---|
| | GPT-2 family models | Llama/Qwen small models | Runs on CPU; distilgpt2 / gpt2 / gpt2-medium share one tokenizer (needed for speculative decoding) |
| | Our own forward pass; transformers only for weights and reference outputs | Use HF model directly | The point is to understand and control the internals (KV cache, paging, batching) |
| | Correctness tests before every benchmark | Benchmark first | A faster engine with wrong outputs is worthless |
| | Median + IQR over ≥5 runs, fixed threads, same workload | Single run | CPU timing is noisy; fair comparisons need repeats and identical conditions |
| 2026-12-22 | CPU-only; default torch threads = 6 (physical cores) until the thread experiment in Phase 2 | 12 logical threads | Hyperthreads rarely help dense matmul; to be measured, not assumed |
| 2026-12-22 | Golden outputs use 40 new tokens, 5 prompts, greedy | Longer outputs | Long enough to expose cache/batching bugs, short enough for fast tests |
| 2026-12-22 | requirements.txt lists unpinned package names; torch installed from the CPU wheel index | Pin exact versions | Versions actually used are recorded in results/hardware.json |
