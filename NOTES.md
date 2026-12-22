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
| 2026-12-22 | Phase 1: fp32 weights and activations | bf16 | Measured: bf16 forward is ~35x slower on this AVX2-only CPU (10.7 s vs 0.31 s at 6 threads, 64 tokens). See RESULTS_LOG.md |
| 2026-12-22 | Phase 1: provisional thread count = 2 | 1, 4, 6, 8, 12 | Lowest median (218 ms) in the 64-token prefill test, but IQRs overlap with 1/4/6/8; 12 threads was worst and very noisy. Re-test in Phase 2 on decode |
| 2026-12-22 | Attention written out manually with explicit causal mask | F.scaled_dot_product_attention | Later phases change the mask, cache and layout; explicit code keeps that visible. Revisit speed in Phase 2 |
| 2026-12-22 | Test tolerance 1e-4 on max abs logit diff | looser | Measured diff is 6e-5 (fp32 summation-order noise); tight enough to catch real bugs |

