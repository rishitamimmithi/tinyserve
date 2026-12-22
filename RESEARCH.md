# RESEARCH.md

Sources per phase. "Read" means I opened the page this session; "abstract only" means I read no more than that.

## Phase 1 — GPT-2 forward pass
**Attention Is All You Need** (Vaswani et al., 2017) — https://arxiv.org/abs/1706.03762 — *abstract only (arXiv page fetched 2026-12-22)*
- Key idea: a network built from attention alone, with no recurrence or convolution, which parallelises across positions.
- Here: the scaled dot-product attention and the residual/MLP block structure in `tinyserve/model/gpt2.py`.

**Language Models are Unsupervised Multitask Learners** (GPT-2, Radford et al., 2019) — OpenAI paper, link not re-checked this session — *not re-read this session*
- Key idea: a decoder-only transformer with pre-layer-norm, learned positional embeddings, and a tied output head.
- Here: the layout of `GPT2`. Details such as the tanh GELU, the `Conv1D` (in, out) weight layout and the tied head come from inspecting the HF checkpoint tensors and the reference logits (they match to 6e-5), not from the paper.

Improvement ideas (Phase 1): none that change goals. Possible small one: skip the full lm_head over all positions during decode (only the last position's logits are needed) — to do in Phase 2.

## Phase 2 — KV cache and benchmark methodology
**Efficiently Scaling Transformer Inference** (Pope et al., 2022) — https://arxiv.org/abs/2211.05102 — *abstract only (fetched 2026-12-22)*
- Key idea: an analytical model of inference cost that separates input processing (prefill, can reach high FLOPS
  utilisation at large batch) from generation (low-batch decode, latency per token), plus int8 weight quantisation for
  low-batch latency.
- Here: the same split drives our plan. Decode at batch 1 is weight-bandwidth bound (our profile: ~340 MB of Linear
  weights + 154 MB output head read per token at ~16-20 GB/s), which is why int8 (fewer bytes) and batching (Phase 3-4,
  more tokens per weight read) are the big levers, and fused small ops are only ~10-25%.

**Efficient Memory Management for LLM Serving with PagedAttention** (Kwon et al., 2023) — https://arxiv.org/abs/2309.06180 — *abstract only (fetched 2026-12-22)*
- Key idea: the KV cache for each request is large and grows and shrinks, so contiguous allocation wastes memory by
  fragmentation; PagedAttention stores it in blocks like OS virtual-memory pages.
- Here: our Phase 2 contiguous cache is sized exactly prompt + max_new (best case, known output length). The
  reservation a real server must make without knowing the output length is measured in Phase 5.

**LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale** (Dettmers et al., 2022) — https://arxiv.org/abs/2208.07339 — *abstract only (fetched 2026-12-22)*
- Key idea: transformers develop "emergent outlier features", a few hidden dimensions with very large values that
  dominate predictions; plain int8 breaks on them, so LLM.int8() uses vector-wise scales plus a 16-bit path for
  the outlier dimensions.
- Here: explains our int8 failure. PyTorch dynamic quantisation uses one scale per activation tensor; quantising
  the output head alone dropped top-1 agreement with fp32 to 0.4%, and `mlp.c_proj` (input = GELU output) was the
  worst Linear layer (`results/run_2026-12-22/phase2_int8_per_layer.json`).

Improvement ideas (Phase 2): (1) interleaved per-request A/B testing to beat this laptop's 2-5x speed drift
(implemented: `bench/abtest.py`); (2) int8 dynamic quantisation as an opt-in, accuracy-checked variant (measured, see RESULTS_LOG).

## Phase 3 — Static batching
**Orca: A Distributed Serving System for Transformer-Based Generative Models** (Yu et al., OSDI 2022) — https://www.usenix.org/conference/osdi22/presentation/yu — *abstract only (fetched 2026-12-22)*
- Key idea: request-level batching cannot change the batch while it runs: requests that finish early cannot return
  and new requests wait for the whole batch; Orca proposes iteration-level scheduling (Phase 4) and selective batching.
- Here: our static batching is this request-level baseline. We measure it with both delivery semantics (stream vs
  return-at-batch-end) and count the wasted row-steps, which is what Phase 4 should recover.

**Hugging Face Transformers, "Generation with LLMs" tutorial** — https://huggingface.co/docs/transformers/llm_tutorial — *read the padding section (fetched 2026-12-22)*
- Key idea: for decoder-only models, pad batched inputs on the left, because the model is not trained to continue
  generation from padding tokens.
- Here: we left-pad so every row's next token comes from the last column and all rows share one cache write index;
  padded key slots are masked, and real tokens get positions 0..p-1 as if they were alone.

Improvement ideas (Phase 3): (1) ragged prefill (prefill each prompt unpadded into its batch row) to remove the padded
prefill rows; (2) a progress-balanced lockstep harness so batch engines can be A/B tested on this noisy laptop.
