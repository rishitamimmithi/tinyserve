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
