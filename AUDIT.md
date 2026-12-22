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
