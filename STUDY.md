# STUDY.md

## Phase 1 — GPT-2 from scratch

**What was built (file by file)**
- `tinyserve/model/gpt2.py`: the whole model. `LayerNorm`, `gelu_new`, `Linear`, `Attention`, `MLP`, `Block`, `GPT2`, and `load_gpt2`, which downloads the Hugging Face weights and copies them into our modules.
- `tests/test_gpt2_reference.py`: compares our logits with Hugging Face's and checks greedy generation against the golden outputs.
- `tests/golden_gpt2.json`, `bench/golden.py`: the reference outputs and the script that made them.
- `bench/exp_phase1.py`: the thread-count and dtype experiment.

**Data flow.** Token ids -> token embedding + position embedding -> 12 x Block -> final layer norm -> multiply by the embedding matrix again -> one score per vocabulary word at each position (the logits). Inside a Block: `x = x + attention(norm(x))`, then `x = x + mlp(norm(x))`.

**Functions to read first:** `Attention.forward` (q/k/v split, heads, causal mask, softmax), `Block.forward` (the residual pattern), `load_gpt2` (how names in the checkpoint map onto our modules).

**Key concept: attention with a causal mask.** Picture a group chat where every message may look back at earlier messages to decide what it means, but never forward. Each token makes a question (q), a label (k) and some content (v). It compares its question with all earlier labels, turns the match scores into weights (softmax), and takes a weighted mix of the contents. The mask sets the scores of future positions to -infinity so their weight becomes 0.

**Interview questions**
1. *Why divide the scores by sqrt(head_dim)?* Dot products grow with dimension; without scaling the softmax saturates and gradients/weights become extremely peaked. Dividing keeps the variance about 1.
2. *Why is the output head tied to the embedding?* GPT-2 reuses the token embedding matrix to turn hidden states back into vocabulary scores. It saves 38M parameters and keeps input and output word geometry consistent.
3. *Why does our code with no cache get slower as the text grows?* Every step re-runs the whole sequence, so generating n tokens costs about n^2/2 token-forwards. The KV cache (Phase 2) fixes this.
4. *Why can our logits differ from HF by ~6e-5 and still be "correct"?* Float32 addition is not associative; different kernels sum in a different order. We check that the argmax tokens match too.
5. *Why did bf16 get slower?* This CPU has no bf16 instructions, so PyTorch converts and falls back to slow paths. bf16 pays off only on hardware that supports it.

**Practice exercise.** Change `Attention.forward` to drop the causal mask and print the logits for the last position of "The capital of France is". Why do they change, and why would that model be useless for generation?
