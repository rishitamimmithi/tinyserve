"""Generate golden reference outputs with Hugging Face gpt2 (greedy, fixed prompts).

Every later engine version must reproduce these token ids exactly.
"""
import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPTS = [
    "The capital of France is",
    "Once upon a time in a small village,",
    "def fibonacci(n):",
    "The theory of relativity states that",
    "In machine learning, overfitting happens when",
]
MAX_NEW_TOKENS = 40


def main() -> None:
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained("gpt2")
    model = AutoModelForCausalLM.from_pretrained("gpt2").eval()
    out = []
    for p in PROMPTS:
        ids = tok(p, return_tensors="pt").input_ids
        with torch.no_grad():
            gen = model.generate(ids, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        new = gen[0, ids.shape[1]:].tolist()
        out.append({"prompt": p, "prompt_ids": ids[0].tolist(), "output_ids": new,
                    "output_text": tok.decode(new)})
    json.dump({"model": "gpt2", "max_new_tokens": MAX_NEW_TOKENS, "greedy": True,
               "torch": torch.__version__, "cases": out},
              open("tests/golden_gpt2.json", "w"), indent=2)
    for c in out:
        print(repr(c["prompt"]), "->", repr(c["output_text"][:60]))


if __name__ == "__main__":
    main()
