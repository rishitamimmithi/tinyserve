"""int8 is an opt-in approximate variant: smoke tests only, plus a floor on agreement for the selective version."""
import json
from pathlib import Path

import torch

from tinyserve.model.gpt2 import load_gpt2
from tinyserve.model.quant import quantize_int8

GOLDEN = json.loads((Path(__file__).parent / "golden_gpt2.json").read_text())


def test_int8_variants_run_and_selective_is_usable():
    m = load_gpt2("gpt2")
    seq = torch.tensor([GOLDEN["cases"][1]["prompt_ids"] + GOLDEN["cases"][1]["output_ids"]])
    with torch.inference_mode():
        ref = m(seq).argmax(-1)
        sel = quantize_int8(m)(seq).argmax(-1)  # Linear layers int8, head fp32
        full = quantize_int8(m, head=True)(seq)
    assert full.shape == (1, seq.shape[1], 50257)
    # measured ~73% on the golden set (phase2_int8_selective_accuracy.json); floor well below to avoid flakiness
    assert (sel == ref).float().mean() > 0.5
    assert m.head is None  # quantising must not modify the original model
