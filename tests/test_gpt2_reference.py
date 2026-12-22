"""Phase 1 correctness: our forward pass vs Hugging Face, and greedy output vs golden."""
import json
from pathlib import Path

import pytest
import torch
from transformers import AutoModelForCausalLM

from tinyserve.model.gpt2 import load_gpt2

GOLDEN = json.loads((Path(__file__).parent / "golden_gpt2.json").read_text())
TOL = 1e-4  # max abs logit difference, float32


@pytest.fixture(scope="module")
def ours():
    return load_gpt2("gpt2")


@pytest.fixture(scope="module")
def hf():
    return AutoModelForCausalLM.from_pretrained("gpt2").eval()


@pytest.mark.parametrize("case", GOLDEN["cases"], ids=lambda c: c["prompt"][:20])
def test_logits_match_hf(ours, hf, case):
    ids = torch.tensor([case["prompt_ids"]])
    with torch.no_grad():
        a, b = ours(ids), hf(ids).logits
    assert (a - b).abs().max().item() < TOL


def test_logits_not_trivially_equal(ours):
    # guard against a test that passes because both sides are the same object
    ids = torch.tensor([GOLDEN["cases"][0]["prompt_ids"]])
    with torch.no_grad():
        assert ours(ids).std() > 0.1


@pytest.mark.parametrize("case", GOLDEN["cases"], ids=lambda c: c["prompt"][:20])
def test_greedy_matches_golden(ours, case):
    ids = torch.tensor([case["prompt_ids"]])
    new = []
    with torch.no_grad():
        for _ in range(GOLDEN["max_new_tokens"]):  # no cache yet: recompute everything each step
            nxt = ours(ids)[0, -1].argmax().item()
            new.append(nxt)
            ids = torch.cat([ids, torch.tensor([[nxt]])], dim=1)
    assert new == case["output_ids"]
