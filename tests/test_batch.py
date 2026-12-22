"""Phase 3 correctness: batching must not change any request's greedy output."""
import json
import random
from pathlib import Path

import pytest
import torch

from tinyserve.engine.batch import generate_batch
from tinyserve.engine.generate import generate_cached
from tinyserve.model.gpt2 import load_gpt2, padded_causal_mask

GOLDEN = json.loads((Path(__file__).parent / "golden_gpt2.json").read_text())
CASES = GOLDEN["cases"]
N = GOLDEN["max_new_tokens"]


@pytest.fixture(scope="module")
def model():
    return load_gpt2("gpt2")


@pytest.mark.parametrize("ragged", [False, True])
def test_golden_prompts_as_one_batch(model, ragged):
    # the 5 golden prompts have 5-9 tokens, so this batch is padded
    assert len({len(c["prompt_ids"]) for c in CASES}) > 1
    res = generate_batch(model, [c["prompt_ids"] for c in CASES], [N] * len(CASES), ragged_prefill=ragged)
    assert res.outputs == [c["output_ids"] for c in CASES]


@pytest.mark.parametrize("ragged", [False, True])
def test_random_mixed_batch_equals_one_at_a_time(model, ragged):
    rng = random.Random(7)
    prompts = [[rng.randrange(50257) for _ in range(rng.randint(3, 40))] for _ in range(6)]
    max_new = [rng.randint(1, 12) for _ in prompts]  # includes very short outputs
    alone = [generate_cached(model, p, n)[0] for p, n in zip(prompts, max_new)]
    res = generate_batch(model, prompts, max_new, ragged_prefill=ragged)
    assert res.outputs == alone
    assert [len(s) for s in res.stamps] == max_new


def test_order_in_batch_does_not_matter(model):
    ps = [c["prompt_ids"] for c in CASES]
    a = generate_batch(model, ps, [10] * 5).outputs
    b = generate_batch(model, ps[::-1], [10] * 5).outputs
    assert a == b[::-1]


def test_padded_logits_match_unpadded(model):
    p = CASES[0]["prompt_ids"]
    with torch.no_grad():
        alone = model(torch.tensor([p]))[0, -1]
        padded = model(torch.tensor([[50256] * 4 + p]), pad=torch.tensor([4]))[0, -1]
    assert torch.isfinite(padded).all()
    assert (alone - padded).abs().max() < 1e-4


def test_mask_never_has_an_empty_row():
    m = padded_causal_mask(torch.tensor([3, 0]), start=0, t=5)
    assert m.shape == (2, 1, 5, 5)
    assert m.any(-1).all()  # every query sees at least itself
    assert not m[0, 0, 4, :3].any() and m[0, 0, 4, 3:].all()  # real query of the padded row skips padding keys
    assert torch.equal(m[1, 0], torch.ones(5, 5, dtype=torch.bool).tril())  # unpadded row = plain causal


def test_kv_accounting(model):
    res = generate_batch(model, [[1, 2, 3], [4]], [2, 5])
    assert res.allocated_slots == 2 * (3 + 5) and res.used_slots == (3 + 2) + (1 + 5)
    assert res.row_steps == 2 * 4 and res.useful_row_steps == 1 + 4


def test_bad_input_rejected(model):
    with pytest.raises(ValueError):
        generate_batch(model, [[1], []], [2, 2])
    with pytest.raises(ValueError):
        generate_batch(model, [[1]], [0])


@pytest.mark.parametrize("ragged", [False, True])
def test_compaction_keeps_outputs(model, ragged):
    rng = random.Random(9)
    prompts = [[rng.randrange(50257) for _ in range(rng.randint(3, 30))] for _ in range(8)]
    max_new = [2, 3, 3, 5, 8, 12, 12, 14]  # rows finish at very different times
    full = generate_batch(model, prompts, max_new, ragged_prefill=ragged)
    comp = generate_batch(model, prompts, max_new, ragged_prefill=ragged, compact=True)
    assert comp.outputs == full.outputs
    assert comp.row_steps < full.row_steps  # finished rows really stopped computing
    assert comp.useful_row_steps == full.useful_row_steps


def test_shrink_target_rules():
    from tinyserve.engine.batch import _shrink_target
    assert _shrink_target(3, 32, [2, 4, 8, 16, 32]) == 4
    assert _shrink_target(20, 32, [2, 4, 8, 16, 32]) is None  # nothing smaller fits 20 rows
    assert _shrink_target(4, 8, []) == 4 and _shrink_target(5, 8, []) is None


@pytest.mark.parametrize("compact", [False, True])
def test_reused_decode_mask_keeps_outputs(model, compact, monkeypatch):
    from tinyserve.engine import batch
    rng = random.Random(11)
    prompts = [[rng.randrange(50257) for _ in range(rng.randint(3, 30))] for _ in range(6)]
    max_new = [3, 5, 9, 9, 12, 14]
    ref = generate_batch(model, prompts, max_new, compact=compact).outputs
    monkeypatch.setattr(batch, "REUSE_DECODE_MASK", True)
    assert generate_batch(model, prompts, max_new, compact=compact).outputs == ref
