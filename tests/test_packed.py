"""MKL-packed weights must not change greedy outputs, and must only be used for the row count they were packed for."""
import json
from pathlib import Path

import pytest
import torch

from tinyserve.engine.batch import generate_batch
from tinyserve.engine.generate import generate_cached
from tinyserve.model import gpt2, packed
from tinyserve.model.gpt2 import load_gpt2

GOLDEN = json.loads((Path(__file__).parent / "golden_gpt2.json").read_text())
CASES = GOLDEN["cases"]

pytestmark = pytest.mark.skipif(not packed.available(), reason="MKL packing not in this torch build")


@pytest.fixture(scope="module")
def model():
    m = load_gpt2("gpt2")
    packed.pack_weights(m, (5, 3))
    yield m
    packed.unpack_weights(m)


def test_golden_batch_with_packed_weights(model):
    # 5 rows -> the decode steps use the packed copies for M=5
    res = generate_batch(model, [c["prompt_ids"] for c in CASES], [GOLDEN["max_new_tokens"]] * 5)
    assert res.outputs == [c["output_ids"] for c in CASES]


def test_packed_logits_close_and_path_really_used(model, monkeypatch):
    calls = []
    monkeypatch.setattr(gpt2, "matmul_rows", _spy(gpt2.matmul_rows, calls))
    x = torch.randint(0, 50000, (3, 1))
    with torch.inference_mode():
        a = model(x)  # M = 3 rows: packed
        gpt2.FAST.mkl_packed = False
        try:
            b = model(x)
        finally:
            gpt2.FAST.mkl_packed = True
    assert any(r is not None for r in calls)  # the packed branch ran
    assert (a - b).abs().max() < 1e-4


def _spy(fn, calls):
    def wrapped(*a, **k):
        r = fn(*a, **k)
        calls.append(r)
        return r
    return wrapped


def test_unpacked_row_counts_fall_back(model):
    # 4 rows has no packed copy: normal path, same outputs as one at a time
    ps = [c["prompt_ids"] for c in CASES[:4]]
    res = generate_batch(model, ps, [12] * 4)
    assert res.outputs == [generate_cached(model, p, 12)[0] for p in ps]
