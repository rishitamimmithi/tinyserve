"""Phase 2 correctness: the KV cache must not change results."""
import json
from pathlib import Path

import pytest
import torch

from tinyserve.cache.contiguous import ContiguousKVCache
from tinyserve.engine.generate import generate_cached, generate_nocache
import dataclasses

from tinyserve.engine import generate as gen
from tinyserve.model import gpt2
from tinyserve.model.gpt2 import load_gpt2

GOLDEN = json.loads((Path(__file__).parent / "golden_gpt2.json").read_text())
CASES = GOLDEN["cases"]


@pytest.fixture(scope="module")
def model():
    return load_gpt2("gpt2")


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["prompt"][:20])
def test_cached_greedy_matches_golden(model, case):
    out, stamps, _ = generate_cached(model, case["prompt_ids"], GOLDEN["max_new_tokens"])
    assert out == case["output_ids"]
    assert len(stamps) == len(out) and stamps == sorted(stamps)


@pytest.mark.parametrize("chunk", [1, 3, 4])
def test_chunked_prefill_matches_golden(model, chunk):
    c = CASES[1]
    out, _, _ = generate_cached(model, c["prompt_ids"], GOLDEN["max_new_tokens"], prefill_chunk=chunk)
    assert out == c["output_ids"]


def test_nocache_matches_golden(model):
    c = CASES[0]
    out, _ = generate_nocache(model, c["prompt_ids"], 10)
    assert out == c["output_ids"][:10]


def test_cached_logits_equal_uncached_logits(model):
    ids = torch.randint(0, 50000, (1, 20), generator=torch.Generator().manual_seed(1))
    cfg = model.cfg
    cache = ContiguousKVCache(cfg.n_layer, 1, cfg.n_head, cfg.n_embd // cfg.n_head, 20)
    with torch.no_grad():
        full = model(ids)
        a = model(ids[:, :12], cache)
        b = model(ids[:, 12:], cache)
    assert (torch.cat([a, b], 1) - full).abs().max() < 1e-4


MODEL_OPTS = [f.name for f in dataclasses.fields(gpt2.FastPath)]
ENGINE_OPTS = [f.name for f in dataclasses.fields(gen.EngineOptions)]
FAST_OPTIONS = ["none", *MODEL_OPTS, *ENGINE_OPTS, "all"]


def _reference():
    gpt2.FAST.__dict__.update({n: False for n in MODEL_OPTS})
    gen.OPTS.__dict__.update({n: False for n in ENGINE_OPTS})


@pytest.fixture
def option(request):
    """Start from the reference path (all options off), turn on one option (or all), restore afterwards."""
    saved_m, saved_e = dataclasses.replace(gpt2.FAST), dataclasses.replace(gen.OPTS)
    _reference()
    names = {"all": MODEL_OPTS + ENGINE_OPTS, "none": []}.get(request.param, [request.param])
    for n in names:
        setattr(gpt2.FAST if n in MODEL_OPTS else gen.OPTS, n, True)
    yield request.param
    gpt2.FAST.__dict__.update(saved_m.__dict__)
    gen.OPTS.__dict__.update(saved_e.__dict__)


@pytest.mark.parametrize("option", FAST_OPTIONS, indirect=True)
def test_fast_path_options_keep_greedy_output(model, option):
    for c in CASES:
        out, _, _ = generate_cached(model, c["prompt_ids"], GOLDEN["max_new_tokens"])
        assert out == c["output_ids"], f"{option} changed output for {c['prompt']!r}"


@pytest.mark.parametrize("option", ["sdpa", "fused_ops", "all"], indirect=True)
def test_fast_path_logits_close_to_reference(model, option):
    ids = torch.randint(0, 50000, (1, 30), generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        alt = model(ids)
    _reference()
    with torch.no_grad():
        ref = model(ids)
    assert (ref - alt).abs().max() < 1e-4


def test_prefill_threads_restored_and_output_same(model):
    before = torch.get_num_threads()
    c = CASES[2]
    out, _, _ = generate_cached(model, c["prompt_ids"], 20, prefill_threads=1 if before != 1 else 2)
    assert out == c["output_ids"][:20] and torch.get_num_threads() == before


def test_cache_overflow_is_an_error():
    c = ContiguousKVCache(1, 1, 2, 4, max_len=3)
    k = torch.zeros(1, 2, 4, 4)
    with pytest.raises(ValueError):
        c.update(0, k, k)


@pytest.mark.parametrize("option", ["none", "all"], indirect=True)
def test_long_context_cached_matches_uncached(model, option):
    # golden prompts never exceed ~50 tokens; check a ~600-token context, teacher-forced, in both code paths
    ids = torch.randint(0, 50000, (1, 600), generator=torch.Generator().manual_seed(3))
    cfg = model.cfg
    cache = ContiguousKVCache(cfg.n_layer, 1, cfg.n_head, cfg.n_embd // cfg.n_head, 600)
    with torch.no_grad():
        full = model(ids)[0, 580:]
        model(ids[:, :580], cache)
        steps = torch.cat([model(ids[:, i:i + 1], cache)[0] for i in range(580, 600)])
    assert (steps - full).abs().max() < 1e-3
    assert (steps.argmax(-1) == full.argmax(-1)).all()


def test_position_limit_and_input_validation(model):
    with pytest.raises(ValueError):
        model(torch.zeros(1, 1025, dtype=torch.long))
    with pytest.raises(ValueError):
        generate_cached(model, [], 5)
    with pytest.raises(ValueError):
        generate_cached(model, [1, 2], 0)
