"""Single-request greedy generation, with and without a KV cache.

Both return the new token ids and a timestamp (seconds since the call started) for each token,
so the benchmark can compute time-to-first-token and time-per-output-token.
"""
from __future__ import annotations

import contextlib
import time
from dataclasses import dataclass

import torch

from tinyserve.cache.contiguous import ContiguousKVCache
from tinyserve.model.gpt2 import GPT2

@dataclass
class EngineOptions:
    """Engine-side switches tested in bench/exp_phase2.py (all keep outputs identical)."""
    inference_mode: bool = True  # also skips autograd version-counter bookkeeping (chosen in E2a-2)
    empty_kv: bool = False  # allocate the KV cache without zero-filling it
    reuse_step_tensors: bool = False  # write each new token into one (1, 1) tensor instead of a new one per step


OPTS = EngineOptions()


def _no_grad():
    return torch.inference_mode() if OPTS.inference_mode else torch.no_grad()


def generate_nocache(model: GPT2, prompt_ids: list[int], max_new: int) -> tuple[list[int], list[float]]:
    """Baseline: re-run the whole sequence for every new token."""
    with _no_grad():
        return _generate_nocache(model, prompt_ids, max_new)


def _generate_nocache(model, prompt_ids, max_new):
    _check(prompt_ids, max_new)
    t0 = time.perf_counter()
    ids = torch.tensor([prompt_ids])
    out, stamps = [], []
    for _ in range(max_new):
        nxt = model(ids, last_only=True)[0, -1].argmax().item()
        out.append(nxt)
        stamps.append(time.perf_counter() - t0)
        ids = torch.cat([ids, torch.tensor([[nxt]])], dim=1)
    return out, stamps


def generate_cached(model: GPT2, prompt_ids: list[int], max_new: int, prefill_chunk: int | None = None,
                    prefill_threads: int | None = None) -> tuple[list[int], list[float], int]:
    """Prefill the prompt once (optionally in chunks), then feed one token per step.

    Returns (new tokens, timestamps, cache bytes allocated). The cache is sized exactly
    prompt + max_new, the best case for a contiguous cache; see Phase 5 for what real servers must reserve.
    prefill_threads: use a different thread count for the (compute-bound) prefill than for decode.
    """
    with _no_grad():
        return _generate_cached(model, prompt_ids, max_new, prefill_chunk, prefill_threads)


def _check(prompt_ids, max_new):
    if not prompt_ids:
        raise ValueError("empty prompt")
    if max_new < 1:
        raise ValueError("max_new must be >= 1")


def _generate_cached(model, prompt_ids, max_new, prefill_chunk, prefill_threads):
    _check(prompt_ids, max_new)
    cfg = model.cfg
    t0 = time.perf_counter()
    cache = ContiguousKVCache(cfg.n_layer, 1, cfg.n_head, cfg.n_embd // cfg.n_head, len(prompt_ids) + max_new,
                              zero_fill=not OPTS.empty_kv)
    ids = torch.tensor([prompt_ids])
    step = prefill_chunk or ids.shape[1]
    decode_threads = torch.get_num_threads()
    ctx = _threads(prefill_threads) if prefill_threads else contextlib.nullcontext()
    with ctx:
        for i in range(0, ids.shape[1], step):
            logits = model(ids[:, i:i + step], cache, last_only=True)
    assert torch.get_num_threads() == decode_threads
    out, stamps = [], []
    tok = torch.empty((1, 1), dtype=torch.long)
    for _ in range(max_new):
        nxt = logits[0, -1].argmax().item()
        out.append(nxt)
        stamps.append(time.perf_counter() - t0)
        if len(out) < max_new:  # the last token never needs to be fed back in
            if OPTS.reuse_step_tensors:
                tok.fill_(nxt)
                step_in = tok
            else:
                step_in = torch.tensor([[nxt]])
            logits = model(step_in, cache, last_only=True)
    return out, stamps, cache.nbytes


@contextlib.contextmanager
def _threads(n: int):
    old = torch.get_num_threads()
    torch.set_num_threads(n)
    try:
        yield
    finally:
        torch.set_num_threads(old)
