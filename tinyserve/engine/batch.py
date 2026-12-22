"""Static batching: generate for several requests at once (greedy).

All rows are left-padded to the longest prompt, so they end in the same column: one shared cache write index,
and every row's next token comes from the last column. The batch runs until its longest request is done
(rows that finished keep computing; their extra tokens are thrown away). No request joins mid-way: that is
what makes it "static" (Phase 4 removes this limit).
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import torch

from tinyserve.cache.contiguous import ContiguousKVCache
from tinyserve.engine.generate import _no_grad
from tinyserve.model import gpt2
from tinyserve.model.gpt2 import GPT2

# decode masks as slices of one per-batch table instead of building them each step (Phase 3 E3e-3)
REUSE_DECODE_MASK = False

PAD_ID = 50256  # any id works: padding positions are masked; GPT-2's end-of-text token is the usual choice


@dataclass
class BatchResult:
    outputs: list[list[int]]  # new tokens per row
    stamps: list[list[float]]  # seconds since the call started, one per token, per row
    allocated_slots: int  # KV slots reserved: rows x (longest prompt + longest output)
    used_slots: int  # KV slots holding real tokens: sum of (prompt + output) per row
    kv_bytes: int  # bytes of the batch's KV buffer
    row_steps: int  # decode row-steps computed (rows x steps)
    useful_row_steps: int  # row-steps whose token was kept


def generate_batch(model: GPT2, prompts: list[list[int]], max_new: list[int], ragged_prefill: bool = False,
                   compact: bool = False) -> BatchResult:
    """ragged_prefill: prefill each prompt alone (no padding computed) straight into its row of the batch cache,
    instead of one padded forward pass over all prompts.
    compact: stop computing rows that are finished. The cache is shrunk only when the rows still running fit in a
    smaller row count that has packed weights (or, without packing, when at most half the rows are still running),
    so there are at most log2(B) cache copies and the decode matmuls stay on the packed path."""
    if not prompts or len(prompts) != len(max_new) or min(map(len, prompts)) < 1 or min(max_new) < 1:
        raise ValueError("need >= 1 prompt, each non-empty, with max_new >= 1")
    with _no_grad():
        return _generate_batch(model, prompts, max_new, ragged_prefill, compact)


def _shrink_target(n_active: int, n_rows: int, packed_sizes: list[int]) -> int | None:
    """Row count to shrink to, or None to keep going as we are."""
    if packed_sizes:
        fits = [m for m in packed_sizes if n_active <= m < n_rows]
        return min(fits) if fits else None
    return n_active if n_active <= n_rows // 2 else None


def _generate_batch(model, prompts, max_new, ragged_prefill, compact):
    t0 = time.perf_counter()
    cfg = model.cfg
    b, p_max, n_max = len(prompts), max(map(len, prompts)), max(max_new)
    pad_list = [p_max - len(p) for p in prompts]
    pad = torch.tensor(pad_list) if any(pad_list) else None  # None keeps the unpadded fast path
    cache = ContiguousKVCache(cfg.n_layer, b, cfg.n_head, cfg.n_embd // cfg.n_head, p_max + n_max)
    peak_bytes = cache.nbytes  # compaction only ever shrinks the buffer
    outs: list[list[int]] = [[] for _ in range(b)]
    stamps: list[list[float]] = [[] for _ in range(b)]

    if ragged_prefill:
        for r, p in enumerate(prompts):
            logit = model(torch.tensor([p]), cache.row_view(r, pad_list[r]), last_only=True)
            outs[r].append(logit[0, -1].argmax().item())  # this row's first token is ready now
            stamps[r].append(time.perf_counter() - t0)
        cache.length = p_max  # every row now ends at column p_max
        nxt = torch.tensor([o[0] for o in outs])
    else:
        ids = torch.tensor([[PAD_ID] * pad_list[r] + p for r, p in enumerate(prompts)])
        logits = model(ids, cache, last_only=True, pad=pad)
        nxt = logits[:, -1].argmax(-1)
        now = time.perf_counter() - t0
        for r, tok in enumerate(nxt.tolist()):
            outs[r].append(tok)
            stamps[r].append(now)

    # In decode the query is the newest token, so it may see every real key: row r's mask is just
    # "key index >= pad[r]", a prefix of one table that never changes during the batch.
    key_ok = (torch.arange(p_max + n_max).view(1, -1) >= pad.view(-1, 1)) if (REUSE_DECODE_MASK and pad is not None) else None
    row_steps = 0
    rows = list(range(b))  # rows[i] = which request sits in batch row i
    packed_sizes = sorted(model.head_packed) if compact and gpt2.FAST.mkl_packed else []
    for step in range(1, n_max):  # token 0 came from prefill
        if compact:
            active = [i for i, r in enumerate(rows) if len(outs[r]) < max_new[r]]
            target = _shrink_target(len(active), len(rows), packed_sizes)
            if target is not None:
                done = [i for i in range(len(rows)) if i not in active]
                keep = active + done[:target - len(active)]  # pad up to a packed size with finished rows
                idx = torch.tensor(keep)
                cache.keep_rows(idx)
                nxt = nxt[idx]
                pad = pad[idx] if pad is not None else None
                key_ok = key_ok[idx] if key_ok is not None else None
                rows = [rows[i] for i in keep]
        mask = key_ok[:, :cache.length + 1].view(len(rows), 1, 1, -1) if key_ok is not None else None
        logits = model(nxt.view(len(rows), 1), cache, last_only=True, pad=pad, mask=mask)
        row_steps += len(rows)
        nxt = logits[:, -1].argmax(-1)
        now = time.perf_counter() - t0
        for r, tok in zip(rows, nxt.tolist()):
            if len(outs[r]) < max_new[r]:
                outs[r].append(tok)
                stamps[r].append(now)
    used = sum(len(p) + n for p, n in zip(prompts, max_new))
    useful = sum(n - 1 for n in max_new)
    return BatchResult(outs, stamps, b * (p_max + n_max), used, peak_bytes, row_steps, useful)
