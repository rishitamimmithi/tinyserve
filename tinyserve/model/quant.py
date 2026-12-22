"""Opt-in int8 variant: dynamic int8 quantisation of every Linear layer and the output head.

Decode is memory-bandwidth bound (Phase 2 profile), so storing weights in 1 byte instead of 4 should cut the
bytes read per token. This CHANGES the model's numbers, so it cannot meet the greedy-equivalence rule; it is
reported separately with a measured agreement score, never used as the default engine.
"""
from __future__ import annotations

import copy

import torch
from torch import nn

from tinyserve.model.gpt2 import GPT2, Linear


def _as_torch_linear(lin: Linear) -> nn.Linear:
    n_in, n_out = lin.weight.shape
    out = nn.Linear(n_in, n_out)
    out.weight.data = lin.weight.data.T.contiguous()  # ours is (in, out); nn.Linear wants (out, in)
    out.bias.data = lin.bias.data.clone()
    return out


ALL_LAYERS = ("c_attn", "attn.c_proj", "c_fc", "mlp.c_proj")


def quantize_int8(model: GPT2, layers: tuple[str, ...] = ALL_LAYERS, head: bool = False) -> GPT2:
    """Quantise the chosen Linear types (and optionally the output head) to int8; the rest stays fp32.

    The head is off by default: quantising it alone dropped top-1 agreement with fp32 to 0.4% (Phase 2 diagnosis),
    because dynamic quantisation uses one scale for the whole activation tensor and GPT-2's hidden states have a
    few huge outlier dimensions (see RESEARCH.md, LLM.int8()).
    """
    from torch.ao.quantization import quantize_dynamic

    q = copy.deepcopy(model)
    for block in q.h:
        for parent, name, tag in ((block.attn, "c_attn", "c_attn"), (block.attn, "c_proj", "attn.c_proj"),
                                  (block.mlp, "c_fc", "c_fc"), (block.mlp, "c_proj", "mlp.c_proj")):
            if tag in layers:
                setattr(parent, name, _as_torch_linear(getattr(parent, name)))
    if head:
        h = nn.Linear(q.cfg.n_embd, q.cfg.vocab_size, bias=False)
        h.weight.data = q.wte.weight.data.clone()  # wte is (vocab, dim) = nn.Linear's (out, in) layout already
        q.head = h
    return quantize_dynamic(q, {nn.Linear}, dtype=torch.qint8)
