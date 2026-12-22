"""GPT-2 forward pass written from scratch (no transformers modules).

Weights are loaded from a Hugging Face checkpoint by `load_gpt2`; transformers is only
used there to fetch/read the files.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class FastPath:
    """Switches for the optimisation experiments (bench/exp_phase2.py). Each one keeps outputs identical
    under greedy decoding (tested in tests/test_kv_cache.py); the defaults are set from measured results
    (results/RESULTS_LOG.md, Phase 2, E2a/E2a-2). All False = the written-out reference path."""
    sdpa: bool = True  # F.scaled_dot_product_attention instead of the written-out version
    fused_ops: bool = True  # F.layer_norm / F.gelu(tanh) instead of op-by-op LayerNorm and GELU
    # a single new token may see every cached key: no mask needed. Only valid WITHOUT padding: batched
    # code with padded sequences (Phase 3+) must pass its own mask and not rely on this.
    skip_decode_mask: bool = True
    cached_positions: bool = False  # slice a precomputed position-id table instead of torch.arange per step


FAST = FastPath()


@dataclass
class GPT2Config:
    vocab_size: int = 50257
    n_positions: int = 1024
    n_embd: int = 768
    n_layer: int = 12
    n_head: int = 12
    eps: float = 1e-5


class LayerNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if FAST.fused_ops:
            return F.layer_norm(x, (x.shape[-1],), self.weight, self.bias, self.eps)
        # reference version: the same maths, one op at a time
        mean = x.mean(-1, keepdim=True)
        var = x.var(-1, keepdim=True, unbiased=False)
        return (x - mean) / torch.sqrt(var + self.eps) * self.weight + self.bias


def gelu_new(x: torch.Tensor) -> torch.Tensor:
    # GPT-2 uses the tanh approximation of GELU.
    if FAST.fused_ops:
        return F.gelu(x, approximate="tanh")
    return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x**3)))


class Linear(nn.Module):
    """y = x @ W + b. HF's GPT-2 stores W as (in, out), so we keep that layout."""

    def __init__(self, n_in: int, n_out: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_in, n_out))
        self.bias = nn.Parameter(torch.zeros(n_out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.addmm(self.bias, x.reshape(-1, x.shape[-1]), self.weight).view(*x.shape[:-1], -1)


class Attention(nn.Module):
    def __init__(self, cfg: GPT2Config):
        super().__init__()
        self.n_head = cfg.n_head
        self.c_attn = Linear(cfg.n_embd, 3 * cfg.n_embd)
        self.c_proj = Linear(cfg.n_embd, cfg.n_embd)

    def forward(self, x: torch.Tensor, cache=None, layer: int = 0) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = self.c_attn(x).split(d, dim=-1)
        # (b, t, d) -> (b, heads, t, head_dim)
        q, k, v = (z.view(b, t, self.n_head, d // self.n_head).transpose(1, 2) for z in (q, k, v))
        if cache is not None:
            k, v = cache.update(layer, k, v)  # k, v now cover past + current tokens
        total = k.shape[2]
        if FAST.skip_decode_mask and t == 1:
            causal = None  # one query at the newest position sees all keys
        else:
            # Query i sits at absolute position (total - t + i) and may see keys 0..that position.
            causal = torch.ones(t, total, dtype=torch.bool, device=x.device).tril(diagonal=total - t)
        if FAST.sdpa:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=causal)
        else:
            # Written out so the mask and scores stay visible; later phases change exactly this part.
            scores = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
            if causal is not None:
                scores = scores.masked_fill(~causal, float("-inf"))
            out = scores.softmax(-1) @ v
        return self.c_proj(out.transpose(1, 2).reshape(b, t, d))


class MLP(nn.Module):
    def __init__(self, cfg: GPT2Config):
        super().__init__()
        self.c_fc = Linear(cfg.n_embd, 4 * cfg.n_embd)
        self.c_proj = Linear(4 * cfg.n_embd, cfg.n_embd)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c_proj(gelu_new(self.c_fc(x)))


class Block(nn.Module):
    def __init__(self, cfg: GPT2Config):
        super().__init__()
        self.ln_1 = LayerNorm(cfg.n_embd, cfg.eps)
        self.attn = Attention(cfg)
        self.ln_2 = LayerNorm(cfg.n_embd, cfg.eps)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor, cache=None, layer: int = 0) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x), cache, layer)  # pre-norm residual
        return x + self.mlp(self.ln_2(x))


class GPT2(nn.Module):
    def __init__(self, cfg: GPT2Config):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.wpe = nn.Embedding(cfg.n_positions, cfg.n_embd)
        self.h = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = LayerNorm(cfg.n_embd, cfg.eps)
        self.head = None  # None = tied to wte (normal); the int8 variant installs a quantised copy
        self._positions = torch.arange(cfg.n_positions)

    def forward(self, ids: torch.Tensor, cache=None, last_only: bool = False) -> torch.Tensor:
        """ids: (batch, seq) int64 -> logits (batch, seq, vocab), or (batch, 1, vocab) if last_only.

        With a cache, ids are only the NEW tokens; earlier ones are already stored in it.
        last_only skips the 50k-wide output projection for positions we do not sample from.
        """
        start = cache.length if cache is not None else 0
        if start + ids.shape[1] > self.cfg.n_positions:
            raise ValueError(f"sequence of {start + ids.shape[1]} tokens exceeds GPT-2's {self.cfg.n_positions} positions")
        if FAST.cached_positions:
            pos = self._positions[start:start + ids.shape[1]]
        else:
            pos = torch.arange(start, start + ids.shape[1], device=ids.device)
        x = self.wte(ids) + self.wpe(pos)
        for i, block in enumerate(self.h):
            x = block(x, cache, i)
        if cache is not None:
            cache.advance(ids.shape[1])
        if last_only:
            x = x[:, -1:]
        x = self.ln_f(x)
        if self.head is not None:
            return self.head(x)
        return x @ self.wte.weight.T  # output head is tied to the token embedding


def load_gpt2(name: str = "gpt2", dtype: torch.dtype = torch.float32) -> GPT2:
    """Download (or reuse cached) HF weights and copy them into our own modules."""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from transformers import AutoConfig

    hf = AutoConfig.from_pretrained(name)
    cfg = GPT2Config(hf.vocab_size, hf.n_positions, hf.n_embd, hf.n_layer, hf.n_head, hf.layer_norm_epsilon)
    sd = load_file(hf_hub_download(name, "model.safetensors"))
    sd = {k.removeprefix("transformer."): v for k, v in sd.items()}  # some checkpoints are prefixed
    model = GPT2(cfg)
    # our parameter names mirror HF's, so a strict load catches any mismatch
    own = {k: v for k, v in sd.items() if not k.endswith((".attn.bias", ".attn.masked_bias")) and k != "lm_head.weight"}
    model.load_state_dict(own, strict=True)
    return model.to(dtype).eval()
