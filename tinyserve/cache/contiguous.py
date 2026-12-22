"""Contiguous KV cache: one pre-allocated block of memory per request.

Layout per layer: (batch, heads, max_len, head_dim) for keys and for values. New keys/values are
written in place at [length : length + t]; attention then reads the filled prefix as a view (no copy).
Pre-allocating avoids the repeated reallocation that torch.cat would do every step.
"""
from __future__ import annotations

import torch


class ContiguousKVCache:
    def __init__(self, n_layer: int, batch: int, n_head: int, head_dim: int, max_len: int,
                 dtype: torch.dtype = torch.float32, zero_fill: bool = True):
        shape = (n_layer, 2, batch, n_head, max_len, head_dim)
        # slots are always written before they are read, so the zero-fill is optional
        self.buf = torch.zeros(shape, dtype=dtype) if zero_fill else torch.empty(shape, dtype=dtype)
        self.max_len = max_len
        self.length = 0  # tokens already stored (the same for every layer)

    def update(self, layer: int, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Store k, v of shape (batch, heads, t, head_dim) for this layer; return all keys/values so far."""
        t = k.shape[2]
        end = self.length + t
        if end > self.max_len:
            raise ValueError(f"cache overflow: need {end} slots, have {self.max_len}")
        self.buf[layer, 0, :, :, self.length:end] = k
        self.buf[layer, 1, :, :, self.length:end] = v
        return self.buf[layer, 0, :, :, :end], self.buf[layer, 1, :, :, :end]

    def advance(self, t: int) -> None:
        """Call once per forward pass, after every layer has called update()."""
        self.length += t

    @property
    def nbytes(self) -> int:
        return self.buf.numel() * self.buf.element_size()
