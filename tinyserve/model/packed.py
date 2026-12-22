"""MKL-packed weights for batched decode (Phase 3).

Profiling showed that with 2 or more rows every matmul gets about 2x slower than with 1 row and then stays flat
(results/run_2026-12-22/phase3_profile_decode.json): the 1-row call is a matrix-vector product, while the
general matrix-matrix routine re-arranges ("packs") the weight into a cache-friendly layout on EVERY call, so the
494 MB of weights are effectively read twice per decode step. MKL can pack a weight once, ahead of time
(cblas_sgemm_pack; PyTorch exposes it as torch.ops.mkl._mkl_reorder_linear_weight / _mkl_linear, the same ops its
compiler uses). A packed copy is made for one row count M and is only used for exactly that M.

Costs: about one extra copy of the weights per packed M (+0.51-0.62 GB RSS for GPT-2 small,
results/run_2026-12-22/phase3_packed_memory.json), and the packed buffers cannot be
moved or deep-copied (MKL keeps alignment metadata inside them): call unpack_weights before copy.deepcopy.
These are internal PyTorch ops: if they are missing, packing is simply unavailable.
"""
from __future__ import annotations

import torch

from tinyserve.model.gpt2 import GPT2, Linear


def available() -> bool:
    return hasattr(torch.ops.mkl, "_mkl_reorder_linear_weight") and torch.backends.mkldnn.is_available()


def pack_weights(model: GPT2, rows: tuple[int, ...]) -> None:
    """Make packed copies of every Linear weight and of the output head for each row count in `rows`."""
    if not available():
        raise RuntimeError("MKL packed matmul is not available in this torch build")
    with torch.inference_mode():
        for m in rows:
            for mod in model.modules():
                if isinstance(mod, Linear):
                    mod.packed[m] = torch.ops.mkl._mkl_reorder_linear_weight(mod.weight.T.contiguous(), m)
            model.head_packed[m] = torch.ops.mkl._mkl_reorder_linear_weight(model.wte.weight.contiguous(), m)


def unpack_weights(model: GPT2) -> None:
    for mod in model.modules():
        if isinstance(mod, Linear):
            mod.packed.clear()
    model.head_packed.clear()


def packed_rows(model: GPT2) -> list[int]:
    return sorted(model.head_packed)
