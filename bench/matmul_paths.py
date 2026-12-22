"""Micro-benchmark: matmul paths for GPT-2 weight shapes vs number of rows M (section 15B follow-up).

Phase 3 profiling showed every matmul roughly doubles from M=1 to M=2 rows and then stays flat: the M=1 call takes
a matrix-vector path, M>=2 a GEMM path that re-packs the weight on every call. This compares paths that pack the
weight once, ahead of time. Variants are interleaved over rounds; errors are vs a float64 reference.
  python -m bench.matmul_paths
"""
import json, statistics as st, time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils import mkldnn as mkldnn_utils

OUT = Path("results/run_2026-12-22/phase3_matmul_paths.json")


def variants(w_kn: torch.Tensor, bias: torch.Tensor, m: int):
    w_nk = w_kn.T.contiguous()
    lin = torch.nn.Linear(w_kn.shape[0], w_kn.shape[1])
    lin.weight.data, lin.bias.data = w_nk.clone(), bias.clone()
    mk = mkldnn_utils.to_mkldnn(lin)
    packed = torch.ops.mkl._mkl_reorder_linear_weight(w_nk, m)
    return {
        "addmm (current)": lambda x: torch.addmm(bias, x, w_kn),
        "F.linear (out,in layout)": lambda x: F.linear(x, w_nk, bias),
        "oneDNN prepacked": lambda x: mk(x),
        "MKL packed": lambda x: torch.ops.mkl._mkl_linear(x, packed, w_nk, bias, m),
    }


def main():
    torch.set_num_threads(2)
    g = torch.Generator().manual_seed(0)
    shapes = {"c_fc 768x3072": (768, 3072), "head 768x50257": (768, 50257)}
    rows = []
    with torch.inference_mode():
        for sname, (k, n) in shapes.items():
            w = torch.randn(k, n, generator=g) * 0.02
            b = torch.zeros(n) if "head" in sname else torch.randn(n, generator=g) * 0.02
            for m in (1, 2, 4, 8, 16, 32):
                x = torch.randn(m, k, generator=g)
                ref = (x.double() @ w.double() + b.double())
                vs = variants(w, b, m)
                times = {v: [] for v in vs}
                err = {v: (fn(x).double() - ref).abs().max().item() for v, fn in vs.items()}
                for rd in range(9):  # round 0 = warm-up
                    for v, fn in vs.items():
                        reps = 5 if "head" in sname else 20
                        s = time.perf_counter()
                        for _ in range(reps):
                            fn(x)
                        if rd:
                            times[v].append((time.perf_counter() - s) / reps)
                for v in vs:
                    rows.append({"shape": sname, "m": m, "variant": v, "median_us": st.median(times[v]) * 1e6,
                                 "max_abs_err": err[v]})
                line = "  ".join(f"{v}: {st.median(times[v])*1e6:8.0f}us" for v in vs)
                print(f"{sname} M={m:2d}  {line}", flush=True)
    OUT.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
