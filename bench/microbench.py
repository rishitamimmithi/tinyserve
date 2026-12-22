"""Machine micro-benchmarks used to ground the performance estimates (section 15A):
memory bandwidth (read-only sum, copy), GEMM GFLOP/s, and a GPT-2-sized matrix-vector product, per thread count."""
import json, statistics as st, sys, time
from pathlib import Path

import torch


def timeit(fn, n=7):
    fn()
    ts = []
    for _ in range(n):
        t = time.perf_counter(); fn(); ts.append(time.perf_counter() - t)
    return st.median(ts)


def main(out: Path):
    a = torch.randn(128 * 2**20 // 4 * 4)  # 512 MB of fp32, about the size of GPT-2's weights
    b = torch.empty_like(a)
    m = torch.randn(1024, 1024)
    w = torch.randn(768, 3072)  # one MLP weight
    x = torch.randn(1, 768)
    rows = []
    for th in (1, 2, 4, 6, 8, 12):
        torch.set_num_threads(th)
        r = {"threads": th,
             "read_GBps": a.numel() * 4 / timeit(lambda: a.sum()) / 1e9,
             "copy_GBps": 2 * a.numel() * 4 / timeit(lambda: b.copy_(a)) / 1e9,
             "gemm_GFLOPs": 2 * 1024**3 / timeit(lambda: m @ m) / 1e9,
             "gemv_768x3072_us": timeit(lambda: x @ w, 50) * 1e6}
        rows.append({k: round(v, 2) for k, v in r.items()}); print(rows[-1], flush=True)
    out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
