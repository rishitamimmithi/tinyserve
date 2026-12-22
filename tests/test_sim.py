"""Scheduler simulation and lockstep harness, with fake engines (fast, deterministic)."""
import pytest

from bench.lockstep import lockstep
from bench.sim import choose, server_summary, static_server
from tinyserve.engine.batch import BatchResult


def fake_engine(step_s=1.0):
    """Every batch: prefill 1 s, then 1 s per decode step; outputs echo the prompt's first token."""
    def run(prompts, max_new):
        n = max(max_new)
        stamps = [[step_s * (k + 1) for k in range(m)] for m in max_new]
        outs = [[p[0]] * m for p, m in zip(prompts, max_new)]
        b, pm = len(prompts), max(map(len, prompts))
        used = sum(len(p) + m for p, m in zip(prompts, max_new))
        return BatchResult(outs, stamps, b * (pm + n), used, 0, b * (n - 1), sum(m - 1 for m in max_new))
    return run


def wl(reqs):
    return {"requests": [{"id": i, "arrival": a, "prompt_ids": [i + 1] * p, "max_new_tokens": m}
                         for i, (a, p, m) in enumerate(reqs)]}


def drain(gen):
    while True:
        try:
            next(gen)
        except StopIteration as s:
            return s.value


def test_static_batches_wait_for_the_longest_request():
    w = wl([(0, 2, 2), (0, 2, 4), (0, 2, 1)])
    res = drain(static_server(w, fake_engine(), max_batch=2))
    r = res["records"]
    assert r[0]["finish"] == 2 and r[1]["finish"] == 4  # first batch = requests 0 and 1
    assert r[2]["first_token"] == 5  # request 2 waits for the whole first batch (ends at 4)
    assert [b["size"] for b in res["batches"]] == [2, 1]
    s = server_summary(res)
    assert s["out_tokens"] == 7 and s["wall_s"] == 5
    br = server_summary(res, "batch-return")
    assert br["ttft_p50"] >= s["ttft_p50"] and br["lat_p50"] >= s["lat_p50"]


def test_idle_server_jumps_to_next_arrival():
    res = drain(static_server(wl([(0, 1, 1), (10, 1, 1)]), fake_engine(), max_batch=4))
    assert res["records"][1]["first_token"] == 11 and len(res["batches"]) == 2


def test_policies():
    q = wl([(0, 5, 30), (0, 5, 2), (0, 5, 29), (0, 5, 3)])["requests"]
    assert [r["id"] for r in choose(q, 2, "fcfs")] == [0, 1]
    assert [r["id"] for r in choose(q, 2, "sjf")] == [1, 3]
    assert [r["id"] for r in choose(q, 2, "fcfs-similar")] == [0, 2]


def test_kv_waste_accounting():
    res = drain(static_server(wl([(0, 1, 1), (0, 3, 3)]), fake_engine(), max_batch=2))
    s = server_summary(res)
    assert s["kv_slot_waste"] == pytest.approx(1 - 8 / 12)  # 2 rows x (3 + 3) slots, 2 + 6 used
    assert s["row_step_waste"] == pytest.approx(1 - 2 / 4)


def test_lockstep_compares_and_checks_outputs():
    w = wl([(0, 2, 3)] * 6)
    noop = lambda: None
    cands = {"b1": (noop, lambda x: static_server(x, fake_engine(), 1)),
             "b3": (noop, lambda x: static_server(x, fake_engine(), 3))}
    rows = {r["candidate"]: r for r in lockstep(cands, w, rounds=5, baseline="b1")["summary"]}
    assert rows["b3"]["speedup_median"] == pytest.approx(3.0) and rows["b3"]["faster_rounds"] == 5
    def wrong(prompts, max_new):
        r = fake_engine()(prompts, max_new)
        r.outputs = [[0] * len(o) for o in r.outputs]
        return r
    cands["bad"] = (noop, lambda x: static_server(x, wrong, 1))
    with pytest.raises(AssertionError):
        lockstep(cands, w, rounds=5, baseline="b1")
