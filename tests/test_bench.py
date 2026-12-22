import numpy as np

from bench.metrics import median_iqr, pct, summarise
from bench.runner import run_sequential
from bench.workload import load, make_workload, save


def test_workload_is_deterministic_and_roundtrips(tmp_path):
    a, b = make_workload(10, 2.0, seed=5), make_workload(10, 2.0, seed=5)
    assert a == b and a != make_workload(10, 2.0, seed=6)
    save(a, tmp_path / "w.json")
    assert load(tmp_path / "w.json")["requests"] == a["requests"]


def test_poisson_rate_roughly_right():
    w = make_workload(2000, 5.0, seed=0)
    measured = 1 / np.mean(np.diff([r["arrival"] for r in w["requests"]]))
    assert abs(measured - 5.0) < 0.5


def test_all_at_once_arrives_at_zero():
    assert {r["arrival"] for r in make_workload(5, None, 0)["requests"]} == {0.0}


def test_percentiles_and_iqr():
    assert pct([1, 2, 3, 4, 5], 50) == 3
    assert median_iqr([1, 2, 3, 4, 5]) == (3.0, 2.0)


def test_summary_and_queueing():
    recs = [{"arrival": 0, "first_token": 1, "finish": 3, "n_out": 3}]
    s = summarise(recs, wall=3)
    assert s["ttft_p50"] == 1 and s["lat_p50"] == 3 and s["tpot_p50"] == 1 and s["throughput_tok_s"] == 1


def test_sequential_runner_queues_requests():
    # fake engine: 2 tokens at 1s and 2s. Two requests arrive together -> second waits 2s
    w = {"requests": [{"arrival": 0, "prompt_ids": [1], "max_new_tokens": 2}] * 2}
    s, outs = run_sequential(w, lambda p, n: ([7, 8], [1.0, 2.0], 100))
    assert s["lat_p50"] == 3.0 and s["wall_s"] == 4.0 and s["peak_kv_bytes"] == 100 and len(outs) == 2
    assert s["ttft_p95"] > s["ttft_p50"]


def test_interleaved_ab_pairs_and_flags_changed_outputs():
    from bench.abtest import interleaved
    w = {"requests": [{"arrival": 0, "prompt_ids": [1], "max_new_tokens": 2}] * 3}
    fast = lambda: (lambda p, n: ([7, 8], [0.5, 1.0], 0))
    slow = lambda: (lambda p, n: ([7, 8], [1.0, 2.0], 0))
    res = interleaved({"slow": slow, "fast": fast}, w, rounds=5, baseline="slow")["summary"]
    f = next(r for r in res if r["candidate"] == "fast")
    assert f["req_speedup_median"] == 2.0 and f["n_pairs"] == 15 and f["round_speedup_median"] == 2.0
    wrong = lambda: (lambda p, n: ([9, 9], [1.0, 2.0], 0))
    import pytest
    with pytest.raises(AssertionError):
        interleaved({"slow": slow, "wrong": wrong}, w, rounds=5, baseline="slow")
    ok = interleaved({"slow": slow, "wrong": wrong}, w, rounds=5, baseline="slow", exact={"wrong": False})["summary"]
    assert ok[1]["outputs_match_baseline"] is False


def test_with_rate_keeps_requests_changes_arrivals():
    from bench.workload import with_rate
    w = make_workload(20, None, seed=3)
    p = with_rate(w, 2.0, seed=1)
    strip = lambda ws: [{k: v for k, v in r.items() if k != "arrival"} for r in ws["requests"]]
    assert strip(p) == strip(w) and p["requests"][-1]["arrival"] > 0
    assert with_rate(w, 2.0, seed=1) == p
