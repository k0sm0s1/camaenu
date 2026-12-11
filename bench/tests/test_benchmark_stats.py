"""Unit tests for the benchmark statistics (no physics)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import benchmark as bm                             # noqa: E402


def test_wilson_known_values():
    lo, hi = bm.wilson(50, 60)                     # by hand: centre 0.8133, half-width 0.0936
    assert lo == pytest.approx(0.7197, abs=1e-3) and hi == pytest.approx(0.9069, abs=1e-3)
    assert bm.wilson(0, 10)[0] == pytest.approx(0.0) and bm.wilson(10, 10)[1] == pytest.approx(1.0)
    assert bm.wilson(0, 10)[1] == pytest.approx(0.2775, abs=1e-3)


def test_mcnemar_exact():
    assert bm.mcnemar_exact(0, 0) == 1.0
    assert bm.mcnemar_exact(0, 6) == pytest.approx(2 / 64)      # 2 * 0.5^6
    assert bm.mcnemar_exact(5, 5) == 1.0
    assert bm.mcnemar_exact(1, 9) == pytest.approx(0.02148, abs=1e-4)


def test_summary_and_pairs():
    rows = [dict(controller=c, start=f"s{i}", tier="nominal", success=ok, label="lifted" if ok else "toppled",
                 final_lift_cm=9.0 if ok else -8.0, camera_says_lifted=cam)
            for c, oks, cams in (("a", [1, 1, 0, 0], [1, 0, 0, None]), ("b", [1, 0, 0, 0], [1, 0, 1, 0]))
            for i, (ok, cam) in enumerate(zip(map(bool, oks), [None if x is None else bool(x) for x in cams]))]
    s = bm.summarise(rows, ["a", "b"], ["nominal"])
    assert s["a"]["all"]["successes"] == 2 and s["a"]["all"]["labels"]["toppled"] == 2
    assert s["a"]["all"]["camera_check"] == dict(TP=1, FP=0, FN=1, TN=1, no_view=1, accuracy=pytest.approx(2 / 3, abs=1e-4))
    assert s["b"]["all"]["camera_check"]["FP"] == 1
    p = [x for x in bm.paired(rows, ["a", "b"], ["nominal"]) if x["tier"] == "all"][0]
    assert (p["n"], p["a_only_success"], p["b_only_success"]) == (4, 1, 0)


def test_select_rule():
    import select_ckpt
    s = lambda k, lift: {"all": {"successes": k, "mean_lift_cm": lift}}
    summ = {"cma": s(119, 9.9), "ppo:r/ppo_0": s(100, 7.0), "ppo:r/ppo_2000": s(105, 7.1),
            "ppo:r/ppo_4000": s(105, 7.5), "ppo:r/ppo_6000": s(105, 7.5)}
    assert select_ckpt.choose(summ) == "ppo:r/ppo_4000"      # cma never chosen; ties -> lift -> earlier
