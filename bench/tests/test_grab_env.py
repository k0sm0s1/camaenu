"""Tests for the rollout generator, the classifier/reward and GrabEnv.

    MUJOCO_GL=egl python3 -m pytest bench/tests -q            # all (~2 min on 2 CPUs)
    MUJOCO_GL=egl python3 -m pytest bench/tests -q -m "not sim"   # unit tests only, seconds

The sim tests need bench/starts (python3 bench/make_starts.py 2 2 2 is enough).
"""
import os
import sys

import numpy as np
import pytest

BENCH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BENCH)
import grab_env as ge                              # noqa: E402
import rollout                                     # noqa: E402

REF = os.path.join(BENCH, "starts", "reference_test_000.npz")
have_starts = os.path.exists(os.path.join(BENCH, "starts", "manifest.json")) and os.path.exists(REF)


def sim(f):
    """Physics test: marked 'sim' and skipped when there are no saved starts."""
    return pytest.mark.sim(pytest.mark.skipif(not have_starts, reason="no start states; run bench/make_starts.py")(f))


# ------------------------------------------------------------------ unit tests (no physics)
def _log(**kw):
    d = dict(final_lift_cm=0.0, final_up=1.0, peak_lift_cm=-99.0, slide_cm=0.0)
    d.update(kw)
    return d


@pytest.mark.parametrize("log,label", [
    (_log(final_lift_cm=9.4, final_up=0.85, peak_lift_cm=9.4), "lifted"),
    (_log(final_lift_cm=5.0, final_up=0.40), "lifted_tilted"),
    (_log(final_lift_cm=0.1, final_up=0.99, peak_lift_cm=4.0), "dropped"),
    (_log(final_lift_cm=-8.3, final_up=0.0), "toppled"),
    (_log(final_up=0.98, slide_cm=7.5), "pushed"),
    (_log(final_up=0.98, slide_cm=1.0), "missed"),
    (_log(final_lift_cm=3.0, final_up=0.70), "lifted"),           # both thresholds are inclusive
])
def test_classify(log, label):
    assert rollout.classify(log) == label


def test_reward():
    lifted = _log(final_lift_cm=9.4, final_up=0.85, label="lifted")
    assert ge.reward_from_log(lifted) == pytest.approx(0.94 + 0.5)
    big = _log(final_lift_cm=30.0, final_up=0.9, label="lifted")
    assert ge.reward_from_log(big) == pytest.approx(1.2 + 0.5)                # lift credit capped
    tilted = _log(final_lift_cm=9.0, final_up=0.3, label="lifted_tilted")
    assert ge.reward_from_log(tilted) == 0.0                                  # height only counts upright
    toppled = _log(final_lift_cm=-8.3, final_up=0.0, label="toppled")
    assert ge.reward_from_log(toppled) == -0.5
    pushed = _log(final_lift_cm=0.0, final_up=0.98, label="pushed")
    assert ge.reward_from_log(pushed) == 0.0


def test_action_zero_is_cma_tuned():
    c = rollout.CMA_TUNED
    for ph in rollout.DECISION_PHASES:
        ov = ge.action_to_override(np.zeros(6), ph)
        for k in ("nk", "tp", "td", "cr", "psi"):
            assert ov[k] == pytest.approx(c[k])
        if ph == "REACH":
            assert "m" not in ov
        else:
            assert ov["m"] == pytest.approx(c[rollout.M_KEY[rollout.MODE_OF[ph]]])


def test_action_scaling_and_clipping():
    c = rollout.CMA_TUNED
    ov = ge.action_to_override(np.ones(6), "CINCH")
    assert ov["nk"] == pytest.approx(c["nk"] + 8) and ov["tp"] == pytest.approx(c["tp"] + 10)
    assert ov["psi"] == pytest.approx(c["psi"] + 20) and ov["m"] == pytest.approx(c["m2"] + 6)
    assert ov["td"] <= ge.TD_RANGE[1]
    assert ge.action_to_override(5 * np.ones(6), "CINCH") == ov             # out-of-range actions are clipped
    low = ge.action_to_override(-np.ones(6), "SQUEEZE")
    assert low["cr"] >= 0.0 and low["td"] >= 0.0


# ------------------------------------------------------------------ physics tests
@sim
def test_reference_baseline():
    """CMA-tuned settings on the dx=dy=yaw=0 start lift ~9.4 cm (dev/feas3.py and the handoff: 9.36 cm)."""
    log, dec = rollout.run(REF, rollout.Scripted(rollout.CMA_TUNED, "cma"), camera_verify=False)
    assert log["label"] == "lifted"
    assert log["final_lift_cm"] == pytest.approx(9.36, abs=0.3)
    assert len(dec) == len(rollout.DECISION_PHASES)


@sim
def test_zero_action_matches_scripted():
    """Sending zero residuals through the override path must reproduce the scripted run exactly."""
    ref, _ = rollout.run(REF, rollout.Scripted(rollout.CMA_TUNED, "cma"), camera_verify=False)
    env = ge.GrabEnv(starts=[REF])
    obs, info = env.reset(seed=0)
    assert obs.shape == (ge.OBS_DIM,) and info["phase"] == "REACH"
    n, done = 0, False
    while not done:
        obs, r, done, trunc, info = env.step(np.zeros(6, np.float32))
        n += 1
    env.close()
    log = info["log"]
    assert n == 5 and info["decisions"] == 5
    for k in ("final_lift_cm", "final_up", "peak_lift_cm", "slide_cm", "label"):
        assert log[k] == ref[k], k
    assert r == pytest.approx(ge.reward_from_log(ref))


@sim
def test_privileged_features_present():
    env = ge.GrabEnv(starts=[REF])
    obs, _ = env.reset(seed=0)
    priv = obs[ge.ACTOR_DIM:]
    assert abs(priv[0]) < 0.2                      # box on the floor at REACH: lift ~0
    assert priv[1] > 0.95                          # upright
    assert obs[ge.ACTOR_DIM - 1] == 1.0            # camera block's constant bias feature
    env.close()


@sim
def test_check_env_and_random_episode():
    from gymnasium.utils.env_checker import check_env
    env = ge.GrabEnv(split="train")
    check_env(env, skip_render_check=True)
    obs, info = env.reset(seed=1)
    done, n = False, 0
    while not done:
        obs, r, done, trunc, info = env.step(env.action_space.sample())
        n += 1
        assert env.observation_space.contains(obs)
    assert 1 <= n <= 5 and info["label"] in rollout.LABELS
    env.close()


@sim
def test_one_live_env_per_process():
    a, b = ge.GrabEnv(starts=[REF]), ge.GrabEnv(starts=[REF])
    a.reset(seed=0)
    with pytest.raises(RuntimeError):
        b.reset(seed=0)
    a.close()
    b.reset(seed=0)                                # fine once a's episode is closed
    b.close()


@sim
def test_subproc_vec_env():
    from stable_baselines3.common.vec_env import SubprocVecEnv
    venv = SubprocVecEnv([ge.make_env(i, starts=[REF]) for i in range(2)], start_method="spawn")
    venv.seed(0)
    obs = venv.reset()
    assert obs.shape == (2, ge.OBS_DIM)
    dones = np.zeros(2, bool)
    for _ in range(5):
        obs, rew, d, infos = venv.step(np.zeros((2, 6), np.float32))
        dones |= d
    assert dones.all()
    venv.close()
