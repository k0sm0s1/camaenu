"""Tests for the asymmetric policy and the PPO controller (the policy tests need no physics)."""
import glob
import os
import shutil
import subprocess
import sys

import gymnasium as gym
import numpy as np
import pytest
import torch as th

BENCH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BENCH)
import asym_policy                                 # noqa: E402
from stable_baselines3 import PPO                  # noqa: E402


class _Stub(gym.Env):
    """Same spaces as GrabEnv, no simulator."""
    observation_space = gym.spaces.Box(-10, 10, (22,), np.float32)
    action_space = gym.spaces.Box(-1, 1, (6,), np.float32)

    def reset(self, *, seed=None, options=None):
        return np.zeros(22, np.float32), {}

    def step(self, a):
        return np.zeros(22, np.float32), 0.0, True, False, {}


def _model():
    return PPO(asym_policy.AsymmetricPolicy, _Stub(), n_steps=8, batch_size=8, device="cpu", seed=0,
               policy_kwargs=dict(log_std_init=-1.0))


def test_actor_dim_matches_env():
    import grab_env
    assert asym_policy.ACTOR_DIM == grab_env.ACTOR_DIM and grab_env.OBS_DIM == 22


def test_actor_ignores_privileged_features_critic_uses_them():
    pol = _model().policy
    # make the weights non-trivial so a leak would show
    for p in pol.parameters():
        p.data.normal_(0, 0.5)
    rng = np.random.default_rng(0)
    obs = th.as_tensor(rng.normal(size=(8, 22)), dtype=th.float32)
    zeroed = obs.clone(); zeroed[:, 16:] = 0
    other = obs.clone(); other[:, 16:] = th.as_tensor(rng.normal(size=(8, 6)), dtype=th.float32)
    with th.no_grad():
        a = pol._predict(obs, deterministic=True)
        assert th.allclose(a, pol._predict(zeroed, deterministic=True))
        assert th.allclose(a, pol._predict(other, deterministic=True))
        assert not th.allclose(pol.predict_values(obs), pol.predict_values(zeroed))   # critic does read them
    act = pol.camera_only_action(obs[0, :16].numpy())
    assert np.allclose(act, a[0].numpy(), atol=1e-6)


def test_untrained_policy_is_near_zero_residual():
    pol = _model().policy
    obs = th.as_tensor(np.random.default_rng(1).normal(size=(16, 22)), dtype=th.float32)
    with th.no_grad():
        assert pol._predict(obs, deterministic=True).abs().max() < 0.1


def test_save_load_roundtrip(tmp_path):
    m = _model()
    m.save(tmp_path / "p.zip")
    pol = PPO.load(tmp_path / "p.zip", device="cpu").policy
    assert isinstance(pol, asym_policy.AsymmetricPolicy)
    x = np.linspace(-1, 1, 16).astype(np.float32)
    assert np.allclose(pol.camera_only_action(x), m.policy.camera_only_action(x), atol=1e-6)


have_starts = os.path.exists(os.path.join(BENCH, "starts", "manifest.json"))


@pytest.mark.sim
@pytest.mark.skipif(not have_starts, reason="no start states")
def test_train_smoke_and_benchmark_controller():
    """A few PPO updates end to end, then a checkpoint drives one benchmark rollout."""
    run = "_pytest_smoke"
    out = os.path.join(BENCH, "runs", run)
    shutil.rmtree(out, ignore_errors=True)
    try:
        r = subprocess.run([sys.executable, os.path.join(BENCH, "train_ppo.py"), "--run", run, "--steps", "20",
                            "--envs", "2", "--n-steps", "10", "--batch", "20", "--ckpt-every", "10"],
                           capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, r.stderr[-2000:]
        cks = sorted(glob.glob(os.path.join(out, "checkpoints", "*.zip")))
        assert any(c.endswith("ppo_0.zip") for c in cks) and any(c.endswith("ppo_20.zip") for c in cks)
        import benchmark
        specs = benchmark.expand_controllers(f"cma,ppo:{out}/checkpoints/*.zip")
        assert list(specs)[:2] == ["cma", f"ppo:{run}/ppo_0"]
        import rollout
        ref = os.path.join(BENCH, "starts", "reference_test_000.npz")
        log, dec = rollout.run(ref, benchmark.PPOController(specs[f"ppo:{run}/ppo_0"][4:]), camera_verify=False)
        assert len(dec) == 5 and log["label"] in rollout.LABELS
        assert len(log["overrides"]) == 5
    finally:
        shutil.rmtree(out, ignore_errors=True)
