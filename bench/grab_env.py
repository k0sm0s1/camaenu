"""TEST-ONLY (training reads ground truth). Gymnasium env for a residual grab policy.

One episode = one grab from a saved start state (bench/starts, made by make_starts.py).
One env step = one decision phase: REACH, SQUEEZE, CINCH, DROPUP, LEGS (at most 5 steps;
fewer if the box is already flat on the floor during the lift and the rollout stops early).

Why decisions at phase boundaries and not every 0.1 s: there is no GPU, and software EGL
rendering runs at ~6 fps at 160x120, so per-tick camera decisions would make training take
days. Phase-level decisions cost ~4-5 s of wall time per episode.

Observation  Box(22) = [16 camera-only features | 6 privileged ground-truth features]
    obs[:ACTOR_DIM]  rollout.camera_obs(): what the robot itself could know. The ACTOR must
                     only ever read this slice (see train_ppo.py's asymmetric policy).
    obs[ACTOR_DIM:]  rollout.privileged_obs(): box lift, uprightness, true box x/y in the torso
                     frame, number and mean index of trunk segments touching the box. For the
                     CRITIC during training only. At evaluation the benchmark fills them with 0.
Action       Box(6) in [-1, 1]: offsets from the CMA-tuned settings, scaled by ACTION_SCALE:
                     nk (neck, deg), tp (trunk bend, deg), td (trunk extension, m),
                     cr (crouch, m), m (cable pull of the current phase's cable mode, N),
                     psi (cable curl direction, deg).
             Each decision sets absolute targets = CMA_TUNED + scaled offset for this phase and
             all later ones (offsets do not accumulate across decisions). The m offset has no
             effect at REACH (no cable pull in that phase); later cable modes are kept >= the
             new pull, capped at the 30 N cable limit.
Reward       Terminal only (gamma = 1): lift_cm / 10 clipped to [0, 1.2] if the box ends upright
             (cos tilt >= 0.70), +0.5 if the outcome label is 'lifted', -0.5 if 'toppled'.
             It counts height while upright, never contact (the README's reward-hacking lesson).
             With GRAB_CARRY=1 (v3), every lifted box is then carried blind (carry_shake.py: a
             slow 60-180 deg turn, a 1-2 m drive, a second turn, a stop) and the reward gets
             +CARRY_BONUS if it is still held, -CARRY_PENALTY if it fell out. A grab that lifts
             high but slips in the carry is worth less than one that lifts a little less and holds.

The rollout uses module-global MuJoCo state, so there can be only one live GrabEnv per process:
vectorise with SubprocVecEnv (start_method="spawn"), not DummyVecEnv with more than one env.

    from grab_env import GrabEnv
    env = GrabEnv(split="train")                      # both tiers' train starts
    obs, info = env.reset(seed=0)
    obs, r, terminated, truncated, info = env.step(env.action_space.sample())
"""
import json
import os
import sys
import warnings

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("VISION_FRAME", "160x120")

import gymnasium as gym                            # noqa: E402
import numpy as np                                 # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rollout                                     # noqa: E402

STARTS_DIR = os.path.join(HERE, "starts")
ACTOR_DIM = rollout.OBS_DIM                        # 16 camera-only features
PRIV_DIM = rollout.PRIV_DIM                        # 6 privileged features
OBS_DIM = ACTOR_DIM + PRIV_DIM
OBS_CLIP = 10.0

ACTION_KEYS = ("nk", "tp", "td", "cr", "m", "psi")
ACTION_SCALE = dict(nk=8.0, tp=10.0, td=0.03, cr=0.03, m=6.0, psi=20.0)
TD_RANGE = (0.0, 0.12)                             # trunk extension actuator range (m)


def action_to_override(action, phase, base=None):
    """Scaled residual action -> absolute overrides for rollout._apply()."""
    base = rollout.CMA_TUNED if base is None else base
    a = np.clip(np.asarray(action, dtype=np.float64).reshape(-1), -1.0, 1.0)
    if a.shape != (len(ACTION_KEYS),):
        raise ValueError(f"action must have {len(ACTION_KEYS)} values, got shape {a.shape}")
    off = {k: float(a[i]) * ACTION_SCALE[k] for i, k in enumerate(ACTION_KEYS)}
    ov = dict(nk=base["nk"] + off["nk"], tp=base["tp"] + off["tp"],
              td=float(np.clip(base["td"] + off["td"], *TD_RANGE)),
              cr=max(0.0, base["cr"] + off["cr"]), psi=base["psi"] + off["psi"])
    mode = rollout.MODE_OF.get(phase)
    if mode:                                       # REACH has no cable pull: m is ignored there
        ov["m"] = float(np.clip(base[rollout.M_KEY[mode]] + off["m"], 0.0, rollout.core.CABLE_MAX_N))
    return ov


CARRY = os.environ.get("GRAB_CARRY", "0") != "0"
CARRY_BONUS = float(os.environ.get("GRAB_CARRY_BONUS", "1.0"))
CARRY_PENALTY = float(os.environ.get("GRAB_CARRY_PENALTY", "1.0"))


def reward_from_log(log):
    """Terminal reward from a rollout log (ground truth; training only)."""
    r = float(np.clip(log["final_lift_cm"] / 10.0, 0.0, 1.2)) if log["final_up"] >= rollout.UPRIGHT_MIN else 0.0
    if log["label"] == "lifted":
        r += 0.5
    elif log["label"] == "toppled":
        r -= 0.5
    if "carry_held" in log and log["label"] == "lifted":
        r += CARRY_BONUS if log["carry_held"] else -CARRY_PENALTY
    return r


def load_starts(split="train", tiers=("nominal", "perturbed"), starts_dir=STARTS_DIR):
    """Paths of the saved starts in a split/tier set, from manifest.json (sorted, so reproducible)."""
    man_path = os.path.join(starts_dir, "manifest.json")
    with open(man_path) as f:
        man = json.load(f)
    import mujoco
    if man.get("mujoco") and man["mujoco"] != mujoco.__version__:
        warnings.warn(f"start states were made with MuJoCo {man['mujoco']}, running {mujoco.__version__}: "
                      "physics snapshots may not replay identically")
    if man.get("vision_frame") and man["vision_frame"] != os.environ.get("VISION_FRAME"):
        warnings.warn(f"start states were made with VISION_FRAME={man['vision_frame']}, "
                      f"running {os.environ.get('VISION_FRAME')}")
    paths = [os.path.join(starts_dir, r["name"] + ".npz") for r in man["starts"]
             if r.get("ok") and r["split"] == split and r["tier"] in tiers]
    if not paths:
        raise FileNotFoundError(f"no '{split}' starts for tiers {tiers} in {man_path}")
    return sorted(paths)


class GrabEnv(gym.Env):
    """Residual phase-level grab policy env. See the module docstring."""

    metadata = {"render_modes": []}
    _live = None                                   # the one env in this process with an episode running

    def __init__(self, starts=None, split="train", tiers=("nominal", "perturbed"), base=None,
                 camera_verify=False, early_stop=True, starts_dir=STARTS_DIR):
        super().__init__()
        self.starts = list(starts) if starts is not None else load_starts(split, tiers, starts_dir)
        self.base = dict(rollout.CMA_TUNED if base is None else base)
        self.camera_verify, self.early_stop = camera_verify, early_stop
        self.observation_space = gym.spaces.Box(-OBS_CLIP, OBS_CLIP, (OBS_DIM,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (len(ACTION_KEYS),), np.float32)
        self._gen = None
        self._phase = None
        self._obs = np.zeros(OBS_DIM, np.float32)
        self._start = None
        self._steps = 0

    # -- helpers
    def _pack(self, obs, priv):
        o = np.concatenate([obs, priv if priv is not None else np.zeros(PRIV_DIM, np.float32)])
        return np.clip(o, -OBS_CLIP, OBS_CLIP).astype(np.float32)

    def _close_episode(self):
        if self._gen is not None:
            self._gen.close()
            self._gen = None
        if GrabEnv._live is self:
            GrabEnv._live = None

    # -- gymnasium API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._close_episode()
        if GrabEnv._live is not None:
            raise RuntimeError("another GrabEnv in this process has an episode running; the simulator is "
                               "module-global, so use one GrabEnv per process (SubprocVecEnv)")
        options = options or {}
        self._start = options.get("start") or self.starts[int(self.np_random.integers(len(self.starts)))]
        self._gen = rollout.episode(self._start, self.base, camera_verify=self.camera_verify,
                                    early_stop=self.early_stop, want_priv=True)
        GrabEnv._live = self
        self._phase, obs, priv = next(self._gen)
        self._obs = self._pack(obs, priv)
        self._steps = 0
        return self._obs.copy(), dict(start=os.path.basename(self._start), phase=self._phase)

    def step(self, action):
        if self._gen is None:
            raise RuntimeError("call reset() before step()")
        ov = action_to_override(action, self._phase, self.base)
        self._steps += 1
        try:
            self._phase, obs, priv = self._gen.send(ov)
        except StopIteration as stop:
            log = stop.value
            if CARRY and log["label"] == "lifted":
                import carry_shake
                _, cinfo = carry_shake.shake(rollout.LAST_WRAP, self.np_random)
                log.update(cinfo)
            self._gen = None
            if GrabEnv._live is self:
                GrabEnv._live = None
            info = dict(start=os.path.basename(self._start), log=log, label=log["label"],
                        success=log["success"], decisions=self._steps)
            return self._obs.copy(), reward_from_log(log), True, False, info
        self._obs = self._pack(obs, priv)
        return self._obs.copy(), 0.0, False, False, dict(start=os.path.basename(self._start), phase=self._phase)

    def close(self):
        self._close_episode()


def make_env(rank=0, seed=0, **kwargs):
    """Factory for SubprocVecEnv: SubprocVecEnv([make_env(i) for i in range(2)], start_method="spawn")."""
    def _init():
        env = GrabEnv(**kwargs)
        env.action_space.seed(seed + rank)        # episode seeding: pass seed to the VecEnv / first reset
        return env
    return _init


gym.register(id="CamaenuGrab-v0", entry_point="grab_env:GrabEnv")
