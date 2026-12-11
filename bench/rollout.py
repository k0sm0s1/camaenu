"""TEST-ONLY. One grab rollout from a saved start state, for any controller.

A controller is anything with:
    reset(start_info)                         called once before REACH
    decide(phase, obs) -> dict | None         called at each decision phase with camera-only
                                              observations; returns overrides for the upcoming
                                              phases (keys: nk, tp, td, cr, m, psi) or None
Ground truth is read here only to LOG and SCORE the run (never handed to the controller).
The robot's own camera success check (the stack's VERIFY) is also run, so the benchmark can
report how often the robot's self-assessment disagrees with ground truth.
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in ("sim", "dev"):
    sys.path.insert(0, os.path.join(HERE, "..", _p))

import mujoco                                     # noqa: E402
import quadruped_grasp_core as core               # noqa: E402
import grasp_sequence as gs                       # noqa: E402
import wheel_drive                                # noqa: E402
import vision                                     # noqa: E402
import ground_truth_eval as gt                    # noqa: E402

model, data = core.model, core.data
CUBE0 = 0.1005                                    # box centre height when standing on the floor
DT = model.opt.timestep
LOG_EVERY = 50                                    # ticks between ground-truth log samples (0.1 s)

# Phase list is the one the stack runs after TURN (WRAP_ADV off). Cable mode per phase:
#   NONE / SQ (squeeze) / CI (cinch) / LI (lift). Durations of the fixed phases match grasp_sequence.
PHASES = [("REACH", "t_reach", "NONE", True), ("SQUEEZE", 1.5, "SQ", True), ("SETTLE1", 1.0, "SQ", True),
          ("CINCH", 2.5, "CI", True), ("HOLD", 0.8, "CI", True), ("DROPUP", "t_up", "LI", False),
          ("HOLD2", 1.0, "LI", False), ("LEGS", "t_legs", "LI", None), ("CARRY", 2.0, "LI", None)]
# third field: trunk extension kept (True) or retracted to 0 (False); crouch kept (True/False) or 0 (None)
DECISION_PHASES = ("REACH", "SQUEEZE", "CINCH", "DROPUP", "LEGS")
MODE_OF = {"SQUEEZE": "SQ", "CINCH": "CI", "DROPUP": "LI", "LEGS": "LI"}
M_KEY = {"SQ": "m1", "CI": "m2", "LI": "m3"}

# The two scripted settings the README compares
PRE_SEARCH = dict(nk=30.93, tp=-76.92, td=0.0956, cr=0.0704, t_reach=4.0, m1=10.59, m2=17.502, m3=30.0,
                  psi=59.94, t_up=5.57, t_legs=4.09)
CMA_TUNED = {k: float(gs._DEFAULTS[k]) for k in PRE_SEARCH}


def _sequence(p):
    """grasp_sequence-format phase list from parameter dict p."""
    seq = []
    for name, dur, mode, keep in PHASES:
        d = p[dur] if isinstance(dur, str) else dur
        td = p["td"] if keep else 0.0
        cr = 0.0 if keep is None else p["cr"]
        seq.append((name, d, p["nk"], p["tp"], td, mode, cr))
    return seq


def restore(path):
    S = np.load(path)
    mujoco.mj_resetData(model, data)
    data.qpos[:] = S["qpos"]; data.qvel[:] = S["qvel"]; data.ctrl[:] = S["ctrl"]
    if model.na:
        data.act[:] = S["act"]
    data.qacc_warmstart[:] = S["warm"]; data.time = float(S["time"])
    if model.nmocap:
        # pick-and-place pads: where the start put them; older (v2) starts have none -> hidden below the floor
        data.mocap_pos[:] = S["mocap"] if "mocap" in S else np.array([0.0, 0.0, -1.0])
    mujoco.mj_forward(model, data)
    core.current[:] = list(S["cur"])
    return S


# ---------------------------------------------------------------- camera-only observation
OBS_DIM = 16


def camera_obs(phase_idx, ref_est):
    """Camera-derived features only (chest_cam metric estimate + chest/tip blob image cues)."""
    blobs, est = vision.see(("chest_cam",))
    cb = blobs.get("chest_cam")
    tb = vision.tip_view()
    o = np.zeros(OBS_DIM, np.float32)
    if est is not None:
        o[0], o[1], o[2] = 1.0, (est.x - 0.45) / 0.1, est.y / 0.1
    if cb is not None:
        o[3], o[4], o[5], o[6] = 1.0, cb.x_norm, cb.y_norm, min(cb.fill * 20, 3.0)
        o[7] = (cb.v1 - cb.v0 + 1) / max(1, cb.u1 - cb.u0 + 1) / 5.0      # tall thin = upright
    if tb is not None:
        o[8], o[9], o[10], o[11] = 1.0, tb.x_norm, tb.y_norm, min(tb.fill * 5, 3.0)
    if ref_est is not None and phase_idx >= 3:
        lift = vision.visual_lift(ref_est, blobs)
        if lift is not None:
            o[12] = 1.0; o[13] = lift / 0.05
    o[14] = phase_idx / 4.0                                                 # which decision point
    o[15] = 1.0
    return o


# ---------------------------------------------------------------- ground truth (dev only)
_TRUNK_BODIES = {model.body(f"t1_u{i:02d}").id: i for i in range(1, 22)}


def _box_truth():
    z = float(data.xpos[gt.CUBE][2]); up = float(data.xmat[gt.CUBE].reshape(3, 3)[2, 2])
    return z, up, data.xpos[gt.CUBE][:2].copy()


def _grip_segments():
    segs = set()
    for c in data.contact[:data.ncon]:
        b1, b2 = model.geom_bodyid[c.geom1], model.geom_bodyid[c.geom2]
        if gt.CUBE in (b1, b2):
            other = b2 if b1 == gt.CUBE else b1
            if other in _TRUNK_BODIES:
                segs.add(_TRUNK_BODIES[other])
    return sorted(segs)


def privileged_obs():
    """Ground-truth features for the asymmetric critic during training ONLY."""
    z, up, _ = _box_truth()
    tr = gt.truth_in_torso()
    segs = _grip_segments()
    return np.array([(z - CUBE0) / 0.05, up, (tr[0] - 0.45) / 0.1, tr[1] / 0.1, len(segs) / 5.0,
                     (np.mean(segs) / 21.0) if segs else 0.0], np.float32)


PRIV_DIM = 6
LAST_WRAP = None                                  # the BoxWrap of the most recent episode (holding pose)


# ---------------------------------------------------------------- classifier
LIFT_MIN_CM = 3.0
UPRIGHT_MIN = 0.70        # cos(tilt): 0.70 ~ 45 deg. The README counts a ~30 deg tilt as a lift.


def classify(log):
    """Ground-truth outcome label from a rollout log. Success = 'lifted'."""
    lift = log["final_lift_cm"]; up = log["final_up"]; peak = log["peak_lift_cm"]
    if lift >= LIFT_MIN_CM and up >= UPRIGHT_MIN:
        return "lifted"
    if lift >= LIFT_MIN_CM:
        return "lifted_tilted"
    if peak >= LIFT_MIN_CM:
        return "dropped"
    if up < 0.5:
        return "toppled"
    if log["slide_cm"] > 5.0:
        return "pushed"
    return "missed"


LABELS = ("lifted", "lifted_tilted", "dropped", "toppled", "pushed", "missed")


# ---------------------------------------------------------------- rollout
def episode(start_path, params=None, camera_verify=True, early_stop=True, want_priv=False, tick=None):
    """One grab as a generator, one step per decision phase.

    Yields (phase, camera_obs, priv_obs_or_None) when a phase in DECISION_PHASES begins and
    receives the overrides for it (a dict {nk,tp,td,cr,m,psi} of absolute values, or None).
    The final log dict is the generator's return value (StopIteration.value). The episode can end
    before all five decisions if early_stop fires (box flat on the floor during the lift).

    tick, if given, is called after every physics step (used by watch.py to drive the viewer).
    Uses the module-global MuJoCo model/data and grasp_sequence state: one live episode per process.
    """
    restore(start_path)
    p = dict(CMA_TUNED)
    p.update(params or {})
    gs.STEP_PHASES.clear()
    gs.SEQUENCE[:] = _sequence(p)
    gs.M_SQUEEZE, gs.M_CINCH, gs.M_LIFT = p["m1"], p["m2"], p["m3"]
    wrap = gs.BoxWrap(verbose=False); wrap.start(p["psi"])
    z0, up0, xy0 = _box_truth()
    # the stack's ref estimate: chest_cam look before anything moves (box still on the floor)
    _, ref_est = vision.see(("chest_cam",))

    applied = []
    seen = set(); n = 0; peak = -99.0; min_up = 1.0; seg_cinch = []
    while wrap.state == "running":
        ph = wrap.phase
        if ph not in seen:
            seen.add(ph)
            if ph == "HOLD":
                seg_cinch = _grip_segments()
            if ph in DECISION_PHASES:
                k = DECISION_PHASES.index(ph)
                obs = camera_obs(k, ref_est)
                priv = privileged_obs() if want_priv else None
                ov = yield ph, obs, priv
                if ov:
                    applied.append((ph, dict(ov)))
                    _apply(wrap, ph, p, ov)
        core.apply_wheels(wheel_drive.wheel_targets(0.0, 0.0))      # as the stack does during the wrap
        wrap.step(DT); mujoco.mj_step(model, data); n += 1
        if tick:
            tick()
        if n % LOG_EVERY == 0:
            z, up, _ = _box_truth()
            min_up = min(min_up, up)
            if up > UPRIGHT_MIN:
                peak = max(peak, (z - CUBE0) * 100)
            if not np.isfinite(z):
                break
            # early stop: box flat on the floor and nothing left that can pick it up
            if early_stop and up < 0.2 and z < 0.03 and wrap.phase in ("DROPUP", "HOLD2", "LEGS", "CARRY"):
                break
    global LAST_WRAP
    LAST_WRAP = wrap                                # pick-and-place continues from the holding pose
    z, up, xy = _box_truth()
    log = dict(final_lift_cm=round((z - CUBE0) * 100, 2), final_up=round(up, 3), min_up=round(min_up, 3),
               peak_lift_cm=round(max(peak, (z - CUBE0) * 100 if up > UPRIGHT_MIN else peak), 2),
               slide_cm=round(float(np.linalg.norm(xy - xy0)) * 100, 1),
               grip_segments_at_cinch=seg_cinch, grip_segments_end=_grip_segments(),
               sim_s=round(n * DT, 2), overrides=applied)
    log["label"] = classify(log)
    log["success"] = log["label"] == "lifted"
    if camera_verify:
        log["camera_says_lifted"] = _camera_verify(wrap, ref_est, tick=tick)
    return log


def run(start_path, controller, start_info=None, camera_verify=True, early_stop=True, want_priv=False, tick=None):
    """Drives episode() with a controller. Returns (log dict, list of (obs, priv) at each decision)."""
    params = controller.reset(start_info or {}) or {}
    gen = episode(start_path, params, camera_verify=camera_verify, early_stop=early_stop, want_priv=want_priv,
                  tick=tick)
    decisions = []
    try:
        ph, obs, priv = next(gen)
        while True:
            decisions.append((obs, priv))
            ph, obs, priv = gen.send(controller.decide(ph, obs))
    except StopIteration as stop:
        return stop.value, decisions


def _apply(wrap, ph, p, ov):
    """Overrides take effect from this phase onward (targets of this and later phases)."""
    for k in ("nk", "tp", "td", "cr"):
        if k in ov:
            p[k] = float(ov[k])
    if "psi" in ov:
        p["psi"] = float(ov["psi"])
    mode = MODE_OF.get(ph)
    if "m" in ov and mode:
        # the cable pull of this phase's mode and every later mode
        for mm in ("SQ", "CI", "LI")[("SQ", "CI", "LI").index(mode):]:
            p[M_KEY[mm]] = float(np.clip(ov["m"] if mm == mode else max(p[M_KEY[mm]], ov["m"]), 0, core.CABLE_MAX_N))
    seq = _sequence(p)
    i = wrap.phase_i
    gs.SEQUENCE[i:] = seq[i:]
    for mm in ("SQ", "CI", "LI"):
        wrap._cable_by_mode[mm] = gs.cable_vec(p["psi"], p[M_KEY[mm]])
    # phase already started: restart its interpolation from where it is now (no jump)
    wrap.phase_t = 0.0


def _camera_verify(wrap, ref_est, ticks=800, every=100, tick=None):
    """The stack's own VERIFY: median of chest_cam visual-lift looks while holding."""
    if ref_est is None:
        return None
    lifts = []
    for n in range(ticks):
        core.apply_wheels(wheel_drive.wheel_targets(0.0, 0.0))
        wrap.step(DT); mujoco.mj_step(model, data)
        if tick:
            tick()
        if n >= 250 and n % every == 0:
            l = vision.visual_lift(ref_est)
            if l is not None:
                lifts.append(l)
    return bool(lifts) and float(np.median(lifts)) >= 0.01


class Scripted:
    """Fixed open-loop settings (no decisions)."""

    def __init__(self, params, name):
        self.params, self.name = dict(params), name

    def reset(self, info):
        return self.params

    def decide(self, phase, obs):
        return None
