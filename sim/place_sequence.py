"""Put the held box down (pick-and-place, step 3).

The lift is undone in reverse: from the CARRY pose (legs straight, trunk tip raised, lift tension on
the cables) the legs crouch and the trunk tip goes back down, which lowers the box to the floor; then
the cables let go slowly so the coil opens instead of flinging the box; then the trunk tip comes up and
the robot backs away by time, leaving the box where it was put down.

Own commands only (no sensing is needed to put it down); dev/carry_test.py checks the result with
ground truth and sim/vision.py can check it with the cameras (the box is seen on the pad, apart from
the trunk, after the robot has backed off).

    pl = PlaceBox(wrap)   # wrap = the BoxWrap that is holding the box
    pl.start()
    while pl.active: pl.step(dt); mujoco.mj_step(...)
"""
import math
import os

import numpy as np

import quadruped_grasp_core as core
import grasp_sequence as gs
import wheel_drive

_E = lambda k, v: float(os.environ.get("PLACE_" + k, v))
T_LOWER = _E("T_LOWER", 4.0)        # s: legs crouch + trunk tip down (reverse of LEGS and DROPUP)
T_RELEASE = _E("T_RELEASE", 2.5)    # s: cables ramp to zero
T_SETTLE = _E("T_SETTLE", 0.8)      # s: let the coil open with the box resting on the floor
T_LIFT = _E("T_LIFT", 1.5)          # s: trunk tip back up, clear of the box
T_BACK = _E("T_BACK", 3.0)          # s: back away
V_BACK = _E("V_BACK", 0.5)          # wheel command while backing away (0.258 m/s per unit)

CR_DOWN = _E("CR_DOWN", 0.12)      # m: crouch deeper than at the grab (the box slides down the coil while carried)
TD_DOWN = _E("TD_DOWN", 0.12)      # m: trunk tip all the way down (actuator max)
NK_UP = _E("NK_UP", 0.0)           # deg: neck raised to lift the open coil off the box before backing away

# Putting the box down moves it in the robot's frame: the coil swings it back and left as the legs
# crouch, and the 20 cm stick (held ~28 deg off vertical) then falls over the same way. The carry
# therefore parks with the pad centre at the held box + this shift, so the box comes to rest on the
# centre. Calibrated with ground truth (dev only) on the 40 pick-and-place TRAIN starts: the first
# guess (-0.12, +0.09) left the box at (-3.9, -5.1) cm from the centre (sd 2.9, 3.2 cm, 23 put-downs).
# The shift depends on how the box is held, so it is calibrated per grab controller: the learned
# grab (PPO) lifts higher and the box falls further forward-left. PPO value from its first 34
# put-downs with the CMA shift, which left the box (+3.2, +4.9) cm from the centre.
SHIFTS = {"cma": (-0.159, 0.039), "ppo": (-0.127, 0.088),
          # carry-trained policy (bench/checkpoints/ppo_carry3_80000.zip): set on its 35 train
          # put-downs with the "ppo" shift, which left the box (+2.0, +2.3) cm from the centre
          "ppo_carry3": (-0.107, 0.111)}
SHIFT_X, SHIFT_Y = SHIFTS["cma"]


def use_grab(name):
    """Select the put-down shift for a grab controller ('cma' or 'ppo:...'); PLACE_SHIFT_X/Y override."""
    global SHIFT_X, SHIFT_Y
    key = "cma" if not name.startswith("ppo") else ("ppo_carry3" if "carry3" in name else "ppo")
    SHIFT_X, SHIFT_Y = SHIFTS[key]
    SHIFT_X = _E("SHIFT_X", SHIFT_X)
    SHIFT_Y = _E("SHIFT_Y", SHIFT_Y)
    return SHIFT_X, SHIFT_Y


use_grab("cma")


def aim():
    import carry_drive
    return carry_drive.HOLD_X + SHIFT_X, carry_drive.HOLD_Y + SHIFT_Y


# (name, duration, neck deg, trunk pitch deg, trunk-tip TD m, cable fraction of the lift tension, crouch m,
#  wheel command); None = keep the previous value
SEQUENCE = [
    ("LOWER",   T_LOWER,   None,  None, TD_DOWN, 1.0, CR_DOWN, 0.0),
    ("RELEASE", T_RELEASE, None,  None, TD_DOWN, 0.0, CR_DOWN, 0.0),
    ("SETTLE",  T_SETTLE,  None,  None, TD_DOWN, 0.0, CR_DOWN, 0.0),
    ("LIFT",    T_LIFT,    NK_UP, None, 0.0,     0.0, gs.CROUCH_M, 0.0),
    ("BACK",    T_BACK,    NK_UP, None, 0.0,     0.0, 0.0,     -V_BACK),
    ("STAND",   1.5,       0.0,   0.0,  0.0,     0.0, 0.0,     0.0),
]


class PlaceBox:
    def __init__(self, wrap, verbose=False):
        self.wrap, self.verbose = wrap, verbose
        self.state, self.reason = "idle", ""
        self.i, self.phase_t, self.t = 0, 0.0, 0.0

    @property
    def phase(self):
        return SEQUENCE[min(self.i, len(SEQUENCE) - 1)][0]

    @property
    def active(self):
        return self.state == "running"

    def start(self):
        nk, tp, td, cb, cr = self.wrap.prev          # the pose the wrap is holding (CARRY)
        self.cb_lift = np.array(cb, float)
        self.prev = (nk, tp, td, 1.0, cr)
        self.wrap.state = "idle"                     # we drive the trunk and legs from here on
        self.state, self.i, self.phase_t = "running", 0, 0.0
        self._log(f"start, phase {self.phase}")

    def _log(self, msg):
        if self.verbose:
            print(f"[PLACE] t={self.t:5.1f} {msg}", flush=True)

    def step(self, dt):
        if self.state != "running":
            return
        self.t += dt
        self.phase_t += dt
        name, dur, *target, wheels = SEQUENCE[self.i]
        f = min(1.0, self.phase_t / dur)
        f = 0.5 - 0.5 * math.cos(math.pi * f)
        target = [p if t is None else t for t, p in zip(target, self.prev)]
        cur_nk, cur_tp, cur_td, cur_cf, cur_cr = [p + (t - p) * f for t, p in zip(target, self.prev)]

        data, model = core.data, core.model
        core.apply_neck(math.radians(cur_nk))
        data.ctrl[gs.TP_ACT] = float(np.clip(math.radians(cur_tp), *model.actuator_ctrlrange[gs.TP_ACT]))
        data.ctrl[gs.TD_ACT] = float(np.clip(cur_td, *model.actuator_ctrlrange[gs.TD_ACT]))
        cb = self.cb_lift * cur_cf
        for k in range(3):
            data.ctrl[core.T[k]] = cb[k]
            core.current[k] = cb[k]
        legs = {}
        for leg in gs.walk_gait.LEGS:
            h, kn = gs.leg_ik.solve_ik(gs.walk_gait.STANCE_X + gs.walk_gait.X_OFFSET,
                                       gs.walk_gait.STANCE_Z + cur_cr, guess=self.wrap.leg_guess[leg])
            self.wrap.leg_guess[leg] = (h, kn)
            legs[leg] = (0.0, h, kn)
        core.apply_legs(legs)
        core.apply_wheels(wheel_drive.wheel_targets(wheels, 0.0))

        if self.phase_t >= dur:
            self.prev = tuple(target)
            self.i += 1
            self.phase_t = 0.0
            if self.i >= len(SEQUENCE):
                core.apply_wheels(wheel_drive.wheel_targets(0.0, 0.0))
                self.state, self.reason = "done", "box put down, robot backed away"
                self._log(self.reason)
            else:
                self._log(f"phase {self.phase}")
