"""TEST-ONLY (scores with ground truth). Does the grab still hold the box after a carry?

v3 found that a grab trained only to lift can lose the box once the robot turns and drives:
the learned grab lifted 8 more test boxes than CMA but dropped 11 while carrying (CMA: 3).
This replays what the carry does to the box, blind and cheap (no camera rendering): a slow
turn at the carry rate in a random direction, a straight drive, a second shorter turn, then
a stop, with the wrap holding the box as in dev/carry_test.py. Used as a training reward
(grab_env.py with GRAB_CARRY=1) and to choose checkpoints (select_carry.py).

    log = rollout.run(...); held, info = shake(rollout.LAST_WRAP, rng)
"""
import math

import numpy as np

import rollout

core = rollout.core
SPIN = 0.2                     # carry_drive.SPIN: the turn rate that keeps the box in the coil
YAW_RATE = math.radians(5.07)  # carry_drive.YAW_RATE: what SPIN turns at, measured
V_DRIVE = 0.5                  # carry_drive.V_DRIVE
SPEED = 0.258 * V_DRIVE        # m/s
LIFT_MIN_CM = 3.0


def _held():
    d = rollout.data
    z = d.xpos[rollout.gt.CUBE][2]
    up = d.xmat[rollout.gt.CUBE].reshape(3, 3)[2, 2]
    lift = (z - rollout.CUBE0) * 100
    return lift >= LIFT_MIN_CM and up >= rollout.UPRIGHT_MIN, lift, up


def plan(rng):
    """A random carry: (kind, seconds, sign) segments. Turns of 60-180 deg then 0-45 deg, a 1-2 m drive."""
    s1 = 1.0 if rng.random() < 0.5 else -1.0
    a1 = math.radians(rng.uniform(60.0, 180.0))
    a2 = math.radians(rng.uniform(0.0, 45.0))
    dist = rng.uniform(1.0, 2.0)
    return [("turn", a1 / YAW_RATE, s1), ("drive", dist / SPEED, 1.0),
            ("turn", a2 / YAW_RATE, -s1 if rng.random() < 0.5 else s1), ("stop", 1.0, 0.0)]


def shake(wrap, rng, segments=None):
    """Run the carry from the current state. Returns (held at the end, info)."""
    import mujoco
    import wheel_drive
    m, d = rollout.model, rollout.data
    dt = m.opt.timestep
    segments = segments or plan(rng)
    t, drop_t, min_lift = 0.0, None, 99.0
    for kind, secs, sign in segments:
        for _ in range(int(secs / dt)):
            wrap.step(dt)
            if kind == "turn":
                core.apply_wheels(wheel_drive.spin_targets(sign * SPIN))
            else:
                core.apply_wheels(wheel_drive.wheel_targets(V_DRIVE if kind == "drive" else 0.0, 0.0))
            mujoco.mj_step(m, d)
            t += dt
            if int(t / dt) % 100 == 0:
                ok, lift, _ = _held()
                min_lift = min(min_lift, lift)
                if not ok and drop_t is None:
                    drop_t = round(t, 1)
    held, lift, up = _held()
    return bool(held), dict(carry_s=round(t, 1), carry_drop_t=drop_t, carry_end_lift_cm=round(lift, 1),
                            carry_min_lift_cm=round(min_lift, 1), carry_held=bool(held))
