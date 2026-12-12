"""Carry the lifted box to the blue pad (zone B), using cameras only.

Runs after the wrap has lifted the box: the trunk keeps holding its CARRY pose (BoxWrap in its
'holding' state keeps commanding it) while this drives the wheels.

Two facts measured in simulation shape the design (dev/carry_test.py and the notes below):
  * Turning in place shakes the box out of the coil unless it is slow (rate <= 0.2, ~5 deg/s).
  * While carrying, the held box and curled trunk hide the floor straight ahead: at 2-3 m the pad is
    visible only 20-45 deg off the nose (chest camera); from ~1.2 m in, the head cameras see it again,
    accurately (~1 cm) down to ~0.75 m.
So the robot looks, then moves blind over short, measured stretches, using only its own commands:

    search       spin slowly until the pad is seen
    sight        keep turning toward it while it is visible; remember its last clean position
    blind_turn   it vanished into the blind zone: turn the remaining angle by time (YAW_RATE)
    blind_drive  drive straight until the head cameras pick the pad up (or a timeout)
    approach     steer on the head cameras to the checkpoint CHECK_X in front of the pad
    check        square up there (head cameras are accurate at this range)
    creep        drive the last (CHECK_X - HOLD_X) straight, by time (SPEED_PER_UNIT)
    parked       the box is above the pad      failed   pad not found / box no longer seen

Calibration constants (measured once, like the stack's PARK_X): where the held box sits (HOLD_X,
HOLD_Y), the spin rate at SPIN (YAW_RATE) and the forward speed per unit command (SPEED_PER_UNIT).
"""
import math
import os

import numpy as np

import quadruped_grasp_core as core
import wheel_drive
import vision

HOLD_X = float(os.environ.get("CARRY_HOLD_X", 0.450))     # held box centre, torso frame (m): 13 lifts, sd 3 mm
HOLD_Y = float(os.environ.get("CARRY_HOLD_Y", 0.024))
SPIN = float(os.environ.get("CARRY_SPIN", 0.2))           # spin rate while carrying (0.2 = ~5 deg/s).
# Spinning in place scrubs the wheels sideways and shakes the box out gradually: over 60 s with a lifted
# box, rate 0.2 kept 5/5 boxes (~300 deg turned), 0.3 lost 5/5 after 160-244 deg, 0.7 lost them in ~10 s.
YAW_RATE = math.radians(5.07)   # rad/s actually turned at SPIN = 0.2 while carrying (304 deg in 60 s, 5 runs)
SPEED_PER_UNIT = 0.258          # m/s per unit wheel 'direction' while carrying (0.12-0.5 all within 0.4%)
V_DRIVE = float(os.environ.get("CARRY_V", 0.5))
V_CREEP = 0.2
CHECK_X = 0.75                  # m: last camera checkpoint (head cameras accurate to ~1 cm here)
CHECK_TOL_X, CHECK_TOL_Y = 0.02, 0.015
NEAR_X = 1.3                    # m: the head cameras see the pad from here in
HEAD_CAMS = ("trunk_cam", "eye_left", "eye_right")
LOOK_EVERY = 50                 # physics ticks between camera looks (10 Hz)
K_YAW, MAX_TURN = 1.6, 0.4
REAIM = math.radians(12)         # blind drive: a far-camera sighting this far off the nose -> re-aim
SEARCH_TIMEOUT = 85.0           # s (a full turn at SPIN ~ 72 s)
TIMEOUT = 200.0
LOST_PAD_T = 3.0
BOX_LOST_T = 1.5                # s without the red box in the chest/tip cameras -> failed


class CarryToPad:
    def __init__(self, wrap, color="blue", verbose=False, prior=None, aim=None):
        """prior: optional (bearing_rad, range_m) of the pad from the nose, from the look-around made
        before the grab. It sets which way to search (the short way round), and if the pad is
        already about straight ahead (where carrying hides it), the robot drives at it straight away."""
        self.wrap, self.color, self.verbose = wrap, color, verbose
        self.prior = prior
        # where to bring the pad centre in the torso frame: under the held box (default), or offset so
        # that the box lands on the pad centre after it is put down (place_sequence.AIM)
        self.tx, self.ty = (HOLD_X, HOLD_Y) if aim is None else aim
        self.state, self.reason = "idle", ""
        self.t = self.state_t = 0.0
        self._tick = 0
        self.pad = None              # latest pad sighting this look: PadEstimate or None
        self.last_clean = None       # (x, y) of the last unclipped sighting
        self.seen_age = 99.0         # s since the pad was last seen
        self.box_unseen = 0.0
        self.direction = self.turn_bias = self.spin = 0.0
        self.side = 1.0              # turn direction (+1 left)
        self._timer = 0.0
        self._ok = 0
        self.log = []

    def start(self):
        if self.prior is not None and np.isfinite(self.prior[0]):
            # While carrying, the cameras only see the floor out to ~2.6 m and nothing within ~20 deg of
            # the nose, so a zone 3 m away can be invisible from here at every heading. Turn to where
            # the look-around saw it (by time, the short way), then drive at it blind; the cameras take
            # over as soon as it comes into view.
            b, r = self.prior
            self.side = 1.0 if b >= 0 else -1.0
            self._timer, self._range = abs(b) / YAW_RATE, r
            return self._go("blind_turn", f"look-around put the pad {math.degrees(b):+.0f} deg, {r:.1f} m: "
                                          f"turning {'left' if b >= 0 else 'right'} {self._timer:.1f} s by time")
        self._go("search", "carrying; looking for the pad")

    def _go(self, state, why=""):
        self.state, self.state_t = state, 0.0
        if why:
            self.reason = why
        if self.verbose:
            print(f"[CARRY] t={self.t:5.1f} -> {state}: {why}", flush=True)

    @property
    def active(self):
        return self.state not in ("idle", "parked", "failed")

    def fail(self, why):
        self.direction = self.turn_bias = self.spin = 0.0
        self._go("failed", why)

    # ---- perception ----------------------------------------------------------
    def _look(self, dt_look):
        cams = HEAD_CAMS if self.state in ("approach", "check") else vision.FAR_CAMS
        self.pad = vision.see_pad(self.color, cams)
        if self.pad is not None:
            self.seen_age = 0.0
            if not self.pad.clipped:
                self.last_clean = (self.pad.x, self.pad.y)
        else:
            self.seen_age += dt_look
        box_seen = vision.detect("chest_cam") is not None or vision.detect("tip_cam") is not None
        self.box_unseen = 0.0 if box_seen else self.box_unseen + dt_look
        self.log.append((round(self.t, 2), self.state, None if self.pad is None else
                         (round(self.pad.x, 3), round(self.pad.y, 3), self.pad.cam, self.pad.clipped), box_seen))

    def _near_view(self):
        """A head-camera sighting close enough to steer on."""
        return self.pad is not None and self.pad.cam in HEAD_CAMS and self.pad.x < NEAR_X

    # ---- control ---------------------------------------------------------------
    def _decide(self, dt_look):
        if self.box_unseen > BOX_LOST_T:
            return self.fail("box no longer seen in the trunk")
        if self.t > TIMEOUT:
            return self.fail("timeout")
        p = self.pad
        self.direction = self.turn_bias = self.spin = 0.0

        if self.state == "search":
            self.spin = SPIN * self.side
            if p is not None:
                self.side = 1.0 if math.atan2(p.y - self.ty, p.x) >= 0 else -1.0
                return self._go("sight", f"pad seen at x={p.x:.2f} y={p.y:+.2f} ({p.cam})")
            if self.state_t > SEARCH_TIMEOUT:
                return self.fail("pad not found after a full turn")
            return

        if self.state == "sight":
            if self._near_view():
                return self._go("approach", "close enough for the head cameras")
            if p is not None:
                err = math.atan2(p.y - self.ty, p.x)
                self.side = 1.0 if err >= 0 else -1.0
                self.spin = SPIN * self.side
                return
            if self.seen_age < 0.3:                  # brief dropout: keep turning
                self.spin = SPIN * self.side
                return
            if self.last_clean is None:
                return self._go("search", "lost the pad before a clean view")
            x, y = self.last_clean
            remaining = math.atan2(y - self.ty, x)
            self._timer = abs(remaining) / YAW_RATE
            self.side = 1.0 if remaining >= 0 else -1.0
            self._range = math.hypot(x, y)
            return self._go("blind_turn", f"pad entered the blind zone at {math.degrees(remaining):+.1f} deg, "
                                          f"range {self._range:.2f} m: turning {self._timer:.1f} s by time")

        if self.state == "blind_turn":
            if self.state_t >= self._timer:
                self._timer = max(3.0, (self._range - NEAR_X + 0.3) / (SPEED_PER_UNIT * V_DRIVE) * 1.6)
                return self._go("blind_drive", f"facing the pad (by time); driving up to {self._timer:.0f} s")
            self.spin = SPIN * self.side
            return

        if self.state == "blind_drive":
            if self._near_view():
                return self._go("approach", f"head cameras see the pad at x={p.x:.2f} y={p.y:+.2f}")
            if p is not None and not p.clipped and p.cam not in HEAD_CAMS:
                err = math.atan2(p.y - self.ty, p.x)
                if abs(err) > REAIM:
                    return self._go("sight", f"pad in view {math.degrees(err):+.0f} deg off the nose: re-aiming")
            if self.state_t >= self._timer:
                return self._go("search", "blind drive ended without seeing the pad")
            self.direction = V_DRIVE
            return

        if self.state in ("approach", "check"):
            if p is None or p.cam not in HEAD_CAMS:
                if self.seen_age > LOST_PAD_T:
                    return self._go("search", "pad lost on the approach")
                return                                    # stand still and look again
            err = math.atan2(p.y - self.ty, p.x)
            to_go = p.x - CHECK_X
            if self.state == "approach":
                if abs(err) > 0.30:
                    self.spin = SPIN if err > 0 else -SPIN
                    return
                self.turn_bias = float(np.clip(K_YAW * err, -MAX_TURN, MAX_TURN))
                self.direction = float(np.clip(0.15 + 2.0 * to_go, 0.15, V_DRIVE))
                if to_go <= 0.04:
                    return self._go("check", f"at the checkpoint: pad x={p.x:.3f} y={p.y:+.3f}")
                return
            # check: square up at the checkpoint, then creep the last stretch blind
            dy = p.y - self.ty
            if abs(dy) > CHECK_TOL_Y:
                self.spin = float(np.clip(2.5 * math.atan2(dy, p.x), -SPIN, SPIN))
                if abs(self.spin) < 0.08:
                    self.spin = math.copysign(0.08, self.spin)
                self._ok = 0
            elif abs(to_go) > CHECK_TOL_X:
                self.direction = float(np.clip(1.5 * to_go, -0.15, 0.15))
                if abs(self.direction) < 0.06:
                    self.direction = math.copysign(0.06, self.direction)
                self._ok = 0
            else:
                self._ok += 1
                if self._ok >= 3:
                    self._timer = (p.x - self.tx) / (SPEED_PER_UNIT * V_CREEP)
                    return self._go("creep", f"squared up (pad x={p.x:.3f} y={p.y:+.3f}); creeping "
                                             f"{100 * (p.x - self.tx):.0f} cm by time")
            return

        if self.state == "creep":
            if self.state_t >= self._timer:
                return self._go("parked", "box above the pad (by dead reckoning from the last camera fix)")
            self.direction = V_CREEP
            return

    def step(self, dt):
        """One physics tick: keep the trunk holding, look every LOOK_EVERY ticks, drive the wheels."""
        self.wrap.step(dt)                                   # holding pose
        if self.active:
            self._tick += 1
            self.t += dt
            self.state_t += dt
            if self._tick % LOOK_EVERY == 0:
                self._look(dt * LOOK_EVERY)
                self._decide(dt * LOOK_EVERY)
        if self.active and abs(self.spin) > 1e-6:
            core.apply_wheels(wheel_drive.spin_targets(self.spin))
        elif self.active:
            core.apply_wheels(wheel_drive.wheel_targets(self.direction, self.turn_bias))
        else:
            core.apply_wheels(wheel_drive.wheel_targets(0.0, 0.0))
