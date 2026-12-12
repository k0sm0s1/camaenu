"""Camera-only autonomous stack for the wheeled elephant robot.

    SEARCH -> APPROACH -> (ALIGN) -> SETTLE -> WRAP -> VERIFY -> DONE
                 \\______ any state --> FAILED / abort (X) ______/

Inputs: camera images only (trunk_cam, chest_cam, and tip_cam for image-space
cues) via vision.py. Outputs: wheel speeds, neck angle, and -- through
grasp_sequence.BoxWrap -- the trunk/cable/crouch commands. No sensor, contact
query or true object pose is read anywhere in this file.

What each state does
  SEARCH    spin slowly in place until either metric camera sees the box.
  APPROACH  visual servoing on the box's camera-derived position (torso
            frame): steer on bearing, drive on (forward distance - PARK_X),
            slow down as it closes. Estimates are low-pass filtered and
            jump-gated; brief dropouts coast on the last command.
  ALIGN     close enough but not square-on: turn in place until bearing ~ 0,
            nudge forward/back to hit PARK_X.
  SETTLE    stop, let the swaying trunk damp out, average the camera estimate
            over a short window, and only then commit.
  WRAP      the fixed choreography (grasp_sequence.BoxWrap) with the cable
            azimuth psi computed from the camera estimate. Meanwhile the
            cameras watch the box: if it visibly gets pushed away the wrap
            is aborted and the trunk relaxed (the vision-only replacement
            for the old "a leg/trunk touched the box" contact checks).
  VERIFY    after the wrap, chest_cam estimates how high the box's bottom
            edge is above the floor (visual lift) and tip_cam reports
            whether the box is still in front of the trunk tip. Only a
            camera-confirmed lift of >= LIFT_OK counts as success; anything
            else ends in FAILED with the reason (never a silent 'done').

Honest limits are in the project README (the wrap choreography itself).
"""
import math
import os
import time

import numpy as np
import mujoco

import quadruped_grasp_core as core
import wheel_drive
import vision
import grasp_sequence as gs

model, data = core.model, core.data

# ---- tuning ----------------------------------------------------------------
PARK_X = float(os.environ.get("PARK_X", 0.52))   # box-centre distance ahead of the torso centre when it stops (m)
# The trunk points straight ahead, so a box dead ahead gets the trunk laid on top of it.  Instead
# the robot stops TURNED by PARK_ANGLE degrees: the box sits that many degrees off the robot's
# nose (positive = box on the LEFT), the trunk comes down BESIDE it, then curls round it.
PARK_ANGLE = float(os.environ.get("PARK_ANGLE", 20.0))                           # deg off the nose
PARK_Y = float(os.environ.get("PARK_Y", PARK_X * math.tan(math.radians(PARK_ANGLE))))   # sideways offset (m, + = left)
PARK_BEARING = math.atan2(PARK_Y, PARK_X)   # aim the box at this bearing, not dead ahead
PARK_X_TOL = 0.010
# after the roll-forward, yaw toward the box until it is this many degrees off the nose (same side
# as PARK_ANGLE). That turn sweeps the lowered trunk in from the side. WRAP_TURN=0 disables it.
CONTACT_X = float(os.environ.get("WRAP_CONTACT_X", 0.50))   # camera fix: box this close (torso frame) = trunk is touching it
CONTACT_Y = float(os.environ.get("WRAP_CONTACT_Y", 0.10))   # ... and this far to the side
LATERAL = float(os.environ.get("WRAP_LATERAL", 0.055))   # m: sideways offset the box must have when the robot then drives STRAIGHT to it
ADV_TIMEOUT = float(os.environ.get("WRAP_ADV_TIMEOUT", 12.0))   # s, safety stop for the creep forward
TURN_BEARING = math.radians(float(os.environ.get("WRAP_TURN_BEARING", 10.5))) * (1.0 if PARK_ANGLE >= 0 else -1.0)
DO_TURN = os.environ.get("WRAP_TURN", "1") != "0"
PARK_BEARING_TOL = 0.022  # rad (~1.3 deg)
K_YAW = 1.6              # turn_bias per radian of bearing error
TURN_IN_PLACE_ABOVE = 0.30   # rad: bigger bearing errors are removed by spinning first (turning radius while
TURN_IN_PLACE_BELOW = 0.12   # driving is ~1.5 m on this robot), until the error is back under this
MAX_TURN = 0.6
V_FAR, V_NEAR = 1.0, 0.22   # wheel "direction" command far away / near the park spot
SLOW_ZONE = 0.5          # start slowing this far (m) before PARK_X
RENDER_EVERY = int(os.environ.get("STACK_RENDER_EVERY", "15"))   # physics ticks between camera frames (15 = ~33 Hz at 500 Hz)
SEARCH_RATE = 1.0        # spin-in-place rate while searching (~14 deg/s)
SEARCH_TIMEOUT = 40.0    # s -- a full turn takes ~26 s at SEARCH_RATE
LOST_COAST_T = 0.6       # s to keep the last command after the box drops out of view
LOST_GIVEUP_T = 4.0
SETTLE_T = 1.0           # s stopped before committing
SETTLE_AVG_T = 0.4       # s of estimates averaged at the end of SETTLE
JUMP_GATE = 0.35         # m: reject single-frame estimate jumps larger than this
ALPHA = 0.6              # low-pass weight on the newest estimate
DISPLACE_ABORT = float(os.environ.get("STACK_DISPLACE_ABORT", "0.20"))    # m the box may move during the wrap before we call it knocked
WRAP_WATCH_EVERY = 100   # ticks between cameras checks during the wrap (~5 Hz)
MAX_SETTLE_RETRIES = 3
LOOK_MIN_T = 15.0        # s: the look-around turn cannot end before this (a full turn takes ~26 s)
LOOK_TIMEOUT = 45.0
LOOK_STILL_T = 1.5       # s: stand still after the look-around before fixing the zone's direction
HOME_PAD = "yellow"      # zone A: the floor marker used to return to the look-around's start
LH_SPIN, LH_V = 0.3, 0.3 # turn and drive commands for the return (the pivot model is for 0.3)
LH_POS_TOL, LH_ANG_TOL = 0.04, math.radians(2.0)
LH_ITERS, LH_SETTLE, LH_TIMEOUT = 1, 0.6, 60.0   # one move: repeats did not get closer (each move is good to ~7 cm)
LH_TURN_LEAD = math.radians(0.5)
PIVOT_LEFT = np.array([0.060, 0.350])    # m, robot frame: a slow left spin pivots about this point
PIVOT_RIGHT = np.array([0.060, -0.210])  # and a slow right spin about this one (10 turns, 5-90 deg)
DRIVE_SPEED_PER_UNIT = 0.258   # m/s per unit wheel command, straight (as carry_drive.SPEED_PER_UNIT)
ODO_K_SPIN = math.radians(0.81)    # yaw per (right-left wheel command, rad/s) per s, turning in place
ODO_K_DRIVE = math.radians(0.18)   # same while driving (much less: the wheels mostly roll)
FAR_CAM_ABOVE = 1.8      # m: beyond this (or when the box is lost) the eye cameras are used too
LIFT_OK = 0.01           # m: the camera must see the box's bottom edge at least this far off the floor
FLAT_HEIGHT = 0.15       # m: a box the cameras measure shorter than this has been knocked over


def _rot(a):
    c, s_ = math.cos(a), math.sin(a)
    return np.array([[c, -s_], [s_, c]])


def _pivot(a):
    """Where the torso origin goes (robot frame) when the robot turns by a with a slow (LH_SPIN) spin:
    the turn pivots about PIVOT_LEFT / PIVOT_RIGHT, not about the torso."""
    c = PIVOT_LEFT if a > 0 else PIVOT_RIGHT
    return c - _rot(a) @ c


def _return_plan(g, h):
    """Turn a, drive d, turn -h-a, chosen so the robot ends at g (robot frame) with heading -h under
    the pivot model: a is searched on a grid, d is then a projection; small turns are preferred."""
    best = None
    for a in np.radians(np.arange(-90.0, 90.25, 0.25)):
        b = -h - a
        need = g - _pivot(a) - _rot(a) @ _pivot(b)        # what the straight drive must cover
        u = np.array([math.cos(a), math.sin(a)])
        d = float(need @ u)
        err = float(np.linalg.norm(need - d * u))
        cost = err + 0.002 * (abs(a) + abs(b)) + 0.01 * abs(d)
        if best is None or cost < best[0]:
            best = (cost, a, d, b)
    _, a, d, b = best
    return [("turn", float(a)), ("drive", d), ("turn", float(b))]


class AutonomousStack:
    def __init__(self, verbose=True, look_for=None):
        self.verbose = verbose
        self.look_for = look_for    # pick-and-place: colour of the drop zone to locate before grabbing (or None)
        self.wrap = gs.BoxWrap(verbose=verbose)
        self.state = "idle"
        self.reason = ""
        self._reset()

    # ---- bookkeeping -------------------------------------------------------
    def _reset(self):
        self.t = 0.0
        self.state_t = 0.0
        self._tick = 0
        self.est = None             # filtered box estimate (torso frame) or None
        self.est_age = 0.0
        self.blobs = {}
        self.turn_bias = 0.0
        self.direction = 0.0
        self.spin = 0.0
        self._ok_frames = 0
        self._turning = False
        self._settle_samples = []
        self._looked = False        # look-around (pick-and-place) done
        self.pad_prior = None       # what it found: direction of the zone relative to the box, and range
        self._odo_on, self._odo_yaw = False, 0.0
        self._home, self._lh = None, None
        self._man_on, self._man_yaw = False, 0.0
        self._retries = 0
        self.ref_est = None         # box estimate at the moment the wrap started
        self.psi = None
        self._adv_t = 0.0
        self._turn_t = 0.0
        self._touch_ok = 0
        self._adv_last = None
        self._turn_best = 9.0; self._turn_best_t = 0.0
        self._turn_ok = 0
        self.visual_lift_m = None
        self.tip_fill = None
        self._lift_hist = []
        self._displaced_frames = 0
        self._flat_frames = 0
        self.log = []

    def _log(self, msg):
        if self.verbose:
            print(msg)

    def _go(self, new_state, why=""):
        self.state = new_state
        self.state_t = 0.0
        self._log(f"[STACK] -> {new_state}" + (f"  ({why})" if why else ""))

    @property
    def active(self):
        return self.state not in ("idle", "done", "failed")

    # ---- commands ------------------------------------------------------------
    def start(self):
        if not vision.renderer_ok():
            self.state, self.reason = "failed", "offscreen renderer unavailable"
            return False
        self._reset()
        self.wrap = gs.BoxWrap(verbose=self.verbose)
        self._go("search", "looking for the box")
        return True

    def abort(self, why="aborted"):
        if self.state != "idle":
            self._log(f"[STACK] abort ({why})")
        self.wrap.abort()
        self.state, self.reason = "idle", why
        self.direction = self.turn_bias = self.spin = 0.0

    def fail(self, why):
        self._log(f"[STACK] FAILED: {why}")
        self.wrap.abort()
        self.state, self.reason = "failed", why
        self.direction = self.turn_bias = self.spin = 0.0

    # ---- perception ---------------------------------------------------------------
    def _perceive(self, dt_frame):
        far = self.state == "search" or self.est is None or self.est.x > FAR_CAM_ABOVE or self.est_age > 0.5
        if self.state == "wrap":
            blobs, raw = vision.see(("chest_cam",))   # torso-fixed: the head cameras move with the neck during the wrap and bias the fix
        else:
            blobs, raw = vision.see(vision.FAR_CAMS if far else vision.NEAR_CAMS)
        self.blobs = blobs
        if raw is None:
            self.est_age += dt_frame
            return None
        if self.est is not None and self.est_age < 1.0:
            jump = math.hypot(raw.x - self.est.x, raw.y - self.est.y)
            if jump > JUMP_GATE:
                self.est_age += dt_frame      # single-frame outlier: ignore it
                return None
            raw.x = ALPHA * raw.x + (1 - ALPHA) * self.est.x
            raw.y = ALPHA * raw.y + (1 - ALPHA) * self.est.y
        self.est, self.est_age = raw, 0.0
        return raw

    # ---- one physics tick ------------------------------------------------------------
    def step(self, dt):
        """Call once per physics tick while `active`. Writes data.ctrl."""
        if not self.active:
            return
        self._step(dt)
        if self._odo_on or self._man_on:
            dy = self._odometry(dt)
            if self._odo_on:
                self._odo_yaw += dy
            if self._man_on:
                self._man_yaw += dy

    def _step(self, dt):
        self.t += dt
        self.state_t += dt
        self._tick += 1
        frame_dt = dt * RENDER_EVERY

        if self.state == "wrap":
            self._step_wrap(dt)
            return
        if self.state == "verify":
            self.step_verify(dt)
            return

        # every non-wrap state holds the stance and the neck level
        core.apply_legs(core.STAND_TARGETS)
        core.apply_neck(0.0)
        core.apply_cables([0.0, 0.0, 0.0], dt)

        if self._tick % RENDER_EVERY == 0:
            self._perceive(frame_dt)
            self._decide(frame_dt)

        # wheels run every tick from the latest decision
        if self.spin != 0.0:
            core.apply_wheels(wheel_drive.spin_targets(self.spin))
        else:
            core.apply_wheels(wheel_drive.wheel_targets(self.direction, self.turn_bias))

    # ---- decision logic (once per camera frame) -----------------------------------------
    def _decide(self, frame_dt):
        e = self.est if (self.est is not None and self.est_age < 0.2) else None

        if self.state == "lookaround":
            return self._lookaround(e)
        if self.state == "lookstill":
            return self._lookstill(e)
        if self.state == "lookhome":
            return self._lookhome(e)

        if self.state == "search":
            self.direction = self.turn_bias = 0.0
            self.spin = SEARCH_RATE
            if e is not None:
                self.spin = 0.0
                if self.look_for and not self._looked:
                    # look around HERE, ~1 m from the box: the spin drifts the robot ~10 cm, which the
                    # approach then absorbs. (Spinning at the park spot instead moved the robot round
                    # the box, so it met the box at a different face angle and toppled it.)
                    self._look_box0 = e.bearing
                    self._look_hits = []
                    self._home = vision.see_pad_pose(HOME_PAD)   # zone A as a compass/odometer (or None)
                    return self._go("lookaround", f"box seen; one full turn to locate the {self.look_for} zone first")
                self._go("approach", f"box seen: x={e.x:.2f} y={e.y:+.2f} via {e.cam}")
            elif self.state_t > SEARCH_TIMEOUT:
                self.fail("box not found after a full turn")
            return

        if self.state == "approach":
            self.spin = 0.0
            if e is None:
                # coast briefly on the last command, then stop and look around
                if self.est_age > LOST_GIVEUP_T:
                    self.direction = self.turn_bias = 0.0
                    self._go("search", "box lost")
                elif self.est_age > LOST_COAST_T:
                    self.direction = min(self.direction, V_NEAR) * 0.5
                    self.turn_bias = 0.0
                return
            bearing = e.bearing - PARK_BEARING
            to_go = e.x - PARK_X
            if abs(bearing) > TURN_IN_PLACE_ABOVE:
                self._turning = True
            elif abs(bearing) < TURN_IN_PLACE_BELOW:
                self._turning = False
            if self._turning:                       # big heading error: square up first
                self.direction = self.turn_bias = 0.0
                self.spin = float(np.clip(2.5 * bearing, -1.0, 1.0))
                if abs(self.spin) < 0.25:
                    self.spin = 0.25 * math.copysign(1.0, self.spin)
                return
            self.turn_bias = float(np.clip(K_YAW * bearing, -MAX_TURN, MAX_TURN))
            self.direction = float(np.clip(
                V_NEAR + (V_FAR - V_NEAR) * (to_go / SLOW_ZONE), V_NEAR, V_FAR)) if to_go > 0 else 0.0
            if to_go <= PARK_X_TOL:
                self.direction = self.turn_bias = 0.0
                self._go("align", f"at park range (x={e.x:.2f}), squaring up")
            return

        if self.state == "align":
            if e is None:
                if self.est_age > LOST_GIVEUP_T:
                    self._go("search", "box lost while aligning")
                return
            to_go = e.x - PARK_X
            good_b = abs(e.bearing - PARK_BEARING) <= PARK_BEARING_TOL
            good_x = abs(to_go) <= PARK_X_TOL
            self.turn_bias = 0.0
            if not good_b:
                self.direction = 0.0
                self.spin = float(np.clip(2.0 * (e.bearing - PARK_BEARING), -0.5, 0.5))
                if abs(self.spin) < 0.2:
                    self.spin = 0.2 * math.copysign(1.0, self.spin)
            elif not good_x:
                self.spin = 0.0
                self.direction = float(np.clip(1.5 * to_go, -V_NEAR, V_NEAR))
                if abs(self.direction) < 0.1:
                    self.direction = 0.1 * math.copysign(1.0, self.direction)
            else:
                self.spin = self.direction = 0.0
                self._ok_frames += 1
                if self._ok_frames >= 3:
                    self._ok_frames = 0
                    self._settle_samples = []
                    self._go("settle", f"aligned: x={e.x:.3f} y={e.y:+.3f}")
            if not (good_b and good_x):
                self._ok_frames = 0
            return

        if self.state == "settle":
            self.direction = self.turn_bias = self.spin = 0.0
            if self.state_t >= SETTLE_T - SETTLE_AVG_T and e is not None:
                self._settle_samples.append((e.x, e.y))
            if self.state_t >= SETTLE_T:
                if len(self._settle_samples) < 3:
                    self._retries += 1
                    if self._retries > MAX_SETTLE_RETRIES:
                        return self.fail("could not get a stable camera fix at the park spot")
                    return self._go("align", "no stable fix yet")
                xs, ys = zip(*self._settle_samples)
                fx, fy = float(np.mean(xs)), float(np.mean(ys))
                if abs(fx - PARK_X) > 3 * PARK_X_TOL or abs(math.atan2(fy, fx) - PARK_BEARING) > 3 * PARK_BEARING_TOL:
                    self._retries += 1
                    if self._retries > MAX_SETTLE_RETRIES:
                        return self.fail("could not hold the park position")
                    return self._go("align", f"drifted off the spot (x={fx:.2f}, y={fy:+.2f})")
                self.ref_est = vision.BoxEstimate(fx, fy, self.est.cam if self.est else "?", "settled", 0.0)
                self.psi = gs.PSI_FALLBACK * (1.0 if PARK_Y >= 0 else -1.0)   # curl TOWARD the box (mirrored if it is on the right)
                tv = vision.tip_view()
                self.tip_fill = None if tv is None else tv.fill
                self._log(f"[STACK] camera fix at wrap start: x={fx:.3f} y={fy:+.3f}  psi={self.psi:.1f} deg  "
                          f"tip_cam sees box: {'yes (fill %.1f%%)' % (100 * tv.fill) if tv else 'no'}")
                self._adv_t = self._turn_t = 0.0; self._touch_ok = 0
                self._adv_last = None; self._turn_best = 9.0; self._turn_best_t = 0.0
                self._turn_ok = 0
                self.wrap.hold_phases = set()
                if gs.TUNED["adv"] > 0:
                    self.wrap.hold_phases.add("ADVANCE")   # optional forward creep (default off)
                if DO_TURN:
                    self.wrap.hold_phases.add("TURN")
                self.est, self.est_age = None, 9.0     # drop the head-camera fix; the wrap uses chest_cam only
                self.wrap.start(self.psi)
                self._displaced_frames = 0
                self._go("wrap")
            return

    # ---- look-around (pick-and-place) -------------------------------------------------------
    def _lookaround(self, e):
        """When the box is first seen (trunk empty, so fast turning is safe), spin one full turn and note
        where the drop zone is RELATIVE TO THE BOX. Turning while carrying must be slow (it shakes the
        box loose), so knowing the short way round matters. The turn is self-calibrating: it ends when
        the box is back at the bearing it started from, so the angle turned at any moment is
        2*pi * t / T_full (own commands at a constant rate), corrected by the small residual bearing."""
        self.direction = self.turn_bias = 0.0
        self.spin = SEARCH_RATE
        pad = vision.see_pad(self.look_for)
        if pad is not None and not pad.clipped:
            self._look_hits.append((self.state_t, pad.bearing, pad.range))
        back = e is not None and self.state_t > LOOK_MIN_T and abs(e.bearing - self._look_box0) < 0.12
        if not back and self.state_t <= LOOK_TIMEOUT:
            return
        self.spin = 0.0
        self._looked = True
        if back and self._look_hits:
            total = 2 * math.pi + (self._look_box0 - e.bearing)          # angle actually turned
            vec = np.zeros(2)
            for t, b, _ in self._look_hits:
                phi = b + total * t / self.state_t - self._look_box0   # zone direction minus box direction
                vec += [math.cos(phi), math.sin(phi)]
            phi = math.atan2(vec[1], vec[0])
            rng = float(np.mean([r for _, _, r in self._look_hits]))
            self.pad_prior = dict(phi_box=phi, range=rng, sightings=len(self._look_hits), turn_s=round(self.state_t, 1))
            self._go("lookstill", f"{self.look_for} zone is {math.degrees(phi):+.0f} deg from the box, ~{rng:.1f} m "
                                  f"({len(self._look_hits)} sightings, full turn {self.state_t:.1f} s); letting the spin die out")
        else:
            self._go("search", f"{self.look_for} zone not located during the look-around")

    def _lookstill(self, e):
        """Wait for the spin to die out (the robot coasts after a fast turn), then go back to the exact
        spot and heading it spun from, so the approach and grab are the same as without the look-around."""
        self.direction = self.turn_bias = self.spin = 0.0
        if self.state_t < LOOK_STILL_T:
            return
        if self._home is not None:
            self._lh = dict(step="measure", plan=[], iters=0, t0=self.state_t)
            return self._go("lookhome", "back to where the look-around started (zone A as the reference)")
        self._fix_zone(e)

    def _lookhome(self, e):
        """The spin moves the robot 10-30 cm and that changes which side it meets the stick from, which
        costs grabs. Zone A is fixed on the floor, so its pose in the robot's frame says exactly where
        the start spot is (its edges rotate by -h when the robot turns by h). This robot cannot steer
        while driving (turn_bias barely turns it) and its slow in-place turns pivot about a point near
        the inner wheels (PIVOT_LEFT/RIGHT, measured), so the way back is planned as turn / straight
        drive / turn with that pivot model, executed by own commands (turns by odometry, drive by time),
        then re-measured on zone A and repeated."""
        lh = self._lh
        if lh["step"] == "measure":
            self.direction = self.turn_bias = self.spin = 0.0
            if self.state_t - lh["t0"] < LH_SETTLE:
                return
            pp = vision.see_pad_pose(HOME_PAD)
            if pp is None:
                if self.state_t - lh["t0"] > LH_SETTLE + 2.0:
                    return self._fix_zone(e, "zone A out of view; stopped where it was")
                return
            hm = self._home
            h = (hm.angle - pp.angle + math.pi / 4) % (math.pi / 2) - math.pi / 4   # turned left by h since the start
            c, s_ = math.cos(-h), math.sin(-h)
            g = np.array([pp.x - (c * hm.x - s_ * hm.y), pp.y - (s_ * hm.x + c * hm.y)])  # the start spot, robot frame
            rho = float(np.hypot(*g))
            lh.setdefault("first", (round(100 * rho, 1), round(math.degrees(h), 1)))
            if os.environ.get("LH_DEBUG"):
                print(f"[lookhome] t={self.state_t:5.1f} off {100 * rho:5.1f} cm g=({100 * g[0]:+.1f},{100 * g[1]:+.1f}) "
                      f"h={math.degrees(h):+5.1f} {pp.cam}", flush=True)
            done = rho < LH_POS_TOL and abs(h) < LH_ANG_TOL
            if done or lh["iters"] >= LH_ITERS or self.state_t > LH_TIMEOUT:
                what = "returned" if done else "return stopped"
                return self._fix_zone(e, f"{what}: off by {100 * rho:.1f} cm, {math.degrees(h):+.1f} deg "
                                         f"(was {lh['first'][0]} cm, {lh['first'][1]:+} deg)")
            lh["iters"] += 1
            lh["plan"] = _return_plan(g, h)
            return self._lh_next()
        kind, val = lh["step"], lh["val"]
        if kind == "turn":
            if abs(self._man_yaw) >= abs(val) - LH_TURN_LEAD:
                return self._lh_next()
            self.direction = self.turn_bias = 0.0
            self.spin = LH_SPIN if val > 0 else -LH_SPIN
        elif kind == "drive":
            self.spin = self.turn_bias = 0.0
            if self.state_t - lh["ts"] >= abs(val) / (DRIVE_SPEED_PER_UNIT * LH_V):
                return self._lh_next()
            self.direction = LH_V if val > 0 else -LH_V

    def _lh_next(self):
        lh = self._lh
        self.direction = self.turn_bias = self.spin = 0.0
        while lh["plan"]:
            lh["step"], lh["val"] = lh["plan"].pop(0)
            if (lh["step"] == "turn" and abs(lh["val"]) > LH_TURN_LEAD) or (lh["step"] == "drive" and abs(lh["val"]) > 0.005):
                lh["ts"] = self.state_t
                self._man_yaw, self._man_on = 0.0, lh["step"] == "turn"
                return
        lh["step"], lh["t0"], self._man_on = "measure", self.state_t, False

    def _fix_zone(self, e, note=""):
        """Fix where the zone is in the robot's own frame and start counting the robot's turns from here."""
        self.direction = self.turn_bias = self.spin = 0.0
        self._man_on = False
        if note and self.pad_prior is not None:
            self.pad_prior["home"] = note
        if e is not None and self.pad_prior is not None:
            psi = self.pad_prior["phi_box"] + e.bearing       # zone direction from the nose, now
            r = self.pad_prior["range"]
            self._odo_pad = np.array([r * math.cos(psi), r * math.sin(psi)])
            self._odo_box = np.array([e.x, e.y])
            self._odo_yaw = 0.0
            self._odo_on = True
            self._go("search", (note + "; " if note else "") +
                     f"zone fixed at {math.degrees(psi):+.0f} deg from the nose; dead-reckoning turns from here")
        else:
            self.pad_prior = None
            self._go("search", (note + "; " if note else "") + "box not seen; zone direction dropped")

    def _odometry(self, dt):
        """Heading change from the robot's OWN wheel commands (no sensing): skid-steer yaw rate is
        proportional to the right-minus-left wheel command, with a much smaller gain when driving than
        when spinning in place (calibrated on this model: 0.81 and 0.18 deg per rad/s per s)."""
        ctrl = core.data.ctrl
        left = 0.5 * (ctrl[core.WHEEL_ACT["fl"]] + ctrl[core.WHEEL_ACT["rl"]])
        right = 0.5 * (ctrl[core.WHEEL_ACT["fr"]] + ctrl[core.WHEEL_ACT["rr"]])
        k = ODO_K_SPIN if left * right < 0 else ODO_K_DRIVE
        return k * (right - left) * dt

    def pad_bearing_now(self, box_xy=None):
        """Where the look-around zone is now, from the nose: (bearing rad, range m), or None.
        Robot pose since the fix: heading from odometry, position from where the box is now seen
        (box_xy in the torso frame; defaults to the latest camera estimate)."""
        if not self._odo_on:
            return None
        if box_xy is None:
            if self.est is None:
                return None
            box_xy = (self.est.x, self.est.y)
        h = self._odo_yaw
        c, s_ = math.cos(h), math.sin(h)
        bx, by = box_xy
        pos = self._odo_box - np.array([c * bx - s_ * by, s_ * bx + c * by])
        v = self._odo_pad - pos
        b = math.atan2(v[1], v[0]) - h
        return math.atan2(math.sin(b), math.cos(b)), float(np.hypot(*v))

    # ---- wrap + watch ---------------------------------------------------------------------
    def _advance_command(self, dt):
        """ADVANCE phase: the box is ~TURN_BEARING off the nose, the trunk hangs passive beside it.
        Creep the ROBOT forward until the box is at the trunk (est.x <= CONTACT_X). Near the end the
        box slips out of chest_cam's view, so the last camera fix is carried forward with the
        commanded drive speed. Returns (direction, turn_bias)."""
        self._adv_t += dt
        fresh = self.est is not None and self.est_age < 0.3
        speed = 0.258 * gs.ADV_DIR
        if fresh:
            self._adv_last = (self.est.x, self.est.y, self._adv_t)
        pred = None
        if self._adv_last is not None:
            lx, ly, lt = self._adv_last
            pred = lx - speed * (self._adv_t - lt)
        touching = pred is not None and pred <= CONTACT_X and abs(self._adv_last[1]) <= CONTACT_Y + 0.05
        done_by = None
        if touching:
            src = "camera" if fresh else "last camera fix + drive distance"
            done_by = f"trunk at the box ({src}: box ~{pred:.2f} m ahead)"
        elif self._adv_t >= ADV_TIMEOUT:
            done_by = "timeout"
        elif self._adv_last is None and self._adv_t >= 3.0:
            done_by = "no camera fix at all"
        if done_by:
            self.wrap.release_phase("ADVANCE")
            self._log(f"[STACK] advance done in {self._adv_t:.1f} s -- {done_by}")
            return 0.0, 0.0
        return gs.ADV_DIR, 0.0

    def _turn_command(self, dt):
        """TURN phase: yaw (in place) until the camera sees the box TURN_BEARING off the nose.
        Returns the spin rate (+ = left)."""
        self._turn_t += dt
        fresh = self.est is not None and self.est_age < 0.3
        if self._turn_t < 0.3:
            fresh = False         # wait for a fix taken after the reach finished
        # driving straight keeps the sideways offset constant, so aim the turn at THAT offset
        err = (self.est.bearing - math.copysign(math.atan2(LATERAL, max(self.est.x, 0.3)), TURN_BEARING)) if fresh else None
        self._turn_ok = self._turn_ok + 1 if (fresh and abs(err) < 0.025) else 0
        # contact cue: the robot keeps spinning but the box's bearing stops closing -> the trunk is on it
        if fresh:
            if self.est.bearing < self._turn_best - 0.006:
                self._turn_best, self._turn_best_t = self.est.bearing, self._turn_t
            stalled = (self._turn_t > 1.5 and self._turn_t - self._turn_best_t > 0.8
                       and abs(self.est.y) < LATERAL + 0.06)
        else:
            stalled = False
        done_by = None
        if stalled:
            done_by = (f"camera: bearing stopped closing -- trunk touching the box "
                       f"({self.est.x:.2f} m ahead, {self.est.y:+.2f} m left)")
        elif self._turn_ok >= 3:
            done_by = f"camera: box now {self.est.x:.2f} m ahead, {self.est.y:+.2f} m left ({math.degrees(self.est.bearing):.0f} deg off the nose)"
        elif self._turn_t > 10.0:
            done_by = "timeout"
        elif not fresh and self._turn_t > 3.0:
            done_by = "no camera fix"
        if done_by:
            self.wrap.release_phase("TURN")
            self._log(f"[STACK] turn done in {self._turn_t:.1f} s -- {done_by}")
            return 0.0
        if err is None:
            return 0.0
        rate = float(np.clip(2.0 * err, -0.5, 0.5))
        return rate if abs(rate) >= 0.2 else 0.2 * math.copysign(1.0, rate)   # slow creep so it touches, not slams

    def _step_wrap(self, dt):
        if self._tick % RENDER_EVERY == 0:
            self._perceive(dt * RENDER_EVERY)      # keeps the box estimate live (advance feedback + telemetry)
        spin = 0.0
        if self.wrap.phase == "ADVANCE" and "ADVANCE" in self.wrap.hold_phases:
            d_cmd, t_cmd = self._advance_command(dt)
        elif self.wrap.phase == "TURN" and "TURN" in self.wrap.hold_phases:
            d_cmd, t_cmd = 0.0, 0.0
            spin = self._turn_command(dt)
        else:
            d_cmd, t_cmd = 0.0, 0.0
        if spin != 0.0:
            core.apply_wheels(wheel_drive.spin_targets(spin))
        else:
            core.apply_wheels(wheel_drive.wheel_targets(d_cmd, t_cmd))
        self.wrap.step(dt)
        if self.wrap.state == "holding":
            self._go("verify")

    def verify_step(self):
        """One camera look at the held box: (visual lift in m or None, tip_cam fill or None)."""
        lift = vision.visual_lift(self.ref_est) if self.ref_est else None
        tv = vision.tip_view()
        return lift, (None if tv is None else tv.fill)

    def step_verify(self, dt):
        """Hold the carry pose, take several camera looks over ~1 s, then judge
        by the MEDIAN (a single look can be fooled by the trunk crossing the
        box's base or by the box still swinging)."""
        core.apply_wheels(wheel_drive.wheel_targets(0.0, 0.0))
        self.wrap.step(dt)            # state 'holding' keeps re-applying the final pose
        if self.state_t >= 0.5 and self._tick % WRAP_WATCH_EVERY == 0:
            lift, fill = self.verify_step()
            self._lift_hist.append((lift, fill))
        if self.state_t >= 1.6:
            lifts = [l for l, _ in self._lift_hist if l is not None]
            fills = [f for _, f in self._lift_hist if f is not None]
            lift = float(np.median(lifts)) if lifts else None
            fill = float(np.median(fills)) if fills else None
            self.visual_lift_m, self.tip_fill = lift, fill
            msg = ("lift (camera, median of %d looks) = %.1f cm" % (len(lifts), lift * 100)) if lift is not None \
                else "lift: box base not visible"
            msg += ", tip_cam box fill = %s" % ("%.1f%%" % (100 * fill) if fill is not None else "box not in tip view")
            self._log(f"[STACK] VERIFY: {msg}")
            if lift is None or lift < LIFT_OK:
                return self.fail("grasp not confirmed by camera -- " + msg)
            self._go("done", msg)
