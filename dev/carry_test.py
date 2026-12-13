import sys as _s, os as _o; _s.path.insert(0, _o.path.join(_o.path.dirname(_o.path.abspath(__file__)), "..", "sim")); _s.path.insert(0, _o.path.join(_o.path.dirname(_o.path.abspath(__file__)), "..", "bench"))
"""TEST-ONLY (scores with ground truth). Carry-drive test: lift with the CMA grab, then drive the
box to pad B (2-3 m away, any direction) with sim/carry_drive.py, and measure from ground truth
whether the box survives the drive and ends up above the pad.

    MUJOCO_GL=egl python3 dev/carry_test.py [n_starts] [workers]          # Linux
    MUJOCO_GL=cgl python  dev/carry_test.py 40 6                           # macOS
Env knobs (passed through to carry_drive): CARRY_V_FAR, CARRY_V_NEAR, CARRY_MAX_TURN, CARRY_SPIN
"""
import glob
import json
import math
import os
import re
import sys
import time
import multiprocessing as mp

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
STARTS = os.path.join(HERE, "..", "bench", os.environ.get("CARRY_STARTS", "starts"))
# CARRY_STARTS=starts_pp uses the pick-and-place starts (bench/make_pp_starts.py): the pads are part of
# the start and the carry gets the look-around's estimate of where B is (CARRY_PRIOR=0 to ignore it).
CUBE0 = 0.1005


def one(job):
    idx, path = job
    os.environ.setdefault("VISION_FRAME", "160x120")
    import mujoco
    import rollout
    import ground_truth_eval as gt
    import quadruped_grasp_core as core
    import carry_drive
    m, d = rollout.model, rollout.data
    rng = np.random.default_rng(1000 + idx)
    name = os.path.basename(path)[:-4]
    t_wall = time.time()

    S = np.load(path)
    pp = "prior_bearing" in S.files
    rollout.restore(path)
    box0 = d.xpos[gt.CUBE][:2].copy()
    log, _ = rollout.run(path, _grab_controller(), camera_verify=False, early_stop=False)
    row = dict(start=name, grab=log["label"])
    if not log["success"]:
        row.update(result="grab_failed")
        return row
    wrap = rollout.LAST_WRAP

    # zones: A where the box stood, B 2-3 m away in any direction from the robot
    if pp:
        pad_b = d.mocap_pos[m.body("pad_b").mocapid[0]].copy()
        tor = d.xpos[core.torso_body]
        R = d.xmat[core.torso_body].reshape(3, 3)
        yaw = math.atan2(R[1, 0], R[0, 0])
        dv = pad_b[:2] - tor[:2]
        b = math.atan2(dv[1], dv[0]) - yaw
        row.update(pad_range=round(float(np.linalg.norm(dv)), 2),
                   pad_bearing_deg=round(math.degrees(math.atan2(math.sin(b), math.cos(b)))),
                   prior_bearing_deg=None if not np.isfinite(S["prior_bearing"]) else
                   round(math.degrees(float(S["prior_bearing"]))))
        prior = None
        if os.environ.get("CARRY_PRIOR", "1") != "0" and np.isfinite(S["prior_bearing"]):
            prior = (float(S["prior_bearing"]), float(S["prior_range"]))
        return _drive(row, m, d, gt, carry_drive, wrap, pad_b, prior, t_wall)
    R = d.xmat[core.torso_body].reshape(3, 3)
    yaw = math.atan2(R[1, 0], R[0, 0])
    r, b = float(rng.uniform(2.0, 3.0)), float(rng.uniform(-math.pi, math.pi))
    tor = d.xpos[core.torso_body]
    pad_b = np.array([tor[0] + r * math.cos(yaw + b), tor[1] + r * math.sin(yaw + b), 0.0005])
    d.mocap_pos[m.body("pad_a").mocapid[0]] = [box0[0], box0[1], 0.0005]
    d.mocap_pos[m.body("pad_b").mocapid[0]] = pad_b
    mujoco.mj_kinematics(m, d)
    row.update(pad_range=round(r, 2), pad_bearing_deg=round(math.degrees(b)))

    return _drive(row, m, d, gt, carry_drive, wrap, pad_b, None, t_wall)


def _drive(row, m, d, gt, carry_drive, wrap, pad_b, prior, t_wall):
    import mujoco
    aim = None
    if os.environ.get("CARRY_PLACE", "0") != "0":
        import place_sequence
        place_sequence.use_grab(os.environ.get("CARRY_GRAB", "cma"))
        aim = place_sequence.aim()
    ctl = carry_drive.CarryToPad(wrap, prior=prior, aim=aim)
    ctl.start()
    dt = m.opt.timestep
    n, drop_t, min_lift = 0, None, 99.0
    while ctl.active:
        ctl.step(dt)
        mujoco.mj_step(m, d)
        n += 1
        if n % 50 == 0:
            z = d.xpos[gt.CUBE][2]; up = d.xmat[gt.CUBE].reshape(3, 3)[2, 2]
            lift = (z - CUBE0) * 100
            min_lift = min(min_lift, lift)
            if drop_t is None and (lift < 3.0 or up < 0.7):
                drop_t = round(ctl.t, 1)
    for _ in range(500):                                  # 1 s stopped, still holding
        ctl.step(dt); mujoco.mj_step(m, d)
    z = d.xpos[gt.CUBE][2]; up = d.xmat[gt.CUBE].reshape(3, 3)[2, 2]
    held = (z - CUBE0) * 100 >= 3.0 and up >= 0.7
    off = d.xpos[gt.CUBE][:2] - pad_b[:2]
    over = bool(held and abs(off[0]) <= 0.125 and abs(off[1]) <= 0.125)
    row.update(result=ctl.state, why=ctl.reason, drive_s=round(ctl.t, 1), held_at_end=bool(held),
               drop_t=drop_t, min_lift_cm=round(min_lift, 1), box_over_pad=over,
               off_cm=round(float(np.linalg.norm(off)) * 100, 1), wall_s=round(time.time() - t_wall, 1),
               camera_said_lost=ctl.state == "failed" and "box" in ctl.reason)
    if os.environ.get("CARRY_SAVE_PARKED") and ctl.state == "parked" and held:
        import rollout
        np.savez(os.path.join(os.environ["CARRY_SAVE_PARKED"], row["start"] + "_parked.npz"),
                 qpos=d.qpos, qvel=d.qvel, ctrl=d.ctrl, act=d.act, time=d.time, warm=d.qacc_warmstart,
                 cur=np.array(core_current()), mocap=d.mocap_pos.copy(),
                 prev=np.array(list(wrap.prev[:3]) + list(wrap.prev[3]) + [wrap.prev[4]]),
                 guess=np.array([wrap.leg_guess[l] for l in sorted(wrap.leg_guess)]))
    if os.environ.get("CARRY_PLACE", "0") != "0" and ctl.state == "parked" and held:
        row.update(_place(m, d, gt, wrap, pad_b))
    return row


def place_shift():
    import place_sequence
    return place_sequence.use_grab(os.environ.get("CARRY_GRAB", "cma"))


_GRAB = {}


def _grab_tag():
    """Results-file tag for the grab: '' for CMA, '_ppo' for the v2 policy (runs/first/ppo_50000),
    '_ppo_<run>_<step>' for any other checkpoint, so runs never overwrite each other."""
    spec = os.environ.get("CARRY_GRAB", "cma")
    if spec == "cma":
        return ""
    m = (re.search(r"runs/([^/]+)/checkpoints/ppo_(\d+)", spec)
         or re.search(r"checkpoints/ppo_([A-Za-z0-9]+)_(\d+)\.zip", spec))
    if not m or (m.group(1), m.group(2)) == ("first", "50000"):
        return "_ppo"
    return f"_ppo_{m.group(1)}_{m.group(2)}"


def _grab_controller():
    """CARRY_GRAB=cma (default) or ppo:<checkpoint.zip> (the learned grab from v2), same as benchmark.py."""
    spec = os.environ.get("CARRY_GRAB", "cma")
    if spec not in _GRAB:
        sys.path.insert(0, os.path.join(HERE, "..", "bench"))
        import benchmark
        _GRAB[spec] = benchmark.make_controller(spec)
    return _GRAB[spec]


def core_current():
    import quadruped_grasp_core as core
    return core.current


def _place(m, d, gt, wrap, pad_b):
    """Put the box down (sim/place_sequence.py) and score it with ground truth."""
    import mujoco
    import place_sequence
    import quadruped_grasp_core as core
    R0 = d.xmat[core.torso_body].reshape(3, 3)
    yaw0 = math.atan2(R0[1, 0], R0[0, 0])
    pl = place_sequence.PlaceBox(wrap)
    pl.start()
    dt = m.opt.timestep
    while pl.active:
        pl.step(dt); mujoco.mj_step(m, d)
    for _ in range(1000):                                 # 2 s standing still
        mujoco.mj_step(m, d)
    z = d.xpos[gt.CUBE][2]; R = d.xmat[gt.CUBE].reshape(3, 3)
    off = d.xpos[gt.CUBE][:2] - pad_b[:2]
    half = np.array([0.0175, 0.0175, 0.10])               # test_cube_geom half sizes (a 3.5 x 3.5 x 20 cm stick)
    low = min((d.xpos[gt.CUBE] + R @ (half * np.array([sx, sy, sz])))[2]
              for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1))
    on_floor = low < 0.005                                 # resting on the floor (standing or lying), not held up
    upright = R[2, 2] > 0.95
    # the box's footprint corners (half 0.1 m), to tell "centre inside" from "wholly inside"
    corners = [(d.xpos[gt.CUBE] + R @ (half * np.array([sx, sy, sz])))[:2]
               for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    whole = all(abs(c[0] - pad_b[0]) <= 0.125 and abs(c[1] - pad_b[1]) <= 0.125 for c in corners)
    inside = bool(on_floor and abs(off[0]) <= 0.125 and abs(off[1]) <= 0.125)
    gap = float(np.linalg.norm(d.xpos[gt.CUBE][:2] - d.xpos[__import__("quadruped_grasp_core").torso_body][:2]))
    label = ("placed_in_B" if inside else "placed_outside") if on_floor else "not_released"
    if on_floor and not upright:
        label += "_tilted"
    # where the box came to rest relative to the pad centre, in the robot's frame at the put-down:
    # the mean of this over many runs is the correction to place_sequence.SHIFT_X/SHIFT_Y
    c, s_ = math.cos(-yaw0), math.sin(-yaw0)
    off_rf = (c * off[0] - s_ * off[1], s_ * off[0] + c * off[1])
    return dict(place_off_rf_cm=[round(float(v) * 100, 1) for v in off_rf], place=label, placed_in_B=inside, place_upright=bool(upright), place_whole_inside=bool(whole),
                place_off_cm=round(float(np.linalg.norm(off)) * 100, 1), place_z_cm=round((z - CUBE0) * 100, 1),
                robot_to_box_m=round(gap, 2))


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    split = os.environ.get("CARRY_SPLIT", "train")
    paths = sorted(glob.glob(os.path.join(STARTS, f"*_{split}_*.npz")))
    step = max(1, len(paths) // n)
    jobs = list(enumerate(paths[::step][:n]))
    t0 = time.time(); rows = []
    with mp.get_context("spawn").Pool(workers) as pool:
        for row in pool.imap(one, jobs):
            rows.append(row)
            print(json.dumps(row), flush=True)
    lifted = [r for r in rows if r["result"] != "grab_failed"]
    k = lambda f: sum(1 for r in lifted if f(r))
    print(f"\n{len(rows)} starts, {len(lifted)} lifted by the {os.environ.get('CARRY_GRAB', 'cma')} grab ({time.time() - t0:.0f} s)")
    if lifted:
        print(f"  box still held at the end : {k(lambda r: r['held_at_end'])}/{len(lifted)}")
        print(f"  controller parked         : {k(lambda r: r['result'] == 'parked')}/{len(lifted)}")
        print(f"  box above pad B (success) : {k(lambda r: r['box_over_pad'])}/{len(lifted)}")
        print(f"  dropped during the drive  : {k(lambda r: r['drop_t'] is not None)}/{len(lifted)}")
        offs = [r["off_cm"] for r in lifted if r["result"] == "parked"]
        if offs:
            print(f"  parked: box-to-pad-centre median {np.median(offs):.1f} cm, max {max(offs):.1f} cm")
        print(f"  failures: {[ (r['start'], r['why']) for r in lifted if r['result'] != 'parked']}")
        placed = [r for r in lifted if "place" in r]
        if placed:
            print(f"  put down attempted        : {len(placed)}")
            print(f"  box inside B, on the floor: {k(lambda r: r.get('placed_in_B'))}/{len(placed)}"
                  f"  (upright {k(lambda r: r.get('placed_in_B') and r.get('place_upright'))}, wholly inside "
                  f"{k(lambda r: r.get('placed_in_B') and r.get('place_whole_inside'))})")
            print(f"  outcomes: {[(r['start'], r['place'], r['place_off_cm']) for r in placed]}")
            print(f"  PICK-AND-PLACE success    : {k(lambda r: r.get('placed_in_B'))}/{len(rows)} starts")
            rf = np.array([r["place_off_rf_cm"] for r in placed if "place_off_rf_cm" in r])
            if len(rf):
                print(f"  rest point vs pad centre, robot frame: mean ({rf[:, 0].mean():+.1f}, {rf[:, 1].mean():+.1f}) cm, "
                      f"sd ({rf[:, 0].std():.1f}, {rf[:, 1].std():.1f}) -> to centre it: PLACE_SHIFT_X="
                      f"{place_shift()[0] + rf[:, 0].mean() / 100:.3f} PLACE_SHIFT_Y={place_shift()[1] + rf[:, 1].mean() / 100:.3f}")
    out = os.path.join(HERE, "..", "bench", "results",
                       ("carry_test.json" if STARTS.endswith("starts") else "carry_test_pp.json")
                       .replace(".json", _grab_tag() + ".json")
                       .replace(".json", ".json" if split == "train" else f"_{split}.json"))
    json.dump(dict(env={k: v for k, v in os.environ.items() if k.startswith("CARRY_")}, rows=rows),
              open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
