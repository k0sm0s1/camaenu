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
    log, _ = rollout.run(path, rollout.Scripted(rollout.CMA_TUNED, "cma"), camera_verify=False, early_stop=False)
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
    ctl = carry_drive.CarryToPad(wrap, prior=prior)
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
    return row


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
    print(f"\n{len(rows)} starts, {len(lifted)} lifted by the CMA grab ({time.time() - t0:.0f} s)")
    if lifted:
        print(f"  box still held at the end : {k(lambda r: r['held_at_end'])}/{len(lifted)}")
        print(f"  controller parked         : {k(lambda r: r['result'] == 'parked')}/{len(lifted)}")
        print(f"  box above pad B (success) : {k(lambda r: r['box_over_pad'])}/{len(lifted)}")
        print(f"  dropped during the drive  : {k(lambda r: r['drop_t'] is not None)}/{len(lifted)}")
        offs = [r["off_cm"] for r in lifted if r["result"] == "parked"]
        if offs:
            print(f"  parked: box-to-pad-centre median {np.median(offs):.1f} cm, max {max(offs):.1f} cm")
        print(f"  failures: {[ (r['start'], r['why']) for r in lifted if r['result'] != 'parked']}")
    out = os.path.join(HERE, "..", "bench", "results",
                       "carry_test.json" if STARTS.endswith("starts") else "carry_test_pp.json")
    json.dump(dict(env={k: v for k, v in os.environ.items() if k.startswith("CARRY_")}, rows=rows),
              open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
