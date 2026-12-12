"""TEST-ONLY (reads ground truth). Start states for pick-and-place (box on zone A -> zone B).

Like make_starts.py, plus: a yellow pad A under the box, a blue pad B 2-3 m from A in a random
direction, and the stack's look-around (one fast full turn before the grab, see
elephant_grasp_cv.AutonomousStack._lookaround) so the robot knows roughly which way B is. Saved at
the moment the wrap enters REACH, with the pad positions and what the robot learned:
    prior_phi     direction of B minus direction of the box, seen from the park spot (rad, + = left)
    prior_bearing where that puts B relative to the robot's nose at REACH: the look-around's fix,
                  carried forward by dead-reckoning the robot's own turn commands and the camera
                  fix of the box (AutonomousStack.pad_bearing_now); the carry uses it
    prior_range   distance to B (m)
and, for scoring only, the true bearing of B from the nose at REACH (true_bearing_deg).

Usage:  MUJOCO_GL=egl python3 bench/make_pp_starts.py [n_train] [n_val] [n_test] [workers]
        PP_OUT=starts_pp_nolook PP_LOOK=0 ...   same seeds, no look-around (control)
Output: bench/starts_pp/*.npz + manifest.json
"""
import json
import math
import os
import sys
import time
import multiprocessing as mp

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, os.environ.get("PP_OUT", "starts_pp"))
LOOK = os.environ.get("PP_LOOK", "1") != "0"     # PP_LOOK=0: same starts without the look-around (to measure its cost)
TIERS = ("nominal", "perturbed")
SEED_BASE = {("nominal", "train"): 110_000, ("nominal", "val"): 120_000, ("nominal", "test"): 130_000,
             ("perturbed", "train"): 140_000, ("perturbed", "val"): 150_000, ("perturbed", "test"): 160_000}
FLOOR = 4.5     # m: keep pad B inside the 10 x 10 m floor


def sample(tier, seed):
    r = np.random.default_rng(seed)
    s = dict(dx=float(r.uniform(-0.12, 0.12)), dy=float(r.uniform(-0.08, 0.08)),
             yaw=float(r.uniform(-10, 10)), park_dx=0.0, park_dangle=0.0,
             b_dist=float(r.uniform(2.0, 3.0)), b_dir=float(r.uniform(-math.pi, math.pi)))
    if tier == "perturbed":
        s["park_dx"] = float(r.uniform(-0.03, 0.03))
        s["park_dangle"] = float(r.uniform(-3.0, 3.0))
    return s


def _angle(v):
    return math.atan2(v[1], v[0])


def _wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def make_one(job):
    tier, split, idx, seed = job
    for p in ("sim", "dev"):
        sys.path.insert(0, os.path.join(HERE, "..", p))
    import mujoco
    import quadruped_grasp_core as core
    import elephant_grasp_cv as cv
    import ground_truth_eval as gt
    m, d = core.model, core.data
    s = sample(tier, seed)
    if not hasattr(cv, "_NOM"):
        cv._NOM = (cv.PARK_X, cv.PARK_ANGLE)
    px0, pa0 = cv._NOM
    cv.PARK_X = px0 + s["park_dx"]
    cv.PARK_ANGLE = pa0 + s["park_dangle"]
    cv.PARK_Y = cv.PARK_X * math.tan(math.radians(cv.PARK_ANGLE))
    cv.PARK_BEARING = math.atan2(cv.PARK_Y, cv.PARK_X)

    mujoco.mj_resetDataKeyframe(m, d, 0); core.reset_commands(); gt.settle(600)
    j = m.joint("torso_free").qposadr[0]; h = math.radians(s["yaw"])
    d.qpos[j + 3:j + 7] = [math.cos(h / 2), 0, 0, math.sin(h / 2)]; gt.settle(300)
    box = np.array([px0 + 0.45 + s["dx"], px0 * math.tan(math.radians(pa0)) + s["dy"]])
    d.qpos[gt.CUBE_J:gt.CUBE_J + 7] = [box[0], box[1], 0.1005, 1, 0, 0, 0]
    ang, dist = s["b_dir"], s["b_dist"]
    for _ in range(50):                                  # keep B on the floor
        b = box + dist * np.array([math.cos(ang), math.sin(ang)])
        if max(abs(b[0]), abs(b[1])) < FLOOR:
            break
        ang += 0.3
    pa, pb = m.body("pad_a").mocapid[0], m.body("pad_b").mocapid[0]
    d.mocap_pos[pa] = [box[0], box[1], 0.0005]
    d.mocap_pos[pb] = [b[0], b[1], 0.0005]
    mujoco.mj_forward(m, d); gt.settle(200)

    st = cv.AutonomousStack(verbose=False, look_for="blue" if LOOK else None); st.start(); dt = m.opt.timestep
    name = f"{tier}_{split}_{idx:03d}"
    rec = dict(name=name, tier=tier, split=split, seed=seed, **s)
    t0 = time.time()
    while st.active and st.t < 120:
        d.ctrl[:] = 0; st.step(dt); mujoco.mj_step(m, d)
        if st.state == "wrap" and st.wrap.phase == "REACH":
            tr = gt.truth_in_torso()
            p_r = d.xpos[core.torso_body][:2]; q = d.xpos[gt.CUBE][:2]
            q4 = d.xquat[core.torso_body]
            yaw_r = math.atan2(2 * (q4[0] * q4[3] + q4[1] * q4[2]), 1 - 2 * (q4[2] ** 2 + q4[3] ** 2))
            true_bear = _wrap(_angle(b - p_r) - yaw_r)
            true_phi = _wrap(_angle(b - p_r) - _angle(q - p_r))
            prior = st.pad_prior or {}
            ref = st.est if st.est is not None else st.ref_est           # camera fix of the box (no ground truth)
            now = st.pad_bearing_now((ref.x, ref.y)) if ref is not None else None
            prior_bear = now[0] if now else np.nan
            if now:
                prior["range"] = now[1]
            np.savez_compressed(os.path.join(OUT, name + ".npz"), qpos=d.qpos, qvel=d.qvel, ctrl=d.ctrl,
                                act=d.act, time=d.time, warm=d.qacc_warmstart, cur=np.array(core.current),
                                mocap=d.mocap_pos.copy(), box=tr[:2], psi=st.psi,
                                prior_phi=prior.get("phi_box", np.nan), prior_bearing=prior_bear, prior_range=prior.get("range", np.nan))
            rec.update(odo_yaw_deg=round(math.degrees(st._odo_yaw), 1), home=prior.get("home") if prior else None)
            qc = d.qpos[gt.CUBE_J + 3:gt.CUBE_J + 7]
            yc = math.atan2(2 * (qc[0] * qc[3] + qc[1] * qc[2]), 1 - 2 * (qc[2] ** 2 + qc[3] ** 2))
            rec["face_deg"] = round((math.degrees(yc - yaw_r) + 45) % 90 - 45, 1)   # stick's face angle to the robot (truth)
            rec.update(ok=True, box_x=float(tr[0]), box_y=float(tr[1]), psi=float(st.psi),
                       prior_phi_deg=None if not prior else round(math.degrees(prior["phi_box"]), 1),
                       prior_range=None if not prior else round(prior["range"], 2),
                       prior_sightings=prior.get("sightings", 0), lookaround_s=prior.get("turn_s"),
                       prior_bearing_deg=None if not prior else round(math.degrees(prior_bear), 1),
                       true_phi_deg=round(math.degrees(true_phi), 1),
                       true_bearing_deg=round(math.degrees(true_bear), 1),
                       true_range=round(float(np.linalg.norm(b - p_r)), 2),
                       stack_t=round(st.t, 1), wall=round(time.time() - t0, 1))
            if prior:
                rec["prior_err_deg"] = round(math.degrees(_wrap(prior_bear - true_bear)), 1)
            return rec
    rec.update(ok=False, stack_state=st.state, reason=str(getattr(st, "reason", "")), stack_t=round(st.t, 1))
    return rec


if __name__ == "__main__":
    a = [int(x) for x in sys.argv[1:]]
    n_train, n_val, n_test, workers = (a + [40, 20, 40, 2][len(a):])[:4]
    os.makedirs(OUT, exist_ok=True)
    os.environ.setdefault("STACK_RENDER_EVERY", "25")
    os.environ.setdefault("VISION_FRAME", "160x120")
    jobs = [(tier, split, i, SEED_BASE[(tier, split)] + i) for tier in TIERS
            for split, n in (("train", n_train), ("val", n_val), ("test", n_test)) for i in range(n)]
    t0 = time.time(); recs = []
    with mp.get_context("spawn").Pool(workers) as pool:
        for k, r in enumerate(pool.imap_unordered(make_one, jobs)):
            recs.append(r)
            extra = (f" B at {r.get('prior_bearing_deg')} deg (true {r.get('true_bearing_deg')})" if r["ok"] else
                     f" {r.get('reason')}")
            print(f"[{k + 1}/{len(jobs)}] {r['name']} ok={r['ok']}{extra} t={time.time() - t0:.0f}s", flush=True)
    recs.sort(key=lambda r: r["name"])
    import mujoco
    errs = [abs(r["prior_err_deg"]) for r in recs if r.get("prior_err_deg") is not None]
    json.dump(dict(created=time.strftime("%Y-%m-%d"), mujoco=mujoco.__version__,
                   stack_render_every=os.environ["STACK_RENDER_EVERY"], vision_frame=os.environ["VISION_FRAME"],
                   starts=recs), open(os.path.join(OUT, "manifest.json"), "w"), indent=1)
    ok = sum(r["ok"] for r in recs)
    print(f"done {ok} of {len(recs)} reached REACH; B located in "
          f"{sum(r.get('prior_sightings', 0) > 0 for r in recs if r['ok'])}/{ok}"
          + (f"; direction error median {np.median(errs):.1f} deg, max {max(errs):.1f} deg" if errs else ""))
