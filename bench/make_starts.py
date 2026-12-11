"""TEST-ONLY (reads ground truth). Builds the benchmark's start-state set.

Each start runs the full camera-only stack (search -> approach -> align -> settle -> turn)
from a seeded random box offset and robot heading, and saves the whole physics state at
the moment the wrap enters REACH (the trunk is about to lower). Controllers are then
compared from these identical states, so they all face the same parked situations.

Two tiers:
  nominal    random box offset (dx, dy) and robot heading; the stack parks as designed
  perturbed  same, plus an injected park-target error (distance and angle), standing in for
             a biased camera estimate. This is the error the README says the grab is fragile to.

Each tier is split into a train set (RL may see it) and a held-out test set (only scoring).

A single extra "reference" start (dx = dy = yaw = 0, no park error) is always made too:
bench/starts/reference_test_000.npz, for regression checks. Where the stack parks depends a little on
the renderer: made in the cloud (Linux, EGL) CMA-tuned lifts 9.36 cm from it; made on macOS (CGL) the
robot parks 1.9 cm further from the box and CMA-tuned topples it.

A third, "val" split (validation) can be added afterwards without touching the others. It is used
only to CHOOSE among training checkpoints (bench/select_ckpt.py), so that the test split stays an
untouched final exam:  python bench/make_starts.py --only val --n-val 30 --workers 6

Usage:  MUJOCO_GL=egl python3 bench/make_starts.py [n_train_per_tier] [n_test_per_tier] [workers]
Start states are physics snapshots: replay them with the MuJoCo version recorded in manifest.json.
"""
import json
import math
import os
import sys
import time
import multiprocessing as mp

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "starts")
TIERS = ("nominal", "perturbed")
# fixed seed bases so the set is reproducible; test seeds never overlap train seeds
SEED_BASE = {("nominal", "train"): 10_000, ("nominal", "test"): 20_000,
             ("perturbed", "train"): 30_000, ("perturbed", "test"): 40_000,
             ("nominal", "val"): 50_000, ("perturbed", "val"): 60_000}


def sample(tier, seed):
    if tier == "reference":
        return dict(dx=0.0, dy=0.0, yaw=0.0, park_dx=0.0, park_dangle=0.0)
    r = np.random.default_rng(seed)
    s = dict(dx=float(r.uniform(-0.12, 0.12)), dy=float(r.uniform(-0.08, 0.08)),
             yaw=float(r.uniform(-10, 10)), park_dx=0.0, park_dangle=0.0)
    if tier == "perturbed":
        s["park_dx"] = float(r.uniform(-0.03, 0.03))
        s["park_dangle"] = float(r.uniform(-3.0, 3.0))
    return s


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
    # nominal park target (module globals read by the stack every tick)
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
    # box placed as in dev/tune_snap.py (nominal spot, plus the sampled offset)
    d.qpos[gt.CUBE_J:gt.CUBE_J + 7] = [px0 + 0.45 + s["dx"], px0 * math.tan(math.radians(pa0)) + s["dy"],
                                       0.1005, 1, 0, 0, 0]
    mujoco.mj_forward(m, d); gt.settle(200)
    st = cv.AutonomousStack(verbose=False); st.start(); dt = m.opt.timestep
    name = f"{tier}_{split}_{idx:03d}"
    rec = dict(name=name, tier=tier, split=split, seed=seed, **s)
    t0 = time.time()
    while st.active and st.t < 60:
        d.ctrl[:] = 0; st.step(dt); mujoco.mj_step(m, d)
        if st.state == "wrap" and st.wrap.phase == "REACH":
            tr = gt.truth_in_torso()
            np.savez_compressed(os.path.join(OUT, name + ".npz"), qpos=d.qpos, qvel=d.qvel, ctrl=d.ctrl,
                                act=d.act, time=d.time, warm=d.qacc_warmstart, cur=np.array(core.current),
                                box=tr[:2], psi=st.psi)
            rec.update(ok=True, box_x=float(tr[0]), box_y=float(tr[1]), psi=float(st.psi),
                       stack_t=round(st.t, 1), wall=round(time.time() - t0, 1))
            return rec
    rec.update(ok=False, stack_state=st.state, reason=str(getattr(st, "reason", "")), stack_t=round(st.t, 1))
    return rec


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("n_train", nargs="?", type=int, default=60, help="train starts per tier")
    ap.add_argument("n_test", nargs="?", type=int, default=60, help="test starts per tier")
    ap.add_argument("workers_pos", nargs="?", type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--n-val", type=int, default=0, help="validation starts per tier")
    ap.add_argument("--only", default=None, help="comma list of splits to (re)make, e.g. 'val'; "
                                                 "the other splits' manifest entries are kept")
    a = ap.parse_args()
    workers = a.workers_pos or a.workers
    splits = set(a.only.split(",")) if a.only else {"train", "test", "reference"} | ({"val"} if a.n_val else set())
    if "val" in splits and not a.n_val:
        a.n_val = 30
    os.makedirs(OUT, exist_ok=True)
    jobs = []
    for tier in TIERS:
        for split, n in (("train", a.n_train), ("test", a.n_test), ("val", a.n_val)):
            if split in splits:
                jobs += [(tier, split, i, SEED_BASE[(tier, split)] + i) for i in range(n)]
    if "reference" in splits:
        jobs.append(("reference", "test", 0, 0))
    os.environ.setdefault("STACK_RENDER_EVERY", "25")
    os.environ.setdefault("VISION_FRAME", "160x120")
    t0 = time.time(); recs = []
    with mp.get_context("spawn").Pool(workers) as pool:
        for k, r in enumerate(pool.imap_unordered(make_one, jobs)):
            recs.append(r)
            print(f"[{k + 1}/{len(jobs)}] {r['name']} ok={r['ok']} t={time.time() - t0:.0f}s", flush=True)
    man_path = os.path.join(OUT, "manifest.json")
    made = {r["name"] for r in recs}
    if a.only and os.path.exists(man_path):        # keep every entry of the splits not remade
        with open(man_path) as f:
            old = json.load(f)
        recs += [r for r in old["starts"] if r["name"] not in made
                 and (r["split"] if r["tier"] != "reference" else "reference") not in splits]
    recs.sort(key=lambda r: r["name"])
    import mujoco
    json.dump(dict(created=time.strftime("%Y-%m-%d"), mujoco=mujoco.__version__, stack_render_every=os.environ["STACK_RENDER_EVERY"],
                   vision_frame=os.environ["VISION_FRAME"], starts=recs),
              open(man_path, "w"), indent=1)
    print("done", sum(r["ok"] for r in recs if r["name"] in made), "of", len(made), "made;",
          len(recs), "starts in the manifest")
