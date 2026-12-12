"""TEST-ONLY (scores with ground truth). Grab + carry score for controllers and checkpoints.

Each controller grabs from each start, then the carry shake (carry_shake.py) is run on every
lifted box. The carry plan for a start is seeded by the start's name, so every controller
gets the same turns and drive. Success = still held after the carry.

    # choose a checkpoint of the carry-trained run on the validation starts
    MUJOCO_GL=cgl python bench/select_carry.py --controllers "cma,ppo:bench/runs/carry/checkpoints/*.zip" --split val
    # check that the shake predicts real carries: same starts as dev/carry_test.py
    MUJOCO_GL=cgl python bench/select_carry.py --controllers cma,ppo:<zip> --starts-dir bench/starts_pp --split train

Writes bench/results/select_carry_<split>.json and prints a table; with --choose it also names
the checkpoint with the most boxes held (ties: the earlier checkpoint).
"""
import argparse
import glob
import json
import os
import re
import sys
import time
import zlib
import multiprocessing as mp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
_CACHE = {}


def _job(job):
    cid, spec, path = job
    os.environ.setdefault("VISION_FRAME", "160x120")
    sys.path.insert(0, HERE)
    import numpy as np
    import rollout
    import benchmark
    import carry_shake
    if spec not in _CACHE:
        _CACHE[spec] = benchmark.make_controller(spec)
    t0 = time.time()
    log, _ = rollout.run(path, _CACHE[spec], camera_verify=False, early_stop=False)
    name = os.path.basename(path)[:-4]
    row = dict(controller=cid, start=name, grab=log["label"], lift_cm=log["final_lift_cm"])
    if log["label"] == "lifted":
        held, info = carry_shake.shake(rollout.LAST_WRAP, np.random.default_rng(zlib.crc32(name.encode())))
        row.update(info)
    else:
        row["carry_held"] = False
    row["wall_s"] = round(time.time() - t0, 1)
    return row


def _ckpt_key(cid):
    m = re.search(r"ppo_(\d+)", cid)
    return int(m.group(1)) if m else -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--controllers", required=True, help="comma list: cma, pre, ppo:<zip or glob>")
    ap.add_argument("--starts-dir", default=os.path.join(HERE, "starts"))
    ap.add_argument("--split", default="val")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--every", type=int, default=0, help="only checkpoints whose number is a multiple of this")
    ap.add_argument("--choose", action="store_true")
    args = ap.parse_args()
    import benchmark
    ctrls = benchmark.expand_controllers(args.controllers)
    if args.every:
        ctrls = {k: v for k, v in ctrls.items() if _ckpt_key(k) < 0 or _ckpt_key(k) % args.every == 0}
    paths = sorted(glob.glob(os.path.join(args.starts_dir, f"*_{args.split}_*.npz")))
    jobs = [(cid, spec, p) for p in paths for cid, spec in ctrls.items()]
    print(f"{len(ctrls)} controllers x {len(paths)} starts = {len(jobs)} grabs+carries", flush=True)
    rows, t0 = [], time.time()
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for k, r in enumerate(pool.imap_unordered(_job, jobs)):
            rows.append(r)
            if (k + 1) % 50 == 0:
                print(f"  {k + 1}/{len(jobs)}  {time.time() - t0:.0f}s", flush=True)
    summary = {}
    for cid in ctrls:
        rs = [r for r in rows if r["controller"] == cid]
        lifted = sum(r["grab"] == "lifted" for r in rs)
        held = sum(r["carry_held"] for r in rs)
        summary[cid] = dict(n=len(rs), lifted=lifted, held=held)
    lo_hi = benchmark.wilson
    print(f"\n{'controller':40s} lifted   held after carry")
    for cid, s in sorted(summary.items(), key=lambda kv: (_ckpt_key(kv[0]), kv[0])):
        lo, hi = lo_hi(s["held"], s["n"])
        print(f"{cid:40s} {s['lifted']:3d}/{s['n']}  {s['held']:3d}/{s['n']} ({100 * s['held'] / s['n']:.0f}%, "
              f"{100 * lo:.0f}-{100 * hi:.0f}%)")
    out = dict(split=args.split, starts_dir=os.path.relpath(args.starts_dir, HERE), summary=summary, rows=rows)
    if args.choose:
        cands = [c for c in summary if c.startswith("ppo")]
        best = max(cands, key=lambda c: (summary[c]["held"], summary[c]["lifted"], -_ckpt_key(c)))
        out["chosen"] = dict(controller=best, spec=ctrls[best], **summary[best])
        print(f"\nchosen on {args.split}: {best} ({summary[best]['held']}/{summary[best]['n']} held)")
    tag = os.path.basename(os.path.normpath(args.starts_dir))
    fn = os.path.join(HERE, "results", f"select_carry_{tag}_{args.split}.json")
    json.dump(out, open(fn, "w"), indent=1)
    print("wrote", os.path.relpath(fn))


if __name__ == "__main__":
    main()
