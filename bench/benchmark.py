"""TEST-ONLY (scores with ground truth). Benchmark harness: every controller on every held-out start.

Runs each controller on the same saved start states (bench/starts, split 'test' by default), in a
fixed order, and writes:
    bench/results/results.csv    one row per (controller, start): outcome label, lift, tilt, slide,
                                 the robot's own camera verdict, the start's true box position
    bench/results/results.json   run config + per controller x tier summary:
                                 success rate with a 95% Wilson interval, mean lift, label counts,
                                 camera-check confusion matrix vs ground truth; paired McNemar
                                 tests between controllers (same starts); start-set reliability
It also prints the summary as a markdown table.

Usage (from the repo root):
    MUJOCO_GL=cgl python bench/benchmark.py                       # macOS; pre + cma on all test starts
    MUJOCO_GL=egl python3 bench/benchmark.py --workers 2          # Linux
    python bench/benchmark.py --controllers cma --limit 5         # quick look
    python bench/benchmark.py --resume                            # skip runs already in results.csv

Controllers: 'pre' (pre-search hand-tuned), 'cma' (CMA-tuned defaults), and PPO checkpoints as
'ppo:<path or glob>', e.g. --controllers "cma,ppo:bench/runs/first/checkpoints/*.zip" (expanded and
sorted by training step; reported as ppo:<run>/ppo_<step>). A PPO controller sees camera features
only and acts deterministically.
"""
import glob
import re
import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
import multiprocessing as mp

HERE = os.path.dirname(os.path.abspath(__file__))
STARTS_DIR = os.path.join(HERE, "starts")
OUT_DIR = os.path.join(HERE, "results")
LABELS = ("lifted", "lifted_tilted", "dropped", "toppled", "pushed", "missed")
CSV_FIELDS = ("controller", "start", "tier", "seed", "label", "success", "final_lift_cm", "final_up", "min_up",
              "peak_lift_cm", "slide_cm", "camera_says_lifted", "grip_segments_at_cinch", "grip_segments_end",
              "box_x", "box_y", "dx", "dy", "yaw", "park_dx", "park_dangle", "sim_s", "wall_s")


# ------------------------------------------------------------------ statistics
def wilson(k, n, z=1.959964):
    """95% Wilson score interval for k successes out of n."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, mid - half), min(1.0, mid + half))


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value from the discordant counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


# ------------------------------------------------------------------ controllers (built inside workers)
def make_controller(spec):
    import rollout
    if spec == "pre":
        return rollout.Scripted(rollout.PRE_SEARCH, "pre")
    if spec == "cma":
        return rollout.Scripted(rollout.CMA_TUNED, "cma")
    if spec.startswith("ppo:"):
        return PPOController(spec[4:])
    raise ValueError(f"unknown controller '{spec}'")


class PPOController:
    """A trained residual policy: camera features in, deterministic residual action out."""

    def __init__(self, path):
        import grab_env                            # noqa: F401  (sets VISION_FRAME/MUJOCO_GL defaults)
        import asym_policy                         # noqa: F401  (the policy class the checkpoint refers to)
        from stable_baselines3 import PPO
        import torch
        torch.set_num_threads(1)
        self.policy = PPO.load(path, device="cpu").policy
        self.policy.set_training_mode(False)

    def reset(self, info):
        return None

    def decide(self, phase, obs):
        import grab_env
        return grab_env.action_to_override(self.policy.camera_only_action(obs), phase)


def expand_controllers(text):
    """'cma,ppo:runs/x/checkpoints/*.zip' -> ordered {display id: spec}."""
    out = {}
    for c in (c.strip() for c in text.split(",")):
        if not c:
            continue
        if not c.startswith("ppo:"):
            out[c] = c
            continue
        paths = sorted(glob.glob(c[4:]) or [c[4:]],
                       key=lambda p: int(m.group(1)) if (m := re.search(r"_(\d+)\.zip$", p)) else -1)
        for p in paths:
            if not os.path.exists(p):
                raise SystemExit(f"no checkpoint {p}")
            run = os.path.basename(os.path.dirname(os.path.dirname(os.path.abspath(p))))
            out[f"ppo:{run}/{os.path.basename(p)[:-4]}"] = "ppo:" + os.path.abspath(p)
    return out


_CACHE = {}


def run_job(job):
    cid, spec, rec = job
    sys.path.insert(0, HERE)
    import rollout
    if spec not in _CACHE:
        _CACHE[spec] = make_controller(spec)
    t0 = time.time()
    log, _ = rollout.run(os.path.join(STARTS_DIR, rec["name"] + ".npz"), _CACHE[spec],
                         start_info=rec, camera_verify=True)
    row = {k: log.get(k) for k in CSV_FIELDS if k in log}
    row.update(controller=cid, start=rec["name"], tier=rec["tier"], seed=rec["seed"],
               box_x=rec.get("box_x"), box_y=rec.get("box_y"), dx=rec["dx"], dy=rec["dy"], yaw=rec["yaw"],
               park_dx=rec["park_dx"], park_dangle=rec["park_dangle"], wall_s=round(time.time() - t0, 1))
    return row


# ------------------------------------------------------------------ summary
def _bool(v):
    return v if isinstance(v, bool) or v is None else str(v) == "True"


def summarise(rows, controllers, tiers):
    out = {}
    for c in controllers:
        out[c] = {}
        for tier in list(tiers) + ["all"]:
            rs = [r for r in rows if r["controller"] == c and (tier == "all" or r["tier"] == tier)]
            n = len(rs)
            k = sum(_bool(r["success"]) for r in rs)
            lo, hi = wilson(k, n)
            conf = dict(TP=0, FP=0, FN=0, TN=0, no_view=0)
            for r in rs:
                cam, ok = _bool(r.get("camera_says_lifted")), _bool(r["success"])
                if cam is None:
                    conf["no_view"] += 1
                else:
                    conf[("T" if cam == ok else "F") + ("P" if cam else "N")] += 1
            judged = n - conf["no_view"]
            out[c][tier] = dict(
                n=n, successes=k, success_rate=round(k / n, 4) if n else None,
                wilson95=[round(lo, 4), round(hi, 4)],
                mean_lift_cm=round(sum(float(r["final_lift_cm"]) for r in rs) / n, 2) if n else None,
                labels={lab: sum(r["label"] == lab for r in rs) for lab in LABELS},
                camera_check=dict(conf, accuracy=round((conf["TP"] + conf["TN"]) / judged, 4) if judged else None))
    return out


def paired(rows, controllers, tiers, baseline=None):
    """McNemar of the baseline against each other controller (or every pair if baseline is None),
    over the starts both were run on."""
    res = []
    by = {(r["controller"], r["start"]): _bool(r["success"]) for r in rows}
    tier_of = {r["start"]: r["tier"] for r in rows}
    if baseline in controllers:
        pairs = [(baseline, b) for b in controllers if b != baseline]
    else:
        pairs = [(a, b) for i, a in enumerate(controllers) for b in controllers[i + 1:]]
    for a, b in pairs:
        for tier in list(tiers) + ["all"]:
            starts = [s for s in tier_of if (tier == "all" or tier_of[s] == tier)
                      and (a, s) in by and (b, s) in by]
            only_a = sum(by[(a, s)] and not by[(b, s)] for s in starts)
            only_b = sum(by[(b, s)] and not by[(a, s)] for s in starts)
            res.append(dict(a=a, b=b, tier=tier, n=len(starts), a_only_success=only_a,
                            b_only_success=only_b, mcnemar_p=round(mcnemar_exact(only_a, only_b), 5)))
    return res


def markdown(summary, pairs, tiers):
    lines = ["| Controller | Tier | n | Success | 95% CI | Mean lift (cm) | Labels (lifted/tilted/dropped/toppled/pushed/missed) | Camera check acc. |",
             "|---|---|---|---|---|---|---|---|"]
    for c, per in summary.items():
        for tier in list(tiers) + ["all"]:
            s = per[tier]
            if not s["n"]:
                continue
            labs = "/".join(str(s["labels"][lab]) for lab in LABELS)
            acc = s["camera_check"]["accuracy"]
            lines.append(f"| {c} | {tier} | {s['n']} | {s['successes']} ({100 * s['success_rate']:.0f}%) | "
                         f"{100 * s['wilson95'][0]:.0f}-{100 * s['wilson95'][1]:.0f}% | {s['mean_lift_cm']} | {labs} | "
                         f"{'-' if acc is None else f'{100 * acc:.0f}%'} |")
    if pairs:
        lines += ["", "| A vs B | Tier | Paired starts | Only A lifted | Only B lifted | McNemar p |", "|---|---|---|---|---|---|"]
        for p in pairs:
            lines.append(f"| {p['a']} vs {p['b']} | {p['tier']} | {p['n']} | {p['a_only_success']} | "
                         f"{p['b_only_success']} | {p['mcnemar_p']} |")
    return "\n".join(lines)


# ------------------------------------------------------------------ main
def _git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=HERE, capture_output=True,
                              text=True, timeout=10).stdout.strip() or None
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--controllers", default="pre,cma", help="comma-separated, run in this order")
    ap.add_argument("--split", default="test")
    ap.add_argument("--tiers", default="nominal,perturbed")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="only the first N starts per tier (quick look)")
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--baseline", default="cma", help="paired tests compare this controller with each other one")
    ap.add_argument("--resume", action="store_true", help="keep rows already in results.csv, run only the rest")
    args = ap.parse_args()
    specs = expand_controllers(args.controllers)
    controllers = list(specs)
    tiers = [t.strip() for t in args.tiers.split(",") if t.strip()]

    os.environ.setdefault("VISION_FRAME", "160x120")
    with open(os.path.join(STARTS_DIR, "manifest.json")) as f:
        man = json.load(f)
    if man.get("vision_frame") and man["vision_frame"] != os.environ["VISION_FRAME"]:
        print(f"WARNING: starts were made with VISION_FRAME={man['vision_frame']}")
    starts = []
    for tier in tiers:
        rs = sorted((r for r in man["starts"] if r["tier"] == tier and r["split"] == args.split and r.get("ok")),
                    key=lambda r: r["name"])
        starts += rs[:args.limit] if args.limit else rs
    if not starts:
        sys.exit(f"no '{args.split}' starts for tiers {tiers} in the manifest")

    os.makedirs(args.out, exist_ok=True)
    csv_path = os.path.join(args.out, "results.csv")
    rows = []
    if args.resume and os.path.exists(csv_path):
        with open(csv_path) as f:
            rows = [r for r in csv.DictReader(f) if r["controller"] in controllers]
    done = {(r["controller"], r["start"]) for r in rows}
    jobs = [(c, specs[c], s) for c in controllers for s in starts if (c, s["name"]) not in done]
    print(f"{len(jobs)} runs ({len(done)} already done): {len(controllers)} controllers x {len(starts)} starts, "
          f"{args.workers} workers", flush=True)

    t0 = time.time()
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
        f.flush()
        with mp.get_context("spawn").Pool(args.workers) as pool:
            for i, row in enumerate(pool.imap(run_job, jobs)):        # imap keeps the fixed job order
                rows.append(row); w.writerow(row); f.flush()
                print(f"[{i + 1}/{len(jobs)}] {row['controller']} {row['start']}  {row['label']:13s} "
                      f"lift {row['final_lift_cm']:6.2f} cm  camera={row['camera_says_lifted']}  "
                      f"t={time.time() - t0:.0f}s", flush=True)

    rows.sort(key=lambda r: (controllers.index(r["controller"]), r["start"]))
    summary = summarise(rows, controllers, tiers)
    pairs = paired(rows, controllers, tiers, args.baseline)
    import mujoco
    n_tried = sum(r["split"] == args.split and r["tier"] in tiers for r in man["starts"])
    n_ok = sum(r["split"] == args.split and r["tier"] in tiers and r.get("ok") for r in man["starts"])
    import platform
    result = dict(created=time.strftime("%Y-%m-%d %H:%M"), git_commit=_git_commit(),
                  platform=f"{platform.system()}-{platform.machine()}", mujoco=mujoco.__version__,
                  starts_mujoco=man.get("mujoco"), vision_frame=os.environ["VISION_FRAME"], split=args.split,
                  tiers=tiers, controllers=specs, limit=args.limit or None,
                  start_set=dict(attempted=n_tried, reached_reach=n_ok,
                                 note="starts where the camera-only stack failed to park are excluded from scoring"),
                  success_definition="lift >= 3 cm and cos(tilt) >= 0.70 at the end (ground truth)",
                  summary=summary, paired=pairs, wall_s=round(time.time() - t0, 1))
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(result, f, indent=1)
    table = markdown(summary, pairs, tiers)
    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write(table + "\n")
    print("\n" + table)
    print(f"\nstart set: {n_ok} of {n_tried} '{args.split}' starts reached REACH; wrote {args.out}/")


if __name__ == "__main__":
    main()
