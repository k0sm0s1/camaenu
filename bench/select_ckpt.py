"""Choose a training checkpoint WITHOUT looking at the test split, then score it on the test split.

Picking "the checkpoint with the best test score" overstates it: with many checkpoints, one does
well on the test starts partly by luck. So the choice is made on a separate validation split
(bench/starts *_val_*, made with make_starts.py --only val), and only the chosen checkpoint's
test score is reported as the result.

    MUJOCO_GL=cgl python bench/select_ckpt.py --run first --workers 6

Steps:
  1. every checkpoint of bench/runs/<run> (+ cma for reference) on the VAL starts
     -> bench/results/<run>_val/          (re-uses runs already there)
  2. choose: highest val success; ties -> higher mean lift -> fewer decisions (earlier checkpoint)
  3. cma + the chosen checkpoint on the TEST starts -> bench/results/<run>_selected/
  4. writes bench/results/<run>_selection.json and prints the verdict
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")


def _bench(controllers, split, out, workers, limit=0):
    cmd = [sys.executable, os.path.join(HERE, "benchmark.py"), "--controllers", controllers, "--split", split,
           "--out", out, "--workers", str(workers), "--resume"] + (["--limit", str(limit)] if limit else [])
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    with open(os.path.join(out, "results.json")) as f:
        return json.load(f)


def choose(summary):
    """Best PPO controller id from a benchmark summary (see module docstring for the rule)."""
    def step(cid):
        m = re.search(r"_(\d+)$", cid)
        return int(m.group(1)) if m else 0
    cands = [c for c in summary if c.startswith("ppo:")]
    if not cands:
        raise SystemExit("no ppo checkpoints in the validation results")
    return max(cands, key=lambda c: (summary[c]["all"]["successes"], summary[c]["all"]["mean_lift_cm"], -step(c)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help=argparse.SUPPRESS)       # quick self-test only
    args = ap.parse_args()
    cks = glob.glob(os.path.join(HERE, "runs", args.run, "checkpoints", "*.zip"))
    if not cks:
        raise SystemExit(f"no checkpoints in bench/runs/{args.run}/checkpoints")
    pattern = os.path.join(HERE, "runs", args.run, "checkpoints", "*.zip")

    val = _bench(f"cma,ppo:{pattern}", "val", os.path.join(RESULTS, f"{args.run}_val"), args.workers, args.limit)
    best = choose(val["summary"])
    spec = val["controllers"][best]
    print(f"\nchosen on validation: {best}  "
          f"({val['summary'][best]['all']['successes']}/{val['summary'][best]['all']['n']} val lifts; "
          f"cma {val['summary']['cma']['all']['successes']}/{val['summary']['cma']['all']['n']})\n", flush=True)

    test = _bench(f"cma,{spec}", "test", os.path.join(RESULTS, f"{args.run}_selected"), args.workers, args.limit)
    s, c = test["summary"][best]["all"], test["summary"]["cma"]["all"]
    pair = [p for p in test["paired"] if p["b"] == best and p["tier"] == "all"][0]
    sel = dict(run=args.run, chosen=best, chosen_path=os.path.relpath(spec[4:], HERE),
               rule="highest validation success; ties: higher mean lift, then earlier checkpoint",
               validation={k: dict(successes=v["all"]["successes"], n=v["all"]["n"],
                                   wilson95=v["all"]["wilson95"], mean_lift_cm=v["all"]["mean_lift_cm"])
                           for k, v in val["summary"].items()},
               test=dict(chosen=dict(successes=s["successes"], n=s["n"], wilson95=s["wilson95"],
                                     mean_lift_cm=s["mean_lift_cm"]),
                         cma=dict(successes=c["successes"], n=c["n"], wilson95=c["wilson95"],
                                  mean_lift_cm=c["mean_lift_cm"]),
                         paired_vs_cma=pair),
               platform=test.get("platform"))
    with open(os.path.join(RESULTS, f"{args.run}_selection.json"), "w") as f:
        json.dump(sel, f, indent=1)
    verdict = ("better than cma" if pair["mcnemar_p"] < 0.05 and pair["b_only_success"] > pair["a_only_success"]
               else "worse than cma" if pair["mcnemar_p"] < 0.05 else "not distinguishable from cma")
    print(f"TEST: {best} lifted {s['successes']}/{s['n']} ({100 * s['success_rate']:.0f}%, 95% "
          f"{100 * s['wilson95'][0]:.0f}-{100 * s['wilson95'][1]:.0f}%) vs cma {c['successes']}/{c['n']}; "
          f"only cma {pair['a_only_success']}, only ppo {pair['b_only_success']}, McNemar p={pair['mcnemar_p']} "
          f"-> {verdict}")


if __name__ == "__main__":
    main()
