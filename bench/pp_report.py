"""Pick-and-place benchmark report: the full task (pick up at A, carry, put down inside B) on the
held-out TEST starts, for the CMA grab and the learned (PPO) grab, from dev/carry_test.py results.

    MUJOCO_GL=cgl CARRY_PLACE=1 CARRY_STARTS=starts_pp CARRY_SPLIT=test python dev/carry_test.py 1 6
    MUJOCO_GL=cgl CARRY_PLACE=1 CARRY_STARTS=starts_pp CARRY_SPLIT=test CARRY_GRAB=ppo:... python dev/carry_test.py 1 6
    python bench/pp_report.py            -> prints the table, writes bench/results/PP_REPORT.md

Every stage is counted over ALL starts (a stage fails if any earlier stage failed), so the numbers
multiply down the chain. Intervals are 95% Wilson; the CMA-vs-PPO comparison is an exact McNemar
test on the same starts.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from benchmark import wilson, mcnemar_exact   # noqa: E402

RES = os.path.join(HERE, "results")
FILES = {"CMA grab": "carry_test_pp_test.json", "Learned grab (PPO)": "carry_test_pp_ppo_test.json"}
STAGES = [
    ("lifted", lambda r: r.get("grab") == "lifted"),
    ("carried to B", lambda r: r.get("grab") == "lifted" and r.get("result") == "parked" and r.get("held_at_end")),
    ("put down inside B", lambda r: bool(r.get("placed_in_B"))),
    ("...wholly inside B", lambda r: bool(r.get("placed_in_B") and r.get("place_whole_inside"))),
]


def pct(k, n):
    lo, hi = wilson(k, n)
    return f"{k}/{n} ({100 * k / n:.0f}%, {100 * lo:.0f}-{100 * hi:.0f}%)"


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--add", action="append", default=[], metavar="NAME=FILE",
                    help="another column, e.g. 'Carry-trained RL=carry_test_pp_ppo_carry3_76000_test.json'")
    args = ap.parse_args()
    for a in args.add:
        k, v = a.split("=", 1)
        FILES[k] = v
    runs = {}
    for name, f in FILES.items():
        path = os.path.join(RES, f)
        if os.path.exists(path):
            runs[name] = {r["start"]: r for r in json.load(open(path))["rows"]}
    if not runs:
        sys.exit("no test results yet (run dev/carry_test.py with CARRY_SPLIT=test)")
    names = list(runs)
    starts = sorted(set.intersection(*(set(r) for r in runs.values())))
    lines = ["# Pick-and-place benchmark (held-out test starts)", "",
             f"{len(starts)} test starts (nominal + perturbed park), zone B 2-3 m away in any direction. "
             "Each stage counts over all starts; 95% Wilson intervals.", "",
             "| Stage | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for label, ok in STAGES:
        lines.append(f"| {label} | " + " | ".join(pct(sum(ok(runs[n][s]) for s in starts), len(starts)) for n in names) + " |")
    for tier in ("nominal", "perturbed"):
        ss = [s for s in starts if s.startswith(tier)]
        if ss:
            lines.append(f"| full task, {tier} only | " + " | ".join(
                pct(sum(STAGES[2][1](runs[n][s]) for s in ss), len(ss)) for n in names) + " |")
    import itertools
    lines.append("")
    for a, b in itertools.combinations(names, 2):
        only_a = sum(STAGES[2][1](runs[a][s]) and not STAGES[2][1](runs[b][s]) for s in starts)
        only_b = sum(STAGES[2][1](runs[b][s]) and not STAGES[2][1](runs[a][s]) for s in starts)
        lines += [f"Paired on the full task: only {a} succeeds on {only_a} starts, only {b} on {only_b}; "
                      f"exact McNemar p = {mcnemar_exact(only_a, only_b):.3g}."]
    for n in names:
        offs = sorted(runs[n][s]["place_off_cm"] for s in starts if runs[n][s].get("placed_in_B"))
        if offs:
            lines.append(f"- {n}: put-down distance from B's centre median {offs[len(offs) // 2]:.1f} cm, max {offs[-1]:.1f} cm.")
        why = {}
        for s in starts:
            r = runs[n][s]
            if STAGES[2][1](r):
                continue
            k = ("grab " + r["grab"]) if r.get("grab") != "lifted" else \
                ("dropped while carrying" if not r.get("held_at_end") else r.get("place", r.get("result")))
            why[k] = why.get(k, 0) + 1
        lines.append(f"- {n} failures: " + ", ".join(f"{v} {k}" for k, v in sorted(why.items(), key=lambda x: -x[1])))
    text = "\n".join(lines) + "\n"
    print(text)
    open(os.path.join(RES, "PP_REPORT.md"), "w").write(text)


if __name__ == "__main__":
    main()
