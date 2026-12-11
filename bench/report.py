"""Charts and a results page from the benchmark outputs (no simulation; seconds to run).

    python bench/report.py --run first

Reads (whatever exists):
    bench/results/results.json, results.csv          pre-search vs cma on the test starts
    bench/results/<run>/results.json, results.csv    cma + every checkpoint on the test starts
    bench/results/<run>_val/results.json             every checkpoint on the validation starts
    bench/results/<run>_selection.json               the checkpoint chosen on validation (select_ckpt.py)
    bench/runs/<run>/train_log.csv                   training-time success (with exploration noise)
Writes:
    bench/results/figures/learning_curve.png         test success per checkpoint with 95% bands
    bench/results/figures/outcomes.png               outcome labels per controller
    bench/results/figures/per_start.png              which test starts each controller lifts
    bench/results/REPORT.md                          tables: headline, tiers, failure types,
                                                     camera self-check, hardest starts
"""
import argparse
import csv
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                    # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FIG = os.path.join(RES, "figures")
LABELS = ("lifted", "lifted_tilted", "dropped", "toppled", "pushed", "missed")

# validated categorical slots (light surface), fixed order; text stays in text inks
C_PPO, C_VAL, C_CMA = "#257de0", "#f47230", "#00b894"
C_LABEL = dict(zip(LABELS, ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17")))
INK, INK2, GRID, MISS = "#191919", "#666666", "#e6e6e6", "#dcdcdc"

plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight"})


def _load(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f) if path.endswith(".json") else list(csv.DictReader(f))


def _step(cid):
    m = re.search(r"_(\d+)$", cid)
    return int(m.group(1)) if m else None


def _pct(s):
    return f"{100 * s['success_rate']:.0f}%"


def _ci(s):
    return f"{100 * s['wilson95'][0]:.0f}–{100 * s['wilson95'][1]:.0f}%"


def learning_curve(run, test, val, sel, train_log, pre):
    ck = sorted((c for c in test["summary"] if c.startswith("ppo:")), key=_step)
    x = [_step(c) / 1000 for c in ck]
    fig, ax = plt.subplots(figsize=(8, 4.2))

    def band(xs, summ, ids, color, label, ls="-", marker="o"):
        ys = [100 * summ[c]["all"]["success_rate"] for c in ids]
        lo = [100 * summ[c]["all"]["wilson95"][0] for c in ids]
        hi = [100 * summ[c]["all"]["wilson95"][1] for c in ids]
        ax.fill_between(xs, lo, hi, color=color, alpha=0.13, linewidth=0)
        ax.plot(xs, ys, ls, color=color, lw=2, marker=marker, ms=6, mec="white", mew=1.5, label=label)
        return ys

    cma = test["summary"]["cma"]["all"]
    ax.axhspan(100 * cma["wilson95"][0], 100 * cma["wilson95"][1], color=C_CMA, alpha=0.10, lw=0)
    ax.axhline(100 * cma["success_rate"], color=C_CMA, lw=2, label=f"CMA-tuned recipe ({_pct(cma)})")
    if pre:
        p = pre["summary"]["pre"]["all"]
        ax.axhline(100 * p["success_rate"], color=INK2, lw=1.5, ls=(0, (4, 3)),
                   label=f"pre-search recipe ({_pct(p)})")
    if train_log:
        tx = [int(r["decisions"]) / 1000 for r in train_log]
        ty = [100 * float(r["train_success"]) for r in train_log]
        ax.plot(tx, ty, color="#9c9c9c", lw=1, label="training episodes (with exploration noise)")
    ys = band(x, test["summary"], ck, C_PPO, "PPO checkpoint, test starts (95% band)")
    if val:
        vk = sorted((c for c in val["summary"] if c.startswith("ppo:")), key=_step)
        band([_step(c) / 1000 for c in vk], val["summary"], vk, C_VAL, "PPO checkpoint, validation starts",
             ls="--", marker="s")
    if sel and sel["chosen"] in ck:
        i = ck.index(sel["chosen"])
        ax.plot([x[i]], [ys[i]], "o", ms=14, mfc="none", mec=INK, mew=1.5)
        ax.annotate(f"chosen on validation:\n{sel['chosen'].split('/')[-1]}, test {ys[i]:.0f}%",
                    (x[i], ys[i]), xytext=(-10, -42), textcoords="offset points", ha="right", color=INK,
                    fontsize=9, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.set_xlabel("training decisions (thousands)")
    ax.set_ylabel("boxes lifted (%)")
    ax.set_ylim(0, 100)
    ax.set_title(f"PPO run '{run}': success on held-out starts through training", loc="left", color=INK)
    ax.legend(loc="lower right", fontsize=8.5)
    fig.savefig(os.path.join(FIG, "learning_curve.png"))
    plt.close(fig)


def outcomes(rows_by_ctrl, order):
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(order) + 1.2))
    for yi, (name, cid) in enumerate(order):
        rs = rows_by_ctrl[cid]
        left = 0
        for lab in LABELS:
            n = sum(r["label"] == lab for r in rs)
            if n:
                ax.barh(yi, n, left=left, color=C_LABEL[lab], edgecolor="white", linewidth=2, height=0.62)
                if n >= 4:
                    ax.text(left + n / 2, yi, str(n), ha="center", va="center", fontsize=8.5,
                            color="white" if lab in ("lifted", "dropped") else INK)
                left += n
    ax.set_yticks(range(len(order)), [n for n, _ in order])
    ax.invert_yaxis()
    ax.set_xlabel("test starts (120)")
    ax.grid(axis="y", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=C_LABEL[lab]) for lab in LABELS]
    ax.legend(handles, [lab.replace("_", " ") for lab in LABELS], ncol=6, loc="upper left",
              bbox_to_anchor=(0, 1.16), fontsize=8.5, handlelength=1.2, columnspacing=1.2)
    ax.set_title("How each grab ended (ground truth)", loc="left", color=INK, pad=28)
    fig.savefig(os.path.join(FIG, "outcomes.png"))
    plt.close(fig)


def per_start(rows_by_ctrl, order):
    starts = sorted({r["start"] for cid in rows_by_ctrl for r in rows_by_ctrl[cid]})
    ok = {cid: {r["start"]: r["success"] == "True" for r in rows_by_ctrl[cid]} for _, cid in order}
    score = {s: sum(ok[cid].get(s, False) for _, cid in order) for s in starts}
    cols = sorted(starts, key=lambda s: (score[s], s))
    fig, ax = plt.subplots(figsize=(10, 0.28 * len(order) + 1.4))
    for yi, (_, cid) in enumerate(order):
        for xi, s in enumerate(cols):
            ax.add_patch(plt.Rectangle((xi, yi), 0.9, 0.86, color=C_PPO if ok[cid].get(s) else MISS, lw=0))
    ax.set_xlim(0, len(cols)); ax.set_ylim(len(order), 0)
    ax.set_yticks([i + 0.43 for i in range(len(order))], [n for n, _ in order], fontsize=8)
    ax.set_xticks([]); ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    never = [s for s in cols if score[s] == 0]
    ax.set_xlabel(f"the 120 test starts, hardest on the left  ·  blue = lifted, grey = not lifted  ·  "
                  f"{len(never)} starts no controller lifts", color=INK2)
    ax.set_title("Which starts each controller lifts", loc="left", color=INK)
    fig.savefig(os.path.join(FIG, "per_start.png"))
    plt.close(fig)
    return never


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="first")
    args = ap.parse_args()
    os.makedirs(FIG, exist_ok=True)
    pre = _load(os.path.join(RES, "results.json"))
    pre_rows = _load(os.path.join(RES, "results.csv")) or []
    test = _load(os.path.join(RES, args.run, "results.json"))
    test_rows = _load(os.path.join(RES, args.run, "results.csv"))
    if not test:
        raise SystemExit(f"run the benchmark on bench/runs/{args.run} checkpoints first (see train_ppo.py)")
    val = _load(os.path.join(RES, f"{args.run}_val", "results.json"))
    sel = _load(os.path.join(RES, f"{args.run}_selection.json"))
    train_log = _load(os.path.join(HERE, "runs", args.run, "train_log.csv"))

    by = {}
    for r in test_rows + [r for r in pre_rows if r["controller"] == "pre"]:
        by.setdefault(r["controller"], []).append(r)
    ck = sorted((c for c in by if c.startswith("ppo:")), key=_step)
    chosen = sel["chosen"] if sel and sel["chosen"] in by else None
    final = chosen or ck[-1]
    learning_curve(args.run, test, val, sel, train_log, pre)
    short = [("pre-search", "pre")] if "pre" in by else []
    short += [("CMA-tuned", "cma"), ("PPO untrained", ck[0]),
              (("PPO chosen " if chosen else "PPO last ") + final.split("/")[-1].replace("ppo_", "@"), final)]
    outcomes(by, short)
    grid = short[:2] + [(c.split("/")[-1].replace("ppo_", "PPO @"), c) for c in ck]
    never = per_start(by, grid)

    summ = dict(test["summary"])
    if pre:
        summ["pre"] = pre["summary"]["pre"]
    L = [f"# Benchmark report: run `{args.run}`", "",
         f"Platform {test.get('platform')}, MuJoCo {test.get('mujoco')}, git {test.get('git_commit')}, "
         f"{test['summary']['cma']['all']['n']} held-out test starts (60 nominal + 60 perturbed). "
         "Success = box ≥ 3 cm up and within ~45° of upright at the end (simulator ground truth).", ""]
    if sel:
        t, pr = sel["test"], sel["test"]["paired_vs_cma"]
        L += ["## Headline (checkpoint chosen on validation, scored once on test)", "",
              f"- Chosen: **{sel['chosen']}** (rule: {sel['rule']}).",
              f"- Test: **{t['chosen']['successes']}/{t['chosen']['n']}** lifted "
              f"(95% {100 * t['chosen']['wilson95'][0]:.0f}–{100 * t['chosen']['wilson95'][1]:.0f}%) vs CMA "
              f"{t['cma']['successes']}/{t['cma']['n']} "
              f"({100 * t['cma']['wilson95'][0]:.0f}–{100 * t['cma']['wilson95'][1]:.0f}%).",
              f"- Same starts: only CMA lifted {pr['a_only_success']}, only PPO lifted {pr['b_only_success']}; "
              f"exact McNemar p = {pr['mcnemar_p']}.", ""]
    L += ["## Success by controller and tier", "",
          "| Controller | Nominal | Perturbed | All | 95% CI (all) | Mean lift, all runs (cm) |", "|---|---|---|---|---|---|"]
    for name, cid in short:
        s = summ[cid]
        L.append(f"| {name} | {s['nominal']['successes']}/{s['nominal']['n']} | {s['perturbed']['successes']}/"
                 f"{s['perturbed']['n']} | **{_pct(s['all'])}** | {_ci(s['all'])} | {s['all']['mean_lift_cm']} |")
    L += ["", "## Every checkpoint on the test starts (learning curve data)", "",
          "| Checkpoint | Lifted | 95% CI | Only CMA / only PPO | McNemar p vs CMA |", "|---|---|---|---|---|"]
    pairs = {p["b"]: p for p in test["paired"] if p["tier"] == "all" and p["a"] == "cma"}
    for c in ck:
        s, p = summ[c]["all"], pairs.get(c)
        L.append(f"| {c.split('/')[-1]} | {s['successes']}/{s['n']} ({_pct(s)}) | {_ci(s)} | "
                 f"{p['a_only_success']} / {p['b_only_success']} | {p['mcnemar_p']} |")
    L += ["", "## How grabs end", "", "| Controller | " + " | ".join(LABELS) + " |",
          "|---|" + "---|" * len(LABELS)]
    for name, cid in short:
        L.append(f"| {name} | " + " | ".join(str(summ[cid]["all"]["labels"][lab]) for lab in LABELS) + " |")
    L += ["", "## The robot's own camera check vs ground truth", "",
          "TP = says lifted and was; FP = says lifted but was not; FN = says not lifted but was.", "",
          "| Controller | TP | FP | FN | TN | Agreement |", "|---|---|---|---|---|---|"]
    for name, cid in short:
        cc = summ[cid]["all"]["camera_check"]
        L.append(f"| {name} | {cc['TP']} | {cc['FP']} | {cc['FN']} | {cc['TN']} | {100 * cc['accuracy']:.0f}% |")
    L += ["", f"## Starts no controller lifts ({len(never)})", "",
          ", ".join(f"`{s}`" for s in never) or "none", "",
          "![learning curve](figures/learning_curve.png)", "", "![outcomes](figures/outcomes.png)", "",
          "![per start](figures/per_start.png)", ""]
    with open(os.path.join(RES, "REPORT.md"), "w") as f:
        f.write("\n".join(L))
    print(f"wrote {FIG}/learning_curve.png, outcomes.png, per_start.png and {RES}/REPORT.md")


if __name__ == "__main__":
    main()
