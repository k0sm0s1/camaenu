"""Charts for the v3 pick-and-place results (README and docs).

    python3 bench/make_figures_pp.py [--results bench/results] [--out docs/images]

Reads the test runs of the three grabs (carry_test_pp_*test.json), the carry-trained run's training log
(carry3_train_log.csv) and its validation sweep (select_carry_starts_val.json). Writes:
    pp_funnel.png      how many of the 120 test runs survive each stage, per grab
    pp_training.png    carry-trained PPO: held-after-carry during training, and validation per checkpoint
    pp_landing.png     where the box ended up, relative to the centre of zone B
"""
import argparse
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                     # noqa: E402
import numpy as np                                  # noqa: E402

# categorical palette (validated: CVD-safe for all three pairs); text never wears series colour
C = {"CMA": "#257de0", "v2 PPO": "#f47230", "carry-trained PPO": "#00b894"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
FILES = {"CMA": "carry_test_pp_test.json", "v2 PPO": "carry_test_pp_ppo_test.json",
         "carry-trained PPO": "carry_test_pp_ppo_carry3_80000_test.json"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "axes.edgecolor": "#bbbbbb",
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
                     "axes.titlesize": 12, "axes.titlelocation": "left", "figure.dpi": 100})


def load_rows(res):
    return {k: json.load(open(os.path.join(res, f)))["rows"] for k, f in FILES.items()}


def stages(rows):
    return [sum(r["grab"] == "lifted" for r in rows),
            sum(r.get("result") == "parked" and r.get("held_at_end", True) for r in rows),
            sum(bool(r.get("placed_in_B")) for r in rows),
            sum(bool(r.get("placed_in_B")) and bool(r.get("place_whole_inside")) for r in rows)]


def funnel(R, out):
    names = ["Lifted the box", "Carried it to B", "Put it down in B", "…wholly inside B"]
    fig, ax = plt.subplots(figsize=(9, 4.4))
    w, gap = 0.26, 0.02
    x = np.arange(len(names))
    for i, (k, rows) in enumerate(R.items()):
        v = stages(rows)
        xs = x + (i - 1) * (w + gap)
        ax.bar(xs, v, w, color=C[k], label=k, zorder=2)
        for xx, vv in zip(xs, v):
            ax.text(xx, vv + 1.5, str(vv), ha="center", va="bottom", fontsize=9.5, color=INK)
    ax.axhline(120, color=INK2, lw=1, ls=(0, (3, 3)), zorder=1)
    ax.text(len(names) - 0.5, 121.5, "120 test runs", ha="right", va="bottom", fontsize=9, color=INK2)
    ax.set_xticks(x, names)
    ax.set_ylim(0, 132)
    ax.set_ylabel("test runs (of 120)")
    ax.yaxis.grid(True, color=GRID, zorder=0)
    ax.tick_params(axis="x", length=0)
    ax.legend(frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0, 1.13))
    ax.set_title("Pick-and-place on 120 held-out starts: where each grab loses runs", pad=34)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def training(res, out):
    rows = list(csv.DictReader(open(os.path.join(res, "carry3_train_log.csv"))))
    dec = np.array([int(r["decisions"]) for r in rows]) / 1000
    ep = np.array([int(r["episodes"]) for r in rows], float)
    held = np.array([int(r["carry_held"]) for r in rows]) / ep * 100
    lifted = np.array([int(r["lifted"]) for r in rows]) / ep * 100
    sel = json.load(open(os.path.join(res, "select_carry_starts_val.json")))
    S = sel["summary"]
    ck = sorted((int(k.split("_")[-1]) / 1000, v["held"]) for k, v in S.items()
                if k.startswith("ppo:carry3/") and int(k.split("_")[-1]) % 2000 == 0)

    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.15, 1]})

    def smooth(y, n=8):
        k = np.ones(n) / n
        return np.convolve(np.pad(y, (n // 2, n - 1 - n // 2), mode="edge"), k, mode="valid")

    a.plot(dec, lifted, color=C["carry-trained PPO"], lw=0.8, alpha=0.25)
    a.plot(dec, smooth(lifted), color=C["carry-trained PPO"], lw=2, ls=(0, (4, 2)))
    a.plot(dec, held, color=C["carry-trained PPO"], lw=0.8, alpha=0.35)
    a.plot(dec, smooth(held), color=C["carry-trained PPO"], lw=2.2)
    a.text(dec[-1] + 0.3, smooth(lifted)[-1], "lifted", va="center", fontsize=9.5, color=INK)
    a.text(dec[-1] + 0.3, smooth(held)[-1], "still held after\na blind carry", va="center", fontsize=9.5, color=INK)
    a.set_xlim(dec[0] - 0.5, dec[-1] + 6.5)
    a.set_ylim(40, 100)
    a.set_xlabel("training decisions (thousands; resumed from v2 PPO at 50k)")
    a.set_ylabel("% of training grabs")
    a.yaxis.grid(True, color=GRID)
    a.set_title("Training with the carry reward (+1 held, −1 dropped)")

    xs = [c[0] for c in ck]
    ys = [c[1] for c in ck]
    b.plot(xs, ys, color=C["carry-trained PPO"], lw=2, marker="o", ms=5, zorder=3)
    for k, lab in (("cma", "CMA"), ("ppo:first/ppo_50000", "v2 PPO")):
        b.axhline(S[k]["held"], color=C[lab], lw=1.6, ls=(0, (4, 3)))
        above = lab == "v2 PPO"
        b.text(xs[-1], S[k]["held"] + (0.3 if above else -0.3), f"{lab}: {S[k]['held']}/60", fontsize=9, color=INK,
               ha="right", va="bottom" if above else "top")
    best = sel["chosen"]
    bx = int(best["controller"].split("_")[-1]) / 1000
    b.annotate(f"chosen: ppo_{int(bx * 1000)}\n{best['held']}/60", (bx, best["held"]), xytext=(bx - 12, best["held"] - 5.5),
               fontsize=9.5, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    b.set_ylim(44, 61.5)
    b.set_xlabel("checkpoint (thousands of decisions)")
    b.set_ylabel("validation starts held (of 60)")
    b.yaxis.grid(True, color=GRID)
    b.set_title("Validation: lift, then blind carry")
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def landing(R, out):
    fig, axs = plt.subplots(1, 3, figsize=(11, 4.0), sharex=True, sharey=True)
    for ax, (k, rows) in zip(axs, R.items()):
        pts = np.array([r["place_off_rf_cm"] for r in rows if r.get("place_off_rf_cm") is not None])
        inside = np.array([bool(r.get("placed_in_B")) for r in rows if r.get("place_off_rf_cm") is not None])
        ax.add_patch(plt.Circle((0, 0), 12.5, fill=False, color=INK2, lw=1, ls=(0, (3, 3))))
        ax.axhline(0, color=GRID, lw=1, zorder=0)
        ax.axvline(0, color=GRID, lw=1, zorder=0)
        ax.scatter(-pts[inside, 1], pts[inside, 0], s=26, color=C[k], edgecolor="white", lw=0.8, zorder=3)
        if (~inside).any():
            ax.scatter(-pts[~inside, 1], pts[~inside, 0], s=40, marker="x", color=INK, lw=1.5, zorder=4)
            for p in pts[~inside]:
                ax.annotate(f"outside B ({np.hypot(*p):.0f} cm)", (-p[1], p[0]), xytext=(-4, -14), textcoords="offset points",
                            fontsize=8.5)
        med = np.median(np.hypot(pts[:, 0], pts[:, 1]))
        ax.set_title(f"{k}\n{int(inside.sum())} in B · median {med:.1f} cm from centre", fontsize=10.5)
        ax.set_aspect("equal")
        ax.set_xlim(-20, 20)
        ax.set_ylim(-20, 20)
        ax.set_xlabel("sideways (cm): robot's left ←  → right")
    axs[0].set_ylabel("forward (cm, + = ahead of the robot)")
    axs[0].text(-12.5 * 0.71 - 1, -12.5 * 0.71 - 1, "12.5 cm\n(half of B)", fontsize=8.5, color=INK2, ha="right",
                va="top")
    fig.suptitle("Where the box came to rest, relative to the centre of zone B (25 cm square), seen from above", x=0.01, ha="left",
                 fontweight="bold", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out, dpi=150, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(here, "results"))
    ap.add_argument("--out", default=os.path.join(here, "..", "docs", "images"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    R = load_rows(a.results)
    for k, rows in R.items():
        print(k, stages(rows))
    funnel(R, os.path.join(a.out, "pp_funnel.png"))
    training(a.results, os.path.join(a.out, "pp_training.png"))
    landing(R, os.path.join(a.out, "pp_landing.png"))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
