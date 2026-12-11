"""Watch one benchmark grab in the MuJoCo viewer.

Restores a saved start state (bench/starts/<name>.npz) and plays the grab with a controller,
in real time (or slower/faster with --speed). Prints the decisions, the outcome label and the
robot's own camera verdict at the end; the window stays open until you close it.

macOS (needs mjpython for the viewer):
    MUJOCO_GL=cgl mjpython bench/watch.py                         # reference start, CMA-tuned
    MUJOCO_GL=cgl mjpython bench/watch.py nominal_test_000 pre    # pre-search settings
    MUJOCO_GL=cgl mjpython bench/watch.py perturbed_train_001 random --seed 3 --speed 0.5
Linux:  python3 bench/watch.py ...   (MUJOCO_GL=egl is fine for the offscreen camera renders)

Controllers:  cma     CMA-tuned settings (the repo's defaults)
              pre     pre-search hand-tuned settings
              zero    GrabEnv with all-zero residuals (should look identical to cma)
              random  GrabEnv with random residuals at each decision phase
              ppo:<checkpoint.zip>  a trained policy, e.g. ppo:bench/runs/first/checkpoints/ppo_20000.zip
                      (camera features only, deterministic; prints its nudges)
"""
import argparse
import os
import sys
import time

os.environ.setdefault("VISION_FRAME", "160x120")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np                                 # noqa: E402
import mujoco.viewer                               # noqa: E402
import rollout                                     # noqa: E402
import grab_env                                    # noqa: E402


class Residual:
    """Controller that sends GrabEnv-style residual actions (zero or random)."""

    def __init__(self, kind, seed):
        self.kind, self.rng = kind, np.random.default_rng(seed)

    def reset(self, info):
        return None

    def decide(self, phase, obs):
        a = np.zeros(6) if self.kind == "zero" else self.rng.uniform(-1, 1, 6)
        ov = grab_env.action_to_override(a, phase)
        print(f"  {phase:8s} action={np.round(a, 2)}  ->  " +
              ", ".join(f"{k}={v:.3g}" for k, v in ov.items()), flush=True)
        return ov


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("start", nargs="?", default="reference_test_000", help="start name in bench/starts")
    ap.add_argument("controller", nargs="?", default="cma", help="cma | pre | zero | random | ppo:<checkpoint.zip>")
    ap.add_argument("--seed", type=int, default=0, help="seed for the random controller")
    ap.add_argument("--speed", type=float, default=1.0, help="1 = real time, 0.5 = half speed, 0 = as fast as possible")
    ap.add_argument("--no-verify", action="store_true", help="skip the robot's camera lift check at the end")
    args = ap.parse_args()

    path = os.path.join(grab_env.STARTS_DIR, args.start + ".npz")
    if not os.path.exists(path):
        names = sorted(f[:-4] for f in os.listdir(grab_env.STARTS_DIR) if f.endswith(".npz"))
        sys.exit(f"no start '{args.start}'. Available: {', '.join(names)}")
    if args.controller.startswith("ppo:"):
        import benchmark
        ppo = benchmark.PPOController(args.controller[4:])

        class _Show:
            reset = ppo.reset

            def decide(self, phase, obs):
                ov = ppo.decide(phase, obs)
                print(f"  {phase:8s} -> " + ", ".join(f"{k}={v:.3g}" for k, v in ov.items()), flush=True)
                return ov
        ctrl = _Show()
    elif args.controller not in ("cma", "pre", "zero", "random"):
        sys.exit(f"unknown controller '{args.controller}'")
    else:
        ctrl = None
    ctrl = ctrl or {"cma": lambda: rollout.Scripted(rollout.CMA_TUNED, "cma"),
            "pre": lambda: rollout.Scripted(rollout.PRE_SEARCH, "pre"),
            "zero": lambda: Residual("zero", args.seed),
            "random": lambda: Residual("random", args.seed)}[args.controller]()

    model, data = rollout.model, rollout.data
    rollout.restore(path)
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = data.xpos[rollout.gt.CUBE]
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 1.4, 200, -20
        state = dict(n=0, wall0=None, sim0=None)

        def tick():
            state["n"] += 1
            if state["n"] % 10:                    # draw every 10 physics steps (20 ms of sim)
                return
            if not viewer.is_running():
                raise SystemExit("viewer closed")
            viewer.sync()
            if args.speed > 0:
                if state["wall0"] is None:
                    state["wall0"], state["sim0"] = time.time(), data.time
                lag = (data.time - state["sim0"]) / args.speed - (time.time() - state["wall0"])
                if lag > 0:
                    time.sleep(lag)

        print(f"{args.start}  controller={args.controller}", flush=True)
        log, _ = rollout.run(path, ctrl, camera_verify=not args.no_verify, tick=tick)
        print(f"\nresult: {log['label']}   lift {log['final_lift_cm']} cm   cos(tilt) {log['final_up']}   "
              f"slid {log['slide_cm']} cm   reward {grab_env.reward_from_log(log):.2f}")
        if "camera_says_lifted" in log:
            agree = "agrees" if log["camera_says_lifted"] == log["success"] else "DISAGREES"
            print(f"robot's camera check says lifted={log['camera_says_lifted']} ({agree} with ground truth)")
        print("close the viewer window to exit")
        while viewer.is_running():
            viewer.sync()
            time.sleep(0.05)


if __name__ == "__main__":
    main()
