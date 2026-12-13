"""Watch a whole pick-and-place run in the MuJoCo viewer: grab at zone A (yellow), carry to zone B
(blue), put the box down, back away.

Restores a saved pick-and-place start (bench/starts_pp_test/ by default: the robot has already
looked around and parked, and knows roughly where B is), then plays the grab with the chosen
controller, the camera-guided carry and the put-down, in real time (or --speed). The view follows
the robot. Ground truth is only used to print the result at the end.

macOS (the viewer needs mjpython):
    MUJOCO_GL=cgl mjpython bench/watch_pp.py                                   # carry-trained RL grab
    MUJOCO_GL=cgl mjpython bench/watch_pp.py perturbed_test_017 --speed 2
    MUJOCO_GL=cgl mjpython bench/watch_pp.py nominal_test_011 --grab cma       # compare with CMA
    MUJOCO_GL=cgl mjpython bench/watch_pp.py nominal_train_000 --starts bench/starts_pp
Linux:  python3 bench/watch_pp.py ...
"""
import argparse
import math
import os
import sys
import time

os.environ.setdefault("VISION_FRAME", "160x120")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np                                 # noqa: E402
import mujoco                                      # noqa: E402
import mujoco.viewer                               # noqa: E402
import rollout                                     # noqa: E402
import benchmark                                   # noqa: E402
import carry_drive                                 # noqa: E402
import place_sequence                              # noqa: E402

DEFAULT_GRAB = "ppo:" + os.path.join(HERE, "checkpoints", "ppo_carry3_80000.zip")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("start", nargs="?", default="nominal_test_000", help="start name, e.g. perturbed_test_017")
    ap.add_argument("--grab", default=DEFAULT_GRAB, help="cma | ppo:<checkpoint.zip> (default: the carry-trained policy)")
    ap.add_argument("--starts", default=os.path.join(HERE, "starts_pp_test"), help="folder of pick-and-place starts")
    ap.add_argument("--speed", type=float, default=1.0, help="1 = real time, 2 = twice as fast, 0 = as fast as possible")
    args = ap.parse_args()

    path = os.path.join(args.starts, args.start + ".npz")
    if not os.path.exists(path):
        names = sorted(f[:-4] for f in os.listdir(args.starts) if f.endswith(".npz"))
        sys.exit(f"no start '{args.start}' in {args.starts}. Available: {', '.join(names[:12])} ...")
    S = np.load(path)
    prior = None
    if "prior_bearing" in S.files and np.isfinite(S["prior_bearing"]):
        prior = (float(S["prior_bearing"]), float(S["prior_range"]))
    grab = benchmark.make_controller(args.grab)
    place_sequence.use_grab(args.grab)

    m, d, gt = rollout.model, rollout.data, rollout.gt
    core = rollout.core
    rollout.restore(path)
    pad_b = d.mocap_pos[m.body("pad_b").mocapid[0]].copy()
    with mujoco.viewer.launch_passive(m, d) as viewer:
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 3.2, 200, -35
        st = dict(n=0, wall0=None, sim0=None)

        def tick():
            st["n"] += 1
            if st["n"] % 10:                       # draw every 10 physics steps (20 ms of sim)
                return
            if not viewer.is_running():
                raise SystemExit("viewer closed")
            tor = d.xpos[core.torso_body]
            viewer.cam.lookat[:] = 0.7 * viewer.cam.lookat + 0.3 * np.array([tor[0], tor[1], 0.3])
            viewer.sync()
            if args.speed > 0:
                if st["wall0"] is None:
                    st["wall0"], st["sim0"] = time.time(), d.time
                lag = (d.time - st["sim0"]) / args.speed - (time.time() - st["wall0"])
                if lag > 0:
                    time.sleep(lag)

        viewer.cam.lookat[:] = d.xpos[core.torso_body]
        name = "carry-trained RL" if args.grab == DEFAULT_GRAB else args.grab
        print(f"{args.start}: grab with {name}; zone B is "
              f"{np.linalg.norm(pad_b[:2] - d.xpos[core.torso_body][:2]):.1f} m away", flush=True)
        print("1/3 grab ...", flush=True)
        log, _ = rollout.run(path, grab, camera_verify=False, early_stop=False, tick=tick)
        print(f"    {log['label']}, lift {log['final_lift_cm']} cm", flush=True)
        result = f"grab {log['label']}"
        if log["label"] == "lifted":
            print("2/3 carry to the blue zone ...", flush=True)
            ctl = carry_drive.CarryToPad(rollout.LAST_WRAP, prior=prior, aim=place_sequence.aim(), verbose=True)
            ctl.start()
            while ctl.active:
                ctl.step(m.opt.timestep); mujoco.mj_step(m, d); tick()
            print(f"    {ctl.state}: {ctl.reason}  ({ctl.t:.0f} s)", flush=True)
            result = f"carry {ctl.state}"
            if ctl.state == "parked":
                print("3/3 put it down ...", flush=True)
                pl = place_sequence.PlaceBox(rollout.LAST_WRAP, verbose=True)
                pl.start()
                while pl.active:
                    pl.step(m.opt.timestep); mujoco.mj_step(m, d); tick()
                for _ in range(1000):
                    mujoco.mj_step(m, d); tick()
                off = d.xpos[gt.CUBE][:2] - pad_b[:2]
                inside = abs(off[0]) <= 0.125 and abs(off[1]) <= 0.125
                result = (f"box {'INSIDE' if inside else 'outside'} zone B, "
                          f"{np.linalg.norm(off) * 100:.1f} cm from its centre")
        print(f"\nresult: {result}\nclose the viewer window to exit", flush=True)
        while viewer.is_running():
            viewer.sync()
            time.sleep(0.05)


if __name__ == "__main__":
    main()
