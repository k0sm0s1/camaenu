"""Render a whole pick-and-place run to video frames (offscreen, no viewer): grab at zone A, carry to
zone B, put down. A chase camera follows the robot; each frame is labelled with the stage.

    MUJOCO_GL=egl python3 bench/make_pp_video.py perturbed_test_033 --out docs/media/pick_and_place
    -> <out>.mp4 and <out>.gif (needs ffmpeg), plus <out>_still.png (a frame from the carry)

Same logic as bench/watch_pp.py; ground truth is only used to print the result.
"""
import argparse
import math
import os
import subprocess
import sys
import tempfile

os.environ.setdefault("VISION_FRAME", "160x120")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import cv2                                         # noqa: E402
import numpy as np                                 # noqa: E402
import mujoco                                      # noqa: E402
import rollout                                     # noqa: E402
import benchmark                                   # noqa: E402
import carry_drive                                 # noqa: E402
import place_sequence                              # noqa: E402

DEFAULT_GRAB = "ppo:" + os.path.join(HERE, "checkpoints", "ppo_carry3_80000.zip")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("start", nargs="?", default="perturbed_test_033")
    ap.add_argument("--grab", default=DEFAULT_GRAB)
    ap.add_argument("--starts", default=os.path.join(HERE, "starts_pp_test"))
    ap.add_argument("--out", default=os.path.join(HERE, "..", "docs", "media", "pick_and_place"))
    ap.add_argument("--speedup", type=float, default=4.0, help="video plays this many times faster than sim time")
    ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--size", default="640x360")
    ap.add_argument("--view", type=float, default=-125.0, help="camera azimuth relative to the robot's heading (deg)")
    args = ap.parse_args()
    W, H = (int(v) for v in args.size.split("x"))

    path = os.path.join(args.starts, args.start + ".npz")
    S = np.load(path)
    prior = (float(S["prior_bearing"]), float(S["prior_range"])) if np.isfinite(S["prior_bearing"]) else None
    grab = benchmark.make_controller(args.grab)
    place_sequence.use_grab(args.grab)
    m, d, gt, core = rollout.model, rollout.data, rollout.gt, rollout.core
    rollout.restore(path)
    pad_b = d.mocap_pos[m.body("pad_b").mocapid[0]].copy()

    m.vis.global_.offwidth = max(m.vis.global_.offwidth, W)
    m.vis.global_.offheight = max(m.vis.global_.offheight, H)
    ren = mujoco.Renderer(m, H, W)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    def heading():
        f = d.xmat[core.torso_body].reshape(3, 3)[:, 0]
        return math.degrees(math.atan2(f[1], f[0])), f

    hd0, f0 = heading()
    tor0 = d.xpos[core.torso_body]
    cam.lookat[:] = [tor0[0] + 0.3 * f0[0], tor0[1] + 0.3 * f0[1], 0.2]
    cam.distance, cam.elevation = 2.4, -34.0
    cam.azimuth = hd0 + args.view       # seen from the robot's front-right: trunk, box and (often) zone B in view
    tmp = tempfile.mkdtemp()
    st = dict(n=0, frames=0, stage="1  GRAB the stick on yellow zone A", t0=d.time, still=None)
    every = max(1, int(round(args.speedup / (args.fps * m.opt.timestep))))

    def tick():
        st["n"] += 1
        if st["n"] % every:
            return
        tor = d.xpos[core.torso_body]
        hd, f = heading()
        cam.lookat[:] = 0.9 * cam.lookat + 0.1 * np.array([tor[0] + 0.3 * f[0], tor[1] + 0.3 * f[1], 0.2])
        da = (hd + args.view - cam.azimuth + 180) % 360 - 180
        cam.azimuth += 0.1 * da
        ren.update_scene(d, camera=cam)
        img = ren.render()[:, :, ::-1].copy()
        cv2.rectangle(img, (0, 0), (W, 34), (24, 24, 24), -1)
        cv2.putText(img, st["stage"], (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
        txt = f"t = {d.time - st['t0']:5.1f} s   x{args.speedup:g}"
        cv2.putText(img, txt, (W - 165, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.imwrite(os.path.join(tmp, f"f{st['frames']:05d}.png"), img)
        st["frames"] += 1
        if st["still"] is None and st["stage"].startswith("2") and d.time - st["t0"] > 30:
            st["still"] = img.copy()

    log, _ = rollout.run(path, grab, camera_verify=False, early_stop=False, tick=tick)
    print("grab:", log["label"], flush=True)
    result = f"grab {log['label']}"
    if log["label"] == "lifted":
        st["stage"] = "2  CARRY it to blue zone B"
        ctl = carry_drive.CarryToPad(rollout.LAST_WRAP, prior=prior, aim=place_sequence.aim())
        ctl.start()
        while ctl.active:
            ctl.step(m.opt.timestep); mujoco.mj_step(m, d); tick()
        print("carry:", ctl.state, ctl.reason, flush=True)
        if ctl.state == "parked":
            st["stage"] = "3  PUT DOWN and back away"
            pl = place_sequence.PlaceBox(rollout.LAST_WRAP)
            pl.start()
            while pl.active:
                pl.step(m.opt.timestep); mujoco.mj_step(m, d); tick()
            off = d.xpos[gt.CUBE][:2] - pad_b[:2]
            inside = abs(off[0]) <= 0.125 and abs(off[1]) <= 0.125
            result = f"{'INSIDE' if inside else 'outside'} zone B, {np.linalg.norm(off) * 100:.1f} cm from centre"
            st["stage"] = f"DONE: box {result}"
            for _ in range(int(2.5 / m.opt.timestep)):
                mujoco.mj_step(m, d); tick()
    print("result:", result, "frames:", st["frames"], flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    if st["still"] is not None:
        cv2.imwrite(args.out + "_still.png", st["still"])
    pat = os.path.join(tmp, "f%05d.png")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(args.fps), "-i", pat,
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "26", "-pix_fmt", "yuv420p", args.out + ".mp4"],
                   check=True)
    gw = min(W, 480)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(args.fps), "-i", pat, "-vf",
                    f"fps={min(args.fps, 10)},scale={gw}:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96[p];"
                    f"[b][p]paletteuse=dither=bayer:bayer_scale=4", args.out + ".gif"], check=True)
    print("wrote", args.out + ".mp4", args.out + ".gif")


if __name__ == "__main__":
    main()
