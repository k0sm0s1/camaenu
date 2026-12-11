import sys as _s, os as _o; _s.path.insert(0, _o.path.join(_o.path.dirname(_o.path.abspath(__file__)), "..", "sim"))
"""TEST-ONLY. Pad (pick-and-place zone) detection vs ground truth.

1. Accuracy: pad B placed on a grid of ranges and bearings in the torso frame; per camera and
   fused estimates compared with the true pad centre.
2. False positives: pads hidden below the floor; a full scripted grab is played from a saved start
   and every camera frame is checked for yellow/blue pixels (the trunk, box and floor must not
   trigger them).

    MUJOCO_GL=egl python3 dev/pad_eval.py
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bench"))
import mujoco                                      # noqa: E402
import quadruped_grasp_core as core                # noqa: E402
import ground_truth_eval as gt                     # noqa: E402
import vision                                      # noqa: E402

model, data = core.model, core.data
PAD_A, PAD_B = model.body("pad_a").mocapid[0], model.body("pad_b").mocapid[0]
HIDE = np.array([0.0, 0.0, -1.0])


def torso_to_world(x, y):
    R = data.xmat[core.torso_body].reshape(3, 3)
    w = data.xpos[core.torso_body] + R @ np.array([x, y, 0.0])
    return np.array([w[0], w[1], 0.0005])


def pad_truth(mid):
    R = data.xmat[core.torso_body].reshape(3, 3)
    p = R.T @ (data.mocap_pos[mid] - data.xpos[core.torso_body])
    return p[:2]


def accuracy():
    mujoco.mj_resetDataKeyframe(model, data, 0); core.reset_commands(); gt.settle(600)
    gt.place_box(6.0, -6.0)                        # box out of the way
    data.mocap_pos[PAD_A] = HIDE
    rows = []
    for r in (0.6, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5):
        for b in (-70, -45, -20, 0, 20, 45, 70):
            x, y = r * math.cos(math.radians(b)), r * math.sin(math.radians(b))
            data.mocap_pos[PAD_B] = torso_to_world(x, y)
            mujoco.mj_forward(model, data)
            tx, ty = pad_truth(PAD_B)
            per = {c: vision.pad_estimate(c, "blue") for c in vision.FAR_CAMS}
            best = vision.see_pad("blue")
            err = math.hypot(best.x - tx, best.y - ty) if best else None
            rows.append((r, b, best.cam if best else "-", err, {c: (math.hypot(e.x - tx, e.y - ty), e.clipped)
                                                                  for c, e in per.items() if e}))
    print("range  bearing  seen-by  fused-err(cm)  per-camera err cm (c = clipped)")
    for r, b, cam, err, per in rows:
        pc = "  ".join(f"{c}:{100 * e:.1f}{'c' if cl else ''}" for c, (e, cl) in per.items())
        print(f"{r:4.1f}  {b:+4d}    {cam:10s} {'  -  ' if err is None else f'{100 * err:5.1f}'}   {pc}")
    errs = [e for *_, e, _ in rows if e is not None]
    seen = sum(e is not None for *_, e, _ in rows)
    print(f"\nseen {seen}/{len(rows)}  fused error: median {100 * np.median(errs):.1f} cm, "
          f"95th pct {100 * np.percentile(errs, 95):.1f} cm, max {100 * max(errs):.1f} cm")
    for rmax in (2.0, 3.5):
        sub = [e for r, b, c, e, _ in rows if e is not None and r <= rmax and abs(b) <= 45]
        print(f"  within {rmax} m and +-45 deg: median {100 * np.median(sub):.1f} cm, max {100 * max(sub):.1f} cm")


def false_positives():
    import rollout
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bench", "starts", "nominal_test_000.npz")
    worst = {"yellow": 0, "blue": 0}
    n = [0]

    def tick():
        n[0] += 1
        if n[0] % 250:
            return
        data.mocap_pos[PAD_A] = HIDE
        data.mocap_pos[PAD_B] = HIDE
        mujoco.mj_kinematics(model, data)          # move the pads now (rendering reads the derived poses)
        for c in vision.CAMS:
            if c == "overview":
                continue
            img = vision.render(c)
            for col in worst:
                worst[col] = max(worst[col], int(vision.COLOR_MASKS[col](img).sum()))

    rollout.run(path, rollout.Scripted(rollout.CMA_TUNED, "cma"), camera_verify=False, tick=tick)
    print(f"false positives over a full grab ({n[0] // 250} looks x {len(vision.CAMS) - 1} cameras): "
          f"max yellow pixels {worst['yellow']}, max blue pixels {worst['blue']} "
          f"(detection needs >= {vision.MIN_PIXELS})")


if __name__ == "__main__":
    accuracy()
    false_positives()
