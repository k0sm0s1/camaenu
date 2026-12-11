"""Picture of what PPO training does: 6 training environments, each grabbing from its own train
start with a mid-training policy and exploration noise on, rendered side by side.

Training itself runs headless (6 simulator processes, nothing is drawn), so this REPLAYS six such
episodes afterwards and renders them from a viewer-style camera. It is an illustration of the
parallel environments, not a screen capture of the training run.

    MUJOCO_GL=egl python3 bench/make_grid.py bench/runs/first/checkpoints/ppo_26000.zip
    -> bench/results/figures/training_envs.png   (3x2 still near the end of the lift)
       bench/results/figures/training_envs.gif   (all six grabs, 2x speed)
"""
import argparse
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("VISION_FRAME", "160x120")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np                                 # noqa: E402
import mujoco                                      # noqa: E402
from PIL import Image, ImageDraw, ImageFont        # noqa: E402
import rollout                                     # noqa: E402
import grab_env                                    # noqa: E402

model, data = rollout.model, rollout.data
FIG = os.path.join(HERE, "results", "figures")


def _font(size):
    try:
        from matplotlib import font_manager
        return ImageFont.truetype(font_manager.findfont("DejaVu Sans"), size)
    except Exception:
        return ImageFont.load_default()


class NoisyPolicy:
    """The policy as it acts DURING training: sampled actions (exploration noise on)."""

    def __init__(self, path, seed):
        import torch
        import asym_policy  # noqa: F401
        from stable_baselines3 import PPO
        torch.manual_seed(seed)
        self.policy = PPO.load(path, device="cpu").policy

    def reset(self, info):
        return None

    def decide(self, phase, obs):
        return grab_env.action_to_override(self.policy.camera_only_action(obs, deterministic=False), phase)


def label(img, lines, font, outcome=None):
    d = ImageDraw.Draw(img)
    y = 6
    for ln in lines:
        d.rectangle([4, y - 2, 8 + d.textlength(ln, font=font), y + font.size + 2], fill=(255, 255, 255))
        d.text((6, y), ln, fill=(25, 25, 25), font=font)
        y += font.size + 6
    if outcome:
        ok = outcome == "lifted"
        txt = ("lifted" if ok else outcome.replace("_", " "))
        w = d.textlength(txt, font=font)
        x0, y0 = img.width - w - 16, img.height - font.size - 14
        d.rectangle([x0 - 4, y0 - 4, x0 + w + 4, y0 + font.size + 4], fill=(37, 125, 224) if ok else (90, 90, 90))
        d.text((x0, y0), txt, fill=(255, 255, 255), font=font)
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--still-t", type=float, default=19.5, help="sim seconds after REACH for the still")
    args = ap.parse_args()
    step_name = os.path.basename(args.checkpoint)[:-4].replace("ppo_", "")

    starts = grab_env.load_starts("train")
    rng = np.random.default_rng(args.seed)
    picks = sorted(rng.choice(len(starts), 6, replace=False))
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, 640)
    model.vis.global_.offheight = max(model.vis.global_.offheight, 480)
    big = mujoco.Renderer(model, height=360, width=480)
    small = mujoco.Renderer(model, height=180, width=240)
    cam = mujoco.MjvCamera()
    f_big, f_small = _font(15), _font(11)

    stills, clips, names, outcomes = [], [], [], []
    for k, i in enumerate(picks):
        path = starts[i]
        name = os.path.basename(path)[:-4]
        rollout.restore(path)
        torso = data.xpos[rollout.core.torso_body].copy()
        box = data.xpos[rollout.gt.CUBE].copy()
        X = data.xmat[rollout.core.torso_body].reshape(3, 3)
        yaw = np.degrees(np.arctan2(X[1, 0], X[0, 0]))  # view from front-left of each robot's own heading
        cam.lookat[:] = 0.5 * torso + 0.5 * box
        cam.lookat[2] = 0.2
        cam.distance, cam.azimuth, cam.elevation = 1.3, yaw + 135, -22
        frames, still = [], [None]
        n = [0]
        t0 = data.time

        def tick():
            n[0] += 1
            if n[0] % 100 == 0:                   # every 0.2 s of sim
                small.update_scene(data, cam)
                frames.append(small.render().copy())
            if still[0] is None and data.time - t0 >= args.still_t:
                big.update_scene(data, cam)
                still[0] = big.render().copy()

        log, _ = rollout.run(path, NoisyPolicy(args.checkpoint, args.seed + k), camera_verify=False, tick=tick)
        if still[0] is None:                       # episode stopped early (box fell): use its last frame
            big.update_scene(data, cam)
            still[0] = big.render().copy()
        stills.append(still[0]); clips.append(frames); names.append(name); outcomes.append(log["label"])
        print(f"env {k}: {name}  {log['label']}  lift {log['final_lift_cm']} cm  ({len(frames)} frames)", flush=True)

    # still: 3 x 2 tiles + title
    W, H, top = 480, 360, 54
    grid = Image.new("RGB", (3 * W + 4 * 6, 2 * H + 3 * 6 + top), (255, 255, 255))
    d = ImageDraw.Draw(grid)
    d.text((10, 8), f"6 parallel PPO training environments (policy after {int(step_name):,} decisions, "
                    "exploration noise on)", fill=(25, 25, 25), font=_font(20))
    d.text((10, 32), "Training runs headless; these six episodes were replayed and rendered afterwards.",
           fill=(102, 102, 102), font=_font(14))
    for k in range(6):
        img = label(Image.fromarray(stills[k]), [f"env {k}", names[k]], f_big, outcomes[k])
        grid.paste(img, (6 + (k % 3) * (W + 6), top + 6 + (k // 3) * (H + 6)))
    os.makedirs(FIG, exist_ok=True)
    grid.save(os.path.join(FIG, "training_envs.png"))

    # gif: pad shorter clips with their last frame; outcome tag appears on the final frames
    T = max(len(c) for c in clips)
    w, h = 240, 180
    gif = []
    for t in range(T):
        g = Image.new("RGB", (3 * w + 4 * 4, 2 * h + 3 * 4), (255, 255, 255))
        for k in range(6):
            c = clips[k]
            img = Image.fromarray(c[min(t, len(c) - 1)])
            label(img, [f"env {k}"], f_small, outcomes[k] if t >= len(c) - 1 else None)
            g.paste(img, (4 + (k % 3) * (w + 4), 4 + (k // 3) * (h + 4)))
        gif.append(g.quantize(colors=128, method=Image.Quantize.MEDIANCUT))
    gif += [gif[-1]] * 15                          # hold the end for 1.5 s
    gif[0].save(os.path.join(FIG, "training_envs.gif"), save_all=True, append_images=gif[1:],
                duration=100, loop=0, optimize=False)
    print("wrote", os.path.join(FIG, "training_envs.png"), "and training_envs.gif")


if __name__ == "__main__":
    main()
