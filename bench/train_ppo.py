"""TEST-ONLY (training reads ground truth through the reward and the critic). PPO for the grab.

Trains a residual, phase-level policy (bench/grab_env.py) with an asymmetric actor-critic
(bench/asym_policy.py: actor = 16 camera features, critic = + 6 ground-truth features) on the
benchmark's TRAIN starts of both tiers. The held-out test starts are never touched here.

Saves into bench/runs/<run>/:
    config.json                 every setting below, MuJoCo/torch versions, git commit
    checkpoints/ppo_<n>.zip     the policy after n decisions (n = 0 is the untrained policy,
                                which is ~the CMA-tuned recipe because the residuals start ~0)
    train_log.csv               per update: decisions, episodes, mean reward, train success
                                rate and outcome-label counts over that update's episodes
    progress.csv                SB3's own log (losses, entropy, KL, ...)

Usage (repo root):
    MUJOCO_GL=cgl python bench/train_ppo.py --run first --steps 20000 --envs 6      # macOS
    MUJOCO_GL=egl python3 bench/train_ppo.py --run smoke --steps 200 --envs 2 --n-steps 20
    python bench/train_ppo.py --run first --steps 40000 --resume bench/runs/first/checkpoints/ppo_20000.zip

Then score every checkpoint on the held-out test starts:
    MUJOCO_GL=cgl python bench/benchmark.py --controllers "cma,ppo:bench/runs/first/checkpoints/*.zip"

One "step" = one decision; an episode (one grab) is up to 5 decisions and ~1-5 s of wall time
per env depending on the machine.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def _git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=HERE, capture_output=True,
                              text=True, timeout=10).stdout.strip() or None
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="ppo", help="run name: output goes to bench/runs/<run>")
    ap.add_argument("--steps", type=int, default=20000, help="total decisions to train for")
    ap.add_argument("--envs", type=int, default=4, help="parallel simulator processes")
    ap.add_argument("--n-steps", type=int, default=125, help="decisions per env per PPO update")
    ap.add_argument("--batch", type=int, default=100)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--log-std", type=float, default=-1.0, help="initial log std of the actions (small residuals)")
    ap.add_argument("--ent", type=float, default=0.0, help="entropy bonus")
    ap.add_argument("--ckpt-every", type=int, default=2000, help="save a checkpoint every this many decisions")
    ap.add_argument("--tiers", default="nominal,perturbed")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", default=None, help="checkpoint .zip to continue from")
    args = ap.parse_args()

    os.environ.setdefault("VISION_FRAME", "160x120")
    import numpy as np
    import torch
    import mujoco
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.logger import configure
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor
    import grab_env
    from asym_policy import AsymmetricPolicy

    torch.set_num_threads(1)                       # the simulators are the bottleneck, not the tiny nets
    tiers = tuple(t.strip() for t in args.tiers.split(",") if t.strip())
    starts = grab_env.load_starts("train", tiers)
    out = os.path.join(HERE, "runs", args.run)
    ckdir = os.path.join(out, "checkpoints")
    os.makedirs(ckdir, exist_ok=True)

    config = dict(vars(args), grab_carry=grab_env.CARRY, carry_bonus=grab_env.CARRY_BONUS, carry_penalty=grab_env.CARRY_PENALTY, n_train_starts=len(starts), tiers=list(tiers), gamma=1.0, gae_lambda=0.95,
                  clip_range=0.2, net_arch=dict(pi=[64, 64], vf=[64, 64]), actor_dim=grab_env.ACTOR_DIM,
                  obs_dim=grab_env.OBS_DIM, action_scale=grab_env.ACTION_SCALE, base="CMA_TUNED",
                  mujoco=mujoco.__version__, torch=torch.__version__, git_commit=_git_commit(),
                  vision_frame=os.environ["VISION_FRAME"], created=time.strftime("%Y-%m-%d %H:%M"))
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(config, f, indent=1)

    venv = SubprocVecEnv([grab_env.make_env(i, args.seed, starts=starts) for i in range(args.envs)],
                         start_method="spawn")
    venv.seed(args.seed)
    venv = VecMonitor(venv)

    if args.resume:
        model = PPO.load(args.resume, env=venv, device="cpu")
        done_steps = model.num_timesteps
    else:
        model = PPO(AsymmetricPolicy, venv, n_steps=args.n_steps, batch_size=args.batch, n_epochs=args.epochs,
                    learning_rate=args.lr, gamma=1.0, gae_lambda=0.95, clip_range=0.2, ent_coef=args.ent,
                    policy_kwargs=dict(log_std_init=args.log_std, pi_arch=(64, 64), vf_arch=(64, 64),
                                       actor_dim=grab_env.ACTOR_DIM),
                    seed=args.seed, device="cpu", verbose=0)
        done_steps = 0
        model.save(os.path.join(ckdir, "ppo_0"))
    model.set_logger(configure(out, ["csv"]))

    class Progress(BaseCallback):
        """Checkpoints by decision count, and a per-update train log of outcomes."""

        def __init__(self):
            super().__init__()
            self.eps = []
            self.t0 = time.time()
            self.next_ck = (done_steps // args.ckpt_every + 1) * args.ckpt_every
            new = not os.path.exists(os.path.join(out, "train_log.csv"))
            self.f = open(os.path.join(out, "train_log.csv"), "a", newline="")
            self.w = csv.writer(self.f)
            if new:
                self.w.writerow(["decisions", "episodes", "wall_s", "mean_reward", "train_success",
                                 "mean_lift_cm"] + list(grab_env.rollout.LABELS) + ["carry_held"])

        def _on_step(self):
            for info in self.locals["infos"]:
                if "log" in info:
                    self.eps.append((info["episode"]["r"] if "episode" in info else 0.0, info["log"]))
                    self.n_eps = getattr(self, "n_eps", 0) + 1
                    if self.n_eps % 25 == 0:      # heartbeat between the (slow) per-update lines
                        mins = (time.time() - self.t0) / 60
                        print(f"  ... {self.n_eps} grabs so far, {self.num_timesteps} decisions, "
                              f"{mins:.1f} min ({self.n_eps / max(mins, 1e-6):.1f} grabs/min)", flush=True)
            if self.num_timesteps >= self.next_ck:
                self.model.save(os.path.join(ckdir, f"ppo_{self.next_ck}"))
                self.next_ck += args.ckpt_every
            return True

        def _on_rollout_end(self):
            if not self.eps:
                return
            rew = [r for r, _ in self.eps]
            logs = [lg for _, lg in self.eps]
            lab = Counter(lg["label"] for lg in logs)
            succ = sum(lg["success"] for lg in logs) / len(logs)
            self.w.writerow([self.num_timesteps, len(logs), round(time.time() - self.t0),
                             round(float(np.mean(rew)), 4), round(succ, 4),
                             round(float(np.mean([lg["final_lift_cm"] for lg in logs])), 2)]
                            + [lab.get(k, 0) for k in grab_env.rollout.LABELS]
                            + [sum(lg.get("carry_held", False) for lg in logs)])
            self.f.flush()
            carry = (f"  held after carry {100 * sum(lg.get('carry_held', False) for lg in logs) / len(logs):4.0f}%"
                     if grab_env.CARRY else "")
            print(f"decisions {self.num_timesteps:6d}  episodes {len(logs):3d}  reward {np.mean(rew):+.3f}  "
                  f"train success {100 * succ:4.0f}%  toppled {lab.get('toppled', 0):2d}{carry}  "
                  f"wall {time.time() - self.t0:5.0f}s", flush=True)
            self.eps = []

    cb = Progress()
    print(f"training {args.run}: {args.steps} decisions, {args.envs} envs, {len(starts)} train starts", flush=True)
    try:
        model.learn(total_timesteps=max(0, args.steps - done_steps), callback=cb, reset_num_timesteps=False)
    finally:
        model.save(os.path.join(ckdir, f"ppo_{model.num_timesteps}"))
        cb.f.close()
        try:
            venv.close()
        except Exception:                          # workers may already be gone after Ctrl+C
            pass
    print(f"done: {model.num_timesteps} decisions, checkpoints in {ckdir}")


if __name__ == "__main__":
    main()
