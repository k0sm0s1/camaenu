<div align="center">

# 🐘 camaenu

**An elephant robot that finds a stick, picks it up with its trunk, carries it to a marked spot and puts it down, using cameras only.**

No touch sensors, no range finders, no IMU, no joint encoders. Its only inputs are rendered camera images and the commands it sent itself.

[![MuJoCo](https://img.shields.io/badge/MuJoCo-4.1.0-1f6feb)](https://mujoco.org)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776ab)](#run-it)
[![Sensors](https://img.shields.io/badge/sensors-0-191919)](#the-rules)
[![Pick and place](https://img.shields.io/badge/pick--and--place-117%2F120%20held--out-00b894)](#v3-pick-and-place)
[![RL](https://img.shields.io/badge/RL-PPO%2C%20camera--only%20actor-f47230)](#v2-a-benchmark-and-a-learned-grab)

<img src="docs/media/pick_and_place.gif" width="720" alt="The robot grabs the red stick on yellow zone A, turns round, carries it 2.5 m to blue zone B and puts it down">

<sub>One held-out test start: zone B is 2.5 m away, <b>behind</b> the robot. It grabs the stick, turns slowly with it, drives, finds B with its cameras and puts the stick down inside. The clip begins at the grab: the search and look-around happened before it. Rendered offscreen at 4× speed.</sub>

</div>

<table>
<tr>
<td align="center" width="25%"><h2>98%</h2>pick-and-place on <b>120 held-out</b> runs<br><sub>117 of 120 · 95% CI 93–99%</sub></td>
<td align="center" width="25%"><h2>96%</h2>lifts with the RL grab<br><sub>v2 · up from 87% (CMA) and 59% (hand-tuned)</sub></td>
<td align="center" width="25%"><h2>0</h2>drops while carrying<br><sub>after training the grab with a carry in its reward</sub></td>
<td align="center" width="25%"><h2>45 → 0</h2>sensors<br><sub>5 cameras do the work</sub></td>
</tr>
</table>

---

## Contents

[How one run works](#how-one-run-works) · [The rules](#the-rules) · [The story in three versions](#the-story-in-three-versions) · [v1: seeing and grabbing](#v1-seeing-and-grabbing) · [v2: benchmark and RL](#v2-a-benchmark-and-a-learned-grab) · [v3: pick and place](#v3-pick-and-place) · [What went wrong](#what-went-wrong-and-what-it-taught) · [Run it](#run-it) · [Repository](#repository-layout) · [Limits](#limits-and-next-steps)

📖 The full technical write-up (every number, every design decision) is in **[docs/TECHNICAL.md](docs/TECHNICAL.md)**.
🧭 An **interactive explorer** of the whole project, with the real data, is in **[docs/explorer/index.html](docs/explorer/index.html)**. Download the repo and open it in a browser.

---

## How one run works

<p align="center"><img src="docs/images/pipeline.svg" width="100%" alt="Six stages: find the stick, look around, go back, grab (RL), carry, put down"></p>

| | Stage | The hard part | How it's solved |
|---|---|---|---|
| 1 | **Find the stick** | No range finder | The bottom edge of the red blob is where the stick meets the floor. A ray through that pixel hits the floor at a known point |
| 2 | **Look around** | With the stick held, the cameras see only ~2.6 m of floor, and a zone 3 m away may be invisible | One slow turn with the trunk empty, as soon as the stick is first seen. Note where blue zone B is |
| 3 | **Go back** | A slow turn pivots about a point ~30 cm to the side, so the spin slides the robot 10–30 cm | Yellow zone A is measured before and after the spin (≈2 mm, 0.5°). One planned turn, drive, turn move returns to the start spot |
| 4 | **Grab** | Open loop: no touch or force readings to close it | Park at 20° to the side, turn, lower the trunk beside the stick, curl. A **PPO** policy adjusts six settings at five moments |
| 5 | **Carry** | Turning faster than ~5°/s swings the stick out of the coil | Turn slowly toward B, tracked by counting its own wheel commands. Steer on B once a camera sees it |
| 6 | **Put down** | Lowering swings the stick, which then falls over | Park with a measured offset so the stick comes to rest on B's centre. Release slowly, lift the neck clear, back away |

## The rules

| | |
|---|---|
| 🟥 **Object** | A thin red stick: 3.5 × 3.5 cm base, 20 cm tall, 0.5 kg |
| 🚫 **Rule 1** | No sensors of any kind. The model asserts at import that it has zero |
| 📷 **Rule 2** | Control code may read only camera images, plus what the robot itself commanded |
| 🧪 **Rule 3** | Simulator ground truth may score and train, but never drive. Enforced by folder: `sim/` is the brain (images only); `dev/` and `bench/` may read the truth to score |

<table>
<tr>
<td width="50%"><img src="docs/images/cameras.png" alt="What each camera sees"></td>
<td width="50%"><img src="docs/images/screenshots/box_held_in_the_coil.jpg" alt="The box held in the trunk's coil"></td>
</tr>
<tr>
<td><sub>What each camera sees. The yellow rectangle is the stick found by the colour test. The overview camera (bottom right) is for humans only.</sub></td>
<td><sub>The goal of v1: the trunk curled round the stick, the stick off the floor.</sub></td>
</tr>
</table>

---

## The story in three versions

```mermaid
flowchart LR
    V1["<b>v1 · Lift it</b><br/>45 sensors stripped out<br/>camera pipeline<br/>grab tuned by CMA-ES<br/><i>6 of 6 lifts</i>"]
    V2["<b>v2 · Measure it</b><br/>281 saved start states<br/>Wilson intervals, McNemar<br/>PPO on top of CMA<br/><i>96% of 120 held-out</i>"]
    V3["<b>v3 · Move it</b><br/>zones A and B<br/>look-around, return, carry, put down<br/>grab retrained for the carry<br/><i>98% of 120 held-out</i>"]
    V1 --> V2 --> V3
    style V1 fill:#eef4fd,stroke:#257de0
    style V2 fill:#fef1ea,stroke:#f47230
    style V3 fill:#e9f8f4,stroke:#00b894
```

---

## v1: seeing and grabbing

**Seeing.** The stick is the only strongly red thing. Each camera keeps strongly red pixels and fits a blob. A ray through the blob's bottom edge hits the floor plane, and its top edge gives a second estimate on a plane 20 cm up. Estimates from several cameras are fused with a median. They come within 1–4 cm of the truth out to 3 m.

**Grabbing.** A thick trunk root cannot wrap a thin stick. So the robot parks with the stick 0.52 m ahead and 20° to the left, spins until the stick is beside the trunk, and only then lowers the trunk and curls it.

<p align="center"><img src="docs/images/wrap_phases.png" width="100%" alt="The grab, phase by phase"></p>

<details>
<summary><b>How the grab was found: run, watch, change one thing</b> (click to open)</summary>
<br>

<table>
<tr>
<td width="33%"><img src="docs/images/screenshots/early_trunk_lunge_box_knocked_flat.jpg"></td>
<td width="33%"><img src="docs/images/screenshots/coil_closes_above_the_box.jpg"></td>
<td width="33%"><img src="docs/images/screenshots/wrap_close_but_box_knocked_over.jpg"></td>
</tr>
<tr>
<td><sub><b>The trunk lunged</b> and knocked the stick flat. Fix: park to one side and lower the trunk <i>beside</i> it.</sub></td>
<td><sub><b>The coil closed above the stick.</b> The head cameras move with the neck, which shifted the estimate by 6 cm. Fix: use only the torso's chest camera during the wrap.</sub></td>
<td><sub><b>Close, but the cinch pulled it over.</b> The tip alone caught the stick. Fix: a softer trunk, a thinner stick, and turn <i>before</i> bending the neck.</sub></td>
</tr>
</table>

Then hand-tuning hit a wall: 1 cm in the park position decided between a lift and a topple. So ten settings were searched with **CMA-ES** from saved physics states. The first score rewarded contact, and the search found that knocking the stick flat "touched" it. That's reward hacking. The score now counts only height while upright.

<img src="docs/images/results.png" width="100%">
</details>

---

## v2: a benchmark, and a learned grab

Six runs can't tell you how often something works. v2 saves **281 start states** (the full physics state at the moment the trunk starts to reach), split into train, validation and test. It runs every controller from exactly the same states.

| Controller | Lifted (120 held-out starts) | 95% interval | Toppled |
|---|---|---|---|
| Hand-tuned settings | 71 (59%) | 50–68% | 37 |
| CMA-tuned settings | 104 (87%) | 79–92% | 12 |
| **PPO on top of CMA, camera-only** | **115 (96%)** | **91–98%** | **3** |

On the starts where they disagree, PPO wins 13 to 2 (exact McNemar test, *p* = 0.007). The checkpoint was chosen on **validation** before test was scored once.

<table>
<tr>
<td width="55%"><img src="bench/results/figures/learning_curve.png" alt="Success on held-out starts through training"></td>
<td width="45%"><img src="bench/results/figures/training_envs.gif" alt="Six training environments"></td>
</tr>
<tr>
<td><sub>Every checkpoint on test (blue) and validation (orange). Training first made the grab <b>worse</b> (71% at 6–10k decisions) before passing CMA at about 26k.</sub></td>
<td><sub>Six simulators training in parallel, replayed with exploration noise on.</sub></td>
</tr>
</table>

**How the policy works.** It doesn't replace the scripted grab; it corrects it. At five moments it reads 16 camera-derived numbers and outputs six small offsets: neck, trunk bend, extension, crouch, cable pull and curl direction. With all offsets at zero it is exactly the CMA grab. The critic also sees 6 ground-truth numbers, during training only (an *asymmetric* actor-critic).

<details>
<summary><b>What the benchmark revealed</b></summary>

- **Picking the checkpoint on test would have lied.** Three checkpoints scored 117/120 on test. The one chosen on validation scored 115.
- **The robot's self-check is overconfident, not cautious.** Its camera lift check agrees with the truth 97–98% of the time, but almost every mistake is a false "lifted" on a pushed stick.
- **The gain is largest when parking goes wrong**: 56/60 against 50/60 on perturbed starts.
- **The machine matters a little.** Replaying the same starts on Linux flipped 5 of 120 borderline grabs.

<img src="bench/results/figures/per_start.png" width="100%">
</details>

---

## v3: pick and place

The stick now stands on **yellow zone A**. **Blue zone B** (25 cm square) is 2–3 m away in any direction, including behind. Success means the stick's centre ends up inside B.

<p align="center"><img src="docs/images/pp_funnel.png" width="100%" alt="How many of 120 test runs survive each stage, for three grabs"></p>

| Out of 120 held-out runs | CMA grab | v2 RL grab | **RL grab trained for the carry** |
|---|---|---|---|
| Lifted | 104 | 112 | **118** |
| Carried to B | 101 | 98 | **118** |
| **Put down inside B** | **101** (84%) | **98** (82%) | **117 (98%)** |
| …lying wholly inside | 59 | 47 | 73 |

Carry-trained vs CMA: **17 to 1** on disagreeing starts (*p* = 0.00015). Vs the v2 RL grab: **20 to 1** (*p* = 0.00002). Its three failures: two sticks toppled in the grab, and one landed 16 cm from centre, just outside.

### The surprise: a better lift made a worse carry

The v2 RL grab lifts 8 more sticks than CMA, but **dropped 11 while driving** (CMA dropped 3). Its reward only asked for height at the end of the grab, and nothing asked the stick to stay put while the robot turns. So it was trained for 30,000 more decisions with a **carry in the reward**. After each lift, a blind 30 s carry: a slow 60–180° turn, a 1–2 m drive, another turn, stop. Still held: **+1**. Dropped: **−1**.

<p align="center"><img src="docs/images/pp_training.png" width="100%" alt="Training with the carry reward, and validation per checkpoint"></p>

The blind carry is a trustworthy stand-in: before training, it agreed with the real camera-guided carry on all 80 of 80 start × grab pairs. The new grab lifts just as high (10–11 cm). It learned a **firmer** grip, not a lower one.

<p align="center"><img src="docs/images/pp_landing.png" width="100%" alt="Where the box came to rest relative to the centre of B"></p>

<details>
<summary><b>What it took to get here</b></summary>

- **Knowing which way B is.** The look-around measures B's direction relative to the stick to within 2°. But the robot then drives and turns before grabbing. It now counts its own turns from its wheel commands (0.81° per unit per second spinning, 0.18° driving). At the grab, B's direction is off by a median of 5° (worst 30°), and the carry corrects the rest by camera.
- **The spin cost grabs.** On 40 train starts, CMA lifted 36 without a look-around and only 27 with one, because the spin slides the robot and it then meets the stick at an untuned angle. Returning via zone A brought it back to 30.
- **Putting down moves the stick.** Lowering swings it back and left, then it tips over. Each grab gets its own park offset, set on train starts: CMA (−15.9, +3.9) cm, carry-trained RL (−10.7, +11.1) cm.
- **A second marker detector.** `vision.pad_pose` measures a flat square's position and rotation from one image, to about 2 mm and 0.5° out to 1.6 m.
</details>

---

## What went wrong, and what it taught

| 🐛 What happened | 💡 Lesson |
|---|---|
| The CMA score rewarded contact, and the search learned to **knock the stick flat** | Reward the outcome you want (height while upright), never a proxy you can game |
| Training **froze** for an hour. Six workers compiled Metal shaders at once and **deadlocked** in the macOS shader cache | Check the CPU (all at 0%) and `sample` the process. Clearing the cache and putting the first render under a file lock fixed it |
| A **look-around at the park spot** made the robot orbit and topple grabs | Moved it to the first sighting. Then fixed the drift with zone A as a compass |
| Wheels **drove backward** in 8 of 10 starts | The velocity servo was too stiff for a 2 ms step. Gain 8 → 1, armature ×10 |
| **The better lift dropped more boxes** in the carry | Optimising one stage can hurt the next. Put the next stage in the reward |
| Three checkpoints scored 98% on test; the honest pick scored 96% | Choose on validation, score test once |

---

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # mujoco, numpy, stable-baselines3, …
```

**Watch the whole pick-and-place** (macOS needs `mjpython` for the viewer):

```bash
MUJOCO_GL=cgl mjpython bench/watch_pp.py perturbed_test_033              # carry-trained RL grab
MUJOCO_GL=cgl mjpython bench/watch_pp.py nominal_test_011 --grab cma     # the same pipeline with CMA
```

**Drive it yourself**, or press **G** for the autonomous lift:

```bash
cd sim && mjpython autopilot_boxlift_cv.py      # G = go · X = abort · arrows = drive · ESC = quit
```

<details>
<summary><b>Reproduce the benchmarks and training</b></summary>

```bash
# v2: score grabs on the 120 test starts, train PPO, choose on validation
MUJOCO_GL=cgl python bench/benchmark.py --controllers pre,cma --workers 6
MUJOCO_GL=cgl python bench/train_ppo.py --run mine --steps 50000 --envs 6
MUJOCO_GL=cgl python bench/select_ckpt.py --run mine --workers 6

# v3: full pick-and-place on the 120 test starts
MUJOCO_GL=cgl CARRY_PLACE=1 CARRY_STARTS=starts_pp_test CARRY_SPLIT=test \
    CARRY_GRAB=ppo:bench/checkpoints/ppo_carry3_80000.zip python dev/carry_test.py 120 6
python bench/pp_report.py --add "Carry-trained RL=carry_test_pp_ppo_carry3_80000_test.json"

# v3: train the grab for the carry, then choose on validation
GRAB_CARRY=1 MUJOCO_GL=cgl python bench/train_ppo.py --run carry --steps 80000 --envs 6 \
    --resume bench/checkpoints/ppo_first_50000.zip
MUJOCO_GL=cgl python bench/select_carry.py --controllers "cma,ppo:bench/runs/carry/checkpoints/*.zip" --split val --choose

# figures and the clip at the top of this page
python bench/make_figures_pp.py
MUJOCO_GL=egl python bench/make_pp_video.py perturbed_test_033
python -m pytest bench/tests -q
```

On Linux use `MUJOCO_GL=egl`. Without a display, `VISION_FRAME=160x120` keeps rendering affordable. Every tunable setting is listed in [docs/TECHNICAL.md](docs/TECHNICAL.md#settings-you-can-change-without-editing-code).
</details>

---

## Repository layout

```
sim/      the robot's brain and body — cameras only
  robot_elephant_quadruped.xml   model: body, 21-segment trunk, 3 cables, 5 cameras, no sensors
  vision.py                      colour test, pixel→floor rays, fusion, zone detection (pad_pose)
  elephant_grasp_cv.py           search → approach → park → wrap → verify
  grasp_sequence.py              the grab choreography
  carry_drive.py, place_sequence.py   v3 carry to B, put down
dev/      test and tuning tools — may read ground truth
  carry_test.py                  v3: grab, carry, put down from saved starts; scores each stage
  cma_wrap.py                    the CMA-ES settings search
bench/    benchmark and RL — reads ground truth to score and train
  make_starts.py, make_pp_starts.py   saved start states (train / val / test)
  grab_env.py, train_ppo.py      Gymnasium env (5 decisions per grab), asymmetric PPO
  carry_shake.py, select_carry.py     v3 carry reward and checkpoint choice
  benchmark.py, pp_report.py     Wilson intervals, McNemar, reports
  watch.py, watch_pp.py          replay any start in the viewer
  checkpoints/                   ppo_first_50000.zip (v2), ppo_carry3_80000.zip (v3)
  results/                       every number on this page, as JSON/CSV
docs/     TECHNICAL.md, explorer/, images/, media/
```

## Limits and next steps

- **Simulation only.** One stick, one floor, one model. Nothing here has met a real camera.
- **One training seed** each for v2 and v3. A second seed would show how repeatable the training is.
- **The stick always falls over** when put down. It counts if its centre is in B; 73 of 120 lie wholly inside.
- **Results are from one machine** (macOS, Apple silicon, MuJoCo 4.1.0). Linux flips a few borderline runs.
- **Next:** set the stick down upright, start from anywhere rather than ~1 m away, continuous control, and sim-to-real (randomised lighting, colour, camera pose and friction).

<div align="center"><sub>Built in MuJoCo. Every number on this page comes from <code>bench/results/</code>.</sub></div>
