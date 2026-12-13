# camaenu: the full technical write-up

> This is the complete, long-form account that used to be the README. The [README](../README.md) is the visual summary; the [interactive explorer](explorer/index.html) (open it locally in a browser) walks through the same story with the real data.


An elephant on wheels that finds a red box, lifts it with its trunk, carries it to a marked spot and puts it down there, using **cameras and nothing else**. On 120 held-out test runs it completes the whole pick-and-place 117 times (98%); see [v3](#v3-pick-and-place).

![The box held in the trunk's coil](images/screenshots/box_held_in_the_coil.jpg)

*A screenshot from the MuJoCo viewer: the trunk has curled round the thin red box and the box is off the floor.*

This repository is the camera-only version of an earlier robot that had 45 sensors. Everything the robot knows about the world comes from rendered camera images. This document explains what the robot is, how the sensors were stripped out, how the cameras turn into numbers, how the robot searches, drives and parks, how the trunk grabs the box, how the grab was tuned, and what still does not work.

## Contents

1. [The task and the rules](#the-task-and-the-rules)
2. [The robot](#the-robot)
3. [From 45 sensors to cameras only](#from-45-sensors-to-cameras-only)
4. [Seeing: from pixels to a box position](#seeing-from-pixels-to-a-box-position)
5. [The autonomous stack](#the-autonomous-stack)
6. [The grab, and how it got here](#the-grab-and-how-it-got-here)
7. [Tuning the grab with a search](#tuning-the-grab-with-a-search)
8. [Results and honest status](#results-and-honest-status)
9. [v2: A benchmark, and a learned grab measured on it](#v2-a-benchmark-and-a-learned-grab-measured-on-it)
10. [v3: Pick and place](#v3-pick-and-place)
11. [Running it](#running-it)
12. [Settings you can change without editing code](#settings-you-can-change-without-editing-code)
13. [Motor sizing](#motor-sizing)
14. [Repository layout](#repository-layout)
15. [Things that went wrong on the way](#things-that-went-wrong-on-the-way)
16. [Future work](#future-work)

---

## The task and the rules

A wheeled four-legged robot with a cable-driven trunk has to lift a red box off the floor.

| | |
|---|---|
| Box | 3.5 cm x 3.5 cm base, 20 cm tall, 0.5 kg, red |
| Start | The box is somewhere ahead, out of view of the body, position unknown |
| Success | The box leaves the floor and stays in the trunk |
| Rule 1 | No sensors of any kind: no touch, no range finders, no IMU, no joint encoders, no cable-force or cable-length readings |
| Rule 2 | The control code may only read camera images (plus what the robot itself commanded) |
| Rule 3 | Ground truth from the simulator may be used to test and tune, never in the control path |

Rule 3 is enforced by file layout. Everything in `sim/` is the robot's brain and uses only images. Everything in `dev/` is allowed to cheat (read the true box pose) because it only scores runs.

## The robot

```mermaid
flowchart LR
    subgraph Body
      T[Torso with four legs<br/>each leg ends in a driven wheel]
      N[Neck joint<br/>tilts the head down]
      H[Head with three cameras]
      C[Chest camera<br/>front-bottom of torso]
    end
    subgraph Trunk
      R[Trunk root at the head]
      S[20 ball joints in 21 segments<br/>tapering from 4.9 cm to 1.1 cm radius]
      K[Three pull cables<br/>120 degrees apart]
      TC[Tip camera on the last segment]
    end
    T --> N --> H --> R --> S --> TC
    K -. curl the trunk .-> S
    T --> C
```

| Part | Detail |
|---|---|
| Locomotion | Four legs, each with a hip, a knee and a driven wheel. The robot drives and spins in place on wheels. About 0.26 m/s per unit of drive command, and roughly 14 to 20 degrees per second of spin at full rate |
| Trunk | 0.47 m long when straight, root at 0.44 m ahead of the torso centre. 20 ball joints, each limited to 30 degrees. Stiffness is tapered so the tip is far softer than the root |
| Cables | Three force-controlled cables. Pulling one side curls the trunk toward it. The curl direction is set by an azimuth angle: 0 degrees is straight ahead and down, 180 degrees is up, plus or minus 90 degrees is sideways |
| Actuators in the trunk path | Neck bend, trunk bend, trunk extension (0 to 12 cm), and the three cable forces. Knee crouch lowers the whole front |
| Softened trunk | Stiffness scaled so a real motor could do the job: root stiffness x0.25, tip stiffness x0.25 too through a geometric taper, cable force capped at 30 N |

## From 45 sensors to cameras only

The robot started as a sensor-heavy build. A rangefinder mast on the head, a rangefinder array on the chest, touch pads along the trunk, an IMU, and encoders on every joint and cable. A state machine of about 800 lines read all of that to decide what to do.

Everything was removed, and the model now asserts at import that it has zero sensors.

```mermaid
flowchart LR
    subgraph Before[Before: 45 sensors]
      A1[Touch sensors on the trunk]
      A2[Rangefinders: head mast and chest]
      A3[IMU]
      A4[Joint position sensors]
      A5[Cable length and force sensors]
      A6[Contact lists and true box pose read in code]
    end
    subgraph After[After: cameras only]
      B1[eye_left and eye_right]
      B2[trunk_cam]
      B3[chest_cam, new]
      B4[tip_cam, new]
    end
    Before -->|stripped out| After
```

| Removed from the model | Count |
|---|---|
| The whole sensor block (touch, rangefinder, IMU, joint position, cable length, cable force) | 45 sensors |
| The head rangefinder mast and its rangefinder sites | 1 body, 9 sites |
| The chest sensor body and its rangefinder sites | 1 body, 5 sites |
| IMU site | 1 |
| Trunk touch sites and tip rangefinder site | 8 sites |

Kept on purpose: the foot sites (the leg inverse kinematics uses them as geometry) and the cable routing sites (they define the tendon paths, so they are geometry, not sensors).

In the code, the touch, rangefinder, IMU, contact-list and true-box-pose reads are gone from the control path, and the old rangefinder and reposition state machines were deleted. What replaced them is the camera pipeline below.

### Cameras

| Camera | Mounted on | Used for |
|---|---|---|
| `eye_left`, `eye_right` | Head, either side, tilted 25 degrees down | Search and far approach (works past 5 m) |
| `trunk_cam` | Head, face level, 40 degrees down | Mid-range approach |
| `chest_cam` (new) | Torso front-bottom, 35 degrees down, wide 85 degree lens | Close range, parking, the lift check |
| `tip_cam` (new) | Last trunk segment, looking along the tip | Image cues only: is the box in view, how much of the frame it fills |
| `overview` | Fixed in the world | Humans and debugging only. The robot never uses it |

Two physics bugs surfaced while making the robot move on cameras alone, and both were fixed in the model file:

1. The wheels sometimes drove backward when told to go forward, in about 8 of 10 starts. The wheel velocity servo was far too stiff for the 2 ms time step and chattered once force limits kicked in. Lowering the velocity gain from 8 to 1 and raising the wheel armature from 0.001 to 0.01 made it go forward in 10 of 10 starts.
2. Spinning in place could throw a front hip to its limit in about 1 of 10 starts. Lowering wheel friction from 1.6 to 1.0 held in 32 of 32 trials and also turned faster.

## Seeing: from pixels to a box position

The cameras give images. `sim/vision.py` turns them into a position in the robot's own frame.

![What each camera sees](images/cameras.png)

*Top row: the two eye cameras and the trunk camera. Bottom row: the chest camera, the same chest image after the colour test, and the overview camera (humans only). The yellow rectangle is the box found by the robot. The trunk, the orange blocks in the foreground, is in view of some cameras.*

```mermaid
flowchart TD
    I[Render each camera image] --> M[Colour test: keep pixels that are strongly red]
    M --> B[Blob: bounding box and pixel count]
    B --> BASE[Bottom edge of the blob is the box base on the floor]
    B --> TOP[Top edge of the blob is the box top, 20 cm up]
    BASE --> RAY1[Cast a ray through that pixel and hit the floor plane]
    TOP --> RAY2[Cast a ray through that pixel and hit the 20 cm plane]
    RAY1 --> E1[Position estimate 1]
    RAY2 --> E2[Position estimate 2]
    E1 --> F[Fuse across cameras: median, reject outliers]
    E2 --> F
    F --> X[Box x ahead, y left, in the torso frame]
```

How it works, in plain terms:

1. **Find the box.** The box is the only strongly red object. Pixels with red much larger than green and blue are kept. The orange trunk and wheels have too much green, and the brown body is rejected too.
2. **Turn a pixel into a place.** The bottom edge of the red blob is where the box meets the floor. A ray through that pixel, using the camera's own pose and focal length, hits the floor plane at a known point. Add half the box width and that is the box centre. The top edge gives a second, independent estimate on a plane 20 cm up.
3. **Fuse.** Estimates from several cameras are combined with a median and outliers are thrown away. The result is smoothed, and one-frame jumps are ignored.
4. **Close range fix.** At 30 to 80 cm the chest camera showed a systematic sideways bias. A straight-line correction fitted at 44 to 54 cm ahead and 5 to 13 cm to the side keeps the residual error under about 1 cm.

Only two kinds of prior knowledge are used: the box size and colour, and where the cameras sit on the body. Camera poses relative to the torso come from the robot's own link geometry and its wheel-hub positions, which is body knowledge, not world sensing.

Measured against the simulator's true box pose (in `dev/`), the estimates are within 1 to 4 cm out to 3 m, and under 10 cm at 5 m.

## The autonomous stack

`sim/elephant_grasp_cv.py` is a state machine driven entirely by those estimates.

```mermaid
stateDiagram-v2
    [*] --> search
    search --> approach: a camera sees the box
    approach --> align: reached the park distance
    align --> settle: bearing and distance in tolerance
    settle --> wrap: trunk stopped swaying, camera fix averaged
    settle --> align: drifted off the spot
    wrap --> verify: wrap sequence finished
    verify --> done: camera sees the box lifted
    verify --> failed: lift not confirmed
    approach --> failed: lost the box
    done --> [*]
    failed --> [*]
```

| State | What it does |
|---|---|
| search | Spins in place until any camera sees the box |
| approach | Steers on the box bearing and drives on forward distance. Large heading errors are removed by spinning first, because the robot's driving turn radius is about 1.5 m. It aims not at the box but at a spot 20 degrees to one side of it |
| align, settle | Squares up on that spot, stops, lets the trunk stop swaying, and averages the camera fix |
| wrap | Runs the grab sequence (next section) with the cameras watching |
| verify | Takes a median of several chest-camera looks at the box base height. Only a camera-confirmed rise counts as success |

Why park to one side at an angle? The trunk root is thick, and a thick root cannot wrap a thin box. The robot has to bring the box to the thinner, more flexible part of the trunk, from the side, without the trunk touching it on the way in. Approaching straight on knocked the box over in several runs.

## The grab, and how it got here

The grab is an open-loop, cosine-eased sequence in `sim/grasp_sequence.py`. It is open loop on purpose: there are no touch or force readings left to close it with. The cameras decide where the robot stops and when the turn is finished; after that the sequence plays out.

![The grab, phase by phase](images/wrap_phases.png)

*A headless render of one run with the final settings. The height shown in each title is the box centre's rise above its starting height.*

```mermaid
flowchart LR
    P[1  Park at the angle] --> T[2  TURN: spin in place, trunk still up]
    T --> R[3  REACH: bend neck, trunk and knees to lower the trunk beside the box]
    R --> S[4  SQUEEZE and SETTLE: pull cables, the coil forms]
    S --> C[5  CINCH: pull harder]
    C --> U[6  DROPUP: pull the coil up]
    U --> L[7  LEGS: straighten the legs, box lifts]
    L --> V[8  VERIFY by camera]
```

### How the robot gets the box into the trunk

![Top view of the park and turn](images/geometry.png)

1. The robot parks with the box 0.52 m ahead and about 20 degrees to the left, so the trunk is well clear of it.
2. It spins in place, watching the box with the chest camera, until the box sits about 0.055 m to the side of the trunk line. Spinning moves the box toward the trunk without the robot driving forward, so the trunk's side sweeps into the box from the side, not the front.
3. Only then does it bend the neck and knees to lower the trunk. If the neck bends first, the head cameras move with it and bias the box estimate, and the trunk can land on top of the box.
4. The cables pull, the trunk curls round the box, and the legs straighten to lift.

### The path to this design

The design was found by repeating the same loop: run, look at the viewer, see what went wrong, change one thing. The screenshots below are from the actual runs on a Mac.

**The first attempts: the trunk lunged and the box went down.** The original wrap pushed the trunk onto the floor and the box toppled. The robot "bends down, knocks the box over, then snaps back to its normal pose".

![Early attempt: trunk extended, box knocked flat](images/screenshots/early_trunk_lunge_box_knocked_flat.jpg)

**The key idea came from watching those runs.** Park with the box 10 to 20 degrees to one side, lower the trunk beside it with the knees and neck, then curl round it. That became the pipeline above.

**Too close to the thick root.** The robot stopped too near, so the thick part of the trunk met the box and could not grip. The park distance was moved back so the thinner, softer part of the trunk does the gripping.

**The trunk landed on top of the box.** Lowering the trunk with the box straight ahead put it above the box. Turning the robot by an angle first fixed that.

**The wheels drove forward after the turn.** An earlier version rolled the robot forward after turning, which undid the lateral move. That forward drive was removed and the park distance changed instead, so the turn alone brings the box into place.

**The coil closed above the box, near the head.** The estimate of the box position moved by about 6 cm when the trunk and knees lowered, because the head cameras move with the neck. The wrap now uses only the torso-mounted chest camera, and the turn waits for a fresh fix taken after the reach.

![The coil closes above the box](images/screenshots/coil_closes_above_the_box.jpg)

**Close, but the cinch pulled the box over.** With the box about 6 to 10 cm too far out the trunk caught it with its tip only, and the cinch dragged and toppled it.

![Almost: wrapped, then knocked over](images/screenshots/wrap_close_but_box_knocked_over.jpg)

**A softer trunk and weaker cables.** The first trunk was a real elephant's opposite: very stiff, with 60 N cables that no small motor could pull. Stiffness was scaled down along the trunk and the cables were capped at 30 N, which is achievable with a hobby servo (see [Motor sizing](#motor-sizing)).

**A thinner box.** The base was halved to 3.5 cm by 3.5 cm, which puts the box's near face closer to its own centre and needs a smaller sideways offset (0.055 m instead of 0.07 m).

**Turn first, then bend the neck.** The order was swapped to turn first and lower the trunk after. This got the trunk beside the box instead of on top of it.

![The coil wraps the box](images/screenshots/coil_wraps_the_box.jpg)

Then the settings were searched, as described next.

## Tuning the grab with a search

Hand-tuning had hit a wall. A change of one centimetre in where the robot stopped decided between a lift and a toppled box. So the settings were searched in simulation.

```mermaid
flowchart LR
    A[Run the full camera pipeline until the trunk is about to lower] --> B[Save the whole physics state]
    B --> C[Restore it, run only the grab with new settings]
    C --> D[Score from the TRUE box height and tilt]
    D --> E[CMA-ES proposes new settings]
    E --> C
```

| What | Detail |
|---|---|
| Search method | CMA-ES, a standard black-box optimiser, population 8 |
| Settings searched | Neck bend, trunk bend, trunk extension, crouch depth, the three cable pulls (squeeze, cinch, lift), curl direction, and two timings. Ten values |
| What it was scored on | Six saved start states taken from the real camera pipeline, spanning the range of positions the robot actually ends up in |
| Score | Box height gain if the box ended upright, plus a bonus for the worst of the six, so one lucky start could not win |
| Cheating allowed | The score reads the true box pose. This lives only in `dev/`, never in `sim/` |

A first version of the score rewarded contact, and the search happily found settings that "touched" the box by knocking it flat. The score was changed to reward only a box that is off the floor and still upright. That is classic reward hacking, and it is why the rewards here count height, not touching.

![Search progress, one chart per question](images/results.png)

*Left: the score climbing over generations until it stopped improving at generation 3. Middle: on the same six saved starts, the hand-tuned settings lifted only in a narrow band of positions, while the searched settings lift over a wider one. Right: the full camera pipeline with the final defaults, six runs with different start offsets and headings.*

## Results and honest status

| Test | Result |
|---|---|
| Full camera pipeline in simulation, final defaults, 6 runs with start offsets of up to 10 cm and heading changes of 8 degrees | **6 of 6** lifted the box by 9.1 to 9.7 cm. The camera's own lift check confirmed all six (state `done`) |
| Same six saved starts, before and after the search | Before: 3 of 6 lifted (up to 7 cm). After: 4 of 6 (9 to 10 cm). The two that fail are the starts where the box is farthest from the root |
| Estimates against ground truth | 1 to 4 cm out to 3 m |
| A Mac run with the searched settings | The viewer showed the box held in the coil (the screenshot at the top). The final defaults in this repo (park at 0.52 m) were produced after that run and have not been run on a Mac |

What is not solved, plainly:

- **It lifts about 9 cm, and the box ends tilted.** The box finishes at roughly 30 degrees from upright, held in the coil, not carried cleanly.
- **v2 measures this properly.** On 120 held-out starts the CMA-tuned grab lifts 87% (79–92%), and a camera-only RL correction on top of it lifts 96% (91–98%). See [v2](#v2-a-benchmark-and-a-learned-grab-measured-on-it).
- **It is fragile.** The grab is open loop. Rounding a setting from 24.2116 to 24.21 changed which of the six saved starts lifted. A park distance 1 cm off could topple the box in earlier versions. The searched settings are far more forgiving than the hand-tuned ones, but this is a narrow window, not a solved problem.
- **The search is not finished.** It stopped improving after four generations and was ended after seven of ten planned ones.
- **Mac results differ a little from the simulator on a cloud machine.** Treat the numbers above as simulation results.
- **One kind of box, one kind of floor.** Red box, flat floor, one starting direction family.

## v2: A benchmark, and a learned grab measured on it

The results above come from six runs. Six runs cannot say how often the grab works, whether one set of settings is really better than another, or why it fails. Version 2 adds a benchmark that answers those questions with error bars, and then uses it to train and judge a reinforcement-learning (RL) policy against the scripted grab.

### Headline

| Controller | Boxes lifted (120 held-out starts) | 95% interval | Toppled | Mean lift, all runs |
|---|---|---|---|---|
| Pre-search settings (hand-tuned) | 71 (59%) | 50–68% | 37 | 2.2 cm |
| CMA-tuned settings (the defaults) | 104 (87%) | 79–92% | 12 | 7.2 cm |
| **RL policy on top of CMA, camera-only** | **115 (96%)** | **91–98%** | **3** | **9.8 cm** |

On the same 120 starts, the RL policy lifted 13 boxes that the CMA settings did not, and CMA lifted 2 that the policy did not (exact McNemar test, p = 0.007). The checkpoint was chosen on a separate validation set before the test set was scored, so the 96% is not the best of many tries on the test set. CMA is itself a clear improvement on the hand-tuned settings: 39 starts against 6, p < 0.00001.

![Success on held-out starts through training](../bench/results/figures/learning_curve.png)

*Blue: each saved policy on the 120 test starts, with its 95% interval. Orange: the same policies on the 60 validation starts used to choose one. Green: the CMA-tuned settings and their interval. Grey: success during training, where the policy adds random noise to explore.*

### The benchmark

**Start states.** A start is the full physics state saved at the moment the wrap enters REACH, after the camera-only stack has searched, driven, parked and turned. Every controller is run from the same saved states, so a difference in results is a difference in the grab, not in parking luck. The box starts up to 12 cm nearer or farther and 8 cm to either side of its nominal spot, and the robot up to 10 degrees off heading.

| Tier | What changes | Train | Validation | Test |
|---|---|---|---|---|
| Nominal | Random box offset and heading; the robot parks as designed | 50 | 30 | 60 |
| Perturbed | The same, plus a hidden error of up to 3 cm and 3 degrees in where the robot thinks it should park, standing in for a biased camera | 50 | 30 | 60 |

Train starts are the only ones a learner ever sees. Validation starts are used only to choose among training checkpoints. Test starts are scored once at the end. Seeds do not overlap between splits. The camera-only stack parked successfully from all 281 starts.

**Scoring.** Every run is labelled from simulator ground truth: *lifted* (at least 3 cm up and within about 45 degrees of upright at the end; this is success), *lifted but tilted*, *dropped*, *toppled*, *pushed* (slid more than 5 cm, never lifted) or *missed*. Success rates carry 95% Wilson intervals. Two controllers are compared on the same starts with an exact McNemar test, which counts only the starts where they disagree. The robot's own camera lift check is run after every grab and compared with ground truth.

![How each grab ended](../bench/results/figures/outcomes.png)

### The learned grab

The policy does not replace the CMA settings; it corrects them. At the start of five phases (REACH, SQUEEZE, CINCH, DROPUP, LEGS) it looks at 16 camera-derived numbers and outputs six small offsets: neck bend (up to ±8°), trunk bend (±10°), trunk extension (±3 cm), crouch (±3 cm), the current cable pull (±6 N, still capped at 30 N) and curl direction (±20°). With all offsets at zero it is the CMA grab exactly, which a test checks.

| | |
|---|---|
| Algorithm | PPO (Stable-Baselines3), 6 parallel simulators, 64×64 networks, γ = 1 |
| What the actor sees | Camera features only: the chest-camera box estimate, chest and tip-camera blob position, size and shape, the camera lift estimate after CINCH, and which phase it is. A test confirms the actor's output does not change when the ground-truth inputs change |
| What the critic sees | The same, plus 6 ground-truth numbers (box height and tilt, true box position, which trunk segments touch the box). Used only during training, to judge how well a run is going |
| Reward | At the end of each grab: lift in cm ÷ 10 (capped at 1.2) if the box ends upright, +0.5 for success, −0.5 for a topple. It rewards height while upright, not contact (see the reward-hacking note in [Tuning the grab with a search](#tuning-the-grab-with-a-search)) |
| Training | 50,000 decisions, about 10,000 grabs, about 3 hours on a MacBook Pro CPU. A checkpoint every 2,000 decisions |

![Six training environments grabbing at once](../bench/results/figures/training_envs.gif)

*Training runs six simulators in parallel, each grabbing from its own train start. Training itself draws nothing, so these six episodes were replayed afterwards with the policy from 26,000 decisions and its exploration noise switched on, and rendered side by side (2x speed). A still with the outcome of each is in [training_envs.png](../bench/results/figures/training_envs.png); `bench/make_grid.py` makes both.*

**Why decide only five times per grab.** The robot's eyes are rendered images. Rendering is the slow part of the simulation, especially without a GPU, so a policy that looked and acted every 0.1 s would take far longer to train. Phase-level decisions keep a grab at a few seconds of compute and still let the policy react to what it sees.

### What the benchmark found

- **Training first made the grab worse.** At 6,000 and 10,000 decisions the policy lifted 71% of test boxes, significantly worse than CMA (p ≈ 0.0002). It passed CMA at about 26,000 decisions and stayed at 92–98% from there. Without checkpoint-by-checkpoint evaluation the dip would be invisible.
- **The gain is largest where parking goes wrong.** On perturbed starts the policy lifted 56 of 60 against CMA's 50; on nominal starts 59 of 60 against 54. It also lifts higher: most successful grabs reach 10–12 cm against CMA's 9–10 cm.
- **Choosing the checkpoint on the test set would have overstated the result.** Three checkpoints scored 117 of 120 on the test starts. The one chosen on validation scored 115. Reporting the best test score would have claimed 98%.
- **The robot's self-check is overconfident.** Its camera lift check agreed with ground truth on 97–98% of grabs, but its mistakes are almost all false "lifted" calls: on boxes that were pushed, dropped, or in one case toppled. The check estimates height assuming the box has not slid sideways, so a pushed box can look raised. Earlier versions of this README called the check conservative; the benchmark shows the opposite failure is the common one.
- **A few starts are close to impossible.** CMA and every checkpoint up to 20,000 decisions failed the same four test starts. Later checkpoints lift each of them some of the time, but none reliably, and the chosen policy still topples three of them. That points at the parking, not the grab.
- **Results depend slightly on the machine.** The same Mac-made start states replayed with CMA on Linux gave the same label on 115 of 120 starts and 107 lifts instead of 104: within the interval, but borderline grabs flip. Each comparison here was run on one machine (macOS, Apple silicon, MuJoCo 4.1.0); the platform is recorded with every result file. The reference start made on the Mac also parks 1.9 cm farther from the box than the one made on Linux, because the two renderers give slightly different images.

![Which test starts each controller lifts](../bench/results/figures/per_start.png)

*Each row is a controller, each column a test start, hardest on the left. Blue: lifted.*

### Limits

- One training run with one random seed. A second seed would show how repeatable the result is.
- Simulation only, one box and one floor. Nothing here has met a real camera.
- The policy adjusts the scripted grab at five moments; it does not control the trunk continuously.
- Each controller is scored once per start. The simulation is deterministic on one machine, so repeat runs give the same result there.

Full tables for every checkpoint are in [bench/results/REPORT.md](../bench/results/REPORT.md); per-run rows are in `bench/results/*/results.csv`.

## v3: Pick and place

v2 measured one thing: does the box come off the floor. v3 asks the robot to do something with it. The box (a thin red stick, 3.5 × 3.5 × 20 cm) now stands on a yellow floor zone **A**. A blue zone **B**, 25 cm square, is painted 2–3 m away in a random direction, including behind the robot. The robot must find the box, pick it up, find B, carry the box there and put it down inside B. The rules are unchanged: cameras and the robot's own commands only, with ground truth used only to score.

### Headline

Scored once on 120 held-out test starts, the full task from start to finish, with three grabs:

| Stage (out of 120) | CMA grab | RL grab from v2 (`ppo_50000`) | **RL grab trained for the carry** |
|---|---|---|---|
| Lifted the box | 104 (87%, 79–92%) | 112 (93%, 87–97%) | **118 (98%, 94–100%)** |
| Carried it to B without dropping it | 101 (84%, 77–90%) | 98 (82%, 74–88%) | **118 (98%, 94–100%)** |
| **Put it down inside B (the task)** | **101 (84%, 77–90%)** | **98 (82%, 74–88%)** | **117 (98%, 93–99%)** |
| ...lying wholly inside B | 59 (49%) | 47 (39%) | 73 (61%) |

On the same starts the carry-trained grab completes 17 that CMA does not, and CMA 1 that it does not (exact McNemar p = 0.00015); against the v2 RL grab it is 20 to 1 (p = 0.00002). Its three failures: two sticks toppled in the grab and one put-down landed 16 cm from B's centre, just outside. It did not drop a box in the carry.

Every box that reached B was put down inside it with CMA and the v2 grab (101 of 101, 98 of 98), and 117 of 118 with the carry-trained grab. The box lands lying down; the zone counts it if its centre is inside, as agreed for this version. It lands a median 3.7–4.7 cm from B's centre. A whole run takes about a minute of simulated time; the drive after the grab took 25–88 s, median 47 s.

**The v2 RL grab did not help on this task, until it was trained for it.** It lifts 8 more boxes than CMA but dropped 11 of them while driving, against CMA's 3: it was trained to lift as high as possible by the end of the grab, and nothing in its reward asked the box to stay put while the robot turns and drives. Training it on for 30,000 more decisions with a carry in the reward fixed that (see [Training the grab for the carry](#training-the-grab-for-the-carry)).

### How it works

1. **Find the box.** As before: search, approach, park.
2. **Look around first.** When the robot first sees the box, about 1 m away, it spins one full turn with the trunk empty (about 19 s) and notes where B is relative to the box. Turning while carrying has to be slow (a turn faster than about 5°/s swings the box out of the coil), so knowing the short way round matters. With the box in the trunk, the cameras only see the floor out to about 2.6 m, so a zone 3 m away can be invisible from where the robot picks up.
3. **Go back to where it spun from.** See below. This turned out to matter for the grab.
4. **Grab.** The v2 grab: CMA settings, optionally corrected at five moments by an RL policy (the carry-trained one does best).
5. **Carry.** Turn toward B the short way, by time, then drive straight at it without looking. As soon as a camera sees B the robot steers on it, and in the last metre the head cameras square it up. The final 30 cm is driven by time, because the cameras lose B under the trunk.
6. **Put it down.** Crouch and lower the trunk tip below the grab pose, release the cables slowly, raise the neck so the open coil clears the box, back away, stand.

### What it took

- **Keeping track of B's direction.** The look-around measures B's direction relative to the box exactly: it was within 2° of ground truth in the cloud check. But by the time of the grab the robot has driven up and turned, and the box's bearing alone said little about how far it had turned (up to 51° off). The robot now counts its own turns from its wheel commands (0.81° per unit of right-minus-left command per second when turning on the spot, 0.18° when driving) and takes its position from where the camera sees the box. On test starts B's direction at the grab was off by a median of 5° and at most 30°. The carry corrects the rest by camera.
- **The spin cost grabs.** On the same 40 train starts, the CMA grab lifted 36 boxes without a look-around and 27 with it. The robot cannot turn on the spot: a slow turn pivots about a point near its inner wheels, about 30 cm to the side, so a full turn slides it 10–30 cm. It then met the stick from a different side, at a face angle the grab was never tuned for. Fix: before spinning, the robot notes yellow zone A's position and edge angle in its cameras. Afterwards zone A says how far it has turned (accurate to about 0.5°) and moved (about 2 mm). The robot then drives back with one turn / straight / turn move, planned with a measured model of the pivot. Repeating the move did not get closer than about 5 cm, so it moves once. With this, CMA lifted 30 of the 40. The remaining gap is not fully explained: two starts returned to within 0.6 cm of the spot and still toppled.
- **Putting down moves the box.** Lowering swings the stick back and to the left in the coil, and the stick, held about 28° off vertical, then falls over. The robot parks with B's centre offset from the held box so that the box comes to rest on the centre. The offset differs per grab because the two hold the box differently: CMA (−15.9, +3.9) cm, RL (−12.7, +8.8) cm. It was set on the 40 train starts. Without it the first put-downs landed up to 16 cm off, outside B.
- **The training run froze on macOS.** Six training workers compiled GPU shaders for their first camera frame at the same moment and deadlocked in the macOS Metal shader cache (every process at 0% CPU; `sample` showed one stuck opening the cache). Clearing the cache fixed it, and each process's first frame is now rendered under a file lock.
- **A second marker.** `vision.pad_pose` measures a flat square's position and rotation from one image, by projecting its pixels onto the floor and fitting the smallest box. Checked against ground truth: about 2 mm and 0.5° out to 1.6 m.

### Training the grab for the carry

The v2 policy is trained further with one change to its reward. After every lift, the box is carried blind (`bench/carry_shake.py`): a slow turn of 60–180° at the carry rate, a straight drive of 1–2 m, a second turn of up to 45°, and a stop, about 30 s of simulated time with the trunk holding as it does in the real carry. The reward then gets +1 if the box is still held and −1 if it fell out, on top of the v2 reward for lift height. A grab that lifts high but slips is now worth less than one that lifts a little less and holds.

- **The blind carry predicts the real one.** Before training, CMA and the v2 policy were run on the 40 pick-and-place train starts with both the blind carry and the full camera-guided carry. They agreed on every start for both grabs (held or dropped, 80 of 80).
- **Training.** 30,000 decisions (about 6,000 grabs, 8.7 hours on a MacBook Pro CPU) from the v2 checkpoint, on the 100 v2 train starts. With exploration noise switched on, the share of training grabs still holding after the carry rose from about 60–65% to 75–83%.
- **Choosing the checkpoint.** All 16 checkpoints, CMA and the v2 policy did grab plus blind carry on the 60 validation starts. CMA held 49, the v2 policy 50, and every checkpoint from 58,000 decisions on held 57–60. The last full checkpoint, `ppo_80000`, held 60 of 60 and was chosen; many others were within one or two, so on the test starts it should be read as one of a plateau, not a lucky peak.
- **It lifts and holds.** On test it lifted 118 of 120 and carried all 118. Its lift is as high as the v2 policy's (10–11 cm typical), so it learned a firmer grip rather than a lower one.

The chosen policy is `bench/checkpoints/ppo_carry3_80000.zip`. Its training log is `bench/results/carry3_train_log.csv`, and the validation scores of every checkpoint are in `bench/results/select_carry_starts_val.json`.

### Limits

- Everything that was tuned (the put-down offsets, the pivot model, the turn-counting gains, the checkpoint choice) was set on train or validation starts and checked once on test. The put-down offset for the carry-trained grab was set on its 35 train put-downs.
- The test counts the box as placed when its centre is inside B; it does not have to lie wholly inside. 73 of 120 lie wholly inside with the carry-trained grab.
- The box always falls over when put down. A robot that sets it down upright would need a different release.
- One training seed. A second run would show how repeatable the carry training is.
- One box, one floor, one model, simulation only. Results are from one machine (macOS, Apple silicon, MuJoCo 4.1.0).

Per-run rows: `bench/results/carry_test_pp_test.json` (CMA), `carry_test_pp_ppo_test.json` (v2 RL) and `carry_test_pp_ppo_carry3_80000_test.json` (carry-trained RL); the table: [bench/results/PP_REPORT.md](../bench/results/PP_REPORT.md).

## Running it

You need Python and MuJoCo. On macOS use `mjpython`, which opens the viewer.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install mujoco numpy
cd sim
mjpython autopilot_boxlift_cv.py        # macOS
# python autopilot_boxlift_cv.py        # Linux, Windows
```

Click the viewer window, then:

| Key | Action |
|---|---|
| G | Start the autonomous search, approach and grab |
| X | Abort |
| Arrow keys | Drive by hand |
| ESC | Quit |

The terminal prints the box estimate once a second and a line at each stage. The lines to look at are:

```
[STACK] camera fix at wrap start: x=... y=...
[STACK] turn done in ... s -- camera: box now ... m ahead, ... m left
[BOXWRAP] phase: REACH / SQUEEZE / SETTLE1 / CINCH / HOLD / DROPUP / HOLD2 / LEGS / CARRY
[STACK] VERIFY: lift (camera, median of ... looks) = ... cm
```

Offscreen cameras need OpenGL. On a machine without a display, set `MUJOCO_GL=osmesa` (or `egl`). Software rendering is slow, so `STACK_RENDER_EVERY=25` and `VISION_FRAME=160x120` trade camera rate for speed.

To reproduce the simulation tests (these read ground truth and live in `dev/`):

```bash
cd dev
MUJOCO_GL=osmesa python3 e2e_test.py 1.05 0 0        # one full run from a start position
MUJOCO_GL=osmesa python3 diag.py 1.05 0 0            # prints the true box pose at every phase
MUJOCO_GL=osmesa python3 tune_run.py                 # one run, one scored result line
pip install cma && MUJOCO_GL=osmesa python3 cma_wrap.py 10   # the settings search (needs saved starts from tune_snap.py)
```

### The v2 benchmark

```bash
pip install -r requirements.txt
MUJOCO_GL=cgl python bench/watch.py nominal_test_006 cma                       # watch a grab (macOS: use mjpython)
MUJOCO_GL=cgl python bench/watch.py nominal_test_006 ppo:bench/checkpoints/ppo_first_50000.zip
MUJOCO_GL=cgl python bench/benchmark.py --controllers pre,cma --workers 6       # score on the 120 test starts
MUJOCO_GL=cgl python bench/train_ppo.py --run mine --steps 50000 --envs 6        # train a policy
MUJOCO_GL=cgl python bench/select_ckpt.py --run mine --workers 6                 # choose on validation, score on test
python bench/report.py --run mine                                                # charts and REPORT.md
python -m pytest bench/tests -q                                                  # tests
```

On Linux use `MUJOCO_GL=egl`. The start states are in `bench/starts`; regenerate them with `bench/make_starts.py` if you change MuJoCo version.

### Pick and place (v3)

```bash
PP_OUT=starts_pp_test MUJOCO_GL=cgl python bench/make_pp_starts.py 0 0 60 6     # 120 test starts with zones A and B
MUJOCO_GL=cgl CARRY_PLACE=1 CARRY_STARTS=starts_pp_test CARRY_SPLIT=test \
    CARRY_GRAB=ppo:bench/checkpoints/ppo_carry3_80000.zip python dev/carry_test.py 120 6   # the carry-trained grab
MUJOCO_GL=cgl CARRY_PLACE=1 CARRY_STARTS=starts_pp_test CARRY_SPLIT=test python dev/carry_test.py 120 6   # CMA
python bench/pp_report.py --add "Carry-trained RL=carry_test_pp_ppo_carry3_80000_test.json"   # the table above

# train the grab for the carry, then choose a checkpoint on validation
GRAB_CARRY=1 MUJOCO_GL=cgl caffeinate -i python bench/train_ppo.py --run carry --steps 80000 --envs 6 \
    --resume bench/checkpoints/ppo_first_50000.zip
MUJOCO_GL=cgl python bench/select_carry.py --controllers "cma,ppo:bench/runs/carry/checkpoints/*.zip" --split val --choose
```

To watch one run in the viewer (grab, carry, put-down; the view follows the robot):

```bash
MUJOCO_GL=cgl mjpython bench/watch_pp.py perturbed_test_017              # carry-trained RL grab (macOS: mjpython)
MUJOCO_GL=cgl mjpython bench/watch_pp.py nominal_test_011 --grab cma     # the same start with CMA
```

`make_pp_starts.py 20 0 0 6` makes train starts instead. `PP_LOOK=0` makes the same starts without the look-around.

## Settings you can change without editing code

All are environment variables, for example `PARK_X=0.55 WRAP_LATERAL=0.05 mjpython autopilot_boxlift_cv.py`.

| Variable | Default | Meaning |
|---|---|---|
| `PARK_X` | 0.52 | How far ahead the box is when the robot stops (m). The most sensitive setting |
| `PARK_ANGLE` | 20 | How far to the side the box is when parked (degrees). Positive is left |
| `WRAP_LATERAL` | 0.055 | Sideways offset the turn aims for (m) |
| `WRAP_NK`, `WRAP_TP`, `WRAP_TD`, `WRAP_CR` | 24.21, -71.14, 0.1095, 0.0886 | Neck bend (deg), trunk bend (deg), trunk extension (m), crouch (m) |
| `WRAP_M1`, `WRAP_M2`, `WRAP_M3` | 10.2, 19.56, 29.95 | Cable pull while squeezing, cinching and lifting (N) |
| `WRAP_PSI` | 42.96 | Curl direction (deg). Mirrored automatically for a box on the right |
| `WRAP_T_REACH`, `WRAP_T_UP`, `WRAP_T_LEGS` | 4.0, 4.99, 4.61 | Timings (s) |
| `WRAP_ADV` | 0 | Optional forward creep before curling (m). Off by default |
| `WRAP_ADV_TIMEOUT`, `WRAP_CONTACT_X`, `WRAP_CONTACT_Y` | 12, 0.50, 0.10 | Only used if `WRAP_ADV` is on |
| `WRAP_TURN` | 1 | Set to 0 to skip the turn |
| `TRUNK_STIFF` | 0.25 | Trunk softness (1 is the original stiff trunk) |
| `CABLE_MAX_N` | 30 | Cable force cap (N) |
| `STACK_RENDER_EVERY` | 15 | Physics ticks per camera frame |
| `VISION_FRAME` | 320x240 | Camera resolution |
| `ELEPHANT_PYNPUT` | unset | Set to 1 to use a global key listener instead of the viewer's own key handler |

The viewer's own key handler is the default. The global key listener crashed the viewer on some macs.

## Motor sizing

The first design asked for 60 N on each cable, which is not a hobby-servo number. The cable force is the motor torque divided by the spool radius, `F = torque / r_spool`.

A Dynamixel XL430-W250-T is a reasonable fit: 1.4 N m stall torque at 11.1 V, about 1.3 A, 57 g, multi-turn range, and a PWM mode for force-style control. With a spool of 2 to 3 cm radius, that is roughly 45 to 70 N at stall, so a 30 N working cap leaves a comfortable margin. A standard MG996R hobby servo only turns 180 degrees, which is too little cable travel for a coil. Cable travel in this trunk is about 6 to 12 cm.

## Repository layout

```
sim/                         The robot's brain and body. Cameras only.
  robot_elephant_quadruped.xml   The model: body, trunk, cables, cameras, box. No sensors.
  meshes/                        Trunk segment meshes
  quadruped_grasp_core.py        Loads the model, actuator helpers, trunk softening, key handler
  walk_gait.py, leg_ik.py        Leg kinematics and stance
  wheel_drive.py                 Wheel velocity targets for driving and spinning
  vision.py                      Camera rendering, colour test, ray geometry, fusion, floor zones
  carry_drive.py                 v3: carry the held box to zone B (turn by time, drive, steer by camera)
  place_sequence.py              v3: put the box down and back away
  grasp_sequence.py              The grab choreography and its settings
  elephant_grasp_cv.py           The state machine: search, approach, park, wrap, verify
  autopilot_boxlift_cv.py        The viewer program you run

dev/                         Test and tuning tools. These read ground truth.
  ground_truth_eval.py           True box pose, used only to score
  e2e_test.py, diag.py           End-to-end runs and per-phase diagnostics
  carry_test.py                  v3: grab, carry and put down from saved starts; scores each stage
  pad_eval.py                    v3: zone detection accuracy and false-positive check
  tune_run.py, tune_snap.py      One scored run; save a physics state at the start of the reach
  feas3.py, cma_wrap.py          Run only the grab from a saved state; the settings search
  scan.sh, show.py               Run several configurations in parallel; print them compactly
  make_figures.py, make_charts.py  Produce the images in docs/
  cma_best.json                  The best settings the search found
  earlier_searches/              Scripts from earlier versions of the search (older box and trunk)

bench/                       v2 benchmark and RL. Reads ground truth to score and to train.
  make_starts.py                 Saved start states (train / validation / test, two tiers)
  rollout.py                     One grab from a saved state; outcome labels; camera self-check
  grab_env.py                    Gymnasium environment: five decisions per grab
  asym_policy.py, train_ppo.py   Camera-only actor, ground-truth critic; PPO training
  benchmark.py                   Any controllers on the same starts: intervals, labels, McNemar
  select_ckpt.py                 Choose a checkpoint on validation, then score it on test
  report.py, watch.py            Charts and REPORT.md; replay any start in the viewer
  watch_pp.py                    v3: watch a whole pick-and-place run in the viewer
  make_grid.py                   Render six training episodes side by side (image and GIF)
  make_pp_starts.py              v3: pick-and-place starts (zones A and B, look-around, saved at REACH)
  pp_report.py                   v3: full-task table on the test starts
  carry_shake.py                 v3: a blind carry after the grab (the carry reward, and checkpoint choice)
  select_carry.py                v3: grab + carry score for controllers and checkpoints
  starts/, results/, checkpoints/  The start set, the results reported above, the chosen policy
  tests/                         Unit and simulation tests

docs/images/                 Figures and viewer screenshots used above
```

## Things that went wrong on the way

- **The viewer crashed on open.** A global keyboard listener thread crashed it on macOS. Using the viewer's own key callback fixed it.
- **"Toppled" and "pushed" alarms fired falsely.** With the trunk curled round the box, the cameras see only part of it, so the box looked flat or moved. The alarms aborted good grabs, so they were removed.
- **The camera lift check is conservative.** A curled trunk can hide the box base, so it sometimes calls a real lift "not confirmed". Judge by what the viewer shows.
- **The head cameras move with the neck.** Using them during the wrap shifted the box estimate by about 6 cm. The wrap uses only the torso-mounted chest camera.
- **The search rewarded the wrong thing.** See [Tuning the grab with a search](#tuning-the-grab-with-a-search).
- **Ordering matters more than it looks.** Turning before bending the neck, and parking to one side, each turned a failure into a lift.

## Future work

### Closing the loop

The grab in this repository is an open-loop, hand-parameterised sequence. Its ten settings were tuned in simulation by CMA-ES, but the controller never uses what it sees after the reach begins. The result is a narrow success region: a change of about 1 cm in the park position, or a rounding change in a setting, can flip a run from a lift to a toppled box (see [Results and honest status](#results-and-honest-status)). Closing the loop with the existing camera stream is the most direct way to widen that region; v2 does this at the phase level and measures the result.

### The learned grab, next steps

[v2](#v2-a-benchmark-and-a-learned-grab-measured-on-it) built the environment, trained a camera-only residual policy and measured it. What it leaves open:

- **More seeds and longer training.** One run is a single sample of what PPO does here; the validation curve had not clearly levelled off at 50,000 decisions.
- **Continuous control.** Decisions every 0.1 s instead of five per grab, once rendering is fast enough.
- **A better self-check.** The camera lift check should account for the box sliding before it is trusted to report success.
- **Sim-to-real.** Randomised lighting, box colour, camera pose error, friction and cable stiffness, then image noise and latency on the chest-camera stream.

### Pick and place, next steps

- **A second training seed** for the carry-trained grab, and the remaining two toppled sticks.
- **Why the look-around still costs the CMA grab.** Even after returning to within a few centimetres, it lifts 30 of 40 train starts against 36 without a spin. The carry-trained RL grab lifts 118 of 120 test starts with the look-around, so it is no longer the limit.
- **Set the box down upright**, and count a box as placed only when it lies wholly inside B.
- **Start from anywhere.** The robot still starts about 1 m from the box, facing it, as in v2.

### Hardware and carry quality

The box currently ends tilted about 30 degrees from upright, held in the coil. A better coil position or a hook-shaped tip may keep it upright. Cable motors and spools are sized in [Motor sizing](#motor-sizing); a hardware build would also need a real chest camera whose pose error is within the tolerance assumed by the close-range correction.
