# Benchmark report: run `first`

Platform Darwin-arm64, MuJoCo 4.1.0, git 75736bc, 120 held-out test starts (60 nominal + 60 perturbed). Success = box ≥ 3 cm up and within ~45° of upright at the end (simulator ground truth).

## Headline (checkpoint chosen on validation, scored once on test)

- Chosen: **ppo:first/ppo_50000** (rule: highest validation success; ties: higher mean lift, then earlier checkpoint).
- Test: **115/120** lifted (95% 91–98%) vs CMA 104/120 (79–92%).
- Same starts: only CMA lifted 2, only PPO lifted 13; exact McNemar p = 0.00739.

## Success by controller and tier

| Controller | Nominal | Perturbed | All | 95% CI (all) | Mean lift, all runs (cm) |
|---|---|---|---|---|---|
| pre-search | 32/60 | 39/60 | **59%** | 50–68% | 2.23 |
| CMA-tuned | 54/60 | 50/60 | **87%** | 79–92% | 7.21 |
| PPO untrained | 53/60 | 51/60 | **87%** | 79–92% | 7.15 |
| PPO chosen @50000 | 59/60 | 56/60 | **96%** | 91–98% | 9.75 |

## Every checkpoint on the test starts (learning curve data)

| Checkpoint | Lifted | 95% CI | Only CMA / only PPO | McNemar p vs CMA |
|---|---|---|---|---|
| ppo_0 | 104/120 (87%) | 79–92% | 3 / 3 | 1.0 |
| ppo_2000 | 107/120 (89%) | 82–94% | 3 / 6 | 0.50781 |
| ppo_4000 | 96/120 (80%) | 72–86% | 11 / 3 | 0.05737 |
| ppo_6000 | 85/120 (71%) | 62–78% | 22 / 3 | 0.00016 |
| ppo_8000 | 93/120 (78%) | 69–84% | 16 / 5 | 0.0266 |
| ppo_10000 | 85/120 (71%) | 62–78% | 23 / 4 | 0.00031 |
| ppo_12000 | 93/120 (78%) | 69–84% | 15 / 4 | 0.01921 |
| ppo_14000 | 96/120 (80%) | 72–86% | 14 / 6 | 0.11532 |
| ppo_16000 | 101/120 (84%) | 77–90% | 12 / 9 | 0.66362 |
| ppo_18000 | 105/120 (88%) | 80–92% | 8 / 9 | 1.0 |
| ppo_20000 | 109/120 (91%) | 84–95% | 3 / 8 | 0.22656 |
| ppo_20250 | 107/120 (89%) | 82–94% | 5 / 8 | 0.58105 |
| ppo_22000 | 110/120 (92%) | 85–95% | 2 / 8 | 0.10938 |
| ppo_24000 | 109/120 (91%) | 84–95% | 5 / 10 | 0.30176 |
| ppo_26000 | 116/120 (97%) | 92–99% | 1 / 13 | 0.00183 |
| ppo_28000 | 115/120 (96%) | 91–98% | 1 / 12 | 0.00342 |
| ppo_30000 | 115/120 (96%) | 91–98% | 0 / 11 | 0.00098 |
| ppo_32000 | 115/120 (96%) | 91–98% | 1 / 12 | 0.00342 |
| ppo_34000 | 114/120 (95%) | 90–98% | 1 / 11 | 0.00635 |
| ppo_36000 | 116/120 (97%) | 92–99% | 1 / 13 | 0.00183 |
| ppo_38000 | 111/120 (92%) | 86–96% | 4 / 11 | 0.11847 |
| ppo_40000 | 117/120 (98%) | 93–99% | 0 / 13 | 0.00024 |
| ppo_42000 | 116/120 (97%) | 92–99% | 1 / 13 | 0.00183 |
| ppo_44000 | 117/120 (98%) | 93–99% | 0 / 13 | 0.00024 |
| ppo_46000 | 115/120 (96%) | 91–98% | 0 / 11 | 0.00098 |
| ppo_48000 | 115/120 (96%) | 91–98% | 1 / 12 | 0.00342 |
| ppo_50000 | 115/120 (96%) | 91–98% | 2 / 13 | 0.00739 |
| ppo_50250 | 117/120 (98%) | 93–99% | 0 / 13 | 0.00024 |

## How grabs end

| Controller | lifted | lifted_tilted | dropped | toppled | pushed | missed |
|---|---|---|---|---|---|---|
| pre-search | 71 | 11 | 1 | 37 | 0 | 0 |
| CMA-tuned | 104 | 0 | 1 | 12 | 3 | 0 |
| PPO untrained | 104 | 0 | 1 | 12 | 3 | 0 |
| PPO chosen @50000 | 115 | 0 | 1 | 3 | 1 | 0 |

## The robot's own camera check vs ground truth

TP = says lifted and was; FP = says lifted but was not; FN = says not lifted but was.

| Controller | TP | FP | FN | TN | Agreement |
|---|---|---|---|---|---|
| pre-search | 71 | 11 | 0 | 38 | 91% |
| CMA-tuned | 104 | 4 | 0 | 12 | 97% |
| PPO untrained | 104 | 5 | 0 | 11 | 96% |
| PPO chosen @50000 | 115 | 3 | 0 | 2 | 98% |

## Starts no controller lifts (0)

none

![learning curve](figures/learning_curve.png)

![outcomes](figures/outcomes.png)

![per start](figures/per_start.png)
