| Controller | Tier | n | Success | 95% CI | Mean lift (cm) | Labels (lifted/tilted/dropped/toppled/pushed/missed) | Camera check acc. |
|---|---|---|---|---|---|---|---|
| cma | nominal | 60 | 54 (90%) | 80-95% | 7.81 | 54/0/0/4/2/0 | 97% |
| cma | perturbed | 60 | 50 (83%) | 72-91% | 6.6 | 50/0/1/8/1/0 | 97% |
| cma | all | 120 | 104 (87%) | 79-92% | 7.21 | 104/0/1/12/3/0 | 97% |
| ppo:first/ppo_50000 | nominal | 60 | 59 (98%) | 91-100% | 10.11 | 59/0/1/0/0/0 | 98% |
| ppo:first/ppo_50000 | perturbed | 60 | 56 (93%) | 84-97% | 9.4 | 56/0/0/3/1/0 | 97% |
| ppo:first/ppo_50000 | all | 120 | 115 (96%) | 91-98% | 9.75 | 115/0/1/3/1/0 | 98% |

| A vs B | Tier | Paired starts | Only A lifted | Only B lifted | McNemar p |
|---|---|---|---|---|---|
| cma vs ppo:first/ppo_50000 | nominal | 60 | 1 | 6 | 0.125 |
| cma vs ppo:first/ppo_50000 | perturbed | 60 | 1 | 7 | 0.07031 |
| cma vs ppo:first/ppo_50000 | all | 120 | 2 | 13 | 0.00739 |
