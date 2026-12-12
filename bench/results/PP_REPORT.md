# Pick-and-place benchmark (held-out test starts)

120 test starts (nominal + perturbed park), zone B 2-3 m away in any direction. Each stage counts over all starts; 95% Wilson intervals.

| Stage | CMA grab | Learned grab (PPO) |
|---|---|---|
| lifted | 104/120 (87%, 79-92%) | 112/120 (93%, 87-97%) |
| carried to B | 101/120 (84%, 77-90%) | 98/120 (82%, 74-88%) |
| put down inside B | 101/120 (84%, 77-90%) | 98/120 (82%, 74-88%) |
| ...wholly inside B | 59/120 (49%, 40-58%) | 47/120 (39%, 31-48%) |
| full task, nominal only | 51/60 (85%, 74-92%) | 53/60 (88%, 78-94%) |
| full task, perturbed only | 50/60 (83%, 72-91%) | 45/60 (75%, 63-84%) |

Paired on the full task: only CMA grab succeeds on 16 starts, only Learned grab (PPO) on 13; exact McNemar p = 0.711.
- CMA grab: put-down distance from B's centre median 3.7 cm, max 12.6 cm.
- CMA grab failures: 13 grab toppled, 3 dropped while carrying, 2 grab dropped, 1 grab pushed
- Learned grab (PPO): put-down distance from B's centre median 4.7 cm, max 10.6 cm.
- Learned grab (PPO) failures: 11 dropped while carrying, 8 grab toppled, 3 failed
