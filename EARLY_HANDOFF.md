# Early small SAC handoffs on pressure development traffic

The primary contrast uses five archived 15,000-step uniform scratch receivers and five independently seeded final reference-weighted teachers. The 48 new pressure scenes use generator seed 202612091. Each source hands off at the first upstream decision within 50 m and the first unmerged decision on merge_0. A source may merge during an action before the next decision or never reach the lane. Missing anchors retain the normal-start outcome. The simulator clock and full observed traffic are checked after replay. Self replays must reproduce all remaining actions and terminal info. All conditions use the full 240-pair denominator.

| Condition | Reached | Success / 240 | Rescued | Lost |
| --- | ---: | ---: | ---: | ---: |
| Normal start | 240 | 97 | – | – |
| Teacher, 50 m | 239 | 132 | 46 | 11 |
| Teacher, merge_0 decision | 192 | 142 | 55 | 10 |

At experiment revision `7db2878`, the primary paired gain was 18.75 percentage points. The exploratory crossed seed and scene bootstrap interval was 2.92 to 33.75 points. Per-seed net successes were -2, +17, +8, +9 and +13. No collision was observed. The probe consumed 48,311 source, 21,762 prefix and 46,517 continuation decisions. All five checks passed. This is the conditional value of a teacher prefix for a frozen receiver. A normal-start training experiment measures transfer.

```powershell
$python = 'E:\Programs\EnvAnaconda3\envs\pytorch\python.exe'
& $python -B -m rl_courses.early_handoff --archive 'E:\Model Distillation\RL-courses-and-distillation\runs' `
  --output runs/early-merge-reproduction --workers 5
```
