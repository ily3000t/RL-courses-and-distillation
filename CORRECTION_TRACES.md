# Correction outcomes on fresh development traffic

The five ordinary BC policies and their two fixed random correction counterparts used the 48 pressure scenes from the early handoff protocol. All 720 evaluation runs and 226 instrumented replays finished at experiment revision `561faad`. Replays reproduced the duration and outcome of each selected original run. Costs were 37,082 evaluation and 19,141 additional tracing decisions. No teacher queries or training updates were made.

| Arm | Success / 240 | Missed to success | Missed to pre-merge timeout | Success to pre-merge timeout |
| --- | ---: | ---: | ---: | ---: |
| Ordinary BC | 111 | – | – | – |
| Random 104733 | 146 | 46 | 24 | 7 |
| Random 104734 | 142 | 42 | 22 | 6 |

All 31 and 28 newly introduced pre-merge timeouts reached the merge lane and experienced blocked requests. Blocked requests also occurred in 45/46 and 41/42 rescued missed merges. In the missed-to-timeout groups, the median longest low-speed interval near the merge was 59.9 and 60.0 seconds. In the missed-to-success groups the medians were 10.0 and 10.55 seconds. The proxy did not identify an unrequested open gap in most of either group. These are descriptive signals after driving; the study did not test an action that can safely shorten waiting.

```powershell
$python = 'E:\Programs\EnvAnaconda3\envs\pytorch\python.exe'
& $python -B -m rl_courses.correction_outcome_traces `
  --archive 'E:\Model Distillation\RL-courses-and-distillation\runs' `
  --dev-protocol 'E:\RL-merge-research-v2\runs\early-merge-v1\protocol.json' `
  --output runs/paired-correction-traces-reproduction
```
