# Reproduce the archived normal-start policy comparison

The frozen protocol at historical revision `118001b` specifies 96 stress scenes, 26 checkpoints, five student seeds and one teacher. Keep the archived `runs` tree intact or relocate it as a unit. The historical absolute paths are resolved under the supplied archive. The two commands create separate output directories.

```powershell
$py = 'E:\Programs\EnvAnaconda3\envs\pytorch\python.exe'
$runs = 'E:\Model Distillation\RL-courses-and-distillation\runs'
& $py -B -m rl_courses.policy_comparison --archive $runs --mode archive --output runs/recomputed
& $py -B -m rl_courses.policy_comparison --archive $runs --mode simulate --workers 5 --output runs/resimulated
```

Archive mode verifies the original protocol, model and training-manifest hashes, the archived status, model identity and physical scene panel. Simulation mode uses fresh SUMO episodes from the same frozen checkpoints and scenes. Both modes recalculate the original paired bootstrap statistics and check all primary and secondary summary fields against the archived report. New manifests distinguish archived evaluation decisions from the new simulation cost.

| Deployed policy | Success |
| --- | ---: |
| Uniform small SAC | 269/480 |
| Failure-sampling small SAC | 291/480 |
| Ordinary BC | 203/480 |
| Random correction BC, draw 104733 | 251/480 |
| Random correction BC, draw 104734 | 248/480 |
| Reference-weighted teacher | 55/96 |

All students deploy 5,058 parameters and the teacher deploys 18,306. The two correction draws are averaged within student and scene for the primary comparison against failure sampling. Previously inspected final outcomes are historical evidence.
