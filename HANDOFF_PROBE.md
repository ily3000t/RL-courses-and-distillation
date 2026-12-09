# Frozen small SAC handoffs before the merge entrance

Run five final 120,000-decision small SACs from the failure curriculum on the 48 Hard training scenes. For the same receiver and traffic seed, record a normal drive and replay natural prefixes from the receiver, the next small SAC seed cyclically, and the paired reference-weighted teacher (seeds 47 through 51). Keep every source trajectory. The handoff occurs at the first decision within 150 or 50 meters upstream while unmerged.

Replay all actions from reset under the original SUMO seed. Check the simulator clock, decision count, active vehicle states, lane status and all 11 observations before the receiver drives. The original deadline continues. Self replay must match every subsequent action, terminal info and duration. Every reached prefix is saved in the local pool with its decision index and input actions. An unreached anchor counts as the normal outcome for the population comparison and is also reported as unreached.

```powershell
$python = 'E:\Programs\EnvAnaconda3\envs\pytorch\python.exe'
$archive = 'E:\Model Distillation\RL-courses-and-distillation\runs'
& $python -B -m rl_courses.handoff_probe --archive $archive `
    --output runs/handoff-reproduction --workers 5
```

Use a fresh output directory. The archive must contain the original final checkpoints, scene catalogs, experiment manifests and training summaries. The run writes a manifest with the command, versions, SHA, seeds, checkpoint digests, rules and gate. Each receiver has its own pool and episode file. The report records checksums, costs and results by donor outcome and observable gap condition.

## Result at experiment revision `8f8c55d`

All 240 receiver-scene pairs reached both positions for all three sources. Normal starts succeeded in 218 episodes, timed out in 18, and missed the merge in four. All 480 self handoffs reproduced their reference drive.

| Source | Meters upstream | Successes / 240 | Rescued | Lost | Net points |
| --- | ---: | ---: | ---: | ---: | ---: |
| Other small SAC | 150 | 214 | 3 | 7 | -1.67 |
| Other small SAC | 50 | 218 | 3 | 3 | 0.00 |
| Reference-weighted teacher | 150 | 215 | 2 | 5 | -1.25 |
| Reference-weighted teacher | 50 | 218 | 3 | 3 | 0.00 |

No collision was observed. None of the four conditions reached the prespecified threshold of three percentage points of net gain. The full gate also requires a positive net for at least three receiver seeds, rescues on at least three different scenes, a positive net after removing the best scene, and no net increase in collisions. The diagnostic consumed 47,489 source decisions, 22,053 prefix-replay decisions and 72,288 post-handoff decisions. There were 720 source resets and 1,440 replay resets. These are action decisions, with startup traffic warmup incurred separately at each reset.

These findings describe mature receivers on previously trained scenes. Earlier Hard validation logs for these five runs recorded 30/60 successful normal starts at 10,000 decisions, 50/60 at 20,000 and 53/60 at 120,000. The source archives save best and final models. The five best snapshots range from 80,000 to 120,000 decisions. The early logs contain no observations of mid-trajectory handoffs. Estimating whether intermediate starts accelerate early learning would require a separately frozen early receiver. The ordered-versus-mixed training comparison was gated on the diagnostic.
