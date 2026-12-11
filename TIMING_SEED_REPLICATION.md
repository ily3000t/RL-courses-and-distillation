# Timing edit replication with new training seeds

Train three small SAC arms from scratch with seeds 3101–3116. Use the original SUMO environment and freeze 96 unedited pressure scenarios before training. Evaluate from the normal ramp origin with the final checkpoint of each run. The stress panel overlaps none of the 2,651 distinct traffic seeds recovered from 1,384 archived manifests, protocols, and configurations.

The uniform timing arm draws early, original and late variants of the same 11 calibrated families. The original-family arm uses the same family and timing-tag streams and writes the original departure times for all tags. Each trains for 13,673 student decisions, including 7,000 regular and 6,673 family decisions. Both charge 1,327 archived calibration decisions. The broad failure-sampling arm trains for the full 15,000 decisions on the original catalog. No new calibration was run. The decision metric counts policy and scout actions after simulator warmup.

The primary estimate is uniform timing minus original-family success at the same decision budget. The frozen rule requires a gain of at least three percentage points, a positive lower bound of the crossed paired 95% bootstrap interval over training seeds and scenes, and no observed collision increase. Contrasts with failure sampling describe performance at equal total decisions.

```powershell
$python = 'E:\Programs\EnvAnaconda3\envs\pytorch\python.exe'
$archive = 'E:\Model Distillation\RL-courses-and-distillation\runs'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:TF_CPP_MIN_LOG_LEVEL = '3'
& $python -B -u -m rl_courses.timing_replication --archive $archive `
    --output runs/timing-replication-reproduction --workers 14
```

Keep the input archives under the default source, placebo and probe directories, or pass their paths explicitly. The run manifest records the executed SHA, command, seeds, frozen configuration, simulator and package versions. The report links each evaluation to its checkpoint and training ledger by SHA-256. A failed run can use `--resume` with the same output path, code revision and environment.

## Results at `a605bbc`

| Arm | Success / 1,536 | Timeout / 1,536 | Pre-merge timeout / 1,536 | Missed merge / 1,536 | Collision / 1,536 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Uniform timing edits | 627 (40.82%) | 710 | 682 | 199 | 0 |
| Original-only families | 632 (41.15%) | 643 | 609 | 261 | 0 |
| Broad failure sampling | 620 (40.36%) | 698 | 670 | 218 | 0 |

| Paired success contrast | Difference in percentage points | Crossed 95% interval | Improving training seeds |
| --- | ---: | ---: | ---: |
| Uniform timing edits minus Original-only families | -0.33 | -8.46 to +7.29 | 8/16 |
| Uniform timing edits minus Broad failure sampling | +0.46 | -8.01 to +8.14 | 8/16 |
| Original-only families minus Broad failure sampling | +0.78 | -7.10 to +8.79 | 8/16 |

The primary contrast fell short of the minimum gain and positive lower-bound criteria. All arms observed zero collisions. The earlier five-seed estimate was +12.29 percentage points, with a crossed interval of -4.17 to +29.38. The 16 fresh seeds split evenly between gains and losses, with 165 matched episodes changing to success and 170 changing away from success. The timing edits yielded 62 fewer missed merges and 73 more pre-merge timeouts than original-only exposure. In paired records, 138 missed merges became pre-merge timeouts, and 72 episodes changed in the reverse direction. The final success rate shows no reproducible improvement from the timing edit under this protocol. The interval allows effects in either direction.

All 48 runs and 4,608 evaluations passed the manifest, checkpoint and scenario checks. Independent aggregation reproduced the success contrasts and crossed intervals from episode outcomes. Training logs confirmed 2,149 identical shared family and timing-tag selections across the paired streams, with different episode counts after some shared prefixes. The run used 677,536 new training decisions, charged 42,464 historical calibration decisions across the family arms, and used 492,513 evaluation decisions. The 42 repository tests passed.

Local evidence is under `runs/timing-replication-v1`. Start with `protocol.json` and `report.json`.
