# Distillation from timing and PLR teachers on ordinary Hard

The teacher-source comparison uses the five matched 120,000-decision final timing and PLR policies from the aligned stage-one experiment. Resolve and hash the checkpoints before running. The same five seeds index the archived 120,000-decision, three-density-uniform small SAC controls. No source is selected from the new evaluation results.

Each teacher collects 64 rows from each of the same 144 original training scenes. The matched pair shares the collection-noise seed. Actions during collection are stochastic SAC actions and target labels are the deterministic means after tanh. Collection stops at the fixed quota. The two teachers can visit different states, so the experiment measures the overall effect of teacher choice under the same collection procedure.

Both BC students use the stock MSE loss, the 5,058-parameter deterministic actor, the same initialization and batch seed for each pair, 256 rows per update, and a fixed checkpoint after 2,000 updates on CPU. The direct SAC's deployment actor also has 5,058 parameters. A teacher has 18,306 parameters. The deterministic parameter count excludes the training-only critic and log-standard-deviation layers.

The primary endpoint uses 96 new unedited ordinary Hard scenes with demand of 2,000 vehicles per hour. The holdout has no overlap with the 2,939 traffic seeds recovered from archived manifests and protocols. All five groups drive from normal start under one evaluation protocol. The primary paired success contrast is timing BC minus PLR BC. Compare the teachers, the students against their teachers, and the students against direct SAC on the same panel. Paired intervals independently resample the matched run seeds and shared scenes. The practical gain rule requires at least three percentage points, a positive lower 95% bound, and no observed collision increase.

```powershell
$python = 'E:\Programs\EnvAnaconda3\envs\pytorch\python.exe'
$archive = 'E:\Model Distillation\RL-courses-and-distillation\runs'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:TF_CPP_MIN_LOG_LEVEL = '3'
& $python -B -u -m rl_courses.timing_hard_distillation --archive $archive `
    --output runs/timing-hard-distill-reproduction --workers 12
```

The aligned stage-one study defaults to `runs/timing-stage1-aligned-v1`. The protocol records the exact command, commit, versions, input hashes and configurations. Resume a failed run with `--resume` in the same committed revision and environment.

## Results at `2942328`

| Arm | Success / 480 | Missed merge / 480 | Pre-merge timeout / 480 | Post-merge timeout / 480 | Collision / 480 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Timing teacher | 421 (87.71%) | 8 | 25 | 26 | 0 |
| PLR teacher | 429 (89.38%) | 6 | 22 | 23 | 0 |
| Timing BC | 273 (56.88%) | 188 | 9 | 10 | 0 |
| PLR BC | 211 (43.96%) | 255 | 8 | 6 | 0 |
| Direct small SAC | 421 (87.71%) | 15 | 25 | 19 | 0 |

| Paired success contrast | Difference in percentage points | Crossed 95% interval |
| --- | ---: | ---: |
| Timing BC minus PLR BC | +12.92 | -2.08 to +30.21 |
| Timing teacher minus PLR teacher | -1.67 | -5.00 to +1.25 |
| Timing BC minus Timing teacher | -30.83 | -46.04 to -15.83 |
| PLR BC minus PLR teacher | -45.42 | -55.21 to -36.04 |
| Timing BC minus Direct small SAC | -30.83 | -45.00 to -16.04 |
| PLR BC minus Direct small SAC | -43.75 | -52.29 to -35.00 |

The timing teacher's advantage on the earlier Hard panel did not recur on the independent panel. Its BC student achieved 62 more successes than PLR BC. The paired net changes were 0, -1, 0, +41 and +22, with 107 successes gained and 45 lost across the 480 matched episodes. The crossed interval includes zero and the practical gain rule did not pass. Timing BC had 67 fewer missed merges than PLR BC. In the paired records, 104 PLR BC missed merges became timing BC successes and 44 episodes changed in the reverse direction.

The timing and PLR students retained 64.85% and 49.18% of their teacher success rates respectively. Both use 72.37% fewer deployment parameters than the teachers. The direct SAC has the same deployment parameter count as both students and achieved 421 successes. Its historical interaction budget was 120,000 decisions per policy. The comparison of teacher sources captures the joint effect of supervised actions and visited states at the frozen collection budget.

Independent checks reproduced the paired intervals from all 2,400 episode records and verified each collection quota, training ledger and saved checkpoint hash. The run used 92,160 new teacher rollout decisions, no student online training decisions, 20,000 offline updates and 148,995 evaluation decisions. Historical budgets were 1,200,000 teacher training decisions and 600,000 direct SAC training decisions. The budget ledger separately charges 6,635 historical calibration decisions across the five timing teachers. All 42 repository tests passed.

Local evidence is under `runs/timing-hard-distill-v1`. Start with `protocol.json` and `report.json`.
