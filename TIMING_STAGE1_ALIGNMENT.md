# Timing edits under the original stage-one training protocol

Train uniform timing edits and their original-family control from scratch using the archived two-layer 128-unit SAC on CUDA and seeds 42–46. Each learner performs 120,000 decisions. Choose the pool at each episode reset from the alternating 500-decision allocation. The episode can continue across the pool boundary. Apply the original 10,000-decision truncation boundaries and the same validation cadence to both arms.

The calibrated bank supplies 11 original families and their early/original/late variants. The edited arm changes the departure time of two adjacent mainline vehicles together. The original-family arm draws the same tags and writes the original routes. Both charge the 1,327 historical calibration decisions. Each saves an additional post-update checkpoint at 118,673 decisions for the equal-total-cost comparison.

The seven archived controls are Hard-only, three-density uniform, PLR, fixed curriculum, equal-quota shuffled, failure sampling and reference-weighted sampling. Manifests, training scene catalogs, software versions, run status and checkpoint hashes are retained for all 35 models. The primary evaluation uses the 120,000-decision checkpoints. The historical validation-selected best checkpoint is a secondary endpoint. Evaluate the policies from the normal ramp start on 24 ordinary Hard scenes and the same 96 unedited pressure scenes, using the same CPU evaluation path. The new pressure seeds did not overlap the 2,843 distinct historical traffic seeds recovered from local manifests and protocols.

The primary intervention contrast compares uniform edits with the original-only arm on stress success at equal training. The progression checks also compare with failure sampling at equal total cost and with prespecified mature teacher references at equal training. Each positive criterion requires at least three percentage points of gain, a crossed paired 95% lower bound above zero, and no observed collision increase. The five-seed study screens whether a larger independent confirmation is justified.

```powershell
$python = 'E:\Programs\EnvAnaconda3\envs\pytorch\python.exe'
$archive = 'E:\Model Distillation\RL-courses-and-distillation\runs'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:TF_CPP_MIN_LOG_LEVEL = '3'
& $python -B -u -m rl_courses.timing_stage1 --archive $archive `
    --output runs/timing-stage1-aligned-reproduction --train-workers 5 --eval-workers 6
```

The command uses the completed timing calibration and small-policy replication under the default source directories. The launch manifest includes the Git revision, precise inputs, command and environment. Use the same revision and environment with `--resume` after a failed run. Evidence and checkpoints are local under the ignored run directory.

## Results at `0a95179`

| Arm | Hard final success / 120 | Pressure final success / 480 | Pressure best success / 480 | Pressure final pre-merge timeout / 480 | Pressure final missed merge / 480 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Uniform timing | 106 | 282 | 285 | 183 | 4 |
| Original-only families | 96 | 284 | 288 | 156 | 33 |
| Three-density uniform | 102 | 307 | 292 | 149 | 17 |
| PLR | 102 | 293 | 285 | 169 | 8 |
| Hard-only | 100 | 281 | 282 | 179 | 7 |
| Fixed curriculum | 92 | 271 | 276 | 174 | 27 |
| Equal-quota shuffled | 102 | 294 | 285 | 161 | 15 |
| Failure sampling | 98 | 284 | 280 | 158 | 26 |
| Reference-weighted | 99 | 283 | 292 | 148 | 42 |

| Pressure contrast for uniform timing | Difference in percentage points | Crossed 95% interval |
| --- | ---: | ---: |
| Final minus Original-only families | -0.42 | -8.13 to +6.88 |
| Final minus Three-density uniform | -5.21 | -12.29 to +1.25 |
| Final minus PLR | -2.29 | -7.29 to +2.08 |
| Final minus Hard-only | +0.21 | -4.38 to +4.79 |
| Final minus Fixed curriculum | +2.29 | -3.13 to +8.54 |
| Final minus Equal-quota shuffled | -2.50 | -8.54 to +3.33 |
| Final minus Failure sampling | -0.42 | -5.83 to +5.63 |
| Final minus Reference-weighted | -0.21 | -7.71 to +6.46 |
| Equal total cost minus Original-only families | -0.63 | -7.50 to +5.42 |
| Equal total cost minus Failure sampling | 0.00 | -6.04 to +6.25 |

All reported evaluations observed zero collisions. On the primary stress contrast, uniform timing rescued 35 episodes and lost 37, with seed differences of -1, +8, -4, +3 and -8 successes. Final timing policies missed the entrance 29 fewer times and experienced 27 additional pre-merge timeouts relative to original-only training. The stress advantage remains absent at the validation-selected checkpoints (285 versus 288 successes). Three-density uniform had the highest final stress point estimate at 307/480.

Uniform timing had the highest ordinary Hard point estimate at 106/120. Its difference from original-only families was +8.33 points, with the crossed 95% interval extending from 0 to +20.00 points. Against three-density uniform the difference was +3.33 points (-5.83 to +13.33). Equal-cost stress success was 284/480 for uniform timing and failure sampling, and 287/480 for original-only families. The frozen advancement criteria did not pass. The Hard point estimate describes a possible distribution-specific effect and the independent stress endpoint drives the teacher decision.

All 12,000 independent evaluation episodes were checked against the frozen scene lists. Independent aggregation reproduced the crossed intervals and seed-level differences. Paired timing streams shared 5,936 family and variant draws. Selecting the pool at the next reset allowed actual family exposure to vary with episode duration, averaging 59,046.6 decisions for uniform timing and 58,292.6 for original-only families. New training used 1,200,000 decisions. Allocated historical calibration, checkpoint selection and final evaluations used 13,270, 206,299 and 1,080,005 decisions respectively. All 42 repository tests passed, and 48 archived pressure episodes from PLR and reference-weighted controls reproduced their stored outcomes and durations.

Local evidence is under `runs/timing-stage1-aligned-v1`. Start with `protocol.json` and `report.json`.
