# Original-only control for the timing families

Reuse the 11 calibrated families, student seeds 72–76, small SAC configuration, archived calibration charge and 500-decision block schedule. The control keeps the density, family and timing-tag random streams used by the uniform timing arm. Each early, original or late tag writes the parent's original vehicle departure times. Route tests check byte-identical XML across the three tags. This setup isolates physical departure timing variation from repeated exposure to the calibrated families. Episode lengths affect restart counts, so both arms share the sampling rule and block exposure times.

Both family arms train for 13,673 student decisions per seed, with 7,000 in normal blocks and 6,673 in family blocks. The charged 1,327 calibration decisions yield the same 15,000-decision cap. Only the original-family arm is newly trained. The archived uniform timing arm and two archived failure-sampling checkpoints are evaluated on the same 96 fresh unedited pressure scenes. The failure-sampling checkpoints represent equal total simulator decisions and equal student decisions. Historical ordinary Hard and prior pressure outcomes are also checked. Archived policies contribute stored outcomes on those panels.

The primary contrast is uniform timing minus original-only at the final checkpoint on the fresh pressure panel. Proceed if the difference is at least three percentage points, at least three seeds improve, the lower crossed paired bootstrap bound exceeds zero and observed collisions do not increase. Only the traffic seeds are new. The training seed set is reused to match model initialization and scenario sampling. The manifest and ledger record checkpoint hashes, costs, protocol inputs and environment versions.

```powershell
$python = 'E:\Programs\EnvAnaconda3\envs\pytorch\python.exe'
& $python -B -m rl_courses.timing_placebo --source runs/timing-train-v1 `
    --output runs/timing-placebo-reproduction --workers 8
```

## Results at `70f47cf`

The new pressure catalog did not overlap any of the 2,232 scene seeds in 35 inspected historical configurations. Training logs matched the first 666 shared family and timing-tag selections, with different episode counts after the shared prefix. The two family arms matched in student decisions, optimizer updates and phase allocations. This run produced 2,520 new evaluation episodes (283,636 decisions), and the result includes 1,800 archived evaluations.

| Policy | Fresh pressure successes / 480 | Fresh pressure timeouts / 480 | Previous pressure successes / 480 | Ordinary Hard successes / 120 |
| --- | ---: | ---: | ---: | ---: |
| Uniform edited timing | 238 | 219 | 228 | 91 |
| Original-only families | 179 | 283 | 180 | 81 |
| Failure sampling, equal total decisions | 190 | 262 | 183 | 82 |
| Failure sampling, equal student decisions | 160 | 207 | 148 | 66 |

All arms observed zero collisions. The primary uniform timing minus original-only contrast was +12.29 percentage points (exploratory paired 95% interval -4.17 to +29.38). Per-seed success changes were +25, +2, -16, +15 and +33. Eighty episodes changed from timeout to success and 19 changed from success to timeout. The previous pressure and ordinary Hard effects were +10.00 and +8.33 points with intervals crossing zero. Original-only exposure minus matched-total failure sampling was -2.29 points (-15.83 to +8.13). Against the equal-student reference it was +3.96 points (-6.88 to +15.42).

Timing variation has a positive point estimate beyond repeated original-family exposure on all three panels. The primary lower confidence bound crosses zero and the progression rule failed. An independent training-seed replication is needed before an adaptive curriculum comparison.
