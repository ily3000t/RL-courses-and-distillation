# Paired merge timing curriculum

The original 8011c79 training tree, SAC architecture, observations, rewards, lane-change safety settings and scene deadlines provide the base. Every episode starts from the ordinary ramp origin. A scenario family uses one seed, one vehicle roster and the same nominal traffic demand. Exactly two consecutive mainline vehicles shift together by -1.25, 0 or +1.25 seconds. The selector preserves the scheduled headway between them, requires slack to their neighboring vehicles and never changes the original vehicle order or the ramp departure. Other traffic still responds through SUMO.

## Validate the intervention

Run frozen small SACs at 15,000 steps (seeds 42–46) and the mature reference-weighted teacher (seed 47) on 12 medium and 12 hard development families. A separate traffic scout holds the ego upstream while observing the two selected vehicles at the fixed merge entrance. Verify that their realized gap centers occur in early/original/late order, span at least one second, have passage widths of at least one second, and differ in width by at most one second. Passage times are sampled every 0.5 seconds. Driver-dependent gap availability and requests are logged separately.

At experiment revision `918d509`, 17/24 families passed this calibration (10 medium and seven hard). Their median center span was 2.5 seconds and median passage-width spread was 0.5 seconds. The frozen teacher could succeed on at least one version in 15 of the 17. Four such families produced a success/failure contrast for at least one small policy, across four of five small-policy seeds. All-policy collisions were zero. The early, original and late variants yielded 94, 96 and 96 total small-SAC successes per 120. The labels specify timing, with difficulty depending on scene and policy. Total diagnostic decisions were 23,700.

## Compare the training methods

Calibrate a new set of families from the original training catalog. Keep all physically calibrated families. The three arms train from scratch with 64x64 SAC and seeds 72–76:

- Normal-start failure sampling uses the historical sampler on the original training catalog.
- Uniform timing uses the same sampler on regular blocks and uniformly selects the version on timing blocks.
- Paired timing uses the same regular blocks and the same density and family draw distribution. Within a family, compare success estimates across adjacent timings. An observed stronger neighbor with a sufficiently large effect makes its weaker neighbor more likely to appear. Use Beta(1,1) smoothing on the last eight completed episodes per variant and keep 30% uniform exploration. Without enough evidence, draw versions uniformly.

Timing blocks and regular blocks alternate every 500 student decisions. Block truncations do not update the sampler. Edited arms share the fixed regular-block exposure. Each timing block can also draw the unmodified member of its family, so its additional unedited exposure can vary by policy. Both edited arms are charged the full training-bank scout cost within their 15,000-decision caps. Archived diagnostic, bank collection, training and evaluation costs have separate entries. Reset warmup is outside the decision metric. There is an additional same-student-step checkpoint for the failure arm.

The primary comparison is paired timing minus uniform timing on 96 previously unused, unedited pressure scenarios. Ordinary Hard cases use the original test split. Neither test panel participates in updates or checkpoint selection. A favorable result requires at least three percentage points of gain, a positive sign on at least three seeds, a positive lower paired interval bound and no observed collision increase.

```powershell
$python = 'E:\Programs\EnvAnaconda3\envs\pytorch\python.exe'
$archive = 'E:\Model Distillation\RL-courses-and-distillation\runs'
& $python -B -m rl_courses.timing_probe --archive $archive --output runs/timing-probe-reproduction --workers 6
& $python -B -m rl_courses.timing_train --archive $archive --probe runs/timing-probe-reproduction --output runs/timing-training-reproduction --workers 8
```

Choose fresh output directories. The protocol freezes the environment, seeds, config, commands, input fingerprints and version information. Checkpoints, route variants and per-episode records stay under ignored runs directories.

## Training results at `ac4b35b`

The bank accepted seven medium and four hard families out of 24 training candidates. A bank scout consumed 1,327 decisions and 72 resets. Each timing arm therefore learned for 13,673 decisions per seed, including 7,000 ordinary blocks and 6,673 timing-block decisions. The failure baseline learned for 15,000. The paired sampler used nonuniform probabilities on 229 of 617 completed timing episodes across five seeds. Independent metrics summarize 2,400 normal-start episodes, including the equal-student-step baseline, with 243,389 evaluation decisions. No collision was observed in these evaluation panels.

| Method | Independent pressure success / 480 | Pressure timeout / 480 | Ordinary Hard success / 120 |
| --- | ---: | ---: | ---: |
| Normal-start failure sampling | 183 | 265 | 82 |
| Uniform timing | 228 | 217 | 91 |
| Paired timing | 209 | 216 | 87 |
| Failure sampling at the matched student checkpoint | 148 | 206 | 66 |

Paired timing minus uniform timing was -3.96 percentage points on pressure scenes, with an exploratory crossed 95% interval of -10.83 to +2.08 and per-seed differences of -13, +2, -4, +3 and -7 successes. The advancement rule failed. Uniform timing minus normal failure sampling was +9.38 points at the same total decision budget (-7.29 to +27.71). The exploratory, equal-student-step contrast between the same two arms was +16.67 points (+4.17 to +29.79). Ordinary Hard point estimates have the same ordering among the three cost-matched arms. The screen used a uniformity and calibration condition that can itself select particular original scenarios. To attribute the signal to changing vehicle timing, a future study needs an arm that samples only the original member of the same families at the same frequency.
