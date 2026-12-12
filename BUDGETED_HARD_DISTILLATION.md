# Student-driven distillation at equal ordinary-Hard decision costs

Use the five seed-paired PLR 120,000-decision teachers and their corresponding ordinary BC checkpoints from the completed Hard teacher comparison. Train a fresh 64x64 SAC from scratch, train SAC from the BC actor, and start student-driven distillation from the same BC actor. The two warm arms copy the actor's hidden layers and deterministic mean head. Evaluation counts 5,058 deployment parameters in all three arms.

Count 9,216 archived demonstration decisions per warm arm and seed toward the 10,000, 20,000 and 30,000 decision allocations. These arms therefore use 784, 10,784 and 20,784 additional in-environment decisions at the checkpoints. Direct SAC uses the full allocation for RL. Teacher preparation and the actual new decision costs appear separately. SUMO reset warmup and evaluation are outside the learner decision count.

All learners draw unedited training scenes using the same three-density uniform sampler. The student-distillation arm collects stochastic on-policy SAC actor rollouts, queries the frozen teacher on every visited observation, then trains only the actor with forward KL between the pre-tanh Gaussian distributions. Each round collects up to 1,024 decisions and takes four passes over the labeled batch with minibatches of up to 256. The original StudentDistill code uses on-policy sampling in a PPO-style implementation. This experiment adapts the actor supervision to SAC. The SAC arms use the existing reward-based update.

Evaluate fixed checkpoints from the normal ramp origin on the same 96 new ordinary Hard scenes at 2,000 vehicles per hour. The new panel has no seed overlap with the 3,035 historical traffic seeds recovered from local records. The primary contrast is student-driven distillation minus scratch at 30,000 charged decisions. Advance when this gain reaches at least three percentage points with a positive crossed paired 95% lower bound and no observed collision increase. Also record the first measured checkpoint with at least 85% overall success and zero observed collisions. This threshold describes the fixed evaluation grid.

```powershell
$python = 'E:\Programs\EnvAnaconda3\envs\pytorch\python.exe'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:TF_CPP_MIN_LOG_LEVEL = '3'
& $python -B -u -m rl_courses.budgeted_hard_distillation `
    --source runs/timing-hard-distill-v1 --output runs/hard-budgeted-distill-reproduction --workers 15
```

The manifest records the command, Git revision, package versions, cost allocation, seeds and input hashes. A failed experiment can resume in the same revision and environment with `--resume`. Checkpoints, traces and per-episode outputs stay in the local run directory.
Reference implementation and paper: [SB3-Distill](https://github.com/spiglerg/sb3_distill), [Proximal Policy Distillation](https://spigler.net/giacomo/files/spigler_tmlr25.pdf).

## Results at `9494078`

| Total decisions | Direct small SAC | BC to SAC | Student-driven distillation |
| ---: | ---: | ---: | ---: |
| 10,000 | 287/480 (59.79%) | 134/480 (27.92%) | 242/480 (50.42%) |
| 20,000 | 310/480 (64.58%) | 285/480 (59.38%) | 300/480 (62.50%) |
| 30,000 | 342/480 (71.25%) | 328/480 (68.33%) | 324/480 (67.50%) |

| Total decisions | Student distillation minus direct SAC (pp) | Student distillation minus BC to SAC (pp) |
| ---: | ---: | ---: |
| 10,000 | -9.38 [-26.04, +6.25] | +22.50 [+7.92, +39.38] |
| 20,000 | -2.08 [-18.13, +13.54] | +3.13 [-14.58, +22.50] |
| 30,000 | -3.75 [-25.00, +17.71] | -0.83 [-21.04, +13.96] |

At 10,000 charged decisions, the student-driven method outperformed BC-to-SAC by 22.50 percentage points. The two warm arms had each driven 784 additional decisions at that point. That advantage had narrowed to +3.13 points at 20,000 and -0.83 at 30,000. At the primary checkpoint the paired seed-level differences from direct SAC were +31, -38, +1, +3 and -15 successes. The primary advancement criteria did not pass. Every arm observed zero collisions. The 85% success target stayed above every observed point.

The 30,000-decision student-driven checkpoint missed the merge 89 times, compared with 62 for direct SAC and 41 for BC-to-SAC. The direct and student-driven checkpoints had 53 and 48 pre-merge timeouts respectively. The paired intervals are wide across five training seeds. The results cover the configured actor-only student-driven method and the observed 10,000 to 30,000 decision range.

Independent aggregation reproduced all crossed intervals from 4,320 episode records and verified all 45 checkpoint hashes, the shared traffic panel and the decision ledger. Across the five seeds, direct SAC used 150,000 new training decisions. Each warm arm used 103,920 new decisions and was charged 46,080 archived demonstration decisions. The student-driven arm queried the teacher 103,920 times during adaptation and made 1,680 actor-only updates. The five fixed PLR teachers cost 600,000 historical training decisions. Evaluations used 313,666 new decisions. All 42 repository tests passed.

Local evidence is under `runs/hard-budgeted-distill-v1`. Start with `protocol.json` and `report.json`.
