# One-decision teacher correction

At a recorded approach decision, compare the BC pilot's action with one decision using the teacher's longitudinal action. Both branches keep the pilot's merge request. The same pilot drives the remaining episode. Each of five fixed pilots sees the same 48 Hard training scenes. These are development data.

Run in the project's PyTorch environment with the completed dose and duration archives from the earlier worktree. The archives supply the paired closed-loop outcomes. No new SUMO rollout, teacher query, or actor training is needed.

```powershell
$python = 'E:\Programs\EnvAnaconda3\envs\pytorch\python.exe'
$previous = 'E:\Model Distillation worktree\runs'
& $python -B -m rl_courses.correction_observability `
    --dose "$previous\correction-dose-v1" --duration "$previous\correction-duration-v1" `
    --output runs/one-step-observability-reproduction
```

Use a fresh output directory. The manifest records input hashes, the Git revision, invocation, seeds, package versions and historical rollout cost. Five deterministic folds hold out whole scene IDs across all pilots. A depth-two tree with at least 12 training rows per leaf predicts the signed change in success from the 11 deployed observations. Fold-specific constant choices use training labels only. The retrospective best fixed choice and the per-row oracle show two reference values.

| Archived choice or held-out decision rule | Successes / 240 |
| --- | ---: |
| Pilot | 119 |
| One teacher acceleration | 125 |
| Constant chosen separately in each training fold | 119 |
| Scene-held-out tree | 117 |
| Oracle using the two observed outcomes | 131 |

The teacher rescued 12 episodes on five distinct scenes and lost six on three scenes. Over the stronger fixed action, the tree changed successful merges by -2, -3, -1, 0 and -2 on pilots 42 through 46. The 131-case oracle bounds selection between these two actions at these recorded states. This result triggered the prespecified stop before training winner imitation or an auxiliary outcome head. Independent full-drive success for a newly distilled actor remains unmeasured.

The initial experiment at `4e7e308` and the dependency-recorded repeat at `e9fd0b0` produced the same predictions.
