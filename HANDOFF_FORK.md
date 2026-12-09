# Controlled handoff-stage fork

Five CPU small SAC learners (seeds 42–46) each receive 5,000 decisions from the first unmerged decision on `merge_0`. Ordinary phase checkpoints contain learner weights and optimizers. This study reconstructs the five parents once to obtain the original replay buffer. Each fork starts with identical actor, critics, targets, entropy temperature, optimizer state, counters, replay rows, Python, NumPy, Torch and action-space random streams. Check the numerical values in all five archived PyTorch state files for both the 5k parent and the 10k switched branch. The saved SHA-256 covers the full replay file at the fork.

Each continuation receives 5,000 more student decisions. Stay trains at `merge_0`. Switch trains within 50 m upstream. Both use the same archived eligible physical scenes and the same ten block-specific scene generators as the prior upstream stage. The same block and draw index produce the same scenario for both branches. The number of draws in a block can vary with episode duration. Each reset reconstructs the full source traffic and clock, keeps the original deadline and uses the original safety controller. Both branches start at an episode boundary. The first decision of a continuation does not inherit a stale observation from the parent.

The primary outcome is the paired change in success, switch minus stay, with five student seeds on 96 new pressure scenes (catalog seed 202612093). Every evaluation starts normally. A direction is supported for this probe if its advantage reaches three percentage points, at least three seeds agree and the exploratory crossed seed/scene bootstrap interval excludes zero. Report collisions, timeouts and missed merges alongside success. Evaluate the untouched parent and the archived normal-start failure-sampling 10k checkpoint on the same panels. The latter used uniform warmup through this checkpoint. Ordinary Hard and the previous development panel are secondary.

An additional snapshot in each branch caps its post-fork student plus prefix decisions at 5,000. Weights stop before an unaffordable update. Report actual charged work, new optimizer updates and bank/warmup cost separately. The earlier parent and bank are sunk for this incremental comparison. Evaluation episodes and teacher pretraining are separate costs.

```powershell
$python = 'E:\Programs\EnvAnaconda3\envs\pytorch\python.exe'
& $python -B -m rl_courses.handoff_fork `
    --source 'E:\RL-merge-course-order\runs\order-15k-v2' `
    --output runs/fork-reproduction --workers 5
```

Use a fresh output directory. Large artifacts stay under the ignored runs directory.

## Results at `aaad94b`

All five rebuilt parents and switched 10k learners matched the corresponding archived policy, critics, targets, entropy temperature and optimizer tensors exactly. The two continuations restored the same 5,000-row buffer and random streams for each seed. The run recorded 5,040 normal-start evaluations and 264,339 evaluation decisions across panels and checkpoints.

| Checkpoint or arm | Stress successes / 480 | Stress timeouts / 480 | Hard successes / 120 | Development successes / 240 |
| --- | ---: | ---: | ---: | ---: |
| Common parent, 5k | 205 | 0 | 58 | 105 |
| Stay downstream, +5k student decisions | 194 | 0 | 63 | 99 |
| Switch upstream, +5k student decisions | 159 | 90 | 49 | 87 |
| Archived normal-start learner, 10k | 167 | 287 | 71 | 90 |
| Stay downstream, +5k total decisions | 211 | 0 | 66 | 101 |
| Switch upstream, +5k total decisions | 167 | 70 | 57 | 81 |

All six checkpoints recorded zero stress collisions. For the primary contrast, switch minus stay was -7.29 percentage points (exploratory paired 95% interval -25.00 to +6.04). Seed net successes were +9, -40, -2, +1 and -3. Seed 43 accounted for all 90 timeouts in the switched arm. Without that seed, the remaining four showed +5 successes in 384 pairs (a descriptive sensitivity analysis). The preset decision rule did not identify a supported direction.

At equal incremental cost, switch minus stay was -9.17 points (-20.00 to 0.00), with four negative seeds and one tie. The stay branch fit 1,582–2,919 extra student decisions and the switch branch fit 2,048–3,163. Completing 5,000 extra student decisions required an average of 12,539 combined decisions for stay and 10,186 for switch. Charging the common parent and bank raises those figures to 30,438 and 28,086. The normal-start reference received 10,000 decisions and used uniform warmup through that checkpoint.

Stay minus the untouched parent was -2.29 points (-16.25 to +9.79) in pressure traffic, and five additional successes in 120 ordinary Hard episodes. Prolonging downstream practice did not establish a general improvement under the tested budget.

## Exploratory trajectory replay for seed 43

A second run at `5721020` reproduced all 192 paired pressure episodes for this seed with identical outcomes, rewards and decision counts. The 90 switched timeouts all ended on `ramp_0` at the 80-second deadline. None entered the merge lane. Final speed was at most 0.128 m/s in every timeout. Under the stayed policy, 39 of these same scenarios ended in success and 51 in a missed merge. Zero accepted merge requests in these timeout episodes reflect a failure to reach the lane where requests are actionable. The evaluation shows where the learned behavior failed. It does not identify the SAC update or traffic feature responsible.

```powershell
& $python -B -m rl_courses.handoff_fork_trace --source runs/fork-v1 `
    --seed 43 --output runs/fork-seed43-trace-reproduction
```
