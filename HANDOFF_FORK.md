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
