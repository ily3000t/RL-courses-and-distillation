# Gap choice at the first observable action fork

Within 150 m of the merge start, track the current gap and the gap behind the
same rear vehicle by vehicle identity. Each longitudinal controller aims at its
gap's projected midpoint with a 2.5 s horizon. Where a bounding vehicle is absent,
the target is 16 m ahead of or behind the rear vehicle. Keep the pilot's merge
requests and SUMO safety settings. Use the untouched pilot prefix until normalized
accelerations differ by more than 0.05. Compare up to 16 decisions from initial
gap identification and let the same frozen pilot finish each branch. Check the
traffic state and observation before the first divergent action.

```powershell
$python = 'E:\Programs\EnvAnaconda3\envs\pytorch\python.exe'
$dose = 'E:\Model Distillation worktree\runs\correction-dose-v1'
& $python -B -m rl_courses.gap_choice --dose $dose --output runs/gap-choice-v2 --workers 3
```

Use a fresh output root for each run. Five folds hold out whole training scenes
across pilot seeds. Compare three shallow candidate outcome trees against the best
constant estimated in each training fold and a fixed rear-gap rule. The study
records successful arrival separately from whether the target gap was actually
occupied at the first merged decision. Minimum thresholds for the ceiling,
out-of-fold gains, exclusive wins, target fidelity and pilot replication are
frozen in the input manifest and code. A small observational classifier provides
a feasibility test for these controls and these features.

At experiment revision `c2842b2`, all 240 pilot outcomes matched the previous
duration archive. The oracle succeeded 146 times, versus 119 for the pilot.
The scene-held-out selector succeeded 114 times. The two options reached their
specified gap in 35 of 104 and 15 of 90 successful episodes respectively.
The training criterion failed. The experiment concluded at the replay stage.
