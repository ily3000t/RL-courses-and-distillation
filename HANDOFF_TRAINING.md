# Handoff training at an early budget

Train fresh two-layer 64-unit SACs with the archived PyTorch CPU configuration and five paired seeds (42–46). Each arm gets 15,000 student decisions and the same 500-decision artificial block boundaries. A full task timeout and an artificial schedule cut retain the historical SAC bootstrap convention. The task deadline still incurs the original timeout penalty. Final policies are deterministic 5,058-parameter actors.

- **Failure sampling** uses the established failure-rate sampler and its original 10,000-decision uniform warmup. Each episode starts normally.
- **Reverse** uses 5,000 student decisions from the first unmerged decision on `merge_0`, 5,000 from within 50 m upstream, then 5,000 from the normal start.
- **Mixed** shuffles the exact same twenty 500-decision intermediate blocks, followed by the same ten normal-start blocks. The random scene stream is fixed per block identity, so the two schedules share each block's sampling distribution. Episode duration can change the number of samples actually drawn.

Each paired seed builds one natural prefix bank using its fixed mature reference-weighted teacher and all 144 training scenes. Intermediate blocks use scenes with both handoffs available. Density groups with eligible starts are sampled uniformly, then scenes uniformly inside the chosen group. Normal-tail blocks draw from the full training catalog. Log actual exposure by scene and position. Reconstruct every selected prefix from a normal SUMO reset and verify lane, clock, traffic and observation. Prefix transitions do not enter SAC's buffer. The teacher's final outcome does not enter the sampler.

Charge each assisted arm the full teacher bank and all prefix decisions, including shared cached banks. In addition to the fixed student-step checkpoints, evaluate the latest pre-update policy within 15,000 bank + prefix + student decisions. At a crossing the policy can lag the most recent interaction by one update. Save charged work and effective student step. Record SUMO warmup time and resets separately. Historical teacher training is a prior cost. The equal-decision measure does not equate wall time, startup physics or teacher training.

All evaluations start normally. Report the 48-scene development curve at 5k, 10k and 15k student decisions. At the final and equal-cost checkpoints also report 24 ordinary Hard scenes and 96 fresh pressure scenes frozen before training (seed 202612092). The primary order comparison is reverse minus mixed on new pressure traffic at 15k student decisions. The cost-efficiency comparison is reverse minus failure on that traffic at the equal-decision checkpoint. All intervals resample student seeds and physical scenes as crossed paired axes. One teacher per seed and this early budget define the scope.

```powershell
$python = 'E:\Programs\EnvAnaconda3\envs\pytorch\python.exe'
& $python -B -m rl_courses.handoff_training `
    --archive 'E:\Model Distillation\RL-courses-and-distillation\runs' `
    --diagnostic 'E:\RL-merge-research-v2\runs\early-merge-v1' `
    --output runs/order-reproduction --workers 6
```

For a fresh output, omit `--reuse-banks`. The optional previous output argument permits reuse only when the frozen designs agree and each completed bank matches its SHA-256 digest.

## Observed outcomes

Training ran at `f49b204` in the original PyTorch environment. A Windows network-converter path error had interrupted the first bank build before training. Four verified banks were reused and the fifth was built on the successful attempt. Each assisted learner was charged the full cost of its bank. All 15 runs completed. The archive has 60 checkpoint entries and 6,480 normal-start evaluation episodes across checkpoints, panels and arms.

| Independent stress comparison | Failure | Mixed | Reverse |
| --- | ---: | ---: | ---: |
| Success at 15,000 student decisions | 212/480 | 174/480 | 127/480 |
| Timeouts at 15,000 student decisions | 214/480 | 153/480 | 175/480 |
| Success within 15,000 total decisions | 212/480 | 153/480 | 225/480 |
| Timeouts within 15,000 total decisions | 214/480 | 66/480 | 0/480 |
| Mean total decisions at 15,000 student decisions | 15,000 | 33,457 | 33,085.8 |

Zero collisions were recorded on each final stress comparison. At 15,000 student decisions, reverse minus mixed was -9.79 percentage points (exploratory paired 95% interval -16.25 to -3.74), with per-seed net successes of -12, -8, -5, -6 and -16. Reverse minus failure was -17.71 points (-35.21 to -0.21). Ordinary Hard successes at that point were 79, 55 and 47 per 120 episodes for failure, mixed and reverse.

At equal total cost, reverse minus mixed was +15.00 points (+1.04 to +30.83). Reverse minus failure was +2.71 points (-9.80 to +14.79). Reverse policies at this budget had received 3,599–4,409 student decisions, still in the downstream stage. On the separate development panel reverse achieved 105, 87 and 65 successes per 240 normal starts at 5k, 10k and 15k student decisions. These checkpoints vary in both SAC update count and curriculum stage.

An exploratory pairing of the reverse arm's equal-cost and final checkpoints on the same stress scenes found that 75 earlier successes became timeouts and 36 became missed merges. Thirteen earlier failures became successes. This describes the shift in driving outcomes. It does not isolate the cause of that change. Both prespecified progression rules failed. At this budget, retain the normal-start control and archive the tested three-stage order.
