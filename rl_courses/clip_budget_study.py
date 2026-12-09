"""Fit and evaluate matched first-step and short-clip students on frozen traffic."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import torch

from .clip_budget import ARMS
from .dose_probe import SEEDS
from .dose_study import build_report, matched_checkpoint
from .paired_study import checked_file
from .records import manifest, read_json, write_json
from .screening_ablation import _eval_job


def run(root, workers):
    if read_json(root / "status.json")["state"] != "completed":
        raise ValueError("Complete the supervision freeze before training.")
    probe = read_json(root / "probe_summary.json")
    frozen = read_json(checked_file(root / "protocol.json", probe["protocol_sha256"]))
    protocol = frozen["config"]
    if not 1 <= workers <= len(ARMS) * len(SEEDS):
        raise ValueError("Invalid evaluation worker count.")
    config = {"suite": str(root.resolve()), "workers": workers}
    training = protocol["training"]
    meta = manifest(config, list(SEEDS), training["sac"]["device"], False)
    if meta["versions"] != frozen["versions"]:
        raise ValueError("Use the runtime recorded at freeze time.")
    eval_meta = {**manifest(config, list(SEEDS), "cpu", False), "protocol_sha256": probe["protocol_sha256"]}
    eval_design = {"training_config": training, "evaluation_catalog": protocol["stress"]}
    torch.set_num_threads(1)
    rows = defaultdict(dict)
    training_cost = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = []
        for arm in ARMS:
            checked_file(root / "targets" / arm / "rows.json", probe["rows_sha256"][arm])
            training_cost[arm] = {}
            for seed in SEEDS:
                ck, digest = matched_checkpoint(root, protocol, probe, meta, arm, seed)
                summary = read_json(ck.parent / "training_summary.json")
                draws = training["distillation"]["updates"] * training["correction"]["batch_size"]
                if summary["correction_draws"] != draws:
                    raise ValueError("Actual correction draw budget differs from the frozen design.")
                training_cost[arm][seed] = {k: summary[k] for k in ("steps", "optimizer_updates", "correction_draws")}
                jobs.append(pool.submit(_eval_job, root, eval_design, eval_meta, arm, seed, ck, digest))
                print(f"Ready for evaluation: {arm} seed {seed}", flush=True)
        for job in as_completed(jobs):
            arm, seed, episodes = job.result()
            rows[arm][seed] = episodes
    result = build_report(rows, probe, contrasts=[("clip", "first")])
    result.update(training_cost=training_cost, stress_seed=protocol["stress_seed"],
                  by_seed_success={a: {s: sum(e["outcome"] == "success" for e in rows[a][s]) for s in SEEDS}
                                   for a in ARMS})
    write_json(root / "report_manifest.json", eval_meta)
    write_json(root / "report.json", result)
    print(result["by_seed_success"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    run(args.suite, args.workers)
