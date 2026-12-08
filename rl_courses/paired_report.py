"""Matched uncertainty across training seeds and traffic families."""
import argparse
from pathlib import Path

import numpy as np

from .records import manifest, new_output, read_json, run_with_status, write_json
from .warm_start import file_hash


def outcomes(directory):
    if read_json(directory / "status.json")["state"] != "completed":
        raise ValueError("Incomplete evaluation.")
    meta = read_json(directory / "manifest.json")
    rows = read_json(directory / "episodes.json")
    metrics = {}
    for row in rows:
        name = row["scene_id"]
        if name.endswith(("-early", "-late")):
            continue
        prefix = "stress" if name.startswith("holdout-") else "parent"
        for key, flag in (("success", row["outcome"] == "success"), ("missed", row["outcome"] == "missed_merge"),
                          ("collision", row["outcome"] == "collision"), ("timeout", row["outcome"] == "timeout"),
                          ("pre_merge_timeout", row["outcome"] == "timeout" and not row["merged"])):
            metrics.setdefault(f"{prefix}_{key}", {})[(name, row["scene_seed"])] = int(flag)
    for row in read_json(directory / "pairs.json"):
        for key in (["both_success", "reversal_both_success"] if row["reversal"] else ["both_success"]):
            metrics.setdefault(key, {})[row["parent"]] = int(row["both_success"])
    return meta, metrics


def compare(left, right, output):
    seed_sets, groups, methods, identity = [], [], [], None
    sources = {}
    for paths in (left, right):
        by_seed, method = {}, None
        for path in paths:
            meta, metrics = outcomes(path)
            cfg, seed = meta["config"], meta["seed"]
            cohort = (cfg["study"], cfg["probe_sha256"], cfg["smoke"], cfg["control_test"])
            if (seed in by_seed or (method is not None and method != cfg["method"])
                    or (identity is not None and identity != cohort)):
                raise ValueError("Evaluations must share a cohort and each arm must contain distinct seeds.")
            identity, method = cohort, cfg["method"]
            by_seed[seed] = metrics
            sources[str(path.resolve())] = {name: file_hash(path / name)
                                            for name in ("manifest.json", "episodes.json", "pairs.json")}
        groups.append(by_seed)
        methods.append(method)
        seed_sets.append(set(by_seed))
    if not seed_sets[0] or seed_sets[0] != seed_sets[1] or methods[0] == methods[1]:
        raise ValueError("Provide two different arms with the same nonempty seed set.")
    seeds = sorted(seed_sets[0])
    keys = set(groups[0][seeds[0]])
    if any(set(group[s]) != keys for group in groups for s in seeds):
        raise ValueError("Metric cohorts differ.")
    rng = np.random.default_rng(104731)
    differences = {}
    for metric in sorted(keys):
        scenes = sorted(groups[0][seeds[0]][metric])
        if any(set(group[s][metric]) != set(scenes) for group in groups for s in seeds):
            raise ValueError("Scenario IDs differ.")
        arrays = [np.array([[group[s][metric][i] for i in scenes] for s in seeds]) for group in groups]
        delta = arrays[0] - arrays[1]
        a = rng.integers(len(seeds), size=(10000, len(seeds), 1))
        b = rng.integers(len(scenes), size=(10000, 1, len(scenes)))
        interval = (100 * np.quantile(delta[a, b].mean(axis=(1, 2)), [.025, .975])).tolist()
        differences[metric] = {"parents": len(scenes), "rates": [float(x.mean()) for x in arrays],
                               "difference_pp": 100 * float(delta.mean()), "paired_95_interval_pp": interval}
    write_json(output / "manifest.json", manifest({"methods": methods, "sources": sources, "cohort": identity,
               "bootstrap_seed": 104731, "bootstrap_repetitions": 10000}, seeds, "cpu", False))
    write_json(output / "report.json", {"left_minus_right": methods, "training_seeds": seeds, "metrics": differences})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left", type=Path, nargs="+", required=True)
    parser.add_argument("--right", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = new_output(args.output)
    run_with_status(output, lambda: compare(args.left, args.right, output))


if __name__ == "__main__":
    main()
