"""Train matched dose-distillation arms; evaluate them and archived references on fresh traffic."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from stable_baselines3 import SAC

from .actor_export import export_actor
from .distillation import train_offline
from .distillation_report import _hard_indicators
from .dose_probe import ARMS, SEEDS
from .evaluation import summarize
from .paired_study import checked_file
from .records import manifest, read_json, run_with_status, write_json
from .scenarios import Scene
from .screening_ablation import _eval_job
from .warm_start import _completed_attempt, _new_attempt, file_hash


def matched_checkpoint(root, protocol, probe, meta, arm, seed):
    targets = root / "targets" / arm
    digest = probe["targets_sha256"][arm]
    checked_file(targets / "targets.npz", digest)
    parent = root / arm / f"seed-{seed}" / "train"
    output = _completed_attempt(parent)
    identity = {"arm": arm, "seed": seed, "protocol_sha256": probe["protocol_sha256"], "targets_sha256": digest}
    if output is None:
        output = _new_attempt(parent)
        write_json(output / "manifest.json", {**meta, **identity})
        def fit():
            catalog = {k: [Scene(**r) for r in rows] for k, rows in protocol["catalog"].items()}
            prior = protocol["prior"]
            data = checked_file(Path(prior["collection"]) / "trajectories.npz", prior["dataset_sha256"])
            cfg = {**protocol["training"], "method": arm}
            train_offline(cfg, catalog, seed, output, data, protocol["steps_per_scene"], targets, validate=False)
            export_actor(SAC.load(output / "final.zip", device="cpu"), output)
            write_json(output / "checkpoint.json", {"sha256": file_hash(output / "final.zip")})
        run_with_status(output, fit)
    previous = read_json(output / "manifest.json")
    trained = read_json(output / "training_summary.json")
    if (any(previous[k] != v for k, v in identity.items()) or trained["steps"] != 0
            or trained["optimizer_updates"] != protocol["training"]["distillation"]["updates"]
            or trained["correction_dataset_rows"] != probe["eligible_rows"]
            or read_json(output / "deployment.json")["actor_parameters"] != 5058):
        raise ValueError("Incompatible offline training artifact.")
    return output / "final.zip", read_json(output / "checkpoint.json")["sha256"]


def archived_checkpoint(reference, protocol, arm, seed):
    name = {"bc": "bc", "clip-full": "true"}[arm]
    path = reference / name / f"seed-{seed}" / "train"
    m = read_json(path / "manifest.json")
    ck = read_json(path / "checkpoint.json")
    cfg = m["config"]
    if (read_json(path / "status.json")["state"] != "completed" or cfg["smoke"]
            or cfg["method"] != name or m["seed"] != seed or ck["checkpoint"] != "final.zip"
            or cfg["dataset_sha256"] != protocol["prior"]["dataset_sha256"]
            or cfg["training"]["distillation"] != protocol["training"]["distillation"]
            or cfg["training"]["sac"] != protocol["training"]["sac"]
            or cfg["training"]["environment"] != protocol["training"]["environment"]
            or read_json(path / "deployment.json")["actor_parameters"] != 5058):
        raise ValueError("Archived reference is incompatible.")
    return path / ck["checkpoint"], ck["sha256"]


def build_report(rows, probe, contrasts=None):
    rng = np.random.default_rng(104731)
    n = len(next(iter(rows.values()))[SEEDS[0]])
    seeds = rng.integers(len(SEEDS), size=(10000, len(SEEDS), 1))
    scenes = rng.integers(n, size=(10000, 1, n))
    indicators = {a: _hard_indicators(v, SEEDS) for a, v in rows.items()}
    comparisons = {}
    if contrasts is None:
        contrasts = [("minimum", r) for r in ("half", "full", "permuted", "zero", "bc", "clip-full")]
        contrasts.extend([("half", "full"), ("clip-full", "bc")])
    for left, right in contrasts:
        metrics = {}
        for name in ("success_rate", "pre_merge_timeout_rate", "timeout_rate", "missed_merge_rate", "collision_rate"):
            d = indicators[left][name].astype(int) - indicators[right][name].astype(int)
            metrics[name] = {"difference_pp": 100 * float(d.mean()), "wins": int((d > 0).sum()),
                             "losses": int((d < 0).sum()), "per_seed_net": d.sum(axis=1).tolist(),
                             "interval_pp": (100 * np.quantile(d[seeds, scenes].mean(axis=(1, 2)), [.025,.975])).tolist()}
        comparisons[f"{left}-vs-{right}"] = metrics
    summary = {}
    for arm, group in rows.items():
        episodes = [e for seed in SEEDS for e in group[seed]]
        summary[arm] = {**summarize(episodes), "outcomes": dict(Counter(e["outcome"] for e in episodes)),
                        "evaluation_decisions": sum(e["decisions"] for e in episodes)}
    return {"protocol_sha256": probe["protocol_sha256"], "student_seeds": SEEDS, "held_out_scenes": n,
            "training_probe": probe, "arms": summary, "paired": comparisons,
            "interval": "Exploratory crossed paired bootstrap, training seed and scene, 10000 draws, seed 104731."}


def run(root, reference, workers):
    probe = read_json(root / "probe_summary.json")
    if read_json(root / "status.json")["state"] != "completed" or not probe["gate"]:
        raise ValueError("Training requires a completed, cross-scene positive dose probe.")
    protocol = read_json(checked_file(root / "protocol.json", probe["protocol_sha256"]))["config"]
    checked_file(root / "anchors.json", probe["anchors_sha256"])
    cfg = {"suite": str(root.resolve()), "reference": str(reference.resolve()), "workers": workers}
    device = protocol["training"]["sac"]["device"]
    train_meta = manifest(cfg, list(SEEDS), device, False)
    eval_meta = {**manifest(cfg, list(SEEDS), "cpu", False), "protocol_sha256": probe["protocol_sha256"]}
    eval_design = {"training_config": protocol["training"], "evaluation_catalog": protocol["stress"]}
    rows = defaultdict(dict)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = []
        for arm in ("bc", "clip-full", *ARMS):
            for seed in SEEDS:
                if arm in ARMS:
                    ck, digest = matched_checkpoint(root, protocol, probe, train_meta, arm, seed)
                else:
                    ck, digest = archived_checkpoint(reference, protocol, arm, seed)
                tasks.append(pool.submit(_eval_job, root, eval_design, eval_meta, arm, seed, ck, digest))
        for task in as_completed(tasks):
            arm, seed, episodes = task.result()
            rows[arm][seed] = episodes
    results = build_report(rows, probe)
    write_json(root / "report_manifest.json", eval_meta)
    write_json(root / "report.json", results)
    print({a: r["outcomes"] for a, r in results["arms"].items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True, help="Formal label-control experiments directory")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    run(args.suite, args.reference, args.workers)
