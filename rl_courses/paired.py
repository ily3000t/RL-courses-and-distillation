"""Entry point for paired SUMO probing, training and evaluation."""
import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from stable_baselines3 import SAC

from .environment import EnvConfig, MergeEnv
from .paired_probe import observability, probe_parent
from .paired_study import design
from .records import manifest, new_output, read_json, run_with_status, write_json
from .warm_start import file_hash


def probe(args):
    settings = read_json(args.settings)
    _, frozen, identifier, paths, parents, ordinary = design(settings, args.archive)
    selected = parents[args.split]
    output = new_output(args.output)
    def run():
        meta = manifest({**frozen, "split": args.split, "models": [str(p) for p in paths],
                         "parents": [asdict(p) for p in selected]}, settings["parent_seed"], "cpu", False)
        write_json(output / "manifest.json", meta)
        student, teacher = (SAC.load(p, device="cpu") for p in paths)
        rows = []
        with MergeEnv(output, EnvConfig(**frozen["environment"])) as env:
            for scene in selected:
                rows.append(probe_parent(env, scene, lambda obs: student.predict(obs, deterministic=True)[0],
                                         lambda obs: teacher.predict(obs, deterministic=True)[0], settings))
        cost = sum((Counter(row["cost"]) for row in rows), Counter())
        bundle = {"study": identifier, "split": args.split, "rows": rows, "cost": dict(cost),
                  "ordinary": [asdict(s) for s in ordinary], "environment": frozen["environment"],
                  "probe_git_sha": meta["git_sha"]}
        write_json(output / "probe.json", bundle)
        write_json(output / "digest.json", {"sha256": file_hash(output / "probe.json")})
        summary = {"parents": len(rows), "edited_parents": sum(len(r["sides"]) == 2 for r in rows),
                   "reversals": sum(r["reversal"] for r in rows), "cost": dict(cost)}
        if args.split == "train":
            summary["observability"] = observability(rows)
        write_json(output / "summary.json", summary)
        print(summary, flush=True)
    run_with_status(output, run)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("probe")
    p.add_argument("--settings", type=Path, default=Path("configs/paired.json"))
    p.add_argument("--archive", type=Path, required=True, help="Original worktree runs directory")
    p.add_argument("--split", choices=("train", "test"), required=True)
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(func=probe)
    from .paired_experiment import COURSES, STUDENTS, assess, fit
    training = commands.add_parser("train")
    training.add_argument("--settings", type=Path, default=Path("configs/paired.json"))
    training.add_argument("--archive", type=Path, required=True)
    training.add_argument("--probe", type=Path, help="Training-side probe for curriculum or paired supervision")
    training.add_argument("--method", choices=COURSES + STUDENTS, required=True)
    training.add_argument("--seed", type=int, required=True)
    training.add_argument("--smoke", action="store_true")
    training.add_argument("--output", type=Path, required=True)
    training.set_defaults(func=fit)
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("--run", type=Path, required=True)
    cohort = evaluation.add_mutually_exclusive_group(required=True)
    cohort.add_argument("--probe", type=Path)
    cohort.add_argument("--control-test", action="store_true", help="Separate ordinary holdout for label controls")
    evaluation.add_argument("--output", type=Path, required=True)
    evaluation.set_defaults(func=assess)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
