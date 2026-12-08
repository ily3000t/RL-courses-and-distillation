"""Run either learning stage and evaluate the released actor on paired and natural traffic."""
from dataclasses import asdict
from pathlib import Path

from stable_baselines3 import SAC

from .catalog import make_stress_holdout
from .correction_targets import (clip_targets, correction_replay_clips, sample_control_clips,
                                 write_correction_targets)
from .distillation import train_offline
from .environment import EnvConfig, MergeEnv, OBSERVATION_FIELDS
from .evaluation import evaluate, summarize
from .paired_study import checked_file, design, read_probe
from .paired_targets import control_clips, winner_targets
from .records import manifest, new_output, read_json, run_with_status, write_json
from .scenarios import Scene, ShiftedScene
from .training import train
from .warm_start import file_hash


COURSES = ("uniform", "merge-failure", "plr", "pair-static", "pair-adaptive")
STUDENTS = ("bc", "true", "shuffle", "offset", "winner-bc", "pair-contrast")


def matched_controls(prior, mode, output):
    data = prior["teacher_data"]
    collection = Path(data["collection"])
    clips, sources = correction_replay_clips(
        [Path(r["directory"]) for r in prior["replays"]], read_json(collection / "manifest.json"),
        data["dataset_sha256"], prior["catalog"]["train"], include_unselected=True)
    if sources != prior["replays"]:
        raise ValueError("Archived replay sources changed.")
    sampled = sample_control_clips(clips, prior["random_controls"]["random-104733"]["seed"])
    revised = control_clips(sampled, mode, 104735)
    directory = new_output(output / "targets")
    run_with_status(directory, lambda: write_correction_targets(directory, clip_targets(revised), OBSERVATION_FIELDS))
    return directory


def fit(args):
    settings = read_json(args.settings)
    prior, frozen, study, _, parents, ordinary = design(settings, args.archive)
    reserved = {**prior["catalog"], "paired": [asdict(p) for group in parents.values() for p in group],
                "natural": [asdict(p) for p in ordinary]}
    controls = make_stress_holdout(reserved, 202612142, settings["ordinary_stress_count"])
    method = args.method
    bundle, digest = {"rows": [], "cost": {}}, None
    if method in COURSES or method in ("winner-bc", "pair-contrast"):
        if args.probe is None:
            raise ValueError("Supply a completed training probe for this method.")
        bundle, digest = read_probe(args.probe, "train")
        if (bundle["study"] != study or
                [r["parent"] for r in bundle["rows"]] != [asdict(p) for p in parents["train"]]):
            raise ValueError("Training probe and requested design differ.")
    if method in ("pair-static", "pair-adaptive", "pair-contrast") and not any(r["reversal"] for r in bundle["rows"]):
        raise ValueError("Zero verified training reversals. This experiment cannot identify the paired effect.")
    config = prior["training_config"]
    if method == "bc":
        config.pop("correction")
    config["method"] = method
    if args.smoke:
        config["sac"].update(device="cpu", buffer_size=512, learning_starts=8, batch_size=8)
        config["budget"].update(block_steps=80, blocks_per_difficulty=1)
        config["merge_curriculum"]["warmup_steps"] = 8
        config["distillation"].update(updates=4, validate_every=4)
    output = new_output(args.output)
    def run():
        meta = manifest({"training": config, "random_clip_draw_seed": 104733,
                         "permutation_seed": 104735, "diagnostic_stress_seed": 202612142, "study": study, "method": method, "probe_sha256": digest,
                         "control_catalog": [asdict(s) for s in controls], "settings": frozen, "smoke": args.smoke, "archived_costs": prior["archived_costs"],
                         "dataset_sha256": prior["teacher_data"]["dataset_sha256"],
                         "archive_protocol_sha256": file_hash(args.archive / "stage2-offline-screening-v1/protocol.json"),
                         "training_probe_cost": bundle["cost"]}, args.seed, config["sac"]["device"], False)
        write_json(output / "manifest.json", meta)
        catalog = {k: [Scene(**s) for s in v] for k, v in prior["catalog"].items()}
        if args.smoke:
            catalog["validation"] = [next(s for s in catalog["validation"] if s.difficulty == d)
                                     for d in ("easy", "medium", "hard")]
        rows = bundle["rows"]
        if method in COURSES:
            edited = [ShiftedScene(**s["scene"]) for r in rows for s in r["sides"]]
            catalog["train"] += [Scene(**r["parent"]) for r in rows] + edited
            pairs = [[side["scene"]["scene_id"] for side in r["sides"]] for r in rows if r["reversal"]]
            write_json(output / "training_catalog.json", [asdict(s) for s in catalog["train"]])
            validation_steps = train(config, catalog, args.seed, output, decision_pairs=pairs)
            checkpoint = "best.zip"
        else:
            dataset = checked_file(Path(prior["teacher_data"]["collection"]) / "trajectories.npz",
                                   prior["teacher_data"]["dataset_sha256"])
            pairs, targets = None, None
            if method in ("winner-bc", "pair-contrast"):
                pairs = winner_targets(rows)
            elif method != "bc":
                targets = matched_controls(prior, method, output)
            train_offline(config, catalog, args.seed, output, dataset, prior["steps_per_scene"], targets,
                          validate=False, pair_targets=pairs)
            validation_steps = 0
            checkpoint = "final.zip"
        from .actor_export import export_actor
        export_actor(SAC.load(output / checkpoint, device="cpu"), output)
        write_json(output / "checkpoint.json", {"checkpoint": checkpoint, "sha256": file_hash(output / checkpoint),
                   "validation_decisions": validation_steps})
    run_with_status(output, run)


def assess(args):
    if read_json(args.run / "status.json")["state"] != "completed":
        raise ValueError("Select a completed training run.")
    trained = read_json(args.run / "manifest.json")
    training = trained["config"]
    smoke = training["smoke"]
    # Integration checks use only training parents and do not consume the scientific holdout.
    if args.control_test:
        probe = {"study": training["study"], "rows": [], "ordinary": training["control_catalog"],
                 "environment": training["training"]["environment"]}
        digest = None
    else:
        probe, digest = read_probe(args.probe, "train" if smoke else "test")
    if probe["study"] != training["study"]:
        raise ValueError("The evaluation belongs to a different paired study.")
    ck = read_json(args.run / "checkpoint.json")
    path = checked_file(args.run / ck["checkpoint"], ck["sha256"])
    output = new_output(args.output)
    def run():
        write_json(output / "manifest.json", manifest({"study": probe["study"], "method": training["method"],
                   "smoke": smoke, "control_test": args.control_test, "probe_sha256": digest, "training_probe_sha256": training["probe_sha256"],
                   "training_manifest_sha256": file_hash(args.run / "manifest.json"),
                   "checkpoint_sha256": ck["sha256"], "environment": probe["environment"]}, trained["seed"], "cpu", False))
        rows = probe["rows"][:3] if smoke else probe["rows"]
        variants = [ShiftedScene(**s["scene"]) for row in rows for s in row["sides"]]
        natural = [Scene(**row["parent"]) for row in rows]
        stress_catalog = probe["ordinary"] if not smoke else (probe["ordinary"][:3] if args.control_test else [])
        natural += [Scene(**s) for s in stress_catalog]
        model = SAC.load(path, device="cpu")
        with MergeEnv(output, EnvConfig(**probe["environment"])) as env:
            _, episodes = evaluate(model, env, natural + variants)
        by_id = {e["scene_id"]: e for e in episodes}
        pairs = [{"parent": r["parent"]["scene_id"], "reversal": r["reversal"],
                  "both_success": all(by_id[s["scene"]["scene_id"]]["outcome"] == "success" for s in r["sides"])}
                 for r in rows if len(r["sides"]) == 2]
        def rate(items):
            return sum(item["both_success"] for item in items) / len(items) if items else None
        hard_originals = [by_id[r["parent"]["scene_id"]] for r in rows]
        stress = [by_id[s["scene_id"]] for s in stress_catalog]
        write_json(output / "episodes.json", episodes)
        write_json(output / "pairs.json", pairs)
        write_json(output / "summary.json", {"parents": len(rows), "edited_pairs": len(pairs),
                   "reversal_pairs": sum(r["reversal"] for r in pairs), "both_success_rate": rate(pairs),
                   "both_success_on_reversals": rate([r for r in pairs if r["reversal"]]),
                   "unmodified_parents": summarize(hard_originals) if hard_originals else None, "ordinary_stress": summarize(stress) if stress else None,
                   "variant_episodes": summarize([by_id[s.scene_id] for s in variants]) if variants else None,
                   "evaluation_decisions": sum(e["decisions"] for e in episodes), "smoke": smoke})
    run_with_status(output, run)
