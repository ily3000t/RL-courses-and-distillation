"""Frozen paired-arrival design and provenance shared by simulation and learning."""
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .catalog import make_stress_holdout
from .records import read_json
from .scenarios import DEMAND, Scene
from .warm_start import file_hash


def checked_file(path, expected):
    if file_hash(path) != expected:
        raise ValueError(f"Input hash mismatch: {path}")
    return path


def archive_inputs(archive):
    screening = archive / "stage2-offline-screening-v1"
    protocol = screening / "protocol.json"
    prior = read_json(protocol)["config"]
    checked_file(protocol, read_json(screening / "report.json")["manifest"]["protocol_sha256"])
    return prior


def design(settings, archive):
    if (any(type(settings[k]) is not int or settings[k] < 1 for k in
            ("train_parents", "test_parents", "ordinary_stress_count", "horizon"))
            or not 0 < settings["shift_seconds"] <= 10 or not -1 <= settings["brake"] < 0):
        raise ValueError("Invalid pair counts, horizon, shift or brake.")
    prior = archive_inputs(archive)
    replay = next(row for row in prior["replays"]
                  if read_json(Path(row["directory"]) / "manifest.json")["config"]["student"]["seed"]
                  == settings["pilot_seed"])
    replay_manifest = checked_file(Path(replay["directory"]) / "manifest.json", replay["manifest_sha256"])
    pilot = read_json(replay_manifest)["config"]["student"]
    teacher = prior["teacher_data"]["teacher"]
    fingerprints = {"pilot": pilot["checkpoint_sha256"], "teacher": teacher["checkpoint_sha256"]}
    frozen = {"settings": settings, "inputs": fingerprints, "environment": prior["training_config"]["environment"]}
    identifier = sha256(json.dumps(frozen, sort_keys=True).encode()).hexdigest()
    models = [checked_file(Path(row["checkpoint"]), row["checkpoint_sha256"]) for row in (pilot, teacher)]
    # All paired parents are new relative to archived train, validation, test and stress catalogs.
    original = prior["catalog"]
    ordinary = make_stress_holdout(original, settings["ordinary_stress_seed"], settings["ordinary_stress_count"])
    reserved = {s["seed"] for rows in original.values() for s in rows} | {s.seed for s in ordinary}
    rng = np.random.default_rng(settings["parent_seed"])
    parents = {}
    for split in ("train", "test"):
        parents[split] = []
        while len(parents[split]) < settings[f"{split}_parents"]:
            seed = int(rng.integers(2**31))
            if seed not in reserved:
                reserved.add(seed)
                parents[split].append(Scene(f"pair-{split}-{len(parents[split]):04d}", "hard", seed, DEMAND["hard"]))
    return prior, frozen, identifier, models, parents, ordinary


def read_probe(path, split):
    if read_json(path / "status.json")["state"] != "completed":
        raise ValueError(f"Incomplete probe: {path}")
    digest = read_json(path / "digest.json")["sha256"]
    data = read_json(checked_file(path / "probe.json", digest))
    if data["split"] != split:
        raise ValueError(f"Expected a {split} probe.")
    return data, digest
