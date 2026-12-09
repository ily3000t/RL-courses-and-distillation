"""Trace rescued merges and new timeouts for two fixed random correction BCs."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import SAC

from .correction_replay import _terminal_outcome
from .environment import EnvConfig, MergeEnv
from .records import manifest, new_output, read_json, run_with_status, write_json
from .scenarios import Scene
from .waiting_diagnostics import _trace_summary
from .warm_start import file_hash

SEEDS = tuple(range(42, 47))
ARMS = ("bc", "random-104733", "random-104734")
ACCEL_DELTA = 0.15
SPEED_DELTA = 1.0


def freeze(archive, dev_protocol):
    study = archive / "stage3-small-policy-compare-v1"
    if file_hash(study / "protocol.json") != read_json(study / "report.json")["protocol_sha256"]:
        raise ValueError("Historical checkpoint provenance changed.")
    original = read_json(study / "protocol.json")["config"]
    dev = read_json(dev_protocol)["config"]
    if (dev["environment"] != original["environment"] or dev["seeds"] != list(SEEDS)
            or {s["seed"] for s in dev["scenes"]} & {s["seed"] for s in original["evaluation_catalog"]}):
        raise ValueError("Development panel overlaps final or has a different environment.")
    sources = [s for s in original["checkpoint_sources"] if s["arm"] in ARMS]
    if (len(sources) != len(SEEDS)*len(ARMS) or {(s["seed"],s["arm"]) for s in sources}
            != {(seed,arm) for seed in SEEDS for arm in ARMS}):
        raise ValueError("Incomplete policy panel.")
    return dict(sources=sources, environment=dev["environment"], scenes=dev["scenes"],
                dev_protocol_sha256=file_hash(dev_protocol), catalog_seed=dev["catalog_seed"],
                archive_protocol_sha256=file_hash(study/"protocol.json"),
                sample="all BC missed merges becoming success or pre-merge timeout; also lost BC successes to pre-merge timeout",
                first_action_delta=ACCEL_DELTA, first_speed_delta_mps=SPEED_DELTA,
                new_online_training=0, new_teacher_queries=0)


def rollout(env, scene, policy, detail=False):
    obs, _ = env.reset(seed=scene.seed, options={"scene":scene})
    actions, observations, ticks = [], [], []
    env.trace_tick = ticks.append if detail else None
    try:
        while True:
            if detail:
                observations.append(obs.copy())
            action = policy.predict(obs, deterministic=True)[0]
            actions.append(action)
            obs, _, end, timeout, info = env.step(action)
            if end or timeout:
                return _terminal_outcome(info), len(actions), observations, ticks
    finally:
        env.trace_tick = None


def compare(case, base, corr, models, arm, dt):
    _, _, observations, ticks = corr
    _, _, _, original_ticks = base
    obs = np.stack(observations)
    base_actions = models["bc"].predict(obs, deterministic=True)[0]
    actions = models[arm].predict(obs, deterministic=True)[0]
    changed = np.flatnonzero(abs(actions[:,0] - base_actions[:,0]) >= ACCEL_DELTA)
    j = int(changed[0]) if len(changed) else None
    first_speed = next((i for i, (a,b) in enumerate(zip(original_ticks,ticks))
                        if abs(a["speed_mps"] - b["speed_mps"]) >= SPEED_DELTA), None)
    first_request = next((i for i, (a,b) in enumerate(zip(original_ticks,ticks))
                          if a["lane"] == b["lane"] == "merge_0" and a["requested"] != b["requested"]), None)
    return {**case, "bc_trace": _trace_summary(original_ticks,dt), "corrected_trace":_trace_summary(ticks,dt),
            "first_same_observation_accel_difference": None if j is None else
            {"decision":j, "observation":obs[j].tolist(), "bc":float(base_actions[j,0]), "corrected":float(actions[j,0])},
            "first_speed_difference_seconds": None if first_speed is None else round(first_speed*dt,3),
            "first_request_difference_both_in_zone_seconds": None if first_request is None else round(first_request*dt,3)}


def trace_seed(job):
    root, seed = job
    cfg = read_json(root / "protocol.json")["config"]
    torch.set_num_threads(1)
    folder = new_output(root / f"seed-{seed}")
    models = {}
    for source in cfg["sources"]:
        if source["seed"] == seed:
            path = Path(source["checkpoint"])
            if file_hash(path) != source["checkpoint_sha256"]:
                raise ValueError(f"Changed checkpoint: {path}")
            models[source["arm"]] = SAC.load(path, device="cpu")
    rows, cases, cost = [], [], Counter()
    with MergeEnv(folder, EnvConfig(**cfg["environment"])) as env:
        for spec in cfg["scenes"]:
            scene = Scene(**spec)
            matches, cached = {}, {}
            for arm in ARMS:
                result = rollout(env, scene, models[arm])
                matches[arm] = result[:2]
                cost.update(evaluation_decisions=result[1], evaluation_resets=1)
            for arm in ARMS[1:]:
                before, after = matches["bc"][0], matches[arm][0]
                row = dict(seed=seed, scene=scene.scene_id, scene_seed=scene.seed, arm=arm, before=before, after=after)
                rows.append(row)
                if (before,after) not in {("missed_merge","success"), ("missed_merge","pre_merge_timeout"),
                                          ("success","pre_merge_timeout")}:
                    continue
                for name in ("bc",arm):
                    if name not in cached:
                        cached[name] = rollout(env, scene, models[name], True)
                        if cached[name][:2] != matches[name]:
                            raise RuntimeError("Enabling trace changed duration or outcome.")
                        cost.update(trace_decisions=cached[name][1], trace_resets=1)
                cases.append(compare(row,cached["bc"],cached[arm],models,arm,env.config.sim_step))
    write_json(folder/"pairs.json",rows)
    write_json(folder/"traces.json",cases)
    write_json(folder/"cost.json",dict(cost))
    print(f"Traced BC seed {seed}",flush=True)
    return rows, cases, cost


def report(cfg, rows, cases):
    expected = {(s,r["scene_id"],r["seed"],a) for s in SEEDS for r in cfg["scenes"] for a in ARMS[1:]}
    def key(r):
        return r["seed"],r["scene"],r["scene_seed"],r["arm"]
    if len(rows) != len(expected) or set(map(key, rows)) != expected:
        raise ValueError("Incomplete development pairs.")
    selected = [r for r in rows if (r["before"],r["after"]) in {
        ("missed_merge","success"),("missed_merge","pre_merge_timeout"),("success","pre_merge_timeout")}]
    if len(cases) != len(selected) or set(map(key,cases)) != set(map(key,selected)):
        raise ValueError("Incomplete case replay.")
    summaries = {}
    for arm in ARMS[1:]:
        group = [r for r in rows if r["arm"] == arm]
        cells = Counter(f'{r["before"]}->{r["after"]}' for r in group)
        details = defaultdict(list)
        for case in cases:
            if case["arm"] == arm:
                details[f'{case["before"]}->{case["after"]}'].append(case)
        stats = {}
        for name, batch in details.items():
            signals = [r["corrected_trace"] for r in batch]
            stats[name] = dict(n=len(batch), scenes=len({r["scene"] for r in batch}), seeds=len({r["seed"] for r in batch}),
                reached_zone=sum(t["entered_merge_lane_seconds"] is not None for t in signals),
                open_without_request=sum(t["open_gap_seconds_without_request"] > 0 for t in signals),
                blocked_request=sum(t["blocked_requests"] > 0 for t in signals),
                long_low_speed=sum(t["longest_low_speed_seconds_near_merge"] >= 1 for t in signals),
                first_speed_difference_median_seconds=median_present(r["first_speed_difference_seconds"] for r in batch),
                entry_speed_median_mps=median_present(t["speed_at_merge_lane_entry_mps"] for t in signals))
        summaries[arm] = dict(transitions=dict(cells), cases=stats)
    return summaries


def median_present(values):
    seen = [v for v in values if v is not None]
    return float(np.median(seen)) if seen else None


def run(args):
    cfg = freeze(args.archive, args.dev_protocol)
    root = new_output(args.output)
    write_json(root/"protocol.json",manifest(cfg,list(SEEDS),"cpu",False))
    def execute():
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            batches = list(executor.map(trace_seed,[(root,s) for s in SEEDS]))
        rows = [r for paired, _, _ in batches for r in paired]
        cases = [r for _, traced, _ in batches for r in traced]
        write_json(root/"report.json",dict(groups=report(cfg,rows,cases),cost=dict(sum((c for _,_,c in batches),Counter())),
                   protocol_sha256=file_hash(root/"protocol.json"), inputs_sha256={s:{f:file_hash(root/f"seed-{s}"/f)
                   for f in ("pairs.json","traces.json")} for s in SEEDS}))
    run_with_status(root,execute)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--dev-protocol",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=5)
    run(p.parse_args())
