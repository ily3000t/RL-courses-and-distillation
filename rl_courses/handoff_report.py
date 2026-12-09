"""Paired handoff outcomes with natural denominators and source outcome strata."""
from collections import Counter, defaultdict
from .handoff_probe import DISTANCES, GATE, SEEDS, SOURCES


def paired(rows):
    reached=[r for r in rows if r["reached"]]
    rescue=[r for r in reached if r["normal"]!="success" and r["outcome"]=="success"]
    harm=[r for r in reached if r["normal"]=="success" and r["outcome"]!="success"]
    by_scene=Counter(r["scene"] for r in rescue)
    by_scene.subtract(r["scene"] for r in harm)
    net=len(rescue)-len(harm)
    seed_net={s:sum(r["seed"]==s for r in rescue)-sum(r["seed"]==s for r in harm) for s in SEEDS}
    return {"n":len(rows),"reached":len(reached),"normal_success":sum(r["normal"]=="success" for r in rows),
            "receiver_outcomes":dict(Counter(r["outcome"] for r in reached)),
            "rescues":len(rescue),"losses":len(harm),"rescued_scenes":len({r["scene"] for r in rescue}),
            "net_pp":100*net/len(rows) if rows else None,"per_seed_net":seed_net,
            "net_excluding_best_scene":net-max(by_scene.values(),default=0),
            "collision_change":sum((r["outcome"]=="collision")-(r["normal"]=="collision") for r in reached)}


def validate_panel(rows, seeds, scenes, sources, anchors):
    expected = {(seed, scene["scene_id"], scene["seed"]) for seed in seeds for scene in scenes}
    if len(expected) != len(seeds) * len(scenes) or not expected:
        raise ValueError("Invalid frozen receiver/scene panel.")
    conditions = {(source, anchor) for source in sources for anchor in anchors}
    groups = defaultdict(list)
    for row in rows:
        groups[row["source"], row["distance"]].append((row["seed"], row["scene"], row["scene_seed"]))
    if set(groups) != conditions or any(len(keys) != len(expected) or set(keys) != expected
                                         for keys in groups.values()):
        raise ValueError("Missing, duplicate or unexpected physical receiver/scene pairs.")


def summarize(rows, scenes):
    validate_panel(rows, SEEDS, scenes, SOURCES, DISTANCES)
    grouped=defaultdict(list)
    for row in rows:
        grouped[row["source"],row["distance"]].append(row)
    groups,passed={},[]
    for source in SOURCES:
        groups[source]={}
        for distance in DISTANCES:
            sample=grouped[source,distance]
            full=paired(sample)
            full["by_donor_success"]={k:paired([r for r in sample if (r["donor"]=="success")==success])
                                       for k,success in (("success",True),("failure",False))}
            full["by_open_proxy"]={k:paired([r for r in sample if r["reached"] and r["open_proxy"]==v])
                                    for k,v in (("open",True),("other",False))}
            if source!="self" and (full["net_pp"]>=GATE["minimum_net_pp"] and
                    sum(n>0 for n in full["per_seed_net"].values())>=GATE["minimum_positive_seeds"] and
                    full["rescued_scenes"]>=GATE["minimum_rescued_scenes"] and
                    full["net_excluding_best_scene"]>0 and full["collision_change"]<=0):
                passed.append([source,distance])
            groups[source][distance]=full
    return {"groups":groups,"qualifying_conditions":passed,"train_course":bool(passed)}
