"""Define matched route variants by shifting a natural mainline gap."""
from dataclasses import asdict, replace

import numpy as np

from .environment import MERGE_START_X
from .scenarios import Scene, mainline_departures, write_routes

TIMINGS = {"early": -1.25, "original": 0.0, "late": 1.25}
DEPARTURE_SEARCH_S = 7.0
MIN_DEPARTURE_GAP_S = 1.8
MAX_DEPARTURE_GAP_S = 5.5
PRE_GAP_SLACK_S = 0.05
PHYSICS = {"minimum_center_span_s": 1.0, "minimum_width_s": 1.0,
           "maximum_width_spread_s": 1.0, "scout_steps": 96}


def horizon(config):
    return config.max_decisions * config.steps_per_action * config.sim_step


def choose_pair(scene, config):
    traffic = mainline_departures(scene, config.warmup_seconds, horizon(config))
    # Align plausible free-flow mainline arrivals with an ordinary ramp approach.
    target_departure = config.warmup_seconds + 12.0 - MERGE_START_X / 24.5
    slack = TIMINGS["late"] + PRE_GAP_SLACK_S
    candidates = []
    for before, lead, follow, after in zip(traffic, traffic[1:], traffic[2:], traffic[3:]):
        t0, t1 = lead[0], follow[0]
        center_offset = abs((t0+t1)/2-target_departure)
        if (center_offset <= DEPARTURE_SEARCH_S and t0-before[0] >= slack and after[0]-t1 >= slack
                and MIN_DEPARTURE_GAP_S <= t1-t0 <= MAX_DEPARTURE_GAP_S):
            candidates.append((center_offset, lead[1], follow[1]))
    return min(candidates)[1:] if candidates else None


def make_family(scene, config):
    pair = choose_pair(scene, config)
    if pair is None:
        return None
    return {"parent":asdict(scene), "vehicles":list(pair), "shifts":TIMINGS.copy()}


def variants(family):
    scene = Scene(**family["parent"])
    return {level:replace(scene,scene_id=f"{scene.scene_id}-{level}") for level in TIMINGS}


class RouteEdits:
    """Dispatch only the edits frozen for a scene variant."""
    def __init__(self, families):
        self.offsets = {}
        for family in families:
            for level, scene in variants(family).items():
                shift = family["shifts"][level]
                self.offsets[scene.scene_id] = {v:shift for v in family["vehicles"]} if shift else {}

    def __call__(self, scene, path, warmup, duration):
        write_routes(scene,path,warmup,duration,departure_offsets=self.offsets.get(scene.scene_id))


def scout(env, family):
    results = {}
    for level, scene in variants(family).items():
        env.reset(seed=scene.seed, options={"scene":scene})
        connection = env._connection
        vehicles = family["vehicles"]
        reached = dict.fromkeys(vehicles)
        action = np.array([-1,-1],dtype=np.float32)
        for decision in range(1, min(env.config.max_decisions,PHYSICS["scout_steps"])+1):
            _, _, done, truncated, _ = env.step(action)
            present = set(connection.vehicle.getIDList())
            for vehicle in vehicles:
                if (reached[vehicle] is None and vehicle in present
                        and connection.vehicle.getPosition(vehicle)[0]>=MERGE_START_X):
                    reached[vehicle] = connection.simulation.getTime()
            if all(t is not None for t in reached.values()) or done or truncated:
                break
        a,b = reached.values()
        results[level] = {"passage_s":reached, "center_s":None if a is None or b is None else (a+b)/2,
                          "width_s":None if a is None or b is None else b-a, "decisions":decision}
    return results


def calibrated(readings):
    early, original, late = [readings[k] for k in TIMINGS]
    centers = [r["center_s"] for r in (early,original,late)]
    widths = [r["width_s"] for r in (early,original,late)]
    return (all(x is not None for x in centers+widths)
            and centers[0]<centers[1]<centers[2]
            and centers[2]-centers[0]>=PHYSICS["minimum_center_span_s"]
            and min(widths)>=PHYSICS["minimum_width_s"]
            and max(widths)-min(widths)<=PHYSICS["maximum_width_spread_s"])
