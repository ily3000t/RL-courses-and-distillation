"""Reproducible traffic inputs for the merge network."""

from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


DEMAND = {"easy": 450, "medium": 1100, "hard": 2000}


@dataclass(frozen=True)
class Scene:
    scene_id: str
    difficulty: str
    seed: int
    demand_vph: int

    def __post_init__(self):
        if self.difficulty not in DEMAND or self.demand_vph <= 0:
            raise ValueError(f"Invalid scene: {self}")
        if not 0 <= self.seed < 2**31:
            raise ValueError("Scene seed must fit SUMO's nonnegative signed integer range.")


def mainline_departures(scene: Scene, warmup: float, horizon: float):
    rng = np.random.default_rng(scene.seed)
    departures = []
    time = float(rng.exponential(3600 / scene.demand_vph))
    while time < warmup + horizon + 5:
        speed = float(rng.uniform(20, 29))
        departures.append((time, f"traffic-{len(departures)+1}", speed))
        time += float(rng.exponential(3600 / scene.demand_vph))
    return departures


def write_routes(scene: Scene, path: Path, warmup: float, horizon: float, *, departure_offsets=None) -> None:
    root = ET.Element("routes")
    ET.SubElement(root, "vType", id="traffic", length="5", sigma="0.5", maxSpeed="31",
                  speedFactor="1")
    ET.SubElement(root, "vType", id="agent", length="5", sigma="0", maxSpeed="31",
                  accel="3", decel="5")
    ET.SubElement(root, "route", id="through", edges="main merge out")
    ET.SubElement(root, "route", id="onramp", edges="ramp merge out")

    traffic = mainline_departures(scene, warmup, horizon)
    offsets = departure_offsets or {}
    if any(not np.isfinite(value) for value in offsets.values()):
        raise ValueError("Departure offsets must be finite.")
    if offsets.keys() - {vehicle for _, vehicle, _ in traffic}:
        raise ValueError("A departure edit names an unknown mainline vehicle.")
    edited = [(time + offsets.get(vehicle, 0.0), vehicle, speed) for time, vehicle, speed in traffic]
    if offsets:
        times = [round(time, 3) for time, _, _ in edited]
        if times[0] < 0 or any(left > right for left, right in zip(times, times[1:])):
            raise ValueError("A departure edit must preserve the mainline order and nonnegative times.")
    departures = [(warmup, "ego", "agent", "onramp", 19.0)]
    departures.extend((time, vehicle, "traffic", "through", speed) for time, vehicle, speed in edited)
    for depart, vehicle, kind, route, speed in sorted(departures):
        ET.SubElement(root, "vehicle", id=vehicle, type=kind, route=route,
                      depart=f"{depart:.3f}", departSpeed=f"{speed:.2f}")
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
