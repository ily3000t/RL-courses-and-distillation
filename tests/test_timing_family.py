import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree

from rl_courses.environment import EnvConfig
from rl_courses.scenarios import Scene, write_routes
from rl_courses.timing_family import TIMINGS, RouteEdits, calibrated, horizon, make_family, variants


class TimingFamilyTest(unittest.TestCase):
    def test_pair_moves_together_and_preserves_other_route_attributes(self):
        config = EnvConfig()
        eligible = (make_family(Scene("test", "hard", seed, 2000), config) for seed in range(20))
        family = next(family for family in eligible if family)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "routes.xml"
            base = Scene(**family["parent"])
            write_routes(base, path, config.warmup_seconds, horizon(config))
            original = path.read_bytes()
            baseline = ElementTree.fromstring(original).findall("vehicle")
            for level, scene in variants(family).items():
                RouteEdits([family])(scene,path,config.warmup_seconds,horizon(config))
                if level == "original":
                    self.assertEqual(path.read_bytes(),original)
                edited = ElementTree.parse(path).getroot().findall("vehicle")
                self.assertEqual(len(baseline),len(edited))
                by_id = {entry.attrib["id"]:dict(entry.attrib) for entry in edited}
                mainline = [entry.attrib["id"] for entry in edited if entry.attrib["route"]=="through"]
                self.assertEqual(mainline,[entry.attrib["id"] for entry in baseline if entry.attrib["route"]=="through"])
                for entry in baseline:
                    expected = dict(entry.attrib)
                    observed = by_id[expected["id"]]
                    delta = float(observed.pop("depart"))-float(expected.pop("depart"))
                    self.assertEqual(observed,expected)
                    self.assertAlmostEqual(delta,TIMINGS[level] if expected["id"] in family["vehicles"] else 0)

    def test_original_only_control_keeps_all_timing_tags_physically_identical(self):
        config = EnvConfig()
        eligible = (make_family(Scene("placebo", "hard", seed, 2000), config) for seed in range(20))
        family = next(family for family in eligible if family)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "routes.xml"
            write_routes(Scene(**family["parent"]), path, config.warmup_seconds, horizon(config))
            original = path.read_bytes()
            control = RouteEdits(())
            for scene in variants(family).values():
                control(scene, path, config.warmup_seconds, horizon(config))
                self.assertEqual(path.read_bytes(), original)

    def test_calibration_requires_order_and_similar_width(self):
        readings = {name:{"center_s":30.0+i, "width_s":2.0} for i,name in enumerate(TIMINGS)}
        self.assertTrue(calibrated(readings))
        readings["late"]["width_s"] = 3.1
        self.assertFalse(calibrated(readings))
        readings["late"]["width_s"] = 2.0
        readings["late"]["center_s"] = None
        self.assertFalse(calibrated(readings))
