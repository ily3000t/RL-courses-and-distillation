from collections import Counter
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from rl_courses.environment import simulator_path
from rl_courses.handoff_training import SaveBudgets
from rl_courses.handoff_training_env import BLOCK, BUDGET, PER_STAGE, block_schedule


class TrainingDesignTest(unittest.TestCase):
    def test_dos_and_unc_simulator_names(self):
        for original, normal in [("//?/E:/work/merge.xml", "E:/work/merge.xml"),
                                 ("//?/UNC/host/share/net.xml", "//host/share/net.xml")]:
            with patch.object(Path, "resolve", return_value=PureWindowsPath(original)):
                self.assertEqual(simulator_path(original).as_posix(), Path(normal).as_posix())

    def test_mixed_and_reverse_have_identical_tickets_and_normal_tail(self):
        for seed in range(42, 47):
            mixed, reverse = (block_schedule(arm,seed) for arm in ("mixed","reverse"))
            self.assertCountEqual(mixed,reverse)
            tail = PER_STAGE//BLOCK
            self.assertEqual(mixed[-tail:],reverse[-tail:])
            self.assertNotEqual(mixed[:-tail],reverse[:-tail])
            counts=Counter(level for level,_ in mixed)
            self.assertEqual(set(counts.values()), {tail})

    def test_prefix_crossing_saves_the_last_policy_before_the_budget(self):
        sim=SimpleNamespace(prefix=20,decisions=BUDGET-100,previous_work=BUDGET-102)
        with TemporaryDirectory() as tmp:
            cb=SaveBudgets(sim,Path(tmp),100)
            cb.model=SimpleNamespace(_n_updates=100,save=lambda path:Path(path).write_bytes(b"test"))
            self.assertTrue(cb._on_step())
            point=cb.points["equal-cost"]
            self.assertEqual(point["student_updates_through_step"],sim.decisions-1)
            self.assertEqual(point["charged_decisions"],BUDGET-2)
