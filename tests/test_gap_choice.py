import unittest
from rl_courses.gap_choice import SEEDS, neighbors
from rl_courses.gap_choice_report import report


class GapChoiceTests(unittest.TestCase):
    def test_identity_order_and_no_fictitious_oracle_gain(self):
        state={"vehicles":{k:{"position":[x,0]} for k,x in [("ego",20),("tail",2),("rear",10),("front",22)]}}
        self.assertEqual(neighbors(state),("front","rear","tail"))
        rows=[{"pilot":s,"scene":str(i),"outcomes":["success"]*3,
               "eligible":False,"decisions":1} for s in SEEDS for i in range(6)]
        result=report(rows)
        self.assertEqual(result["oracle_minus_best_fixed_pp"],0)
        self.assertEqual(result["oof"]["learned"],30)
        self.assertFalse(result["train_actor"])
        with self.assertRaises(ValueError):
            report(rows+[rows[0]])
