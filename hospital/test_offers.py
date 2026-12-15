import unittest
from .quiet_hours import make_evaluator


class Offers(unittest.TestCase):
    def test_offer(self):
        check = make_evaluator(range(2))
        for role in ("patient", "nurse"):
            self.assertEqual(check(role, "m2", 1)["gain"], 0)
        p = check("patient", "m1", 1, .25)
        n = check("nurse", "m1", 1, .25)
        self.assertEqual((p["charge"], n["charge"]), (4.5, 13.5))
        for args in [("other","m1",1), ("patient","m1",.8), ("nurse","m1",1,-1)]:
            with self.assertRaises(ValueError):
                check(*args)
