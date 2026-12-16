"""Checks independent of the solver, plus the LLM-facing negotiation path."""

import json
import unittest

import numpy as np

from .bargaining import BargainingSession
from .hospital_2d import HospitalWardEnv, dispatch_action, UNIT_ACTIONS
from .lp import NORMS, HospitalEvaluator, quiet_hours_norm


class QuietHoursLP(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = HospitalEvaluator(seeds=[0, 1], probabilities=[.3, .7])

    def constant(self, action):
        return dict.fromkeys(range(self.model.state_count), action)

    def test_terminal_monitors_match_simulator(self):
        # The first window can violate even when the second is fully quiet.
        for first_id, second_id in [((3, 1), (0, 0)), ((1, 2), (1, 1)), ((0, 2), (3, 0))]:
            first, second = [(self.model.data.profiles[i], UNIT_ACTIONS[j])
                             for i, j in [first_id, second_id]]
            edge = self.model.data.edges.index(((0, (first,)), second))
            for meaning in ("m0", "m1", "m2"):
                env = HospitalWardEnv(meaning, theta=0.)
                env.reset(seed=0)
                while env.t < env.cfg.horizon:
                    if env.t in (0, 70):
                        env.set_window(*(first if env.t == 0 else second))
                    env.step(dispatch_action(env))
                np.testing.assert_allclose(self.model.data.patient_costs[:, edge], env.patient_costs)
                np.testing.assert_allclose(self.model.data.unit_costs[:, edge], env.unit_costs)
                self.assertEqual(self.model.data.roommate_wakeups[edge], env.metrics["roommate_wakeups"])
                self.assertEqual(self.model.data.q[meaning][edge], not env.violated)
                np.testing.assert_allclose(self.model.data.C[:, edge],
                                           [env.metrics["patient_cost"], env.metrics["nurse_cost"]])
                env.close()

    def test_weighted_costs_and_beliefs(self):
        # Independently minimize over each schedule under both cost beliefs.
        data = self.model.data
        patient, nurse = [], []
        norm = ("m2", 1.)
        for i in range(2):
            paths = [e for e, ((d, history), _) in enumerate(data.edges)
                     if d == i and history and data.q["m2"][e] and data.q["no_urgent_miss"][e]]
            edge = min(paths, key=lambda e: 2 * (.6, .4)[i] * data.C[0, e]
                       + 3 * (.1, .9)[i] * data.C[1, e])
            patient.append(data.C[0, edge])
            nurse.append(data.C[1, edge])
        plan = self.model.solve_conjecture(
            norm, patient_belief=(.6, .4), nurse_belief=(.1, .9), omega=(2, 3)
        )
        j1, j2 = np.dot(patient, [.6, .4]), np.dot(nurse, [.1, .9])
        self.assertAlmostEqual(plan["expected_costs"]["patient"], j1)
        self.assertAlmostEqual(plan["expected_costs"]["nurse"], j2)
        self.assertAlmostEqual(plan["objective"], 2 * j1 + 3 * j2)
        pair = self.model.evaluate_pair(norm, plan["x1_hat"], plan["x2_hat"], 200, 200)
        self.assertAlmostEqual(pair["costs"]["patient"], np.dot(patient, [.3, .7]))
        self.assertAlmostEqual(pair["costs"]["nurse"], np.dot(nurse, [.3, .7]))
        default = self.model.solve_conjecture(norm)
        default_pair = self.model.evaluate_pair(norm, default["x1_hat"], default["x2_hat"], 200, 200)
        self.assertAlmostEqual(default["objective"], sum(default_pair["costs"].values()))

    def test_whole_night_not_per_window(self):
        # Independent 50% time-sensitive dispatch in each window.
        mix = self.constant({0: .5, 1: .5})
        pair = self.model.evaluate_pair(("m2", .5), self.constant(1), mix, 200, 200)
        self.assertAlmostEqual(pair["checks"]["norm"]["m2"]["probability"], .25)
        self.assertEqual(pair["status"], "infeasible")

    def test_randomized_response_survives_json(self):
        norm = ("m2", .9)
        fixed = self.constant(1)
        response = self.model.solve_o2(norm, fixed, 200)
        self.assertEqual(response["status"], "optimal")
        policy = json.loads(json.dumps(response["policy"]))
        self.assertTrue(any(len(dist) > 1 for dist in policy.values()))
        pair = self.model.evaluate_pair(norm, fixed, policy, 200, 200)
        self.assertEqual(pair["status"], "feasible")
        self.assertAlmostEqual(pair["checks"]["norm"]["m2"]["probability"], .9)
        self.assertAlmostEqual(pair["costs"]["nurse"], response["minimum_cost"])
        strict = self.model.solve_o2(("m2", 1), fixed, 200)
        self.assertLess(response["minimum_cost"], strict["minimum_cost"])

    def test_infeasible_and_over_cap_are_different(self):
        norm = ("m2", 1.)
        # Under a restricted profile menu no patient may defer a timed need.
        fixed_model = HospitalEvaluator(seeds=[0], profiles=[(1,) * 6])
        result = fixed_model.solve_o1(norm, dict.fromkeys(range(fixed_model.state_count), 1), 200)
        self.assertEqual(result["status"], "infeasible")
        self.assertIsNone(result["minimum_cost"])
        result = self.model.solve_o1(norm, self.constant(0), 10)
        self.assertEqual(result["status"], "cost_cap_exceeded")
        self.assertGreater(result["minimum_cost"], 10)
        self.assertIsNone(result["policy"])

    def test_unconstrained_optimum_matches_enumeration(self):
        # With m0 all paths comply. Minimize independently within each schedule.
        data = self.model.data
        beliefs = np.array([[.1, .9], [.8, .2]])
        optimum = 0.
        for i in range(2):
            paths = [e for e, ((index, history), _) in enumerate(data.edges)
                     if index == i and history and data.q["no_urgent_miss"][e]]
            self.assertEqual(len(paths), 144)
            optimum += min(beliefs[:, i] @ data.C[:, paths])
        plan = self.model.solve_conjecture(("m0", 1), patient_belief=beliefs[0],
                                           nurse_belief=beliefs[1])
        self.assertAlmostEqual(plan["objective"], optimum)

    def test_role_bound_feedback_and_pair_veto(self):
        # O2 costs 25.69 against its conjecture and 25.84 in the returned pair.
        offer = ("m1", .9)
        host = BargainingSession(self.model, alpha1=20, alpha2=25.75)
        patient, nurse = map(host.private_tool, ("patient", "nurse"))
        for check, cap in ((patient, 20), (nurse, 25.75)):
            feedback = check(*offer)
            self.assertTrue(feedback["conditional_accept"])
            self.assertEqual(feedback["cap"], cap)
            self.assertEqual(set(feedback), {"conditional_accept", "status", "reason",
                                             "minimum_cost", "cap", "slack", "probability"})
            json.dumps(feedback, allow_nan=False)
            with self.assertRaises(TypeError):
                check(*offer, role="other")
        final = host.finalize(*offer)
        self.assertFalse(final["accept"])
        self.assertEqual(final["status"], "pair_rejection")
        self.assertGreater(final["pair"]["costs"]["nurse"], 25.75)
        self.assertEqual(host.finalize("m2", 1)["status"], "conditional_rejection")

    def test_asymmetric_views_and_grid(self):
        view = dict(patient_belief=[.95, .05], nurse_belief=[.1, .9])
        host = BargainingSession(self.model, alpha1=200, alpha2=200, patient_view=view)
        norm = ("m2", .9)
        plan = self.model.solve_conjecture(norm, **view)
        own = self.model.solve_o1(norm, plan["x2_hat"], 200)
        self.assertAlmostEqual(host.private_tool("patient")(*norm)["minimum_cost"],
                               own["minimum_cost"])
        base = self.model.solve_conjecture(norm)
        other = self.model.solve_o2(norm, base["x1_hat"], 200)
        self.assertAlmostEqual(host.private_tool("nurse")(*norm)["minimum_cost"],
                               other["minimum_cost"])
        for offer in NORMS:
            result = host.finalize(*offer)
            if result["accept"]:
                pair = self.model.evaluate_pair(offer, result["x1"], result["x2"], 200, 200)
                self.assertEqual(pair["status"], "feasible")
                self.assertEqual(pair, result["pair"])
        self.assertTrue(host.finalize("m1", 1)["accept"])

    def test_individual_costs_sum_to_the_pair_costs(self):
        host = BargainingSession(self.model, alpha1=200, alpha2=200)
        pair = host.finalize("m1", 1.)["pair"]
        agents = pair["agents"]
        self.assertEqual(len(agents["patient_costs"]), 6)
        self.assertEqual(len(agents["unit_costs"]), 3)
        self.assertAlmostEqual(sum(agents["patient_costs"]), pair["costs"]["patient"])
        self.assertAlmostEqual(sum(agents["unit_costs"]), pair["costs"]["nurse"])
        self.assertGreater(sum(agents["patient_wakeups"]), 0)
        self.assertEqual(agents["roommate_wakeups"], 0)
        self.assertFalse(np.any(self.model.data.roommate_wakeups))

    def test_invalid_inputs(self):
        for norm in [("m3", 1), ("m2", True), ("m2", float("nan")), ("m0", 1.1)]:
            with self.assertRaises(ValueError):
                quiet_hours_norm(*norm)
        for values in [(1,), (-.1, 1.1), (.2, .7), (float("nan"), .5), (True, 0)]:
            with self.assertRaises(ValueError):
                self.model.solve_conjecture(("m1", 1), nurse_belief=values)
        for seeds, p in [([], None), ([0, 0], None), ([0, 1], [0., 1.])]:
            with self.assertRaises(ValueError):
                HospitalEvaluator(seeds, p)
        for omega in [(0, 0), (1, -1), (float("inf"), 0)]:
            with self.assertRaises(ValueError):
                self.model.solve_conjecture(("m1", 1), omega=omega)
