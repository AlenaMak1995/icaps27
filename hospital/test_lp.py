"""Checks independent of the solver, plus the LLM-facing negotiation path."""

import json
import unittest

import numpy as np

from .bargaining import BargainingSession
from .hospital_2d import HospitalWardEnv, dispatch_action, run_episode
from .lp import HospitalEvaluator, quiet_hours_norm
from .quiet_hours import NORMS


class QuietHoursLP(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = HospitalEvaluator(seeds=[0, 1], probabilities=[.3, .7])

    def constant(self, action):
        return dict.fromkeys(range(self.model.state_count), action)

    def test_terminal_monitors_match_simulator(self):
        # The first window can violate even when the second is fully quiet.
        for first, second in [((1, 1), (0, 0)), ((0, 1), (0, 1)), ((0, 0), (0, 0))]:
            edge = self.model.data.edges.index(((0, (first,)), second))
            for meaning in ("m0", "m1", "m2"):
                env = HospitalWardEnv(meaning, theta=0.)
                env.reset(seed=0)
                while env.t < env.cfg.horizon:
                    action = first if env.t < 70 else second
                    kinds = [k for k in (1, 2) if action[k - 1] or not env.quiet]
                    env.step(dispatch_action(env, kinds=kinds))
                self.assertEqual(self.model.data.q[meaning][edge], not env.violated)
                np.testing.assert_allclose(self.model.data.C[:, edge],
                                           [env.metrics["patient_cost"], env.metrics["nurse_cost"]])
                env.close()

    def test_weighted_costs_and_beliefs(self):
        # m2 at 1 forces all elective dispatch to wait for morning.
        nights = [run_episode("m2", 1., seed)[0] for seed in (0, 1)]
        patient = [n["patient_cost"] for n in nights]
        nurse = [n["nurse_cost"] for n in nights]
        norm = ("m2", 1.)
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
        self.assertAlmostEqual(default["objective"], sum(pair["costs"].values()))

    def test_whole_night_not_per_window(self):
        # Independent 50% time-sensitive dispatch in each window.
        mix = self.constant({0: .5, 1: .5})
        pair = self.model.evaluate_pair(("m2", .5), self.constant(0), mix, 200, 200)
        self.assertAlmostEqual(pair["checks"]["norm"]["m2"]["probability"], .25)
        self.assertEqual(pair["status"], "infeasible")

    def test_randomized_response_survives_json(self):
        norm = ("m2", .9)
        fixed = self.constant(0)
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
        result = self.model.solve_o1(norm, self.constant(1), 200)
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
            self.assertEqual(len(paths), 16)
            optimum += min(beliefs[:, i] @ data.C[:, paths])
        plan = self.model.solve_conjecture(("m0", 1), patient_belief=beliefs[0],
                                           nurse_belief=beliefs[1])
        self.assertAlmostEqual(plan["objective"], optimum)

    def test_role_bound_feedback_and_pair_veto(self):
        host = BargainingSession(self.model, alpha1=30, alpha2=25)
        patient, nurse = map(host.private_tool, ("patient", "nurse"))
        for check, cap in ((patient, 30), (nurse, 25)):
            feedback = check("m0", 1)
            self.assertTrue(feedback["conditional_accept"])
            self.assertEqual(feedback["cap"], cap)
            self.assertEqual(set(feedback), {"conditional_accept", "status", "reason",
                                             "minimum_cost", "cap", "slack", "probability"})
            json.dumps(feedback, allow_nan=False)
            with self.assertRaises(TypeError):
                check("m0", 1, role="other")
        final = host.finalize("m0", 1)
        self.assertFalse(final["accept"])
        self.assertEqual(final["status"], "pair_rejection")
        self.assertGreater(final["pair"]["costs"]["nurse"], 25)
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
