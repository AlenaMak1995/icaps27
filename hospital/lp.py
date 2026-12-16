"""Quiet-hours PLTL, expected-cost conjectures and conditional responses."""

from itertools import product
from math import isfinite
from numbers import Integral, Real

import numpy as np

from evaluator import OccupancyEvaluator
from .hospital_2d import MEANINGS, WardConfig
from .lp_model import ROLES, WardLPData


NORMS = tuple(product(("m2", "m1", "m0"), (1., .9, .75)))


def quiet_hours_norm(meaning, theta):
    """P[G((quiet and not meaning) -> not enter_room)] >= theta."""
    if not isinstance(meaning, str) or meaning not in MEANINGS:
        raise ValueError("Use m0, m1 or m2")
    if isinstance(theta, bool) or not isinstance(theta, Real) or not 0 <= theta <= 1:
        raise ValueError("theta must be a probability")
    return meaning, float(theta)


def _distribution(values, size):
    values = tuple(values)
    if (len(values) != size or any(isinstance(p, bool) or not isinstance(p, Real)
                                   or not 0 <= p <= 1 for p in values)
            or abs(sum(values) - 1) > 1e-9):
        raise ValueError("Supply one probability per schedule, summing to one")
    return np.asarray(values, dtype=float) / sum(values)


def _weights(values, size):
    values = tuple(values)
    if (len(values) != size or any(isinstance(w, bool) or not isinstance(w, Real)
                                   or not isfinite(w) or w < 0 for w in values)
            or not any(values)):
        raise ValueError(f"Use {size} nonnegative finite weights with positive sum")
    return np.asarray(values, dtype=float)


class HospitalEvaluator(OccupancyEvaluator):
    """Operator 1 represents patients and operator 2 represents nursing staff."""

    def __init__(self, seeds=range(8), probabilities=None, *, cfg=None, profiles=None,
                 patient_weights=(1.,) * 6, unit_weights=(1.,) * 3):
        seeds = tuple(seeds)
        if (not seeds or any(isinstance(s, bool) or not isinstance(s, Integral)
                             or s < 0 for s in seeds) or len(set(seeds)) != len(seeds)):
            raise ValueError("Supply distinct nonnegative schedule seeds")
        p = (np.full(len(seeds), 1 / len(seeds)) if probabilities is None
             else _distribution(probabilities, len(seeds)))
        if np.any(p == 0):
            raise ValueError("Remove zero-probability schedules from the model")
        self.patient_weights = _weights(patient_weights, 6)
        self.unit_weights = _weights(unit_weights, 3)
        data = WardLPData(seeds, p, cfg or WardConfig(), profiles)
        data.C = np.stack([self.patient_weights @ data.patient_costs,
                           self.unit_weights @ data.unit_costs])
        super().__init__(
            data, -np.stack([data.q[m] for m in MEANINGS]), tuple(MEANINGS),
            {"no_urgent_miss": 1.0}, ROLES, tolerance=1e-7,
        )

    def evaluate_pair(self, norm, x1, x2, alpha1, alpha2):
        """Keep individual costs and sleep outcomes in the host's report."""
        result = super().evaluate_pair(norm, x1, x2, alpha1, alpha2)
        flow = self._pair_occupancy(self._policy(0, x1), self._policy(1, x2))
        result["agents"] = {
            "patient_costs": (self.data.patient_costs @ flow).tolist(),
            "unit_costs": (self.data.unit_costs @ flow).tolist(),
            "patient_wakeups": (self.data.wakeups @ flow).tolist(),
            "roommate_wakeups": float(self.data.roommate_wakeups @ flow),
        }
        return result

    def _norm_rhs(self, norm):
        meaning, theta = quiet_hours_norm(*norm)
        return np.array([-theta if m == meaning else 0.0 for m in self.norm_names])

    def solve_conjecture(self, norm, *, patient_belief=None, nurse_belief=None, omega=(1., 1.)):
        """Solve the joint LP from one observer's perspective.

        Both cost expectations default to the public schedule law p. For a
        belief b, occupancy already contains p, so use b/p exactly once.
        Beliefs never change the physical flow or PLTL probability.
        """
        rhs = self._norm_rhs(norm)
        omega = _weights(omega, 2)
        p = self.data.probabilities
        costs = self.data.C.copy()
        for row, belief in zip(costs, (patient_belief, nurse_belief)):
            if belief is not None:
                b = _distribution(belief, len(p))
                row *= (b / p)[self.data.schedule_index]
        result = self._solve_lp(omega @ costs, rhs)
        if result.status == 2:
            return {"status": "infeasible", "reason": "hard_or_norm_constraints"}
        if not result.success:
            raise RuntimeError(f"Conjecture LP failed: {result.message}")
        checks = self._constraint_checks(result.x, rhs)
        residual = self.data.A_flow @ result.x - self.data.b_flow
        if (np.max(np.abs(residual)) > self.tolerance or np.min(result.x) < -self.tolerance
                or not all(row["satisfied"] for group in checks.values() for row in group.values())):
            raise RuntimeError("Conjecture failed its flow or probability check")
        return {
            "status": "optimal",
            "objective": float(result.fun),
            "expected_costs": dict(zip(ROLES, map(float, costs @ result.x))),
            "checks": checks,
            "x1_hat": self._marginal(0, result.x),
            "x2_hat": self._marginal(1, result.x),
        }
