"""Baseline offer checks for two negotiators sharing a fixed robot controller.

Use hospital.bargaining.BargainingSession for the PLTL-constrained LP.
"""
from functools import lru_cache
from math import isfinite
from numbers import Real
from itertools import product

from .study import evaluate, change_cost

NORMS = tuple(product(("m2", "m1", "m0"), (1., .9, .75)))
DEFAULT = ("m2", 1.)


def make_evaluator(seeds=range(32), gamma=1.0):
    """The host keeps this callable private and binds each agent to its role."""
    seeds = tuple(seeds)
    if not isfinite(gamma) or gamma < 0:
        raise ValueError("Invalid change cost multiplier")
    if not seeds:
        raise ValueError("Provide at least one night")

    @lru_cache(maxsize=len(NORMS))
    def costs(meaning, theta):
        return evaluate(meaning, theta, seeds)["means"]

    def check(role, meaning, theta, beta_patient=0.5):
        if role not in ("patient", "nurse"):
            raise ValueError("Unknown role")
        for number in (theta, beta_patient):
            if isinstance(number, bool) or not isinstance(number, Real) or not isfinite(number):
                raise ValueError("Expected a finite number")
        if (meaning, theta) not in NORMS or not 0 <= beta_patient <= 1:
            raise ValueError("Invalid offer")
        key = role + "_cost"
        baseline = costs(*DEFAULT)[key]
        cost = costs(meaning, theta)[key]
        share = beta_patient if role == "patient" else 1 - beta_patient
        charge = share * change_cost(meaning, theta, gamma)
        gain = baseline - cost - charge
        return dict(accept=gain >= -1e-9, gain=gain, cost=cost,
                    baseline=baseline, charge=charge)
    return check


if __name__ == "__main__":
    check = make_evaluator()
    for norm in NORMS:
        print(norm, {role: round(check(role, *norm)["gain"], 3)
                     for role in ("patient", "nurse")})
