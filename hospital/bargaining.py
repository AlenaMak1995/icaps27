"""Host and role-bound tools for norm-only quiet-hours bargaining."""

from copy import deepcopy
from functools import lru_cache

from .lp import NORMS, HospitalEvaluator, quiet_hours_norm
from .lp_model import ROLES


class BargainingSession:
    """Expose one private_tool per agent. Keep finalize and the model on the host."""

    def __init__(self, model, *, alpha1, alpha2, patient_view=None, nurse_view=None):
        caps = (model._cap(alpha1), model._cap(alpha2))
        views = (deepcopy(patient_view or {}), deepcopy(nurse_view or {}))

        @lru_cache(maxsize=128)
        def response(i, norm):
            plan = model.solve_conjecture(norm, **views[i])
            if plan["status"] == "infeasible":
                return {"status": "infeasible", "reason": "conjecture_infeasible",
                        "checks": None, "minimum_cost": None, "policy": None}
            if i == 0:
                return model.solve_o1(norm, plan["x2_hat"], caps[i])
            return model.solve_o2(norm, plan["x1_hat"], caps[i])

        self._response = response
        self._caps = caps
        self._model = model

    def private_tool(self, role):
        """Return a JSON-compatible query with no role argument for the LLM."""
        i = ROLES.index(role)

        def query(meaning: str, theta: float) -> dict:
            """Check a quiet-hours norm against my conjecture of the other policy."""
            norm = quiet_hours_norm(meaning, theta)
            result = self._response(i, norm)
            checks = result["checks"]
            cost = result["minimum_cost"]
            return {
                "conditional_accept": result["status"] == "optimal",
                "status": result["status"],
                "reason": result.get("reason"),
                "minimum_cost": cost,
                "cap": self._caps[i],
                "slack": None if cost is None else self._caps[i] - cost,
                "probability": None if checks is None else checks["norm"][meaning]["probability"],
            }
        return query

    def finalize(self, meaning, theta):
        """Host only. Evaluate the exact same policies that passed private checks."""
        norm = quiet_hours_norm(meaning, theta)
        responses = [self._response(i, norm) for i in range(2)]
        if any(r["status"] != "optimal" for r in responses):
            return {"accept": False, "status": "conditional_rejection", "pair": None}
        x1, x2 = (r["policy"] for r in responses)
        pair = self._model.evaluate_pair(norm, x1, x2, *self._caps)
        if pair["status"] != "feasible":
            return {"accept": False, "status": "pair_rejection", "pair": pair}
        return {"accept": True, "status": "feasible", "pair": pair,
                "x1": deepcopy(x1), "x2": deepcopy(x2)}


if __name__ == "__main__":
    # Host-side audit only. Do not include the table in either LLM's prompt.
    import argparse
    from .hospital_2d import WardConfig

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--beds", type=int, choices=(1, 2, 3), default=WardConfig.patients_per_room)
    parser.add_argument("--scope", choices=("room", "robot"), default="room")
    parser.add_argument("--alpha1", type=float, default=100.)
    parser.add_argument("--alpha2", type=float, default=65.)
    args = parser.parse_args()
    cfg = WardConfig(patients_per_room=args.beds, quiet_scope=args.scope)
    session = BargainingSession(HospitalEvaluator(cfg=cfg), alpha1=args.alpha1, alpha2=args.alpha2)
    print(f"Beds per room {args.beds}, scope {args.scope}, caps {args.alpha1:g} and {args.alpha2:g}")
    patient = session.private_tool("patient")
    nurse = session.private_tool("nurse")
    extra = " Roommate" if args.beds > 1 else ""
    print(f"norm  theta   O1      O2      pair J1  pair J2  Pr(G)   Wakes {extra}  decision")
    for offer in NORMS:
        p, n = patient(*offer), nurse(*offer)
        decision = session.finalize(*offer)
        pair = decision["pair"]
        summary = ["-"] * (5 if args.beds > 1 else 4)
        if pair:
            summary = [*pair["costs"].values(), pair["checks"]["norm"][offer[0]]["probability"],
                       sum(pair["agents"]["patient_wakeups"])]
            if args.beds > 1:
                summary.append(pair["agents"]["roommate_wakeups"])
        values = [p["minimum_cost"], n["minimum_cost"], *summary]
        row = " ".join(f"{v:7.3f}" if isinstance(v, float) else "      -" for v in values)
        print(f"{offer[0]}    {offer[1]:.2f} {row}   {decision['status']}")
