"""Matched first 45 ticks of schedule 8. One patient requests vitals."""

from .hospital_2d import HospitalWardEnv, WardConfig, REQUEST_TIMED, WAIT_FOR_CARE, dispatch_action


def vitals_example(patients_per_room=WardConfig.patients_per_room, unit="robot", *, record=False):
    """Compare the same released needs, preferences and decisions across layouts."""
    cfg = WardConfig(patients_per_room=patients_per_room, quiet_scope="room")
    env = HospitalWardEnv("m1", 1.0, cfg)
    env.reset(seed=8)
    env.set_window((REQUEST_TIMED,) + (WAIT_FOR_CARE,) * 5, unit)
    vitals = next(t for t in env.tasks if t.patient == 0 and t.kind == 2)
    frames = []
    while env.t < 45:
        env.step(dispatch_action(env))
        if record:
            frames.append(env.snapshot())
    result = dict(release=vitals.release, deadline=vitals.deadline, missed=vitals.missed,
                  completed_at=vitals.completed_at, completed_by=vitals.completed_by,
                  patient_costs=tuple(env.patient_costs), wakeups=tuple(env.patient_wakeups),
                  roommate_wakeups=int(env.metrics["roommate_wakeups"]))
    env.close()
    return result, frames


if __name__ == "__main__":
    print("First 45 ticks of seed 8. P1 requests vitals at tick 7, due by tick 39.")
    print("Beds   Assignment   Service tick   P1 cost   P2 cost   P3 cost   Roommate wakeups")
    for beds in (1, 2, 3):
        for unit in ("robot", "nurses", "hold"):
            row, _ = vitals_example(beds, unit)
            tick = row["completed_at"] if row["completed_at"] >= 0 else "pending"
            costs = "   ".join(f"{c:7.2f}" for c in row["patient_costs"][:3])
            print(f"{beds:4}   {unit:10}   {tick:>12}   {costs}   {row['roommate_wakeups']:>16}")
