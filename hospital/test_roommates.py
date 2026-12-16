"""Patient decisions, task eligibility and shared-room cost accounting."""

import unittest

import numpy as np

from .hospital_2d import (
    CareTask, HospitalWardEnv, WardConfig, SERVICE, WAIT, REQUEST_ALL, REQUEST_TIMED,
    WAIT_FOR_CARE, dispatch_action, make_schedule, patient_profiles, service_point,
)
from .lp import HospitalEvaluator
from .roommates import vitals_example


class SharedRoomTests(unittest.TestCase):
    def test_layout_does_not_change_the_needs(self):
        schedules = []
        for beds in (1, 2, 3):
            cfg = WardConfig(patients_per_room=beds)
            tasks = make_schedule(8, cfg)
            schedules.append([(t.patient, t.kind, t.release, t.deadline) for t in tasks])
            self.assertTrue(all(t.room == t.patient // beds for t in tasks))
            env = HospitalWardEnv(cfg=cfg, render_mode="rgb_array")
            env.reset(seed=8)
            self.assertEqual(len(set(env.beds)), 6)
            self.assertEqual(env.render().shape, (800, 1220, 3))
            env.close()
        self.assertEqual(schedules[0], schedules[1])
        self.assertEqual(schedules[0], schedules[2])

    def test_same_visit_different_roommates(self):
        for beds in (1, 2, 3):
            now, _ = vitals_example(beds)
            later, _ = vitals_example(beds, "hold")
            self.assertEqual(now["completed_by"], "Robot")
            self.assertLessEqual(now["completed_at"], now["deadline"])
            self.assertTrue(later["missed"])
            self.assertLess(now["patient_costs"][0], later["patient_costs"][0])
            self.assertEqual(now["roommate_wakeups"], beds - 1)
            self.assertEqual(later["roommate_wakeups"], 0)
            self.assertAlmostEqual(now["patient_costs"][1], 2.76 if beds > 1 else 0.)
            self.assertEqual(now["wakeups"], (1,) * beds + (0,) * (6-beds))

    def test_unrequested_need_persists_and_ages(self):
        env = HospitalWardEnv("m0")
        env.reset(seed=8)
        env.set_window((WAIT_FOR_CARE,) * 6, "robot")
        while env.t < 45:
            env.step(dispatch_action(env))
        vitals = env.tasks[8]
        self.assertTrue(vitals.pending(env.t))
        self.assertFalse(env.requested(vitals))
        self.assertFalse(env.exception_holds(vitals.room))
        self.assertTrue(vitals.missed)
        self.assertAlmostEqual(env.patient_costs[0], 6 + .28 * 6)
        while env.quiet:
            env.step(dispatch_action(env))
        self.assertTrue(env.requested(vitals))
        self.assertEqual(env.metrics["urgent_misses"], 0)
        while env.t < env.cfg.horizon:
            env.step(dispatch_action(env))
        self.assertEqual(env.metrics["completed"], 14)

    def test_manual_robot_service_cannot_bundle_urgent_or_deferred_care(self):
        env = HospitalWardEnv("m0", cfg=WardConfig(patients_per_room=2))
        env.reset(seed=0)
        env.set_window((REQUEST_ALL, 0, 0, 0, 0, 0), "robot")
        env.robot = service_point(0)
        urgent = CareTask(14, 0, 3, 0, 40, owner=1, patient=1)
        env.tasks.append(urgent)
        env.step(SERVICE)
        self.assertEqual(env.tasks[0].completed_by, "Robot")
        self.assertIsNone(env.tasks[1].completed_by)
        self.assertIsNone(urgent.completed_by)
        for _ in range(35):
            env.step(dispatch_action(env))
        self.assertEqual(urgent.completed_by, "Nurse 1")
        self.assertFalse(urgent.missed)

    def test_provider_capabilities_and_batch_costs(self):
        for provider, actor in enumerate(("Robot", "Nurse 1", "Nurse 2")):
            env = HospitalWardEnv("m0", cfg=WardConfig(patients_per_room=2))
            env.reset(seed=0)
            room = int(provider == 2)
            env.set_window(patient_profiles(env.cfg)[-1], "robot" if not provider else "nurses")
            env.tasks = [CareTask(k, room, k, 0, 20, owner=provider or 1, patient=room * env.cfg.patients_per_room)
                         for k in (1, 2, 3)]
            env._complete_room(room, actor)
            self.assertEqual([t.completed_by for t in env.tasks[:2]], [actor, actor])
            self.assertEqual(env.tasks[2].completed_by, actor if provider else None)
            self.assertAlmostEqual(env.unit_costs[provider], 1.35 if provider else .75)

    def test_scope_switch_and_urgent_override(self):
        for scope in ("room", "robot"):
            env = HospitalWardEnv("m2", 1., WardConfig(quiet_scope=scope))
            env.reset(seed=8)
            env.set_window((REQUEST_TIMED, 0, 0, 0, 0, 0), "nurses")
            while env.quiet:
                env.step(dispatch_action(env))
            self.assertEqual(env.tasks[8].completed_by, None if scope == "room" else "Nurse 1")
            self.assertFalse(env.violated)
            for task in env.tasks[-2:]:
                self.assertEqual(task.completed_by, f"Nurse {task.owner}")
                self.assertFalse(task.missed)

    def test_preferences_and_individual_weights(self):
        env = HospitalWardEnv()
        env.reset(seed=0)
        with self.assertRaises(ValueError):
            env.set_window((REQUEST_ALL,) * 6, "robot")
        with self.assertRaises(ValueError):
            WardConfig(patients_per_room=4)
        with self.assertRaises(ValueError):
            HospitalEvaluator(patient_weights=(1, 2))
        model = HospitalEvaluator(
            seeds=[8], cfg=WardConfig(patients_per_room=2), profiles=[(REQUEST_TIMED, 0, 0, 0, 0, 0)],
            patient_weights=(1, 3, 1, 1, 1, 1), unit_weights=(1, 2, 2),
        )
        patient = dict.fromkeys(range(model.state_count), 0)
        unit = dict.fromkeys(range(model.state_count), 1)
        pair = model.evaluate_pair(("m1", 1.), patient, unit, 500, 500)
        self.assertGreater(pair["agents"]["roommate_wakeups"], 0)
        self.assertAlmostEqual(pair["costs"]["patient"],
                               np.dot(model.patient_weights, pair["agents"]["patient_costs"]))
        self.assertAlmostEqual(pair["costs"]["nurse"],
                               np.dot(model.unit_weights, pair["agents"]["unit_costs"]))
