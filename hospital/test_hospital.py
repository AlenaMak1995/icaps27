"""Invariant and integration checks; run python -m unittest -v."""
import unittest
import numpy as np
from gymnasium.utils.env_checker import check_env
from .hospital_2d import *
from .study import acceptable_interval


class WardChecks(unittest.TestCase):
    def test_gymnasium_contract(self):
        check_env(HospitalWardEnv(render_mode="rgb_array"),skip_render_check=True)

    def test_reproducibility_and_shared_requests(self):
        a,b=HospitalWardEnv("m1"),HospitalWardEnv("m2")
        a.reset(seed=7);b.reset(seed=7)
        self.assertEqual([asdict(t) for t in a.tasks],[asdict(t) for t in b.tasks])
        self.assertEqual(run_episode("m1",1.,7)[0],run_episode("m1",1.,7)[0])

    def test_doorway_shield_and_fixed_urgent_exception(self):
        for meaning in MEANINGS:
            env=HospitalWardEnv(meaning)
            env.reset(seed=0)
            env.robot=(3,5)
            env.tasks[0].kind=3
            self.assertTrue(env.exception_holds(0))
            env.step(UP)
            self.assertEqual(env.robot,(3,4))
            self.assertFalse(env.violated)
        env=HospitalWardEnv("m2")
        env.reset(seed=0)
        env.robot=(3,5)
        _,_,_,_,info=env.step(UP)
        self.assertTrue(info["entry_denied"])
        self.assertEqual(env.robot,(3,5))
        self.assertFalse(env.violated)

    def test_whole_night_violation_is_sticky(self):
        env=HospitalWardEnv("m2",theta=0.)
        env.reset(seed=0)
        env.robot=(3,5)
        env.step(UP)
        self.assertTrue(env.violated)
        env.step(DOWN)
        self.assertTrue(env.violated)

    def test_room_bundling(self):
        env=HospitalWardEnv("m1")
        env.reset(seed=0)
        env.robot=service_point(0)
        env.tasks.append(CareTask(14,0,2,0,30))
        env.step(SERVICE)
        self.assertEqual(env.metrics["completed"],2)
        # P2 did not request routine care. Only P1's two tasks were bundled.
        self.assertEqual([t.patient for t in env.pending(0)], [1])

    def test_navigation_no_overlap_or_teleportation(self):
        for meaning in MEANINGS:
            for seed in (1,2,7,18,44,57,98):
                env=HospitalWardEnv(meaning)
                env.reset(seed=seed)
                for _ in range(env.cfg.horizon):
                    before=[env.robot,*env.patients,*env.nurses]
                    env.step(dispatch_action(env))
                    after=[env.robot,*env.patients,*env.nurses]
                    self.assertEqual(len(set(after)),9,(meaning,seed,env.t))
                    for previous,current in zip(before,after):
                        self.assertLessEqual(abs(previous[0]-current[0])+abs(previous[1]-current[1]),1)
                    self.assertIn(env.robot,FLOOR)
                    self.assertTrue(all(p in HUMAN_FLOOR for p in env.patients))
                    self.assertTrue(all(n in FLOOR for n in env.nurses))
                    self.assertTrue(env.observation_space.contains(env._observation()))
                self.assertFalse(env.violated)
                self.assertEqual(env.metrics["urgent_misses"],0)
                self.assertEqual(env.metrics["unserved"],0,(meaning,seed))

    def test_people_really_move_and_requests_persist(self):
        result,records=run_episode("m2",1.,7,record=True)
        self.assertGreater(result["patient_moves"],20)
        self.assertGreater(result["nurse_moves"],20)
        self.assertEqual(result["deadline_misses"],4)
        self.assertEqual(result["completed"],14)
        self.assertEqual(result["quiet_robot_entries"],0)
        self.assertTrue(any(t["kind"]==2 and t["completed_at"]<0 for t in records[130]["tasks"]))
        self.assertTrue(all(tuple(p)==bed_point(r) for r,p in enumerate(records[-1]["patients"])))

    def test_cost_share_vetoes(self):
        self.assertIsNone(acceptable_interval(-1,10,1))
        self.assertIsNone(acceptable_interval(1,1,3))
        self.assertEqual(acceptable_interval(0,0,0),(0.,1.))
        lo,hi=acceptable_interval(3,2,4)
        self.assertAlmostEqual(lo,.5)
        self.assertAlmostEqual(hi,.75)

    def test_rgb_render(self):
        env=HospitalWardEnv(render_mode="rgb_array")
        env.reset(seed=7)
        frame=env.render()
        self.assertEqual(frame.shape,(800,1220,3))
        self.assertEqual(frame.dtype,np.uint8)
        self.assertGreater(frame.std(),15)


if __name__=="__main__":
    unittest.main()