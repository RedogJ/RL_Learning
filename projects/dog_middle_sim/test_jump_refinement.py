"""Regression tests for the single-jump optimizer (no training or file writes)."""
from pathlib import Path
import unittest

import numpy as np

from .check_dynamics import speed_audit, supporting
from .reference import Motion
from .takeoff_refinement import (JumpFit, audit_jump, increment, sideflip_degrees,
                                 sideflip_seed, violations)


DATA = Path(__file__).parent/'data'


class JumpRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parent = Motion(DATA/'nju_jump_0_hip_clearance_dynamics_v3/motion.npz')
        cls.fit = JumpFit(cls.parent)
        cls.old = Motion(DATA/'nju_jump_0_takeoff_v4/motion.npz')

    def test_positive_gap_never_supports_load(self):
        np.testing.assert_array_equal(supporting([-.00004,0.,.000023]),[True,True,False])

    def test_speed_hidden_by_central_difference(self):
        report = speed_audit(self.old)
        self.assertLess(report['node_ratio'],1)
        self.assertGreater(report['interval_ratio'],1.17)
        self.assertEqual((report['interval_start'],report['joint']),(242,'RR_LOW_joint'))
        self.assertFalse(self.fit.within_speed(self.old.qpos[:-1]))

    def test_periodic_derivatives_include_yaw(self):
        q = self.fit.seed
        rng = np.random.default_rng(124)
        dx = 1e-7*rng.normal(size=(len(q),18))
        v,a,V,A = self.fit.states(q,True)
        v1,a1,_,_ = self.fit.states(increment(q,dx),False)
        np.testing.assert_allclose((v1-v).ravel(), V@dx.ravel(),atol=1e-9)
        np.testing.assert_allclose((a1-a).ravel(), A@dx.ravel(),atol=1e-7)

    def test_reject_old_spike_and_landing(self):
        report = audit_jump(self.old,3.)
        self.assertGreater(report['takeoff']['peak_share'],.60)
        self.assertTrue(report['landing']['failed_frames'])
        self.assertTrue(report['cross_leg']['colliding'])
        self.assertIn('takeoff 冲量集中',violations(report))

    def test_v5_force_history_and_full_cycle(self):
        motion = Motion(DATA/'nju_jump_0_cycle_v5/motion.npz')
        report = audit_jump(motion,3.)
        self.assertEqual(violations(report),[])
        self.assertEqual(report['full_cycle'],{'ok':480})
        self.assertLess(report['takeoff']['peak_share'],.15)
        self.assertLess(report['trace']['loaded_slip_m_s'],.10)

    def test_release_and_landing_do_not_overlap(self):
        fit = self.fit
        fit.schedule(fit.first+4,8)
        self.assertTrue(fit.stance[fit.release-1].any())
        self.assertFalse(fit.stance[fit.release:fit.landing].any())
        self.assertTrue(fit.stance[fit.landing].any())
        with self.assertRaises(ValueError):
            fit.schedule(fit.last)


class SideflipRegression(unittest.TestCase):
    def test_support_uses_mjcf_soles_and_separate_event_times(self):
        source = Motion(DATA/'go2_sideflip_left_virtual_hips_dynamics/motion.npz')
        seed = sideflip_seed(source)
        self.assertLess(np.max(abs(seed.targets[0,:,2])), 1e-6)
        self.assertGreater(np.max(abs(source.targets[0,:,2])), .001)
        fit = JumpFit(seed)
        fit.schedule(fit.first+10, 8, four_foot_support=True)
        self.assertEqual((fit.release,fit.landing),(475,680))
        self.assertTrue(fit.stance[:475].all())
        self.assertFalse(fit.stance[475:680].any())
        self.assertTrue(fit.stance[680:].all())

    def test_full_rotation_and_saved_force_history(self):
        clip = Motion(DATA/'go2_sideflip_left_cycle_v5/motion.npz')
        self.assertAlmostEqual(sideflip_degrees(clip.qpos),360.)
        self.assertAlmostEqual(clip.duration,2.4)
        report = audit_jump(clip,3.)
        self.assertEqual(violations(report),[])
        self.assertEqual(report['full_cycle'],{'ok':1152})
        self.assertLess(report['trace']['loaded_slip_m_s'],.1)


if __name__ == '__main__':
    unittest.main()
