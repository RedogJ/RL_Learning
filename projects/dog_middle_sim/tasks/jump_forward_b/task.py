from pathlib import Path

from ..motion_tracking import MotionTrackingTask


class ForwardJumpTask(MotionTrackingTask):
    motion_path = Path(__file__).resolve().parents[2] / 'data/go2_jump_forward_b_smooth_trial/motion.npz'
