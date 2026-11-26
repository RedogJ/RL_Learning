from pathlib import Path

from ..motion_tracking import MotionTrackingTask


class PaceTask(MotionTrackingTask):
    motion_path = Path(__file__).resolve().parents[2] / 'data/nju_pace_0_grounded/motion.npz'
