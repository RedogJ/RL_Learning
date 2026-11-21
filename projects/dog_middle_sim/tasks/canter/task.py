from ...retarget import DEFAULT_OUTPUT
from ..motion_tracking import MotionTrackingTask


class CanterTask(MotionTrackingTask):
    motion_path = DEFAULT_OUTPUT / 'motion.npz'
