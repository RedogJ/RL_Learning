from pathlib import Path

from ..motion_tracking import MotionTrackingTask

PROJECT = Path(__file__).resolve().parents[2]


class JumpTask(MotionTrackingTask):
    """第一版 middle 跳跃跟踪任务，默认跟踪 NJU jump_0 重定向参考。"""
    motion_path = PROJECT / 'data/nju_jump_0_virtual_hips/motion.npz'

    @classmethod
    def reference_path(cls, cfg):
        return PROJECT / cfg.motion_path if cfg.motion_path else cls.motion_path

    def __init__(self, cfg, env, fk):
        self.motion_path = self.reference_path(cfg)
        super().__init__(cfg, env, fk)


class DynamicsJumpV3Task(JumpTask):
    """跟踪增加摆动髋软参考后的 NJU jump_0 动力学轨迹。"""
    motion_path = PROJECT / 'data/nju_jump_0_hip_clearance_dynamics_v3/motion.npz'


class TakeoffJumpV4Task(JumpTask):
    """跟踪按实际离地时刻修正的 NJU jump_0 起跳轨迹。"""
    motion_path = PROJECT / 'data/nju_jump_0_takeoff_v4/motion.npz'
