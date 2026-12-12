from pathlib import Path

from ..motion_tracking import MotionTrackingTask


class SideflipTask(MotionTrackingTask):
    motion_path = Path(__file__).resolve().parents[2] / 'data/go2_sideflip_left_layout/motion.npz'


class DynamicsSideflipTask(SideflipTask):
    motion_path = Path(__file__).resolve().parents[2] / 'data/go2_sideflip_left_dynamics/motion.npz'


class VirtualHipsSideflipTask(SideflipTask):
    motion_path = Path(__file__).resolve().parents[2] / 'data/go2_sideflip_left_virtual_hips_dynamics/motion.npz'


class CycleSideflipV5Task(SideflipTask):
    """四髋侧翻全周期精修。策略只跟踪运动，存档足底力用于离线复核。"""
    motion_path = Path(__file__).resolve().parents[2] / 'data/go2_sideflip_left_cycle_v5/motion.npz'


SIDEFLIP_VERSIONS = {
    'sideflip': SideflipTask,
    'sideflip_dynamics': DynamicsSideflipTask,
    'sideflip_virtual_hips': VirtualHipsSideflipTask,
    'sideflip_cycle_v5': CycleSideflipV5Task,
}
