from pathlib import Path

from ..motion_tracking import MotionTrackingTask


class SideflipTask(MotionTrackingTask):
    motion_path = Path(__file__).resolve().parents[2] / 'data/go2_sideflip_left_layout/motion.npz'


class DynamicsSideflipTask(SideflipTask):
    motion_path = Path(__file__).resolve().parents[2] / 'data/go2_sideflip_left_dynamics/motion.npz'


class VirtualHipsSideflipTask(SideflipTask):
    motion_path = Path(__file__).resolve().parents[2] / 'data/go2_sideflip_left_virtual_hips_dynamics/motion.npz'
