import hashlib
import json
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


class CycleJumpV5Task(JumpTask):
    """跟踪 NJU jump_0 全周期精修参考，沿用 Jump 的残差控制与奖励。"""
    motion_path = PROJECT / 'data/nju_jump_0_cycle_v5/motion.npz'


JUMP_VERSIONS = {
    'jump': JumpTask,
    'jump_dynamics_v3': DynamicsJumpV3Task,
    'jump_takeoff_v4': TakeoffJumpV4Task,
    'jump_cycle_v5': CycleJumpV5Task,
}


def check_transfer(cfg, target, motion_id):
    """Only transfer between verified refinements of the same v3 motion."""
    allowed = {('jump_dynamics_v3', 'jump_takeoff_v4'),
               ('jump_dynamics_v3', 'jump_cycle_v5'),
               ('jump_takeoff_v4', 'jump_cycle_v5')}
    if (cfg.task, target) not in allowed:
        raise ValueError(f'任务与检查点不符：{target} / {cfg.task}')
    source = JUMP_VERSIONS[cfg.task].reference_path(cfg)
    motion = source.read_bytes()
    metadata = source.with_name('clip.json').read_bytes()
    if hashlib.sha256(motion + metadata).hexdigest() != motion_id:
        raise ValueError('迁移检查点的参考轨迹或元数据不匹配')
    # v4 和 v5 都从 v3 生成，允许同源迁移。
    parent_hash = (hashlib.sha256(motion).hexdigest() if cfg.task == 'jump_dynamics_v3'
                   else json.loads(metadata).get('parent_motion_sha256'))
    target_meta = JUMP_VERSIONS[target].motion_path.with_name('clip.json')
    if not parent_hash or json.loads(target_meta.read_text()).get('parent_motion_sha256') != parent_hash:
        raise ValueError('跳跃参考的父轨迹指纹不匹配')
