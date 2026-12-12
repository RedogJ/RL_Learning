"""Middle SuperMimic 配置；网络、仿真、训练分别管理。"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from .tasks.standing.reward_cfg import RewardCfg

SIDEFLIP_TASKS = ("sideflip", "sideflip_dynamics", "sideflip_virtual_hips", "sideflip_cycle_v5")
NJU_JUMP_TASKS = ("jump", "jump_dynamics_v3", "jump_takeoff_v4", "jump_cycle_v5")
JUMP_TASKS = (*NJU_JUMP_TASKS, "jump_forward_b", "jump_forward_b_third_joint")
TASK_NAMES = ("standing", "canter", "pace", *SIDEFLIP_TASKS, *JUMP_TASKS)


@dataclass
class EnvCfg:
    num_envs: int = 64
    physics_hz: int = 500
    control_hz: int = 50
    episode_seconds: float = 10.0
    kp: float = 40.0
    kd: float = 1.0
    action_scale: float = 0.25  # rad；目标角 = 参考默认站姿角 + scale * tanh动作
    residual_scale: float = 0.25  # 动作跟踪策略相对下一控制时刻参考角的修正幅度，rad
    clip_pd_target: bool = True  # 缺少此字段的旧检查点沿用原来的目标角裁剪。
    reset_joint_noise: float = 0.02  # rad，逐环境独立采样
    reset_tilt_noise: float = 0.04  # rad，初始 roll/pitch
    history: int = 10
    future: int = 10
    height_threshold: float = 0.20
    tilt_threshold: float = 0.8  # 当前/参考重力投影 z 分量之差
    termination_softness: float = 0.05  # 阈值归一化后 sigmoid 的尺度
    cuda_graph: bool = True

    def pd_target(self, action, default, limits):
        """环境、奖励和 WM 共用的目标角解码。电机力矩在物理步内另行限幅。"""
        if self.clip_pd_target:
            target = default + self.action_scale * action.clamp(-1, 1)
            return target.clamp(limits[:, 0], limits[:, 1])
        return default + self.action_scale * action


@dataclass
class ModelCfg:
    wm_width: int = 2048
    policy_hidden: tuple[int, ...] = (512, 256, 128)
    critic_hidden: tuple[int, ...] = (256, 128)
    latent: int = 32
    root_pos_error: float = 0.01  # WM 损失物理尺度，非奖励 sigma
    root_rot_error: float = 0.02
    joint_pos_error: float = 0.1
    joint_vel_error: float = 3.14


@dataclass
class TrainCfg:
    cycles: int = 1000
    collect_steps: int = 32
    buffer_steps: int = 320
    wm_batch: int = 512  # 每次 WM 更新并行采样的轨迹窗口数。
    wm_window: int = 8  # 每条窗口预测的 transition 数
    wm_updates: int = 10
    wm_lr: float = 2e-4
    wm_warmup: int = 10
    critic_warmup: int = 5
    actor_batch: int = 128
    actor_rounds: int = 1  # 每轮重新采起点、重新想象、更新一次 Actor
    horizon: int = 16
    actor_lr: float = 5e-5
    critic_lr: float = 2e-4
    critic_epochs: int = 5
    critic_minibatches: int = 4
    gamma: float = 0.99
    lam: float = 0.95
    exploration: float = 0.1
    save_interval: int = 50
    seed: int = 42


@dataclass
class Config:
    env: EnvCfg = field(default_factory=EnvCfg)
    model: ModelCfg = field(default_factory=ModelCfg)
    train: TrainCfg = field(default_factory=TrainCfg)
    reward: RewardCfg = field(default_factory=RewardCfg)
    task: str = "standing"
    motion_path: str | None = None

    def apply_training_pd(self):
        # 仅新训练和续训应用当前控制参数。play / evaluate 按存档还原。
        if self.task in ('jump_cycle_v5', 'sideflip_cycle_v5'):
            self.env.residual_scale = 1.0  # rad
            self.env.clip_pd_target = False
            self.env.kp = 60.0
            self.env.kd = 1.0  # 阻尼项仍为 -kd * 实际关节速度

    @classmethod
    def for_task(cls, task):
        cfg = cls(task=task, reward=reward_config(task)())
        if task != 'standing':
            # 每个关节范围约 ±1.57 rad；相对默认角编码时覆盖整个行程。
            cfg.env.action_scale = math.pi
        if task in (*SIDEFLIP_TASKS, *JUMP_TASKS):
            cfg.env.height_threshold = 0.15  # m；机身与当前参考帧的世界高度差。
        cfg.apply_training_pd()
        return cfg


def reward_config(task):
    if task == 'pace':
        from .tasks.pace.reward_cfg import RewardCfg as PaceRewardCfg
        return PaceRewardCfg
    if task in NJU_JUMP_TASKS:
        from .tasks.jump.reward_cfg import RewardCfg as SimpleJumpRewardCfg
        return SimpleJumpRewardCfg
    if task in JUMP_TASKS:
        from .tasks.jump_forward_b.reward_cfg import RewardCfg as JumpRewardCfg
        return JumpRewardCfg
    if task in SIDEFLIP_TASKS:
        from .tasks.sideflip.reward_cfg import RewardCfg as SideflipRewardCfg
        return SideflipRewardCfg
    if task == 'canter':
        from .tasks.canter.reward_cfg import RewardCfg as CanterRewardCfg
        return CanterRewardCfg
    if task == 'standing':
        return RewardCfg
    raise ValueError(f'未知任务 {task}')


def from_dict(value):
    task = value.get('task', 'standing')
    return Config(EnvCfg(**value['env']), ModelCfg(**value['model']),
                  TrainCfg(**value['train']), reward_config(task)(**value['reward']), task,
                  value.get('motion_path'))
