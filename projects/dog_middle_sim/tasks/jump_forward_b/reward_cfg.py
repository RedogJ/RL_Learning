"""Middle 连续前跳 B 的模仿奖励，初值沿用现有运动跟踪配置。"""
from dataclasses import dataclass


@dataclass
class RewardCfg:
    # 机身在世界坐标中的位置和朝向。
    root_position_weight: float = 0.5
    root_position_sigma: float = 0.3  # m
    root_orientation_weight: float = 0.5
    root_orientation_sigma: float = 0.4  # rad

    # 各身体部位的姿态与速度，以及下一控制时刻的关节角。
    body_position_weight: float = 1.0
    body_position_sigma: float = 0.12  # m
    body_orientation_weight: float = 1.0
    body_orientation_sigma: float = 0.4  # rad
    body_linear_velocity_weight: float = 1.0
    body_linear_velocity_sigma: float = 1.0  # m/s
    body_angular_velocity_weight: float = 1.0
    body_angular_velocity_sigma: float = 3.14  # rad/s
    joint_position_weight: float = 1.0
    joint_position_sigma: float = 0.35  # rad，12 个关节角误差的 RMS

    # 目标角跳变与超出关节软限位的惩罚。
    action_rate_weight: float = 0.1
    joint_limit_weight: float = 2.0
