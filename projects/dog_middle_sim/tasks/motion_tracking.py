"""在控制时钟上采样循环运动，真实采集、回放和想象共用同一张参考表。"""
import hashlib
import math

import numpy as np
import torch

from ..reference import Motion
from .standing.task import StandingTask


class MotionTrackingTask(StandingTask):
    def __init__(self, cfg, env, fk):
        super().__init__(cfg.env, cfg.reward, fk, env.reference, env.limits, env.context)
        path = self.motion_path
        motion = Motion(path)
        self.motion_id = hashlib.sha256(path.read_bytes() + path.with_name('clip.json').read_bytes()).hexdigest()
        self.phase_count = math.ceil(motion.duration * cfg.env.control_hz)
        count = (self.phase_count + round(cfg.env.episode_seconds * cfg.env.control_hz)
                 + cfg.train.horizon + cfg.env.future + 2)
        states = []
        for tick in range(count):
            qp, qv, _ = motion.sample(tick / cfg.env.control_hz)
            states.append(np.concatenate([qp, qv]))
        self.states = torch.as_tensor(np.stack(states), device=env.device, dtype=torch.float32)
        self.positions, self.rotations = fk(self.states)
        self.lookahead = torch.arange(1, cfg.env.future + 1, device=env.device)
        self.phase_start = torch.zeros_like(env.steps)

    def clock(self, steps):
        return self.phase_start + steps

    def reset(self, env, mask, randomize=True):
        start = (torch.randint(self.phase_count, env.steps.shape, device=env.device)
                 if randomize else torch.zeros_like(env.steps))
        self.phase_start.copy_(torch.where(mask, start, self.phase_start))
        ref = self.states[self.phase_start]
        command = (ref[:, 7:19] - self.default) / self.cfg.action_scale
        env.reset(mask, randomize, reference_state=ref, initial_action=command)

    def future_states(self, state, tick):
        return self.states[tick[..., None] + self.lookahead]

    def reference_at(self, tick):
        return self.states[tick]

    def bodies_at(self, tick):
        return self.positions[tick], self.rotations[tick]

    def command(self, residual, tick):
        target = self.states[tick + 1, 7:19] + self.cfg.residual_scale * residual.clamp(-1, 1)
        if not self.cfg.clip_pd_target:
            # [-1,1] 约束策略残差。下发值是相对默认角的编码，不能再截断。
            return (target - self.default) / self.cfg.action_scale
        target = target.clamp(self.limits[:, 0], self.limits[:, 1])
        return ((target - self.default) / self.cfg.action_scale).clamp(-1, 1)

    def reward(self, previous, state, action, last_action, tick, *, poses=None):
        terms = super().reward(previous, state, action, last_action, tick, poses=poses)
        error = (state[..., 7:19] - self.states[tick + 1, 7:19]).square().mean(-1)
        cfg = self.reward_cfg
        terms['joint_position'] = self.dt * cfg.joint_position_weight * torch.exp(-error / cfg.joint_position_sigma**2)
        return terms
