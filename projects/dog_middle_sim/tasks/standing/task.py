"""真实仿真与想象共用参考、观测目标、奖励和终止规则。"""
import torch
from ...math_utils import (unit, rotate, inverse_rotate, multiply, conjugate,
                           rotvec, yaw_quat, rotation6d, gravity)


class StandingTask:
    def __init__(self, env_cfg, reward_cfg, kinematics, reference, limits, context):
        self.cfg, self.reward_cfg, self.fk = env_cfg, reward_cfg, kinematics
        self.reference = reference
        self.default = reference[7:19]
        self.limits, self.context = limits, context
        self.dt = 1/env_cfg.control_hz
        self.reference_pose = self.fk(reference.unsqueeze(0))
        self.max_step_reward = self.dt * sum(getattr(reward_cfg,k) for k in vars(reward_cfg)
                                           if k.endswith('_weight') and k not in ('action_rate_weight','joint_limit_weight'))
        for name, value in vars(reward_cfg).items():
            if name.endswith('_sigma') and value <= 0:
                raise ValueError(f'{name} 必须为正')

    def targets(self, action):
        return self.cfg.pd_target(action, self.default, self.limits)

    motion_id = None

    def clock(self, steps):
        return steps

    def reset(self, env, mask, randomize=True):
        env.reset(mask, randomize)

    def command(self, action, tick):
        return action

    def reference_at(self, tick):
        return self.reference

    def bodies_at(self, tick):
        return self.reference_pose

    def future_states(self, state, tick):
        return self.reference.expand(*state.shape[:-1], self.cfg.future, -1)

    def goal(self, state, tick=None):
        refs = self.future_states(state, tick)
        q = unit(state[..., 3:7]).unsqueeze(-2)
        target = torch.cat((refs[..., 7:19],
                            inverse_rotate(q, refs[..., :3] - state[..., None, :3]),
                            rotation6d(multiply(conjugate(q), refs[..., 3:7]))), -1)
        return target.flatten(-2)

    def termination(self, state, soft=False, tick=None):
        ref = self.reference_at(tick)
        height = (state[...,2]-ref[...,2]).abs()/self.cfg.height_threshold
        tilt = (gravity(unit(state[...,3:7]))[...,2]-gravity(ref[...,3:7])[...,2]).abs()/self.cfg.tilt_threshold
        error = torch.maximum(height,tilt)
        return torch.sigmoid((error-1)/self.cfg.termination_softness) if soft else error > 1

    def reward(self, previous, state, action, last_action, tick=None, *, poses=None):
        # 单步合并两帧计算。连续想象时传入整段 FK，邻接转移共用同一帧。
        if poses is None:
            poses = self.fk(torch.stack((previous, state)))
            old_pos, pos = poses[0].unbind(0)
            old_q, q = poses[1].unbind(0)
        else:
            positions, rotations = poses
            old_pos, pos = positions[:-1], positions[1:]
            old_q, q = rotations[:-1], rotations[1:]
        next_tick = tick + 1 if tick is not None else None
        reference = self.reference_at(next_tick)
        refpos, refq = self.bodies_at(next_tick)
        prev_refpos, prev_refq = self.bodies_at(tick)
        rootq = unit(state[...,3:7])
        delta = yaw_quat(multiply(rootq,conjugate(reference[..., 3:7].expand_as(rootq))))
        anchor = torch.cat((state[...,:2],reference[..., 2:3].expand(*state.shape[:-1],1)),-1)
        local_targets = refpos - reference[..., None, :3]
        body_target = anchor.unsqueeze(-2)+rotate(delta.unsqueeze(-2),local_targets)
        orient_target = multiply(delta.unsqueeze(-2).expand_as(q),refq.expand_as(q))
        errors = {
            'root_position': (state[...,:3]-reference[..., :3]).square().sum(-1),
            'root_orientation': rotvec(rootq,reference[..., 3:7].expand_as(rootq)).square().sum(-1),
            'body_position': (pos-body_target).square().sum(-1).mean(-1),
            'body_orientation': rotvec(q,orient_target).square().sum(-1).mean(-1),
            'body_linear_velocity': (((pos-old_pos)-(refpos-prev_refpos))/self.dt).square().sum(-1).mean(-1),
            'body_angular_velocity': ((rotvec(q,old_q)-rotvec(refq,prev_refq))/self.dt).square().sum(-1).mean(-1),
        }
        cfg = self.reward_cfg
        terms = {k:getattr(cfg,k+'_weight')*torch.exp(-v/getattr(cfg,k+'_sigma')**2)
                 for k,v in errors.items()}
        terms['action_rate'] = -cfg.action_rate_weight*(self.targets(action)-self.targets(last_action)).square().sum(-1)
        # 软限位为实际角度范围的 95%，并非动作限幅。
        center = self.limits.mean(-1); half = (self.limits[:,1]-self.limits[:,0])*0.475
        excess = (center-half-state[...,7:19]).clamp_min(0)+(state[...,7:19]-center-half).clamp_min(0)
        terms['joint_limit'] = -cfg.joint_limit_weight*excess.sum(-1)
        return {k:v*self.dt for k,v in terms.items()}
