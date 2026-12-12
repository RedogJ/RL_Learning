"""Middle 可微 FK。四腿并行，保留各自的髋偏置、转轴方向和关节零点。"""
import numpy as np
import torch
from torch import nn
import mujoco
from .math_utils import rotate, multiply, exp_quat, unit
from .build_model import JOINTS


class Kinematics(nn.Module):
    def __init__(self, model):
        super().__init__()
        # 电机外壳是固定附件。骨架按根、每条腿的上/下段排列。
        self.body_ids = [i for i in range(1, model.nbody) if '_motor_' not in model.body(i).name]
        self.body_names = [model.body(i).name for i in self.body_ids]
        root, upper, lower = self.body_ids[0], self.body_ids[1::2], self.body_ids[2::2]
        joints = np.array([model.joint(name).id for name in JOINTS]).reshape(-1, 3)
        if (len(upper) != len(joints) or len(lower) != len(joints)
                or not np.all(model.body_parentid[upper] == root)
                or not np.array_equal(model.body_parentid[lower], upper)
                or not np.array_equal(model.jnt_bodyid[joints], np.stack((upper, upper, lower), axis=1))
                or not np.all(model.jnt_type[joints] == mujoco.mjtJoint.mjJNT_HINGE)
                or not np.all(joints[:, 0] < joints[:, 1])):
            raise ValueError('Middle FK 要求每条腿按双髋、单膝的次序排列')
        for name, values in [('offset', model.body_pos[[upper, lower]]),
                             ('rotation', model.body_quat[[upper, lower]]),
                             ('axis', model.jnt_axis[joints]),
                             ('anchor', model.jnt_pos[joints].transpose(1, 0, 2)),
                             ('q0', model.qpos0[model.jnt_qposadr[joints]])]:
            self.register_buffer(name, torch.tensor(values, dtype=torch.float32))
        # 只在初始化时检查常量，避免在 GPU 循环中把判断结果读回 CPU。
        self.has_rotation = [bool((q != q.new_tensor([1, 0, 0, 0])).any()) for q in self.rotation]
        self.has_offset = [bool(a.any()) for a in self.anchor]

    def forward(self, state):
        root_p = state[..., None, :3]
        root_q = unit(state[..., None, 3:7])
        angles = state[..., 7:19].unflatten(-1, self.q0.shape) - self.q0
        rotations = exp_quat(angles.unsqueeze(-1) * self.axis).unbind(-2)
        p, q = root_p, root_q
        positions, orientations = [], []
        for level, hinges in enumerate(((0, 1), (2,))):
            p = p + rotate(q, self.offset[level])
            if self.has_rotation[level]:
                q = multiply(q, self.rotation[level])
            for j in hinges:
                next_q = multiply(q, rotations[j])
                if self.has_offset[j]:
                    p = p + rotate(q, self.anchor[j]) - rotate(next_q, self.anchor[j])
                q = next_q
            positions.append(p)
            orientations.append(q)
        def assemble(root, legs):
            return torch.cat((root, torch.stack(legs, -2).flatten(-3, -2)), -2)
        return assemble(root_p, positions), assemble(root_q, orientations)
