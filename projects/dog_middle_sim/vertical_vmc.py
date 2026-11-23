"""周期质心的竖直 VMC 力规划；输出通过时才允许发布参考轨迹。"""
from dataclasses import dataclass

import mujoco
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, minimize


@dataclass(frozen=True)
class VerticalLimits:
    max_force_bw: float = 3.0
    max_force_rate_bw_s: float = 30.0

    def __post_init__(self):
        if not np.isfinite(self.max_force_bw) or self.max_force_bw <= 1:
            raise ValueError('竖直总支撑力上限必须有限且大于一个体重')
        if not np.isfinite(self.max_force_rate_bw_s) or self.max_force_rate_bw_s <= 0:
            raise ValueError('竖直总支撑力变化率上限必须有限且大于零')


def com_positions(model, poses):
    data = mujoco.MjData(model)
    body = model.body('BODY').id
    result = []
    for pose in poses:
        data.qpos[:] = pose
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        result.append(data.subtree_com[body].copy())
    return np.asarray(result)


def periodic_force_bw(z, dt, gravity):
    """输入含重复终点的一个周期，返回独立节点（含循环接缝）的 Fz/mg。"""
    z = np.asarray(z)[:-1]
    return 1 + (np.roll(z, 1) - 2*z + np.roll(z, -1))/(dt*dt*gravity)


def plan_vertical(model, poses, stance, dt, limits):
    """凸二次规划：固定接触相位，限制 Fz 和 dFz/dt，腾空严格满足弹道。"""
    reference = com_positions(model, poses)[:, 2]
    n = len(reference)-1
    gravity = -float(model.opt.gravity[2])
    support = np.asarray(stance[:-1]).any(axis=1)
    if n < 4 or gravity <= 0 or not support.any():
        raise ValueError('竖直 VMC 需要有效的周期接触和向下重力')
    eye = np.eye(n)
    acceleration = (np.roll(eye, 1, axis=1)-2*eye+np.roll(eye, -1, axis=1))/(dt*dt*gravity)
    difference = eye-np.roll(eye, 1, axis=1)
    # 留出全身数值求解和独立复核的余量；最终仍按用户指定的上限验收。
    force_cap = limits.max_force_bw-.05
    rate_cap = .95*limits.max_force_rate_bw_s
    upper_force = np.where(support, force_cap, 0.)
    target = reference[:-1]
    base_force = 1+acceleration@target
    response = .1*acceleration
    rate_response = difference@response
    rate_base = difference@base_force
    eq = np.vstack([response[~support], eye[:1]])
    eq_rhs = np.r_[-base_force[~support], 0.]
    inequalities = np.vstack([response[support], -response[support], rate_response, -rate_response])
    upper = np.r_[upper_force[support]-base_force[support], base_force[support],
                  rate_cap*dt-rate_base, rate_cap*dt+rate_base]
    feasible = linprog(np.zeros(n), A_ub=inequalities, b_ub=upper,
                       A_eq=eq, b_eq=eq_rhs, bounds=(-2., 2.), method='highs')
    if not feasible.success:
        raise RuntimeError(f'竖直 VMC 力与接触约束不可行：{feasible.message}')
    constraints = [LinearConstraint(eq, eq_rhs, eq_rhs),
                   LinearConstraint(inequalities, -np.inf, upper)]
    def objective(y):
        force = base_force+response@y
        delta = difference@force
        cost = (y@y)*(.1/.03)**2+.03*(force@force)+.1*(delta@delta)
        grad = 2*y*(.1/.03)**2+.06*response.T@force+.2*response.T@difference.T@delta
        return cost/1000, grad/1000
    result = minimize(objective, feasible.x, jac=True, method='SLSQP', constraints=constraints,
                      bounds=Bounds(-2., 2.), options=dict(maxiter=1000, ftol=1e-11))
    if not result.success:
        raise RuntimeError(f'竖直 VMC 规划不可行：{result.message}')
    planned = target+.1*result.x
    z = np.r_[planned, planned[0]]
    force = periodic_force_bw(z, dt, gravity)
    if (np.max(abs(force[~support]), initial=0) > 1e-6 or force.min() < -1e-6
            or force.max() > limits.max_force_bw+1e-6
            or np.max(abs(force-np.roll(force, 1)))/dt > limits.max_force_rate_bw_s+1e-6):
        raise RuntimeError('竖直 VMC 规划未满足接触、支撑力或变化率约束')
    return z, np.r_[force, force[0]]


def inspect_vertical(model, poses, stance, dt, limits):
    com = com_positions(model, poses)
    force = periodic_force_bw(com[:, 2], dt, -float(model.opt.gravity[2]))
    rate = abs(force-np.roll(force, 1))/dt
    support = np.asarray(stance[:-1]).any(axis=1)
    # 数值容差仅用于离散差分和全身求解残差，不放宽正向力和变化率上限。
    report = dict(max_force_bw=float(force.max()), min_force_bw=float(force.min()),
                  max_force_rate_bw_s=float(rate.max()),
                  max_flight_force_abs_bw=float(np.max(abs(force[~support]), initial=0)),
                  max_force_limit_bw=limits.max_force_bw,
                  max_force_rate_limit_bw_s=limits.max_force_rate_bw_s,
                  force_bw=force.tolist(), force_rate_bw_s=rate.tolist(),
                  com_z_m=com[:, 2].tolist(), dt_seconds=dt,
                  method='whole_robot_com_periodic_central_difference')
    report['passed'] = bool(force.max() <= limits.max_force_bw+1e-5
                            and force.min() >= -.01
                            and rate.max() <= limits.max_force_rate_bw_s+1e-4
                            and report['max_flight_force_abs_bw'] <= .01)
    return report
