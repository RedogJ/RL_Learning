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


class SplineVerticalPlan:
    """Project COM height onto the continuous cubic spline's force limits."""

    tolerance = 1e-7

    def __init__(self, force_map, dt, force_nodes, limits):
        self.force_nodes = np.asarray(force_nodes, dtype=bool)
        self.force_map = np.asarray(force_map, dtype=float)
        self.limits = limits
        # For a cubic spline ddot(z) is linear inside each interval. Checking
        # both nodes and their differences covers the whole interval and seam.
        n = len(self.force_nodes)
        if (self.force_nodes.shape != (n,) or not self.force_nodes.any() or self.force_map.shape != (n, n)
                or not np.isfinite(dt) or dt <= 0 or not np.isfinite(self.force_map).all()):
            raise ValueError('连续竖直 VMC 需要有效的周期加速度映射和支撑节点')
        rate_map = (self.force_map - np.roll(self.force_map, 1, axis=0))/dt
        self.matrix = np.vstack([self.force_map, rate_map])
        self.lower = np.r_[np.full(n, -1.), np.full(n, -limits.max_force_rate_bw_s)]
        self.upper = np.r_[np.where(self.force_nodes, limits.max_force_bw-1., -1.),
                           np.full(n, limits.max_force_rate_bw_s)]
        # Work in force coordinates instead of differentiating height twice
        # inside the QP. Periodicity requires mean(Fz/mg) = 1 and leaves one
        # arbitrary height offset, which is taken from the proposed trajectory.
        self.height_map = np.linalg.pinv(self.force_map, rcond=1e-10)[:, self.force_nodes]
        self.height_map -= self.height_map.mean(axis=0)
        basis = np.eye(n)[:, self.force_nodes]
        differences = basis-np.roll(basis, 1, axis=0)
        self.differences = differences[np.any(differences != 0, axis=1)]
        self.max_difference = limits.max_force_rate_bw_s*dt
        self.total_force = np.ones((1, self.force_nodes.sum()))
        self.constraints = [LinearConstraint(self.total_force, n, n),
                            LinearConstraint(self.differences, -self.max_difference, self.max_difference)]
        self.bounds = Bounds(0., limits.max_force_bw)

    def feasible(self, z):
        y = self.matrix @ z
        return bool(np.all((y >= self.lower-self.tolerance) & (y <= self.upper+self.tolerance)))

    def project(self, target, start):
        if self.feasible(target):
            return target.copy()

        if self.feasible(start):
            initial = np.clip(1.+self.force_map[self.force_nodes]@start, 0., self.limits.max_force_bw)
        else:
            first = linprog(np.zeros(self.force_nodes.sum()), A_eq=self.total_force,
                            b_eq=[len(target)], A_ub=np.vstack([self.differences, -self.differences]),
                            b_ub=np.full(2*len(self.differences), self.max_difference),
                            bounds=(0., self.limits.max_force_bw), method='highs')
            if not first.success:
                raise ValueError(f'接触时序下竖直 VMC 不可行：{first.message}')
            initial = first.x
        desired = (target-target.mean())*100.
        map_cm = self.height_map*100.
        target_force = 1.+self.force_map[self.force_nodes]@target

        def objective(force):
            d = map_cm@force-desired
            df = force-target_force
            return .5*(d@d+.001*(df@df)), map_cm.T@d+.001*df

        result = minimize(objective, initial, jac=True, method='SLSQP', constraints=self.constraints,
                          bounds=self.bounds,
                          options={'maxiter': 90, 'ftol': 1e-10})
        z = target.mean()+self.height_map@result.x
        if not np.isfinite(z).all() or not self.feasible(z):
            raise ValueError(f'连续竖直 VMC 规划未满足限制：{result.message}')
        return z


def inspect_spline_vertical(acceleration_z, dt, gravity, force_nodes, limits):
    """Recompute total demanded vertical force from COM, not the exported forces."""
    force_bw = 1. + np.asarray(acceleration_z)/gravity
    rate = abs(force_bw-np.roll(force_bw, 1))/dt
    result = dict(max_force_bw=float(force_bw.max()), min_force_bw=float(force_bw.min()),
                  max_force_rate_bw_s=float(rate.max()),
                  max_flight_force_abs_bw=float(np.max(abs(force_bw[~force_nodes]), initial=0.)),
                  max_force_limit_bw=limits.max_force_bw,
                  max_force_rate_limit_bw_s=limits.max_force_rate_bw_s)
    result['passed'] = bool(result['max_force_bw'] <= limits.max_force_bw+1e-6
                            and result['min_force_bw'] >= -1e-6
                            and result['max_force_rate_bw_s'] <= limits.max_force_rate_bw_s+1e-5
                            and result['max_flight_force_abs_bw'] <= 1e-6)
    return result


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
