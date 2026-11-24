"""从 Middle 逐足雅可比和模型执行器范围计算瞬时整机竖直力容量。"""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import linprog

from .build_model import LEGS
from .check_dynamics import force_rays
from .optimize_jump import JumpRetarget, _CONTACT_GAP_TOL_M
from .reference import Motion


# Numerical tolerance, not a hardware restriction. Widening it makes the
# independent LP a more permissive falsification test than the export check.
BASE_TOL = np.array([.7, .7, .7, .08, .08, .08])


def force_capacity(response, demand, vertical_column, motor_cap):
    """Return min/max Fz while allowing ONLY COM vertical acceleration to vary.

    Each column of response is a generalized load from a unit-Fz friction ray.
    vertical_column = M[:, 2] / mass; the other acceleration components are fixed.
    This is a pointwise bound, not an achievable impulse or a contact rollout.
    """
    # a_z changes by (sum(f_z) - demand_z) / mass. Substitute it into the
    # full floating-base equations, including joint inertial coupling. The
    # vertical balance row is then an identity; do not pin Fz to demand_z.
    lhs = response - vertical_column[:, None]
    rhs = demand - vertical_column * demand[2]
    keep = np.arange(len(rhs)) != 2
    error = np.r_[BASE_TOL, motor_cap][keep]
    lhs, rhs = lhs[keep], rhs[keep]
    if not response.shape[1]:
        return (0., 0.) if np.all(np.abs(rhs) <= error) else None
    matrix, upper = np.vstack((lhs, -lhs)), np.r_[rhs + error, -rhs + error]
    objective = np.ones(response.shape[1])
    lower = linprog(objective, A_ub=matrix, b_ub=upper, method='highs')
    if lower.status == 2:
        return None
    if not lower.success:
        raise RuntimeError(lower.message)
    upper = linprog(-objective, A_ub=matrix, b_ub=upper, method='highs')
    if upper.status == 3:
        # A ray in the null space can be unbounded at a singularity. Do not
        # divide by a tiny lever arm or hide it behind a fixed BW ceiling.
        return float(lower.fun), None
    if not upper.success:
        raise RuntimeError(upper.message)
    return float(lower.fun), float(-upper.fun)


def can_supply(response, demand, motor_cap):
    """Check the actual trajectory demand, now including specified vertical acceleration."""
    tolerance = np.r_[BASE_TOL, motor_cap]
    if not response.shape[1]:
        return bool(np.all(abs(demand) <= tolerance))
    solved = linprog(np.zeros(response.shape[1]), A_ub=np.vstack((response, -response)),
                     b_ub=np.r_[demand + tolerance, -demand + tolerance], method='highs')
    if not solved.success and solved.status != 2:
        raise RuntimeError(solved.message)
    return bool(solved.success)


def audit(motion, samples_per_interval=4):
    if motion.com_spline is None or samples_per_interval < 1:
        raise ValueError('需要连续样条和正的区间采样数')
    p = JumpRetarget.__new__(JumpRetarget)
    p.motion = motion
    p.motor_vmc = True
    p.initialize_model()
    m, d = p.model, p.data
    ground = m.geom('ground').id
    # Keep this certificate specific to the model: a torque-range value is
    # not generally a joint torque (e.g. tendon transmission or non-unit gear).
    if (m.nu != m.nv-6 or not np.all(m.actuator_ctrllimited)
            or not np.all(m.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT.value)
            or not np.array_equal(m.jnt_dofadr[m.actuator_trnid[:, 0]], np.arange(6, m.nv))
            or not np.all(m.actuator_gear[:, 0] == 1.)
            or not np.allclose(m.actuator_ctrlrange[:, 0], -p.limits)):
        raise ValueError('此审计需要每个关节一个单位传动比的对称限幅电机')
    # Favorable dry friction gives an outer bound. A lack of solutions cannot
    # be caused by the optimizer's conservative dry-friction reserve.
    cap = p.limits + m.dof_frictionloss[6:]
    dt, spline = 1 / motion.fps, motion.com_spline
    q, a = motion.spline_nodes, motion.spline_accelerations
    support = np.ones(len(q)-1, dtype=bool)
    flights = [tuple(pair) for pair in motion.metadata['flight_intervals']]
    for takeoff, land in flights:
        support[takeoff:land] = False
    unit_z = np.eye(m.nv)[2]
    vertical_column = np.empty(m.nv)
    inertial = np.empty(m.nv)
    records = []
    for k in np.flatnonzero(support):
        for j in range(samples_per_interval):
            u = j/samples_per_interval
            state = spline.cubic(q[k], q[k+1], a[k], a[k+1], dt, u)
            pose, velocity, acc = spline.state(*state)
            d.qpos[:], d.qvel[:] = pose, velocity
            mujoco.mj_forward(m, d)
            mujoco.mj_mulM(m, d, inertial, acc)
            mujoco.mj_mulM(m, d, vertical_column, unit_z)
            demand = inertial + d.qfrc_bias - d.qfrc_passive
            ids = np.flatnonzero(p.bottom()[:, 2] <= _CONTACT_GAP_TOL_M)
            response = force_rays(m, d, p.feet[ids], ground, outer=True)
            capacity = force_capacity(response, demand, vertical_column/p.mass, cap)
            records.append(dict(time_s=(k+u)*dt, feet=[LEGS[i] for i in ids],
                                demand_z_n=float(demand[2]), feasible=can_supply(response, demand, cap),
                                capacity_z_n=capacity))
    jumps = []
    for i, (takeoff, land) in enumerate(flights):
        # Match the push window used by the export report; do not classify a
        # landing brake as the next jump's push peak. Include the periodic seam.
        previous_landing = flights[i-1][1] - (len(q)-1 if i == 0 else 0)
        start = max(previous_landing, takeoff-round(.150/dt))*dt
        duration = (len(q)-1)*dt
        window = []
        for r in records:
            t = r['time_s']
            if start < 0 and t >= duration+start:
                t -= duration
            if start <= t < takeoff*dt:
                window.append(dict(r, time_s=t))
        peak = max(window, key=lambda r: r['demand_z_n'])
        failed = [r for r in window if not r['feasible']]
        jumps.append(dict(takeoff_s=takeoff*dt, landing_s=land*dt,
                          demand_peak=peak, no_feasible_force_samples=len(failed),
                          worst_failed=max(failed, key=lambda r: r['demand_z_n'], default=None)))
    return dict(model='motor_jacobian', mass_kg=p.mass, weight_n=p.weight, model_motor_limit_nm=p.limits.tolist(),
                contact_gap_tolerance_m=_CONTACT_GAP_TOL_M, friction_cone='outer_16_ray',
                joint_dry_friction='favorable_box_outer_bound',
                base_tolerance=BASE_TOL.tolist(), samples_per_interval=samples_per_interval,
                support_samples=len(records), no_feasible_force_samples=sum(not r['feasible'] for r in records),
                no_touching_foot_samples=sum(not r['feet'] for r in records),
                unbounded_capacity_samples=sum(r['capacity_z_n'] is not None and r['capacity_z_n'][1] is None
                                               for r in records), jumps=jumps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--motion', type=Path, required=True)
    parser.add_argument('--samples-per-interval', type=int, default=4)
    args = parser.parse_args()
    print(json.dumps(audit(Motion(args.motion), args.samples_per_interval), indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
