"""根据 middle 周期运动的实际足端几何，逐帧检查浮动基动力学和电机力矩可行性。"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import linprog

from .build_model import JOINTS, LEGS, OUTPUT, joint_speed_limits
from .reference import Motion


DEFAULT = Path(__file__).resolve().parent / 'data/go2_sideflip_left_layout/motion.npz'


# Sphere contact on the zero-margin plane. Permit numerical roundoff, never a
# positive support gap of 0.1 mm. Excess penetration is a separate audit failure.
MAX_PENETRATION = 1e-4
CONTACT_GAP_TOL_M = 1e-10


def supporting(gap):
    return np.asarray(gap) <= CONTACT_GAP_TOL_M


def speed_audit(motion):
    limits = joint_speed_limits()
    intervals = np.abs(np.diff(motion.qpos[:, 7:], axis=0)) / np.diff(motion.times)[:, None]
    ratio = intervals / limits
    i, j = np.unravel_index(ratio.argmax(), ratio.shape)
    return dict(node_ratio=float(np.max(abs(motion.qvel[:, 6:]) / limits)),
                interval_ratio=float(ratio[i, j]), interval_start=int(i), joint=JOINTS[j],
                overspeed_intervals=int(np.count_nonzero((ratio > 1+1e-8).any(axis=1))))


def ground_contacts(data, ground):
    return {c.geom2 if c.geom1 == ground else c.geom1 for c in data.contact
            if ground in (c.geom1, c.geom2) and c.dist <= 0}


def required_force(model, data, poses, k, dt):
    # 两个相邻姿态都相对当前姿态取切空间差分，避免对四元数分量做二阶差分。
    before = np.empty(model.nv)
    after = np.empty(model.nv)
    mujoco.mj_differentiatePos(model, before, dt, poses[k], poses[k - 1])
    mujoco.mj_differentiatePos(model, after, dt, poses[k], poses[k + 1])
    data.qpos[:] = poses[k]
    data.qvel[:] = (after - before) / 2
    mujoco.mj_forward(model, data)
    inertial = np.empty(model.nv)
    mujoco.mj_mulM(model, data, inertial, (after + before) / dt)
    return inertial + data.qfrc_bias - data.qfrc_passive


def force_rays(model, data, feet, ground, outer):
    # 当前模型为水平面、condim=3、同优先级、各向同性滑动摩擦。
    sides = 16
    angle = (np.arange(sides) + (0.5 if outer else 0)) * (2 * np.pi / sides)
    blocks = []
    for gid in feet:
        mu = max(model.geom_friction[ground, 0], model.geom_friction[gid, 0])
        if outer:
            mu /= np.cos(np.pi / sides)
        rays = np.array([mu * np.cos(angle), mu * np.sin(angle), np.ones(sides)])
        point = data.geom_xpos[gid].copy()
        point[2] -= model.geom_size[gid, 0]
        jac = np.empty((3, model.nv))
        mujoco.mj_jac(model, data, jac, None, point, model.geom_bodyid[gid])
        blocks.append(jac.T @ rays)
    return np.hstack(blocks) if blocks else np.empty((model.nv, 0))


def minimum_load(response, demand, limits, static, base_tol, selected):
    """最小化所选关节中最大的力矩/限幅比例。未选关节允许任意力矩。"""
    joint = response[6:][selected]
    possible = static[selected]
    rhs = demand[6:][selected]
    scale = limits[selected]
    matrix = np.vstack((response[:6], -response[:6], joint, -joint))
    load_column = np.r_[np.zeros(12), -scale, -scale]
    upper = np.r_[demand[:6] + base_tol, -demand[:6] + base_tol, rhs + possible, -rhs + possible]
    cost = np.r_[np.zeros(response.shape[1]), 1.]
    constraints = np.column_stack((matrix, load_column))
    result = linprog(cost, A_ub=constraints, b_ub=upper, bounds=(0., None), method='highs')
    if not result.success and result.status != 2:
        result = linprog(cost, A_ub=constraints, b_ub=upper, bounds=(0., None),
                         method='highs-ipm', options={'presolve': False})
    if result.status == 2:
        return np.inf
    if not result.success:
        raise RuntimeError(result.message)
    return float(result.fun)


def flight_checks(times, com, angular_momentum, stance, gravity):
    """对四足都离地的连续采样段，以首末质心位置为边界拟合自由飞行。"""
    segments = []
    air = np.flatnonzero(~stance.any(axis=1))
    for ids in np.split(air, np.flatnonzero(np.diff(air) != 1) + 1):
        if len(ids) < 4:
            continue
        t = times[ids]
        duration = t[-1] - t[0]
        u = ((t - t[0]) / duration)[:, None]
        chord = (1-u)*com[ids[0]] + u*com[ids[-1]]
        # 有固定两端点时，自由飞行质心 = 弦线 + 0.5*g*T²*u*(u-1)。
        basis = 0.5 * u * (u-1) * gravity
        offset = com[ids] - chord
        fitted_sq = max(0., np.sum(offset*basis) / np.sum(basis*basis))
        segment = dict(t0=t[0], t1=t[-1], duration=duration, fit_duration=np.sqrt(fitted_sq),
                       observed_rise=offset[:, 2].max(), ballistic_rise=(basis[:, 2]*duration**2).max(),
                       fit_rms=np.sqrt(np.mean(np.sum((offset-basis*fitted_sq)**2, axis=1))))
        # 差分速度在切换附近可能跨接触，只比较内部帧的世界系刚体角动量。
        segment['momentum_span'] = np.ptp(angular_momentum[ids[1:-1]], axis=0)
        segments.append(segment)
    return segments


def inspect(path, *, include_seam=False):
    motion = Motion(path)
    dt = 1 / motion.fps
    np.testing.assert_allclose(np.diff(motion.times), dt)
    poses = motion.qpos
    if include_seam:
        # 末帧等于下一周期的起点，延长一帧即可在同一世界系检查接缝。
        next_pose = motion.sample(motion.duration + dt)[0]
        poses = np.vstack([poses, next_pose])
    model = mujoco.MjModel.from_xml_path(str(OUTPUT))
    data = mujoco.MjData(model)
    dofs = [model.joint(j).dofadr.item() for j in JOINTS]
    np.testing.assert_array_equal(dofs, np.arange(6, model.nv))
    np.testing.assert_array_equal(model.jnt_dofadr[model.actuator_trnid[:, 0]], dofs)
    np.testing.assert_allclose(model.actuator_gear[:, 0], 1)
    limits = model.actuator_ctrlrange[:, 1]
    np.testing.assert_allclose(-model.actuator_ctrlrange[:, 0], limits)
    weight = model.body_mass.sum() * -model.opt.gravity[2]
    sites = [model.geom(f'{leg}_foot_sphere').id for leg in LEGS]
    ground = model.geom('ground').id
    body = model.body('BODY').id
    # 力/力矩分量容差各为体重和对应力矩尺度的 1%，用初始机身离地高度作力臂。
    base_tol = weight * 0.01 * np.r_[np.ones(3), np.full(3, motion.qpos[0, 2])]
    knee = np.array([j.endswith('_LOW_joint') for j in JOINTS])
    all_joints = np.ones(len(JOINTS), dtype=bool)
    rows = []
    com = []
    momentum = []
    momentum_map = np.empty((3, model.nv))
    gaps = []
    for pose, velocity in zip(motion.qpos, motion.qvel):
        data.qpos[:] = pose
        mujoco.mj_fwdPosition(model, data)
        gaps.append(data.geom_xpos[sites, 2] - model.geom_size[sites, 0])
        com.append(data.subtree_com[body].copy())
        mujoco.mj_angmomMat(model, data, momentum_map, body)
        momentum.append(momentum_map @ velocity)
    stance = supporting(gaps)
    segments = flight_checks(motion.times, np.asarray(com), np.asarray(momentum), stance, model.opt.gravity)
    if include_seam:
        data.qpos[:] = next_pose
        mujoco.mj_fwdPosition(model, data)
        com.append(data.subtree_com[body].copy())
        stance = np.vstack([stance, supporting(data.geom_xpos[sites, 2]-model.geom_size[sites, 0])])
    com_acc = np.diff(com, n=2, axis=0) / dt**2
    for k in range(1, len(stance) - 1):
        demand = required_force(model, data, poses, k, dt)
        speed = data.qvel[6:]
        moving = abs(speed) > 1e-5
        dry = model.dof_frictionloss[6:]
        demand[6:] += np.where(moving, dry * np.sign(speed), 0.)
        static = np.where(moving, 0., dry)
        active = np.asarray(sites)[stance[k]]
        switch = np.any(stance[k-1:k+2] != stance[k])
        inner = force_rays(model, data, active, ground, False)
        load = minimum_load(inner, demand, limits, static, base_tol, all_joints)
        lower = None
        knee_lower = None
        if load <= 1 + 1e-7:
            status = 'ok'
        else:
            outer = force_rays(model, data, active, ground, True)
            lower = minimum_load(outer, demand, limits, static, base_tol, all_joints)
            if not np.isfinite(lower):
                status = 'base'
            elif lower > 1 + 1e-7:
                status = 'motor'
                knee_lower = minimum_load(outer, demand, limits, static, base_tol, knee)
            else:
                status = 'cone-boundary'
        mujoco.mj_subtreeVel(model, data)
        rows.append(dict(com_vz=float(data.subtree_linvel[body,2]), mass=float(model.body_mass.sum()),
                         gravity=float(model.opt.gravity[2]), frame=k, t=motion.times[k], switch=switch, status=status, support=stance[k].sum(),
                         nonfoot=bool(ground_contacts(data, ground).difference(sites)),
                         penetration=bool(gaps[k].min() < -MAX_PENETRATION),
                         load=load, lower=lower, knee=knee_lower, root_force=demand[:3].copy(),
                         root_moment=demand[3:6].copy(), com_az=com_acc[k-1, 2]))
    return rows, base_tol, segments


def replay_takeoff(motion, path):
    """Replay a local open-loop torque sequence with native MuJoCo contacts."""
    import hashlib

    model = mujoco.MjModel.from_xml_path(str(OUTPUT))
    model.opt.timestep = 1 / motion.fps
    data = mujoco.MjData(model)
    with np.load(path, allow_pickle=False) as trace:
        first = int(trace['first_frame'])
        torque = trace['torque_nm']
        if str(trace['motion_sha256']) != hashlib.sha256(motion.path.read_bytes()).hexdigest():
            raise ValueError('力矩序列与参考轨迹不匹配')
    if not (torque.ndim == 2 and torque.shape[1] == model.nu and len(torque)
            and 0 <= first < first + len(torque) < len(motion.times)):
        raise ValueError('力矩序列形状或时间范围无效')
    if (not np.isfinite(torque).all() or (torque < model.actuator_ctrlrange[:, 0]).any()
            or (torque > model.actuator_ctrlrange[:, 1]).any()):
        raise ValueError('力矩无效或超出电机限幅')
    body = model.body('BODY').id
    feet = [model.geom(f'{leg}_foot_sphere').id for leg in LEGS]
    ground = model.geom('ground').id
    data.qpos[:] = motion.qpos[first]
    data.qvel[:] = motion.qvel[first]
    airborne, gaps, speeds = [], [], []
    touched = set()
    for control in torque:
        data.ctrl[:] = control
        mujoco.mj_forward(model, data)
        mujoco.mj_subtreeVel(model, data)
        contacts = ground_contacts(data, ground)
        touched.update(contacts)
        airborne.append(not contacts)
        gaps.append(float(np.min(data.geom_xpos[feet, 2] - model.geom_size[feet, 0])))
        speeds.append(float(data.subtree_linvel[body, 2]))
        mujoco.mj_step(model, data)
    indices = np.flatnonzero(airborne)
    longest = max(np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1), key=len)
    result = dict(start_s=float(motion.times[first]), end_s=float(motion.times[first + len(torque)]),
                  ground_contacts=sorted(model.geom(i).name for i in touched))
    if len(longest):
        i = longest[0]
        result.update(first_airborne_s=float(motion.times[first+i]), airborne_duration_s=len(longest)/motion.fps,
                      takeoff_com_vz_m_s=speeds[i], lowest_foot_peak_m=max(gaps[k] for k in longest))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--motion', type=Path, default=DEFAULT)
    parser.add_argument('--audit-jump', action='store_true', help='独立复核单跳全周期、两端冲量及存档足力')
    parser.add_argument('--frames', action='store_true', help='打印所有内部帧及接触切换标记')
    parser.add_argument('--include-seam', action='store_true', help='额外检查相邻周期的接缝')
    parser.add_argument('--takeoff-torques', type=Path, help='在原生物理中重放局部试跳力矩')
    parser.add_argument('--motor-vmc', action='store_true', help='对连续参考独立求解逐足力分配及瞬时竖直力容量')
    args = parser.parse_args()
    motion = Motion(args.motion)
    if args.audit_jump:
        from .takeoff_refinement import audit_jump, violations

        meta = motion.metadata
        clearance = meta.get('parent_hip_clearance',{}).get('clearance_mm',0.)
        result = audit_jump(motion,clearance)
        bad = violations(result)
        print(json.dumps(dict(result,violations=bad),indent=2,ensure_ascii=False,allow_nan=False))
        if bad:
            raise SystemExit(1)
        return
    print('关节速度复核', speed_audit(motion), file=sys.stderr)
    if args.takeoff_torques:
        print(json.dumps(replay_takeoff(motion, args.takeoff_torques), indent=2))
        return
    if args.motor_vmc:
        if motion.com_spline is None:
            parser.error('电机 VMC 审计需要连续样条参考')
        from .motor_vmc import audit

        print(json.dumps(audit(motion), indent=2, ensure_ascii=False))
        return
    if motion.com_spline is not None:
        from .optimize_jump import JumpRetarget

        report = JumpRetarget.inspect_export(motion)
        print(json.dumps(report, indent=2))
        return
    rows, tol, segments = inspect(args.motion, include_seam=args.include_seam)
    print(f'参考 {args.motion}\n浮动基逐轴平衡容差 {tol[0]:.3f} N / {tol[3]:.3f} N·m')
    print(f"非足端触地 {sum(r['nonfoot'] for r in rows)} 帧，足端穿透超限 {sum(r['penetration'] for r in rows)} 帧")
    for name, subset in [('支撑', [r for r in rows if r['support'] and not r['switch']]),
                         ('腾空', [r for r in rows if not r['support'] and not r['switch']]),
                         ('切换附近（单列）', [r for r in rows if r['switch']])]:
        print(name, len(subset), dict(Counter(r['status'] for r in subset)))
    print('ok=存在限幅内力分配，base=接触力无法平衡机身，motor=力矩超限，cone-boundary=摩擦锥边界待定。')
    motors = [r for r in rows if not r['switch'] and r['status'] == 'motor']
    if motors:
        worst = max(motors, key=lambda r: r['lower'])
        print(f"支撑超限峰值 t={worst['t']:.3f}s，至少一台电机需额定上限的 {worst['lower']:.2f} 倍")
    flight = [r for r in rows if not r['switch'] and not r['support']]
    if flight:
        az = np.array([r['com_az'] for r in flight])
        print(f'腾空内部帧整机质心竖直加速度 min/mean/max={az.min():.2f}/{az.mean():.2f}/{az.max():.2f} m/s²')
    for seg in segments:
        print(f"连续离地采样 {seg['t0']:.3f}–{seg['t1']:.3f}s，质心相对端点弦线最高 "
              f"{100*seg['observed_rise']:.1f} cm，同样时长的自由弹道要求 {100*seg['ballistic_rise']:.1f} cm。"
              f"仅拟合这段质心的时长 {seg['duration']:.3f} → {seg['fit_duration']:.3f}s，"
              f"拟合后 3D RMS={100*seg['fit_rms']:.2f} cm；刚体角动量逐轴极差 {seg['momentum_span'].round(3)} kg·m²/s")
    if args.frames:
        for r in rows:
            print(f"{r['frame']:2} {r['t']:.3f}s feet={r['support']} switch={int(r['switch'])} "
                  f"{r['status']:13} load_inner={r['load']:.3g} lower_outer={r['lower']} "
                  f"knee_lower={r['knee']} base_Fz={r['root_force'][2]:.2f}N")


if __name__ == '__main__':
    main()
