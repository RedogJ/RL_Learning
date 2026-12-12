"""Fit a periodic ballistic COM to the virtual-leg preview and audit free-base dynamics."""
import argparse
import json
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np
from scipy.linalg import null_space, solve_triangular
from scipy.optimize import LinearConstraint, minimize

from .build_model import JOINTS, LEGS, OUTPUT
from .check_dynamics import force_rays, minimum_load, required_force, supporting
from .jump_spline import JumpSpline
from .reference import Motion

BASE = Path(__file__).resolve().parent / 'data'
SUBSTEPS = 4


def solve_com(spline, motion, nodes, air, feet):
    n, dt = len(nodes), 1 / motion.fps
    model = spline.model
    indices = (18*np.arange(n)[:, None] + np.arange(3)).ravel()
    # Variables are COM corrections in cm. Legs and attitude remain fixed.
    acc_map = spline.acceleration_map(n, dt)[indices][:, indices].toarray().reshape(n, 3, -1)/100
    acc = spline.accelerations(nodes, dt)
    gravity = model.opt.gravity
    unit = np.eye(n*3).reshape(n, 3, -1)
    loss_rows, targets, ineq, lower = [], [], [], []

    def track(matrix, target, scale):
        loss_rows.append(matrix.reshape(-1, n*3)/scale)
        targets.append(np.asarray(target).ravel()/scale)

    track(unit, np.zeros((n, 3)), 1.5)
    track(acc_map, -acc[:, :3], 20.)
    next_acc = np.concatenate([acc_map[1:], (spline.rotation @ acc_map[0])[None]])
    next_seed = np.vstack([acc[1:, :3], spline.rotation @ acc[0, :3]])
    track(next_acc-acc_map, acc[:, :3]-next_seed, 10.)

    # The stance resultant must point into the friction cone. No per-foot
    # load or moment is assumed here; those are checked independently below.
    mu = min(max(model.geom_friction[model.geom('ground').id, 0], model.geom_friction[g, 0]) for g in feet)
    angles = np.arange(8)*np.pi/4
    normals = np.column_stack([np.cos(angles), np.sin(angles), np.full(8, mu*np.cos(np.pi/8))])
    ineq.extend(normals @ acc_map[~air])
    lower.extend((gravity-acc[~air, :3]) @ normals.T)

    radii = model.geom_size[feet, 0]
    for k in range(n):
        j = (k+1) % n
        end = nodes[j] if j else spline.shift(nodes[0])
        a_end = acc[j] if j else spline.rotate(acc[0])
        for sub in range(SUBSTEPS):
            u = sub/SUBSTEPS
            x, _, _ = spline.cubic(nodes[k], end, acc[k], a_end, dt, u)
            qp = spline.pose(x)
            spline.data.qpos[:] = qp
            mujoco.mj_kinematics(model, spline.data)
            gap = (spline.data.geom_xpos[feet, 2]-radii).min()
            # At fixed attitude and joint angles every sole shifts by delta z.
            row = ((1-u)*unit[k, 2] + u*unit[j, 2])/100 + dt**2/6*(
                ((1-u)**3-(1-u))*acc_map[k, 2] + (u**3-u)*acc_map[j, 2])
            ineq.append(row[None])
            lower.append(np.array([-gap]))
            if not air[k] and (not sub or not air[j]):
                track(row, -gap, .0005)

    eq = acc_map[air].reshape(-1, n*3)
    rhs = np.broadcast_to(gravity, (air.sum(), 3)).ravel()-acc[air, :3].ravel()
    origin = np.linalg.lstsq(eq, rhs, rcond=None)[0]
    basis = null_space(eq)
    design, target = np.vstack(loss_rows), np.concatenate(targets)
    q, r = np.linalg.qr(design @ basis, mode='reduced')
    # Whiten the reduced least-squares problem before imposing inequalities.
    mapping = solve_triangular(r.T, basis.T, lower=True).T
    center = origin + mapping @ (q.T @ (target-design @ origin))
    constraints, bound = np.vstack(ineq), np.concatenate(lower)
    matrix = constraints @ mapping
    offset = bound - constraints @ center
    norm = np.maximum(np.linalg.norm(matrix, axis=1), 1e-10)
    fit = minimize(lambda y: .5*y@y, np.zeros(mapping.shape[1]), jac=lambda y: y,
                   constraints=LinearConstraint(matrix/norm[:, None], offset/norm, np.inf),
                   method='SLSQP', options={'maxiter': 400, 'ftol': 1e-9})
    delta = center + mapping @ fit.x
    if not fit.success or np.min(constraints @ delta-bound) < -1e-7:
        raise RuntimeError(f'COM solve failed: {fit.message}')
    np.testing.assert_allclose(eq @ delta, rhs, atol=1e-7)
    fixed = nodes.copy()
    fixed[:, :3] += delta.reshape(n, 3)/100
    return fixed


def audit(model, motion, qp, q_next, feet, air, base_tol):
    dt = 1/motion.fps
    data = mujoco.MjData(model)
    poses = np.vstack([qp, q_next])
    stats = {str(mm): Counter() for mm in (.1, 3.)}
    force, moment = [], []
    ground = model.geom('ground').id
    dry = model.dof_frictionloss[6:]
    for k in range(1, len(qp)):
        demand = required_force(model, data, poses, k, dt)
        moving = abs(data.qvel[6:]) > 1e-5
        demand[6:] += np.where(moving, dry*np.sign(data.qvel[6:]), 0.)
        if air[k % len(air)]:
            force.append(np.linalg.norm(demand[:3]))
            moment.append(np.max(abs(demand[3:6])))
        height = data.geom_xpos[feet, 2]-model.geom_size[feet, 0]
        for mm in (.1, 3.):
            active = feet[np.abs(height) <= mm/1000]
            def load(outer):
                return minimum_load(force_rays(model, data, active, ground, outer), demand,
                                    model.actuator_ctrlrange[:, 1], np.where(moving, 0., dry),
                                    base_tol, np.ones(len(JOINTS), bool))
            inner = load(False)
            if inner <= 1+1e-7:
                status = 'ok'
            else:
                outer = load(True)
                status = ('base' if np.isinf(outer) else
                          'motor' if outer > 1+1e-7 else 'cone_boundary')
            stats[str(mm)][status] += 1
    return dict(counts_by_contact_mm=stats, air_peak_force_N=max(force),
                air_peak_moment_component_Nm=max(moment))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--motion', type=Path, default=BASE/'go2_jump_forward_b_virtual_leg/motion.npz')
    parser.add_argument('--output', type=Path, default=BASE/'go2_jump_forward_b_virtual_leg_com')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('输出目录已存在，请另选目录')
    motion = Motion(args.motion)
    if motion.metadata.get('purpose') != 'virtual_leg_kinematic_preview':
        parser.error('需要 virtual-leg 导出的原始参考')
    model = mujoco.MjModel.from_xml_path(str(OUTPUT))
    feet = np.array([model.geom(f'{leg}_foot_sphere').id for leg in LEGS])
    spline = JumpSpline(model, motion.delta_yaw, motion.delta_translation)
    seed = np.array([spline.coordinates(qp) for qp in motion.qpos[:-1]])
    n, dt = len(seed), 1/motion.fps
    air = np.zeros(n, bool)
    for phase in motion.metadata['airborne_phases']:
        air[phase['first_frame']:phase['last_frame']+1] = True
    fixed = solve_com(spline, motion, seed, air, feet)
    acc = spline.accelerations(fixed, dt)
    poses, velocities, soles = [], [], []
    mesh_list = [(g, model.mesh_vert[s:s+model.mesh_vertnum[m]])
                 for g, m in enumerate(model.geom_dataid) if m >= 0 and model.geom_contype[g]
                 for s in [model.mesh_vertadr[m]]]
    min_mesh = (np.inf, '', 0)
    for tick in range(n*SUBSTEPS+1):
        k = min(tick//SUBSTEPS, n-1)
        j = (k+1) % n
        state = spline.cubic(fixed[k], fixed[j] if j else spline.shift(fixed[0]),
                             acc[k], acc[j] if j else spline.rotate(acc[0]), dt, tick/SUBSTEPS-k)
        qp, qv, _ = spline.state(*state)
        poses.append(qp)
        velocities.append(qv)
        spline.data.qpos[:] = qp
        mujoco.mj_kinematics(model, spline.data)
        points = spline.data.geom_xpos[feet].copy()
        points[:, 2] -= model.geom_size[feet, 0]
        soles.append(points)
        for g, verts in mesh_list:
            low = spline.data.geom_xpos[g, 2] + (verts @ spline.data.geom_xmat[g].reshape(3, 3)[2]).min()
            min_mesh = min(min_mesh, (float(low), model.geom(g).name, tick))
    poses, soles = np.array(poses), np.array(soles)
    knots = poses[::SUBSTEPS]
    np.testing.assert_allclose(knots[:, 3:], motion.qpos[:, 3:], atol=1e-8)
    base_tol = -model.opt.gravity[2]*model.body_mass.sum()*.01*np.repeat([1., motion.qpos[0, 2]], 3)
    next_pose = knots[1].copy()
    next_pose[:3] = spline.transform_points(next_pose[:3])
    next_pose[3:7] = motion.sample(motion.duration+dt)[0][3:7]
    report = dict(before=audit(model, motion, motion.qpos, motion.sample(motion.duration+dt)[0], feet, air, base_tol),
                  after=audit(model, motion, knots, next_pose, feet, air, base_tol),
                  exact_spline_air_peak_force_N=float(model.body_mass.sum()*np.linalg.norm(
                      acc[air, :3]-model.opt.gravity, axis=1).max()),
                  max_com_change_mm=(1000*abs(fixed[:, :3]-seed[:, :3]).max(axis=0)).tolist(),
                  min_sole_mm=1000*soles[:, :, 2].min(),
                  max_stance_nearest_sole_mm=1000*soles[::SUBSTEPS][:-1][~air, :, 2].min(axis=1).max(),
                  min_mesh_mm=1000*min_mesh[0], worst_mesh=min_mesh[1], worst_mesh_time_s=min_mesh[2]*dt/SUBSTEPS,
                  base_tolerance_N_Nm=base_tol[[0, 3]].tolist())
    meta = {k: motion.metadata[k] for k in ('format', 'source', 'model_sha256', 'cycle_delta_yaw_rad', 'joint_cycle_gap_rad')}
    meta.update(purpose='virtual_leg_ballistic_com_preview', continuous_dynamics_passed=False,
                duration_seconds=motion.duration, fps=SUBSTEPS*motion.fps,
                parent_reference=args.motion.parent.name, flight_knots=np.flatnonzero(air).tolist(),
                original_fps=motion.fps)
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.output/'motion.npz', qpos=poses, qvel=velocities, target_feet=soles,
                        times=np.arange(len(poses))*dt/SUBSTEPS, fps=meta['fps'], joint_names=JOINTS,
                        stance=supporting(soles[:, :, 2]), ballistic_com_nodes=fixed)
    for name, obj in [('clip', meta), ('audit', report)]:
        (args.output/f'{name}.json').write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
