"""Fit a C2 correction across the third takeoff, flight and landing of forward jump B."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .build_model import JOINTS
from .check_dynamics import supporting
from .free_flight import FreeFlight
from .landing_support import BASE, Landing, POSE_SCALE, Stance, fitted_state, witness
from .reference import Motion


def summarize(problem, state_at):
    groups = {name: [] for name in ('takeoff', 'flight', 'landing')}
    first_bad = {}
    angular_momentum = []
    flight_force = []
    slip = []
    for tick in range(52*16, 71*16+1):
        frame = tick/16
        group = 'takeoff' if frame < 55 else 'flight' if frame <= 66 else 'landing'
        state = state_at(frame)
        result = problem.audit(state)
        groups[group].append(result)
        if not result['ok'] and group not in first_bad:
            first_bad[group] = frame
        if group == 'flight':
            _, velocity, demand, _, _ = problem.physics(state)
            matrix = np.empty((3, problem.m.nv))
            mj.mj_angmomMat(problem.m, problem.d, matrix, problem.m.body('BODY').id)
            angular_momentum.append(matrix @ velocity)
            flight_force.append(np.linalg.norm(demand[:3]))
        else:
            s = np.array(result['foot_tangent_speed_m_s'])
            slip.extend(s[supporting(np.asarray(result['feet_mm'])/1000)])
    all_rows = [row for rows in groups.values() for row in rows]
    return dict(groups={name: [sum(row['ok'] for row in rows), len(rows)] for name, rows in groups.items()},
                first_failed=first_bad, angular_momentum_span=np.ptp(angular_momentum,axis=0).tolist(),
                flight_force_max_N=max(flight_force), min_sole_mm=min(min(row['feet_mm']) for row in all_rows),
                min_mesh_mm=min(row['mesh_mm'] for row in all_rows), max_bend_mm=max(row['max_bend_mm'] for row in all_rows),
                max_speed_ratio=max(row['speed_ratio'] for row in all_rows),
                touch_slip_p50_max_m_s=np.quantile(slip,[.5,1.]).tolist() if slip else [],
                frame71_witness=witness(problem,state_at(71)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--motion', type=Path, default=BASE/'go2_jump_forward_b_hip_layout_support_dense/motion.npz')
    parser.add_argument('--output', type=Path, default=BASE/'go2_jump_forward_b_third_joint')
    parser.add_argument('--initial-fit', type=Path, help='复用针对同一支撑参考已求得的第三跳系数')
    parser.add_argument('--iterations', type=int, default=14)
    args = parser.parse_args()
    if args.output.exists() or args.iterations < 1:
        parser.error('请选择新的输出目录，迭代次数必须为正')
    motion = Motion(args.motion)
    if motion.metadata.get('purpose') != 'stance_collocation_preview':
        parser.error('需要四髋前跳的支撑段解')
    p = Landing(args.motion.parent.parent/motion.metadata['parent_reference']/'motion.npz')
    if p.n != 74 or len(motion.times) != 4*p.n+1 or not np.array_equal(
            np.flatnonzero(p.air & (np.arange(p.n) >= 52)), np.arange(55,67)):
        parser.error('此实验按前跳 B 的时序定义，需要 74 帧以及第 55–66 帧腾空')
    original = []
    with np.load(args.motion.with_name('support_fit.npz')) as stored:
        for i, (start, end) in enumerate(stored['bounds']):
            window = Stance(p, start, end)
            window.coef = stored[f'pose_coeff_{i}']
            original.append(window)

    def baseline(t):
        return fitted_state(p, original, t)

    for tick, pose in enumerate(motion.qpos):
        np.testing.assert_allclose(p.physics(baseline(tick/4))[0], pose, atol=1e-8)
    # Place both joins in existing stance, beyond the 52..71 evaluation window.
    fit = Stance(p, 47, 74, seed=baseline, flight=(55, 66))
    if args.initial_fit:
        old = json.loads(args.initial_fit.with_name('clip.json').read_text())
        if old['parent_reference'] != args.motion.parent.name or old['model_sha256'] != motion.metadata['model_sha256']:
            parser.error('第三跳初值不匹配')
        with np.load(args.initial_fit) as archive:
            if (archive['start'],archive['end']) != (fit.start,fit.end) or archive['coef'].shape != fit.coef.shape:
                parser.error('第三跳拟合区间或节点数不匹配')
            fit.coef[:] = archive['coef']
    else:
        fit.solve(args.iterations)

    def collocation(t):
        state = baseline(t)
        if fit.start < t < fit.end:
            state += fit.basis(t) @ fit.coef * POSE_SCALE
        return state

    transition_fits = []
    for left, right in [(50,57), (64,70)]:
        refinement = Stance(p,left,right,seed=collocation,flight=(55,66),refine=True)
        name = 'takeoff_coef' if left < 55 else 'landing_coef'
        if args.initial_fit:
            with np.load(args.initial_fit) as archive:
                stored = archive[name].copy() if name in archive else None
        else:
            stored = None
        if stored is None:
            refinement.solve(10)
        else:
            if stored.shape != refinement.coef.shape:
                parser.error('过渡段系数形状不匹配')
            refinement.coef[:] = stored
        transition_fits.append(refinement)

    def trial(scales):
        def refined(t):
            state = collocation(t)
            for window, scale in zip(transition_fits, scales):
                if window.start < t < window.end:
                    state += scale * (window.basis(t) @ window.coef) * POSE_SCALE
            return state
        return FreeFlight(p,refined,55,66)

    # Backtrack the transition corrections when a dense check reveals a new flight
    # torque violation between collocation nodes. Prefer complete flight first.
    chosen = None
    trials = []
    for scales in [(0.,0.), (1.,1.), (.75,.75), (.5,.5), (.25,.25),
                   (1.,.5), (.5,1.), (.75,.25), (.25,.75), (.75,0.), (0.,.75)]:
        curve = trial(scales)
        summary = summarize(p,curve)
        groups = summary['groups']
        scores = (groups['flight'][0], groups['landing'][0]+groups['takeoff'][0],
                  summary['min_sole_mm'])
        trials.append(dict(scales=scales,groups=groups))
        if chosen is None or scores>chosen[0]:
            chosen = (scores,scales,curve,summary)
    _, scales, candidate, summary = chosen
    report = dict(before=summarize(p,baseline), after=summary,transition_scales=scales,
                  refinement_trials=trials,flight_angular_momentum_world=candidate.momentum.tolist())
    for label, evaluator in [('before',baseline),('after',candidate)]:
        full = [p.audit(evaluator(t/16)) for t in range(p.n*16)]
        report[label]['whole_cycle_passed_960Hz'] = sum(r['ok'] for r in full)
        report[label]['whole_cycle_min_sole_mm'] = min(min(r['feet_mm']) for r in full)
        groups = {}
        for k in range(52,72):
            rows = full[k*16:min(k*16+16,71*16+1)]
            groups[k] = dict(passed=sum(r['ok'] for r in rows),total=len(rows),
                             base=sum(r['motor_ratio'] is None for r in rows),
                             torque=sum(r['motor_ratio'] is not None and not r['force_ok'] for r in rows),
                             geometry_or_joint=sum(r['force_ok'] and not r['ok'] for r in rows))
        report[label]['frames'] = groups
    poses, velocities, soles = [], [], []
    for tick in range(len(motion.times)):
        pose, vel, _, foot, _ = p.physics(candidate(tick/4))
        poses.append(pose); velocities.append(vel); soles.append(foot)
    change = Rotation.from_quat(np.roll(np.array(poses)[:,3:7],-1,axis=1)).inv()*Rotation.from_quat(
        np.roll(motion.qpos[:,3:7],-1,axis=1))
    report.update(max_root_shift_m=np.linalg.norm(np.array(poses)[:,:3]-motion.qpos[:,:3],axis=1).max(),
                  max_attitude_change_deg=np.rad2deg(change.magnitude().max()),
                  max_joint_change_deg=np.rad2deg(abs(np.array(poses)[:,7:]-motion.qpos[:,7:]).max()))
    metadata = dict(motion.metadata,purpose='third_jump_coupled_preview',continuous_dynamics_passed=False,
                    parent_reference=args.motion.parent.name)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        dest = Path(tmp)/'preview'
        dest.mkdir()
        np.savez_compressed(dest/'motion.npz',qpos=poses,qvel=velocities,target_feet=soles,times=motion.times,
                            fps=motion.fps,joint_names=JOINTS,stance=supporting(np.asarray(soles)[:,:,2]))
        np.savez_compressed(dest/'third_fit.npz',start=fit.start,end=fit.end,coef=fit.coef,
                            transition_bounds=[(w.start,w.end) for w in transition_fits], transition_scales=scales,
                            takeoff_coef=transition_fits[0].coef,landing_coef=transition_fits[1].coef)
        for name, data in [('clip',metadata),('audit',report)]:
            (dest/f'{name}.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
        dest.rename(args.output)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    main()
