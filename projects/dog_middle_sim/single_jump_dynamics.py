"""Refine a periodic, single-flight middle reference with whole-body dynamics."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .build_model import JOINTS
from .check_dynamics import inspect, supporting, speed_audit
from .free_flight import FreeFlight
from .hip_clearance import measure_cross_leg_gaps
from .landing_support import Landing, POSE_SCALE, Stance
from .reference import Motion
from .virtual_leg_com import audit as audit_sampled_poses


DEFAULT_SWING_HIP_WEIGHT = 48.0


def compare_references(original, exported, p):
    def audit_common_grid(motion):
        knots = np.array([motion.sample(t, loop=False)[0] for t in original.times])
        following = motion.sample(original.duration+p.dt)[0]
        return audit_sampled_poses(p.m, original, knots, following, p.plant.feet, p.air, p.tol)

    def shape(motion):
        return dict(period_s=motion.duration,
                    horizontal_distance_m=float(np.linalg.norm(motion.qpos[-1, :2]-motion.qpos[0, :2])),
                    apex_sole_clearance_m=float(motion.targets[:, :, 2].min(axis=1).max()))

    return dict(shape=dict(original=shape(original), optimized=shape(exported)),
                common_30hz=dict(original=audit_common_grid(original), optimized=audit_common_grid(exported)))


def refine(source, ballistic, directory, iterations, smoothing, swing_hip_weight=DEFAULT_SWING_HIP_WEIGHT):
    original = Motion(source)
    mm = original.metadata.get("hip_clearance", {}).get("clearance_mm")
    p = Landing(ballistic)
    indices = np.flatnonzero(p.air)
    if len(indices) < 2 or np.any(np.diff(indices) != 1):
        raise ValueError('需要一个连续的腾空区间')
    start, end = int(indices[0]), int(indices[-1])
    if start < 2 or end + 2 >= p.n:
        raise ValueError('周期接缝需要在支撑段内')
    if smoothing > 0:
        joints = p.nodes[:, 6:]
        smooth = gaussian_filter1d(joints, smoothing, axis=0, mode='wrap')
        blend = np.sin(np.pi * (indices-start)/(end-start))**2
        joints[indices] += blend[:, None] * (smooth[indices] - joints[indices])
        p.acc = p.spline.accelerations(p.nodes, p.dt)
    flight = FreeFlight(p, p.seed, start, end)

    def seed(frame):
        state = flight(frame % p.n)
        if frame >= p.n:
            state = np.stack([p.spline.shift(state[0]), p.spline.rotate(state[1]),
                              p.spline.rotate(state[2])])
        return state

    def hip_reference(frame):
        pose = original.sample((frame % p.n) * p.dt, loop=False)[0]
        return pose[7::3]

    hip_tracking = dict(swing_hip_reference=hip_reference, swing_hip_weight=swing_hip_weight)
    stance = Stance(p, end, p.n + start, seed=seed, **hip_tracking)
    stance.solve(iterations, method='highs-ipm')

    def apply_support(frame, state, window):
        logical = frame + p.n if frame < end else frame
        if window.start < logical < window.end:
            correction = window.basis(logical) @ window.coef * POSE_SCALE
            if frame < end:
                correction[:, :3] = correction[:, :3] @ p.spline.rotation
            state += correction
        return state

    def coarse(frame):
        return apply_support(frame, seed(frame), stance)

    refinement = Stance(p, end, p.n + start, seed=coarse, refine=True, **hip_tracking)
    refinement.solve(6, method='highs-ipm')

    def fitted(frame):
        return apply_support(frame, coarse(frame), refinement)

    subdivisions = 16
    fps = subdivisions / p.dt
    frames = np.arange(subdivisions * p.n + 1) / subdivisions
    poses, velocities, feet, evaluations = [], [], [], []
    for frame in frames:
        state = fitted(frame)
        qpos, qvel, _, soles, _ = p.physics(state)
        poses.append(qpos)
        velocities.append(qvel)
        feet.append(soles)
        if frame < p.n:
            evaluations.append(p.audit(state))
    soles = np.asarray(feet)
    np.savez_compressed(directory / 'motion.npz', qpos=poses, qvel=velocities,
                        target_feet=soles, stance=supporting(soles[:, :, 2]),
                        times=frames*p.dt, fps=fps, joint_names=JOINTS)
    metadata = dict(original.metadata, purpose='single_jump_dynamics_preview',
                    parent_reference=source.parent.name,
                    parent_motion_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                    original_fps=original.fps, fps=fps, solver_iterations=iterations,
                    joint_smoothing_frames=smoothing, support_refinement_iterations=6,
                    swing_hip_reference_weight=swing_hip_weight,
                    flight_interval_seconds=[start*p.dt, end*p.dt],
                    airborne_phases=[dict(first_frame=start*subdivisions, last_frame=end*subdivisions)],
                    continuous_dynamics_passed=False)
    # The kinematic fit statistics belong to the parent reference.
    for key in ('max_speed_ratio', 'max_foot_layout_residual_mm', 'rms_foot_layout_residual_mm'):
        metadata.pop(key, None)
    if 'hip_clearance' in metadata:
        metadata['parent_hip_clearance'] = metadata.pop('hip_clearance')
    (directory / 'clip.json').write_text(json.dumps(metadata, indent=2) + '\n')
    exported = Motion(directory / 'motion.npz')
    np.testing.assert_allclose(exported.sample(exported.duration)[0], poses[-1], atol=1e-7)
    np.testing.assert_allclose(exported.sample(exported.duration)[1], velocities[-1], atol=1e-6)
    rows, _, _ = inspect(exported.path, include_seam=True)
    before, _, _ = inspect(source, include_seam=True)

    def counts(rows):
        return dict(Counter(row['status'] for row in rows))

    stride = subdivisions
    report = dict(**compare_references(original, exported, p),
                  speed=speed_audit(exported), original_30hz=counts(before), exported_at_original_knots=counts(rows[stride-1::stride]),
                  exported_dense=counts(rows), fps=fps,
                  dense_audit=dict(total=len(evaluations), passed=sum(r['ok'] for r in evaluations),
                                  min_mesh_mm=min(r['mesh_mm'] for r in evaluations),
                                  min_sole_mm=1000*soles[:,:,2].min(),
                                  maximum_joint_speed_ratio=max(r['speed_ratio'] for r in evaluations),
                                  minimum_joint_margin_deg=min(r['min_limit_margin_deg'] for r in evaluations)),
                  phases={}, parent_reference=source.parent.name)
    for name, mask in [('flight', (frames[:-1]>=start) & (frames[:-1]<=end)),
                       ('support_and_transitions', (frames[:-1]<start) | (frames[:-1]>end))]:
        group = [row for row, take in zip(evaluations,mask) if take]
        report['phases'][name] = dict(total=len(group), passed=sum(r['ok'] for r in group))
    if mm:
        report['cross_leg_diagnostic'] = measure_cross_leg_gaps(exported.qpos, fps, mm)
    (directory / 'audit.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--motion', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--iterations', type=int, help='默认 12；精修全周期时默认 100')
    parser.add_argument('--refine-takeoff', action='store_true', help='从单跳或四髋侧翻动力学轨迹联合精修支撑、腾空和落地')
    parser.add_argument('--takeoff-shift-ms', type=float, help='指定相对离地时刻（毫秒），默认自动搜索')
    parser.add_argument('--landing-advance-ms', type=float, help='独立指定提前落地的毫秒数，默认随离地偏移联动')
    parser.add_argument('--smoothing', type=float, default=0.7, help='周期关节序列的高斯平滑尺度（原始帧）')
    parser.add_argument('--swing-hip-weight', type=float, default=DEFAULT_SWING_HIP_WEIGHT,
                        help='非支撑腿髋侧摆角对原运动学参考的软跟踪权重（每弧度），0 关闭')
    args = parser.parse_args()
    if args.iterations is None:
        args.iterations = 100 if args.refine_takeoff else 12
    if args.takeoff_shift_ms is not None and not np.isfinite(args.takeoff_shift_ms):
        parser.error('--takeoff-shift-ms 必须是有限数')
    if args.landing_advance_ms is not None and (not args.refine_takeoff or
            not np.isfinite(args.landing_advance_ms) or args.landing_advance_ms < 0):
        parser.error('--landing-advance-ms 需配合 --refine-takeoff，且必须是非负有限数')
    if not np.isfinite(args.swing_hip_weight) or args.swing_hip_weight < 0:
        parser.error('--swing-hip-weight 需要为有限非负数')
    if args.output.exists() or args.iterations < 1 or not np.isfinite(args.smoothing) or args.smoothing < 0:
        parser.error('请选择新目录和正迭代次数')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as work:
        tmp = Path(work)
        if args.refine_takeoff:
            from .takeoff_refinement import refine_takeoff
            result = tmp/'result'
            result.mkdir()
            refine_takeoff(args.motion, result, args.iterations,
                           None if args.takeoff_shift_ms is None else args.takeoff_shift_ms/1000,
                           None if args.landing_advance_ms is None else args.landing_advance_ms/1000)
            result.rename(args.output)
            return
        subprocess.run([sys.executable, '-m', 'dog_middle_sim.virtual_leg_com', '--motion',
                        str(args.motion), '--output', str(tmp/'com')], check=True)
        result = tmp/'result'
        result.mkdir()
        refine(args.motion, tmp/'com/motion.npz', result, args.iterations, args.smoothing,
               args.swing_hip_weight)
        result.rename(args.output)


if __name__ == '__main__':
    main()
