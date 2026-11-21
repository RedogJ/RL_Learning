"""固定节奏的 middle 全身轨迹优化；输入为 retarget 输出的周期参考。"""
import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, NonlinearConstraint, minimize
from scipy.spatial.transform import Rotation

from .build_model import JOINTS, LEGS, OUTPUT, SOURCE, ROOT
from .retarget import DEFAULT_OUTPUT, rotation, quaternion, relative_foot_motion, source_cycle, body_reference, cycle_joint_angles


class Cycle:
    """最后一帧由第一帧的 SE(2) 变换生成。每个独立帧优化 6 个根自由度和 12 个关节。"""

    def __init__(self, seed, relative, heights, turn, dt, contact_height, layout_feet=None):
        self.model = model = mujoco.MjModel.from_xml_path(str(OUTPUT))
        self.data = mujoco.MjData(model)
        self.seed = seed[:-1].copy()
        self.seed[:, 7:] = model.key_qpos[model.key('stand').id, 7:]
        self.n = len(self.seed)
        self.layout_feet = layout_feet
        if layout_feet is not None:
            # 六个有向足对，顺序 FL-FR、FL-RL、FL-RR、FR-RL、FR-RR、RL-RR。
            i, j = np.triu_indices(len(LEGS), k=1)
            pair_rows = np.eye(len(LEGS))[j] - np.eye(len(LEGS))[i]
            self.layout_map = sparse.kron(sparse.eye(self.n), np.kron(pair_rows, np.eye(3)), format='csr')
        self.relative = relative[:-1]
        self.dt = dt
        self.base = rotation(self.seed[:, 3:7])
        self.turn = Rotation.from_euler('z', turn)
        self.translation = seed[-1, :3] - self.turn.apply(seed[0, :3])
        self.jids = [model.joint(name).id for name in JOINTS]
        np.testing.assert_array_equal(model.jnt_qposadr[self.jids], np.arange(7, 19))
        self.knee_indices = np.array([JOINTS.index(f'{leg}_LOW_joint') for leg in LEGS])
        self.gids = [model.geom(f'{leg}_foot_sphere').id for leg in LEGS]
        self.sites = [model.site(f'{leg}_sole').id for leg in LEGS]
        self.radii = model.geom_size[self.gids, 0]
        self.meshes = []
        for gid in range(model.ngeom):
            if model.geom_contype[gid] and model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_MESH:
                mid = model.geom_dataid[gid]
                start, count = model.mesh_vertadr[mid], model.mesh_vertnum[mid]
                self.meshes.append((gid, model.mesh_vert[start:start + count]))
        self.stance = heights <= contact_height
        self.stance[-1] = self.stance[0]
        self.pairs = self.stance[1:] & self.stance[:-1]
        self.diff = sparse.eye(self.n, format='csr')[np.roll(np.arange(self.n), -1)] - sparse.eye(self.n)
        self.speed_map = sparse.kron(self.diff, np.eye(18)[6:], format='csr') / dt
        self.fixed_map = sparse.kron(self.diff, np.eye(18), format='csr')
        self.last_x = None

    def evaluate(self, x):
        if self.last_x is not None and np.array_equal(self.last_x, x):
            return
        d = self.data
        offsets = x[:-12].reshape(self.n, 18)
        self.centers = x[-12:].reshape(4, 3)
        delta = Rotation.from_rotvec(offsets[:, 3:6])
        rot = self.base * delta
        self.poses = self.seed.copy()
        self.poses[:, :3] += self.base.apply(offsets[:, :3])
        self.poses[:, 3:7] = quaternion(rot)
        self.poses[:, 7:] += offsets[:, 6:]
        # MuJoCo 的自由关节 Jacobian 使用世界线速度、机身角速度。
        tangent = np.tile(np.eye(18), (self.n, 1, 1))
        tangent[:, :3, :3] = self.base.as_matrix()
        for axis in range(3):
            step = np.eye(3)[axis] * 1e-7
            shifted = Rotation.from_rotvec(offsets[:, 3:6] + step)
            tangent[:, 3:6, 3 + axis] = (delta.inv() * shifted).as_rotvec() / 1e-7
        world_feet, jac, clear, clear_jac = [], [], [], []
        local_feet, local_jac = [], []
        deriv = np.empty((3, 18))
        for i, qp in enumerate(self.poses):
            d.qpos[:] = qp
            mujoco.mj_kinematics(self.model, d)
            mujoco.mj_comPos(self.model, d)
            feet = d.geom_xpos[self.gids].copy()
            local_feet.append(rot[i].inv().apply(feet - qp[:3]))
            feet[:, 2] -= self.radii
            world_feet.append(feet)
            local = []
            for gid in self.gids:
                mujoco.mj_jacGeom(self.model, d, deriv, None, gid)
                local.append(deriv @ tangent[i])
            frame_jac = np.vstack(local)
            jac.append(frame_jac)
            # 足球中心在自身机身系的位置对浮动根的导数恰为零。
            joint_jac = (rot[i].as_matrix().T @ frame_jac.reshape(4, 3, 18)[:, :, 6:]).reshape(12, 12)
            local_jac.append(np.column_stack([np.zeros((12, 6)), joint_jac]))
            # 使用每帧所有碰撞网格中最低的顶点（含机身、电机）。
            lowest = np.inf
            for gid, vertices in self.meshes:
                matrix = d.geom_xmat[gid].reshape(3, 3)
                heights = vertices @ matrix[2]
                j = heights.argmin()
                h = heights[j] + d.geom_xpos[gid, 2]
                if h < lowest:
                    lowest = h
                    point = d.geom_xpos[gid] + matrix @ vertices[j]
                    body = self.model.geom_bodyid[gid]
            mujoco.mj_jac(self.model, d, deriv, None, point, body)
            clear.append(lowest)
            clear_jac.append(deriv[2:3] @ tangent[i])
        self.local_feet = np.asarray(local_feet)
        self.tracking_error = self.local_feet - self.relative - self.centers
        center_jac = sparse.kron(np.ones((self.n, 1)), -sparse.eye(12))
        foot_jac = sparse.block_diag(local_jac, format='csr')
        self.tracking_jac = sparse.hstack([foot_jac, center_jac], format='csr')
        if self.layout_feet is not None:
            self.layout_error = self.layout_map @ (self.local_feet - self.layout_feet).ravel()
            self.layout_jac = self.with_center_columns(self.layout_map @ foot_jac)
        feet = np.array(world_feet)
        self.feet = np.concatenate([feet, (self.turn.apply(feet[0]) + self.translation)[None]])
        rows = sparse.block_diag(jac, format='csr')
        end = sparse.kron(np.eye(4), self.turn.as_matrix()) @ rows[:12]
        self.jac = self.with_center_columns(sparse.vstack([rows, end]))
        self.clear = np.array(clear)
        self.clear_jac = self.with_center_columns(sparse.block_diag(clear_jac))
        self.last_x = x.copy()

    @staticmethod
    def with_center_columns(matrix):
        return sparse.hstack([matrix, sparse.csr_matrix((matrix.shape[0], 12))], format='csr')

    def initial_guess(self, warm_pose=None):
        x = np.zeros(self.n * 18 + 12)
        if warm_pose is not None:
            offsets = x[:-12].reshape(self.n, 18)
            offsets[:, :3] = self.base.inv().apply(warm_pose[:-1, :3] - self.seed[:, :3])
            offsets[:, 3:6] = (self.base.inv() * rotation(warm_pose[:-1, 3:7])).as_rotvec()
            offsets[:, 6:] = warm_pose[:-1, 7:] - self.seed[:, 7:]
        self.evaluate(x)
        x[-12:] = (self.local_feet - self.relative).mean(axis=0).ravel()
        return x

    def metrics(self, x, vmax):
        self.evaluate(x)
        speed = (self.diff @ self.poses[:, 7:]) / self.dt
        slip = np.linalg.norm(np.diff(self.feet[:, :, :2], axis=0), axis=-1)[self.pairs]
        metrics = dict(peak_velocity_fraction=float(np.max(abs(speed) / vmax)),
                    max_stance_step_slip_m=float(slip.max(initial=0)),
                    max_stance_height_error_m=float(np.max(abs(self.feet[self.stance, 2]), initial=0)),
                    min_ground_height_m=float(min(self.clear.min(), self.feet[:, :, 2].min())),
                    relative_foot_rms_m=float(np.sqrt(np.mean(np.sum(self.tracking_error**2, axis=-1)))))
        if self.layout_feet is not None:
            metrics['foot_pair_rms_m'] = float(np.sqrt(np.mean(np.sum(self.layout_error.reshape(-1, 3)**2, axis=1))))
        return metrics

    def knee_rms_deg(self, x, knee_motion):
        self.evaluate(x)
        angles = self.poses[:, 7 + self.knee_indices]
        error = angles - angles.mean(axis=0) - knee_motion
        return float(np.rad2deg(np.sqrt(np.mean(error**2))))

    def solve(self, vmax, initial, knee_weight=0., knee_motion=None, max_iterations=350, layout_weight=0.):
        shape = len(initial)
        # 约束算子选取支撑帧的 z 和连续支撑帧间的 xy，跨周期也参与。
        ids = np.arange((self.n + 1)*12).reshape(-1, 4, 3)
        identity = sparse.eye(ids.size, format='csr')
        ground = identity[ids[:-1, :, 2][self.stance[:-1]]]
        planted = identity[ids[1:, :, :2][self.pairs].ravel()] - identity[ids[:-1, :, :2][self.pairs].ravel()]
        locked = sparse.vstack([ground, planted], format='csr')
        swing = identity[ids[:-1, :, 2][~self.stance[:-1]]]
        def conditions(x):
            self.evaluate(x)
            f = self.feet.ravel()
            return np.r_[locked @ f, swing @ f, self.clear]
        def conditions_jac(x):
            self.evaluate(x)
            return sparse.vstack([locked @ self.jac, swing @ self.jac, self.clear_jac], format='csr')
        def zero_hess(x, multipliers):
            return sparse.csr_matrix((shape, shape))
        lower = np.zeros(locked.shape[0] + swing.shape[0] + self.n)
        upper = np.r_[np.zeros(locked.shape[0]), np.full(swing.shape[0]+self.n, np.inf)]
        geometry = NonlinearConstraint(conditions, lower, upper, jac=conditions_jac, hess=zero_hess)
        base_speed = ((self.diff @ self.seed[:, 7:]) / self.dt).ravel()
        limit = np.tile(vmax, self.n)
        speed = LinearConstraint(self.with_center_columns(self.speed_map), -limit-base_speed, limit-base_speed)
        # 机身沿原路径运动。关节仅约束实际角度的时间变化，零频姿态和四个中心均无先验。
        root_weights = np.tile([10]*3 + [2]*3 + [0]*12, self.n)
        smooth = self.fixed_map.multiply(np.tile([18]*3 + [4]*3 + [1]*12, self.n)[:, None])
        seed_angles = np.zeros((self.n, 18))
        seed_angles[:, 6:] = self.seed[:, 7:]
        seed_step = smooth @ seed_angles.ravel()
        smooth = self.with_center_columns(smooth)
        reg = sparse.diags(np.r_[root_weights**2, np.zeros(12)]) + smooth.T @ smooth
        linear = smooth.T @ seed_step
        constant = seed_step @ seed_step
        if knee_weight:
            # P 去掉每条腿的周期均值，四个关节的平均弯曲角由 middle 自由选择。
            projection = sparse.eye(self.n) - sparse.csr_matrix(np.full((self.n, self.n), 1/self.n))
            select_knees = np.eye(18)[6 + self.knee_indices]
            knee_map = self.with_center_columns(sparse.kron(projection, select_knees))
            seed_knees = self.seed[:, 7 + self.knee_indices]
            difference = (seed_knees - seed_knees.mean(axis=0) - knee_motion).ravel()
            reg = reg + knee_weight * (knee_map.T @ knee_map)
            linear = linear + knee_weight * (knee_map.T @ difference)
            constant += knee_weight * (difference @ difference)
        def objective(x):
            self.evaluate(x)
            r = self.tracking_error.ravel()
            value = .5*(x @ (reg @ x) + constant + 100*(r @ r)) + linear @ x
            gradient = reg @ x + linear + 100*self.tracking_jac.T @ r
            if layout_weight:
                e = self.layout_error
                value += 0.5 * layout_weight * (e @ e)
                gradient += layout_weight * (self.layout_jac.T @ e)
            return value, gradient
        # 全足对耦合时给迭代步加阻尼，避免在自由平移方向上迈过大的步；目标函数不变。
        damping = 0.5 * sparse.eye(shape, format='csr') if layout_weight else None
        def gauss_newton(x):
            self.evaluate(x)
            j = self.tracking_jac
            hess = reg + 100*(j.T @ j)
            if layout_weight:
                hess += layout_weight * (self.layout_jac.T @ self.layout_jac) + damping
            return hess
        lo, hi = self.model.jnt_range[self.jids].T
        lower = np.column_stack([np.full((self.n, 6), -np.inf), lo-self.seed[:, 7:]])
        upper = np.column_stack([np.full((self.n, 6), np.inf), hi-self.seed[:, 7:]])
        bounds = Bounds(np.r_[lower.ravel(), np.full(12, -np.inf)], np.r_[upper.ravel(), np.full(12, np.inf)])
        def minimize_from(start):
            return minimize(objective, start, jac=True, hess=gauss_newton, method='trust-constr',
                          constraints=[speed, geometry], bounds=bounds,
                          options=dict(gtol=2e-5, maxiter=max_iterations, sparse_jacobian=True,
                                       initial_barrier_parameter=1e-4, initial_barrier_tolerance=1e-4))
        result = minimize_from(initial)
        if not result.success and np.any(initial[:-12]):
            print('已有轨迹初值未收敛，改用原机身参考与站姿关节角重新初始化。', flush=True)
            result = minimize_from(self.initial_guess())
        if not result.success or result.constr_violation > 2e-6:
            raise RuntimeError(f'全身优化未收敛：{result.message}，约束误差 {result.constr_violation:.3g}，最优性 {result.optimality:.3g}')
        self.evaluate(result.x)
        return result


def add_solver_args(parser):
    parser.add_argument('--layout-weight', type=float, default=0., help='逐帧跟踪机身坐标系下六个足对的三维向量，误差单位 m')
    parser.add_argument('--max-iterations', type=int, default=350, help='每次轨迹优化的最大迭代次数')
    parser.add_argument('--knee-weight', type=float, default=0., help='四膝周期内相对屈伸角的软跟踪权重（rad²）')
    parser.add_argument('--velocity-scale', type=float, default=1., help='各 URDF 关节速度限值的比例')
    parser.add_argument('--contact-height', type=float, default=.003, help='按映射后目标脚底高度推断支撑，单位 m')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--motion', type=Path, default=DEFAULT_OUTPUT.with_name('go2_canter')/'motion.npz')
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    add_solver_args(parser)
    args = parser.parse_args()
    if args.output.resolve() == args.motion.resolve().parent:
        parser.error('输出必须与输入参考分开')
    clip = json.loads(args.motion.with_name('clip.json').read_text())
    with np.load(args.motion, allow_pickle=False) as data:
        if data['joint_names'].tolist() != list(JOINTS) or clip['format'] != 'middle_motion_v1':
            raise ValueError('输入参考格式或关节顺序不匹配')
        seed, times = data['qpos'], data['times']
        actual_seed = data['actual_feet']
        if 'root_reference' in data and data['phase_height'].shape == (len(times), 4):
            relative, heights = data['relative_feet_body'], data['phase_height']
            root_ref = data['root_reference']
        else:
            # 旧格式含固定站姿目标，部分旧导出也仅保留末帧 phase_height。由源轨迹恢复。
            source = ROOT / clip['source']
            if hashlib.sha256(source.read_bytes()).hexdigest() != clip['source_sha256']:
                raise ValueError('Go2 原始轨迹与历史参考的来源哈希不一致')
            start, end = clip['source_frames']
            frames = np.load(source, allow_pickle=False)[start:end].astype(float)
            pos, rot, local, bottom, _, _ = source_cycle(frames)
            scale = clip['morphology_scale']
            relative = relative_foot_motion(local, scale, clip['stride_scale'], clip['lift_scale'])
            heights = scale * clip['lift_scale'] * np.maximum(bottom, 0)
            model = mujoco.MjModel.from_xml_path(str(OUTPUT))
            nominal = model.key_qpos[model.key('stand').id]
            root_ref = data['root_reference'] if 'root_reference' in data else body_reference(
                nominal, pos, rot, scale, clip['stride_scale'])
    export_cycle(seed, relative, heights, times, clip, args, actual_seed, root_ref)


def export_cycle(seed, relative, heights, times, clip, args, actual_seed=None, root_ref=None):
    if args.max_iterations < 1:
        raise ValueError('max-iterations 必须为正整数')
    if not 0 < args.velocity_scale <= 1 or not np.isfinite(args.contact_height) or args.contact_height < 0:
        raise ValueError('velocity-scale 应在 (0,1]，contact-height 应为非负有限数')
    if (len(times) < 4 or seed.shape != (len(times), 19) or relative.shape != (len(times), 4, 3)
            or heights.shape != (len(times), 4)):
        raise ValueError('预期一段完整周期，含重复的周期末帧')
    fps = float(clip['fps'])
    if not all(np.isfinite(a).all() for a in (seed, relative, heights, times, fps)) or fps <= 0 or times[0] != 0:
        raise ValueError('参考的帧率、时间或位姿无效')
    dt = 1/fps
    np.testing.assert_allclose(np.diff(times), dt)
    # 正则项跟踪 Go2 映射的根，而不是上一次求解修过的根。已有轨迹仅提供初始迭代点。
    reference = seed.copy()
    if root_ref is not None:
        reference[:, :7] = root_ref
    layout_weight = args.layout_weight
    knee_weight = args.knee_weight
    if not all(np.isfinite(w) and w >= 0 for w in (knee_weight, layout_weight)):
        raise ValueError('膝角和足对布局权重须为非负有限数')
    layout_feet = None
    if knee_weight or layout_weight:
        if args.output.resolve() == DEFAULT_OUTPUT.resolve():
            raise ValueError('对照版请用 --output 指定独立输出目录')
        source = ROOT / clip['source']
        if hashlib.sha256(source.read_bytes()).hexdigest() != clip['source_sha256']:
            raise ValueError('源轨迹哈希与参考不匹配')
        start, end = clip['source_frames']
        frames = np.load(source, allow_pickle=False)[start:end]
        if layout_weight:
            local = source_cycle(frames.astype(float))[2]
            layout_feet = (local[:-1] @ np.asarray(clip['axis_mapping']).T) * clip['morphology_scale']
            if layout_feet.shape != relative[:-1].shape or not np.isfinite(layout_feet).all():
                raise ValueError('Go2 足对布局与当前周期不匹配')
    cycle = Cycle(reference, relative, heights, clip['cycle_delta_yaw_rad'], dt, args.contact_height, layout_feet)
    if actual_seed is not None:
        for qp, expected in zip(seed, actual_seed, strict=True):
            cycle.data.qpos[:] = qp
            mujoco.mj_kinematics(cycle.model, cycle.data)
            np.testing.assert_allclose(cycle.data.site_xpos[cycle.sites], expected, atol=1e-6)
    endpoint = seed[0].copy()
    endpoint[:3] = cycle.turn.apply(endpoint[:3]) + cycle.translation
    endpoint[3:7] = quaternion(cycle.turn * rotation(endpoint[3:7]))
    np.testing.assert_allclose(endpoint[7:], seed[-1, 7:], atol=1e-6)
    np.testing.assert_allclose(rotation(endpoint[3:7]).as_matrix(), rotation(seed[-1, 3:7]).as_matrix(), atol=1e-6)
    np.testing.assert_allclose(seed[0, 2], seed[-1, 2], atol=1e-7)
    urdf = ET.parse(SOURCE)
    vmax = np.array([float(urdf.find(f"./joint[@name='{name}']/limit").get('velocity')) for name in JOINTS])
    if not np.all(np.isfinite(vmax) & (vmax > 0)):
        raise ValueError('URDF 中的关节限速无效')
    knee_motion = None
    if knee_weight:
        # Go2 的 calf 负向屈膝；middle 当前站立/行走分支的 LOW 正向屈膝。
        knees = -cycle_joint_angles(frames)[:-1, 2::3]
        if knees.shape != (cycle.n, 4) or not np.isfinite(knees).all():
            raise ValueError('Go2 四膝角轨迹与当前周期不匹配')
        knee_motion = knees - knees.mean(axis=0)
    cap = vmax * args.velocity_scale
    initial = cycle.initial_guess(seed if actual_seed is not None else None)
    baseline = cycle.metrics(initial, cap)
    print(f'固定 {cycle.n} 个时间间隔，每足支撑帧数 {cycle.stance[:-1].sum(0)}，开始优化…', flush=True)
    if knee_weight:
        baseline['relative_knee_rms_deg'] = cycle.knee_rms_deg(initial, knee_motion)
    result = cycle.solve(cap, initial, knee_weight, knee_motion, args.max_iterations, layout_weight)
    optimized = cycle.metrics(result.x, cap)
    if knee_weight:
        optimized['relative_knee_rms_deg'] = cycle.knee_rms_deg(result.x, knee_motion)
    poses = cycle.poses
    def shift(qp, inverse=False):
        out = qp.copy()
        if inverse:
            out[:3] = cycle.turn.inv().apply(qp[:3] - cycle.translation)
            out[3:7] = quaternion(cycle.turn.inv() * rotation(qp[3:7]))
        else:
            out[:3] = cycle.turn.apply(qp[:3]) + cycle.translation
            out[3:7] = quaternion(cycle.turn * rotation(qp[3:7]))
        return out
    poses = np.vstack([poses, shift(poses[0])])
    targets = np.stack([rotation(qp[3:7]).apply(cycle.centers + displacement) + qp[:3]
                        for qp, displacement in zip(poses, relative, strict=True)])
    targets[:, :, 2] -= cycle.radii
    padded = np.vstack([shift(poses[-2], True), poses, shift(poses[1])])
    velocities = np.zeros((len(poses), cycle.model.nv))
    soles, lowest = [], []
    for i, qp in enumerate(poses):
        mujoco.mj_differentiatePos(cycle.model, velocities[i], 2*dt, padded[i], padded[i+2])
        cycle.data.qpos[:] = qp
        mujoco.mj_kinematics(cycle.model, cycle.data)
        soles.append(cycle.data.site_xpos[cycle.sites].copy())
        frame_heights = cycle.feet[i, :, 2].copy()
        for leg, name in enumerate(LEGS):
            gid = cycle.model.geom(f'{name}_LOW_collision').id
            vertices = next(v for g, v in cycle.meshes if g == gid)
            z = vertices @ cycle.data.geom_xmat[gid].reshape(3, 3)[2] + cycle.data.geom_xpos[gid, 2]
            frame_heights[leg] = min(frame_heights[leg], z.min())
        lowest.append(frame_heights)
    report = {k: clip[k] for k in ('format','source','source_sha256','source_frames','source_clip','fps','frames',
                                    'duration_seconds','joint_names','morphology_scale','stride_scale','lift_scale',
                                    'axis_mapping','cycle_delta_yaw_rad')}
    report.update(model_sha256=hashlib.sha256(OUTPUT.read_bytes()).hexdigest(),
                  center_mode='optimized_body_frame', foot_centers_body_m=cycle.centers.tolist(),
                  cycle_delta_xy_m=(poses[-1, :2]-poses[0, :2]).tolist(), joint_cycle_gap_rad=0.,
                  contact_height_m=args.contact_height, velocity_scale=args.velocity_scale,
                  urdf_velocity_limits_rad_s=vmax.tolist(), solver_iterations=result.nit,
                  before=baseline, after=optimized)
    if knee_weight:
        report['knee_tracking'] = dict(weight=knee_weight, mode='cycle_centered_joint_angle',
                                       go2_to_middle_sign=[-1]*4, leg_order=list(LEGS))
    if layout_weight:
        report['foot_layout_tracking'] = dict(weight=layout_weight, mode='all_six_body_frame_pair_vectors',
                                              scale=clip['morphology_scale'], leg_order=list(LEGS))
    if actual_seed is not None:
        report['seed_sha256'] = hashlib.sha256(args.motion.read_bytes()).hexdigest()
    args.output.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(args.output/'motion.npz', qpos=poses, qvel=velocities, joint_names=np.array(JOINTS),
                        target_feet=targets, actual_feet=soles, foot_ground_height=lowest,
                        stance=cycle.stance, root_reference=reference[:, :7], relative_feet_body=relative, phase_height=heights,
                        times=times, fps=fps)
    (args.output/'clip.json').write_text(json.dumps(report, indent=2, ensure_ascii=False)+'\n')
    print(json.dumps({'before': baseline, 'after': optimized}, indent=2))
    print(args.output/'motion.npz')


if __name__ == '__main__':
    main()
