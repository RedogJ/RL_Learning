"""在给定接触时序下联合优化 middle 的全身姿态和足底力，支持侧翻与周期连续跳。"""
import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np
from scipy import sparse
from scipy.optimize import least_squares
from scipy.sparse.linalg import spsolve
from scipy.spatial import ConvexHull

from .build_model import JOINTS, LEGS, OUTPUT, SOURCE as MIDDLE_URDF
from .check_dynamics import DEFAULT, inspect, required_force
from .config import EnvCfg
from .reference import Motion
from .retarget import rotation, quaternion
from .vertical_vmc import VerticalLimits, com_positions, plan_vertical, inspect_vertical


class Sideflip:
    def __init__(self, source, flight_intervals, *, jump_fps=None, vertical_limits=None):
        self.motion = motion = Motion(source)
        with np.load(source, allow_pickle=False) as f:
            self.archive = dict(f)
        support = self.archive['stance']
        self.hip_seed = (motion.metadata.get('hip_mapping') == 'moving_four_pitch_pivots'
                         and motion.metadata.get('purpose') == 'virtual_leg_kinematic_preview'
                         and jump_fps is None)
        if self.hip_seed:
            support = self.archive['source_foot_bottom_z'] <= .003
        self.periodic_jump = jump_fps is not None
        self.control = EnvCfg()
        self.vertical_limits = vertical_limits
        if vertical_limits is not None and not self.periodic_jump:
            raise ValueError("竖直 VMC 限制需要连续跳模式 --jump-fps")
        if self.periodic_jump:
            if not 0 < jump_fps <= self.control.control_hz or not np.isfinite(jump_fps):
                raise ValueError('连续跳求解帧率应在 (0, 控制频率] 内')
            # 保证起跳和着地阶段四足均稳定支撑，避免后足过早离地将全部推进力压在前腿
            support = support.copy()
            support[0:6] = True
            support[18:31] = True
            support[42:56] = True
            support[67:] = True
            # 在较慢的物理时间轴上保留所有原始相位及逐足支撑切换。
            self.dt = 1 / jump_fps
            self.phase = np.arange(len(support))
        else:
            air = np.flatnonzero(~support.any(axis=1))
            if (len(air) < 3 or np.any(np.diff(air) != 1) or air[0] < 2 or air[-1] >= len(support)-2
                    or not support[support.any(axis=1)].all()):
                raise ValueError('需要四脚支撑、一次完整腾空、四脚落地的侧翻参考')
            if flight_intervals < 3:
                raise ValueError('腾空段至少需要三个时间间隔')
            self.dt = 1/motion.fps
            self.phase = np.r_[np.arange(air[0]), np.linspace(air[0], air[-1], flight_intervals+1),
                               np.arange(air[-1]+1, len(support))]
        self.output_stance = support[np.rint(self.phase).astype(int)]
        self.stance = self.output_stance
        self.seed = np.stack([motion.sample(float(i/motion.fps), loop=False)[0] for i in self.phase])
        if self.periodic_jump and vertical_limits is None:
            # 平滑起跳加速段机身高度，避免竖直加速度和地反力突刺
            for s, e in [(1, 5), (25, 30), (50, 55)]:
                self.smooth_takeoff_z(s, e)
        self.vmc_z = self.vmc_force_bw = None
        if vertical_limits is not None:
            planner_model = mujoco.MjModel.from_xml_path(str(OUTPUT))
            self.vmc_z, self.vmc_force_bw = plan_vertical(
                planner_model, self.seed, self.output_stance, self.dt, vertical_limits)
            self.seed[:, 2] += self.vmc_z-com_positions(planner_model, self.seed)[:, 2]
            print(f'竖直 VMC 规划：总支撑力峰值 {max(self.vmc_force_bw):.3f} BW，'
                  f'上限 {vertical_limits.max_force_bw:.3f} BW', flush=True)
        self.output_seed = self.seed.copy()
        if self.periodic_jump:
            self.seed = np.vstack([self.seed, self.next_cycle(self.seed[1])])
            self.stance = np.vstack([self.stance, self.stance[1]])
        self.model = m = mujoco.MjModel.from_xml_path(str(OUTPUT))
        # 地面力是优化变量，此处只从 MuJoCo 提取惯性、偏置和被动力。
        m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT.value
        self.data = mujoco.MjData(m)
        self.feet = np.array([m.geom(f'{leg}_foot_sphere').id for leg in LEGS])
        self.sites = [m.site(f'{leg}_sole').id for leg in LEGS]
        self.limits = m.actuator_ctrlrange[:, 1]
        if self.hip_seed:
            urdf = ET.parse(MIDDLE_URDF)
            self.vmax = np.array([float(urdf.find(f"./joint[@name='{j}']/limit").get('velocity')) for j in JOINTS])
        else:
            self.vmax = np.asarray(motion.metadata['urdf_velocity_limits_rad_s'])
        self.mu = np.maximum(m.geom_friction[self.feet, 0], m.geom('ground').friction[0])
        self.bounds = m.jnt_range[[m.joint(j).id for j in JOINTS]]
        self.knee_indices = np.array([i for i, j in enumerate(JOINTS) if j.endswith('_LOW_joint')])
        self.meshes = {}
        for g in range(m.ngeom):
            if m.geom_contype[g] and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mid = m.geom_dataid[g]
                start, count = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
                vertices = m.mesh_vert[start:start+count].astype(float)
                self.meshes[g] = vertices[ConvexHull(vertices).vertices]
        self.planted = []
        for q in self.seed:
            self.data.qpos[:] = q
            mujoco.mj_kinematics(m, self.data)
            self.planted.append(self.bottom())
        self.planted = np.array(self.planted)
        if self.hip_seed:
            self.fit_sideflip_stance()
        if self.periodic_jump:
            # 支撑段足端严格锁在着地位置与地平面，杜绝滑移和虚空支撑
            for s, e in [(0, 6), (18, 31), (42, 56), (67, len(self.seed))]:
                p_base = self.planted[s].copy()
                p_base[:, 2] = 0.0
                for k in range(s, min(e, len(self.planted))):
                    self.planted[k] = p_base
        self.ranges = (np.r_[np.full(3, .08), np.full(3, .5), np.full(12, .6)]
                       if self.periodic_jump else np.r_[np.full(3, .06), np.full(3, .4), np.full(12, .35)])
        self.offset = np.r_[0, np.cumsum([18+3*s.sum() for s in self.stance[1:-1]])]

    def fit_sideflip_stance(self):
        """Plant all four feet before takeoff and after landing, including the fixed end nodes."""
        air = np.flatnonzero(~self.stance.any(axis=1))
        self.planted[:air[0]] = self.planted[0]
        self.planted[air[-1]+1:] = self.planted[-1]
        self.planted[:, :, 2] = 0.

        def residual(x, pose, footprint):
            self.data.qpos[:] = pose
            self.data.qpos[2] += x[0]
            self.data.qpos[7:] = x[1:]
            mujoco.mj_kinematics(self.model, self.data)
            return np.r_[((self.bottom()-footprint)/.00002).ravel(),
                         x[0]/.02, (x[1:]-pose[7:])/.3]

        bounds = np.r_[-np.inf,self.bounds[:,0]], np.r_[np.inf,self.bounds[:,1]]
        for k in np.flatnonzero(self.stance.any(axis=1)):
            pose = self.seed[k].copy()
            result = least_squares(residual, np.r_[0.,pose[7:]], bounds=bounds,
                                   args=(pose, self.planted[k]))
            if not result.success:
                raise RuntimeError(f'第 {k} 帧支撑脚初始化失败：{result.message}')
            self.seed[k,2] += result.x[0]
            self.seed[k,7:] = result.x[1:]

    def smooth_takeoff_z(self, start, end):
        n = end - start + 1
        t = np.arange(n) * self.dt
        T = (n - 1) * self.dt
        z0 = self.seed[start, 2]
        z1 = self.seed[end, 2]
        v_liftoff = (self.seed[end+1, 2] - self.seed[end, 2]) / self.dt
        delta = z1 - z0
        vT = v_liftoff * T
        a = vT - 2 * delta
        b = 3 * delta - vT
        tau = t / T
        self.seed[start:end+1, 2] = a * tau**3 + b * tau**2 + z0

    def bottom(self):
        p = self.data.geom_xpos[self.feet].copy()
        p[:, 2] -= self.model.geom_size[self.feet, 0]
        return p

    def mesh_heights(self):
        return np.array([self.data.geom_xpos[g, 2] + np.min(v @ self.data.geom_xmat[g].reshape(3, 3)[2])
                         for g, v in self.meshes.items()])

    def next_cycle(self, pose):
        result = pose.copy()
        result[:3] = self.motion.delta_R.apply(pose[:3]) + self.motion.delta_translation
        result[3:7] = quaternion(self.motion.delta_R * rotation(pose[3:7]))
        return result

    def poses_for(self, x):
        poses = self.seed.copy()
        for k in range(1, len(poses)-1):
            i = self.offset[k-1]
            mujoco.mj_integratePos(self.model, poses[k], self.ranges*x[i:i+18], 1.)
        if self.periodic_jump:
            poses[-1] = self.next_cycle(poses[1])
        return poses

    def demand(self, q, f, k):
        d = self.data
        r = required_force(self.model, d, q, 1, self.dt)
        for gid, point, force in zip(self.feet[self.stance[k]], self.bottom()[self.stance[k]], f):
            jac = np.empty((3, 18))
            mujoco.mj_jac(self.model, d, jac, None, point, self.model.geom_bodyid[gid])
            r -= jac.T @ force
        return r

    def node(self, q, x, k, force):
        r = self.demand(q, force, k)
        bottom = self.bottom()
        gaps = self.mesh_heights()
        st = self.stance[k]
        # 留出干摩擦和摩擦锥内近似余量；各尺度是数值容差和跟踪尺度。
        motor_cap = .95*self.limits - self.model.dof_frictionloss[6:]
        angle = q[1, 7:]
        speed = (angle-q[0, 7:])/self.dt
        motor_scale = 0.01 * self.limits if self.periodic_jump else 0.02
        foot_plant_scale = .00005 if self.periodic_jump else .00002
        parts = [r[:3]/.06, r[3:6]/.016, np.maximum(abs(r[6:])-motor_cap, 0)/motor_scale,
                 (bottom[st]-self.planted[k, st]).ravel()/foot_plant_scale,
                 np.minimum(bottom[~st, 2], 0)/.00005, np.minimum(gaps, 0)/.00005,
                 np.minimum(force[:, 2], 0)/.05,
                 np.maximum(np.linalg.norm(force[:, :2], axis=1)-.94*self.mu[st]*force[:, 2], 0)/.05,
                 np.maximum(self.bounds[:, 0]-angle, 0)/.0001,
                 np.maximum(angle-self.bounds[:, 1], 0)/.0001,
                 np.maximum(abs(speed)-self.vmax, 0)/.01,
                 x[1], 3*(x[0]-2*x[1]+x[2]), .02*force.ravel()/10]
        if self.periodic_jump:
            # 强化惩罚膝关节负载，引导求解器调整姿态、由 12 Nm 髋关节提供主要俯仰与推进力
            knee_load = r[6:][self.knee_indices]
            parts.append(0.05 * (knee_load / 2.5))
            # 当前控制区间末端的参考目标，含跨周期的下一帧；电机无速度前馈。
            t = k*self.dt
            frac = ((np.floor(t*self.control.control_hz+1e-9)+1)/self.control.control_hz-t)/self.dt
            target = angle + frac*(q[2, 7:]-angle)
            pd_bounds = np.clip(target[:, None]+np.array([-1., 1.])*self.control.residual_scale,
                                self.bounds[:, :1], self.bounds[:, 1:])
            torque = self.control.kp*(pd_bounds-angle[:, None])-self.control.kd*self.data.qvel[6:, None]
            torque = np.clip(torque, -self.limits[:, None], self.limits[:, None])
            # 以 80% 的模型力矩上限求解，保留额外跟踪余量。
            dry = self.model.dof_frictionloss[6:]
            parts.extend([np.maximum(abs(r[6:])+dry-.80*self.limits, 0)/motor_scale,
                          np.maximum(torque[:, 0]-r[6:]+dry, 0)/motor_scale,
                          np.maximum(r[6:]-torque[:, 1]+dry, 0)/motor_scale])
        if self.vertical_limits is not None:
            # Fz = m(g+az_com)：约束整机质心，而非仅平滑 root 高度初值。
            # 全身动力学仍负责水平、角动量、逐足摩擦锥和电机约束。
            mujoco.mj_comPos(self.model, self.data)
            com_z = self.data.subtree_com[self.model.body('BODY').id, 2]
            weight = float(self.model.body_mass.sum())*(-self.model.opt.gravity[2])
            parts.extend([np.array([(com_z-self.vmc_z[k])/.00005]),
                          np.array([(force[:, 2].sum()-weight*self.vmc_force_bw[k])/.10])])
        return np.concatenate(parts)

    def evaluate(self, x, derivatives=False):
        poses = self.poses_for(x)
        out, blocks = [], []
        eps = 2e-6
        offsets = np.zeros((len(poses), 18))
        for k, i in enumerate(self.offset[:-1], 1):
            offsets[k] = x[i:i+18]
        if self.periodic_jump:
            offsets[-1] = offsets[1]
        for k in range(1, len(poses)-1):
            start, stop = self.offset[k-1:k+1]
            f = 10*x[start+18:stop].reshape(-1, 3)
            q = poses[k-1:k+2].copy()
            v = offsets[k-1:k+2].copy()
            r = self.node(q, v, k, f)
            out.append(r)
            if not derivatives:
                continue
            # 三帧差分只依赖相邻的两个姿态；力只影响本帧。
            cols, values = [], []
            for j in range(3):
                index = k-1+j
                wrapped = self.periodic_jump and index == len(poses)-1
                if wrapped:
                    index = 1
                if index == 0 or index == len(poses)-1:
                    continue
                base = q[j].copy()
                for h in range(18):
                    v[j, h] += eps
                    q[j] = self.seed[index]
                    mujoco.mj_integratePos(self.model, q[j], self.ranges*v[j], 1.)
                    if wrapped:
                        q[j] = self.next_cycle(q[j])
                    values.append((self.node(q, v, k, f)-r)/eps)
                    cols.append(self.offset[index-1]+h)
                    v[j, h] -= eps
                q[j] = base
            for h in range(f.size):
                f.flat[h] += 10*eps
                values.append((self.node(q, v, k, f)-r)/eps)
                cols.append(start+18+h)
                f.flat[h] -= 10*eps
            local = sparse.coo_matrix(np.asarray(values).T)
            blocks.append(sparse.csr_matrix((local.data, (local.row, np.asarray(cols)[local.col])),
                                            shape=(len(r), len(x))))
        residual = np.concatenate(out)
        return (residual, sparse.vstack(blocks, format='csr')) if derivatives else residual

    def solve(self):
        x = np.zeros(self.offset[-1])
        for k in range(1, len(self.seed)-1):
            st = self.stance[k]
            if st.any():
                a, b = self.offset[k-1:k+1]
                scale = self.vmc_force_bw[k] if self.vertical_limits is not None else 1.
                x[a+20:b:3] = scale*self.model.body_mass.sum()*9.81/(10*st.sum())
        # 连续跳固定接缝本身，两侧邻帧参与优化。侧翻沿用已验证的接缝邻帧。
        free = np.ones(len(x), dtype=bool)
        fixed = (self.offset[-2],) if self.periodic_jump else (self.offset[0], self.offset[-2])
        for i in fixed:
            free[i:i+18] = False
        damping = 1.
        for it in range(160 if self.periodic_jump else 60):
            r, j = self.evaluate(x, True)
            cost = r@r
            print(f'迭代 {it:2d}  加权残差平方和 {cost:.5g}', flush=True)
            j = j[:, free]
            system = j.T @ j
            grad = j.T @ r
            improved = False
            for _ in range(6):
                step = np.zeros_like(x)
                step[free] = spsolve((system + damping*sparse.eye(len(grad))).tocsc(), -grad)
                for alpha in (1., .5, .25, .125, .0625):
                    trial = x+alpha*step
                    rr = self.evaluate(trial)
                    if rr@rr < cost:
                        improved = True
                        break
                if improved:
                    break
                damping *= 10
            if not improved:
                break
            x = trial
            damping = max(.01, damping*.5) if alpha >= .5 else damping*2
            if cost-rr@rr < 1.e-5*(1+cost):
                break
        poses = self.poses_for(x)
        return poses[:-1] if self.periodic_jump else poses

    def write(self, poses, dest, source):
        motion = self.motion
        m, d = self.model, self.data
        # 使用相邻周期的真实位姿生成接缝速度。
        turn = rotation(poses[-1, 3:7])*rotation(poses[0, 3:7]).inv()
        translation = poses[-1, :3]-turn.apply(poses[0, :3])
        pre, post = poses[-2].copy(), poses[1].copy()
        pre[:3] = turn.inv().apply(pre[:3]-translation)
        pre[3:7] = quaternion(turn.inv()*rotation(pre[3:7]))
        post[:3] = turn.apply(post[:3])+translation
        post[3:7] = quaternion(turn*rotation(post[3:7]))
        padded = np.vstack([pre, poses, post])
        vel = np.empty((len(poses), m.nv))
        actual, low, ground = [], [], []
        for k, q in enumerate(poses):
            mujoco.mj_differentiatePos(m, vel[k], 2*self.dt, padded[k], padded[k+2])
            d.qpos[:] = q
            mujoco.mj_kinematics(m, d)
            actual.append(d.site_xpos[self.sites].copy())
            h = dict(zip(self.meshes, self.mesh_heights()))
            bottom = self.bottom()[:, 2]
            low.append(np.minimum(bottom, [h[m.geom(f'{leg}_LOW_collision').id] for leg in LEGS]))
            ground.append(min(bottom.min(), min(h.values())))
        def interp(values):
            return np.stack([np.interp(self.phase, np.arange(len(values)), v)
                             for v in values.reshape(len(values), -1).T], axis=1).reshape((-1, *values.shape[1:]))
        if self.hip_seed:
            local = interp(self.archive['layout_foot_targets_body'])
            centers = local[:-1].mean(axis=0)
            rel = local - centers
            phase_height = interp(self.archive['source_foot_bottom_z'])
        else:
            rel = interp(self.archive['relative_feet_body'])
            centers = np.array(motion.metadata['foot_centers_body_m'])
            phase_height = interp(self.archive['phase_height'])
        targets = np.stack([rotation(q[3:7]).apply(centers+r)+q[:3] for q, r in zip(poses, rel)])
        targets[:, :, 2] -= m.geom_size[self.feet, 0]
        times = np.arange(len(poses))*self.dt
        np.savez_compressed(dest/'motion.npz', qpos=poses, qvel=vel, joint_names=np.array(JOINTS),
                            times=times, fps=1/self.dt, target_feet=targets, actual_feet=actual,
                            foot_ground_height=low, stance=self.output_stance, relative_feet_body=rel,
                            phase_height=phase_height, root_reference=self.output_seed[:, :7])
        meta = {k:v for k,v in motion.metadata.items() if k not in ('before','after','solver_iterations')}
        meta.update(frames=len(times), fps=1/self.dt, duration_seconds=times[-1], seed_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                    dynamics_method='full_body_three_frame_collocation', original_frame_at_node=self.phase.tolist())
        if self.hip_seed:
            meta.update(purpose='hip_layout_sideflip_collocation', foot_centers_body_m=centers.tolist(),
                        urdf_velocity_limits_rad_s=self.vmax.tolist(), parent_reference=source.parent.name)
            for key in ('airborne_phases','max_speed_ratio','max_foot_layout_residual_mm','rms_foot_layout_residual_mm'):
                meta.pop(key, None)
        if self.vertical_limits is not None:
            report = inspect_vertical(m, poses, self.output_stance, self.dt, self.vertical_limits)
            meta['vertical_vmc'] = {key: report[key] for key in (
                'method', 'max_force_limit_bw', 'max_force_rate_limit_bw_s',
                'max_force_bw', 'max_force_rate_bw_s', 'passed')}
            (dest/'vertical_vmc.json').write_text(json.dumps(report, indent=2)+'\n')
            print(f"竖直 VMC 复核：峰值 {report['max_force_bw']:.4f} BW，"
                  f"变化率 {report['max_force_rate_bw_s']:.4f} BW/s，通过={report['passed']}", flush=True)
            if not report['passed']:
                raise RuntimeError('候选未通过竖直 VMC 支撑力与变化率检查')
        (dest/'clip.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False)+'\n')
        rows, _, seg = inspect(dest/'motion.npz', include_seam=True)
        bad = [(r['frame'], r['status']) for r in rows if r['status'] != 'ok']
        speed_ratio = np.max(abs(np.diff(poses[:, 7:], axis=0))/(self.dt*self.vmax))
        print(f'未通过帧 {bad}，最低碰撞几何 {min(ground):.6f} m，速度限值占比 {speed_ratio:.3f}', flush=True)
        for i, flight in enumerate(seg, 1):
            print(f'腾空 {i} 质心相对端点连线的高度 {flight["observed_rise"]:.4f} m，'
                  f'同时间自由弹道 {flight["ballistic_rise"]:.4f} m')
        if bad or min(ground) < -.0001 or speed_ratio > 1+1e-5 or np.any(
                (poses[:, 7:] < self.bounds[:, 0]-1e-5) | (poses[:, 7:] > self.bounds[:, 1]+1e-5)):
            raise RuntimeError('候选未通过离散动力学或几何检查')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--motion', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--flight-intervals', type=int, default=12, help='首末离地采样之间的时间间隔数')
    parser.add_argument('--jump-fps', type=float, help='连续跳模式：保留逐足接触相位，以指定帧率优化整段和循环接缝')
    parser.add_argument('--vmc-max-force-bw', type=float, help='整机竖直总支撑力上限，单位体重；启用 VMC 规划')
    parser.add_argument('--vmc-max-force-rate-bw-s', type=float, help='竖直总支撑力变化率上限，单位 BW/s')
    parser.add_argument('--continuous', action='store_true', help='用周期质心样条与帧间四足动力学约束重定向前跳')
    parser.add_argument('--continuous-iterations', type=int, default=120, help='连续前跳求解迭代上限')
    parser.add_argument('--continuous-initial', type=Path, help='从匹配的连续样条及逐足力开始续优化')
    parser.add_argument('--continuous-subdivisions', type=int, default=2, help='每个种子帧时间间隔的样条细分数')
    parser.add_argument('--continuous-flight-trim', type=int, default=1, help='每次腾空两端各让给支撑的种子帧数')
    parser.add_argument('--continuous-stride-scale', type=float, default=1., help='水平位移缩放，足间距保持原尺度')
    parser.add_argument('--continuous-workers', type=int, default=1, help='连续求解 CPU 进程数')
    parser.add_argument('--continuous-preserve-pose', action='store_true', help='按起落相位限制姿态偏差并保持各跳方向')
    parser.add_argument('--continuous-smoothness', type=float, default=0., help='连续前跳加速度变化率惩罚权重')
    parser.add_argument('--continuous-allow-draft', action='store_true', help='为回看保留未通过动力学验收的候选和报告')
    parser.add_argument('--continuous-hard-vmc', action='store_true', help='对整段样条施加严格的竖直支撑力和变化率限制')
    parser.add_argument('--continuous-motor-vmc', action='store_true',
                        help='用逐足雅可比、模型力矩限幅和浮动基动力学替代预设竖直力包络')
    parser.add_argument('--continuous-align-events', action='store_true',
                        help='起落节点的最低足底必须在地面，导出后复核窗口内外接触')
    parser.add_argument('--continuous-flight-shift', nargs=3, type=int, action='append', default=[],
                        metavar=('JUMP', 'LIFT_KNOTS', 'LAND_KNOTS'),
                        help='单独调整某跳的起落时刻（跳次从 1 开始，偏移单位为样条节点）')
    args = parser.parse_args()
    if (args.continuous_align_events or args.continuous_flight_shift) and not args.continuous_motor_vmc:
        parser.error('起落时刻选项需要 --continuous-motor-vmc')
    if args.continuous_initial and not args.continuous:
        parser.error('--continuous-initial 需要 --continuous')
    if args.continuous_motor_vmc:
        if not args.continuous or not args.continuous_preserve_pose:
            parser.error('电机 VMC 需要 --continuous 和 --continuous-preserve-pose')
        if (args.continuous_hard_vmc or args.vmc_max_force_bw is not None
                or args.vmc_max_force_rate_bw_s is not None):
            parser.error('电机 VMC 不接受预设竖直力或力变化率上限')
    if args.continuous and (args.jump_fps is None or min(args.continuous_iterations,
                            args.continuous_subdivisions, args.continuous_workers) < 1):
        parser.error('连续样条求解需要 --jump-fps、正的迭代次数、细分数和进程数')
    if (args.continuous_allow_draft or args.continuous_preserve_pose or args.continuous_smoothness
            or args.continuous_hard_vmc) and not args.continuous:
        parser.error('草稿、保姿态、平滑和严格 VMC 选项需要 --continuous')
    vertical_limits = None
    if (args.continuous and not args.continuous_motor_vmc) or args.vmc_max_force_bw is not None:
        if args.jump_fps is None:
            parser.error('竖直 VMC 需要 --jump-fps')
        force_cap = args.vmc_max_force_bw if args.vmc_max_force_bw is not None else 9.
        force_rate = args.vmc_max_force_rate_bw_s
        if force_rate is None:
            force_rate = 320. if args.continuous else 30.
        try:
            vertical_limits = VerticalLimits(force_cap, force_rate)
        except ValueError as exc:
            parser.error(str(exc))
    if args.jump_fps is not None and (args.motion is None or args.output is None):
        parser.error('连续跳模式需指定 --motion 和 --output')
    args.motion = args.motion or DEFAULT
    args.output = args.output or DEFAULT.parent.with_name('go2_sideflip_left_dynamics')
    if args.output.exists():
        parser.error('请选择尚不存在的独立输出目录')
    if args.continuous:
        from .optimize_jump import JumpRetarget

        legacy_limits = ({} if vertical_limits is None else
                         dict(force_cap=vertical_limits.max_force_bw, force_rate=vertical_limits.max_force_rate_bw_s))
        problem = JumpRetarget(args.motion, args.jump_fps, flight_trim=args.continuous_flight_trim,
                               subdivisions=args.continuous_subdivisions, stride_scale=args.continuous_stride_scale,
                               preserve_pose=args.continuous_preserve_pose, smoothness=args.continuous_smoothness,
                               hard_vmc=args.continuous_hard_vmc, motor_vmc=args.continuous_motor_vmc,
                               align_events=args.continuous_align_events,
                               flight_shifts=args.continuous_flight_shift, **legacy_limits)
        initial = problem.warm_start(args.continuous_initial, args.motion) if args.continuous_initial else None
        solution = problem.solve(args.continuous_iterations, initial=initial, workers=args.continuous_workers)
    else:
        problem = Sideflip(args.motion, args.flight_intervals, jump_fps=args.jump_fps, vertical_limits=vertical_limits)
        solution = (problem.solve(),)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as staging:
        dest = Path(staging)/'reference'
        dest.mkdir()
        write_options = dict(allow_draft=args.continuous_allow_draft) if args.continuous else {}
        problem.write(*solution, dest, args.motion, **write_options)
        dest.rename(args.output)
    print(args.output/'motion.npz')


if __name__ == '__main__':
    main()
