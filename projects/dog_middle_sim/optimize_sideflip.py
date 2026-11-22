"""在固定接触顺序下调整 middle 侧翻的全身姿态、时序和足底力。"""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial import ConvexHull

from .build_model import JOINTS, LEGS, OUTPUT
from .check_dynamics import DEFAULT, inspect, required_force
from .reference import Motion
from .retarget import rotation, quaternion


class Sideflip:
    def __init__(self, source, flight_intervals):
        self.motion = motion = Motion(source)
        with np.load(source, allow_pickle=False) as f:
            self.archive = dict(f)
        support = self.archive['stance']
        air = np.flatnonzero(~support.any(axis=1))
        if (len(air) < 3 or np.any(np.diff(air) != 1) or air[0] < 2 or air[-1] >= len(support)-2
                or not support[support.any(axis=1)].all()):
            raise ValueError('需要四脚支撑、一次完整腾空、四脚落地的侧翻参考')
        if flight_intervals < 3:
            raise ValueError('腾空段至少需要三个时间间隔')
        self.dt = 1/motion.fps
        self.phase = np.r_[np.arange(air[0]), np.linspace(air[0], air[-1], flight_intervals+1),
                           np.arange(air[-1]+1, len(support))]
        self.air = np.arange(air[0], air[0]+flight_intervals+1)
        self.stance = support[np.rint(self.phase).astype(int)]
        self.seed = np.stack([motion.sample(float(i*self.dt), loop=False)[0] for i in self.phase])
        self.model = m = mujoco.MjModel.from_xml_path(str(OUTPUT))
        # 地面力是优化变量，此处只从 MuJoCo 提取惯性、偏置和被动力。
        m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT.value
        self.data = mujoco.MjData(m)
        self.feet = np.array([m.geom(f'{leg}_foot_sphere').id for leg in LEGS])
        self.sites = [m.site(f'{leg}_sole').id for leg in LEGS]
        self.limits = m.actuator_ctrlrange[:, 1]
        self.vmax = np.asarray(motion.metadata['urdf_velocity_limits_rad_s'])
        self.mu = np.maximum(m.geom_friction[self.feet, 0], m.geom('ground').friction[0])
        self.bounds = m.jnt_range[[m.joint(j).id for j in JOINTS]]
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
        self.ranges = np.r_[np.full(3, .06), np.full(3, .4), np.full(12, .35)]
        self.offset = np.r_[0, np.cumsum([18+3*s.sum() for s in self.stance[1:-1]])]

    def bottom(self):
        p = self.data.geom_xpos[self.feet].copy()
        p[:, 2] -= self.model.geom_size[self.feet, 0]
        return p

    def mesh_heights(self):
        return np.array([self.data.geom_xpos[g, 2] + np.min(v @ self.data.geom_xmat[g].reshape(3, 3)[2])
                         for g, v in self.meshes.items()])

    def poses_for(self, x):
        poses = self.seed.copy()
        for k in range(1, len(poses)-1):
            i = self.offset[k-1]
            mujoco.mj_integratePos(self.model, poses[k], self.ranges*x[i:i+18], 1.)
        return poses

    def demand(self, q, f, k):
        d = self.data
        r = required_force(self.model, d, q, 1, self.dt)
        for gid, point, force in zip(self.feet[self.stance[k]], self.bottom()[self.stance[k]], f, strict=True):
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
        parts = [r[:3]/.06, r[3:6]/.016, np.maximum(abs(r[6:])-motor_cap, 0)/.02,
                 (bottom[st]-self.planted[k, st]).ravel()/.00002,
                 np.minimum(bottom[~st, 2], 0)/.00005, np.minimum(gaps, 0)/.00005,
                 np.minimum(force[:, 2], 0)/.05,
                 np.maximum(np.linalg.norm(force[:, :2], axis=1)-.94*self.mu[st]*force[:, 2], 0)/.05,
                 np.maximum(self.bounds[:, 0]-angle, 0)/.0001,
                 np.maximum(angle-self.bounds[:, 1], 0)/.0001,
                 np.maximum(abs(speed)-self.vmax, 0)/.01,
                 x[1], 3*(x[0]-2*x[1]+x[2]), .02*force.ravel()/10]
        return np.concatenate(parts)

    def evaluate(self, x, derivatives=False):
        poses = self.poses_for(x)
        out, blocks = [], []
        eps = 2e-6
        offsets = np.zeros((len(poses), 18))
        for k, i in enumerate(self.offset[:-1], 1):
            offsets[k] = x[i:i+18]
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
                if index == 0 or index == len(poses)-1:
                    continue
                base = q[j].copy()
                for h in range(18):
                    v[j, h] += eps
                    q[j] = self.seed[index]
                    mujoco.mj_integratePos(self.model, q[j], self.ranges*v[j], 1.)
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
                x[a+20:b:3] = self.model.body_mass.sum()*9.81/(10*st.sum())
        # 接缝处的周期差分由前后两侧共同决定。冻结这两帧的位姿，保存已验证的接缝。
        free = np.ones(len(x), dtype=bool)
        for i in (self.offset[0], self.offset[-2]):
            free[i:i+18] = False
        damping = 1.
        for it in range(60):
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
        return self.poses_for(x)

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
            h = dict(zip(self.meshes, self.mesh_heights(), strict=True))
            bottom = self.bottom()[:, 2]
            low.append(np.minimum(bottom, [h[m.geom(f'{leg}_LOW_collision').id] for leg in LEGS]))
            ground.append(min(bottom.min(), min(h.values())))
        def interp(values):
            return np.stack([np.interp(self.phase, np.arange(len(values)), v)
                             for v in values.reshape(len(values), -1).T], axis=1).reshape((-1, *values.shape[1:]))
        rel = interp(self.archive['relative_feet_body'])
        centers = np.array(motion.metadata['foot_centers_body_m'])
        targets = np.stack([rotation(q[3:7]).apply(centers+r)+q[:3] for q, r in zip(poses, rel, strict=True)])
        targets[:, :, 2] -= m.geom_size[self.feet, 0]
        times = np.arange(len(poses))*self.dt
        np.savez_compressed(dest/'motion.npz', qpos=poses, qvel=vel, joint_names=np.array(JOINTS),
                            times=times, fps=motion.fps, target_feet=targets, actual_feet=actual,
                            foot_ground_height=low, stance=self.stance, relative_feet_body=rel,
                            phase_height=interp(self.archive['phase_height']), root_reference=self.seed[:, :7])
        meta = {k:v for k,v in motion.metadata.items() if k not in ('before','after','solver_iterations')}
        meta.update(frames=len(times), duration_seconds=times[-1], seed_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                    dynamics_method='full_body_three_frame_collocation', original_frame_at_node=self.phase.tolist())
        (dest/'clip.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False)+'\n')
        rows, _, seg = inspect(dest/'motion.npz', include_seam=True)
        bad = [(r['frame'], r['status']) for r in rows if r['status'] != 'ok']
        speed_ratio = np.max(abs(np.diff(poses[:, 7:], axis=0))/(self.dt*self.vmax))
        print(f'未通过帧 {bad}，最低碰撞几何 {min(ground):.6f} m，速度限值占比 {speed_ratio:.3f}，'
              f'弹道高度 {seg[0]["observed_rise"]:.4f}/{seg[0]["ballistic_rise"]:.4f} m', flush=True)
        if bad or min(ground) < -.0001 or speed_ratio > 1+1e-5 or np.any(
                (poses[:, 7:] < self.bounds[:, 0]-1e-5) | (poses[:, 7:] > self.bounds[:, 1]+1e-5)):
            raise RuntimeError('候选未通过离散动力学或几何检查')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--motion', type=Path, default=DEFAULT)
    parser.add_argument('--output', type=Path, default=DEFAULT.parent.with_name('go2_sideflip_left_dynamics'))
    parser.add_argument('--flight-intervals', type=int, default=12, help='首末离地采样之间的时间间隔数')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('请选择尚不存在的独立输出目录')
    problem = Sideflip(args.motion, args.flight_intervals)
    poses = problem.solve()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as staging:
        dest = Path(staging)/'reference'
        dest.mkdir()
        problem.write(poses, dest, args.motion)
        dest.rename(args.output)
    print(args.output/'motion.npz')


if __name__ == '__main__':
    main()
