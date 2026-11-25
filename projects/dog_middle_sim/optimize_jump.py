"""Optimize the forward-jump retarget with continuous position, velocity and contact force."""
import hashlib
import json
import multiprocessing
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy import linalg, sparse
from scipy.interpolate import PchipInterpolator
from scipy.sparse.linalg import spsolve

from .build_model import JOINTS, LEGS, OUTPUT, SOURCE
from .reference import Motion, rotation
from .jump_spline import JumpSpline
from .vertical_vmc import SplineVerticalPlan, VerticalLimits, inspect_spline_vertical


_WORKER_PROBLEM = None
_BODY_POSE_LIMIT_DEG = 5.
_JOINT_POSE_LIMIT_DEG = 8.
_FLIGHT_XY_LIMIT_M = 1e-6
_JERK_SCALE = np.r_[np.full(3, 1000.), np.full(3, 2500.), np.full(12, 2500.)]
# Foot spheres and the horizontal ground in middle.xml have zero contact margin.
_CONTACT_SOFT_MARGIN_M = 1e-5
_CONTACT_GAP_TOL_M = 1e-6
_CONTACT_FORCE_TOL_N = .10


def _evaluate_block(args):
    return _WORKER_PROBLEM.evaluate_block(*args)


class JumpRetarget:
    def __init__(self, source, fps, force_cap=None, force_rate=None, flight_trim=1, subdivisions=1,
                 stride_scale=1., *, preserve_pose=False, smoothness=0., hard_vmc=False, motor_vmc=False,
                 align_events=False, flight_shifts=()):
        self.motion = Motion(source)
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError('帧率必须为正')
        if motor_vmc:
            if hard_vmc or not preserve_pose or force_cap is not None or force_rate is not None:
                raise ValueError('电机 VMC 需要保留源姿态和方向，且不使用预设竖直包络')
        else:
            force_cap = 9. if force_cap is None else force_cap
            force_rate = 320. if force_rate is None else force_rate
            if not np.isfinite([force_cap, force_rate]).all() or min(force_cap, force_rate) <= 0:
                raise ValueError('支撑力上限和变化率必须为正')
        if subdivisions < 1 or flight_trim < 0:
            raise ValueError('样条细分数必须为正，腾空缩短帧数不能为负')
        self.dt = 1 / (fps*subdivisions)
        self.flight_trim = flight_trim
        if not np.isfinite(stride_scale) or stride_scale <= 0:
            raise ValueError('水平位移缩放必须为正')
        self.stride_scale = stride_scale
        self.preserve_pose = preserve_pose
        if not np.isfinite(smoothness) or smoothness < 0:
            raise ValueError('平滑权重必须是有限非负数')
        self.smoothness = smoothness
        self.force_cap = force_cap
        self.force_rate = force_rate
        self.hard_vmc = hard_vmc
        self.motor_vmc = motor_vmc
        self.align_events = align_events
        if (align_events or flight_shifts) and not motor_vmc:
            raise ValueError('起落接触对齐和时序调整需要电机 VMC')
        self.initialize_model()
        model = self.model
        translation = self.motion.delta_translation.copy()
        translation[:2] *= stride_scale
        self.spline = JumpSpline(model, self.motion.delta_yaw, translation)
        self.q_scale = np.r_[np.full(3, .08), np.full(3, .35), np.full(12, .5)]
        self.a_scale = self.q_scale / self.dt**2 * .1
        with np.load(source, allow_pickle=False) as archive:
            stance = archive['stance']
            if stance.dtype != np.bool_ or stance.shape != (len(self.motion.times), 4):
                raise ValueError('前跳参考需要每帧四足布尔支撑标记')
            support = stance[:-1].any(axis=1)
        air = np.flatnonzero(~support)
        self.flights = [(int(ids[0]-1), int(ids[-1]+1))
                        for ids in np.split(air, np.flatnonzero(np.diff(air) != 1) + 1) if len(ids)]
        original_flights = self.flights
        self.flights = [((a+flight_trim)*subdivisions, (b-flight_trim)*subdivisions)
                        for a, b in original_flights]
        shifts = {}
        for jump, lift, land in flight_shifts:
            if jump in shifts or not 1 <= jump <= len(self.flights):
                raise ValueError('起落时序调整需指定不重复的有效跳次（从 1 开始）')
            shifts[jump] = (lift, land)
        self.flights = [(a+shifts.get(i, (0, 0))[0], b+shifts.get(i, (0, 0))[1])
                        for i, (a, b) in enumerate(self.flights, 1)]
        self.flight_shifts = flight_shifts
        n = len(support)*subdivisions
        if (not self.flights or any(a < 1 or b >= n-1 or b-a < 3 for a, b in self.flights)
                or any(c-b < 3 for (_, b), (c, _) in zip(self.flights, self.flights[1:]))):
            raise ValueError('需要支撑起止完整、接缝处保持四足支撑的前跳周期')
        seed_times = np.arange(n) / (self.motion.fps*subdivisions)
        if preserve_pose:
            self.phase_times = np.r_[0., np.asarray(self.flights).ravel()*self.dt, n*self.dt]
            self.source_times = np.r_[0., np.asarray(original_flights).ravel()/self.motion.fps,
                                      self.motion.duration]
            self.source_phase = PchipInterpolator(self.phase_times, self.source_times)
            seed_times = self.source_phase(np.arange(n)*self.dt)
            # Leave a margin for cubic interpolation between nodes.
            self.pose_bound = np.deg2rad(np.r_[np.full(3, 1.5), np.full(12, 6.)])/self.q_scale[3:]
        self.seed = np.stack([self.spline.coordinates(self.motion.sample(t, loop=False)[0])
                              for t in seed_times])
        self.seed[:, 5] = np.unwrap(self.seed[:, 5])
        self.seed[:, :2] *= stride_scale
        if preserve_pose and any(np.linalg.norm(self.seed[b, :2]-self.seed[a, :2]) < 1e-6
                                 for a, b in self.flights):
            raise ValueError('保姿态前跳模式需要每段腾空有明确的水平前进方向')
        self.fixed_feet = np.zeros((n+1, 4, 3))
        self.anchor_node = np.full(n, -1, dtype=int)
        self.anchor_wrap = np.zeros(n, dtype=bool)
        self.interval_support = np.ones(n, dtype=bool)
        self.force_node = np.ones(n, dtype=bool)
        starts = [landing for _, landing in self.flights]
        ends = [takeoff for takeoff, _ in self.flights]
        for a, b in self.flights:
            self.interval_support[a:b] = False
            self.force_node[a:b+1] = False
        # The support that straddles the seam uses one world-space footprint per period.
        for start, end, (_, old_land) in zip(starts, ends[1:] + [n+ends[0]], original_flights):
            self.data.qpos[:] = self.motion.qpos[old_land]
            mujoco.mj_kinematics(model, self.data)
            anchor = self.bottom()
            # Move each entire footprint without scaling the spacing between feet.
            anchor[:, :2] += (stride_scale-1)*self.motion.qpos[old_land, :2]
            anchor[:, 2] = 0.
            for logical in range(start, end+1):
                self.anchor_node[logical % n] = start
                self.anchor_wrap[logical % n] = logical >= n
                self.fixed_feet[logical % n] = (anchor if logical < n else
                                                 self.spline.untransform_points(anchor))
        self.fixed_feet[-1] = self.spline.transform_points(self.fixed_feet[0])
        self.foot_support = np.zeros((n, 4), dtype=bool)
        for k in range(n):
            if not self.force_node[k]:
                continue
            self.foot_support[k, :2] = True
            self.foot_support[k, 2:] = True
            for takeoff, _ in self.flights:
                if 0 < takeoff - k <= 6:
                    self.data.qpos[:] = self.spline.pose(self.seed[k])
                    mujoco.mj_kinematics(self.model, self.data)
                    feet_z = self.bottom()[:, 2]
                    self.foot_support[k, 2:] = feet_z[2:] <= 0.005
        self.n = n
        self.force_slice = slice(36, 48)
        self.anchor_slice = slice(48, 56)
        self.width = 56
        self.samples = (0., .25, .5, .75)
        self.accel_map = self.spline.acceleration_map(self.n, self.dt)
        self.vertical_plan = None
        if self.hard_vmc:
            if abs(translation[2]) > 1e-9:
                raise ValueError('竖直 VMC 需要首尾质心高度一致的周期')
            az_per_z = self.accel_map[2::18, 2::18].toarray()
            self.vertical_plan = SplineVerticalPlan(az_per_z/(-model.opt.gravity[2]), self.dt,
                                                    self.force_node, VerticalLimits(force_cap, force_rate))
        # The same acceleration at both ends makes each air interval exactly
        # ballistic. Eliminate the flight COM coordinates instead of penalizing
        # the residual and allowing a fictitious flight force.
        air = np.flatnonzero(~self.force_node)
        if self.motor_vmc and abs(translation[2]) <= 1e-9:
            az_per_z = self.accel_map[2::18, 2::18].toarray()
            seed_plan = SplineVerticalPlan(az_per_z/(-model.opt.gravity[2]), self.dt,
                                           self.force_node, VerticalLimits(3.0, 60.0))
            self.seed[:, 2] = seed_plan.project(self.seed[:, 2], np.full(n, self.seed[:, 2].mean()))
        self.seed_acceleration = self.spline.accelerations(self.seed, self.dt)
        flight_coordinates = (air[:, None]*18 + np.arange(3)).ravel()
        self.dependent_coordinates = flight_coordinates
        self.spline_constraints = self.accel_map[flight_coordinates]
        self.spline_target = np.tile(self.model.opt.gravity, len(air)) - self.seed_acceleration.ravel()[flight_coordinates]
        if preserve_pose:
            # Preserve the two horizontal displacement components of each jump.
            # Eliminate one adjacent stance coordinate per component to enforce
            # them together with the ballistic constraints.
            takeoffs, landings = np.asarray(self.flights).T
            if not self.force_node[landings+1].all():
                raise ValueError('保姿态前跳模式需要每次落地后至少一个支撑力节点')
            axes = np.arange(2)
            start = (18*takeoffs[:, None] + axes).ravel()
            end = (18*landings[:, None] + axes).ravel()
            rows = np.arange(len(start))
            displacement = sparse.csr_matrix((np.r_[-np.ones(len(rows)), np.ones(len(rows))],
                                               (np.tile(rows, 2), np.r_[start, end])),
                                              shape=(len(rows), n*18))
            self.dependent_coordinates = np.r_[flight_coordinates, (end+18)]
            self.spline_constraints = sparse.vstack([self.spline_constraints, displacement], format='csr')
            # Constraints are expressed in offsets from the seed. A zero
            # displacement offset preserves the source flight vector.
            self.spline_target = np.r_[self.spline_target, np.zeros(len(rows))]
        if self.align_events:
            self.event_nodes = np.asarray(self.flights).ravel()
            self.event_stance_samples = {(a-1, .75) for a, _ in self.flights} | {(b, .25) for _, b in self.flights}
            self.spline_constraints = sparse.vstack([
                self.spline_constraints,
                sparse.csr_matrix((np.ones(len(self.event_nodes)), (np.arange(len(self.event_nodes)),
                                   18*self.event_nodes+2)), shape=(len(self.event_nodes), n*18))], format='csr')
            self.spline_target = np.r_[self.spline_target, np.zeros(len(self.event_nodes))]
            # With the vertical boundary positions specified, add one adjacent
            # stance height per boundary to satisfy the C² ballistic constraints.
            extra = np.asarray([(a-1, b+1) for a, b in self.flights]).ravel()
            self.dependent_coordinates = np.r_[self.dependent_coordinates, 18*extra+2]
        self.spline_factor = linalg.lu_factor(self.spline_constraints[:, self.dependent_coordinates].toarray())


    def initialize_model(self):
        self.model = model = mujoco.MjModel.from_xml_path(str(OUTPUT))
        model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT.value
        self.data = mujoco.MjData(model)
        self.mass = model.body_mass.sum()
        self.weight = -self.mass * model.opt.gravity[2]
        self.limits = model.actuator_ctrlrange[:, 1]
        if self.motor_vmc:
            urdf = ET.parse(SOURCE).getroot()
            self.speed = np.array([float(urdf.find(f"./joint[@name='{name}']/limit").get('velocity'))
                                   for name in JOINTS])
        else:
            self.speed = np.asarray(self.motion.metadata['urdf_velocity_limits_rad_s'])
        if self.speed.shape != (len(JOINTS),) or not np.all(np.isfinite(self.speed) & (self.speed > 0)):
            raise ValueError('无效的关节转速上限')
        self.bounds = model.jnt_range[[model.joint(j).id for j in JOINTS]]
        self.feet = np.array([model.geom(f'{leg}_foot_sphere').id for leg in LEGS])
        self.radii = model.geom_size[self.feet, 0]
        self.mu = np.maximum(model.geom_friction[self.feet, 0], model.geom('ground').friction[0])
        self.meshes = [(gid, model.mesh_vert[model.mesh_vertadr[mid]:model.mesh_vertadr[mid] + model.mesh_vertnum[mid]])
                       for gid, mid in enumerate(model.geom_dataid) if mid >= 0 and model.geom_contype[gid]]
        self.jac = np.empty((3, model.nv))
        self.inertial = np.empty(model.nv)

    @classmethod
    def inspect_export(cls, motion):
        if motion.com_spline is None:
            raise ValueError('需要导出的连续前跳参考')
        problem = cls.__new__(cls)
        problem.motion = motion
        problem.motor_vmc = motion.metadata.get('contact_force_model') == 'motor_jacobian'
        problem.align_events = bool(motion.metadata.get('align_contact_events', False))
        problem.initialize_model()
        problem.spline = motion.com_spline
        problem.dt = 1/motion.fps
        problem.n = len(motion.times)-1
        problem.flights = [tuple(interval) for interval in motion.metadata['flight_intervals']]
        problem.force_cap = motion.metadata.get('force_limit_bw')
        problem.force_rate = motion.metadata.get('force_rate_limit_bw_s')
        if not problem.motor_vmc and (problem.force_cap is None or problem.force_rate is None):
            raise ValueError('旧版连续参考缺少竖直包络参数')
        problem.hard_vmc = motion.metadata.get('hard_vertical_vmc', False)
        if problem.align_events and not problem.motor_vmc:
            raise ValueError('起落接触对齐需要电机 VMC 参考')
        if problem.motor_vmc and (problem.hard_vmc or problem.force_cap is not None or problem.force_rate is not None):
            raise ValueError('电机 VMC 参考不能同时声明预设竖直包络')
        problem.interval_support = np.ones(problem.n, dtype=bool)
        for takeoff, landing in problem.flights:
            if not 0 < takeoff < landing < problem.n:
                raise ValueError('无效的连续前跳腾空区间')
            problem.interval_support[takeoff:landing] = False
        with np.load(motion.path, allow_pickle=False) as archive:
            problem.fixed_feet = archive['stance_anchors']
            forces = archive['contact_forces']
        if (problem.fixed_feet.shape != (problem.n+1, 4, 3) or forces.shape != (problem.n, 4, 3)
                or not np.isfinite(problem.fixed_feet).all() or not np.isfinite(forces).all()):
            raise ValueError('无效的连续前跳接触数据')
        return problem.inspect(motion.spline_nodes[:-1], forces)

    def bottom(self):
        points = self.data.geom_xpos[self.feet].copy()
        points[:, 2] -= self.radii
        return points

    def event_height(self, coordinates):
        """COM z that puts the lowest foot sphere exactly on the ground."""
        q = coordinates.copy()
        q[2] = 0.
        self.data.qpos[:] = self.spline.pose(q)
        mujoco.mj_kinematics(self.model, self.data)
        return -float(self.bottom()[:, 2].min())

    def event_targets(self, values):
        if not self.align_events:
            return self.spline_target
        q = self.seed[self.event_nodes]
        poses = q + self.q_scale*values[self.event_nodes, :18]
        target = self.spline_target.copy()
        target[-len(q):] = [self.event_height(p)-z for p, z in zip(poses, q[:, 2])]
        return target

    def unpack(self, x):
        q = self.seed + self.q_scale * x[:, :18]
        a = self.a_scale * x[:, 18:36]
        f = self.project_force(x[:, self.force_slice].reshape(-1, 4, 3)*self.weight, a[:, :3],
                               getattr(self, 'foot_support', None))
        return q, a, f

    def project_force(self, force, com_acceleration, active_mask=None):
        target = self.mass*(com_acceleration - self.model.opt.gravity)
        if active_mask is None:
            return force + (target-force.sum(axis=-2))[..., None, :]/4
        force = np.where(active_mask[..., None], force, 0.)
        count = active_mask.sum(axis=-1, keepdims=True)
        shortfall = target - force.sum(axis=-2)
        delta = np.where(count > 0, shortfall / np.maximum(count, 1), 0.)
        return np.where(active_mask[..., None], force + delta[..., None, :], 0.)

    @staticmethod
    def contact_force_at_gap(force, gap):
        # Full capacity when touching or penetrating ground (gap <= 0).
        # Smooth cubic decay to zero when lifting off into air (gap > 0).
        t = np.clip(1. - gap/_CONTACT_SOFT_MARGIN_M, 0., 1.)
        return force*(t*t*(3.-2.*t))[:, None]

    def node(self, q, qd, qdd, force, anchor, contact_slack, need_contact=False,
             hard_motor_limits=False):
        d = self.data
        m = self.model
        pose, vel, acc = self.spline.state(q, qd, qdd)
        d.qpos[:] = pose
        d.qvel[:] = vel
        mujoco.mj_forward(m, d)
        mujoco.mj_mulM(m, d, self.inertial, acc)
        demand = self.inertial + d.qfrc_bias - d.qfrc_passive
        bottom = self.bottom()
        gap = bottom[:, 2]
        if anchor is not None:
            usable_force = self.contact_force_at_gap(force, gap-contact_slack)
            for gid, point, foot_force in zip(self.feet, bottom, usable_force):
                mujoco.mj_jac(m, d, self.jac, None, point, m.geom_bodyid[gid])
                demand -= self.jac.T @ foot_force
        torque = demand[6:]
        min_mesh = min(d.geom_xpos[g, 2] + np.min(vertices @ d.geom_xmat[g].reshape(3, 3)[2])
                       for g, vertices in self.meshes)
        parts = [demand[:3]/.18, demand[3:6]/.018,
                 np.maximum(np.abs(vel[6:]) - self.speed, 0)/.05,
                 np.maximum(self.bounds[:, 0]-pose[7:], 0)/.001,
                 np.maximum(pose[7:]-self.bounds[:, 1], 0)/.001,
                 np.array([min(min_mesh, 0.)/(.00004 if self.motor_vmc else .00015)])]
        motor_excess = np.abs(torque) + m.dof_frictionloss[6:] - self.limits
        if not hard_motor_limits:
            parts.append(np.maximum(motor_excess + .03*self.limits, 0)/.045)
        if need_contact:
            # One sample on the support side of each event must also touch.
            # Equality at the endpoint alone could still leave a grazing event.
            parts.append(np.array([max(gap.min(), 0.)/.00010]))
        if anchor is None:
            parts.append(np.minimum(gap, 0.)/.00015)
        else:
            load = np.clip(force[:, 2]/(.04*self.weight), 0., 1.)
            parts.extend([((bottom[:, :2]-anchor[:, :2])*load[:, None]).ravel()/.00022,
                          load*np.maximum(gap, 0.)/.00003,
                          np.minimum(gap+.00065, 0.)/.0001,
                          (force-usable_force).ravel()/_CONTACT_FORCE_TOL_N,
                          np.minimum(force[:, 2], 0.)/.15,
                          np.maximum(np.linalg.norm(force[:, :2], axis=1)-.98*self.mu*force[:, 2], 0.)/.15])
            if not self.motor_vmc:
                parts.append(np.array([max(force[:, 2].sum()-self.force_cap*self.weight, 0.)/.3]))
        residual = np.concatenate(parts)
        return (residual, motor_excess) if hard_motor_limits else residual

    def plant_position(self, k, adjustment):
        shift = np.zeros((4, 3))
        shift[:, :2] = .04*adjustment.reshape(4, 2)
        if self.anchor_wrap[k]:
            shift = shift @ self.spline.rotation
        return self.fixed_feet[k]+shift

    def interval(self, x, k, adjustment, contact_slack, hard_motor_limits=False):
        ids = np.array([k, (k+1) % self.n])
        q = self.seed[ids] + self.q_scale*x[:, :18]
        a = self.a_scale*x[:, 18:36]
        mask = None
        if hasattr(self, 'foot_support'):
            mask = np.stack([self.foot_support[k], self.foot_support[(k+1) % self.n]])
        f = self.project_force(self.weight*x[:, self.force_slice].reshape(2, 4, 3), a[:, :3], mask)
        if k == self.n-1:
            q[1] = self.spline.shift(q[1])
            a[1] = self.spline.rotate(a[1])
            f[1] = self.spline.transform_points(f[1], translate=False)
        stance = self.interval_support[k]
        at_contact = stance or self.interval_support[k-1]
        anchor = self.plant_position(k, adjustment) if at_contact else None
        force_change = (f[1, :, 2]-f[0, :, 2]).sum()
        parts = [x[0, :18]*.42, x[0, 18:36]*.022,
                 x[0, self.force_slice]*.020, x[0, self.anchor_slice]*.5]
        if not self.motor_vmc:
            parts.append(np.array([max(abs(force_change)-self.force_rate*self.weight*self.dt, 0.)/.4]))
        if self.preserve_pose:
            parts.append(x[0, 3:18]*3.)
        if self.smoothness:
            # Acceleration is linear on each cubic interval, including the
            # rotated interval at the periodic seam. Its slope is the jerk.
            parts.append(self.smoothness*(a[1]-a[0])/(self.dt*_JERK_SCALE))
        motor_excess = []
        for u in self.samples:
            frame = self.spline.cubic(q[0], q[1], a[0], a[1], self.dt, u)
            force = (1-u)*f[0]+u*f[1]
            need_contact = self.align_events and (k, u) in self.event_stance_samples
            node = self.node(*frame, force, anchor if u == 0. or stance else None, contact_slack,
                             need_contact, hard_motor_limits)
            if hard_motor_limits:
                node_residual, node_motor_excess = node
                motor_excess.append(node_motor_excess)
                parts.append(node_residual)
            else:
                parts.append(node)
        residual = np.concatenate(parts)
        return (residual, np.concatenate(motor_excess)) if hard_motor_limits else residual

    def evaluate_block(self, x, columns, start, stop, contact_slack, hard_motor_limits=False):
        residuals, matrices, motor_excesses, motor_matrices = [], [], [], []
        for k in range(start, stop):
            ids = np.array([k, (k+1) % self.n])
            local = x[ids].copy()
            anchor_node = self.anchor_node[k]
            adjustment = x[anchor_node, self.anchor_slice].copy() if anchor_node >= 0 else np.zeros(8)
            interval = self.interval(local, k, adjustment, contact_slack, hard_motor_limits)
            if hard_motor_limits:
                base, base_motor_excess = interval
                motor_excesses.append(base_motor_excess)
            else:
                base = interval
            residuals.append(base)
            if columns is None:
                continue
            derivatives, motor_derivatives, indices = [], [], []
            for j, i in enumerate(ids):
                for c in range(self.width):
                    col = columns[i, c]
                    if col < 0 or (j == 1 and (c >= 48 or (c >= 36 and not self.interval_support[k]))):
                        continue
                    step = 2e-6
                    local[j, c] += step
                    perturbed = self.interval(local, k, adjustment, contact_slack, hard_motor_limits)
                    if hard_motor_limits:
                        perturbed, perturbed_motor_excess = perturbed
                        motor_derivatives.append((perturbed_motor_excess-base_motor_excess)/step)
                    derivatives.append((perturbed-base)/step)
                    indices.append(col)
                    local[j, c] -= step
            if anchor_node >= 0:
                for index, col in enumerate(columns[anchor_node, self.anchor_slice]):
                    step = 2e-6
                    adjustment[index] += step
                    perturbed = self.interval(local, k, adjustment, contact_slack, hard_motor_limits)
                    if hard_motor_limits:
                        perturbed, perturbed_motor_excess = perturbed
                        motor_derivatives.append((perturbed_motor_excess-base_motor_excess)/step)
                    derivatives.append((perturbed-base)/step)
                    indices.append(col)
                    adjustment[index] -= step
            vals = sparse.coo_matrix(np.asarray(derivatives).T)
            matrices.append(sparse.csr_matrix((vals.data,(vals.row,np.asarray(indices)[vals.col])),
                                              shape=(len(base), int(columns.max()+1))))
            if hard_motor_limits:
                motor_vals = sparse.coo_matrix(np.asarray(motor_derivatives).T)
                motor_matrices.append(sparse.csr_matrix(
                    (motor_vals.data, (motor_vals.row, np.asarray(indices)[motor_vals.col])),
                    shape=(len(base_motor_excess), int(columns.max()+1))))
        result = np.concatenate(residuals)
        if columns is None:
            return (result, np.concatenate(motor_excesses)) if hard_motor_limits else result
        matrix = sparse.vstack(matrices, format='csr')
        if hard_motor_limits:
            return result, matrix, np.concatenate(motor_excesses), sparse.vstack(motor_matrices, format='csr')
        return result, matrix

    def solve(self, iterations, initial=None, workers=1):
        if workers == 1:
            return self._solve(iterations, initial)
        global _WORKER_PROBLEM
        _WORKER_PROBLEM = self
        try:
            # Each worker uses its own copy of MuJoCo's mutable scratch data.
            with multiprocessing.get_context('fork').Pool(workers) as pool:
                return self._solve(iterations, initial, pool, workers)
        finally:
            _WORKER_PROBLEM = None

    def _solve(self, iterations, initial, pool=None, workers=1):
        def evaluate(values, columns=None, *, contact_slack, hard_motor_limits=False,
                     multipliers=None, penalty=500., constraints_only=False):
            if pool is None or columns is None:
                result = self.evaluate_block(values, columns, 0, self.n, contact_slack, hard_motor_limits)
                if columns is None:
                    if hard_motor_limits:
                        residual, constraints = result
                        if constraints_only:
                            return constraints
                        augmented = np.maximum(multipliers + penalty*constraints, 0.)/np.sqrt(penalty)
                        return np.r_[residual, augmented]
                    return result
                if hard_motor_limits:
                    residual, jac, constraints, constraint_jac = result
                else:
                    return result
            else:
                boundaries = np.linspace(0, self.n, min(workers, self.n)+1, dtype=int)
                blocks = [(values, columns, start, stop, contact_slack, hard_motor_limits)
                          for start, stop in zip(boundaries, boundaries[1:])]
                results = pool.map(_evaluate_block, blocks)
                if hard_motor_limits:
                    residuals, matrices, constraints, constraint_matrices = zip(*results)
                    residual = np.concatenate(residuals)
                    jac = sparse.vstack(matrices, format='csr')
                    constraints = np.concatenate(constraints)
                    constraint_jac = sparse.vstack(constraint_matrices, format='csr')
                else:
                    residuals, matrices = zip(*results)
                    return np.concatenate(residuals), sparse.vstack(matrices, format='csr')
            if not hard_motor_limits:
                return result
            active = multipliers + penalty*constraints > 0.
            scale = np.sqrt(penalty)
            augmented = np.maximum(multipliers + penalty*constraints, 0.)/scale
            augmented_jac = sparse.diags(active.astype(float)*scale) @ constraint_jac
            return np.r_[residual, augmented], sparse.vstack([jac, augmented_jac], format='csr'), constraints

        x = np.zeros((self.n, self.width))
        for i in range(4):
            x[self.foot_support[:, i], 38 + 3*i] = 1.0 / np.maximum(self.foot_support.sum(axis=1, keepdims=True)[self.foot_support[:, i], 0], 1)
        if initial is not None:
            q, forces = initial
            x[:, :18] = (q-self.seed)/self.q_scale
            x[:, self.force_slice] = (forces.reshape(-1, 12)/self.weight) * np.repeat(self.foot_support, 3, axis=1)
        # Differentiate through the exact periodic acceleration solve. Its decaying
        # stencil is sparse to machine precision after removing tiny coefficients.
        free = np.ones_like(x, dtype=bool)
        free[:, self.force_slice] = np.repeat(self.foot_support, 3, axis=1)
        free[:, self.anchor_slice] = False
        free[[b for _, b in self.flights], self.anchor_slice] = True
        cols = np.full_like(x, -1, dtype=int)
        cols[free] = np.arange(free.sum())
        independent = free.copy()
        independent[:, 18:36] = False
        pos_cols = np.arange(self.n*18)
        dependent = self.dependent_coordinates
        is_dependent = np.isin(pos_cols, dependent)
        independent[:, :18] = ~is_dependent.reshape(self.n, 18)
        pos_free = pos_cols[~is_dependent]
        scale_from = np.tile(self.q_scale, self.n)
        scale_to = np.tile(self.a_scale, self.n)
        pos_chain = sparse.eye(len(pos_cols), format='lil')
        pos_chain[dependent, :] = 0.
        correction = -linalg.lu_solve(self.spline_factor, self.spline_constraints[:, pos_free].toarray())
        correction = correction * scale_from[pos_free] / scale_from[dependent, None]
        correction[np.abs(correction) < 1e-12] = 0.
        pos_chain[np.ix_(dependent, pos_free)] = correction
        pos_chain = pos_chain.tocoo()
        accel_chain = (self.accel_map.multiply(scale_from) @ pos_chain).multiply((1/scale_to)[:, None]).tocoo()
        ind_cols = np.full_like(x, -1, dtype=int)
        ind_cols[independent] = np.arange(independent.sum())
        control_rows = cols[:, 36:][independent[:, 36:]]
        control_cols = ind_cols[:, 36:][independent[:, 36:]]
        transform = sparse.csr_matrix((np.r_[pos_chain.data, accel_chain.data, np.ones(len(control_rows))],
                                      (np.r_[cols[:, :18].ravel()[pos_chain.row],
                                             cols[:, 18:36].ravel()[accel_chain.row], control_rows],
                                       np.r_[ind_cols[:, :18].ravel()[pos_chain.col],
                                             ind_cols[:, :18].ravel()[accel_chain.col], control_cols])),
                                      shape=(free.sum(), independent.sum()))

        if self.align_events:
            ne = len(self.event_nodes)
            event_rhs = np.eye(len(dependent))[:, -ne:]
            event_pose = np.zeros((len(pos_cols), ne))
            event_pose[dependent] = linalg.lu_solve(self.spline_factor, event_rhs)
            event_acc = self.accel_map @ event_pose
            geometry_transform = np.zeros((free.sum(), ne))
            geometry_transform[cols[:, :18].ravel()] = event_pose/scale_from[:, None]
            geometry_transform[cols[:, 18:36].ravel()] = event_acc/scale_to[:, None]
            geometry_transform = sparse.csr_matrix(geometry_transform)
            event_cols = ind_cols[self.event_nodes, 3:18].ravel()

        def adaptive_transform(values):
            if not self.align_events:
                return transform
            step = 2e-6
            derivatives = []
            for k in self.event_nodes:
                q = self.seed[k]+self.q_scale*values[k, :18]
                height = self.event_height(q)
                for j in range(3, 18):
                    trial = q.copy()
                    trial[j] += self.q_scale[j]*step
                    derivatives.append((self.event_height(trial)-height)/step)
            event_jac = sparse.csr_matrix((derivatives, (np.repeat(np.arange(ne), 15), event_cols)),
                                         shape=(ne, independent.sum()))
            return transform + geometry_transform @ event_jac

        def enforce_spline(values):
            dq = (values[:, :18]*self.q_scale).ravel()
            error = self.event_targets(values) - self.spline_constraints @ dq
            dq[dependent] += linalg.lu_solve(self.spline_factor, error)
            values[:, :18] = dq.reshape(self.n, 18)/self.q_scale
            acceleration = self.seed_acceleration + (self.accel_map @ dq).reshape(self.n, 18)
            values[:, 18:36] = acceleration/self.a_scale

        if self.preserve_pose:
            np.clip(x[:, 3:18], -self.pose_bound, self.pose_bound, out=x[:, 3:18])
            upper = np.full_like(x, np.inf)
            upper[:, 3:18] = self.pose_bound
            upper = upper[independent]
            # Distribute the initial COM correction smoothly across nodes.
            com_columns = (18*np.arange(self.n)[:, None]+np.arange(3)).ravel()
            constraint = self.spline_constraints[:, com_columns].toarray()
            scaling = np.linalg.norm(constraint, axis=1)
            com_offset = x[:, :3].ravel()*scale_from[com_columns]
            error = (self.event_targets(x)-constraint @ com_offset)/scaling
            constraint /= scaling[:, None]
            accel = .08**2*self.accel_map[com_columns][:, com_columns].toarray()
            metric = np.eye(len(com_columns)) + accel.T @ accel
            weighted = linalg.solve(metric, constraint.T, assume_a='pos')
            delta = weighted @ linalg.solve(constraint @ weighted, error, assume_a='pos')
            x[:, :3] = ((com_offset+delta)/scale_from[com_columns]).reshape(self.n, 3)
        enforce_spline(x)

        def enforce_vertical(values, start):
            if self.vertical_plan is not None:
                target = self.seed[:, 2]+self.q_scale[2]*values[:, 2]
                if self.vertical_plan.feasible(target):
                    return
                z = self.vertical_plan.project(target, start)
                values[:, 2] = (z-self.seed[:, 2])/self.q_scale[2]
                enforce_spline(values)
                z = self.seed[:, 2]+self.q_scale[2]*values[:, 2]
                if not self.vertical_plan.feasible(z):
                    raise ValueError('全身样条没有保持竖直 VMC 限制')

        if self.vertical_plan is not None:
            enforce_vertical(x, np.full(self.n, self.seed[:, 2].mean()))
            plan = inspect_spline_vertical(self.a_scale[2]*x[:, 20], self.dt,
                                           -self.model.opt.gravity[2], self.force_node,
                                           self.vertical_plan.limits)
            print('竖直 VMC 种子：'+json.dumps(plan, ensure_ascii=False), flush=True)
        # Start with a more forgiving contact merit function so a floating
        # seed can move toward ground instead of immediately losing all its
        # useful force gradients. The final stage and dense acceptance test
        # never use this slack.
        slacks = (.015, .005, .0015, .0004, 0.)[-min(iterations, 5):]
        relaxed_iters = iterations // (len(slacks)+2)
        budgets = [relaxed_iters]*(len(slacks)-1) + [iterations-relaxed_iters*(len(slacks)-1)]
        motor_multipliers = np.zeros(self.n*len(self.samples)*len(JOINTS))
        motor_penalty = 500.
        previous_motor_violation = np.inf
        for contact_slack, budget in zip(slacks, budgets):
            if budget == 0:
                continue
            hard_motor_limits = self.motor_vmc and contact_slack == 0.
            outer_count = min(10, budget) if hard_motor_limits else 1
            chunk_sizes = [budget//outer_count + (i < budget % outer_count) for i in range(outer_count)]
            for outer, chunk_size in enumerate(chunk_sizes):
                damping = 1.
                for it in range(chunk_size):
                    evaluation = evaluate(x, cols, contact_slack=contact_slack,
                                          hard_motor_limits=hard_motor_limits,
                                          multipliers=motor_multipliers, penalty=motor_penalty)
                    if hard_motor_limits:
                        residual, jac, current_motor_excess = evaluation
                    else:
                        residual, jac = evaluation
                    cost = residual @ residual
                    phase = f'增广约束 {outer+1}/{outer_count}' if hard_motor_limits else ''
                    print(f'连续动力学 接触松弛 {1000*contact_slack:g} mm  {phase} 迭代 {it:3d}  残差平方和 {cost:.5g}',
                          flush=True)
                    jac = jac @ adaptive_transform(x)
                    system = jac.T @ jac
                    gradient = jac.T @ residual
                    accepted = False
                    for _ in range(6):
                        normal = system+damping*sparse.eye(len(gradient), format='csr')
                        if self.preserve_pose:
                            current = x[independent]
                            active = (((current >= upper-1e-10) & (gradient < 0))
                                      | ((current <= -upper+1e-10) & (gradient > 0)))
                            step = np.zeros_like(gradient)
                            step[~active] = spsolve(normal[~active][:, ~active].tocsc(), -gradient[~active])
                        else:
                            step = spsolve(normal.tocsc(), -gradient)
                        for scale in (1., .5, .25, .125, .0625):
                            trial = x.copy()
                            trial[independent] += scale*step
                            if self.preserve_pose:
                                np.clip(trial[:, 3:18], -self.pose_bound, self.pose_bound, out=trial[:, 3:18])
                            enforce_spline(trial)
                            if self.vertical_plan is not None:
                                try:
                                    enforce_vertical(trial, self.seed[:, 2]+self.q_scale[2]*x[:, 2])
                                except ValueError:
                                    continue
                            res = evaluate(trial, contact_slack=contact_slack,
                                           hard_motor_limits=hard_motor_limits,
                                           multipliers=motor_multipliers, penalty=motor_penalty)
                            next_cost = res @ res
                            if hard_motor_limits:
                                trial_motor_excess = evaluate(
                                    trial, contact_slack=contact_slack, hard_motor_limits=True,
                                    constraints_only=True)
                                current_violation = np.linalg.norm(np.maximum(current_motor_excess, 0.))
                                trial_violation = np.linalg.norm(np.maximum(trial_motor_excess, 0.))
                                currently_feasible = current_motor_excess.max(initial=0.) <= 1e-6
                                acceptable_constraints = (
                                    trial_motor_excess.max(initial=0.) <= 1e-6 if currently_feasible
                                    else trial_violation < current_violation*(1.-1e-6))
                                accepted = acceptable_constraints and next_cost < cost
                            else:
                                accepted = next_cost < cost
                            if accepted:
                                break
                        if accepted:
                            x = trial
                            damping = max(.012, damping*.5) if scale >= .5 else damping*2
                            if cost-next_cost < 2e-6*(1+cost):
                                break
                        else:
                            damping *= 10
                            break
                if hard_motor_limits:
                    motor_excess = evaluate(x, contact_slack=contact_slack, hard_motor_limits=True,
                                            constraints_only=True)
                    max_violation = max(0., float(motor_excess.max(initial=0.)))
                    motor_multipliers = np.maximum(motor_multipliers+motor_penalty*motor_excess, 0.)
                    print(f'电机力矩约束迭代点（非最终候选）：最大超限 {max_violation:.4f} N·m，'
                          f'增广系数 {motor_penalty:g}', flush=True)
                    if max_violation > max(.001, .75*previous_motor_violation):
                        motor_penalty = min(motor_penalty*5., 1e6)
                    previous_motor_violation = max_violation
        q, _, f = self.unpack(x)
        for k in np.flatnonzero(self.anchor_node >= 0):
            self.fixed_feet[k] = self.plant_position(k, x[self.anchor_node[k], self.anchor_slice])
        self.fixed_feet[-1] = self.spline.transform_points(self.fixed_feet[0])
        return q, f

    def inspect(self, coordinates, forces):
        """Validate the actual exported spline between the optimization samples."""
        if (coordinates.shape != (self.n, 18) or forces.shape != (self.n, 4, 3)
                or not np.isfinite(coordinates).all() or not np.isfinite(forces).all()):
            raise ValueError('连续前跳样条或接触力数据无效')
        m, d = self.model, self.data
        a = self.spline.accelerations(coordinates, self.dt)
        q = np.vstack([coordinates, self.spline.shift(coordinates[0])])
        a = np.vstack([a, self.spline.rotate(a[0])])
        f = np.concatenate([forces, self.spline.transform_points(forces[:1], translate=False)])
        peak_linear = peak_angular = peak_torque = peak_speed = peak_slip = 0.
        worst_motor = None
        peak_loaded_gap = 0.
        peak_detached_force = 0.
        worst_detached_foot = None
        peak_flight_accel = peak_flight_momentum_rate = peak_friction = peak_joint = 0.
        minimum_clearance = minimum_nonfoot_clearance = 0.
        jac = np.empty((3, m.nv))
        foot_z = f[:, :, 2].sum(axis=1)
        dense_samples = 33 if self.motor_vmc else 17
        grounded_force = np.zeros(self.n*(dense_samples-1)+1)
        foot_gap = np.empty((len(grounded_force), 4))
        for k in range(self.n):
            for u in np.linspace(0., 1., dense_samples):
                # The endpoint is also checked from the other interval with its contact set.
                state = self.spline.cubic(q[k], q[k+1], a[k], a[k+1], self.dt, u)
                pose, vel, acc = self.spline.state(*state)
                d.qpos[:] = pose
                d.qvel[:] = vel
                mujoco.mj_forward(m, d)
                mujoco.mj_mulM(m, d, self.inertial, acc)
                demand = self.inertial + d.qfrc_bias - d.qfrc_passive
                feet = self.bottom()
                sample = k*(dense_samples-1)+round(u*(dense_samples-1))
                foot_gap[sample] = feet[:, 2]
                minimum_nonfoot_clearance = min(minimum_nonfoot_clearance,
                                               *(float(d.geom_xpos[g, 2] + np.min(v @ d.geom_xmat[g].reshape(3, 3)[2]))
                                                 for g, v in self.meshes))
                minimum_clearance = min(minimum_clearance, float(feet[:, 2].min()), minimum_nonfoot_clearance)
                force = (1-u)*f[k]+u*f[k+1]
                detached = feet[:, 2] > _CONTACT_GAP_TOL_M
                invalid = np.where(detached, np.linalg.norm(force, axis=1), 0.)
                i = int(invalid.argmax())
                if invalid[i] > peak_detached_force:
                    peak_detached_force = float(invalid[i])
                    worst_detached_foot = dict(foot=LEGS[i], time_s=(k+u)*self.dt,
                                               gap_m=float(feet[i, 2]), force_n=force[i].tolist())
                if self.interval_support[k]:
                    loaded = force[:, 2] > _CONTACT_FORCE_TOL_N
                    peak_slip = max(peak_slip, np.linalg.norm(
                        feet[loaded, :2]-self.fixed_feet[k, loaded, :2], axis=1).max(initial=0.))
                    peak_loaded_gap = max(peak_loaded_gap, np.max(abs(feet[loaded, 2]), initial=0.))
                    peak_friction = max(peak_friction, (np.linalg.norm(force[:, :2], axis=1)
                                                        - self.mu*force[:, 2]).max())
                    # Check the original exported force above, but do not count
                    # unsupported force towards equilibrium or available torque.
                    supported = np.where(detached[:, None], 0., force)
                    grounded_force[sample] = supported[:, 2].sum()
                    for gid, point, contact_force in zip(self.feet, feet, supported):
                        mujoco.mj_jac(m, d, jac, None, point, m.geom_bodyid[gid])
                        demand -= jac.T @ contact_force
                else:
                    peak_flight_accel = max(peak_flight_accel, np.linalg.norm(state[2][:3]-m.opt.gravity))
                    peak_flight_momentum_rate = max(peak_flight_momentum_rate, np.linalg.norm(demand[3:6]))
                peak_linear = max(peak_linear, np.linalg.norm(demand[:3]))
                peak_angular = max(peak_angular, np.linalg.norm(demand[3:6]))
                required_torque = abs(demand[6:])+m.dof_frictionloss[6:]
                ratios = required_torque/self.limits
                motor = int(ratios.argmax())
                if ratios[motor] > peak_torque:
                    peak_torque = ratios[motor]
                    worst_motor = dict(joint=JOINTS[motor], time_s=(k+u)*self.dt,
                                       required_nm=required_torque[motor], limit_nm=self.limits[motor],
                                       support=bool(self.interval_support[k]))
                peak_speed = max(peak_speed, np.max(abs(vel[6:])/self.speed))
                peak_joint = max(peak_joint, np.max(self.bounds[:, 0]-pose[7:]), np.max(pose[7:]-self.bounds[:, 1]))
        starts = [0] + [b for _, b in self.flights[:-1]]
        events = []
        for start, (takeoff, land) in zip(starts, self.flights):
            # Separate braking after the previous touchdown from the next takeoff impulse.
            # Use the final 150 ms of stance to exclude the previous landing.
            start = max(start, takeoff-round(.150/self.dt))
            times = np.linspace(start, takeoff, (takeoff-start)*16+1)
            vz = []
            for t in times:
                k = min(int(t), takeoff-1)
                vz.append(self.spline.cubic(q[k], q[k+1], a[k], a[k+1], self.dt, t-k)[1][2])
            i = int(np.argmin(vz))
            duration = (takeoff-times[i])*self.dt
            net_impulse = self.mass*(vz[-1]-vz[i])
            force_times = np.r_[times[i], np.arange(np.floor(times[i])+1, takeoff+1)]
            z_force = np.interp(force_times, np.arange(len(foot_z)), foot_z)
            integrated_impulse = np.sum(np.diff(force_times) * (z_force[1:]+z_force[:-1]) / 2)*self.dt
            contact_grid = np.r_[times[i], np.arange(np.floor(times[i]*(dense_samples-1))+1,
                                                    takeoff*(dense_samples-1)+1)/(dense_samples-1)]
            z_grounded = np.interp(contact_grid, np.arange(len(grounded_force))/(dense_samples-1), grounded_force)
            integrated_grounded = np.sum(np.diff(contact_grid)*(z_grounded[1:]+z_grounded[:-1])/2)*self.dt
            air_time = (land-takeoff)*self.dt
            apex_time = np.clip(vz[-1]/(-m.opt.gravity[2]), 0, air_time)
            rise = vz[-1]*apex_time+.5*m.opt.gravity[2]*apex_time**2
            events.append(dict(push_start_s=times[i]*self.dt, takeoff_s=takeoff*self.dt, land_s=land*self.dt,
                               push_duration_s=duration, speed_z_m_s=vz[-1], rise_from_takeoff_m=rise,
                               takeoff_com_height_m=float(q[takeoff, 2]), apex_com_height_m=float(q[takeoff, 2]+rise),
                               landing_com_height_m=float(q[land, 2]), net_impulse_z_ns=net_impulse,
                               ground_impulse_z_ns=net_impulse+self.weight*duration,
                               integrated_contact_impulse_z_ns=integrated_impulse,
                               integrated_grounded_impulse_z_ns=integrated_grounded,
                               peak_push_force_z_n=z_force.max()))
        report = dict(max_force_residual_n=peak_linear, max_moment_residual_nm=peak_angular,
                      max_flight_accel_residual_m_s2=peak_flight_accel,
                      max_flight_moment_residual_nm=peak_flight_momentum_rate,
                      max_motor_torque_ratio=peak_torque, worst_motor=worst_motor, max_joint_speed_ratio=peak_speed,
                      max_joint_limit_excess_rad=peak_joint, max_stance_foot_error_m=peak_slip,
                      max_loaded_foot_gap_m=peak_loaded_gap, min_clearance_m=minimum_clearance,
                      max_detached_foot_force_n=peak_detached_force,
                      worst_detached_foot=worst_detached_foot,
                      detached_foot_gap_tolerance_m=_CONTACT_GAP_TOL_M,
                      detached_foot_force_tolerance_n=_CONTACT_FORCE_TOL_N,
                      min_contact_force_z_n=f[:, :, 2].min(),
                      max_friction_excess_n=peak_friction, max_force_z_n=foot_z.max(),
                      max_force_rate_bw_s=np.max(abs(np.diff(foot_z)))/(self.dt*self.weight),
                      min_nonfoot_clearance_m=minimum_nonfoot_clearance,
                      dense_samples_per_interval=dense_samples, mass_kg=self.mass, jumps=events)
        jerk = np.diff(a, axis=0)/self.dt
        report['spline_jerk_rms'] = {
            'com_m_s3': float(np.sqrt(np.mean(jerk[:, :3]**2))),
            'root_euler_rad_s3': float(np.sqrt(np.mean(jerk[:, 3:6]**2))),
            'joint_rad_s3': float(np.sqrt(np.mean(jerk[:, 6:]**2))),
        }
        air_nodes = np.flatnonzero(~self.interval_support | ~np.roll(self.interval_support, 1))
        max_air_force = float(np.max(np.linalg.norm(f[air_nodes], axis=-1), initial=0.))
        report['max_flight_contact_force_n'] = max_air_force
        if self.hard_vmc:
            force_nodes = self.interval_support & np.roll(self.interval_support, 1)
            report['vertical_vmc'] = inspect_spline_vertical(a[:-1, 2], self.dt, -m.opt.gravity[2],
                                                             force_nodes,
                                                             VerticalLimits(self.force_cap, self.force_rate))
        report['passed'] = bool(max_air_force <= .001 and peak_linear <= .7 and peak_angular <= .08
                                and peak_flight_accel <= .10 and peak_torque <= 1.
                                and peak_joint <= .0001 and peak_speed <= 1. and peak_slip <= .0015
                                and peak_loaded_gap <= .001 and minimum_clearance >= -.001 and peak_friction <= .10
                                and peak_detached_force <= _CONTACT_FORCE_TOL_N
                                and report['min_contact_force_z_n'] >= -.10)
        if self.motor_vmc:
            report['contact_force_model'] = 'motor_jacobian'
            report['contact_events'] = self.inspect_contact_events(foot_gap, dense_samples-1)
            report['passed'] = bool(report['passed'] and minimum_nonfoot_clearance >= -_CONTACT_GAP_TOL_M
                                    and report['contact_events']['passed'])
        else:
            report['passed'] = bool(report['passed'] and report['max_force_z_n'] <= self.force_cap*self.weight+.10
                                    and report['max_force_rate_bw_s'] <= self.force_rate+.10)
        if self.hard_vmc:
            report['passed'] = report['passed'] and report['vertical_vmc']['passed']
        return report

    def inspect_contact_events(self, foot_gap, subdivisions):
        """Independently compare scheduled events to sphere bottoms in the exported spline."""
        steps = np.asarray(foot_gap).min(axis=1)
        touching = steps <= _CONTACT_GAP_TOL_M
        fine_dt = self.dt/subdivisions
        # Require another contact sample on the stance side, rather than
        # accepting an isolated zero at a declared takeoff/landing knot.
        edge = max(1, subdivisions//4)
        events = []
        for takeoff, landing in self.flights:
            a, b = takeoff*subdivisions, landing*subdivisions
            mid = (a+b)//2
            prior = np.flatnonzero(touching[:mid+1])
            later = np.flatnonzero(touching[mid:])+mid
            geometric_takeoff = int(prior[-1]) if len(prior) and not touching[mid] else None
            geometric_landing = int(later[0]) if len(later) and not touching[mid] else None
            endpoints = steps[[a, b]]
            min_air_gap = float(steps[a+1:b].min())
            pre_contact = bool(touching[a-edge:a].any())
            post_contact = bool(touching[b+1:b+edge+1].any())
            passed = bool(np.max(abs(endpoints)) <= _CONTACT_GAP_TOL_M
                          and min_air_gap >= -_CONTACT_GAP_TOL_M and pre_contact and post_contact
                          and geometric_takeoff is not None and abs(geometric_takeoff-a) <= edge
                          and geometric_landing is not None and abs(geometric_landing-b) <= edge)
            events.append(dict(takeoff_s=a*fine_dt, landing_s=b*fine_dt,
                               geometric_takeoff_s=None if geometric_takeoff is None else geometric_takeoff*fine_dt,
                               geometric_landing_s=None if geometric_landing is None else geometric_landing*fine_dt,
                               takeoff_lowest_foot_m=float(endpoints[0]), landing_lowest_foot_m=float(endpoints[1]),
                               minimum_air_gap_m=min_air_gap,
                               takeoff_edge_foot=LEGS[int(foot_gap[a].argmin())],
                               landing_edge_foot=LEGS[int(foot_gap[b].argmin())],
                               pre_takeoff_has_contact=pre_contact, post_landing_has_contact=post_contact,
                               passed=passed))
        return dict(passed=all(e['passed'] for e in events), sample_dt_s=fine_dt,
                    event_time_tolerance_s=edge*fine_dt, enforced=self.align_events, jumps=events)

    def inspect_pose_tracking(self, coordinates, samples_per_interval):
        """Compare the exported interpolant with the source at the same jump phase."""
        q = np.vstack([coordinates, self.spline.shift(coordinates[0])])
        a = self.spline.accelerations(coordinates, self.dt)
        a = np.vstack([a, self.spline.rotate(a[0])])
        samples = np.linspace(0., self.n, self.n*(samples_per_interval-1)+1)
        phases = self.source_phase(samples*self.dt)
        body_errors, joint_errors = [], []
        for node, phase in zip(samples, phases):
            k = min(int(node), self.n-1)
            frame = self.spline.cubic(q[k], q[k+1], a[k], a[k+1], self.dt, node-k)[0]
            pose = self.spline.pose(frame)
            original = self.motion.sample(float(phase), loop=False)[0]
            body_errors.append((rotation(original[3:7]).inv()*rotation(pose[3:7])).magnitude())
            joint_errors.append(pose[7:] - original[7:])
        body_errors = np.rad2deg(body_errors)
        joint_errors = np.rad2deg(joint_errors)
        jumps = []
        for takeoff, landing in self.flights:
            target_xy = self.seed[landing, :2] - self.seed[takeoff, :2]
            candidate_xy = q[landing, :2] - q[takeoff, :2]
            target_travel = np.linalg.norm(target_xy)
            direction = target_xy/target_travel
            lateral = np.array([-direction[1], direction[0]])
            jumps.append(dict(source_travel_m=float(target_travel/self.stride_scale), target_travel_m=float(target_travel),
                              forward_m=float(candidate_xy @ direction),
                              lateral_m=float(candidate_xy @ lateral),
                              travel_error_m=float(np.linalg.norm(candidate_xy-target_xy))))
        report = dict(body_rms_deg=float(np.sqrt(np.mean(body_errors**2))),
                      body_max_deg=float(body_errors.max()),
                      joint_rms_deg=float(np.sqrt(np.mean(joint_errors**2))),
                      joint_max_deg=float(np.max(abs(joint_errors))),
                      body_limit_deg=_BODY_POSE_LIMIT_DEG, joint_limit_deg=_JOINT_POSE_LIMIT_DEG,
                      flight_xy_limit_m=_FLIGHT_XY_LIMIT_M, jumps=jumps)
        report['passed'] = bool(report['body_max_deg'] <= _BODY_POSE_LIMIT_DEG
                                and report['joint_max_deg'] <= _JOINT_POSE_LIMIT_DEG
                                and all(jump['forward_m'] > 0 and jump['travel_error_m'] <= _FLIGHT_XY_LIMIT_M
                                        for jump in jumps))
        return report

    def write(self, coordinates, forces, dest, source, *, allow_draft=False):
        report = self.inspect(coordinates, forces)
        if self.preserve_pose:
            report['pose_tracking'] = self.inspect_pose_tracking(coordinates, report['dense_samples_per_interval'])
        print(json.dumps(report, indent=2), flush=True)
        if not report['passed'] and not allow_draft:
            raise RuntimeError('候选未通过连续动力学检查')
        if self.preserve_pose and not report['pose_tracking']['passed'] and not allow_draft:
            raise RuntimeError('候选未通过姿态与前跳方向检查')
        q = np.vstack([coordinates, self.spline.shift(coordinates[0])])
        a = self.spline.accelerations(coordinates, self.dt)
        a = np.vstack([a, self.spline.rotate(a[0])])
        times = np.arange(self.n+1)*self.dt
        poses, vel, actual, touching = [], [], [], []
        sites = [self.model.site(f'{leg}_sole').id for leg in LEGS]
        for k in range(self.n+1):
            i = min(k, self.n-1)
            frame = self.spline.cubic(q[i], q[i+1], a[i], a[i+1], self.dt, k-i)
            pose, velocity, _ = self.spline.state(*frame)
            poses.append(pose)
            vel.append(velocity)
            self.data.qpos[:] = pose
            mujoco.mj_kinematics(self.model, self.data)
            actual.append(self.data.site_xpos[sites].copy())
            touching.append(self.bottom()[:, 2] <= _CONTACT_GAP_TOL_M)
        poses, actual = np.asarray(poses), np.asarray(actual)
        support = self.interval_support | np.roll(self.interval_support, 1)
        stance = np.repeat(np.r_[support, support[0]][:, None], 4, axis=1)
        if self.motor_vmc:
            stance &= np.asarray(touching)
        np.savez_compressed(dest/'motion.npz', qpos=poses, qvel=vel, joint_names=np.array(JOINTS),
                            times=times, fps=1/self.dt, target_feet=actual, actual_feet=actual,
                            stance=stance, stance_anchors=self.fixed_feet, contact_forces=forces,
                            com_spline_nodes=coordinates)
        meta = {key: value for key, value in self.motion.metadata.items()
                if key not in ('before', 'after', 'solver_iterations', 'vertical_vmc', 'original_frame_at_node',
                               'hard_vertical_vmc', 'vertical_vmc_passed', 'contact_force_model',
                               'force_limit_bw', 'force_rate_limit_bw_s', 'align_contact_events',
                               'flight_shifts_knots')}
        meta.update(frames=len(times), fps=1/self.dt, duration_seconds=times[-1],
                    seed_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                    dynamics_method='periodic_com_spline_full_body_collocation',
                    cycle_delta_xy_m=(poses[-1, :2]-poses[0, :2]).tolist(), joint_cycle_gap_rad=0.,
                    flight_intervals=self.flights, contact_timing_trim_seed_frames=self.flight_trim,
                    horizontal_stride_scale=self.stride_scale, continuous_dynamics_passed=report['passed'])
        if self.motor_vmc:
            meta['contact_force_model'] = 'motor_jacobian'
        if self.align_events:
            meta['align_contact_events'] = True
        if self.flight_shifts:
            meta['flight_shifts_knots'] = self.flight_shifts
        if not self.motor_vmc:
            meta.update(force_limit_bw=self.force_cap, force_rate_limit_bw_s=self.force_rate)
        if self.preserve_pose:
            meta.update(pose_tracking_passed=report['pose_tracking']['passed'],
                        pose_phase_times_s=self.phase_times.tolist(), pose_source_times_s=self.source_times.tolist())
        meta['jerk_penalty_weight'] = self.smoothness
        if self.hard_vmc:
            meta.update(hard_vertical_vmc=True, vertical_vmc_passed=report['vertical_vmc']['passed'])
        (dest/'clip.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False)+'\n')
        (dest/'continuous_dynamics.json').write_text(json.dumps(report, indent=2)+'\n')
