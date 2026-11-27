"""Refit the support-to-flight transition of an exported single jump on its native time grid."""
from collections import Counter
import hashlib
import json

import mujoco as mj
import numpy as np
from scipy import sparse
from scipy.optimize import linprog
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation

from .build_model import JOINTS
from .check_dynamics import force_rays, inspect
from .hip_clearance import measure_cross_leg_gaps
from .landing_support import angular_map
from .optimize_jump import JumpRetarget
from .reference import Motion


def main_flight(airborne, times, anchor):
    indices = np.flatnonzero(airborne)
    for group in np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1):
        if group.size and times[group[0]] <= anchor <= times[group[-1]]:
            return int(group[0]), int(group[-1])
    raise ValueError('参考腾空段中点没有连续的几何离地段')


def contact_window(motion):
    phase = motion.metadata['flight_interval_seconds']
    return main_flight(np.min(motion.targets[:, :, 2], axis=1) > 1e-4,
                       motion.times, np.mean(phase))


class TakeoffFit:
    """Fit dense pose corrections and per-foot friction-cone coefficients together."""

    def __init__(self, motion, shift_seconds):
        self.motion = motion
        plant = JumpRetarget.__new__(JumpRetarget)
        plant.motor_vmc = True
        plant.initialize_model()
        self.plant = plant
        self.model, self.data = plant.model, plant.data
        self.dt = 1 / motion.fps
        first_air, last_air = contact_window(motion)
        self.release = first_air + round(shift_seconds * motion.fps)
        self.start = first_air - round(.198 * motion.fps)
        self.end = first_air + round(.117 * motion.fps)
        if not 1 <= self.start < self.release < self.end < last_air < len(motion.times)-1:
            raise ValueError('参考需要包含完整的蹬地段和足够长的主腾空段')
        np.testing.assert_allclose(np.diff(motion.times), self.dt)
        angles = Rotation.from_quat(np.roll(motion.qpos[:, 3:7], -1, axis=1)).as_euler('xyz')
        nodes = np.column_stack((motion.qpos[:, :3], np.unwrap(angles, axis=0), motion.qpos[:, 7:]))
        left, right = self.start, self.end
        self.pose = nodes[left:right+1]
        self.velocity = (nodes[left+1:right+2] - nodes[left-1:right]) / (2*self.dt)
        self.acceleration = (nodes[left+1:right+2] + nodes[left-1:right] - 2*self.pose) / self.dt**2

        # Two unchanged poses on either end preserve the finite-difference seam to the parent.
        count = len(self.pose) - 4
        basis = np.zeros((len(self.pose) + 2, count))
        basis[3:-3] = np.eye(count)
        self.maps = (basis[1:-1], (basis[2:] - basis[:-2]) / (2*self.dt),
                     (basis[2:] + basis[:-2] - 2*basis[1:-1]) / self.dt**2)
        self.scale = np.repeat([.02, .09, .16], [3, 3, 12])
        self.npose = 18*count
        self.support = []
        gaps = motion.targets[:, :, 2]
        for frame in range(left+1, right):
            legs = np.flatnonzero(gaps[frame] <= .00011)
            if self.release-round(.069*motion.fps) <= frame < self.release:
                legs = np.flatnonzero(gaps[frame] <= gaps[frame].min()+.018)
            if frame >= self.release:
                legs = np.empty(0, dtype=int)
            self.support.append(legs)
        self.force_sizes = [4*len(legs) for legs in self.support]
        self.nforce = sum(self.force_sizes)
        self.rays = np.array([[1., 0., 1.], [0., 1., 1.], [-1., 0., 1.], [0., -1., 1.]])
        self.rays = self.rays[None, :, :] * np.column_stack((plant.mu, plant.mu, np.ones(4)))[:, None, :]
        pose_scale = np.r_[np.full(3,.025), np.full(3,.10), np.tile([.035,.13,.13],4)]
        velocity_scale = np.repeat([1., 3., 4.], [3, 3, 12])
        acceleration_scale = np.repeat([20., 150., 450.], [3, 3, 12])
        reg = [sparse.kron(sparse.eye(count), sparse.diags(self.scale/pose_scale))]
        for basis, scale in zip(self.maps[1:], [velocity_scale, acceleration_scale]):
            reg.append(sparse.kron(sparse.csr_matrix(basis), sparse.diags(self.scale/scale)))
        self.regularizer = sparse.block_diag((sparse.vstack(reg), .005*sparse.eye(self.nforce)), format='csr')

    def features(self, x, v, a, legs, force):
        m, d, plant = self.model, self.data, self.plant
        d.qpos[:3], d.qpos[7:] = x[:3], x[6:]
        d.qpos[3:7] = np.roll(Rotation.from_euler('xyz', x[3:6]).as_quat(), 1)
        axes, bias = angular_map(x[3:6], v[3:6])
        d.qvel[:] = v
        d.qvel[3:6] = axes @ v[3:6]
        acc = a.copy()
        acc[3:6] = axes @ a[3:6] + bias
        mj.mj_forward(m, d)
        gaps = d.geom_xpos[plant.feet, 2] - plant.radii
        torque = np.empty(m.nv)
        mj.mj_mulM(m, d, torque, acc)
        torque += d.qfrc_bias - d.qfrc_passive + m.dof_frictionloss*np.tanh(d.qvel/.002)
        jac = np.empty((len(legs), 3, m.nv))
        for i, leg in enumerate(legs):
            geom = plant.feet[leg]
            point = d.geom_xpos[geom].copy()
            point[2] = gaps[leg]
            mj.mj_jac(m, d, jac[i], None, point, m.geom_bodyid[geom])
        response = np.einsum('lcd,lrc->dlr', jac, self.rays[legs]).reshape(m.nv, -1)
        torque -= response @ force
        return np.r_[torque, gaps, (jac @ d.qvel)[:, :2].ravel(), x[6:], v[6:]], response

    def bounds(self, legs):
        caps = self.plant.limits - .09
        speed = .975*self.plant.speed
        zeros = np.zeros(2*len(legs))
        lo = np.r_[np.zeros(6), -caps, np.full(4,.00015), zeros, self.plant.bounds[:,0]+.0002, -speed]
        hi = np.r_[np.zeros(6), caps, np.full(4,np.inf), zeros, self.plant.bounds[:,1]-.0002, speed]
        # Slight penetration keeps the selected rigid contacts inside the 0.1 mm audit tolerance.
        lo[18+legs] = hi[18+legs] = -.000045
        scale = np.r_[np.repeat([.025,.006,.015,.000004], [3,3,12,4]),
                      np.full(2*len(legs),.025), np.full(12,.001), np.full(12,.025)]
        return lo, hi, scale

    def residual(self, z, jacobian=False):
        coefficients = z[:self.npose].reshape(-1,18)
        states = [ref + (mapping @ coefficients)*self.scale for ref, mapping in
                  zip((self.pose,self.velocity,self.acceleration), self.maps)]
        cursor = self.npose
        residuals, pose_blocks, force_blocks = [], [], []
        for j, (legs, size) in enumerate(zip(self.support,self.force_sizes), 1):
            force = z[cursor:cursor+size]
            cursor += size
            x, v, a = (state[j] for state in states)
            value, response = self.features(x,v,a,legs,force)
            lo, hi, scale = self.bounds(legs)
            residuals.append((value - np.clip(value, lo, hi))/scale)
            if not jacobian:
                continue
            # At this node only the adjacent pose corrections affect the residual.
            active = np.flatnonzero(np.any([mapping[j] for mapping in self.maps], axis=0))
            block = np.zeros((len(value), len(active), 18))
            for mapping, component, eps in zip(self.maps, (x,v,a), (1e-6,5e-5,.05)):
                deriv = np.empty((len(value),18))
                for k in range(18):
                    old = component[k]
                    component[k] = old + eps
                    deriv[:,k] = (self.features(x,v,a,legs,force)[0]-value)/eps
                    component[k] = old
                block += np.einsum('i,jk->jik', mapping[j,active], deriv*self.scale)
            weight = ((lo==hi) | (value<lo) | (value>hi))/scale
            local = sparse.coo_matrix(block.reshape(len(value),-1)*weight[:,None])
            columns = 18*active[local.col//18] + local.col%18
            pose_blocks.append(sparse.csr_matrix((local.data,(local.row,columns)),
                                                  shape=(len(value),self.npose)))
            direct = np.zeros((len(value),size))
            direct[:18] = -response
            force_blocks.append(sparse.csr_matrix(direct*weight[:,None]))
        forces = z[self.npose:]
        residuals.extend((np.minimum(forces,0.)/.012, self.regularizer @ z))
        residual = np.concatenate(residuals)
        if not jacobian:
            return residual
        physics = sparse.hstack((sparse.vstack(pose_blocks),sparse.block_diag(force_blocks)))
        unilateral = sparse.hstack((sparse.csr_matrix((self.nforce,self.npose)),
                                    sparse.diags((forces<=0.)/.012)))
        return residual, sparse.vstack((physics,unilateral,self.regularizer),format='csr')

    def solve(self, iterations):
        forces = [np.full(size,self.plant.weight/size) for size in self.force_sizes if size]
        z = np.r_[np.zeros(self.npose), np.concatenate(forces)]
        damping = 10.
        for it in range(iterations):
            residual, jac = self.residual(z, True)
            previous = residual @ residual
            hessian = (jac.T @ jac).tocsc()
            gradient = jac.T @ residual
            for retry in range(6):
                diagonal = np.repeat([damping,.003*damping],[self.npose,self.nforce])
                delta = spsolve(hessian + sparse.diags(diagonal), -gradient)
                for step in (1.,.5,.25,.125,.0625):
                    proposal = z + step*delta
                    errors = self.residual(proposal)
                    cost = errors @ errors
                    if cost < previous:
                        break
                if cost < previous:
                    break
                damping *= 8
            if cost >= previous:
                break
            z = proposal
            damping = max(1., damping*.5) if step>=.5 else damping*1.4
            if it%10==0 or it+1==iterations:
                print(f'Takeoff fit {it+1}/{iterations}: {cost:.4g}',flush=True)
        return z[:self.npose].reshape(-1,18)

    def export(self, directory, coefficients):
        motion = self.motion
        qpos, qvel, soles = motion.qpos.copy(), motion.qvel.copy(), motion.targets.copy()
        x = self.pose + (self.maps[0] @ coefficients)*self.scale
        region = slice(self.start+2,self.end-1)
        qpos[region] = np.column_stack((x[2:-2,:3],
                          np.roll(Rotation.from_euler('xyz',x[2:-2,3:6]).as_quat(),1,axis=1),x[2:-2,6:]))
        for i in range(self.start+1,self.end):
            left, right = np.empty(18), np.empty(18)
            mj.mj_differentiatePos(self.model,left,self.dt,qpos[i],qpos[i-1])
            mj.mj_differentiatePos(self.model,right,self.dt,qpos[i],qpos[i+1])
            qvel[i] = (right-left)/2
            self.data.qpos[:] = qpos[i]
            mj.mj_kinematics(self.model,self.data)
            soles[i] = self.data.geom_xpos[self.plant.feet]
            soles[i,:,2] -= self.plant.radii
        stance = np.abs(soles[:,:,2])<=.0001
        np.savez_compressed(directory/'motion.npz',qpos=qpos,qvel=qvel,target_feet=soles,stance=stance,
                            times=motion.times,fps=motion.fps,joint_names=JOINTS)
        takeoff, landing = main_flight(~stance.any(axis=1), motion.times,
                                        np.mean(motion.metadata['flight_interval_seconds']))
        meta = {k:motion.metadata[k] for k in ('format','model_sha256','source','cycle_delta_yaw_rad',
                                                'duration_seconds','joint_cycle_gap_rad','fps')}
        meta.update(purpose='takeoff_refinement',parent_reference=motion.path.parent.name,
                    parent_motion_sha256=hashlib.sha256(motion.path.read_bytes()).hexdigest(),
                    fit_interval_seconds=motion.times[[self.start,self.end]].tolist(),
                    flight_interval_seconds=motion.times[[takeoff,landing]].tolist(),
                    airborne_phases=[dict(first_frame=takeoff,last_frame=landing)],
                    continuous_dynamics_passed=False)
        (directory/'clip.json').write_text(json.dumps(meta,indent=2)+'\n')
        return Motion(directory/'motion.npz')


def audit_takeoff(motion, plant, comparison_window=None):
    """Independent inverse dynamics using only actual MuJoCo foot/ground intersections."""
    from .build_model import OUTPUT
    from .check_dynamics import required_force

    rows, tolerance, _ = inspect(motion.path, include_seam=True)
    model = mj.MjModel.from_xml_path(str(OUTPUT))
    data = mj.MjData(model)
    body, ground = model.body('BODY').id, model.geom('ground').id
    dt = 1/motion.fps
    geometry_air, contacts, nonfoot, vertical_velocity = [], [], [], []
    com_jac = np.empty((3,model.nv))
    sole_ids = set(plant.feet.tolist())
    for pose, velocity in zip(motion.qpos, motion.qvel):
        data.qpos[:], data.qvel[:] = pose, velocity
        mj.mj_forward(model,data)
        touching = {c.geom2 if c.geom1==ground else c.geom1 for c in data.contact
                    if ground in (c.geom1,c.geom2) and c.dist<=0}
        contacts.append(sorted(touching & sole_ids))
        geometry_air.append(not touching)
        nonfoot.append(bool(touching - sole_ids))
        mj.mj_jacSubtreeCom(model,data,com_jac,body)
        vertical_velocity.append(float(com_jac[2] @ velocity))
    release, landing = main_flight(geometry_air, motion.times, np.mean(motion.metadata['flight_interval_seconds']))
    begin, end = release-round(.05/dt), release+round(.035/dt)
    force_z, ratios, failed = [], [], []
    for k in range(begin,end+1):
        demand = required_force(model,data,motion.qpos,k,dt)
        moving = np.abs(data.qvel[6:])>1e-5
        dry = model.dof_frictionloss[6:]
        demand[6:] += np.where(moving, dry*np.sign(data.qvel[6:]), 0.)
        response = force_rays(model,data,contacts[k],ground,False)
        # Find a bounded actuator witness. During flight the same LP has zero force columns.
        load = np.r_[np.zeros(response.shape[1]),1.]
        joint = np.column_stack((response[6:],-plant.limits))
        base = np.column_stack((response[:6],np.zeros(6)))
        static = np.where(moving,0.,dry)
        constraints = np.vstack((base,-base,joint,np.column_stack((-response[6:],-plant.limits))))
        rhs = np.r_[demand[:6]+tolerance,-demand[:6]+tolerance,demand[6:]+static,-demand[6:]+static]
        result = linprog(load,A_ub=constraints,b_ub=rhs,
                         bounds=[(0,None)]*response.shape[1]+[(0,1)],method='highs')
        if not result.success:
            if result.status != 2:
                raise RuntimeError(result.message)
            failed.append(k)
            continue
        ratios.append(float(result.x[-1]))
        force_z.append(float(response[2] @ result.x[:-1]))
    v0, v1 = vertical_velocity[begin], vertical_velocity[release]
    push_samples = release-begin+1
    impulse = None
    if not failed:
        # Integrate sample-centered forces over [begin, release].
        impulse = float(dt*(sum(force_z[1:push_samples-1]) + .5*(force_z[0]+force_z[push_samples-1])))
    common = [row for row in rows if comparison_window is not None
              and comparison_window[0] <= row['t'] <= comparison_window[1]]
    return dict(full_cycle=dict(Counter(row['status'] for row in rows)),
                takeoff_s=float(motion.times[release]), landing_s=float(motion.times[landing]),
                window_s=motion.times[[begin,end]].tolist(), window_samples=end-begin+1,
                failed_frames=failed, nonfoot_ground_samples=sum(nonfoot[begin:end+1]),
                takeoff_com_vz_m_s=v1, push_start_com_vz_m_s=v0, support_impulse_Ns=impulse,
                required_impulse_Ns=plant.mass*(v1-v0-model.opt.gravity[2]*(release-begin)*dt),
                max_required_motor_ratio=max(ratios,default=None),
                max_early_air_com_acceleration_error_m_s2=max(
                    abs(rows[k-1]['com_az']-model.opt.gravity[2]) for k in range(release+1,end+1)),
                max_joint_speed_ratio=float(np.max(np.abs(motion.qvel[:,6:])/plant.speed)),
                reference_window_s=comparison_window, reference_window_counts=dict(Counter(row['status'] for row in common)),
                min_foot_apex_m=float(motion.targets[:,:,2].min(axis=1).max()))


def refine_takeoff(source, directory, iterations, shift_seconds):
    parent = Motion(source)
    if parent.metadata.get('purpose') != 'single_jump_dynamics_preview':
        raise ValueError('起跳修正需要已导出的单跳动力学轨迹')
    fit = TakeoffFit(parent, shift_seconds)
    candidate = fit.export(directory,fit.solve(iterations))
    original_flight_start = parent.metadata['flight_interval_seconds'][0]
    comparison = (original_flight_start-.063, original_flight_start)
    before, after = (audit_takeoff(clip,fit.plant,comparison) for clip in (parent,candidate))
    print(json.dumps(after,indent=2),flush=True)
    if (after['failed_frames'] or after['nonfoot_ground_samples'] or after['max_joint_speed_ratio']>1.00001
            or abs(after['support_impulse_Ns']-after['required_impulse_Ns'])>.02*after['required_impulse_Ns']
            or after['max_early_air_com_acceleration_error_m_s2']>.2
            or after['full_cycle'].get('ok',0)<before['full_cycle'].get('ok',0)):
        raise RuntimeError('候选轨迹未通过起跳复核；不发布结果')
    clearance = parent.metadata.get('parent_hip_clearance',{}).get('clearance_mm')
    report = dict(parent=before, optimized=after, solver_iterations=iterations,
                  release_shift_s=shift_seconds,
                  joint_rms_change_deg=float(np.rad2deg(np.sqrt(np.mean(
                      (candidate.qpos[:,7:]-parent.qpos[:,7:])**2)))))
    if clearance:
        report['cross_leg_diagnostic'] = measure_cross_leg_gaps(candidate.qpos,candidate.fps,clearance)
    (directory/'audit.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
