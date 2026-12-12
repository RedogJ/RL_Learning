"""Dense periodic single-jump fit. Release is a discrete variable on the motion grid."""
from collections import Counter
from copy import copy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation

from .build_model import JOINTS
from .check_dynamics import inspect, required_force, speed_audit, supporting
from .hip_clearance import HipCorridor, measure_cross_leg_gaps
from .optimize_jump import JumpRetarget
from .reference import Motion


def main_flight(airborne, times, anchor):
    indices = np.flatnonzero(airborne)
    for group in np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1):
        if group.size and times[group[0]] <= anchor <= times[group[-1]]:
            return int(group[0]), int(group[-1])
    raise ValueError('参考腾空段中点没有连续的几何离地段')


def blocks(values):
    """Sparse block diagonal without constructing hundreds of sparse submatrices."""
    n, m, k = values.shape
    return sparse.bsr_matrix((values, np.arange(n), np.arange(n+1)),
                             shape=(n*m, n*k)).tocsr()


def skew(v):
    x, y, z = v.T
    zero = np.zeros(len(v))
    return np.stack([zero,-z,y,z,zero,-x,-y,x,zero], axis=1).reshape(-1,3,3)


def difference(poses, turn, translation, dt, jacobian):
    """Periodic forward difference in the current body's tangent space."""
    nxt = np.roll(poses, -1, axis=0)
    nxt[-1,:3] = turn.apply(poses[0,:3]) + translation
    orientations = Rotation.from_quat(np.roll(poses[:,3:7], -1, axis=1))
    other = Rotation.from_quat(np.roll(nxt[:,3:7], -1, axis=1))
    other[-1] = turn * orientations[0]
    rot = (orientations.inv()*other).as_rotvec()
    delta = np.column_stack([nxt[:,:3]-poses[:,:3], rot, nxt[:,7:]-poses[:,7:]])
    prev = np.roll(delta, 1, axis=0)
    prev[0,:3] = turn.inv().apply(prev[0,:3])
    v, a = (delta+prev)/(2*dt), (delta-prev)/dt**2
    if not jacobian:
        return v, a, None, None
    # Jacobians of log(R_t^-1 R_{t+1}) for right-multiplied tangent increments.
    n = len(poses)
    identity = np.tile(np.eye(18), (n,1,1))
    right, left = identity.copy(), -identity.copy()
    right[-1,:3,:3] = turn.as_matrix()
    cross = skew(rot)
    theta = np.maximum(np.linalg.norm(rot, axis=1), 1e-5)
    c = (1 - .5*theta/np.tan(.5*theta))/theta**2
    correction = (cross @ cross)*c[:,None,None]
    right[:,3:6,3:6] += .5*cross + correction
    left[:,3:6,3:6] += .5*cross - correction
    shift = np.roll(np.arange(n*18), -18)
    forward = blocks(left) + blocks(right)[:,np.argsort(shift)]
    identity[0,:3,:3] = turn.inv().as_matrix()
    backward = blocks(identity) @ forward[np.argsort(shift)]
    return v, a, (forward+backward)/(2*dt), (forward-backward)/dt**2


def increment(q, dx):
    result = q.copy()
    result[:,:3] += dx[:,:3]
    rot = Rotation.from_quat(np.roll(q[:,3:7], -1, axis=1))
    result[:,3:7] = np.roll((rot*Rotation.from_rotvec(dx[:,3:6])).as_quat(),1,axis=1)
    result[:,7:] += dx[:,6:]
    return result


class JumpFit:
    def __init__(self, motion):
        self.motion = motion
        self.plant = plant = JumpRetarget.motor_plant()
        # Only M*a + bias - passive. Unilateral ground forces are explicit variables.
        plant.model.opt.disableflags |= mj.mjtDisableBit.mjDSBL_CONSTRAINT.value
        self.dt = 1 / motion.fps
        np.testing.assert_allclose(np.diff(motion.times), self.dt)
        self.n = len(motion.times)-1
        self.seed = motion.qpos[:-1]
        self.turn, self.translation = motion.delta_R, motion.delta_translation
        np.testing.assert_allclose(motion.qpos[0,7:], motion.qpos[-1,7:], atol=1e-7)
        self.gaps = motion.targets[:-1,:,2]
        # Infer a schedule from proximity, then impose signed contact geometry in the solve.
        self.anchor = np.mean(motion.metadata['flight_interval_seconds'])
        self.first, self.last = main_flight(self.gaps.min(axis=1) > .0001, motion.times, self.anchor)
        if not 1 < self.first < self.last < self.n-2:
            raise ValueError('需要一个完整的腾空段及两侧支撑')
        if not self.within_speed(self.seed):
            raise ValueError('输入预览已经超速，请从原始运动学轨迹重新生成单跳预览')
        self.seed_v, _, _, _ = self.states(self.seed,False)
        # Fraction, smoothing width and residual scale (rad/s). The independent
        # hard speed check still applies to every candidate on both grids.
        self.speed_box = (.96,.25,.025)
        self.torque_cap = plant.limits - plant.model.dof_frictionloss[6:] - .035
        self.clearance = motion.metadata.get('parent_hip_clearance',{}).get('clearance_mm',0.)
        self.corridor = HipCorridor(self.clearance)
        self.joint_rows = np.arange(self.n*18).reshape(-1,18)[:,6:].ravel()

    def within_speed(self, q):
        joints = q[:,7:]
        return np.all(abs(np.roll(joints,-1,axis=0)-joints) <= self.dt*self.plant.speed)

    def states(self, q, jacobian):
        return difference(q, self.turn, self.translation, self.dt, jacobian)

    def schedule(self, release, advance=0, *, four_foot_support=False):
        # Bridge brief holes inside support. The closest feet keep pushing until
        # release. Impact uses its own incoming contact set, independent of release.
        h = self.gaps
        stance = h <= .001
        landing = self.last + 1 - advance
        if not 2 <= release < landing-2:
            raise ValueError('离地时刻超出有效区间')
        edge = min(self.first,release)
        legs = h[edge-1] < h[edge-1].min()+.018
        stance[edge-1:release] = legs
        stance[release:landing] = False
        stance[landing:self.last+2] = stance[self.last+1]
        if four_foot_support:
            # The sideflip seed has all four feet down outside the main flight.
            # Do not mistake interpolation gaps between 30 Hz knots for steps.
            stance[:release] = True
            stance[landing:] = True
        self.stance = stance
        self.release = release
        self.landing = landing
        self.force_ids = np.flatnonzero(np.repeat(stance.ravel(),3))
        frame = self.force_ids//12
        # Contact force tapers to zero at lift-off. Landing is allowed a faster
        # impact transient, with a separate continuous-time slew regularizer.
        self.force_scale = self.plant.weight*np.clip((release-frame)/(.012/self.dt),.06,1.5)
        self.force_scale[frame>=landing] = self.plant.weight*1.5
        self.nq, self.nf = self.n*18, len(self.force_ids)
        self.identity = sparse.eye(self.nq+self.nf,format='csr')
        self.pose_map = self.identity[:self.nq]
        self.force_map = sparse.eye(self.n*12,format='csr')[:,self.force_ids] @ self.identity[self.nq:]
        # Per-foot xyz derivative includes unloading, impact and zero forces in flight.
        seam = sparse.eye(self.n*12,format='lil')
        for i in range(0,12,3):
            seam[i:i+3,i:i+3] = self.turn.inv().as_matrix()
        self.force_diff = self.force_map - seam.tocsr() @ self.force_map[np.roll(np.arange(self.n*12),12)]

    def physics(self, q, v, a, jacobian, forces):
        p = self.plant
        m, d = p.model, p.data
        n = self.n
        tau, feet = np.empty_like(v), np.empty((n,4))
        jac = np.empty((n,12,18))
        mesh = np.empty(n)
        normal = np.zeros((n,1,18))
        if jacobian:
            dq, dv, da = [np.empty((n,18,18)) for _ in range(3)]
            slip_q = np.zeros_like(jac)
            tangent = np.eye(18)
            shifted = np.empty((3,18))
        for k in range(n):
            d.qpos[:], d.qvel[:], d.qacc[:] = q[k], v[k], a[k]
            mj.mj_inverse(m,d)
            tau[k] = d.qfrc_inverse
            points = p.bottom()
            feet[k] = points[:,2]
            for i,g in enumerate(p.feet):
                mj.mj_jac(m,d,jac[k,3*i:3*i+3],None,points[i],m.geom_bodyid[g])
            # A bounding sphere culls distant meshes before exact vertex-plane checks.
            mesh[k] = .01
            for gid, vertices in p.meshes:
                if d.geom_xpos[gid,2]-m.geom_rbound[gid] >= mesh[k]:
                    continue
                rotation = d.geom_xmat[gid].reshape(3,3)
                z = vertices @ rotation[2]
                j = z.argmin()
                height = d.geom_xpos[gid,2]+z[j]
                if height < mesh[k]:
                    mesh[k] = height
                    if jacobian:
                        point = d.geom_xpos[gid]+rotation @ vertices[j]
                        mj.mj_jac(m,d,p.jac,None,point,m.geom_bodyid[gid])
                        normal[k] = p.jac[2]
            if jacobian:
                mj.mjd_inverseFD(m,d,1e-6,False,dq[k],dv[k],da[k],None,None,None,None)
                # Differentiate J(q)^T F as well as J(q) v. At release the
                # ground reaction can exceed the weight several times over.
                for i in np.flatnonzero(self.stance[k]):
                    sl = slice(3*i,3*i+3)
                    g = p.feet[i]
                    for j in (3,4,5,6+3*i,7+3*i,8+3*i):
                        d.qpos[:] = q[k]
                        mj.mj_integratePos(m,d.qpos,tangent[j],1e-6)
                        mj.mj_kinematics(m,d)
                        mj.mj_comPos(m,d)
                        body = m.geom_bodyid[g]
                        point = d.xpos[body]+d.xmat[body].reshape(3,3)@m.geom_pos[g]
                        point[2] -= p.radii[i]
                        mj.mj_jac(m,d,shifted,None,point,body)
                        deriv = (shifted-jac[k,sl])/1e-6
                        dq[k,j] -= forces[k,sl]@deriv
                        slip_q[k,sl,j] = deriv@v[k]
        derivatives = (blocks(dq.transpose(0,2,1)),blocks(dv.transpose(0,2,1)),
                       blocks(da.transpose(0,2,1)),blocks(jac),blocks(normal),blocks(slip_q)) if jacobian else None
        return tau, feet, jac, mesh, derivatives

    def residual(self, q, f, tight, jacobian=False):
        p = self.plant
        v,a,V,A = self.states(q,jacobian)
        forces = np.zeros((self.n,12))
        forces.ravel()[self.force_ids] = f
        tau, gap, foot_jac, mesh, derivatives = self.physics(q,v,a,jacobian,forces)
        tau -= np.einsum('nij,ni->nj',foot_jac,forces)
        values, matrices = [], []
        def add(error, scale, matrix=None):
            error = np.asarray(error)
            weight = np.broadcast_to(1/np.asarray(scale), error.shape).ravel()
            values.append(error.ravel()*weight)
            if jacobian:
                matrices.append(sparse.diags(weight) @ matrix)

        if jacobian:
            Q,F = self.pose_map,self.force_map
            V,A = V@Q, A@Q
            Dq,Dv,Da,J,N,S = derivatives
            T = Dq@Q + Dv@V + Da@A - J.T@F
            foot_v = (J@V+S@Q)[self.force_ids]
        cap = np.r_[np.zeros(6),self.torque_cap]
        # Smooth one-sided residuals keep the active set stable near torque
        # and friction boundaries. The exported result still faces exact checks.
        over = np.abs(tau)-cap
        root = np.hypot(over, np.sqrt(tight)*.05)
        error = np.sign(tau)*.5*(over+root)
        slope = .5*(1+over/root)
        error[:,:6],slope[:,:6] = tau[:,:6],1.

        add(error, np.r_[[.035]*3,[.006]*3,[.009]*12]*tight,
            sparse.diags(slope.ravel())@T if jacobian else None)
        # No positive clearance can carry a reaction. Swing feet stay above the plane.
        floor = np.where(self.stance,-.000045,.00008)
        contact = self.stance | (gap<floor)
        add(np.where(contact,gap-floor,0.),.000006*tight,
            sparse.diags(contact.ravel().astype(float)) @ J[2::3] @ Q if jacobian else None)
        distance = mesh-.0004
        root = np.hypot(distance,.00016*np.sqrt(tight))
        add(.5*(distance-root),.00002*tight,
            sparse.diags(.5*(1-distance/root))@N@Q if jacobian else None)
        speed = np.einsum('nij,nj->ni',foot_jac,v).ravel()[self.force_ids]
        # Prioritize slip where the foot actually carries load. Keep a weak
        # geometric velocity cost even at zero load.
        force = f.reshape(-1,3)
        speed = speed.reshape(-1,3)
        load = force[:,2]/p.weight
        factor = np.sqrt(.03+load**2)
        if jacobian:
            Dload = self.identity[self.nq+2::3]/p.weight
            Ds = sparse.diags(np.repeat(factor,3))@foot_v + blocks(
                (speed*(load/factor)[:,None])[:,:,None])@Dload
        add(speed*factor[:,None], .024*np.sqrt(max(1.,tight)),
            Ds if jacobian else None)
        add(speed,np.array([.2,.2,.045])*np.sqrt(max(1.,tight)),foot_v if jacobian else None)

        # The inscribed friction pyramid stays differentiable even at zero load.
        angles = (np.arange(8)+.5)*np.pi/4
        mu = np.broadcast_to(p.mu,self.stance.shape)[self.stance]
        normals = np.empty((len(mu),8,3))
        normals[:,:,:2] = np.column_stack((np.cos(angles),np.sin(angles)))
        normals[:,:,2] = -mu[:,None]*np.cos(np.pi/8)
        cone = np.einsum("ijk,ik->ij",normals,force)
        root = np.hypot(cone,.08*np.sqrt(tight))
        add(.5*(cone+root),.024*tight,
            blocks(normals*(.5*(1+cone/root))[:,:,None])@self.identity[self.nq:] if jacobian else None)
        add(f,self.force_scale,self.identity[self.nq:] if jacobian else None)
        add(self.force_diff[:,self.nq:]@f, p.weight*self.dt/.040, self.force_diff)

        clearance, normals = self.corridor.limits(q)
        add(clearance,.00003*tight,blocks(normals)@Q[self.joint_rows] if jacobian else None)
        bounds = p.bounds
        joint = q[:,7:]
        lo,hi = bounds[:,0]+.0005,bounds[:,1]-.0005
        def box(value,lo,hi,width,scale,matrix):
            x = value - .5*(lo+hi)
            over = abs(x) - .5*(hi-lo)
            root = np.hypot(over,width*np.sqrt(tight))
            slope = .5*(1+over/root)
            add(np.sign(x)*.5*(over+root),scale*tight,
                sparse.diags(slope.ravel())@matrix if jacobian else None)
        box(joint,lo,hi,.0004,.00001,Q[self.joint_rows] if jacobian else None)
        delta = np.roll(joint,-1,axis=0)-joint
        fraction,width,scale = self.speed_box
        limit = fraction*p.speed*self.dt
        box(delta,-limit,limit,width*self.dt,scale*self.dt,
            Q[np.roll(self.joint_rows,-12)]-Q[self.joint_rows] if jacobian else None)
        pose_error = np.column_stack((q[:,:3]-self.seed[:,:3],
                       (Rotation.from_quat(np.roll(self.seed[:,3:7],-1,axis=1)).inv()*
                        Rotation.from_quat(np.roll(q[:,3:7],-1,axis=1))).as_rotvec(),joint-self.seed[:,7:]))
        add(pose_error,np.r_[[.02]*3,[.08]*3,np.tile([.035,.12,.12],4)],self.pose_map)
        add(v-self.seed_v,np.repeat([1.,3.,5.],[3,3,12]),V)
        add(a,np.repeat([30.,180.,500.],[3,3,12]),A)
        residual = np.concatenate(values)
        if jacobian:
            return residual,sparse.vstack(matrices,format='csr')
        return residual

    def solve(self, iterations, initial=None, probe=False):
        p = self.plant
        q = self.seed.copy() if initial is None else initial[0]
        f = np.zeros(self.nf) if initial is None else initial[1]
        if initial is None:
            f[2::3] = np.repeat(p.weight/self.stance.sum(axis=1).clip(1),self.stance.sum(axis=1))
        damping = 1.
        scale = np.repeat([.02,.08,.12,20.],[3,3,12,1])
        diag = np.r_[np.tile(1/scale[:-1]**2,self.n),np.full(self.nf,1/scale[-1]**2)]
        for it in range(iterations):
            tight = 35. if probe else max(.22,35.*(.22/35.)**(1.2*it/iterations))
            r, jac = self.residual(q, f, tight, True)
            hessian = (jac.T@jac).tocsc()
            gradient = jac.T@r
            previous = r@r
            cost = np.inf
            for retry in range(6):
                dx = spsolve(hessian+sparse.diags(damping*diag),-gradient)
                for step in (1.,.5,.25,.125,.0625):
                    candidate = increment(q,step*dx[:self.nq].reshape(-1,18))
                    if not self.within_speed(candidate):
                        continue
                    new_f = f + step*dx[self.nq:]
                    err = self.residual(candidate,new_f,tight)
                    cost = err@err
                    if cost < previous:
                        break
                if cost < previous:
                    break
                damping *= 16
            if cost >= previous:
                if tight <= .22 or probe:
                    break
                continue
            q,f = candidate,new_f
            damping = max(.01,damping*.5) if step>=.5 else damping*1.5
            if it%10==0 or it+1==iterations:
                print(f'离地帧 {self.release} 迭代 {it+1}/{iterations} cost={cost:.5g} '
                      f'最大单足力 {max(f[2::3]):.1f} N',flush=True)
        return q, f

    def arrays(self, q):
        v,_,_,_ = self.states(q,False)
        qp = np.vstack([q,q[0]])
        qp[-1,:3] = self.turn.apply(q[0,:3])+self.translation
        qp[-1,3:7] = np.roll((self.turn*Rotation.from_quat(np.roll(q[0,3:7],-1))).as_quat(),1)
        qv = np.vstack([v,v[0]])
        qv[-1,:3] = self.turn.apply(v[0,:3])
        feet = []
        for pose in qp:
            self.plant.data.qpos[:] = pose
            mj.mj_fwdPosition(self.plant.model,self.plant.data)
            feet.append(self.plant.bottom())
        return qp, qv, np.array(feet)


def check_force_trace(motion, forces):
    """Validate the same force history throughout the cycle, without reallocating it."""
    plant = JumpRetarget.motor_plant()
    m,d = plant.model,plant.data
    n = len(motion.times)-1
    stance = supporting(motion.targets[:-1,:,2])
    if forces.shape != (n,4,3) or not np.isfinite(forces).all():
        raise ValueError('足底力矩阵形状或数值无效')
    if (np.any(forces[~stance]) or np.any(forces[:,:,2]<0) or
            np.any(np.linalg.norm(forces[:,:,:2],axis=2)>plant.mu*forces[:,:,2]+1e-8)):
        raise ValueError('足底力不满足接触几何或摩擦锥约束')
    speed = np.empty_like(forces)
    poses = np.vstack([motion.qpos,motion.sample(motion.duration+1/motion.fps)[0]])
    demand = np.empty((n,m.nv))
    for k in range(1,n+1):
        row = required_force(m,d,poses,k,1/motion.fps)
        for leg,g in enumerate(plant.feet):
            point = d.geom_xpos[g].copy()
            point[2] -= plant.radii[leg]
            mj.mj_jac(m,d,plant.jac,None,point,m.geom_bodyid[g])
            load = forces[k%n,leg]
            row -= plant.jac.T @ (motion.delta_R.apply(load) if k==n else load)
            speed[k%n,leg] = plant.jac @ d.qvel
        row[6:] += m.dof_frictionloss[6:]*np.sign(d.qvel[6:])
        demand[k%n] = row
    tol = .01*plant.weight*np.repeat([1.,motion.qpos[0,2]],3)
    normal = forces[:,:,2]
    slip = np.linalg.norm(speed[:,:,:2],axis=2)
    previous = np.roll(forces,1,axis=0)
    previous[0] = motion.delta_R.inv().apply(forces[-1])
    joint = motion.qpos[:,7:]
    angle_error = max(0., (plant.bounds[:,0]-joint).max(), (joint-plant.bounds[:,1]).max())
    return dict(joint_limit_error_rad=float(angle_error), peak_torque_ratio=float(np.max(abs(demand[:,6:])/plant.limits)),
                base_residual_ratio=float(np.max(abs(demand[:,:6])/tol)),
                peak_force_step_N=float(np.max(np.linalg.norm(forces-previous,axis=2))),
                loaded_slip_m_s=float(np.average(slip,weights=normal)),
                loaded_normal_speed_m_s=float(np.average(abs(speed[:,:,2]),weights=normal)),
                max_slip_m_s=float(slip[stance].max()))


def audit_jump(motion, clearance_mm):
    """Rebuild every contact, demand and LP from the exported poses, including the seam."""
    rows, _, _ = inspect(motion.path, include_seam=True)
    dt = 1/motion.fps
    release, last_air = main_flight(np.array([not r['support'] for r in rows]),
                                    motion.times[1:], np.mean(motion.metadata['flight_interval_seconds']))
    release += 1
    impact = last_air+2
    mass, gravity = rows[0]['mass'], rows[0]['gravity']
    weight = -mass*gravity
    z = np.array([r['root_force'][2] for r in rows])
    window = round(.050/dt)
    if window < 4 or release <= window or impact+window > len(rows):
        raise ValueError('需要完整的起跳前和落地后 50 ms 支撑窗口')
    report = dict(full_cycle=dict(Counter(r['status'] for r in rows)),
                  speed=speed_audit(motion), nonfoot_frames=[r['frame'] for r in rows if r['nonfoot']],
                  penetration_frames=[r['frame'] for r in rows if r['penetration']],
                  cross_leg=measure_cross_leg_gaps(motion.qpos,motion.fps,clearance_mm))
    with np.load(motion.path,allow_pickle=False) as archive:
        if 'support_force_xyz_N' in archive:
            report['trace'] = check_force_trace(motion,archive['support_force_xyz_N'])
            report['joint_limit_error_rad'] = report['trace'].pop('joint_limit_error_rad')
        elif motion.metadata.get('purpose')=='single_jump_cycle_refinement':
            raise ValueError('全周期精修的足底力记录缺失')
    for name, start, stop in [('takeoff',release-window,release),('landing',impact,impact+window)]:
        group = rows[start-1:stop-1]
        # Trapezoidal support impulse, compared to the independently evaluated
        # change in COM momentum. Integrate right up to the first air sample.
        a,b = (start,stop) if name=='takeoff' else (start-1,stop-1)
        force = np.maximum(z[a-1:b],0.)
        impulse = float((force.sum()-.5*(force[0]+force[-1]))*dt)
        required = mass*(rows[b-1]['com_vz']-rows[a-1]['com_vz']-gravity*(b-a)*dt)
        report[name] = dict(time_s=float(motion.times[release if name=='takeoff' else impact]),
                            failed_frames=[r['frame'] for r in group if r['status']!='ok'],
                            peak_N=float(force.max()), support_impulse_Ns=impulse, required_impulse_Ns=required,
                            peak_share=float(force.max()*dt/impulse) if impulse else 1.,
                            peak_bw=float(force.max()/weight))
    return report


def violations(report):
    bad = []
    trace = report.get('trace')
    if trace and (trace['peak_torque_ratio']>1 or trace['base_residual_ratio']>1):
        bad.append('整段支撑力与动力学不一致')
    if report.get('joint_limit_error_rad',0.)>1e-8:
        bad.append('关节角度越界')
    if set(report['full_cycle']) != {'ok'}:
        bad.append('逐帧动力学')
    if max(report['speed']['node_ratio'],report['speed']['interval_ratio']) > 1+1e-8:
        bad.append('关节超速')
    if report['nonfoot_frames'] or report['penetration_frames']:
        bad.append('非足端触地或足端穿透')
    if report['cross_leg']['colliding'] or report['cross_leg']['below_parent_clearance']:
        bad.append('腿间间隙')
    for phase in ('takeoff','landing'):
        # Equivalent support time I/F_peak must span at least 10 ms.
        item = report[phase]
        if abs(item['support_impulse_Ns']-item['required_impulse_Ns']) > .02*abs(item['required_impulse_Ns']):
            bad.append(phase+' 动量不一致')
        if item['support_impulse_Ns'] <= 0 or item['peak_N']*.010 > item['support_impulse_Ns']:
            bad.append(phase+' 冲量集中')
    return bad


def export(fit, q, f, directory):
    parent = fit.motion
    qp, qv, soles = fit.arrays(q)
    stance = supporting(soles[:,:,2])
    first,last = main_flight(~stance.any(axis=1),parent.times,fit.anchor)
    forces = np.zeros((fit.n,12))
    forces.ravel()[fit.force_ids] = f
    forces = forces.reshape(-1,4,3)
    # Project tiny solver residuals into the unilateral cone. Recheck the
    # resulting forces, including body and motor equations, before publishing.
    forces[~stance[:-1]] = 0
    forces[:,:,2] = np.maximum(0.,forces[:,:,2])
    length = np.maximum(1e-12,np.linalg.norm(forces[:,:,:2],axis=2))
    forces[:,:,:2] *= np.minimum(1.,fit.plant.mu*forces[:,:,2]/length)[:,:,None]
    np.savez_compressed(directory/'motion.npz', qpos=qp, qvel=qv, target_feet=soles,
                        stance=stance, times=parent.times, fps=parent.fps, joint_names=JOINTS,
                        support_force_xyz_N=forces)
    meta = {k:parent.metadata[k] for k in ('format','model_sha256','source','cycle_delta_yaw_rad',
                                          'duration_seconds','joint_cycle_gap_rad','fps')}
    meta['fps'] = parent.fps
    meta.update(purpose='single_jump_cycle_refinement',parent_reference=parent.path.parent.name,
                parent_motion_sha256=hashlib.sha256(parent.path.read_bytes()).hexdigest(),
                flight_interval_seconds=parent.times[[first,last]].tolist(),
                airborne_phases=[dict(first_frame=first,last_frame=last)],
                parent_hip_clearance=dict(clearance_mm=fit.clearance),continuous_dynamics_passed=False)
    (directory/'clip.json').write_text(json.dumps(meta,indent=2)+'\n')
    return Motion(directory/'motion.npz')


def sideflip_seed(source, fps=480):
    """Densify the four-hip flip with the same SLERP and joint interpolation as playback."""
    if source.metadata.get('purpose') != 'hip_layout_sideflip_collocation':
        raise ValueError('需要四髋映射的侧翻动力学轨迹')
    plant = JumpRetarget.motor_plant()
    seed = copy(source)
    seed.fps = fps
    seed.times = np.arange(round(source.duration*fps)+1)/fps
    np.testing.assert_allclose(seed.times[-1], source.duration)
    samples = [source.sample(t, loop=False) for t in seed.times]
    seed.qpos = np.stack([s[0] for s in samples])
    seed.qvel = np.stack([s[1] for s in samples])
    # The original target_feet are IK targets. Reconstruct the actual sphere bottoms.
    seed.targets = np.empty((len(seed.times),4,3))
    for i, pose in enumerate(seed.qpos):
        plant.data.qpos[:] = pose
        mj.mj_fwdPosition(plant.model,plant.data)
        seed.targets[i] = plant.bottom()
    # Use the highest inverted pose to identify the main flight, then check
    # that the coarse input really has four-foot support on both sides.
    at_knots = seed.targets[np.rint(source.times*fps).astype(int),:,2]
    inverted = Rotation.from_quat(np.roll(source.qpos[:,3:7],-1,axis=1)).as_matrix()[:,2,2] < -.9
    if not inverted.any():
        raise ValueError('侧翻轨迹未经过倒置姿态')
    anchor = source.times[np.argmax(np.where(inverted,source.qpos[:,2],-np.inf))]
    first, last = main_flight(at_knots.min(axis=1) > .0001, source.times, anchor)
    if first == 0 or last+1 == len(at_knots) or np.max(np.abs(
            np.vstack([at_knots[:first],at_knots[last+1:]]))) > .001:
        raise ValueError('该侧翻的支撑时序不符合四足支撑、一次腾空、四足落地')
    seed.metadata = dict(source.metadata, fps=fps,
                         flight_interval_seconds=source.times[[first,last]].tolist(),
                         parent_hip_clearance={'clearance_mm':3.})
    return seed


def audit_interpolated(seed, clearance):
    """Run the file-based inverse dynamics check on the same grid as the fit."""
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/'motion.npz'
        path.with_name('clip.json').write_text(json.dumps(seed.metadata))
        np.savez(path,qpos=seed.qpos,qvel=seed.qvel,times=seed.times,fps=seed.fps,
                 target_feet=seed.targets,joint_names=JOINTS)
        return audit_jump(Motion(path),clearance)


def coarse_sideflip(original, fit, delay, advance):
    """Warm start the dense mesh from a 120 Hz fit to the same source."""
    coarse = JumpFit(sideflip_seed(original,120))
    coarse.corridor.target = fit.corridor.target
    coarse.schedule(coarse.first+round(delay/coarse.dt), round(advance/coarse.dt),
                    four_foot_support=True)
    q, f = coarse.solve(70)
    with TemporaryDirectory() as tmp:
        clip = export(coarse,q,f,Path(tmp))
        times = fit.motion.times[:-1]
        poses = np.stack([clip.sample(t,False)[0] for t in times])
        with np.load(clip.path) as archive:
            forces = archive['support_force_xyz_N']
        indices = np.minimum(np.rint(times*clip.fps).astype(int),len(forces)-1)
        return poses, forces[indices][fit.stance].ravel()


def sideflip_degrees(poses):
    # Middle's forward axis is -Y. Follow its up vector in the lateral plane.
    up = Rotation.from_quat(np.roll(poses[:,3:7],-1,axis=1)).as_matrix()[:,:,2]
    angle = np.unwrap(np.arctan2(up[:,0],up[:,2]))
    return float(np.rad2deg(angle[-1]-angle[0]))


def refine_takeoff(source, directory, iterations, shift_seconds=None, advance_seconds=None):
    original = Motion(source)
    sideflip = original.metadata.get('purpose') == 'hip_layout_sideflip_collocation'
    if not sideflip and original.metadata.get('purpose') != 'single_jump_dynamics_preview':
        raise ValueError('全周期精修需要单跳动力学预览或四髋侧翻动力学轨迹')
    parent = sideflip_seed(original) if sideflip else original
    fit = JumpFit(parent)
    if sideflip:
        # Leave extra room for the interpolated leg meshes between nodes.
        fit.corridor.target = (fit.clearance+1.5)/1000
        # Avoid stalling at the rear thigh speed limit just before release.
        fit.speed_box = (.92,.30,.001)
    # Search paired event timings. Keep the nominal touchdown for the baseline
    # and start braking 16 ms sooner for delayed releases.
    shifts = [shift_seconds] if shift_seconds is not None else [0.,.008,.020,.032]
    trials = []
    for release in sorted(set(fit.first+round(t/fit.dt) for t in shifts)):
        advance = (round(advance_seconds/fit.dt) if advance_seconds is not None
                   else round(.016/fit.dt) if release > fit.first else 0)
        fit.schedule(release,advance,four_foot_support=sideflip)
        if sideflip and len(shifts) == 1:
            trials.append((None, release, advance, None))
        else:
            initial = fit.solve(min(iterations,8),probe=True)
            residual = fit.residual(*initial,35.)
            trials.append((float(residual@residual), release, advance, initial))
    _, release, advance, initial = min(trials)
    fit.schedule(release,advance,four_foot_support=sideflip)
    if sideflip:
        initial = coarse_sideflip(original,fit,(release-fit.first)*fit.dt,advance*fit.dt)
    q,f = fit.solve(iterations,initial)
    candidate = export(fit,q,f,directory)
    after = audit_jump(candidate,fit.clearance)
    print(json.dumps(after,indent=2),flush=True)
    bad = violations(after)
    if sideflip:
        turn = sideflip_degrees(candidate.qpos)
        if abs(turn-360) > 1.:
            bad.append('侧翻未完成一周')
        after['sideflip_degrees'] = turn
    if bad:
        raise RuntimeError('全周期复核失败，保留原轨迹。未通过项为 '+'、'.join(bad))
    before = audit_interpolated(parent,fit.clearance) if sideflip else audit_jump(parent,fit.clearance)
    report = dict(optimized=after, parent=before,
                  release_search=[dict(frame=k,landing_advance_frames=a,cost=s) for s,k,a,_ in trials],
                  solver_iterations=iterations, release_shift_s=(release-fit.first)*fit.dt,
                  landing_advance_s=advance*fit.dt,
                  joint_rms_change_deg=float(np.rad2deg(np.sqrt(np.mean(
                      (candidate.qpos[:,7:]-parent.qpos[:,7:])**2)))))
    if sideflip:
        report.update(coarse_fps=120,coarse_iterations=70,comparison_fps=parent.fps)
    (directory/'audit.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
