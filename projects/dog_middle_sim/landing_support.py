"""Local contact/pose collocation on the stance intervals of the hip-layout jump."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np
from scipy import sparse
from scipy.interpolate import BSpline
from scipy.optimize import linprog
from scipy.spatial.transform import Rotation

from .build_model import JOINTS, LEGS
from .check_dynamics import force_rays, minimum_load
from .jump_spline import JumpSpline
from .optimize_jump import JumpRetarget
from .reference import Motion

BASE = Path(__file__).resolve().parent/'data'
POSE_SCALE = np.r_[np.full(3, .018), np.full(3, .09), np.full(12, .14)]
# Per-foot generators inside the Coulomb cone. Coefficients are nonnegative.
DIRECTIONS = np.column_stack([np.cos(np.arange(8)*np.pi/4), np.sin(np.arange(8)*np.pi/4), np.ones(8)])


def angular_map(angles, rates):
    r, p = angles[:2]
    sr, cr, sp, cp = np.sin(r), np.cos(r), np.sin(p), np.cos(p)
    matrix = np.array([[1, 0, -sp], [0, cr, sr*cp], [0, -sr, cr*cp]])
    rd, pd, yd = rates
    bias = np.array([-cp*pd*yd, -sr*rd*pd+(cr*cp*rd-sr*sp*pd)*yd,
                     -cr*rd*pd+(-sr*cp*rd-cr*sp*pd)*yd])
    return matrix, bias


class Landing:
    def __init__(self, path):
        self.motion = Motion(path)
        meta = self.motion.metadata
        if meta.get('purpose') != 'virtual_leg_ballistic_com_preview':
            raise ValueError('输入必须包含周期弹道质心样条')
        plant = JumpRetarget.__new__(JumpRetarget)
        plant.motor_vmc = True
        plant.initialize_model()
        self.plant = plant
        self.m, self.d = plant.model, plant.data
        self.spline = JumpSpline(self.m, self.motion.delta_yaw, self.motion.delta_translation)
        with np.load(path) as archive:
            self.nodes = archive['ballistic_com_nodes']
        self.n = len(self.nodes)
        self.dt = 1/meta['original_fps']
        self.acc = self.spline.accelerations(self.nodes,self.dt)
        self.air = np.isin(np.arange(self.n), meta['flight_knots'])
        self.rays = DIRECTIONS[None,:,:]*np.column_stack([plant.mu,plant.mu,np.ones(4)])[:,None,:]
        # Match the original 60 Hz hip-layout audit for before/after comparisons.
        audit = json.loads(path.with_name('audit.json').read_text())
        self.tol = np.repeat(audit['base_tolerance_N_Nm'],3)

    def seed(self, t):
        logical = int(np.floor(t))
        i = logical % self.n
        j = (i+1) % self.n
        s = self.spline
        x,v,a = s.cubic(self.nodes[i],self.nodes[j] if j else s.shift(self.nodes[0]),
                        self.acc[i],self.acc[j] if j else s.rotate(self.acc[0]),self.dt,t-logical)
        if logical >= self.n:
            x,v,a = s.shift(x),s.rotate(v),s.rotate(a)
        p,w,alpha = s.state(x,v,a)
        x[:3],v[:3],a[:3] = p[:3],w[:3],alpha[:3]
        return np.stack([x,v,a])

    def physics(self, state):
        x,v,a = state
        am, bias = angular_map(x[3:6],v[3:6])
        p = np.r_[x[:3],np.roll(Rotation.from_euler('xyz',x[3:6]).as_quat(),1),x[6:]]
        w,alpha = v.copy(),a.copy()
        w[3:6] = am @ v[3:6]
        alpha[3:6] = am @ a[3:6]+bias
        m,d = self.m,self.d
        d.qpos[:],d.qvel[:] = p,w
        mj.mj_forward(m,d)
        load = np.empty(m.nv)
        mj.mj_mulM(m,d,load,alpha)
        load += d.qfrc_bias-d.qfrc_passive
        feet = self.plant.bottom()
        jac = np.empty((4,3,m.nv))
        for i,g in enumerate(self.plant.feet):
            mj.mj_jac(m,d,jac[i],None,feet[i],m.geom_bodyid[g])
        return p,w,load,feet,jac

    def features(self,state,leg_ids,force):
        _,w,load,feet,jac = self.physics(state)
        torque = load - np.einsum('icd,ic->d',jac[leg_ids],force)
        gen = np.einsum('icd,irc->dir',jac[leg_ids],self.rays[leg_ids]).reshape(18,-1)
        return np.r_[torque,feet[:,2],(jac[leg_ids]@w)[:,:2].ravel()],gen

    def audit(self,state):
        p,w,f,feet,jac = self.physics(state)
        d,m,plant = self.d,self.m,self.plant
        moving = abs(w[6:]) > 1e-5
        dry = m.dof_frictionloss[6:]
        f[6:] += np.where(moving,dry*np.sign(w[6:]),0.)
        active = abs(feet[:,2]) <= .0001
        resp = force_rays(m,d,plant.feet[active],m.geom('ground').id,False)
        ratio = minimum_load(resp,f,plant.limits,np.where(moving,0.,dry),self.tol,np.ones(12,bool))
        mesh = min(d.geom_xpos[g,2]+(verts @ d.geom_xmat[g].reshape(3,3)[2]).min()
                   for g,verts in plant.meshes)
        # Physical knee side in the body's sagittal plane.
        hip,knee = d.xanchor[2::3],d.xanchor[3::3]
        frame = d.xmat[m.body('BODY').id].reshape(3,3)
        rod = (d.geom_xpos[plant.feet]-hip)@frame
        upper = (knee-hip)@frame
        bend = (upper[:,1]*rod[:,2]-upper[:,2]*rod[:,1])/np.hypot(rod[:,1],rod[:,2])
        slip = np.linalg.norm((jac@w)[:,:2],axis=1)
        valid_geom = min(mesh,feet[:,2].min()) >= -.0001
        valid_joint = (np.all(abs(w[6:]) <= plant.speed) and np.all(p[7:] >= plant.bounds[:,0])
                       and np.all(p[7:] <= plant.bounds[:,1]) and np.all(bend < 0))
        return dict(ok=bool(ratio <= 1.000001 and valid_geom and valid_joint),
                    force_ok=bool(ratio <= 1.000001), motor_ratio=float(ratio) if np.isfinite(ratio) else None,
                    foot_tangent_speed_m_s=slip.tolist(), required_Fz_N=float(f[2]), feet_mm=(1000*feet[:,2]).tolist(), mesh_mm=float(mesh*1000),
                    joint_ok=bool(valid_joint), min_limit_margin_deg=float(np.rad2deg(np.minimum(
                        p[7:]-plant.bounds[:,0],plant.bounds[:,1]-p[7:]).min())),
                    speed_ratio=float(np.max(abs(w[6:])/plant.speed)), max_bend_mm=float(1000*bend.max()))


class Stance:
    def __init__(self, problem, start, end, *, seed=None, flight=None, refine=False,
                 swing_hip_reference=None, swing_hip_weight=0.0):
        self.p, self.start, self.end = problem,start,end
        # Compact C2 correction: value, velocity and acceleration vanish at both flight boundaries.
        self.refine = refine
        step = .5 if refine else 1.
        breaks = np.arange(start+step,end,step)
        knots = np.r_[[start]*4,breaks,[end]*4]
        self.curve = BSpline(knots,np.eye(len(knots)-4)[:,3:-3],3)
        self.nc = self.curve.c.shape[1]
        sample_step = .125 if refine else .25
        self.times = np.arange(start+sample_step,end,sample_step)
        seed = problem.seed if seed is None else seed
        self.seeds = [seed(t) for t in self.times]
        self.maps = [self.basis(t) for t in self.times]
        self.ids = []
        for t, seed in zip(self.times, self.seeds):
            if flight is not None and flight[0] <= t <= flight[1]:
                self.ids.append(np.empty(0, dtype=int))
                continue
            heights = problem.physics(seed)[3][:,2]
            # Landing order emerges from the reference; nearby feet can share the load.
            self.ids.append(np.flatnonzero(heights <= heights.min()+.016))
        self.force = [np.zeros((len(ids),8)) for ids in self.ids]
        self.coef = np.zeros((self.nc,18))
        self.swing_hip_weight = swing_hip_weight
        self.hip_targets = {}
        if not np.isfinite(swing_hip_weight) or swing_hip_weight < 0:
            raise ValueError('摆动髋参考权重必须为有限非负数')
        if swing_hip_weight:
            if swing_hip_reference is None:
                raise ValueError('启用摆动髋跟踪需要提供运动学参考')
            for t, support in zip(self.times, self.ids):
                swing = np.setdiff1d(np.arange(4), support, assume_unique=True)
                if swing.size:
                    # Each leg starts with its hip abduction joint, after the six base coordinates.
                    self.hip_targets[t] = (6 + 3 * swing, swing_hip_reference(t)[swing])

    def basis(self,t):
        return np.stack([self.curve(t,nu=i)/self.p.dt**i for i in range(3)])

    def solve(self,iterations, *, method='highs'):
        p = self.p
        nc = self.coef.size
        for it in range(iterations):
            blocks,limits,penalties,force_sizes = [],[],[],[]
            for t,base,basis,ids,rays in zip(self.times,self.seeds,self.maps,self.ids,self.force):
                state = base+(basis@self.coef)*POSE_SCALE
                f = np.einsum('ir,irc->ic',rays,p.rays[ids])
                y,gen = p.features(state,ids,f)
                deriv = np.zeros((len(y),self.nc,18))
                for order,eps in enumerate([1e-6,1e-4,.03]):
                    for j in range(18):
                        shifted = state.copy()
                        shifted[order,j] += eps
                        val,_ = p.features(shifted,ids,f)
                        deriv[:,:,j] += (val-y)[:,None]/eps*basis[order]*POSE_SCALE[j]
                # Include the mesh height with a local point Jacobian; trust region limits the linearization.
                p.physics(state)
                g,vtx = min(((g,vs[(vs@p.d.geom_xmat[g].reshape(3,3)[2]).argmin()]) for g,vs in p.plant.meshes),
                            key=lambda gv:p.d.geom_xpos[gv[0],2]+p.d.geom_xmat[gv[0]].reshape(3,3)[2]@gv[1])
                point = p.d.geom_xpos[g]+p.d.geom_xmat[g].reshape(3,3)@vtx
                jac=np.empty((3,18))
                mj.mj_jac(p.m,p.d,jac,None,point,p.m.geom_bodyid[g])
                row=jac[2].copy()
                row[3:6] = row[3:6] @ angular_map(state[0,3:6],state[1,3:6])[0]
                dpos = np.kron(basis[0],np.eye(18))*np.tile(POSE_SCALE,self.nc)
                dvel = np.kron(basis[1],np.eye(18))*np.tile(POSE_SCALE,self.nc)
                rows=np.vstack([deriv.reshape(len(y),nc),row@dpos,dpos[6:],dvel[6:]])
                yy=np.r_[y,point[2],state[0,6:],state[1,6:]]
                # Solve for absolute force-ray coefficients, not unconstrained motor commands.
                fr=np.zeros((len(yy),rays.size)); fr[:18]=-gen
                yy[:18] += gen@rays.ravel()
                cap=p.plant.limits-p.m.dof_frictionloss[6:]-.02
                lo=np.r_[np.zeros(6),-cap,np.full(4,-.00001),np.zeros(2*len(ids)),.00005,
                         p.plant.bounds[:,0],-p.plant.speed]
                hi=np.r_[np.zeros(6),cap,np.full(4,np.inf),np.zeros(2*len(ids)),np.inf,
                         p.plant.bounds[:,1],p.plant.speed]
                hi[18+ids]=.00001
                # Relative weights are in physical units. Give the interior precedence over the
                # joins to the unmodified flight, where the reference may demand an impulse.
                weight=np.r_[np.full(3,4.),np.full(3,30.),np.full(12,20.),np.full(4,1.2e5),
                             np.full(2*len(ids),60.),8e4,np.full(12,2e3),np.full(12,40.)]
                if not len(ids):
                    # No external wrench during flight. Resolve its small residual before pose costs.
                    weight[:6] *= 40.
                if self.refine and len(ids):
                    weight[:6] *= 15.
                    weight[6:18] *= 18.
                    weight[18:22] *= 2.
                weight *= min(1.,(min(t-self.start,self.end-t)/2.5)**2)
                if t in self.hip_targets:
                    # One soft L1 residual per swing hip, in radians relative to the kinematic clip.
                    dims, targets = self.hip_targets[t]
                    rows = np.vstack((rows, dpos[dims]))
                    fr = np.vstack((fr, np.zeros((len(dims), rays.size))))
                    yy = np.r_[yy, state[0, dims]]
                    lo, hi = np.r_[lo, targets], np.r_[hi, targets]
                    weight = np.r_[weight, np.full(len(dims), self.swing_hip_weight)]
                blocks.append((rows,fr));limits.append((lo-yy,hi-yy));penalties.append(weight)
                force_sizes.append(rays.size)
            # One L1 slack per bounded row makes incompatible transition samples visible.
            lhs=sparse.hstack([sparse.vstack([sparse.csr_matrix(b[0]) for b in blocks]),
                               sparse.block_diag([b[1] for b in blocks])],format='csr')
            lo,hi = np.concatenate([x[0] for x in limits]),np.concatenate([x[1] for x in limits])
            ident=sparse.eye(len(lo),format='csr')
            A=sparse.vstack([sparse.hstack([lhs,-ident],format='csr')[np.isfinite(hi)],
                             sparse.hstack([-lhs,-ident],format='csr')[np.isfinite(lo)]])
            rhs=np.r_[hi[np.isfinite(hi)],-lo[np.isfinite(lo)]]
            trust = .4 if it<3 else .16 if it<6 else .055
            low=np.maximum(-trust,-1.5-self.coef.ravel()); high=np.minimum(trust,1.5-self.coef.ravel())
            # Minimum change and minimum positive normal load break LP ties.
            reg=sparse.hstack([sparse.eye(nc),sparse.csr_matrix((nc,sum(force_sizes)+len(lo)))])
            allA=sparse.vstack([sparse.hstack([A,sparse.csr_matrix((A.shape[0],nc))]),
                                sparse.hstack([reg,-sparse.eye(nc)]),sparse.hstack([-reg,-sparse.eye(nc)])])
            res=linprog(np.r_[np.zeros(nc),np.full(sum(force_sizes),.001),np.concatenate(penalties),
                              np.full(nc,.12)], A_ub=allA,b_ub=np.r_[rhs,np.zeros(2*nc)],
                        bounds=list(zip(low,high))+[(0,None)]*(sum(force_sizes)+len(lo)+nc),
                        method=method)
            if not res.success:
                raise RuntimeError(res.message)
            self.coef += res.x[:nc].reshape(self.coef.shape)
            cursor=nc
            for i,sz in enumerate(force_sizes):
                self.force[i]=res.x[cursor:cursor+sz].reshape(-1,8)
                cursor+=sz
            print(f'stance {self.start}..{self.end} iteration {it+1}: LP residual cost {res.fun:.2f}',flush=True)


def witness(problem,state):
    """Reallocate forces from scratch with exact base equations and bounded motors."""
    p=problem
    _,w,demand,feet,jac=p.physics(state)
    ids=np.flatnonzero(abs(feet[:,2])<=.0001)
    if not len(ids):
        return None
    response=force_rays(p.m,p.d,p.plant.feet[ids],p.m.geom('ground').id,False)
    dry=p.m.dof_frictionloss[6:]
    demand[6:]+=np.sign(w[6:])*dry
    limits=p.plant.limits
    matrix=np.column_stack([np.vstack([response[6:],-response[6:]]),-np.tile(limits,2)])
    solved=linprog(np.r_[np.zeros(response.shape[1]),1.],A_ub=matrix,b_ub=np.r_[demand[6:],-demand[6:]],
                   A_eq=np.column_stack([response[:6],np.zeros(6)]),b_eq=demand[:6],
                   bounds=[(0,None)]*response.shape[1]+[(0,1)],method='highs')
    if not solved.success:
        return None
    weights=solved.x[:-1].reshape(len(ids),16)
    angles=np.arange(16)*np.pi/8
    rays=np.column_stack([np.cos(angles),np.sin(angles),np.ones(16)])
    force=(weights@rays)*np.column_stack([p.plant.mu[ids],p.plant.mu[ids],np.ones(len(ids))])
    tau=demand[6:]-(response@weights.ravel())[6:]
    return dict(feet=[LEGS[i] for i in ids],forces_xyz_N=force.tolist(),joint_names=list(JOINTS),
                motor_Nm=tau.tolist(),peak_ratio=solved.fun,
                tangent_speed_m_s=np.linalg.norm((jac[ids]@w)[:,:2],axis=1).tolist())


def fitted_state(p,windows,t):
    state=p.seed(t)
    for win in windows:
        logical=t+p.n if t<win.start else t
        if win.start < logical < win.end:
            correction=win.basis(logical) @ win.coef * POSE_SCALE
            if logical >= p.n and t < p.n:
                correction[:,:3]=correction[:,:3]@p.spline.rotation
            state+=correction
            break
    return state


def validate_between_samples(p,windows):
    # 16 samples per 60 Hz interval; only every fourth sample participated in the fit.
    records=[p.audit(fitted_state(p,windows,k/16)) for k in range(16*p.n)]
    ok=np.array([r['ok'] for r in records])
    focus=71*16
    left=right=focus
    if ok[focus]:
        while focus-left<len(ok)-1 and ok[(left-1)%len(ok)]:
            left-=1
        while right-left<len(ok)-1 and ok[(right+1)%len(ok)]:
            right+=1
    return dict(total=len(ok), passed=int(ok.sum()), frame71_contiguous_frames=(
                    [left/16,right/16] if ok[focus] else []),
                min_sole_mm=min(min(r['feet_mm']) for r in records),
                min_mesh_mm=min(r['mesh_mm'] for r in records),
                peak_speed_ratio=max(r['speed_ratio'] for r in records),
                all_knees_keep_direction=all(r['max_bend_mm']<0 for r in records))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--motion',type=Path,default=BASE/'go2_jump_forward_b_hip_layout_com/motion.npz')
    parser.add_argument('--output',type=Path,default=BASE/'go2_jump_forward_b_hip_layout_support_dense')
    parser.add_argument('--iterations',type=int,default=14)
    args=parser.parse_args()
    if args.output.exists() or args.iterations<1:
        parser.error('请选择新的输出目录和正迭代次数')
    p=Landing(args.motion)
    flights=np.split(np.where(p.air)[0],np.where(np.diff(np.where(p.air)[0])!=1)[0]+1)
    windows=[Stance(p,group[-1],flights[(i+1)%len(flights)][0]+(p.n if i+1==len(flights) else 0))
             for i,group in enumerate(flights)]
    for win in reversed(windows):
        win.solve(args.iterations)
    poses,vel,feet,checks,before=[],[],[],[],[]
    frame71_state=None
    for tick in range(4*p.n+1):
        t=tick/4
        state=fitted_state(p,windows,t)
        q,w,_,sole,_=p.physics(state)
        poses.append(q); vel.append(w); feet.append(sole)
        if tick==71*4:
            frame71_state=state.copy()
        if tick<4*p.n:
            checks.append(p.audit(state))
            before.append(p.audit(p.seed(t)))
    def summary(records):
        chosen=records[::4]
        return dict(all_60Hz=sum(r['ok'] for r in chosen),all_240Hz=sum(r['ok'] for r in records),
                    stance_60Hz=sum(r['ok'] for k,r in enumerate(chosen) if not p.air[k]),
                    frame71=chosen[71],min_mesh_mm=min(r['mesh_mm'] for r in records),
                    min_sole_mm=min(min(r['feet_mm']) for r in records),
                    max_speed_ratio=max(r['speed_ratio'] for r in records),
                    min_joint_margin_deg=min(r['min_limit_margin_deg'] for r in records),
                    max_bend_mm=max(r['max_bend_mm'] for r in records))
    report=dict(before=summary(before),after=summary(checks),samples_240Hz=checks)
    report['frame71_witness'] = witness(p,frame71_state)
    print(json.dumps({k:report[k] for k in ('before','after')},indent=2))
    metadata=dict(p.motion.metadata,purpose='stance_collocation_preview',continuous_dynamics_passed=False,
                  parent_reference=args.motion.parent.name)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        dest=Path(tmp)/'preview';dest.mkdir()
        np.savez_compressed(dest/'motion.npz',qpos=poses,qvel=vel,target_feet=feet,times=p.motion.times,
                            fps=p.motion.fps,joint_names=JOINTS,stance=np.abs(np.asarray(feet)[:,:,2])<=.0001)
        np.savez_compressed(dest/'support_fit.npz', bounds=np.array([(w.start,w.end) for w in windows]),
                            **{f'pose_coeff_{i}':w.coef for i,w in enumerate(windows)})
        (dest/'validation.json').write_text(json.dumps(validate_between_samples(p,windows),indent=2)+'\n')
        (dest/'clip.json').write_text(json.dumps(metadata,indent=2)+'\n')
        (dest/'audit.json').write_text(json.dumps(report,allow_nan=False,indent=2)+'\n')
        dest.rename(args.output)


if __name__=='__main__':
    main()
