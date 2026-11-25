"""Recover the free base from prescribed joint motion, ballistic COM and constant angular momentum."""
import mujoco as mj
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import BPoly, CubicHermiteSpline
from scipy.optimize import root
from scipy.spatial.transform import Rotation

from .landing_support import angular_map


class FreeFlight:
    def __init__(self, problem, candidate, takeoff, landing):
        self.candidate = candidate
        self.start, self.end = takeoff, landing
        self.dt = problem.dt
        self.duration = (landing-takeoff)*self.dt
        self.model = problem.m
        self.gravity = self.model.opt.gravity.copy()
        self.data = mj.MjData(self.model)
        self.body = self.model.body('BODY').id
        self.momentum_map = np.empty((3,self.model.nv))
        times = np.arange(takeoff,landing+.5,.5)
        states = np.array([candidate(t) for t in times])
        self.joints = CubicHermiteSpline((times-takeoff)*self.dt, states[:,0,6:], states[:,1,6:])
        start, end = states[[0,-1]]
        self.initial_angles = start[0,3:6].copy()
        terminal_angles = end[0,3:6]

        def world_com(state):
            problem.physics(state)
            return problem.d.subtree_com[self.body].copy()
        self.com0 = world_com(start)
        self.velocity0 = (world_com(end)-self.com0)/self.duration - .5*self.duration*self.gravity
        problem.physics(start)
        mj.mj_angmomMat(self.model,problem.d,self.momentum_map,self.body)
        guess = self.momentum_map @ problem.d.qvel

        def end_error(momentum):
            angles = self.integrate(momentum).y[:,-1]
            return angles-terminal_angles

        fit = root(end_error,guess,tol=1e-9)
        if np.max(np.abs(end_error(fit.x))) > 1e-7:
            raise ValueError('腾空起落姿态之间的角动量边值求解未收敛')
        self.momentum = fit.x
        self.solution = self.integrate(self.momentum).sol
        # C2 joins. Position differences vanish at the endpoints (up to integration tolerance).
        self.joins = []
        for boundary, outside in [(takeoff,takeoff-2),(landing,landing+2)]:
            delta = self.state(boundary)[:,:6]-candidate(boundary)[:,:6]
            knots = sorted([boundary,outside])
            values = [delta if t==boundary else np.zeros_like(delta) for t in knots]
            self.joins.append((knots,BPoly.from_derivatives(np.array(knots)*self.dt, values)))

    def shape(self, elapsed):
        q = self.joints(elapsed)
        self.data.qpos[:] = np.r_[np.zeros(3),1.,np.zeros(3),q]
        mj.mj_kinematics(self.model,self.data)
        mj.mj_comPos(self.model,self.data)

    def integrate(self, momentum):
        def rhs(elapsed,angles):
            self.shape(elapsed)
            mj.mj_angmomMat(self.model,self.data,self.momentum_map,self.body)
            rotated = Rotation.from_euler('xyz',angles).inv().apply(momentum)
            omega = np.linalg.solve(self.momentum_map[:,3:6],
                                    rotated-self.momentum_map[:,6:] @ self.joints(elapsed,nu=1))
            return np.linalg.solve(angular_map(angles,np.zeros(3))[0],omega)
        result=solve_ivp(rhs,(0.,self.duration),self.initial_angles,method='DOP853',dense_output=True,
                         max_step=self.dt/2,rtol=5e-11,atol=2e-12)
        if not result.success:
            raise RuntimeError(result.message)
        return result

    def root_coordinates(self, elapsed):
        angles = self.solution(elapsed)
        self.shape(elapsed)
        offset = Rotation.from_euler('xyz',angles).apply(self.data.subtree_com[self.body])
        position = self.com0 + elapsed*self.velocity0 + .5*elapsed**2*self.gravity - offset
        return np.r_[position,angles]

    def state(self, frame):
        elapsed = (frame-self.start)*self.dt
        h = 5e-5
        center = self.root_coordinates(elapsed)
        low = self.root_coordinates(elapsed-h)
        high = self.root_coordinates(elapsed+h)
        free = np.stack([center,(high-low)/(2*h),(high+low-2*center)/h**2])
        joints = np.stack([self.joints(elapsed,nu=i) for i in range(3)])
        return np.column_stack([free,joints])

    def __call__(self, frame):
        if self.start <= frame <= self.end:
            return self.state(frame)
        state = self.candidate(frame)
        for (left,right), bridge in self.joins:
            if left < frame < right:
                state[:,:6] += np.stack([bridge(frame*self.dt,nu=i) for i in range(3)])
        return state
