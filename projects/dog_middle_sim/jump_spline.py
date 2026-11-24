"""Cubic spline in whole-body COM, root Euler angles and joint angles."""
import mujoco
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu, spsolve
from scipy.spatial.transform import Rotation


class JumpSpline:
    def __init__(self, model, yaw, translation):
        self.model = model
        self.data = mujoco.MjData(model)
        self.body = model.body('BODY').id
        self.yaw = yaw
        self.rotation = Rotation.from_euler('z', yaw).as_matrix()
        self.translation = np.asarray(translation)

    def transform_points(self, points, translate=True):
        return points @ self.rotation.T + (self.translation if translate else 0.)

    def untransform_points(self, points):
        return (points-self.translation) @ self.rotation

    def rotate(self, x, direction=1):
        x = x.copy()
        x[:3] = (self.rotation if direction == 1 else self.rotation.T) @ x[:3]
        return x

    def shift(self, x, direction=1):
        result = self.rotate(x, direction)
        result[:3] += self.translation if direction == 1 else -self.rotation.T @ self.translation
        result[5] += direction*self.yaw
        return result

    def coordinates(self, qpos):
        self.data.qpos[:] = qpos
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        angles = Rotation.from_quat(np.roll(qpos[3:7], -1)).as_euler('xyz')
        return np.r_[self.data.subtree_com[self.body], angles, qpos[7:]]

    def pose(self, x):
        qpos = self.data.qpos
        roll, pitch, yaw = x[3:6]*.5
        cr, cp, cy = np.cos([roll,pitch,yaw])
        sr, sp, sy = np.sin([roll,pitch,yaw])
        qpos[:3] = 0.
        qpos[3:7] = [cr*cp*cy+sr*sp*sy, sr*cp*cy-cr*sp*sy,
                     cr*sp*cy+sr*cp*sy, cr*cp*sy-sr*sp*cy]
        qpos[7:] = x[6:]
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        qpos[:3] = x[:3]-self.data.subtree_com[self.body]
        return qpos.copy()

    def state(self, x, v, a):
        # Differentiate the smooth curve in MuJoCo's quaternion tangent space.
        h = .00015
        center = self.pose(x)
        lo = self.pose(x-h*v+.5*h*h*a)
        hi = self.pose(x+h*v+.5*h*h*a)
        back, front = np.empty(self.model.nv), np.empty(self.model.nv)
        mujoco.mj_differentiatePos(self.model, back, h, center, lo)
        mujoco.mj_differentiatePos(self.model, front, h, center, hi)
        return center, (front-back)/2, (front+back)/h

    @staticmethod
    def cubic(x0, x1, a0, a1, dt, u):
        v0 = (x1-x0)/dt - dt*(2*a0+a1)/6
        elapsed = dt*u
        delta = a1-a0
        return (x0+elapsed*(v0+elapsed*(.5*a0+u*delta/6)),
                v0+elapsed*(a0+.5*u*delta), a0+u*delta)

    def stencil(self, n, dt):
        dim = 18
        cyclic = sparse.diags([1., 0., 1.], [-1, 0, 1], shape=(n, n))
        neighbors = sparse.kron(cyclic, sparse.eye(dim), format='lil')
        wrap = np.eye(dim)
        wrap[:3, :3] = self.rotation
        neighbors[:dim, -dim:] = wrap.T
        neighbors[-dim:, :dim] = wrap
        neighbors = neighbors.tocsc()
        eye = sparse.eye(n*dim, format='csc')
        return neighbors+4*eye, (6/dt**2)*(neighbors-2*eye)

    def acceleration_map(self, n, dt):
        system, rhs = self.stencil(n, dt)
        matrix = splu(system).solve(rhs.toarray())
        matrix[np.abs(matrix) < 1e-10] = 0.
        return sparse.csr_matrix(matrix)

    def accelerations(self, q, dt):
        system, rhs = self.stencil(len(q), dt)
        offset = np.zeros_like(q)
        offset[0] = 6*(self.shift(np.zeros(18), -1))/dt**2
        offset[-1] = 6*(self.shift(np.zeros(18)))/dt**2
        return spsolve(system, rhs @ q.ravel()+offset.ravel()).reshape(q.shape)
