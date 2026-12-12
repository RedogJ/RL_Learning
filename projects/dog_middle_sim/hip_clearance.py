"""Fit constant hip abduction offsets using middle's cross-leg collision geometry."""
import mujoco
import numpy as np

from .build_model import LEGS, OUTPUT


def cross_leg_model(margin):
    spec = mujoco.MjSpec.from_file(str(OUTPUT))
    # Give each leg its own collision bit. Only distinct legs can generate contacts.
    for geom in spec.geoms:
        leg = geom.name.split('_')[0]
        if geom.contype and leg in LEGS:
            bit = 1 << LEGS.index(leg)
            geom.contype, geom.conaffinity = bit, 15 ^ bit
            geom.margin = margin
        else:
            geom.contype = geom.conaffinity = 0
    return spec.compile()


def fit_hip_offsets(poses, fps, clearance):
    model = cross_leg_model(clearance + .002)
    data = mujoco.MjData(model)
    joints = [model.joint(f'{leg}_UP_joint1').id for leg in LEGS]
    hips = model.jnt_qposadr[joints]
    geom_legs = [model.geom(g).name.split('_')[0] for g in range(model.ngeom)]
    # Middle's left is +X. The signed derivative of a downward rod sets the outward sense.
    mujoco.mj_kinematics(model, data)
    outward = -np.sign(data.xaxis[joints, 1]) * np.array([1., -1., 1., -1.])
    if np.any(outward == 0):
        raise ValueError('无法从髋外摆轴确定朝外方向')
    subdivisions = max(1, int(np.ceil(480 / fps)))
    phase = np.arange(subdivisions) / subdivisions
    angles = (poses[:-1, None, 7:] + phase[None, :, None] * np.diff(poses[:, 7:], axis=0)[:, None, :])
    angles = angles.reshape(-1, model.nv - 6)
    offsets = np.zeros(4)

    def inspect(candidate, pair=None, stop_at=None):
        minimum = np.inf
        colliding = 0
        for q in angles:
            data.qpos[7:] = q
            data.qpos[hips] += candidate
            mujoco.mj_kinematics(model, data)
            mujoco.mj_collision(model, data)
            gap = min((c.dist for c in data.contact
                       if pair is None or {geom_legs[c.geom1], geom_legs[c.geom2]} == pair),
                      default=np.inf)
            colliding += int(gap < 0)
            minimum = min(minimum, gap)
            if stop_at is not None and minimum < stop_at:
                break
        return minimum, colliding

    before, count = inspect(offsets)
    # Preserve dynamics of the four source signals, including their asymmetry. Only
    # the front and rear pairs' constant outward biases are free.
    for i in (0, 2):
        selection = slice(i, i+2)
        pair = set(LEGS[selection])
        direction = outward[selection]
        limits = model.jnt_range[joints[selection]]
        q = poses[:, hips[selection]]
        room = np.where(direction > 0, limits[:, 1]-q.max(axis=0), q.min(axis=0)-limits[:, 0])
        maximum = room.min()
        def feasible(amount):
            candidate = offsets.copy()
            candidate[selection] = direction * amount
            # Allow half a millimetre for clearance variation between samples.
            target = clearance + .0005
            return inspect(candidate, pair, stop_at=target)[0] >= target

        if feasible(0.):
            continue
        low = 0.
        for high in np.r_[np.arange(np.deg2rad(2), maximum, np.deg2rad(2)), maximum]:
            if feasible(high):
                break
            low = high
        else:
            raise ValueError(f'{LEGS[selection]} 髋外摆允许范围内没有找到足够间隙')
        while high-low > np.deg2rad(.01):
            mid = (low+high)/2
            if feasible(mid):
                high = mid
            else:
                low = mid
        offsets[selection] = direction * high
    after, remaining = inspect(offsets)
    if after < clearance:
        raise ValueError('只调整髋后仍存在跨腿间隙不足，未导出')
    return offsets, dict(clearance_mm=1000*clearance, audit_hz=fps*subdivisions,
                         samples=len(angles), colliding_before=count, colliding_after=remaining,
                         min_gap_before_mm=1000*before if np.isfinite(before) else None,
                         min_gap_after_mm=1000*after if np.isfinite(after) else None,
                         offsets_deg=dict(zip(LEGS, np.rad2deg(offsets).tolist())))


def measure_cross_leg_gaps(poses, fps, reference_mm):
    """Report separations on the exported interpolation for comparison with its parent."""
    margin = reference_mm/1000 + .03
    model = cross_leg_model(margin)
    data = mujoco.MjData(model)
    joints = poses[:, 7:]
    phase = np.arange(4)/4
    samples = joints[:-1, None, :] + phase[None, :, None] * np.diff(joints, axis=0)[:, None, :]
    gaps = []
    for angles in samples.reshape(-1, joints.shape[1]):
        data.qpos[7:] = angles
        mujoco.mj_kinematics(model, data)
        mujoco.mj_collision(model, data)
        gaps.append(min((contact.dist for contact in data.contact), default=np.inf))
    gaps = np.asarray(gaps)
    minimum = gaps.min()
    return dict(parent_clearance_mm=reference_mm, hz=4*fps, samples=len(gaps),
                minimum_mm=float(1000*minimum) if np.isfinite(minimum) else None,
                below_parent_clearance=int(np.sum(gaps < reference_mm/1000)),
                colliding=int(np.sum(gaps < 0)),
                worst_time_s=float(gaps.argmin()/(4*fps)) if np.isfinite(minimum) else None)


class HipCorridor:
    """Linearized joint-space clearance limits for the kinematic projection."""
    def __init__(self, clearance_mm):
        self.target = (clearance_mm + .5)/1000
        self.model = cross_leg_model(self.target + .002)
        self.data = mujoco.MjData(self.model)

    def limits(self, poses):
        # A closest-pair separating plane in joint coordinates. The common base
        # cancels, so only the twelve joint coordinates participate.
        m, d = self.model, self.data
        gradient = np.zeros((len(poses),1,12))
        error = np.zeros(len(poses))
        jac = np.empty((2,3,m.nv))
        for k, pose in enumerate(poses):
            d.qpos[7:] = pose[7:]
            mujoco.mj_kinematics(m,d)
            mujoco.mj_comPos(m,d)
            mujoco.mj_collision(m,d)
            c = min(d.contact, key=lambda x:x.dist, default=None)
            if c is None or c.dist >= self.target:
                continue
            for i,g in enumerate((c.geom1,c.geom2)):
                mujoco.mj_jac(m,d,jac[i],None,c.pos,m.geom_bodyid[g])
            gradient[k,0] = c.frame[:3] @ (jac[1]-jac[0])[:,6:]
            error[k] = c.dist - self.target
        return error, gradient
