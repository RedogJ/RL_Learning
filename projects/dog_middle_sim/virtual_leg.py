"""Kinematic Go2 → middle retarget through directional hip-to-foot workspaces."""
import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np
from scipy.optimize import least_squares

from .build_model import JOINTS, LEGS, OUTPUT, ROOT, SOURCE as MIDDLE_URDF
from .retarget import B, body_reference, cycle_joint_angles, quaternion, rotation, source_cycle

GO = ROOT / 'assets/unitree_model/Go2/mjcf/go2.xml'
BASE = Path(__file__).resolve().parent / 'data'
SOURCE = ROOT / 'projects/go2_mujoco_mimic/data/kine2go/solo8_jump_forward_b/motion.npy'


def rotate_about(axis, angles, point):
    angles = np.asarray(angles)[..., None]
    return (point * np.cos(angles) + np.cross(axis, point) * np.sin(angles)
            + np.sum(point * axis, axis=-1, keepdims=True) * axis * (1 - np.cos(angles)))


class Leg:
    """Three hinges: abduction followed by two parallel pitch hinges, with their actual offsets."""

    def __init__(self, model, names, foot_name):
        self.model = model
        self.data = mujoco.MjData(model)
        self.jids = np.array([model.joint(name).id for name in names])
        self.qids = model.jnt_qposadr[self.jids]
        self.foot = model.geom(foot_name).id
        self.limits = model.jnt_range[self.jids]
        self.data.qpos[:7] = [0, 0, 0, 1, 0, 0, 0]
        self.data.qpos[self.qids] = 0.
        mujoco.mj_kinematics(model, self.data)
        hip, thigh, knee = self.data.xanchor[self.jids]
        self.hip = hip.copy()
        self.offset = thigh - hip
        self.upper = knee - thigh
        self.lower = self.data.geom_xpos[self.foot] - knee
        self.a, self.b, c = self.data.xaxis[self.jids].copy()
        self.knee_sign = self.b @ c
        if abs(self.a @ self.b) > 1e-9 or abs(abs(self.knee_sign)-1) > 1e-9:
            raise ValueError('需要两根正交髋轴和与第二髋轴平行的膝轴')
        self.max_length = sum(np.linalg.norm(x) for x in (self.offset, self.upper, self.lower))

    def vector(self, angles):
        self.data.qpos[self.qids] = angles
        mujoco.mj_kinematics(self.model, self.data)
        return self.data.geom_xpos[self.foot] - self.data.xanchor[self.jids[0]]

    def inverse(self, points):
        """Both abduction and knee branches for each requested vector; invalid solutions are NaN."""
        points = np.atleast_2d(points)
        a, b = self.a, self.b
        offset = (self.offset + self.upper + self.lower) @ b
        x, y = points @ b, -np.cross(a, points) @ b
        with np.errstate(invalid='ignore', divide='ignore'):
            c1 = offset / np.hypot(x, y)
            theta1 = np.arctan2(y, x)[:, None] + np.arccos(np.clip(c1, -1, 1))[:, None]*np.array([1, -1])
            local = rotate_about(a, -theta1, points[:, None, :]) - self.offset
            side = local - (local @ b)[..., None]*b
            u = self.upper - (self.upper @ b)*b
            v = self.lower - (self.lower @ b)*b
            z = (np.sum(side**2, axis=-1) - u@u - v@v) / (2*np.linalg.norm(u)*np.linalg.norm(v))
            knee = np.arctan2(u @ np.cross(b, v), u @ v) + np.arccos(np.clip(z, -1, 1))[..., None]*np.array([1, -1])
            arm = u + rotate_about(b, knee, v)
            theta2 = np.arctan2(np.cross(arm, side[:, :, None, :]) @ b,
                                np.sum(arm*side[:, :, None, :], axis=-1))
            angles = np.stack(np.broadcast_arrays(theta1[..., None], theta2, knee*self.knee_sign), axis=-1)
        mid = self.limits.mean(axis=1)
        angles = mid + (angles-mid+np.pi) % (2*np.pi)-np.pi
        valid = ((abs(c1) <= 1+1e-10)[:, None, None] & (abs(z) <= 1+1e-10)[..., None]
                 & np.all((angles >= self.limits[:, 0]-1e-10) & (angles <= self.limits[:, 1]+1e-10), axis=-1))
        return np.where(valid[..., None], angles, np.nan).reshape(len(points), 4, 3)

    def ray(self, direction, measured=None):
        # Resolve disconnected reachable intervals rather than bridging an IK gap.
        samples = np.linspace(1e-5, self.max_length, 1025)
        if measured is not None:
            samples = np.unique(np.r_[samples, measured])
        hits = np.flatnonzero(np.isfinite(self.inverse(samples[:, None]*direction)[:, :, 0]).any(axis=1))
        if not len(hits):
            return None
        runs = np.split(hits, np.where(np.diff(hits)>1)[0]+1)
        if measured is None:
            chosen = max(runs, key=lambda ix: samples[ix[-1]]-samples[ix[0]])
        else:
            chosen = min(runs, key=lambda ix: abs(np.clip(measured, samples[ix[0]], samples[ix[-1]])-measured))
        return samples[chosen[[0, -1]]]


def continuous_angles(branches, nominal, floor_cost=None, step_limit=None):
    # Solve the periodic shortest path across the finite IK branches.
    first = branches[0]
    best_cost = np.inf
    for start in range(len(first)):
        cost = np.full(len(first), np.inf)
        cost[start] = 0. if floor_cost is None else floor_cost[0][start]
        parents = []
        for t, (prev, cur) in enumerate(zip(branches[:-1], branches[1:]), 1):
            delta = cur[:, None]-prev[None, :]
            step = np.sum(delta**2, axis=-1) + cost
            if step_limit is not None:
                step[np.any(abs(delta)>step_limit, axis=-1)] = np.inf
            parent = step.argmin(axis=1)
            cost = step[np.arange(len(cur)), parent] + .0001*np.sum((cur-nominal)**2, axis=1)
            if floor_cost is not None:
                cost += floor_cost[t]
            parents.append(parent)
        cost += np.sum((branches[-1]-first[start])**2, axis=1)
        if step_limit is not None:
            cost[np.any(abs(branches[-1]-first[start])>step_limit, axis=1)] = np.inf
        end = int(cost.argmin())
        if cost[end] < best_cost:
            best_cost = cost[end]
            path = [end]
            for parent in reversed(parents):
                path.append(parent[path[-1]])
            result = np.array([pts[i] for pts, i in zip(branches, reversed(path))])
    if not np.isfinite(best_cost):
        raise ValueError("没有满足关节限速的周期逆解分支")
    return np.vstack([result, result[0]])


def retarget(dest, source=SOURCE):
    frames = np.load(source, allow_pickle=False)
    if frames.ndim != 2 or frames.shape[1] != 61 or not np.isfinite(frames).all():
        raise ValueError('需要有限的 Go2 (T, 61) 参考轨迹')
    config_path = source.with_name('config.json')
    config = json.loads(config_path.read_text()) if config_path.exists() else {}
    start, stop = config.get('policy_cfg', {}).get('motion_range', [0, len(frames)])
    start, stop, _ = slice(start, stop).indices(len(frames))
    frames = frames[start:stop].astype(float)
    fps = float(json.loads(source.with_name('clip.json').read_text())['fps'])
    if len(frames) < 4 or not np.isfinite(fps) or fps <= 0:
        raise ValueError('参考帧范围或 fps 无效')
    pos, rot, _, bottoms, _, yaw = source_cycle(frames)
    joints = cycle_joint_angles(frames).reshape(-1,4,3)
    go = mujoco.MjModel.from_xml_path(str(GO))
    model = mujoco.MjModel.from_xml_path(str(OUTPUT))
    nominal = model.key('stand').qpos.copy()
    n = len(frames)
    poses = np.tile(nominal,(n,1))
    src_rods, target_rods, actual_rods, bounds, fractions = [], [], [], [], []
    branch_sets = []
    stats = {}
    for i, name in enumerate(LEGS):
        src = Leg(go, [f'{name}_{part}_joint' for part in ('hip','thigh','calf')], name)
        dst = Leg(model, JOINTS[i*3:i*3+3], f'{name}_foot_sphere')
        vectors = np.array([src.vector(q) for q in joints[:, i]])
        choices, targets, ranges, ratios = [], [], [], []
        missed = limited = 0
        for vector in vectors[:-1]:
            length = np.linalg.norm(vector)
            unit = vector/length
            direction = B @ unit
            sr = src.ray(unit, length)
            if sr is None or np.ptp(sr)<1e-8:
                raise ValueError(f'{name} 源模型没有可用的径向行程')
            raw = (length-sr[0])/np.ptp(sr)
            limited += int(raw < -1e-5 or raw > 1+1e-5)
            ratio = np.clip(raw,0,1)
            tr = dst.ray(direction)
            if tr is None:
                # Keep the original desired direction in the audit. Track its nearest
                # direction at bounded IK and record this projection explicitly.
                def angle_error(angles):
                    v = dst.vector(angles)
                    return v/np.linalg.norm(v)-direction
                sol = least_squares(angle_error, nominal[dst.qids], bounds=dst.limits.T)
                v = dst.vector(sol.x)
                target_direction = v/np.linalg.norm(v)
                tr = dst.ray(target_direction,np.linalg.norm(v))
                if tr is None:
                    raise ValueError(f'{name} 投影方向仍不可达')
                missed += 1
            else:
                target_direction = direction
            length_target = tr[0]+ratio*np.ptp(tr)
            solutions = dst.inverse(target_direction*length_target)[0]
            valid = solutions[np.isfinite(solutions).all(axis=1)]
            if not len(valid):
                raise ValueError(f'{name} 目标在不连通的逆解范围内')
            choices.append(valid)
            targets.append(direction*length_target)
            ranges.append([*sr,*tr])
            ratios.append(ratio)
        branch_sets.append((dst, choices))
        solved = continuous_angles(choices, nominal[dst.qids])
        poses[:,dst.qids] = solved
        actual = np.array([dst.vector(q) for q in solved])
        target = np.array(targets+[targets[0]])
        angle = np.rad2deg(np.arctan2(np.linalg.norm(np.cross(actual,target),axis=1), (actual*target).sum(axis=1)))
        delta = np.linalg.norm(actual,axis=1)-np.linalg.norm(target,axis=1)
        stats[name] = dict(max_angle_deg=float(angle.max()), max_length_error_mm=float(max(abs(delta))*1000),
                           max_step_deg=float(np.rad2deg(abs(np.diff(solved,axis=0))).max()),
                           direction_projected_frames=missed,source_extension_clipped_frames=limited)
        src_rods.append(vectors);target_rods.append(target);actual_rods.append(actual)
        bounds.append(ranges+[ranges[0]]);fractions.append(ratios+[ratios[0]])
    src_rods,target_rods,actual_rods,bounds,fractions = [np.swapaxes(x,0,1) for x in
                                                          (src_rods,target_rods,actual_rods,bounds,fractions)]
    scale = np.median(np.linalg.norm(actual_rods[:-1],axis=2)/np.linalg.norm(src_rods[:-1],axis=2))
    poses[:,:7] = body_reference(nominal,pos,rot,scale,1.)
    data=mujoco.MjData(model)
    feet=[model.geom(f'{l}_foot_sphere').id for l in LEGS]
    radii=model.geom_size[feet,0]
    meshes = [(g, model.mesh_vert[start:start+model.mesh_vertnum[mid]])
              for g, mid in enumerate(model.geom_dataid) if mid >= 0 and model.geom_contype[g]
              for start in [model.mesh_vertadr[mid]]]
    nonfoot_floor = []
    foot_xyz=[]
    for qp,bot in zip(poses,bottoms):
        data.qpos[:]=qp
        mujoco.mj_kinematics(model,data)
        points=data.geom_xpos[feet].copy()
        points[:,2]-=radii
        # Choose the freely translating root height after IK to reproduce the
        # source's lowest sole clearance; foot contact is a geometric observation.
        dz=scale*max(0.,bot.min())-points[:,2].min()
        qp[2]+=dz
        points[:,2]+=dz
        foot_xyz.append(points)
    # All IK branches give the same foot position. Prefer branches that keep the
    # actual lower-leg and motor housings clear of the floor at the chosen root height.
    limits = ET.parse(MIDDLE_URDF).getroot()
    for i, (leg, choices) in enumerate(branch_sets):
        leg_meshes = [(g, vs) for g, vs in meshes if model.geom(g).name.startswith(LEGS[i]+'_')]
        floor_cost = []
        for qp, options in zip(poses, choices):
            data.qpos[:] = qp
            penalties = []
            for option in options:
                data.qpos[leg.qids] = option
                mujoco.mj_kinematics(model, data)
                lowest = min(data.geom_xpos[g, 2] + (vs @ data.geom_xmat[g].reshape(3, 3)[2]).min()
                             for g, vs in leg_meshes)
                penalties.append((min(0.,lowest)/.001)**2)
            floor_cost.append(np.array(penalties))
        speed = np.array([float(limits.find(f"./joint[@name='{model.joint(j).name}']/limit").get('velocity'))
                          for j in leg.jids])
        solved = continuous_angles(choices, nominal[leg.qids], floor_cost, speed/fps)
        poses[:,leg.qids] = solved
        np.testing.assert_allclose([leg.vector(angles) for angles in solved], actual_rods[:,i], atol=1e-8)
        stats[LEGS[i]]['max_step_deg'] = float(np.rad2deg(abs(np.diff(solved,axis=0))).max())
    worst_mesh = None
    for frame, qp in enumerate(poses):
        data.qpos[:] = qp
        mujoco.mj_kinematics(model, data)
        lowest, gid = min((data.geom_xpos[g, 2] + (vs @ data.geom_xmat[g].reshape(3, 3)[2]).min(), g)
                          for g, vs in meshes)
        if not nonfoot_floor or lowest < min(nonfoot_floor):
            worst_mesh = dict(geom=model.geom(gid).name, frame=frame)
        nonfoot_floor.append(lowest)
    vel=np.empty((n,model.nv))
    for i in range(n-1):
        mujoco.mj_differentiatePos(model,vel[i],1/fps,poses[i],poses[i+1])
    vel[-1]=vel[0]
    vel[-1,:3]=rotation(poses[-1,3:7]).apply(rotation(poses[0,3:7]).inv().apply(vel[0,:3]))
    meta=dict(format='middle_motion_v1',purpose='virtual_leg_kinematic_preview',source_frames=[start,stop],
              source=str(source.relative_to(ROOT)),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
              model_sha256=hashlib.sha256(OUTPUT.read_bytes()).hexdigest(),cycle_delta_yaw_rad=float(yaw),
              joint_cycle_gap_rad=float(abs(poses[-1,7:]-poses[0,7:]).max()),root_translation_scale=float(scale),
              fps=fps,duration_seconds=(n-1)/fps,continuous_dynamics_passed=False,legs=stats)
    # Contact metrics use only the 74 independent frames. 3 mm is a geometric
    # comparison threshold for these clips, not a force sensor or load estimate.
    foot_xyz = np.asarray(foot_xyz)
    threshold = .003
    source_contact = bottoms[:-1] <= threshold
    target_contact = foot_xyz[:-1, :, 2] <= threshold
    for i, name in enumerate(LEGS):
        columns = slice(3*i, 3*i+3)
        speed_limit = [float(limits.find(f"./joint[@name='{joint}']/limit").get('velocity'))
                       for joint in JOINTS[columns]]
        stats[name].update(
            source_contact_frames=int(source_contact[:, i].sum()),
            middle_contact_frames=int(target_contact[:, i].sum()),
            matched_contact_frames=int((source_contact[:, i] & target_contact[:, i]).sum()),
            minimum_sole_height_mm=float(foot_xyz[:, i, 2].min()*1000),
            max_speed_ratio=float(np.max(abs(vel[:-1, 6:][:, columns])/speed_limit)),
        )
    airborne = np.flatnonzero(~source_contact.any(axis=1))
    phases = []
    for ids in np.split(airborne, np.flatnonzero(np.diff(airborne)>1)+1):
        if not len(ids):
            continue
        src_dir = src_rods[ids] @ B.T
        actual = actual_rods[ids]
        angle = np.rad2deg(np.arctan2(np.linalg.norm(np.cross(src_dir, actual), axis=2),
                                      np.sum(src_dir*actual, axis=2)))
        length_error = abs(np.linalg.norm(actual,axis=2)-np.linalg.norm(target_rods[ids],axis=2))
        phases.append(dict(first_frame=int(ids[0]), last_frame=int(ids[-1]),
                           min_extension_by_leg=fractions[ids].min(axis=0).tolist(),
                           max_extension_by_leg=fractions[ids].max(axis=0).tolist(),
                           max_angle_error_deg_by_leg=angle.max(axis=0).tolist(),
                           max_length_error_mm_by_leg=(1000*length_error.max(axis=0)).tolist()))
    meta.update(leg_order=list(LEGS), contact_threshold_m=threshold,
                minimum_nonfoot_height_mm=float(min(nonfoot_floor)*1000), worst_mesh=worst_mesh,
                radial_range_samples=1025, airborne_phases=phases)
    np.savez_compressed(dest/'motion.npz',qpos=poses,qvel=vel,times=np.arange(n)/fps,fps=fps,
                        target_feet=foot_xyz,joint_names=JOINTS,go2_qpos=np.column_stack([pos,quaternion(rot),joints.reshape(n,12)]),
                        source_rods=src_rods,target_rods=target_rods,actual_rods=actual_rods,
                        radial_ranges_m=bounds,extension_fraction=fractions,source_foot_bottom_z=bottoms)
    (dest/'clip.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(json.dumps(stats,indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hip-layout', action='store_true', help='用四个活动髋俯仰轴心映射，并保留屈膝侧')
    parser.add_argument('--hip-clearance-mm', type=float, default=0., help='髋布局模式下的跨腿间隙，0 沿用原映射')
    parser.add_argument('--source', type=Path, help='Go2 参考 motion.npy')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if not np.isfinite(args.hip_clearance_mm) or args.hip_clearance_mm < 0 or (args.hip_clearance_mm and not args.hip_layout):
        parser.error('--hip-clearance-mm 需要非负有限值，启用时需要 --hip-layout')
    if args.source and not args.output:
        parser.error('指定源轨迹时请用 --output 指定新参考目录')
    if args.output is None:
        args.output = BASE / ('go2_jump_forward_b_hip_layout' if args.hip_layout else 'go2_jump_forward_b_virtual_leg')
    if args.output.exists():
        parser.error('输出目录已存在，请选择新的目录')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        dest=Path(tmp)/'reference'
        dest.mkdir()
        if args.hip_layout:
            from .hip_layout import retarget_with_hips
            if args.source:
                seed = Path(tmp)/'seed'
                seed.mkdir()
                retarget(seed, args.source.resolve())
                retarget_with_hips(dest, seed/'motion.npz', clearance=args.hip_clearance_mm/1000)
            else:
                retarget_with_hips(dest, clearance=args.hip_clearance_mm/1000)
        else:
            retarget(dest, args.source.resolve() if args.source else SOURCE)
        dest.rename(args.output)


if __name__=='__main__':
    main()
