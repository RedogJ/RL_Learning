"""Retarget forward jump B using the four moving thigh pivots of each model."""
import json

import mujoco
import numpy as np
from scipy.optimize import brentq

from .reference import Motion
from .virtual_leg import BASE, B, GO, JOINTS, LEGS, OUTPUT, MIDDLE_URDF, Leg, rotate_about
import xml.etree.ElementTree as ET


def layout_bases(hips):
    """Local forward/left tangents to each corner of the horizontal hip quadrilateral."""
    frames = []
    for i in range(4):
        forward = (hips[i % 2] - hips[2+i % 2]).copy()
        left = (hips[i & ~1] - hips[i | 1]).copy()
        forward[2] = left[2] = 0
        frame = np.column_stack([forward/np.linalg.norm(forward), left/np.linalg.norm(left), [0, 0, 1]])
        if np.linalg.det(frame) < .1:
            raise ValueError('髋布局退化或四腿顺序错误')
        frames.append(frame)
    return frames


def sagittal_options(leg, direction, knee, left):
    """At each knee angle solve hip pitch for the projected hip-to-foot direction."""
    lower = rotate_about(leg.b, knee*leg.knee_sign, leg.lower)
    arm = leg.upper + lower
    plane = arm - (arm @ leg.b)[:, None]*leg.b
    pitch = np.arctan2(np.cross(plane, direction) @ leg.b, plane @ direction)
    mid = leg.limits[1].mean()
    pitch = mid + (pitch-mid+np.pi) % (2*np.pi)-np.pi
    fold = np.sign((np.cross(leg.upper, lower) @ leg.b)*(leg.b @ left))
    return pitch, np.linalg.norm(arm, axis=1), fold


def interval(leg, direction, left, side, measured=None):
    grid = np.linspace(*leg.limits[2], 1025)
    if measured is not None:
        grid = np.unique(np.r_[grid, measured])
    pitch, radius, fold = sagittal_options(leg, direction, grid, left)
    ok = np.flatnonzero((fold == side) & (pitch >= leg.limits[1, 0]-1e-9) & (pitch <= leg.limits[1, 1]+1e-9))
    if not len(ok):
        raise ValueError('该髋—脚方向没有同侧屈膝的可达区间')
    parts = np.split(ok, np.flatnonzero(np.diff(ok) > 1)+1)
    if measured is None:
        p = max(parts, key=lambda ids: np.ptp(radius[ids]))
    else:
        p = next(ids for ids in parts if grid[ids[0]] <= measured <= grid[ids[-1]])
    return grid[p], radius[p]


def retarget_with_hips(dest, baseline=BASE/'go2_jump_forward_b_virtual_leg/motion.npz', *, clearance=0.):
    motion = Motion(baseline)
    with np.load(baseline) as data:
        source = data['go2_qpos'][:, 7:].reshape(-1, 4, 3)
        source_bottom = data['source_foot_bottom_z']
    go = mujoco.MjModel.from_xml_path(str(GO))
    middle = mujoco.MjModel.from_xml_path(str(OUTPUT))
    src = [Leg(go, [f'{l}_{p}_joint' for p in ('hip','thigh','calf')], l) for l in LEGS]
    dst = [Leg(middle, JOINTS[i*3:i*3+3], f'{l}_foot_sphere') for i,l in enumerate(LEGS)]
    poses = motion.qpos.copy()
    source_hips, target_hips, targets, lateral_errors = [], [], [], []
    for t, angles in enumerate(source[:-1]):
        src_h, dst_h, src_arms, rolls = [], [], [], []
        for a,b,q in zip(src,dst,angles):
            a.vector(q)
            h = a.data.xanchor[a.jids[1]].copy()
            src_h.append(h)
            src_arms.append(a.data.geom_xpos[a.foot]-h)
            alignment = (B @ a.a) @ b.a
            if abs(abs(alignment)-1.) > 1e-8:
                raise ValueError('两模型的髋外摆轴未对齐')
            roll = q[0]*alignment
            if not b.limits[0,0] <= roll <= b.limits[0,1]:
                raise ValueError('目标髋外摆超限')
            rolls.append(roll)
            dst_h.append(b.hip+rotate_about(b.a,roll,b.offset))
        sf, df = layout_bases(np.array(src_h)), layout_bases(np.array(dst_h))
        source_hips.append(src_h)
        target_hips.append(dst_h)
        feet_target, errors = [], []
        for i,(a,b,q) in enumerate(zip(src,dst,angles)):
            # Transport the arm through matching corners; its length is determined
            # separately by the target leg's own workspace on this bending branch.
            mapped = df[i] @ np.linalg.solve(sf[i], src_arms[i])
            local = rotate_about(b.a,-rolls[i],mapped)
            src_local = rotate_about(a.a,-q[0],src_arms[i])
            left = np.array([0.,1.,0.])
            side = sagittal_options(a,src_local,q[2:3],left)[2][0]
            _, sr = interval(a,src_local,left,side,q[2])
            frac = (np.linalg.norm(src_local)-sr.min())/np.ptp(sr)
            knee, radius = interval(b,local,B@left,side)
            r = radius.min()+np.clip(frac,0.,1.)*np.ptp(radius)
            def residual(k):
                return np.linalg.norm(b.upper+rotate_about(b.b,k*b.knee_sign,b.lower))-r
            if abs(residual(knee[0])) < 1e-12:
                k = knee[0]
            elif abs(residual(knee[-1])) < 1e-12:
                k = knee[-1]
            else:
                k = brentq(residual,knee[0],knee[-1])
            pitch = sagittal_options(b,local,np.array([k]),B@left)[0][0]
            joint = np.array([rolls[i],pitch,k])
            poses[t,b.qids] = joint
            v = b.vector(joint)+b.hip-dst_h[i]
            np.testing.assert_allclose(b.data.xanchor[b.jids[1]],dst_h[i],atol=1e-10)
            if np.any(joint < b.limits[:,0]-1e-9) or np.any(joint > b.limits[:,1]+1e-9):
                raise ValueError(f'{LEGS[i]} 第 {t} 帧关节越界')
            desired = r*mapped/np.linalg.norm(mapped)
            feet_target.append(dst_h[i]+desired)
            errors.append(np.linalg.norm(v-desired))
        targets.append(feet_target)
        lateral_errors.append(errors)
    poses[-1,7:] = poses[0,7:]
    hip_report = None
    if clearance:
        from .hip_clearance import fit_hip_offsets
        offsets, hip_report = fit_hip_offsets(poses, motion.fps, clearance)
        poses[:, [leg.qids[0] for leg in dst]] += offsets
        # Keep the original desired targets for measuring the cost of the hip correction.
        for t, pose in enumerate(poses[:-1]):
            for i, leg in enumerate(dst):
                foot = leg.hip + leg.vector(pose[leg.qids])
                target_hips[t][i] = leg.data.xanchor[leg.jids[1]].copy()
                lateral_errors[t][i] = np.linalg.norm(foot-targets[t][i])
    md = mujoco.MjData(middle)
    gids = [l.foot for l in dst]
    soles = []
    for i,qp in enumerate(poses):
        md.qpos[:] = qp
        mujoco.mj_kinematics(middle,md)
        points = md.geom_xpos[gids].copy()
        points[:,2] -= middle.geom_size[gids,0]
        dz = motion.targets[i,:,2].min()-points[:,2].min()
        qp[2] += dz
        points[:,2] += dz
        soles.append(points)
    vel = np.zeros_like(motion.qvel)
    dt = 1/motion.fps
    for i in range(len(vel)-1):
        mujoco.mj_differentiatePos(middle,vel[i],dt,poses[i],poses[i+1])
    vel[-1] = vel[0]
    vel[-1,:3] = motion.delta_R.apply(vel[0,:3])
    xml = ET.parse(MIDDLE_URDF)
    limits = [float(xml.find(f"./joint[@name='{name}']/limit").get('velocity')) for name in JOINTS]
    speed_ratio = np.max(abs(vel[:-1,6:])/limits)
    if speed_ratio > 1+1e-8:
        raise ValueError(f'关节速度峰值为上限的 {speed_ratio:.3f} 倍')
    meta = {k: motion.metadata[k] for k in ('format','model_sha256','source','source_sha256','source_frames',
            'fps','duration_seconds','joint_cycle_gap_rad','cycle_delta_yaw_rad','continuous_dynamics_passed')}
    meta.update(purpose='virtual_leg_kinematic_preview', hip_mapping='moving_four_pitch_pivots',
                airborne_phases=[{k: p[k] for k in ('first_frame','last_frame')} for p in motion.metadata['airborne_phases']],
                max_speed_ratio=float(speed_ratio), max_foot_layout_residual_mm=1000*np.max(lateral_errors),
                rms_foot_layout_residual_mm=1000*np.sqrt(np.mean(np.square(lateral_errors))))
    if hip_report is not None:
        meta["hip_clearance"] = hip_report
    def close(seq):
        return np.asarray([*seq,seq[0]])
    np.savez_compressed(dest/'motion.npz',qpos=poses,qvel=vel,times=motion.times,fps=motion.fps,
                        joint_names=JOINTS,target_feet=soles,stance=abs(np.asarray(soles)[:,:,2]) <= .0001,
                        source_foot_bottom_z=source_bottom,
                        source_pitch_hips_body=close(source_hips),target_pitch_hips_body=close(target_hips),
                        layout_foot_targets_body=close(targets))
    (dest/'clip.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(json.dumps(meta,indent=2))
