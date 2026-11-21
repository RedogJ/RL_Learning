"""Go2 行走参考 → middle 自由摆动中心的全身重定向；只生成独立数据，不修改模型。"""
import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .build_model import ROOT, OUTPUT, JOINTS, LEGS

DEFAULT_SOURCE=ROOT/'projects/go2_mujoco_mimic/data/kine2go/ai4_dog_canter/motion.npy'
DEFAULT_OUTPUT=Path(__file__).resolve().parent/'data/go2_canter_free_centers'
# Go2 前方+X/左方+Y → middle 前方-Y/左方+X；保持右手系和竖直方向。
B=np.array([[0.,1.,0.],[-1.,0.,0.],[0.,0.,1.]])


def quaternion(rotation):
    return rotation.as_quat()[...,[3,0,1,2]]


def rotation(q):
    return Rotation.from_quat(np.asarray(q)[...,[1,2,3,0]])


def cycle_joint_angles(frames):
    joint = frames[:, 6:18].astype(float).reshape(-1, 3, 4).transpose(0, 2, 1).reshape(-1, 12)
    phase = np.linspace(0, 1, len(frames))
    return joint - phase[:, None] * (joint[-1] - joint[0])


def source_cycle(frames):
    phase=np.linspace(0,1,len(frames))
    joint=cycle_joint_angles(frames)
    raw_rotation=rotation(frames[:,51:55])
    first_yaw=raw_rotation[0].as_euler('ZYX')[0]
    heading=Rotation.from_euler('z',-first_yaw)
    source_rot=heading*raw_rotation
    yaw0=source_rot[0].as_euler('ZYX')[0];yaw1=source_rot[-1].as_euler('ZYX')[0]
    yaw_delta=np.arctan2(np.sin(yaw1-yaw0),np.cos(yaw1-yaw0))
    desired_end=Rotation.from_euler('z',yaw_delta)*source_rot[0]
    correction=desired_end*source_rot[-1].inv()
    corrections=Slerp([0,1],Rotation.concatenate([Rotation.identity(),correction]))(phase)
    source_rot=corrections*source_rot
    source_pos=heading.apply(frames[:,48:51]-np.r_[frames[0,48:50],0.0])
    source_pos[:,2]-=phase*(source_pos[-1,2]-source_pos[0,2])

    path=ROOT/'assets/unitree_model/Go2/mjcf/go2.xml'
    xml=ET.parse(path).getroot();xml.find('compiler').set('meshdir',str(path.parent/'assets'))
    go=mujoco.MjModel.from_xml_string(ET.tostring(xml,encoding='unicode'));gd=mujoco.MjData(go)
    go_joint_names=[f'{leg}_{part}_joint' for leg in LEGS for part in ('hip','thigh','calf')]
    gq=np.array([go.jnt_qposadr[go.joint(n).id] for n in go_joint_names])
    gfeet=[go.geom(leg).id for leg in LEGS]
    source_feet=[];source_local=[]
    for i in range(len(frames)):
        gd.qpos[:3]=source_pos[i];gd.qpos[3:7]=quaternion(source_rot[i]);gd.qpos[gq]=joint[i]
        mujoco.mj_kinematics(go,gd)
        feet=gd.geom_xpos[gfeet].copy()
        source_feet.append(feet);source_local.append(source_rot[i].inv().apply(feet-source_pos[i]))
    source_feet=np.array(source_feet);source_local=np.array(source_local)
    foot_radius=np.array([go.geom_size[i,0] for i in gfeet])
    source_bottom=source_feet[:,:,2]-foot_radius

    go_lengths=np.array([np.linalg.norm(go.body_pos[go.body(f'{leg}_calf').id])
                         +np.linalg.norm(go.geom_pos[gid]) for leg,gid in zip(LEGS,gfeet)])
    return source_pos, source_rot, source_local, source_bottom, go_lengths, yaw_delta


def relative_foot_motion(source_local, scale, stride, lift):
    # 每足只保留周期内的局部运动，最后一帧是下一个周期的首帧。
    centered = source_local - source_local[:-1].mean(axis=0)
    return (centered @ B.T) * (scale * np.array([stride, stride, lift]))


def body_reference(nominal, source_pos, source_rot, scale, stride):
    root_pos = nominal[:3] + scale * stride * (source_pos @ B.T)
    root_pos[:, 2] = nominal[2] + scale * (source_pos[:, 2] - source_pos[0, 2])
    root_rot = Rotation.from_matrix(B @ source_rot.as_matrix() @ B.T) * rotation(nominal[3:7])
    return np.column_stack([root_pos, quaternion(root_rot)])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=DEFAULT_SOURCE)
    parser.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument('--frames',type=int,nargs=2,help='覆盖旧配置中的[start,end)')
    parser.add_argument('--stride-scale',type=float,default=0.65,help='腿长缩放外，水平步幅再缩放')
    parser.add_argument('--lift-scale',type=float,default=0.4,help='腿长缩放外，抬脚高度再缩放')
    parser.add_argument('--speed',type=float,default=1.0,help='时间倍率；0.5 将整个动作放慢一倍')
    from .optimize_reference import add_solver_args, export_cycle
    add_solver_args(parser)
    args=parser.parse_args()
    args.source=args.source.expanduser().resolve();args.output=args.output.expanduser().resolve()
    if not all(np.isfinite(v) and v>0 for v in (args.stride_scale,args.lift_scale,args.speed)):
        raise ValueError('缩放系数必须为正有限数')
    frames=np.load(args.source,allow_pickle=False)
    if frames.ndim!=2 or frames.shape[1]!=61 or not np.isfinite(frames).all():
        raise ValueError('预期 Go2 (T,61) 有限数组')
    config_path=args.source.with_name('config.json');clip_path=args.source.with_name('clip.json')
    old_config=json.loads(config_path.read_text()) if config_path.exists() else {}
    clip=json.loads(clip_path.read_text()) if clip_path.exists() else {}
    start,end=args.frames or old_config.get('policy_cfg',{}).get('motion_range',[0,len(frames)])
    if not 0<=start<end<=len(frames) or end-start<4:raise ValueError('参考范围无效')
    frames=frames[start:end].astype(np.float64)
    fps=float(clip.get('fps',60))*args.speed
    if not np.isfinite(fps) or fps<=0:raise ValueError('参考 fps 必须为正有限值')
    t=np.arange(len(frames))/fps
    source_pos, source_rot, local, bottom, go_lengths, yaw_delta = source_cycle(frames)
    model=mujoco.MjModel.from_xml_path(str(OUTPUT))
    nominal=model.key_qpos[model.key('stand').id].copy()
    site_ids=[model.site(f'{leg}_sole').id for leg in LEGS]
    # 以关节轴到膝轴、膝轴到脚底的长度估计形态比例，不使用总外观长度。
    lower=[model.body(f'{leg}_LOW').id for leg in LEGS]
    middle_lengths=np.array([np.linalg.norm(model.body_pos[bid])+np.linalg.norm(model.site_pos[sid])
                             for bid,sid in zip(lower,site_ids)])
    scale=float(np.median(middle_lengths/go_lengths))
    seed = np.tile(nominal, (len(t), 1))
    seed[:, :7] = body_reference(nominal, source_pos, source_rot, scale, args.stride_scale)
    relative = relative_foot_motion(local, scale, args.stride_scale, args.lift_scale)
    heights = scale * args.lift_scale * np.maximum(bottom, 0)
    source_name = str(args.source.relative_to(ROOT)) if args.source.is_relative_to(ROOT) else str(args.source)
    metadata = dict(format='middle_motion_v1', source=source_name,
                    source_sha256=hashlib.sha256(args.source.read_bytes()).hexdigest(),
                    source_frames=[start, end], source_clip=clip, fps=fps, frames=len(t),
                    duration_seconds=float(t[-1]), joint_names=list(JOINTS), morphology_scale=scale,
                    stride_scale=args.stride_scale, lift_scale=args.lift_scale,
                    axis_mapping=B.tolist(), cycle_delta_yaw_rad=float(yaw_delta))
    export_cycle(seed, relative, heights, t, metadata, args)


if __name__ == '__main__':
    main()
