"""原生 MuJoCo 策略回放/真实物理评估；不使用世界模型代替物理。"""
import argparse
import json
import hashlib
import math
import time
import mujoco
import torch
from .config import from_dict,TASK_NAMES
from .environment import Environment
from .models import Actor
from .train import resolve_checkpoint,make_task
from .build_model import OUTPUT,JOINTS
from .mouse import MouseInteraction


class ReferenceOverlay:
    """只在渲染场景中添加参考模型，不参与策略的物理仿真。"""
    def __init__(self, model, qids):
        self.model, self.qids = model, qids
        self.data = mujoco.MjData(model)
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[:] = 0
        self.opt.geomgroup[2] = 1
        self.opt.sitegroup[:] = 0
        self.perturb = mujoco.MjvPerturb()

    def update(self, viewer, reference):
        state = reference.detach().cpu().numpy().reshape(-1, 37)[0]
        self.data.qpos[:7] = state[:7]
        self.data.qpos[self.qids] = state[7:19]
        mujoco.mj_forward(self.model, self.data)
        with viewer.lock():
            scene = viewer.user_scn
            scene.ngeom = 0
            mujoco.mjv_addGeoms(self.model, self.data, self.opt, self.perturb,
                               mujoco.mjtCatBit.mjCAT_DYNAMIC, scene)
            for i in range(scene.ngeom):
                geom = scene.geoms[i]
                geom.matid = -1
                geom.rgba[:] = (0.08, 0.45, 1.0, 0.35)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task',choices=TASK_NAMES)
    parser.add_argument('--checkpoint',default='latest')
    parser.add_argument('--headless',action='store_true')
    parser.add_argument('--seconds',type=float,default=10)
    parser.add_argument('--speed',type=float,default=1.0,
                        help='GUI 播放倍速；0.5 为半速，2 为双倍速')
    parser.add_argument('--output',help='保存评估 JSON')
    parser.add_argument('--random-reset',action='store_true')
    parser.add_argument('--show-reference',action='store_true',
                        help='叠加半透明蓝色参考模型，与策略共用参考时钟及世界坐标')
    args=parser.parse_args()
    if not math.isfinite(args.speed) or args.speed <= 0:
        parser.error('--speed 必须是有限正数')
    torch.set_num_threads(2)
    path=resolve_checkpoint(args.checkpoint,args.task or 'standing')
    cp=torch.load(path,map_location='cpu',weights_only=False)
    if cp.get('format')!='middle_supermimic_v1' or cp['joint_names']!=list(JOINTS):
        raise ValueError('模型类型或关节顺序不匹配')
    digest=hashlib.sha256(OUTPUT.read_bytes()).hexdigest()
    if cp.get('model_sha256',digest)!=digest:raise ValueError('当前 MJCF 与检查点不一致')
    cfg=from_dict(cp['config']);cfg.env.num_envs=1;cfg.env.cuda_graph=False
    if args.task and args.task != cfg.task:
        raise ValueError(f'任务与检查点不符：{args.task} / {cfg.task}')
    env=Environment(cfg.env,backend='cpu',device='cpu')
    if not torch.allclose(cp['reference'].cpu(),env.reference,atol=1e-6):
        raise ValueError('当前模型参考站姿与检查点不一致')
    actor=Actor(cfg).eval();actor.load_state_dict(cp['actor'])
    task=make_task(cfg,env)
    if cp.get('motion_id') != task.motion_id:
        raise ValueError('轨迹与训练检查点不匹配')
    print(f'播放：{path}\ncycle={cp["cycle"]}；真实 MuJoCo；确定性 Actor，无探索噪声',flush=True)
    mask=torch.ones(1,dtype=torch.bool)
    task.reset(env,mask,randomize=args.random_reset)
    reward_sum=0.0;fallen=0;elapsed=0.0;ended_returns=[];ended_times=[]
    heights=[];orientation=[]
    viewer=None
    mouse=None
    overlay=None
    paused=[False]
    if not args.headless:
        from mujoco import viewer as mj_viewer
        def on_key(key):
            if key == 32:
                paused[0]=not paused[0]
                print('回放已暂停' if paused[0] else '回放继续',flush=True)

        viewer=mj_viewer.launch_passive(env.model,env.cpu_data[0],key_callback=on_key)
        viewer.cam.lookat[:]=(0,-0.05,0.1);viewer.cam.distance=1.8
        if task.motion_id is not None:
            viewer.cam.type=mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid=env.model.body('BODY').id
        viewer.cam.azimuth=130;viewer.cam.elevation=-20
        viewer.opt.geomgroup[3]=0;viewer.opt.sitegroup[4]=0
        mouse=MouseInteraction(viewer,env.model,env.cpu_data[0])
        if args.show_reference:
            overlay=ReferenceOverlay(env.model,env.qids_np)
            print('蓝色半透明模型为训练参考；按同一时刻、同一世界坐标叠加。',flush=True)
        print('空格暂停/继续；左键旋转、右键平移、滚轮缩放；关窗退出。',flush=True)
    try:
        with torch.no_grad():
            total_steps=0
            while viewer.is_running() if viewer else total_steps<round(args.seconds/env.dt):
                begin=time.monotonic()
                if overlay:
                    overlay.update(viewer,task.reference_at(task.clock(env.steps)))
                if mouse:mouse.sync()
                if paused[0]:
                    time.sleep(1/60)
                    continue
                state=env.state();previous_action=env.last_action.clone()
                tick=task.clock(env.steps.clone())
                action=task.command(actor(env.history,task.goal(state,tick)),tick)
                next_state=env.step(action)
                reward=sum(task.reward(state,next_state,action,previous_action,tick).values()).item()
                reward_sum+=reward;elapsed+=env.dt;total_steps+=1
                failed=bool(task.termination(next_state,tick=tick+1).item())
                timeout=bool((env.steps>=round(cfg.env.episode_seconds*cfg.env.control_hz)).item())
                heights.append(float(next_state[0,2]));orientation.append(float(abs(next_state[0,3])))
                if failed or timeout:
                    fallen+=int(failed);ended_returns.append(reward_sum);ended_times.append(elapsed)
                    print(f'回合 return={reward_sum:.3f} time={elapsed:.2f}s fallen={failed}',flush=True)
                    reward_sum=0.0;elapsed=0.0
                    task.reset(env,mask,randomize=args.random_reset)
                if viewer:
                    time.sleep(max(0,env.dt/args.speed-(time.monotonic()-begin)))
    finally:
        if viewer:viewer.close()
    result={'checkpoint':str(path),'cycle':cp['cycle'],'fallen':fallen,'simulated_seconds':total_steps*env.dt,
            'completed_episodes':len(ended_returns),'completed_returns':ended_returns,
            'completed_seconds':ended_times,'unfinished_return':reward_sum,'unfinished_seconds':elapsed,
            'height_min':min(heights) if heights else None,'height_max':max(heights) if heights else None}
    print(json.dumps(result,ensure_ascii=False,indent=2))
    if args.output:
        from pathlib import Path
        Path(args.output).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':
    try:main()
    except KeyboardInterrupt:print('回放已退出。')
