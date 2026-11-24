"""训练关键边界检查：复合关节 FK、零误差奖励、梯度隔离、并行环境独立性。"""
import argparse
from dataclasses import replace
import numpy as np
import mujoco
import torch

from .build_model import JOINTS
from .config import Config
from .environment import Environment
from .reference import Motion
from .train import make_modules, make_task
from .learner import imagine
from .math_utils import exp_quat


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--skip-warp',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(2);torch.manual_seed(7)
    cfg=Config();cfg.env.num_envs=4;cfg.model.wm_width=64
    cfg.train.horizon=3;cfg.train.critic_epochs=1;cfg.train.critic_minibatches=1
    env=Environment(cfg.env,'cpu','cpu')
    task,actor,wm,critic=make_modules(cfg,env)
    cpu=mujoco.MjData(env.model)
    state=env.reference.repeat(32,1)
    state[:,:3]=torch.randn(32,3)*0.1
    state[:,3:7]=exp_quat(torch.randn(32,3))
    state[:,7:19]=torch.rand(32,12)*2-1
    pos,quat=task.fk(state)
    for i in range(32):
        cpu.qpos[:7]=state[i,:7].numpy();cpu.qpos[env.qids_np]=state[i,7:19].numpy()
        mujoco.mj_forward(env.model,cpu)
        np.testing.assert_allclose(pos[i].numpy(),cpu.xpos[task.fk.body_ids],atol=3e-6)
        # q 与 -q 等价。
        dots=np.abs((quat[i].numpy()*cpu.xquat[task.fk.body_ids]).sum(-1))
        np.testing.assert_allclose(dots,1,atol=3e-6)
    print('PASS：多 hinge Torch FK 与 MuJoCo 32 组随机位姿一致')
    ref=env.reference.repeat(4,1).requires_grad_(True)
    action=torch.zeros(4,12,requires_grad=True)
    terms=task.reward(ref,ref,action,action)
    torch.testing.assert_close(sum(terms.values()),torch.full((4,),task.max_step_reward))
    sum(terms.values()).sum().backward()
    assert torch.isfinite(ref.grad).all() and torch.isfinite(action.grad).all()
    print('PASS：零误差奖励达到上限，姿态零误差反传无 NaN')
    env.reset(torch.ones(4,dtype=torch.bool),randomize=False)
    start={'state':env.state()[:,None,:], 'history':env.history[:,None,:,:].clone(),
           'step':env.steps[:,None].clone(),'previous_action':env.last_action[:,None,:].clone()}
    ao=torch.optim.Adam(actor.parameters(),lr=1e-4);co=torch.optim.Adam(critic.parameters(),lr=1e-3)
    actor_before=[x.clone() for x in actor.parameters()];wm_before=[x.clone() for x in wm.parameters()]
    logs=imagine(actor,critic,wm,task,start,cfg,ao,co,update_actor=True)
    assert all(torch.isfinite(x).all() for x in logs.values())
    assert any(not torch.equal(a,b) for a,b in zip(actor_before,actor.parameters()))
    assert all(torch.equal(a,b) for a,b in zip(wm_before,wm.parameters()))
    assert all(x.grad is None for x in wm.parameters())
    print('PASS：Actor 经可微想象实际更新，世界模型参数/梯度隔离，Critic 回归有限')
    moving_cfg = Config.for_task('canter')
    moving_cfg.env.num_envs = 3
    moving_cfg.model.wm_width = 64
    moving = Environment(moving_cfg.env, 'cpu', 'cpu')
    tracking, _, _, _ = make_modules(moving_cfg, moving)
    tracking.reset(moving, torch.ones(3, dtype=torch.bool), randomize=False)
    ticks = torch.tensor([0, 22, 23])  # 60 Hz 参考的 0.467 s 接缝跨过 50 Hz 控制步。
    refs = tracking.reference_at(ticks)
    following = tracking.reference_at(ticks + 1)
    zero = torch.zeros(3, 12)
    command = tracking.command(zero, ticks)
    torch.testing.assert_close(tracking.targets(command), following[:, 7:19], atol=3e-6, rtol=1e-5)
    torch.testing.assert_close(moving.state(), refs[:1].expand_as(refs))
    goals = tracking.goal(refs, ticks).reshape(3, moving_cfg.env.future, 21)
    torch.testing.assert_close(goals[:, 0, :12], following[:, 7:19])
    reference_rewards = tracking.reward(refs, following, command, command, ticks)
    for name, value in reference_rewards.items():
        if name not in ('action_rate', 'joint_limit'):
            torch.testing.assert_close(value, torch.full_like(value, tracking.dt*getattr(moving_cfg.reward, name+'_weight')))
    tracking.phase_start.copy_(ticks)
    moving.steps.fill_(4)
    tracking.reset(moving, torch.tensor([True, False, False]), randomize=False)
    torch.testing.assert_close(tracking.clock(moving.steps), torch.tensor([0, 26, 27]))
    assert torch.isfinite(moving.step(command)).all()
    print('PASS：canter 参考速度初始化、跨周期目标、跟踪奖励、残差 PD 和独立相位重置')
    flip_cfg = Config.for_task('sideflip')
    flip_cfg.env.num_envs = 3
    flip_env = Environment(flip_cfg.env, 'cpu', 'cpu')
    flip = make_task(flip_cfg, flip_env)
    # 用最高点检查上下两侧的高度阈值，参考自身倒置时也应能继续跟踪。
    cycle = flip.states[:flip.phase_count]
    apex = cycle[:, 2].argmax().repeat(3)
    assert cycle[apex[0], 2] - cycle[0, 2] > 0.2 and flip.motion_id != tracking.motion_id
    ticks = torch.arange(flip.phase_count)
    assert not flip.termination(cycle, tick=ticks).any()
    state = flip.reference_at(apex).clone()
    state[:, 2] += torch.tensor([0.149, 0.151, -0.151])
    expected = torch.tensor([False, True, True])
    torch.testing.assert_close(flip.termination(state, tick=apex), expected)
    torch.testing.assert_close(flip.termination(state, soft=True, tick=apex) > 0.5, expected)
    print('PASS：sideflip 独立参考、全周期参考位姿、15 cm 双向高度判定及软终止')
    dynamics_cfg = Config.for_task('sideflip_dynamics')
    dynamics_cfg.env.num_envs = 3
    optimized = make_task(dynamics_cfg, flip_env)
    assert optimized.motion_id != flip.motion_id and optimized.phase_count == 120
    assert dynamics_cfg.env == flip_cfg.env and dynamics_cfg.reward == flip_cfg.reward
    ticks = torch.arange(optimized.phase_count + 1)
    assert not optimized.termination(optimized.reference_at(ticks), tick=ticks).any()
    optimized.reset(flip_env, torch.ones_like(flip_env.steps, dtype=torch.bool), randomize=False)
    torch.testing.assert_close(flip_env.state(), optimized.reference_at(optimized.clock(flip_env.steps)))
    ticks = torch.tensor([0, 119, 120])
    cmd = optimized.command(torch.zeros(3, 12), ticks)
    torch.testing.assert_close(optimized.targets(cmd), optimized.reference_at(ticks+1)[:, 7:19],
                               atol=3e-6, rtol=1e-5)
    print('PASS：优化侧翻使用独立指纹；120 个控制相位、零相位重置及跨周期控制目标正确')
    jump_cfg = Config.for_task('jump_forward_b')
    jump_cfg.env.num_envs = 3
    jump = make_task(jump_cfg, flip_env)
    assert jump.motion_path.parent.name == 'go2_jump_forward_b_smooth_trial'
    jump_motion = Motion(jump.motion_path)
    assert jump_motion.com_spline is not None
    assert jump.phase_count == 103 and jump_cfg.env.height_threshold == 0.15
    # 周期并非整数个控制步，检查训练参考表对接缝两侧样条的采样。
    ticks = torch.tensor([jump.phase_count-2, jump.phase_count-1, jump.phase_count])
    expected = torch.tensor(np.stack([
        np.concatenate(jump_motion.sample(int(tick) / jump_cfg.env.control_hz)[:2])
        for tick in ticks
    ]), dtype=jump.states.dtype)
    torch.testing.assert_close(jump.reference_at(ticks), expected)
    following = jump.reference_at(ticks+1)
    command = jump.command(torch.zeros(3, 12), ticks)
    torch.testing.assert_close(jump.targets(command), following[:, 7:19], atol=3e-6, rtol=1e-5)
    assert not jump.termination(following, tick=ticks+1).any()
    print('PASS：前跳 B 训练读取平滑样条，跨接缝的参考采样、残差目标和终止判定正确')
    if not args.skip_warp:
        gpu=Environment(replace(cfg.env,num_envs=4),'warp','cuda:0')
        mask=torch.ones(4,device='cuda:0',dtype=torch.bool)
        gpu.reset(mask,randomize=False)
        # 两种物理步进路径必须一致，捕获不能意外覆盖目标指针。
        test_action=torch.zeros(4,12,device='cuda:0');test_action[0,0]=0.5
        with_graph=gpu.step(test_action).clone()
        graph=gpu.graph;gpu.graph=None
        gpu.reset(mask,randomize=False)
        without_graph=gpu.step(test_action).clone()
        torch.testing.assert_close(with_graph,without_graph,atol=2e-5,rtol=2e-5)
        torch.testing.assert_close(with_graph[1],with_graph[2],atol=2e-6,rtol=2e-6)
        assert not torch.allclose(with_graph[0,7:19],with_graph[1,7:19],atol=1e-6)
        gpu.graph=graph
        print('PASS：Warp Graph 与普通步进一致；单环境动作不串扰其他环境')


if __name__=='__main__':
    try:main()
    finally:
        import gc
        gc.collect()
        if torch.cuda.is_initialized():
            torch.cuda.synchronize();torch.cuda.empty_cache()
