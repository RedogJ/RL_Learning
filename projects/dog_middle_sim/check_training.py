"""训练关键边界检查：复合关节 FK、零误差奖励、梯度隔离、并行环境独立性。"""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import mujoco
import torch

from .build_model import JOINTS
from .config import Config, from_dict, NJU_JUMP_TASKS, SIDEFLIP_TASKS
from .tasks.jump.task import JUMP_VERSIONS, check_transfer
from .tasks.sideflip.task import SIDEFLIP_VERSIONS
from .environment import Environment
from .collection import Collector
from .replay import Replay
from .optimize_jump import JumpRetarget, joint_balance
from .reference import Motion
from .tasks.jump_forward_b.task import ForwardJumpTask
from .train import make_modules, make_task
from .learner import imagine
from .math_utils import exp_quat
from .vertical_vmc import inspect_spline_vertical


def check_sequence_reward(task):
    ticks = torch.arange(5)[:, None] + torch.tensor([3, 25, 48])
    refs = task.reference_at(ticks)
    states = (refs + 0.01 * torch.randn_like(refs)).requires_grad_()
    actions = (0.1 * torch.randn_like(states[..., 7:19])).requires_grad_()
    separate = torch.stack([sum(task.reward(states[i], states[i+1], actions[i+1], actions[i],
                                             ticks[i]).values()) for i in range(4)])
    batched = sum(task.reward(states[:-1], states[1:], actions[1:], actions[:-1], ticks[:-1],
                              poses=task.fk(states)).values())
    torch.testing.assert_close(batched, separate)
    for grad, expected in zip(torch.autograd.grad(batched.sum(), (states, actions)),
                              torch.autograd.grad(separate.sum(), (states, actions))):
        torch.testing.assert_close(grad, expected, atol=2e-6, rtol=1e-5)
    print('PASS：整段 FK 的奖励与状态、动作梯度和逐步计算一致')


def check_v5_pd(task_name):
    cfg = Config.for_task(task_name)
    cfg.env.num_envs = 2
    cfg.model.wm_width = 64
    assert (cfg.env.kp, cfg.env.kd, cfg.env.residual_scale, cfg.env.clip_pd_target) == (60, 1, 1, False)
    env = Environment(cfg.env, 'cpu', 'cpu')
    task, _, wm, _ = make_modules(cfg, env)
    ticks = torch.full((2,),task.phase_count//2-1)
    residual = torch.tensor([1., -1.])[:, None].expand(2, 12).requires_grad_()
    cmd = task.command(residual, ticks)
    wanted = task.reference_at(ticks + 1)[:, 7:19] + residual
    assert (wanted > env.limits[:, 1]).any() and (wanted < env.limits[:, 0]).any()
    torch.testing.assert_close(task.targets(cmd), wanted)
    torch.testing.assert_close(wm.processed(cmd), wanted)
    torch.testing.assert_close(torch.autograd.grad(wm.processed(cmd).sum(), residual)[0],
                               torch.ones_like(residual))
    # 即使编码值超过 1，解码时也不能截断已限定过的残差。
    encoded = torch.full_like(cmd, 1.05)
    torch.testing.assert_close(wm.processed(encoded), env.default + cfg.env.action_scale * encoded)
    task.reset(env, torch.ones_like(env.steps, dtype=torch.bool), randomize=False)
    before = env.state()
    observed = []
    def record(i, data, target, torque):
        np.testing.assert_allclose(target, wanted[i].detach().numpy(), atol=1e-6)
        np.testing.assert_allclose(data.ctrl, np.clip(torque, *env.model.actuator_ctrlrange.T))
        observed.append(torque.copy())
    env.step(cmd, substep_callback=record)
    torch.testing.assert_close(env.last_action, cmd.detach())
    expected = 60 * (wanted.detach() - before[:, 7:19]) - before[:, 25:37]
    np.testing.assert_allclose(observed[0], expected[0].numpy(), atol=2e-5)
    assert len(observed) == 2 * env.substeps
    old = asdict(cfg)
    old['env'].pop('clip_pd_target')
    old['env'].update(kp=40., residual_scale=.25)
    legacy = from_dict(old)
    assert legacy.env.clip_pd_target and legacy.env.kp == 40.
    legacy.apply_training_pd()
    assert legacy.env == cfg.env
    print(f'PASS：{task_name} 残差边界、目标解码和梯度、执行器力矩限幅、旧存档回放与续训')


def check_collection(task_name):
    cfg = Config.for_task(task_name)
    cfg.env.num_envs = 8
    cfg.env.episode_seconds = .10
    cfg.model.wm_width = 64
    cfg.train.collect_steps = 7
    env = Environment(cfg.env)
    task, actor, _, _ = make_modules(cfg, env)
    collector = Collector(env, task, actor, cfg)
    replay = Replay(cfg.train.collect_steps, env.device)
    task.reset(env, torch.ones_like(env.steps, dtype=torch.bool))
    env.steps[0] = 2  # 交错超时，检查图捕获后的掩码和跨轮写回。
    for i in range(2):
        fresh, totals = collector.collect(replay)
        row = replay.storage
        torch.testing.assert_close(fresh[0], row['state'])
        torch.testing.assert_close(fresh[1], row['action'])
        torch.testing.assert_close(fresh[2], row['history'][:, :, -1])
        torch.testing.assert_close(fresh[3], task.goal(row['state'], row['tick']))
        assert totals['count'] == row['done'].sum() and totals['count'] > 0
        assert (row['step'][1:] == torch.where(row['done'][:-1], 0, row['step'][:-1]+1)).all()
        active = ~row['done'][:-1]
        torch.testing.assert_close(row['next_state'][:-1][active], row['state'][1:][active])
        # 从回放重算策略并检查同一条图在权重更新后读到新值，噪声没有被冻结。
        with torch.no_grad():
            offsets = row['action'] * cfg.env.action_scale + env.default - task.states[row['tick']+1, 7:19]
            residual = offsets / cfg.env.residual_scale
            if i == 0:
                assert residual.std(dim=0).mean() > .01
                actor.decoder[-1].bias.fill_(.5)
            else:
                assert residual.mean() > .2
    assert collector.policy_graph is not None
    print('PASS：采集图跨轮更新、探索、独立重置、Replay 环形覆盖及归一化输入')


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
    assert set(SIDEFLIP_TASKS) == set(SIDEFLIP_VERSIONS)
    cycle_cfg = Config.for_task('sideflip_cycle_v5')
    cycle_cfg.env.num_envs = 3
    assert cycle_cfg.reward == flip_cfg.reward and cycle_cfg.env.height_threshold == .15
    assert Config.for_task('sideflip_virtual_hips').env.clip_pd_target
    cycle_flip = make_task(from_dict(asdict(cycle_cfg)), flip_env)
    assert cycle_flip.motion_path.parent.name == 'go2_sideflip_left_cycle_v5'
    assert cycle_flip.phase_count == 120 and cycle_flip.motion_id != optimized.motion_id
    full = torch.arange(cycle_flip.phase_count+1)
    assert not cycle_flip.termination(cycle_flip.reference_at(full), tick=full).any()
    cmd = cycle_flip.command(torch.zeros(3, 12), ticks)
    torch.testing.assert_close(cycle_flip.targets(cmd), cycle_flip.reference_at(ticks+1)[:, 7:19],
                               atol=3e-6, rtol=1e-5)
    check_v5_pd('sideflip_cycle_v5')
    print('PASS：侧翻 V5 独立参考、倒置姿态、跨周期目标及存档配置')
    assert set(NJU_JUMP_TASKS) == set(JUMP_VERSIONS)
    v5_cfg = Config.for_task('jump_cycle_v5')
    v5_cfg.env.num_envs = 3
    v5 = make_task(from_dict(asdict(v5_cfg)), flip_env)
    check_sequence_reward(v5)
    check_v5_pd('jump_cycle_v5')
    assert v5.motion_path.parent.name == 'nju_jump_0_cycle_v5'
    assert v5.phase_count == 50 and v5_cfg.env.height_threshold == .15
    ticks = torch.tensor([25, 49, 50])
    command = v5.command(torch.zeros(3, 12), ticks)
    torch.testing.assert_close(v5.targets(command), v5.reference_at(ticks+1)[:, 7:19], atol=3e-6, rtol=1e-5)
    for name in ('jump_dynamics_v3', 'jump_takeoff_v4'):
        old = Config.for_task(name)
        old.env.num_envs = 3
        check_transfer(old, v5_cfg.task, make_task(old,flip_env).motion_id)
        try:
            check_transfer(old, v5_cfg.task, v5.motion_id)
        except ValueError:
            pass
        else:
            raise AssertionError('迁移接受了错误的参考轨迹指纹')
    print('PASS：Jump v5 的跨周期参考、动作及 v3/v4 迁移指纹检查')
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
    print('PASS：前跳 B 旧检查点可读取平滑样条，跨接缝的参考采样、残差目标和终止判定正确')
    legacy = asdict(jump_cfg)
    del legacy['motion_path']
    assert ForwardJumpTask.reference_path(from_dict(legacy)) == jump.motion_path
    # Same nominal stance, but airborne feet must not contribute a wrench.
    load = np.arange(1., 13.).reshape(4, 3)
    force = JumpRetarget.contact_force_at_gap(load, np.array([.001, 5e-6, 1e-6, -1e-5]))
    np.testing.assert_allclose(force, load * np.array([0., 0., 0., 1.])[:, None])
    report = JumpRetarget.inspect_export(jump_motion)
    assert report['max_flight_contact_force_n'] < .001
    assert report['max_detached_foot_force_n'] > 10. and not report['passed']
    try:
        ForwardJumpTask.require_training_reference(jump_cfg)
    except ValueError as exc:
        assert '不能用于训练' in str(exc)
    else:
        raise AssertionError('训练误接受了平滑草稿')
    try:
        ForwardJumpTask.require_training_reference(jump_cfg, allow_unverified=True)
    except ValueError as exc:
        assert '--motion' in str(exc)
    else:
        raise AssertionError('试训误接受了未显式指定的参考')
    draft_cfg = replace(jump_cfg, motion_path=str(jump.motion_path))
    ForwardJumpTask.require_training_reference(draft_cfg, allow_unverified=True)
    with TemporaryDirectory() as folder:
        path = Path(folder) / 'motion.npz'
        path.symlink_to(jump.motion_path)
        meta = dict(jump_motion.metadata, continuous_dynamics_passed=True)
        path.with_name('clip.json').write_text(json.dumps(meta))
        custom = from_dict(asdict(replace(jump_cfg, motion_path=str(path))))
        assert ForwardJumpTask.reference_path(custom) == path
        try:
            ForwardJumpTask.require_training_reference(custom)
        except ValueError as exc:
            assert '连续动力学复查' in str(exc) and '离地足受力' in str(exc)
        else:
            raise AssertionError('改写验收标记绕过了重新验收')
    print('PASS：逐足离地力验收能抓住支撑段幽灵力；训练拒绝草稿并重新验收旧标记')
    # Check the exact continuous-spline force plan, including its periodic seam.
    kinematic = jump.motion_path.parents[1] / 'go2_jump_forward_b/motion.npz'
    planned = JumpRetarget(kinematic, 36, force_cap=4., force_rate=220.,
                           flight_trim=3, subdivisions=2, preserve_pose=True, hard_vmc=True)
    z = planned.seed[:, 2]
    gravity = -planned.model.opt.gravity[2]
    def verify_vertical(z):
        q = planned.seed.copy()
        q[:, 2] = z
        a = planned.spline.accelerations(q, planned.dt)
        return inspect_spline_vertical(a[:, 2], planned.dt, gravity, planned.force_node,
                                       planned.vertical_plan.limits)
    assert not verify_vertical(z)['passed']
    feasible_z = planned.vertical_plan.project(z, np.full_like(z, z.mean()))
    assert verify_vertical(feasible_z)['passed']
    changed = feasible_z.copy()
    changed[0] += .02
    assert not verify_vertical(changed)['passed']
    corrected = planned.vertical_plan.project(changed, feasible_z)
    assert verify_vertical(corrected)['passed']
    print('PASS：连续竖直 VMC 从样条加速度独立校验；超限种子和接缝扰动都能投影回硬约束')
    # Pin vertical acceleration only in the demand check, not the capacity LP.
    from .motor_vmc import force_capacity, can_supply
    response = np.zeros((8, 1))
    response[2, 0] = 1.
    response[6:, 0] = [.1, .05]
    dem = np.zeros(8)
    dem[2] = 60.
    vertical_column = np.eye(8)[2]
    torques = np.array([12., 2.5])
    np.testing.assert_allclose(force_capacity(response, dem, vertical_column, torques), (0., 50.))
    assert not can_supply(response, dem, torques)
    response[6:, 0] = [.4, .05]
    np.testing.assert_allclose(force_capacity(response, dem, vertical_column, torques), (0., 30.))
    response[6:, 0] = 0.
    assert force_capacity(response, dem, vertical_column, torques) == (0., None)
    assert force_capacity(response[:, :0], dem, vertical_column, torques) == (0., 0.)
    assert not can_supply(response[:, :0], dem, torques)
    physical = JumpRetarget(kinematic, 36, flight_trim=3, subdivisions=2, preserve_pose=True, motor_vmc=True)
    np.testing.assert_array_equal(physical.limits, np.tile([12., 12., 2.5], 4))
    over_limit = kinematic.parents[1] / 'go2_jump_forward_b_0faa132_20261124_224724/motion.npz'
    try:
        ForwardJumpTask.require_training_reference(replace(jump_cfg, motion_path=str(over_limit)), allow_unverified=True)
    except ValueError as exc:
        assert '固定电机限幅超限' in str(exc)
    else:
        raise AssertionError('草稿试训绕过了电机力矩上限')
    assert physical.vertical_plan is None and physical.force_cap is None and physical.force_rate is None
    print('PASS：电机 VMC 容量独立于预设 BW；俯仰、膝和奇异点分别验证，离地足不提供支撑力')
    aligned = JumpRetarget(kinematic, 36, flight_trim=3, subdivisions=2,
                           preserve_pose=True, motor_vmc=True, align_events=True,
                           flight_shifts=((2, 1, -1),))
    assert aligned.flights[1] == (physical.flights[1][0]+1, physical.flights[1][1]-1)
    coordinates, forces = aligned.solve(0)  # Project the seed without nonlinear iterations.
    # Vary one torque in mid-flight. Only the matching joint balance can change.
    k_air = aligned.flights[0][0]+1
    local = np.zeros((2, aligned.width))
    local[:, aligned.torque_slice] = .2
    tracking, base_balance = aligned.interval(local, k_air, np.zeros(8), 0., explicit_torque=True)
    local[:, aligned.torque_slice.start+2] += .4
    same_tracking, next_balance = aligned.interval(local, k_air, np.zeros(8), 0., explicit_torque=True)
    np.testing.assert_array_equal(tracking, same_tracking)
    diff = (next_balance-base_balance).reshape(-1, 18)
    np.testing.assert_array_equal(np.delete(diff, 8, axis=1), 0.)
    # Even if a sample has zero joint velocity, dry friction absorbs at most 2*dry.
    assert np.all(diff[:, 8] < -40.)
    np.testing.assert_allclose(joint_balance(np.array([1., 1., .01, -.2]), np.zeros(4),
                                             np.array([1., -1., 0., 0.]), .02),
                               [1.02, .98, 0., -.18])
    before = aligned.inspect(coordinates, forces)['max_joint_balance_residual_nm']
    aligned.fit_motor_controls(coordinates, forces)
    audit = aligned.inspect(coordinates, forces)
    assert audit['motor_control_ratio'] <= 1.
    assert audit['max_joint_balance_residual_nm'] <= before + 2e-7
    print('PASS：独立力矩只改变对应关节方程；全周期有界力矩优化通过加密复查，干摩擦符号正确')
    accel = aligned.spline.accelerations(coordinates, aligned.dt)
    for a, b in aligned.flights:
        np.testing.assert_allclose(accel[a:b+1, :3],
                                   np.broadcast_to(aligned.model.opt.gravity, (b-a+1, 3)), atol=1e-8)
    for k in aligned.event_nodes:
        np.testing.assert_allclose(coordinates[k, 2], aligned.event_height(coordinates[k]), atol=1e-10)
    # Change the posture at one landing and verify that the hard z constraint follows it.
    k = aligned.flights[1][1]
    changed = coordinates.copy()
    changed[k, 3] += .02
    projected, _ = aligned.solve(0, initial=(changed, forces))
    assert abs(projected[k, 2]-coordinates[k, 2]) > 1e-4
    np.testing.assert_allclose(projected[k, 2], aligned.event_height(projected[k]), atol=1e-10)
    n_sample = 32
    gap = np.full((aligned.n*n_sample+1, 4), -.0002)
    for a, b in aligned.flights:
        gap[a*n_sample:b*n_sample+1] = .005
        gap[[a*n_sample,b*n_sample],0] = 0.
    assert aligned.inspect_contact_events(gap, n_sample)['passed']
    land = aligned.flights[1][1]*n_sample
    gap[land+1:land+12] = .005  # Isolated zero at the declared landing is not sustained contact.
    assert not aligned.inspect_contact_events(gap, n_sample)['jumps'][1]['passed']
    print('PASS：起落高度随足底几何硬投影，仍保持自由抛物线；单点擦地不能通过时序复核')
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
        for name in ('jump_cycle_v5', 'sideflip_cycle_v5'):
            check_collection(name)


if __name__=='__main__':
    try:main()
    finally:
        import gc
        gc.collect()
        if torch.cuda.is_initialized():
            torch.cuda.synchronize();torch.cuda.empty_cache()
