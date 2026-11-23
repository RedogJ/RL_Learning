"""确定性原生 MuJoCo 策略回放，逐物理步记录电机力矩；不修改训练配置。"""
import argparse
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from .build_model import JOINTS, OUTPUT
from .config import TASK_NAMES, from_dict
from .environment import Environment
from .math_utils import gravity, unit
from .models import Actor
from .train import make_task, resolve_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=TASK_NAMES)
    parser.add_argument('--checkpoint', default='latest')
    parser.add_argument('--seconds', type=float, default=10., help='仿真秒数，不是墙钟时间')
    parser.add_argument('--random-reset', action='store_true', help='与 play 的随机初始化一致')
    parser.add_argument('--seed', type=int, default=123)
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error('--seconds 必须是有限正数')
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    path = resolve_checkpoint(args.checkpoint, args.task or 'standing')
    cp = torch.load(path, map_location='cpu', weights_only=False)
    if cp.get('format') != 'middle_supermimic_v1' or cp['joint_names'] != list(JOINTS):
        raise ValueError('模型类型或关节顺序不匹配')
    if cp.get('model_sha256') != hashlib.sha256(OUTPUT.read_bytes()).hexdigest():
        raise ValueError('当前 MJCF 与检查点不一致')
    cfg = from_dict(cp['config'])
    if args.task and cfg.task != args.task:
        raise ValueError('任务与检查点不一致')
    cfg.env.num_envs = 1
    cfg.env.cuda_graph = False
    env = Environment(cfg.env, backend='cpu', device='cpu')
    if not torch.allclose(cp['reference'].cpu(), env.reference, atol=1e-6):
        raise ValueError('当前参考站姿与检查点不一致')
    task = make_task(cfg, env)
    if cp.get('motion_id') != task.motion_id:
        raise ValueError('参考轨迹与检查点不一致')
    actor = Actor(cfg).eval()
    actor.load_state_dict(cp['actor'])
    # 本模型是按 JOINTS 顺序排列的单位传动直驱电机，控制值单位为 N m。
    joint_ids = [env.model.joint(n).id for n in JOINTS]
    np.testing.assert_array_equal(env.model.actuator_trnid[:, 0], joint_ids)
    np.testing.assert_allclose(env.model.actuator_gear[:, 0], 1.)
    limits = env.model.actuator_ctrlrange.copy()
    np.testing.assert_allclose(-limits[:, 0], limits[:, 1])
    bound = limits[:, 1]
    mask = torch.ones(1, dtype=torch.bool)
    task.reset(env, mask, randomize=args.random_reset)
    steps = max(1, round(args.seconds / env.dt))
    physics_hz = cfg.env.physics_hz
    raw, command, applied, position, velocity, target = [], [], [], [], [], []
    episode_ids, episode_times, reference_times = [], [], []
    episodes = []
    episode_id = 0
    reference_start = 0.

    def record(index, data, targets, requested):
        assert index == 0
        raw.append(requested.copy())
        command.append(data.ctrl.copy())
        applied.append(data.qfrc_actuator[env.vids_np].copy())
        position.append(data.qpos[env.qids_np].copy())
        velocity.append(data.qvel[env.vids_np].copy())
        target.append(targets.copy())
        episode_ids.append(episode_id)
        episode_times.append(float(data.time))
        reference_times.append(reference_start + float(data.time))

    print(f'力矩诊断：{path}\ntask={cfg.task} cycle={cp["cycle"]}；'
          f'{physics_hz} Hz 物理步采样；正常 fallen/timeout 重置；random_reset={args.random_reset}', flush=True)
    with torch.no_grad():
        reference_start = float(task.clock(env.steps)[0]) / cfg.env.control_hz
        for step in range(steps):
            state = env.state()
            tick = task.clock(env.steps.clone())
            action = task.command(actor(env.history, task.goal(state, tick)), tick)
            following = env.step(action, substep_callback=record)
            failed = bool(task.termination(following, tick=tick + 1).item())
            timeout = bool((env.steps >= round(cfg.env.episode_seconds * cfg.env.control_hz)).item())
            if failed or timeout:
                ref = task.reference_at(tick + 1).reshape(-1, 37)
                height_error = float((following[0, 2] - ref[0, 2]).abs())
                tilt_error = float((gravity(unit(following[:, 3:7]))[:, 2] - gravity(ref[:, 3:7])[:, 2]).abs()[0])
                event = dict(episode=episode_id, end_s=(step + 1) * env.dt,
                             duration_s=float(env.steps[0]) * env.dt, fallen=failed, timeout=timeout,
                             height_error_m=height_error, gravity_z_error=tilt_error)
                episodes.append(event)
                print('回合结束：' + json.dumps(event, ensure_ascii=False), flush=True)
                episode_id += 1
                task.reset(env, mask, randomize=args.random_reset)
                reference_start = float(task.clock(env.steps)[0]) / cfg.env.control_hz

    raw, command, applied, position, velocity, target = map(np.asarray, (raw, command, applied, position, velocity, target))
    for array in (raw, command, applied, position, velocity, target):
        if not np.isfinite(array).all():
            raise ValueError('回放出现非有限值，不输出误导性统计')
    # 确保报告的实际广义关节电机力矩与本模型的单位传动控制一致。
    np.testing.assert_allclose(applied, command, atol=1e-8, rtol=1e-8)
    saturated = (raw < limits[:, 0] - 1e-8) | (raw > limits[:, 1] + 1e-8)
    seconds = np.arange(1, len(raw) + 1) / physics_hz
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    folder = path.parent / f'torque_cycle{cp["cycle"]}_{stamp}'
    folder.mkdir(exist_ok=False)
    rows = []
    for j, name in enumerate(JOINTS):
        rows.append(dict(joint=name, limit_nm=float(bound[j]),
                         applied_peak_nm=float(np.abs(applied[:, j]).max()),
                         applied_rms_nm=float(np.sqrt(np.mean(applied[:, j] ** 2))),
                         raw_pd_peak_nm=float(np.abs(raw[:, j]).max()),
                         clipped_percent=float(saturated[:, j].mean() * 100),
                         near_limit_percent=float((np.abs(applied[:, j]) >= .99 * bound[j]).mean() * 100)))
    summary = dict(checkpoint=str(path), cycle=cp['cycle'], task=cfg.task,
                   physics_hz=physics_hz, control_hz=cfg.env.control_hz,
                   simulated_seconds=steps * env.dt, physics_samples=len(raw),
                   random_reset=args.random_reset, seed=args.seed,
                   episode_seconds=cfg.env.episode_seconds, kp=cfg.env.kp, kd=cfg.env.kd,
                   height_threshold_m=cfg.env.height_threshold, gravity_z_threshold=cfg.env.tilt_threshold,
                   episodes=episodes, joints=rows,
                   scope='Native MuJoCo CPU rollout, same deterministic actor/reset rules as play; '
                         'not inverse-dynamics reference feasibility, not a Warp-training or hardware measurement.')
    (folder / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    with (folder / 'joints.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(folder / 'trace.npz', time_s=seconds, episode=episode_ids,
                        episode_time_s=episode_times, reference_time_s=reference_times,
                        raw_pd_nm=raw, command_nm=command, applied_nm=applied,
                        q_rad=position, qvel_rad_s=velocity, target_rad=target,
                        saturated=saturated, joint_names=np.asarray(JOINTS), limits_nm=limits)
    groups = {'raw_pd_nm': raw, 'applied_nm': applied, 'q_rad': position,
              'qvel_rad_s': velocity, 'target_rad': target}
    with (folder / 'trace.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['time_s', 'episode', 'episode_time_s', 'reference_time_s'] +
                        [f'{name}/{key}' for key in groups for name in JOINTS])
        for i in range(len(raw)):
            writer.writerow([seconds[i], episode_ids[i], episode_times[i], reference_times[i]] +
                            [float(a[i, j]) for a in groups.values() for j in range(len(JOINTS))])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(4, 3, figsize=(17, 12), sharex=True, constrained_layout=True)
    for j, ax in enumerate(axes.flat):
        ax.plot(seconds, raw[:, j], color='0.65', lw=.7, label='PD before clipping')
        ax.plot(seconds, applied[:, j], color='#1764c0', lw=.8, label='Applied motor torque')
        ax.axhline(bound[j], color='#c52a2a', ls='--', lw=.8, label='Motor limit')
        ax.axhline(-bound[j], color='#c52a2a', ls='--', lw=.8)
        for event in episodes:
            ax.axvline(event['end_s'], color='#a45a00', ls=':', lw=.8)
        ax.set_title(f'{JOINTS[j]} | clipped {rows[j]["clipped_percent"]:.1f}%')
        ax.set_ylabel('Torque [N m]')
        ax.grid(alpha=.2)
    for ax in axes[-1]:
        ax.set_xlabel('Cumulative simulation time [s]; dotted lines = episode resets')
    axes[0, 0].legend(fontsize=7, loc='upper left')
    fig.suptitle(f'{cfg.task} cycle {cp["cycle"]} | {physics_hz} Hz samples | '
                 f'fallen={sum(e["fallen"] for e in episodes)}, '
                 f'timeout={sum(e["timeout"] for e in episodes)}')
    fig.savefig(folder / 'torques.png', dpi=160)
    plt.close(fig)
    print('\nJoint                 Limit    Peak     RMS   RawPeak   Clipped%   NearLimit%')
    for row in rows:
        print(f'{row["joint"]:21} {row["limit_nm"]:6.2f} {row["applied_peak_nm"]:7.3f} '
              f'{row["applied_rms_nm"]:7.3f} {row["raw_pd_peak_nm"]:8.3f} '
              f'{row["clipped_percent"]:10.2f} {row["near_limit_percent"]:12.2f}')
    print(f'\nOUTPUT={folder}', flush=True)


if __name__ == '__main__':
    main()
