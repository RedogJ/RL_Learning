"""Interactive playback of an anchor-video policy using its training physics.

MuJoCo Warp simulates the policy on the GPU. A passive MuJoCo viewer displays
that live state; the blue ghost is only the anchor-aligned kinematic reference.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
from threading import Event
import time


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--motion', type=Path, help='Relocated reference; must match the checkpoint hash')
    parser.add_argument('--speed', type=float, default=1., help='Wall-clock playback rate, not reference retiming')
    parser.add_argument('--ghost-offset-y', type=float, default=0., help='Reference ghost lateral offset in metres')
    parser.add_argument('--reset-delay', type=float, default=3.,
                        help='Extra simulation seconds after reference end/timeout before reset; failures reset immediately')
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--random-start', action='store_true')
    parser.add_argument('--steps', type=int, default=0, help='Control steps; 0 keeps playing until the window closes')
    parser.add_argument('--headless', action='store_true', help='GPU physics smoke test without a window; requires --steps')
    args = parser.parse_args(argv)
    if not math.isfinite(args.speed) or args.speed <= 0:
        parser.error('--speed must be finite and positive')
    if not math.isfinite(args.ghost_offset_y):
        parser.error('--ghost-offset-y must be finite')
    if not math.isfinite(args.reset_delay) or args.reset_delay < 0:
        parser.error('--reset-delay must be finite and nonnegative')
    if args.steps < 0 or (args.headless and args.steps == 0):
        parser.error('--headless requires positive --steps; --steps cannot be negative')
    return args


def validate_assets(checkpoint, motion, robot):
    """Reject mismatched reference/model files before starting the simulation."""
    for path, key in ((motion, 'motion_sha256'), (robot, 'robot_sha256')):
        if hashlib.sha256(path.read_bytes()).hexdigest() != checkpoint.get(key):
            raise ValueError(f'Checkpoint asset hash mismatch: {path}')
    return json.loads(motion.with_name('clip.json').read_text())


def main():
    args = arguments()
    # Keep CLI help/argument validation usable without the GPU dependencies.
    import mujoco
    import numpy as np
    import torch
    from go2_mujoco_mimic.environment import Go2Environment
    from go2_mujoco_mimic.play_policy import load_config, update_ghost
    from go2_mujoco_mimic.tasks.mimic.networks import MotionPolicy
    from go2_mujoco_mimic.tasks.mimic.rewards import quat_mul
    from .anchor import yaw_quat
    from .config import PROJECT
    from .environment import AnchorEnv, ACTION_MAPPING
    from .train import FORMAT

    # Checkpoints are trusted local training outputs, not arbitrary downloads.
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    if checkpoint.get('format') != FORMAT:
        raise ValueError('Expected a VideoMimic anchor checkpoint')
    if checkpoint.get('action_mapping') != ACTION_MAPPING:
        raise ValueError('Checkpoint action mapping mismatch')
    motion = (args.motion or Path(checkpoint['motion'])).resolve()
    robot = PROJECT.parents[1] / 'assets/unitree_model/Go2/mjcf/go2.xml'
    meta = validate_assets(checkpoint, motion, robot)
    cfg = load_config(checkpoint)
    cfg.task.random_reference_start = args.random_start
    cfg.task.observation_noise = False
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(4)
    env = AnchorEnv(cfg, motion)
    env.enable_cuda_graph()
    actor = MotionPolicy(hidden=checkpoint['train']['actor_hidden']).to(env.device).eval()
    actor.load_state_dict(checkpoint['actor'])
    cpu = Go2Environment(cfg.physics_hz, cfg.control_hz, checkerboard=True)
    ghost = mujoco.MjData(cpu.model)
    ghost_opt = mujoco.MjvOption()
    ghost_opt.geomgroup[:] = 0
    ghost_opt.geomgroup[2] = 1
    offset = np.array([0., args.ghost_offset_y, 0.])
    paused = Event()
    viewer = None

    def on_key(key):
        if key == 32:
            if paused.is_set():
                paused.clear()
            else:
                paused.set()

    def display():
        # The viewer is a display, not a second CPU physics simulation.
        with viewer.lock():
            cpu.data.qpos[:] = env.qpos[0].cpu().numpy()
            cpu.data.qvel[:] = env.qvel[0].cpu().numpy()
            mujoco.mj_forward(cpu.model, cpu.data)
        ref = env.ref.sample(env.frame[:1])
        ghost.qpos[:] = cpu.data.qpos
        ghost.qpos[:2] = cpu.data.qpos[:2]
        ghost.qpos[2] = float(ref['pos'][0, 2])
        ghost.qpos[3:7] = quat_mul(yaw_quat(env.qpos[:1, 3:7]), ref['quat'])[0].cpu().numpy()
        ghost.qpos[cpu.qpos_ids] = ref['joints'][0].cpu().numpy()
        mujoco.mj_forward(cpu.model, ghost)
        update_ghost(viewer, cpu, ghost, ghost_opt, offset)
        viewer.sync()

    print(f"VideoMimic cycle={checkpoint['cycle']} | {meta.get('playback_speed', 1.):g}x reference | "
          f"playback={args.speed:g}x", flush=True)
    print('Live GPU physics: solid=policy, blue=anchor reference. '
          'Space=pause/resume; close window or Ctrl+C to exit. '
          f'Failure resets immediately; reference end/timeout resets after {args.reset_delay:g} extra simulation seconds. '
          'Reference holds its final pose during the delay.', flush=True)
    try:
        with torch.no_grad():
            if not args.headless:
                from mujoco import viewer as mj_viewer
                viewer = mj_viewer.launch_passive(cpu.model, cpu.data, key_callback=on_key)
                with viewer.lock():
                    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                    viewer.cam.trackbodyid = cpu.model.body('base_link').id
                    viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 2.2, 135, -20
                    viewer.opt.geomgroup[:] = 0
                    viewer.opt.geomgroup[0] = viewer.opt.geomgroup[2] = 1
                display()
            steps = 0
            timeout_step = None
            reset_delay_steps = math.ceil(args.reset_delay / env.dt)
            while (viewer is None or viewer.is_running()) and (args.steps == 0 or steps < args.steps):
                if viewer is not None and paused.is_set():
                    viewer.sync()
                    time.sleep(.02)
                    continue
                begin = time.monotonic()
                _, reward, failed, truncated, _ = env.step(actor(env.observation()))
                if viewer is not None:
                    display()  # Show the terminal state before resetting.
                if steps % 50 == 0:
                    print(f'step={steps} frame={int(env.frame[0])} reward={float(reward[0]):.4f}', flush=True)
                # Keep stepping the policy/physics after truncation; the noncyclic
                # reference and future goals clamp to the final reference frame.
                if bool(truncated[0]) and timeout_step is None:
                    timeout_step = int(env.steps[0])
                timeout_due = (timeout_step is not None and
                               int(env.steps[0]) - timeout_step >= reset_delay_steps)
                done = failed | (truncated & timeout_due)
                if bool(done[0]):
                    print(f'Reset: failed={bool(failed[0])}, reference_end/timeout={bool(truncated[0])}, '
                          f'episode_seconds={int(env.steps[0])*env.dt:.2f}', flush=True)
                    timeout_step = None
                env.reset(done)
                steps += 1
                if viewer is not None:
                    time.sleep(max(0., env.dt / args.speed - (time.monotonic() - begin)))
    except KeyboardInterrupt:
        pass
    finally:
        if viewer is not None:
            viewer.close()


if __name__ == '__main__':
    main()
