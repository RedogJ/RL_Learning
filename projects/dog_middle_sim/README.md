# Middle SuperMimic 风格强化学习

独立工程：MuJoCo Warp 真实并行仿真 → Replay → 可微世界模型监督 → 闭环想象 → Actor/Critic。
首个任务为 `standing`，参考来自已经验证能用 PD 维持的静态站姿。
原始 URDF/STL、Go2 工程的配置和日志不修改。

`canter` 任务跟踪 Go2 → middle 自由摆动中心的周期参考，使用 `bash run.sh middle reference --speed 0.5` 查看参考。
数据格式、映射方法和精度边界见 [参考数据说明](data/README.md)；当前未替换 standing 训练目标。

这是参照官方关节坐标方案搭建的 Middle 实现，不是直接运行官方 G1/mjlab 工程，也不宣称已完成论文复现。
静止站姿本来就能由 PD 维持；短测跑通不能证明学会了新技能或具有抗扰能力。

## Canter 训练

服务器使用具备 MuJoCo Warp、PyTorch 和 CUDA 的 `isaaclab-base:local` 镜像。Git 中需包含当前 `assets/dog_middle` 模型、项目源码以及 `data/go2_canter_free_centers/{clip.json,motion.npz}`。两个轨迹文件位于本项目目录内。训练直接读取映射结果，校验 MJCF 和关节顺序。运行命令的工作目录是仓库根目录。

```bash
bash run.sh middle train --task canter --num-envs 64 --cycles 500 --run-name canter_v1
bash run.sh middle play --task canter --checkpoint latest
bash run.sh middle train --task canter --resume latest --cycles 500 --run-name canter_v2
```

每个训练环境从首周期内的随机控制时刻初始化机身、关节及其速度。之后按 50 Hz 控制时钟采样 60 Hz 参考，跨周期累积位移和转向。策略接收未来 10 个控制时刻的目标，输出相对下一目标关节角的修正（默认 ±0.25 rad）。仿真和世界模型使用同一条实际下发的关节位置指令，想象从 Replay 记录的相位接续。各项权重见 `tasks/canter/reward_cfg.py`。确定性回放从相位零开始；`--random-reset` 可使用训练的初始化方式。

每 50 个 cycle 和运行末尾保存检查点到 `logs/canter/<运行名>_<时间>/`。`latest` 在所选任务目录内按修改时间查找。检查点同时记录轨迹指纹；续训和回放核对此指纹。回放已下载的模型也可直接用 `--checkpoint 路径/model_500.pt`。

## 同侧步训练

`pace` 跟踪修正落脚后的 NJU `pace_0`。服务器需要本工程的 `data/nju_pace_0_grounded/motion.npz` 和同目录的 `clip.json`。参考周期 8.233 秒，训练在 50 Hz 控制时钟上随机选择起始相位。奖励的初值沿用 canter，可在 [pace 的奖励配置](tasks/pace/reward_cfg.py) 中单独调整。检查点保存在 `logs/pace/`。

```bash
bash run.sh middle train --task pace --num-envs 64 --cycles 500 --run-name pace_v1
bash run.sh middle play --task pace --checkpoint latest --show-reference
bash run.sh middle train --task pace --resume latest --cycles 500 --run-name pace_v2
```

## 跳跃训练

`jump` 跟踪重定向后的 NJU `jump_0`。服务器需要本工程的 `data/nju_jump_0_virtual_hips/motion.npz` 和同目录的 `clip.json`。参考周期 1.0 秒，训练在 50 Hz 控制时钟上随机选择起始相位。奖励的初值可在 [jump 的奖励配置](tasks/jump/reward_cfg.py) 中单独调整，检查点保存在 `logs/jump/`。

```bash
bash run.sh middle train --task jump --num-envs 64 --cycles 500 --run-name jump_v1
bash run.sh middle play --task jump --checkpoint latest --show-reference
bash run.sh middle train --task jump --resume latest --cycles 500 --run-name jump_v2
```

`jump_dynamics_v3` 跟踪同一动作的动力学修正版，使用 `data/nju_jump_0_hip_clearance_dynamics_v3/{motion.npz,clip.json}`。两份文件都需要同步到训练机。这个任务沿用 jump 的奖励、50 Hz 控制和 15 cm 机身高度误差终止条件，单独保存到 `logs/jump_dynamics_v3/`。蓝色叠影显示训练使用的参考。

```bash
bash run.sh middle train --task jump_dynamics_v3 --num-envs 64 --cycles 500 --run-name jump_v3_01
bash run.sh middle play --task jump_dynamics_v3 --checkpoint latest --show-reference --speed 0.5
bash run.sh middle train --task jump_dynamics_v3 --resume latest --cycles 500 --run-name jump_v3_02
```

`jump_takeoff_v4` 跟踪 `data/nju_jump_0_takeoff_v4/` 中修正蹬地时序的参考。首次从 v3 迁移时保留 Actor、世界模型、它们的优化器和累计轮数，按 v4 的目标重新训练 Critic 并采集 replay。训练机需要 v3、v4 各自的 `motion.npz` 和 `clip.json`，以及单独传输的 v3 检查点。把第一条命令中的路径替换成训练机上的实际路径。

```bash
bash run.sh middle train --task jump_takeoff_v4 --resume 'projects/dog_middle_sim/logs/jump_dynamics/latest(4).pt' --num-envs 64 --cycles 500 --run-name jump_v4_01
bash run.sh middle play --task jump_takeoff_v4 --checkpoint latest --show-reference --speed 0.5
bash run.sh middle train --task jump_takeoff_v4 --resume latest --cycles 500 --run-name jump_v4_02
```

### Jump v5 全周期精修

`jump_cycle_v5` 读取 `data/nju_jump_0_cycle_v5/{motion.npz,clip.json}`。参考周期 1 s，按 50 Hz 采样为 50 个控制相位，训练时随机起始。沿用 [Jump 奖励](tasks/jump/reward_cfg.py) 和 15 cm 高度误差终止条件。策略跟踪运动参考，存档足底力仅供动力学复核。日志与检查点单独写入 `logs/jump_cycle_v5/`。

此任务的新训练和续训采用 `Config.apply_training_pd()` 中的参数。目标角为下一控制帧的参考角加上 ±1 rad 范围的策略残差。目标角可以超出机械关节范围，MuJoCo 的关节限位和电机力矩限制仍然生效。每个物理步使用 `60 * (目标角 - 实际角) - 1 * 实际角速度`，不引入参考角速度。环境、奖励和 WM 共用目标角解码。

回放旧检查点会沿用训练时的增益和目标角限幅。从旧检查点续训时，残差幅度和控制增益都会改变，同一策略输出会产生不同的力矩。要独立评估这套参数，建议从零启动并使用新的运行名称。

从零启动、后续续训和回放分别运行下列命令。

```bash
bash run.sh middle train --task jump_cycle_v5 --num-envs 64 --cycles 500 --run-name jump_v5_01
bash run.sh middle train --task jump_cycle_v5 --resume latest --wm-batch 512 --cycles 500 --run-name jump_v5_02
bash run.sh middle play --task jump_cycle_v5 --checkpoint latest --show-reference --speed 0.5
```

新训练默认每次 WM 更新采样 512 个窗口，每个窗口 8 步，每轮更新 10 次。续训会沿用检查点中的训练参数。旧模型首次切换到新批量时，请显式传入 `--wm-batch 512`，之后的新检查点会保存这个值。

也可以从同源的 v3 或 v4 迁移。首次迁移要用源检查点路径，保留源任务的参考文件。沿用 Actor、世界模型、两者的优化器和累计轮次，重新初始化 Critic 并重新采集 replay。服务器已有 v4 训练记录时，从仓库根目录运行下列命令，替换为实际检查点路径。

```bash
bash run.sh middle train --task jump_cycle_v5 --resume 'projects/dog_middle_sim/logs/jump_takeoff_v4/你的运行目录/latest.pt' --num-envs 64 --cycles 500 --run-name jump_v5_from_v4
```

## 左侧空翻训练

`sideflip` 使用 `data/go2_sideflip_left_layout/{motion.npz,clip.json}`。这一版参考跟踪膝关节和六对脚的相对布局，一次侧翻约 2.53 s。部署到服务器时，请同时提交这两个文件。

在工程根目录运行 `bash run.sh middle check-dynamics` 可检查这段参考在各帧所需的支撑力和电机力矩。加 `--frames` 可逐帧查看。检查按参考中的足端支撑标记计算，并将接触切换附近的帧单列。通过表示该帧在模型力矩上限和静摩擦锥内存在力分配，整段动作的跟踪能力需要另行验证。

动力学优化的侧翻参考位于 `data/go2_sideflip_left_dynamics/`。在同一落脚位置和支撑顺序下，优化器把首末离地采样点的间隔设为 0.40 s，联合调整机身位姿、关节角和支撑力。可从根目录慢放并检查循环接缝。

```bash
motion=projects/dog_middle_sim/data/go2_sideflip_left_dynamics/motion.npz
bash run.sh middle reference --motion "$motion" --speed 0.5
bash run.sh middle check-dynamics --motion "$motion" --include-seam
```

要重新生成，运行 `bash run.sh middle optimize-sideflip --output projects/dog_middle_sim/data/sideflip_trial`，输出目录须为新目录。`--flight-intervals` 设置首末离地采样点之间的间隔数，默认 12，每个间隔为 1/30 s。

服务器训练动力学优化版使用任务名 `sideflip_dynamics`。该任务与 `sideflip` 共用侧翻奖励和终止条件，独立保存到 `logs/sideflip_dynamics/`。部署时一并提交 `data/go2_sideflip_left_dynamics/{motion.npz,clip.json}`。从工程根目录执行：

```bash
bash run.sh middle train --task sideflip_dynamics --num-envs 64 --cycles 500 --run-name dynamics_v1
bash run.sh middle play --task sideflip_dynamics --checkpoint latest
bash run.sh middle train --task sideflip_dynamics --resume latest --cycles 500 --run-name dynamics_v2
```

首轮启动日志应显示 `参考=go2_sideflip_left_dynamics`。这版参考每周期 2.40 s，在 50 Hz 控制时钟上有 120 个起始相位。

```bash
bash run.sh middle train --task sideflip --num-envs 64 --cycles 500 --run-name sideflip_v1
bash run.sh middle play --task sideflip --checkpoint latest
bash run.sh middle train --task sideflip --resume latest --cycles 500 --run-name sideflip_v2
```

训练从参考的随机相位开始，按 50 Hz 连续跟踪循环轨迹；默认策略回放从第 0 帧开始。每个控制步比较实际机身和同一时刻参考机身的高度，绝对差超过 0.15 m 或重力投影 Z 分量差超过 0.8 时触发 fallen。回合最长 10 s。世界模型想象使用对应的软终止。奖励配置在 `tasks/sideflip/reward_cfg.py`，检查点在 `logs/sideflip/`。

### 虚拟腿与活动髋布局的左侧翻参考

从 Go2 的 30 Hz 左侧翻映射四个活动髋和髋到脚的虚拟腿，再用源动作的四足支撑时序优化 Middle 的位姿和接触力。在工程根目录播放或复核已有结果：

```bash
data=projects/dog_middle_sim/data
motion="$data/go2_sideflip_left_virtual_hips_dynamics/motion.npz"
bash run.sh middle reference --motion "$motion" --speed 0.5
bash run.sh middle check-dynamics --motion "$motion" --include-seam
```

任务 `sideflip_virtual_hips` 跟踪上述 2.40 秒参考，使用 `tasks/sideflip/reward_cfg.py` 的侧翻奖励，每回合从 120 个控制相位中随机采样起点。训练结果保存到 `logs/sideflip_virtual_hips/`。从仓库根目录运行：

```bash
bash run.sh middle train --task sideflip_virtual_hips --num-envs 64 --cycles 500 --run-name sideflip_hips_v1
bash run.sh middle play --task sideflip_virtual_hips --checkpoint latest --show-reference --speed 0.5
bash run.sh middle train --task sideflip_virtual_hips --resume latest --cycles 500 --run-name sideflip_hips_v2
```

重新生成时给两步选择新的输出目录：

```bash
data=projects/dog_middle_sim/data
source_motion=projects/go2_mujoco_mimic/data/go2_flip_to/sideflip_left_30hz/motion.npy
bash run.sh middle virtual-leg --hip-layout --source "$source_motion" --output "$data/sideflip_hips_trial"
bash run.sh middle optimize-sideflip --motion "$data/sideflip_hips_trial/motion.npz" --output "$data/sideflip_hips_trial_dynamics"
```

### 左侧翻全周期精修参考

`go2_sideflip_left_cycle_v5` 由四髋版 `go2_sideflip_left_virtual_hips_dynamics` 生成。先按 MuJoCo 球形足底重建支撑时序，在 120 Hz 上求初值，再用 480 Hz 联合调整机身、关节与接触力。保持 2.4 秒周期和约 25.84 cm 侧移。任务 `sideflip_cycle_v5` 使用新版参考，其他侧翻任务保留原有轨迹和控制配置。

#### 服务器训练

随代码提交 `data/go2_sideflip_left_cycle_v5/` 下的 `motion.npz`、`clip.json` 和 `audit.json`。从仓库根目录启动，首轮从零训练。续训只读取同一任务的检查点。

```bash
bash run.sh middle train --task sideflip_cycle_v5 --num-envs 2048 --cycles 1000 --run-name sideflip_v5_01
bash run.sh middle train --task sideflip_cycle_v5 --resume latest --cycles 1000 --run-name sideflip_v5_02
bash run.sh middle play --task sideflip_cycle_v5 --checkpoint latest --show-reference --speed 0.5
```

日志位于 `logs/sideflip_cycle_v5/`。启动时核对 `参考=go2_sideflip_left_cycle_v5` 和 `PD kp=60 kd=1 residual_scale=1 clip_pd_target=False`。策略以 50 Hz 更新，在 120 个相位中随机起始。PD 以 500 Hz 执行，目标角为下一个控制时刻的参考角加上 ±1 rad 内的残差，保留电机力矩上限。奖励沿用 `tasks/sideflip/reward_cfg.py`。高度偏差超过 15 cm、重力投影 Z 分量与参考相差超过 0.8 或达到 10 秒都会重置。

#### 查看和重新生成参考

在仓库根目录慢放或复核离散动力学。同步对照视频见 [侧翻参考对比](videos/sideflip_cycle_v5_comparison.mp4)，左右分别是原四髋版和精修版，均为四分之一速运动学回放。

```bash
data=projects/dog_middle_sim/data
motion="$data/go2_sideflip_left_cycle_v5/motion.npz"
bash run.sh middle reference --motion "$motion" --speed 0.25
bash run.sh middle check-dynamics --motion "$motion" --audit-jump
```

复现时选用一个新目录。以下两个时间偏移分别相对插值后主腾空段的离地和落地边界，按各级采样间隔取整。显式指定时序后，优化器按这组时序求解。导出前再次按足底接触几何检查支撑力、力矩、碰撞与起落冲量。

```bash
data=projects/dog_middle_sim/data
bash run.sh middle single-jump-dynamics --refine-takeoff \
  --motion "$data/go2_sideflip_left_virtual_hips_dynamics/motion.npz" \
  --takeoff-shift-ms 20 --landing-advance-ms 16 --iterations 55 \
  --output "$data/sideflip_cycle_rebuild"
```

`audit.json` 的两组数据都在 480 Hz 下计算。旧版按播放时的插值方式加密后再检查。新版的 1,152 个离散帧通过检查，腿间距离另以 1,920 Hz 复查。落地前左后髋力矩接近上限，实际跟踪效果仍需在闭环中验证。

## 连续前跳 B 训练

`jump_forward_b` 从首周期内随机相位初始化，按 50 Hz 采样循环连续样条。播放默认从第 0 相位开始，蓝色模型显示当前时刻的参考姿态。机身高度与同一时刻参考的绝对误差超过 0.15 m，或重力投影 Z 分量差超过 0.8 时触发重置，回合上限 10 s。

旧的 `go2_jump_forward_b_smooth_trial` 仍可用于回放旧检查点，但默认不能用于新训练或续训。正常训练用 `--motion` 指定已通过连续动力学验收的参考；启动前会用当前模型重新检查，不能靠修改 `clip.json` 的状态跳过。试训未验收的草稿时，须每次显式传 `--motion <路径> --allow-unverified-motion`；电机 VMC 草稿仍需通过固定力矩限幅复查。所有草稿都校验连续样条和模型匹配。服务器需要同步该参考的 `motion.npz` 和 `clip.json`，以及任务源码。检查点记录参考路径和指纹。切换参考时请新开训练，不要加 `--resume`。

```bash
motion="projects/dog_middle_sim/data/已通过验收的目录/motion.npz"
bash run.sh middle train --task jump_forward_b --motion "$motion" --num-envs 64 --cycles 500 --run-name jump_b_contact
bash run.sh middle play --task jump_forward_b --checkpoint latest --show-reference
bash run.sh middle train --task jump_forward_b --resume latest --cycles 500 --run-name jump_b_contact_continue
```

前跳的奖励权重和尺度可在 [reward_cfg.py](tasks/jump_forward_b/reward_cfg.py) 中独立调整。初值沿用 middle 的运动跟踪奖励。

### 四髋联合优化版

任务 `jump_forward_b_third_joint` 使用 `data/go2_jump_forward_b_third_joint/motion.npz` 与同目录的 `clip.json`，跟踪完整的 1.233 秒三跳周期。第三跳的腾空段已通过采样复核，起落过渡仍有动力学误差。此任务用这份参考训练残差策略，仿真每个物理步均按模型的电机力矩上限执行。

沿用前跳 B 的奖励、随机起始相位和终止条件。训练结果保存在 `logs/jump_forward_b_third_joint/`。从工程根目录运行：

```bash
bash run.sh middle train --task jump_forward_b_third_joint --num-envs 64 --cycles 500 --run-name third_joint_v1
bash run.sh middle play --task jump_forward_b_third_joint --checkpoint latest --show-reference
bash run.sh middle train --task jump_forward_b_third_joint --resume latest --cycles 500 --run-name third_joint_v2
```

## 策略关节力矩诊断

`check-dynamics` 检查参考轨迹的逆动力学可行性；`diagnose-torque` 则实际回放 checkpoint，记录策略闭环控制的力矩，两者不能混用。

```bash
bash run.sh middle diagnose-torque --task jump_forward_b --checkpoint latest --seconds 10
```

使用原生 MuJoCo CPU 和确定性 Actor，与 `play` 相同的目标角、PD 控制及 fallen/timeout 重置规则。默认从第 0 帧开始，`--random-reset --seed 123` 可检查随机起始相位。`--seconds` 是累计仿真时间，不受回放倍速影响。

按每个物理步（默认 500 Hz）记录限幅前 PD 力矩、实际关节电机力矩和关节状态；不包含被动力矩、接触力矩，也不是实机电机测量。结果保存在 checkpoint 同级新建的 `torque_cycle<轮数>_<北京时间>/`，不覆盖权重：

- `torques.png`：12 关节曲线；灰色为限幅前 PD，蓝色为实际电机力矩，红虚线为模型限幅，竖点线为重置。
- `joints.csv`：峰值、RMS、PD 请求峰值、限幅比例、接近限幅比例。
- `trace.csv` / `trace.npz`：逐物理步完整记录。
- `summary.json`：采样设置、任务与检查点、回合结束原因和各关节统计。

限幅比例是 PD 请求超过模型电机上限的物理步占比；接近限幅指实际力矩达到上限的 99%。本模型单位传动下，会校验实际关节电机力矩与控制值一致。诊断不会关闭失败重置、调节增益或改变训练配置。

## 启动

所有命令从 RL_Learning 根目录执行，全部通过 Docker 使用 `isaaclab-base:local`。
宿主机只需 Docker、NVIDIA 驱动及 Container Toolkit；打开窗口还需要 X11 显示授权。
不再调用宿主机 Python，训练、播放、模型生成与参考映射使用同一套依赖。

```bash
# 正式训练由用户启动；每轮打印真实奖励率、回合统计、WM误差和想象目标
bash run.sh middle train --task standing --cycles 500 --num-envs 64 --run-name standing_v1

# 用指定模型续训，cycles 是本次追加轮数；宿主机路径会转换成容器路径
bash run.sh middle train \
  --resume projects/dog_middle_sim/logs/standing/<运行目录>/model_500.pt \
  --cycles 500 --run-name standing_v2

# 播放策略：Docker 内 MuJoCo 窗口，通过 X11 显示到桌面
bash run.sh middle play --checkpoint projects/dog_middle_sim/logs/standing/<运行目录>/model_500.pt

# 在已有 Docker 环境评估 10 秒；真实物理，不通过 WM 生成运动
bash run.sh middle evaluate \
  --checkpoint projects/dog_middle_sim/logs/standing/<运行目录>/model_500.pt --seconds 10

# 原有 PD 演示仍保留
bash run.sh middle
bash run.sh middle --headless --seconds 30

# 多 hinge FK、奖励梯度、Actor/Critic隔离、CUDA Graph及环境独立性检查
bash run.sh middle check
```

默认 standing 模式下，`--resume latest` / `play --checkpoint latest` 选择 `logs/standing/*/latest.pt` 中最后修改的一份；
不是最好模型，短测运行也可能被选中，建议使用明确路径。
可通过 `MIDDLE_IMAGE`、`MIDDLE_DOCKER_PYTHON` 替换 Docker 镜像/容器解释器。
所有窗口模式自动传递 DISPLAY/XAUTHORITY；`MIDDLE_PYTHON` 不再使用。
`bash run.sh middle build` 和 `bash run.sh middle check-model` 也在容器中运行。
生成模型只开放 `assets/dog_middle/simulation/` 写入；重新映射开放项目 `data/` 写入。

## 配置与文件

```text
dog_middle_sim/
├── config.py                   # 仿真、网络、训练参数
├── environment.py              # 原生 MuJoCo / Warp 后端、PD、reset、历史观测
├── collection.py               # 策略推理、单步采集、回合统计和 Replay 写入
├── physics.py                  # Warp PD kernel；CUDA Graph物理子步
├── math_utils.py               # 连续状态、四元数和坐标变换
├── kinematics.py               # 支持同一 body 多 hinge 的可微身体运动学
├── models.py                   # Actor目标编码器、Dynamics、Critic及归一化
├── replay.py                   # 时间×环境的真实transition环形缓存
├── learner.py                  # 多步WM损失、BPTT和λ-return Critic
├── train.py                    # 采集→拟合→想象→更新、日志和检查点
├── play.py                     # 策略真实物理回放/评估
├── tasks/standing/
│   ├── task.py                 # 静态参考、目标、奖励、软/硬终止
│   └── reward_cfg.py           # 分块奖励权重与sigma
├── build_model.py              # 原始URDF→独立MJCF及初始站姿
├── main.py                     # 旧PD演示入口
├── check_model.py              # URDF/MJCF运动学一致性
├── check_training.py           # 训练关键边界检查
├── run.sh / run_gpu.sh         # 模式分发 / 统一Docker入口
└── logs/standing/              # 独立日志，不进入Git
```

统一运行环境的依赖见 `requirements-training.txt`，由镜像提供。
`requirements.txt` 是历史本机查看器依赖，不用于当前 Docker 启动流程。

## 网络与训练过程

- 完整状态37D：根位置3、wxyz四元数4、关节角12、世界线速度3、机身角速度3、关节速度12。
- WM表示34D：高度1、机身重力方向3、机身线速度3、机身角速度3、关节角12、关节速度12。
- WM输入50D：表示34 + 实际PD目标角12 + 固定仿真context4。
- WM输出18D：机身坐标线速度增量3、角速度增量3、关节速度增量12；再积分位姿，
  将速度转换到下一帧机身坐标系。位置积分系数由真实物理子步数计算。
- Dynamics默认2048×3，Linear/LayerNorm/GELU；初始输出层为零。
- Actor：10帧42D自身历史；10帧21D参考经目标编码器得到32D latent，再与历史一起解码12D有界动作。
  静止参考的未来10帧内容相同；目标含关节角12、机身坐标相对位置3、相对朝向6D。
  Actor隐藏层为512/256/128，较官方默认缩小，配置可调整。
- Actor 输出范围为 [-1,1]。站立任务以默认站姿为中心，运动任务以下一帧参考角为中心。除上述 jump_cycle_v5 新控制配置外，默认偏移上限为 0.25 rad，目标角裁到关节限位。每个物理步按每个执行器的 ctrlrange 限制 PD 力矩。
- Actor自身观测中的关节速度乘0.1、角速度乘0.2；WM状态和误差日志始终使用真实物理单位。
- 输入归一化由新数据持续更新；WM监督损失按固定物理误差尺度配权。
- Critic包含34D状态表示、210D目标、420D自身历史、4D context、1D剩余时间；隐藏层256/128。
- 前10个cycle只拟合WM，再5个cycle校准Critic，然后更新Actor；续训重新填Replay并执行同样预热。
- 每次Actor更新重新采样起点，闭环执行“Actor→WM→新状态→Actor”；16步回报加折扣Critic尾项，
  软终止累计存活概率；Critic通过同一段想象的λ-return监督，5 epochs×4 minibatches。
- 想象时冻结WM参数但保留输入梯度；Actor尾项冻结Critic参数但保留输入梯度；Critic回归完全detach轨迹。
- 真实失败由参考高度/倾斜误差阈值决定；想象使用同一归一化误差的解析sigmoid，没有BCE终止头。
  超时在真实和想象中均截断，Critic显式看到剩余时间。没有自适应RSI；静止参考没有可区分的运动阶段。
- 真实采集默认附加0.1动作探索噪声，回放采用确定性Actor。reset关节/倾斜噪声逐环境独立采样。
- 新增数据每cycle32步，Replay容量320步，即充满后每cycle替换10%；窗口遇到失败/超时后不监督后续跨reset内容。
- 环境数至少4时，固定保留约20%环境用于WM验证，不进入WM监督batch或想象起点。
- Warp 训练在同一条 CUDA 流上依次执行策略图、物理图、奖励与重置图。前两个控制步用于预热，也写入 Replay。加 `--no-cuda-graph` 可关闭三段图捕获。
- Warp 步进后直接读取关节与基座状态，奖励通过并行 FK 计算各刚体位姿。若以后需要直接读取步后的接触或刚体派生量，请先更新对应的物理量。
- 想象中仍按时间顺序选动作和预测下一状态。整段展开后一次计算各帧 FK 和奖励，连续两步共用中间帧，梯度可沿整段轨迹回传。

## 奖励与指标

奖励集中在 `tasks/standing/reward_cfg.py`，真实与想象共用同一函数：

1. 根部全局位置/朝向跟踪。
2. 身体空间位置/朝向跟踪，先按当前根部水平位置和yaw对齐参考。
3. 身体线速度、角速度跟踪静止目标0。
4. 实际下发目标角变化平方和、关节超软限位惩罚。

全部是每秒奖励率乘控制dt，正收益上限合计5/秒；默认无额外alive或一次性failure罚分。
身体速度以相邻控制帧FK位姿差分计算，真实与想象一致。

- `reward_rate`：当前采集段每环境平均每秒收益，不是回合累计收益。
- 加粗的 `return / episode`：这次采集期间实际结束的回合平均累计收益/存活时间；
  没有结束回合时显示 `--`，不会用短窗口冒充完整回合。
- `WM`：按物理误差尺度加权的多步状态损失。
- `验证关节`：保留环境上自由滚动到窗口末的关节角RMS误差，单位deg。
- `metrics.jsonl` 还记录验证根位置cm、姿态deg、一阶/窗口末误差、各奖励成分、Critic损失等。
- `想象总目标`：折扣的存活加权奖励累计 + Critic尾项，不等同于真实回合收益。

## 保存与续训

每50个cycle和正常训练末尾保存编号模型与硬链接latest，包含Actor、WM、Critic、归一化、优化器、
RNG、参考状态、模型哈希、配置和历史区间；不把Replay和物理环境完整快照塞入检查点。
续训使用当前reward_cfg并继承历史，奖励变化会重置Critic并重新预热。
恢复的是模型和优化状态，不是从中断那一帧逐位重放。模型/关节/站姿不匹配会拒绝加载。
首次正式训练应从零启动，不要把 `_smoke_*` 模型当作已训练的正式版本。

## 转换规则与仿真假设

1. 原始 URDF、STL 不修改。当前使用 `urdf_with_motors/*__with_motors.urdf`，
   保留原有12个关节，以及16个电机相关外壳/安装部件的位姿、网格、碰撞和声明惯性。
   16个外观部件不等于16个驱动自由度，主动关节仍为12个。
2. 源文件四个 `*_UP_virtual` 无几何，填有1 kg、单位惯性占位值。排除这些占位参数，
   将每条腿的两个髋轴放在同一个
   MJCF 大腿 body 中，第一轴在该 body 中偏置、第二轴位于原点。保留两个不共点的
   转轴和运动顺序，不替换成 ball joint。这保持原文件的运动学及其无质量连接假设，
   不表示实机的连接件真的没有质量。
3. 原有九个实体的质量、质心和惯性数值原样保留，包括之前指出的质心疑点；
   额外计入16个电机相关实体各0.01 kg及其声明惯性，总质量约2.846 kg。
   中间/脚端共八个无几何节点的1 kg、单位惯性占位值不计入。
   学习器空间跟踪仍针对九个骨架实体，固定电机附件不重复计奖。
4. 外观和碰撞复用原始 STL。MuJoCo 网格碰撞采用凸包，不是逐三角形凹面碰撞。
   初期只允许机器人与地面接触，关闭机器人自碰撞；碰撞几何为 group 3，默认隐藏。
5. 保留原四个 foot 节点为 site；额外从小腿网格底部选取 `*_sole` site 用于
   站姿初始化/诊断。试验脚掌采用半径2 cm的球形碰撞体，小腿网格仍保留碰撞；
   site 本身不参与碰撞。球体位置与半径需要结合实物校准。
6. 用逆运动学求机身水平的四足站姿，再按全部碰撞网格的最低点放置根高度，避免
   初始穿地。不是从实机导出的站姿。BODY 原点高度不等于机身质心高度。
7. 当前仿真假设：地面摩擦 0.8，关节 damping=0.3、frictionloss=0.02、armature=0.002；
   PD 默认 kp=40、kd=1；髋部按 DM6006 的 12 N·m 版本（24 V）设置峰值力矩 12 N·m、空载转速 240 rpm（25.132741 rad/s）；膝部 MG4005V2 为 2.5 N·m、320 rpm（33.510322 rad/s）。无额外外部传动比假设。
   规格来源：[DM-J6006-2EC 手册](https://manuals.plus/damiao/dm-j6006-2ec-servo-motor-manual.pdf)、[MG4005-i10 V2 参数表](https://riotech.co.kr/wp-content/uploads/2024/10/MG4005-i10-V2.pdf)。标准 URDF 的 effort 和 velocity 是独立上限，不能视为可同时达到；仿真按 effort 限力，不强裁速度，也不表示已实现速度–力矩曲线。
8. 这里只能说明模型可加载、运动学一致及当前站姿下 PD 可维持站立；
   不说明可抗任意扰动、不说明已有 RL 策略，也不说明具备 sim2real 精度。

若后续确认中间 link 有真实惯性或修改了关节定义，必须重新评估转换规则；
构建器会对部分不受支持的源结构显式报错，不是通用 URDF 转换工具。
