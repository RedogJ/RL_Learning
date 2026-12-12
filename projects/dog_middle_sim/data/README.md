# Middle 参考数据

## Go2 canter 的重定向

默认参考 `go2_canter_free_centers/motion.npz` 来自 Go2 的 `ai4_dog_canter`，截取源帧 `[430, 459)`，共 29 帧，60 Hz，周期约 0.467 s。数据出处、作者、许可和哈希见同目录的 `clip.json`。

1. 从 Go2 机身位姿与关节角做 FK，取机身系中的四个足球中心。每条腿逐坐标减去自己的周期均值，均值排除重复的末帧。将局部位移变换到 middle 的轴约定，按腿长比缩放；局部水平分量另乘步幅倍率，局部竖直分量另乘抬脚倍率。
2. 四条腿各有一个自由的三维摆动中心。一次优化同时求这四个中心和 28 帧的机身、关节姿态。足部跟踪误差为「当前机身系足球中心 − 待求中心 − 源相对位移」。中心没有默认位置先验。机身跟踪参考位姿，关节平滑项只度量实际关节角的逐帧变化。
3. 默认站姿提供求解初值和机身参考高度。源脚底的世界离地高度缩放后用于判断支撑相位（默认 3 mm）。连续支撑帧的足球中心世界 XY 相同、球底着地；摆动脚和碰撞网格在采样帧上不能穿地。逐帧角差遵守当前 URDF 限速，包括接缝。
4. 循环播放累计根部水平位移和转向。力矩、接触冲击和 PD 可跟踪性需要另行验证。

从工程根目录运行：

```bash
bash run.sh middle retarget
bash run.sh middle reference --speed 0.5 --show-targets
bash run.sh middle reference --headless --cycles 3
```

蓝球是将「优化得到的中心 + 源相对位移」按当前机身姿态变换到世界并扣除脚球半径后的目标。`relative_feet_body` 保存机身系相对运动，`phase_height` 保存支撑分类用的高度，`clip.json` 的 `foot_centers_body_m` 按 FL、FR、RL、RR 保存求出的中心。

历史目录 `go2_canter` 是以默认站姿为中心生成的 IK 参考。`optimize-reference --motion ... --output ...` 支持以已有轨迹为初值。读历史格式时会按记录的哈希加载 Go2 源数据重算相对运动，读新格式时直接使用存档中的相对运动。速度比例可通过 `--velocity-scale` 设置，两个入口均支持。

### 膝关节屈伸对照

`go2_canter_knee` 在同一周期加了一项软跟踪。Go2 的 calf 角减小和 middle 的 LOW 角增大都对应这段步态中的屈膝。求解时对齐方向，各腿分别减去自己的周期平均角，再比较逐帧角度。每条腿的平均弯曲角仍由求解器选择。`--knee-weight` 默认值为 0，本对照版取 0.08。

```bash
bash run.sh middle optimize-reference --motion projects/dog_middle_sim/data/go2_canter_free_centers/motion.npz --knee-weight 0.08 --output projects/dog_middle_sim/data/go2_canter_knee
bash run.sh middle reference --motion projects/dog_middle_sim/data/go2_canter_knee/motion.npz --speed 0.5
```

## Go2 左侧空翻

`go2_sideflip_left_knee` 以 `go2_sideflip_left` 为初值，跟踪 Go2 左侧空翻中四个膝关节的相对屈伸。轨迹共 77 帧，30 Hz，一次侧翻约 2.53 s。慢放时可以用空格观察腾空收腿和落地姿态。

```bash
bash run.sh middle reference --motion projects/dog_middle_sim/data/go2_sideflip_left_knee/motion.npz --speed 0.3
bash run.sh middle optimize-reference --motion projects/dog_middle_sim/data/go2_sideflip_left/motion.npz --knee-weight 0.08 --max-iterations 1800 --output projects/dog_middle_sim/data/go2_sideflip_left_knee
```

## 跨动作的四足相对布局

`go2_canter_layout` 和 `go2_sideflip_left_layout` 共用同一个目标。在机身系逐帧计算四个足球中心之间的六个有向三维向量，与 Go2 同一对脚的向量比较。源向量经过轴变换并乘腿长比例；原有步幅和抬脚倍率仍用于单脚相对运动项。六对向量均使用相同权重，包括摆动和腾空帧。四脚一起平移时这项误差不变。它能约束足间布局，脚相对机身中线的绝对位置仍由其他目标和机器人结构决定。

在仓库根目录运行以下命令重建任一轨迹。将第一行换为 `motion=go2_canter` 即可使用行走数据。`clip.json` 中的 `foot_pair_rms_m` 是所有独立帧及六个足对的三维向量误差模长的均方根。

```bash
motion=go2_sideflip_left
base=projects/dog_middle_sim/data
bash run.sh middle optimize-reference --motion "$base/${motion}_knee/motion.npz" \
  --layout-weight 25 --knee-weight 0.08 --max-iterations 1800 --output "$base/${motion}_layout"
bash run.sh middle reference --motion "$base/${motion}_layout/motion.npz" --speed 0.3
```

## 连续前跳 B

`go2_jump_forward_b/motion.npz` 是 Kine2Go 的 `solo8_jump_forward_b` 到 middle 的运动学参考。采用源片段 `[37, 112)`，保留三次起跳和落地。75 个采样点，60 Hz，每周期 1.233 s，水平净位移约 0.68 m。四足支撑标记来自映射后的源足底高度。

```bash
bash run.sh middle retarget \
  --source projects/go2_mujoco_mimic/data/kine2go/solo8_jump_forward_b/motion.npy \
  --frames 37 112 --knee-weight 0.08 --layout-weight 25 --max-iterations 500 \
  --output projects/dog_middle_sim/data/go2_jump_forward_b
bash run.sh middle reference --motion projects/dog_middle_sim/data/go2_jump_forward_b/motion.npz --speed 0.5
```

当前参考用于查看形态和节奏。含接缝的 74 个动力学检查点中有 13 个通过。三次腾空的质心分别高出首末连线约 10–11 cm，而当前时长对应的自由弹道只允许约 3–4 cm。

### 前跳 B 动力学参考

`go2_jump_forward_b_dynamics` 从上述运动学参考求解。三跳及逐脚支撑顺序沿用原片段，75 个采样点按 36 Hz 播放，一个周期 2.056 s，前进约 0.68 m。求解器同时调整机身、关节和支撑力，按模型电机力矩上限的 80% 设置优化目标，并考虑当前 50 Hz 残差 PD 的目标角范围。含接缝的 74 个节点均通过独立的浮动基和电机限幅检查。这个结果描述离散参考的可行性，闭环策略的跟踪效果需另行验证。

```bash
base=projects/dog_middle_sim/data
bash run.sh middle reference --motion "$base/go2_jump_forward_b_dynamics/motion.npz" --speed 0.5
bash run.sh middle check-dynamics --motion "$base/go2_jump_forward_b_dynamics/motion.npz" --include-seam

# 重建到一个新目录，保留已有参考
bash run.sh middle optimize-jump --jump-fps 36 --motion "$base/go2_jump_forward_b/motion.npz" \
  --output "$base/go2_jump_forward_b_rebuild"
```

### 前跳 B 帧间动力学重定向

`optimize-jump --continuous` 联合优化周期全身样条和四足地面力。整机质心在腾空区间只受重力，速度在支撑切换和周期接缝连续。四足总力与质心加速度一致，求解和导出检查还考虑逐足接触、摩擦锥、电机力矩和转速。`--continuous-flight-trim` 将每次腾空两端的指定种子帧让给支撑，周期时长保持不变。

```bash
base=projects/dog_middle_sim/data
bash run.sh middle optimize-jump --continuous --jump-fps 36 \
  --motion "$base/go2_jump_forward_b_dynamics/motion.npz" \
  --continuous-flight-trim 2 --continuous-workers 8 \
  --output "$base/go2_jump_forward_b_continuous_rebuild"
bash run.sh middle check-dynamics --motion "$base/go2_jump_forward_b_continuous_rebuild/motion.npz"
```

默认仅导出通过加密动力学检查的结果。加 `--continuous-allow-draft` 可保留失败候选，验收状态和各跳的冲量写入 `continuous_dynamics.json`。`middle reference` 按同一条样条回放这类轨迹。

预设支撑段里仍按每只脚的球形足底与地面间隙计算可用支撑力；足底离地时，该足的力不进入动力学平衡。加密复查保留原始分配力，以免掩盖问题：足底高于地面超过 1 µm 且力超过 0.10 N 时会拒绝该参考，报告记录最严重的脚、时刻、间隙和力。`jump_forward_b` 正常训练会重跑验收。

实际模型的电机 VMC 用 `--continuous-motor-vmc --continuous-preserve-pose`。它不接受预设 BW 或 BW/s，也不加 PD 约束：各足地面力通过 $J_i^T f_i$ 进入浮动基逆动力学，受模型摩擦锥、全部 12 台电机的力矩/转速范围及接触几何限制。支撑段内也逐足检查，禁止非足部借力。`--motor-vmc` 复查用实际贴地脚独立分配力，并单独放开质心竖直加速度来求瞬时力范围。该范围使用外近似摩擦锥，只能用于证伪及估算上界，不是整段可达到的冲量；`null` 范围代表其他约束已无解，范围的上端为 `null` 代表该点线性模型无有限上界。没有执行器速率标定，不把力变化率当硬件限值。当前使用固定的模型峰值力矩和 URDF 转速限幅，尚不包含实测的速度–力矩曲线。诊断同时区分质心所需冲量与剔除离地力后的积分；未通过全身验收时，二者均不能当成电机可实现的冲量。

```bash
base=projects/dog_middle_sim/data
bash run.sh middle optimize-jump --continuous --continuous-motor-vmc --continuous-preserve-pose \
  --motion "$base/go2_jump_forward_b/motion.npz" --continuous-flight-trim 3 \
  --continuous-smoothness 3 --continuous-workers 8 --output "$base/go2_jump_forward_b_motor_vmc"
bash run.sh middle check-dynamics --motor-vmc --motion "$base/go2_jump_forward_b_motor_vmc/motion.npz"
```

middle 的电机 VMC 强制使用每腿两台髋电机 ±12 N·m、膝电机 ±2.5 N·m，并校验 MJCF 的传动和执行器范围。最终求解和加密复查都将足底间隙大于 1 µm 的支撑力计为零。有力矩序列时，滑动关节按速度方向计入干摩擦，静止关节按静摩擦区间复核。旧参考缺少力矩序列时沿用保守的干摩擦余量。每个样条节点求解 12 个有界电机力矩，与机身、关节和逐足支撑力一起更新。节点间线性插值，整个周期都遵守电机限幅。联合迭代结束后，固定这条轨迹与足底力，对每个电机再解一次有界线性规划，使 33 点加密网格上的最大关节方程误差尽可能小。每段取 33 个位置，根据 MuJoCo 质量矩阵、偏置、被动力和贴地足力独立重算，逐关节核对所需力矩与求得力矩的差值（允许 0.02 N·m）。越过额定限幅时，草稿模式也不能导出这条电机参考。历史电机草稿用于试训时会重新检查力矩。

同一动作与接触时序下，可以用 `--continuous-initial <已有参考的 motion.npz>` 续优化。这会恢复关节、机身和逐足力的样条节点以及支撑锚点，直接使用最终接触阈值。带有 motor_torques_nm 的参考同时恢复 12 路有界控制。上一次加密检查发现的区间内力矩峰值会加入求解采样点。

若要重算与真实接触对齐的起落，增加 `--continuous-align-events`：在起落节点由当时姿势的最低足底反算质心高度，并与腾空抛物线一起作为等式约束。加密复查要求支撑侧在规定时刻附近仍有接触、腾空段足部不穿地；只碰到单个节点不算落地。可重复传 `--continuous-flight-shift <跳次> <离地偏移> <落地偏移>` 测试不同窗口，例如 `--continuous-flight-shift 2 1 -1` 把第二跳的腾空窗口缩短两个样条节点（不缩短整个周期）。周期三跳、方向和水平位移仍按保姿态模式检查；改变窗口不保证跳高或力矩会下降，需比较实算最高点、冲量和全身约束。

旧的预设包络模式用于数值试验，不代表电机能力：

加 `--continuous-hard-vmc` 时，先按样条的实际质心加速度规划竖直力，再将全身求解中的每条候选投影到同一组限制：腾空零支撑力、支撑力非负、总力与变化率不超限（含接缝）。`continuous_dynamics.json` 的 `vertical_vmc.passed` 只代表这一项通过；整段能否发布仍看全身 `passed` 及启用时的 `pose_tracking.passed`，不能用竖直力通过替代逐足接触或电机复核。

```bash
base=projects/dog_middle_sim/data
bash run.sh middle optimize-jump --continuous --continuous-hard-vmc \
  --motion "$base/go2_jump_forward_b/motion.npz" \
  --vmc-max-force-bw 4 --vmc-max-force-rate-bw-s 220 \
  --continuous-flight-trim 3 --continuous-preserve-pose --continuous-smoothness 12 \
  --continuous-workers 8 --output "$base/go2_jump_forward_b_vmc_rebuild"
```

加 `--continuous-preserve-pose` 会按原动作的起跳和落地对齐相位，限制机身和关节偏差，并保持各跳的质心水平位移向量。导出时加密复查机身偏差是否在 5° 内、单关节偏差是否在 8° 内，同时核对每次腾空的位移。`continuous_dynamics.json` 分别记录动力学与姿态检查结果。

用 `--continuous-smoothness` 设置加速度变化率惩罚权重。惩罚覆盖质心、机身欧拉角和关节样条，也覆盖周期接缝。`continuous_dynamics.json` 记录这三组样条的加速度变化率 RMS。

## motion.npz 格式

读取使用 `np.load(path, allow_pickle=False)`。

- `qpos`：(T,19)，根位置3、根wxyz四元数4、按 `joint_names` 排列的12关节角。
- `qvel`：(T,18)，世界线速度3、机身角速度3、12关节速度，符合 MuJoCo 自由关节约定。
- `times`：(T,)，秒；`fps`：数据帧率。
- `joint_names`：(12,)，middle 原生关节顺序。
- `target_feet`：(T,4,3)，四足映射目标，世界坐标；z表示目标脚底最低高度。
- `actual_feet`：(T,4,3)，实际 `*_sole` site 位置；不一定就是每个姿态下的最低点。
- `foot_ground_height`：(T,4)，实际小腿碰撞网格的最低高度。

四足顺序 FL、FR、RL、RR。每个周期最后一帧是下一周期起点，
关节角重复第一帧，但根部保留前进位移；`reference.Motion` 用 SE(2) 接续，不能简单取模重置。
加载时验证模型哈希与关节顺序。修改了 MJCF 后需重新映射。

### 前跳 B 的虚拟腿运动学预览

`go2_jump_forward_b_virtual_leg` 取 Kine2Go 前跳 B 的 [37, 112) 帧，以 60 Hz 生成一段含周期端点的三跳。杆从第一髋轴的锚点指向脚掌碰撞球心，方向用机身坐标表示。每帧沿该方向采样 1025 个长度并检查解析逆解与三个关节的角度范围。将 Go2 在所属可达区间内的相对伸展比例映射到 middle 在对应方向的最长连续可达区间。选取周期连续的逆解时检查逐步关节限速，并计入腿部碰撞网格的穿地量。

机身朝向沿用跨模型坐标变换，水平位移按两台机器人杆长比的中位数缩放。竖直平移按源动作最低足底的非负离地高度缩放对齐。`clip.json` 记录分腿误差、逐足近地帧数及非足部最低高度。近地统计采用 3 mm 几何阈值。此版本用于检查运动学映射。

```bash
bash run.sh middle reference --motion projects/dog_middle_sim/data/go2_jump_forward_b_virtual_leg/motion.npz --speed 0.5
bash run.sh middle virtual-leg --output projects/dog_middle_sim/data/go2_jump_forward_b_virtual_leg_rebuild
```

## Middle 单跳全周期精修

`nju_jump_0_cycle_v5` 从 `nju_jump_0_hip_clearance_dynamics_v3` 生成。轨迹时长 1 s，采样率 480 Hz。保留第 481 个姿态作为下一周期起点。每个独立帧的足底力保存在 `motion.npz` 的 `support_force_xyz_N`，形状为 (480, 4, 3)，顺序为 FL、FR、RL、RR，单位 N，使用世界坐标。它是优化器求得的支撑力。

从仓库根目录运行下列命令，分别播放、复核已保存的 v5。

```bash
motion=projects/dog_middle_sim/data/nju_jump_0_cycle_v5/motion.npz
bash run.sh middle reference --motion "$motion" --speed 0.5
bash run.sh middle check-dynamics --motion "$motion" --audit-jump
```

用下面的命令复现 v5，输出目录必须尚不存在。

```bash
bash run.sh middle single-jump-dynamics --refine-takeoff \
  --motion projects/dog_middle_sim/data/nju_jump_0_hip_clearance_dynamics_v3/motion.npz \
  --takeoff-shift-ms 20 --iterations 100 \
  --output projects/dog_middle_sim/data/jump_cycle_rebuild
```

省略 `--takeoff-shift-ms` 时，会在 0、8、20、32 ms 四种偏移中搜索，按短求解代价挑选初值。各偏移按采样周期取整。正偏移候选还会将落地支撑提前约 16 ms，给制动留出时间。自动搜索和固定时序可能产生不同轨迹。时序初值允许参考足靠近地面，最终验收按实际球底与平面的几何关系重新判断支撑。

精修同时调整周期内的机身位姿、关节角和四足接触力，保留周期位移和偏航变换。相邻帧关节角差必须符合模型限速。求解中惩罚接触力变化、承重足滑动和关节加速度。运动学提供腿间间隙约束，导出时按四倍采样率复查腿间碰撞。预览与精修分开保存，精修验收失败时不发布候选。

`--audit-jump` 独立检查整段存档力、逐帧力分配可行性、关节角和转速、触地部位、跨腿间隙以及起跳前和落地后各 50 ms 的冲量。两窗内的动量相对误差上限为 2%，冲量除以峰值力的等效支撑时长下限为 10 ms。后者是防止单帧尖峰的工程判据。足端允许最多 0.1 mm 穿透，正间隙仅容许浮点舍入。报告中的滑移速度按竖直力加权，最大滑移速度则覆盖全部触地样本。离散验收通过后仍需独立验证正向动力学、跟踪性能及执行器裕量，`continuous_dynamics_passed` 保持为 false。
