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
