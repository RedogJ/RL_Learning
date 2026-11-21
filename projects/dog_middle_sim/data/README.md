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
