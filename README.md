# WF-CATS · 轮足机器人盲爬高台

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Isaac Lab](https://img.shields.io/badge/Isaac_Lab-2.3.2-76B900?logo=nvidia&logoColor=white)](https://github.com/isaac-sim/IsaacLab)
[![MuJoCo](https://img.shields.io/badge/MuJoCo-Sim2Sim-007ACC)](https://github.com/google-deepmind/mujoco)
[![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-005CED?logo=onnx&logoColor=white)](https://onnxruntime.ai/)

[项目简介](#项目简介) · [算法原理](#算法原理) · [训练课程](#训练课程) · [环境依赖](#环境依赖) · [运行步骤](#运行步骤) · [致谢](#致谢)

---
测试视频：

<img width="900" height="500" alt="W2_CATS_cover" src="https://github.com/user-attachments/assets/8f4a98a5-ffd7-497d-acbb-ffec2b0934d2" />


B站链接：https://www.bilibili.com/video/BV1vsUuzoEre/?spm_id_from=333.1387.homepage.video_card.click







## 项目简介

轮足机器人在平地上靠车轮高效行驶，遇到高台时则需要借助腿部抬升机身。没有相机和激光雷达，机器人如何判断什么时候该抬腿？

WF-CATS 将这个问题建模为部分可观测条件下的连续控制任务。机器人接收速度指令，从轮速、关节运动和机身姿态的连续变化中判断车轮是否受阻。一个策略负责从平地接近、前轮搭台、后腿蹬伸到台面恢复滚行的全过程，无需输入台阶高度或手动切换动作。

项目以 16 自由度的 WF 四轮足机器人为对象，在 Isaac Lab 中并行训练，将学生策略导出为 ONNX，并在 MuJoCo 中进行跨仿真器验证。**学生策略已在仿真中完成 85 cm 和 1 m 高台攀爬，并在上台后恢复四轮滚行。** 低摩擦条件下仍会出现打滑和支撑不稳。

## 算法原理

### 1. 并行师生强化学习（CTS）

训练时，教师和学生各占一半并行环境，独立与地形交互，共享同一个动作网络（Actor）。区别在于两者如何获得当前状态。

```mermaid
flowchart LR
    T["真实物理状态与地形扫描"] --> E["教师编码器"]
    S["六帧本体观测与速度指令"] --> H["学生 GRU 与状态估计器"]
    E -.->|接触后对齐隐向量| H
    E --> A["共享 Actor"]
    H --> A
    A --> L["12 维腿部位置目标"]
    A --> W["4 维轮速目标"]
```

教师能读取真实机身线速度、碰撞标记、轮地间隙和地形扫描。学生将最近六帧本体观测组成历史窗口，再用 GRU 编码并估计当前状态。

```math
H_t = [o_{t-5}, o_{t-4}, \ldots, o_t]
```

```math
(\hat{v}_t, \hat{c}_t, \hat{h}_t, z_t^S) = f_{\theta}(H_t)
```

四项输出依次为机身线速度估计、各部位的碰撞概率、四个车轮的离地间隙估计和 24 维隐向量。共享 Actor 根据当前观测、技能标记、物理状态和隐向量生成动作。推理时只运行学生网络。

| 模块 | 输入与输出 |
| --- | --- |
| 本体观测 | 每帧 57 维，包含机身角速度、重力投影、速度指令、腿部关节角偏差、车轮相位、关节速度和上一帧动作 |
| 历史编码器 | 逐帧编码后送入隐藏层宽度为 96 的 GRU |
| 共享 Actor | 三个隐藏层，宽度依次为 256、128、64 |
| 学生策略 | ONNX 输入 `[1, 6, 57]`，输出 `[1, 16]`，控制频率 50 Hz |

### 2. 从接触中学习地形信息

在前轮碰到台阶之前，平地行驶与接近高台的观测可能非常相似。若始终要求学生复现教师看到的地形，学生就得从几乎相同的输入推断不同的台高。为此，训练器根据历史窗口内是否出现前轮接触来选择表征学习目标。

```math
\mathcal{L}_{\mathrm{repr}} = (1-m_t)\mathcal{L}_{\mathrm{next}} + m_t\mathcal{L}_{\mathrm{align}}
```

```math
\mathcal{L}_{\mathrm{align}} = 1 - \cos\left(z_t^S, \mathrm{sg}(z_t^T)\right)
```

- **窗口内无前轮接触，掩码为 0**。将当前历史和下一帧观测映射到同一组可学习原型，用双向交叉熵约束两者的分配结果。
- **窗口内有前轮接触，掩码为 1**。利用轮速和关节反馈中的接触信息，最小化师生隐向量的余弦距离。式中的 sg 表示停止梯度，教师向量只作为对齐目标。

两个阶段都使用仿真真值监督状态估计。线速度和轮地间隙采用均方误差，碰撞预测采用二元交叉熵。

### 3. 带代价约束的策略优化（P3O）

仅奖励向前推进时，策略可能借助机身碰撞翻上台面，或长期要求电机输出过大的力矩。WF-CATS 分别估计任务回报、碰撞代价和电机代价，为两类代价设置独立预算。

先计算新旧策略对同一动作的概率比，再将其裁剪到以 1 为中心的区间内。

```math
r_t = \frac{\pi_{\theta}(a_t \mid s_t)}{\pi_{\mathrm{old}}(a_t \mid s_t)}, \qquad
\bar{r}_t = \mathrm{clip}(r_t, 1-\epsilon, 1+\epsilon)
```

PPO 的奖励目标取裁剪前后两项的较小值，限制单次更新带来的收益估计。

```math
L_R = \mathbb{E}_t\left[\min(r_t A_t^R, \bar{r}_t A_t^R)\right]
```

对每个师生分组和每类代价，采用较大值估计策略更新带来的代价变化。上标 R 和 C 分别表示奖励与代价，下标 g 和 j 分别表示分组与代价类别。

```math
\Delta_{g,j} = \mathbb{E}_{t \in g}\left[\max(r_t A_{t,j}^C, \bar{r}_t A_{t,j}^C)\right]
```

将各组的回合平均代价与预计变化量相加，只惩罚超过预算的部分。省略熵正则和辅助损失后，策略损失可写为

```math
\mathcal{L}_{\pi} = -L_R + \frac{\kappa}{|G|}\sum_{g \in G}\sum_j \max(0, J_{g,j}+\Delta_{g,j}-d_j)
```

式中，J 表示回合平均代价，d 表示代价预算，κ 控制惩罚强度。教师和学生各自计算超出预算的部分，再对各组求平均。这样，教师较低的碰撞率不会掩盖学生的碰撞问题。

## 训练课程

| 训练内容 | 目的 |
| --- | --- |
| 台沿起步 | 从前轮已经搭上台面的姿态开始，学习重心前移、后腿蹬伸和后轮收回 |
| 地面起步 | 在 40–100 cm 的多档台高中练习接近、触台、抬升和完整上台 |
| 平地混训 | 保留纯平地环境，抑制无障碍时的误抬腿 |
| 域随机化 | 改变摩擦、质量、质心、驱动增益和执行延迟，并加入观测噪声与外部推扰 |

上台成功以动作结束时的状态为准。机器人需要在没有机身碰撞的情况下，让四轮在台面持续承重并恢复向前滚行。

## 环境依赖

建议在 Linux 下分别配置训练和回放环境，避免 Isaac Sim 自带的动态库影响 MuJoCo。

| 环境 | 主要依赖 |
| --- | --- |
| 训练 | NVIDIA GPU、兼容的 CUDA 驱动、Python 3.11、Isaac Sim、Isaac Lab 2.3.2、PyTorch |
| 数据与日志 | NumPy、h5py、TensorDict、FileLock、TensorBoard |
| 模型导出 | ONNX |
| 仿真回放 | MuJoCo、ONNX Runtime、NumPy、PyTorch |

## 运行步骤

以下命令在完整 WF 工程根目录执行，需要训练脚本、任务源码及 `resources/WF/urdf/WF.urdf` 和配套网格。

### 1. 配置环境

按 [Isaac Lab 安装指南](https://isaac-sim.github.io/IsaacLab/) 配置训练环境 `env_isaaclab`，安装训练工具并创建独立的回放环境。

```bash
conda activate env_isaaclab
python -m pip install h5py tensordict filelock tensorboard onnx

conda create -n unitree_mujoco python=3.11 -y
conda activate unitree_mujoco
python -m pip install mujoco onnxruntime numpy torch
```

### 2. 启动并行训练

```bash
conda activate env_isaaclab
bash scripts/rsl_rl/train_WF_ground_climb.sh \
    --climb_cts \
    --climb_standard_randomization \
    --num_envs 3960
```

启动脚本已包含地面起步课程、平地混训和接触约束。可根据显存调整 `--num_envs`。检查点和日志写入 `logs/rsl_rl/WF_cats/`，在另一个终端中运行以下命令查看训练曲线。

```bash
conda activate env_isaaclab
tensorboard --logdir logs/rsl_rl/WF_cats
```

### 3. 导出学生策略

将 `CHECKPOINT` 设为训练生成的模型路径，保留同目录下的 `config.json`。

```bash
conda activate env_isaaclab
CHECKPOINT="logs/rsl_rl/WF_cats/<运行目录>/model_<轮次>.pt"
python scripts/rsl_rl/export_WF_climb.py "$CHECKPOINT" student.onnx
```

### 4. 在 MuJoCo 中回放

```bash
conda activate unitree_mujoco
python deploy/deploy_mujoco/evaluate_WF_climb.py student.onnx \
    --height 1.00 --speed 0.95 --seconds 8 --auto --viewer
```

`--height` 以米为单位，`--speed` 以米每秒为单位。将高度改为 `0.85` 可切换到 85 cm 高台。无图形界面时去掉 `--viewer`。

## 致谢

感谢 [Isaac Lab](https://github.com/isaac-sim/IsaacLab)、[robot_lab](https://github.com/fan-ziqi/robot_lab) 和 [RSL-RL](https://github.com/leggedrobotics/rsl_rl) 提供的机器人仿真与强化学习工具，以及 [MuJoCo](https://github.com/google-deepmind/mujoco) 和 [ONNX Runtime](https://github.com/microsoft/onnxruntime) 对跨仿真器验证与策略推理的支持。

### 参考论文

| 论文 | 研究主题 |
| --- | --- |
| [CTS: Concurrent Teacher-Student Reinforcement Learning for Legged Locomotion](https://arxiv.org/abs/2405.10830) | 足式机器人运动控制中的师生并行强化学习 |
| [SWAP: Symmetric Equivariant World-Model for Agile Robot Parkour](https://arxiv.org/abs/2606.19928) | 利用左右对称性学习四足机器人跑酷的世界模型 |
| [MUJICA: Multi-skill Unified Joint Integration of Control Architecture for Wheeled-Legged Robots](https://arxiv.org/abs/2605.13058) | 基于本体感觉统一轮足机器人的移动、爬台与跌倒恢复技能 |
| [P3O: Penalized Proximal Policy Optimization for Safe Reinforcement Learning](https://www.ijcai.org/proceedings/2022/520) | 通过惩罚项处理策略优化中的代价约束 |
