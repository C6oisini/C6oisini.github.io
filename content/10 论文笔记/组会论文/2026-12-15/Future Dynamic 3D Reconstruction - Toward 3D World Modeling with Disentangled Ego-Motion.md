---
title: "Future Dynamic 3D Reconstruction: Toward 3D World Modeling with
  Disentangled Ego-Motion"
authors:
  - Nils Morbitzer
  - Jonathan Evers
  - Artem Savkin
  - Thomas Stauner
  - Nassir Navab
  - Federico Tombari
  - Stefano Gasperini
year: 2026
venue: arXiv 2606.18250 (2026-08-21)
url: https://arxiv.org/abs/2606.18250
status: 已读
rating: null
topics:
  - 组会论文
tags:
  - 论文
limitations:
  - 假设相机内参恒定，内参一旦改变就失效
  - 自回归训练上限 5 步，长时滚动累积漂移
  - 依赖冻结 CUT3R 的 token 空间，教师误差会传下来
  - 把 ego-motion 当动作代理，无法按指定动作生成
created: 2026-12-14
updated: 2026-12-14
---

> 一句话：只看过去几帧，就能猜出接下来谁在动、相机往哪走，还保持立体。

## 0. 读之前你需要知道

**术语卡**

- **世界模型（world model）**：给定过去的观察，预测环境下一步会怎样。生活类比：看半盘棋，推演下一手。
- **隐空间（latent space）与 token**：前者是模型内部的高维向量空间，后者是其中处理信息的最小单位。生活类比：不是存整张照片，而是存一串带编号的关键词卡片。
- **注意力（attention）**：每个 token 按相关程度从别的 token 取信息。生活类比：开会发言前先翻谁的相关记录。
- **transformer（变换器）**：由注意力层堆叠成的网络，一次能看整串 token。生活类比：一屋子人同时交换笔记。
- **CUT3R**：带持久隐状态的连续三维重建模型，用 768×768 的 state 累积历史，再由解码器读回位姿和深度。
- **decoder / head（解码器 / 预测头）**：把内部 token 翻成深度、位姿等可观测量的模块。
- **GT（ground truth，真值）**：评测用来对照的标准答案。
- **zero-shot（零样本）**：训练后不改参数，直接测新数据集。生活类比：只读过本地交规，开到外省也凭常识开车。
- **state-enriched token**：CUT3R 把历史状态混入当前帧后得到的 token。生活类比：照片背面写好了前情提要。
- **masked transformer**：把未来时刻的 token 换成 mask，再一次前向从上下文补出来。生活类比：挡住结局页，只看前文猜结局。
- **teacher-student distillation**：冻结教师看完整序列给出 token 目标，学生只看前 N 帧去模仿。生活类比：老师照答案写标准答案，学生只看题干作答。
- **自回归（autoregressive）**：把刚预测出的 token 放回输入再预测下一步。生活类比：接力跑，每一棒从上一棒手里接棒。
- **自运动（ego-motion）与世界运动（world-motion）**：前者是相机自身运动，后者是场景物体相对世界的运动。生活类比：坐车看树后退是自己动，前车变道是它动。
- **AbsR / δ1**：AbsR 是深度绝对相对误差，越低越好；δ1 是预测与真值比值在 1.25 以内的比例，越高越好。
- **ATE / RPEt / RPER**：绝对轨迹误差 / 相对平移误差 / 相对旋转误差，越低越好。
- **三维重建（3D reconstruction）**：从图像恢复带深度的三维结构和相机位姿。生活类比：把街景视频捏成可绕着看的立体沙盘。

**它站在谁肩上**

- **DUSt3R（2024）**：用 transformer 从图像对直接回归稠密 3D pointmap（每个像素对应一个三维点的图），前馈完成重建与位姿；但它只解释已经看到的画面。
- **Spann3R（2025） / CUT3R（2025）**：给重建模型加空间记忆或持久 state，能边走边累积；CUT3R 还能按给定位姿读出未观测区域。不够在于只重建过去，不预测未来。
- **VGGT（2025）**：任意多图一次重建，不需全局优化；仍是回溯式离线重建。
- **DINO-Foresight / DINO-WM / DINO-world（2025）**：DINO-Foresight 用 DINOv2（自监督视觉基础模型）特征预测未来深度、分割与法线，是本文架构的起点，还依赖任务专用 head；DINO-WM 与 DINO-world 把视觉基础模型特征当世界模型状态。它们都在图像特征空间预测，不显式拆分 ego 与 world motion。
- **2D 生成式世界模型（2023–2025）**：video diffusion 能有照片级真实，却把相机轨迹与场景演化混在图像平面，长时滚动会出现物体变形或消失。

## 1. 动机

生活场景：夜里坐在副驾，闭眼两秒，睁眼时你能大概判断车还在弯道里、前车往前挪了一段。你不需要重画每一帧，只需要知道相机怎么走、物体怎么动。

**以前怎么做**：主流世界模型在 2D 像素或图像特征空间预测未来帧，靠视频扩散（video diffusion）生成很真实的画面。3D 这一支转向占据栅格（occupancy）、点云或传感器合成，但多数依赖昂贵的三维标注或激光雷达（LiDAR），且不显式拆分 ego-motion 与 world-motion。前馈三维重建（DUSt3R、CUT3R）能给位姿和深度，但只重建已见内容。

**为什么不行**：相机往前走时整幅画面都在变，模型容易把它当成物体自己在变，于是长 rollout 出现物体变形、消失（morph or vanish）。混合建模缺少 3D 几何约束，视差和物体一致性会崩。另一些 3D 世界模型只有 2D 特征、不做位姿；有些需要密集标注；极大规模训练（原文举 COSMOS：22M GPU hours、20M hours 视频）在具体任务上不现实。

**为什么现在能做**：CUT3R 这类前馈三维重建模型已在 32 个数据集上预训练约一个月，留下可复用的隐空间和现成 decoder / head；几何先验已经存在，缺的只是把它往未来推的小预测器。用冻结 CUT3R 当 teacher、从 token 空间取标签，就不必再做一次大规模预训练。本文只在 Waymo 上训 student，还把 ego-motion 当作 action 的 latent proxy，无需动作标签。

## 2. 贡献

这一套像给只能回放的电视加装预测键：只给前四帧画面，它要画出两秒后的立体街道，还要另画一条相机轨迹。

- **提出新任务**。证据：把 future dynamic 3D reconstruction from monocular observations 定义为从上下文图像预测未来三维结构与相机位姿，不访问未来图像。
- **给出 FR3D**。证据：第一个在统一 3D latent space 里同时传播 scene state 与 agent pose 的方法；两个 masked transformer 分别预测 pose tokens 和 spatial tokens。
- **解耦换来长时稳定**。证据：zero-shot 在 KITTI 与 nuScenes 上，T+2.0 s / T+2.5 s 的深度与位姿仍优于所有非 oracle 基线（表 1、2）。
- **省数据的蒸馏训练**。证据：CUT3R 冻结、只在 Waymo 训 student，zero-shot 迁到 KITTI 与 nuScenes；表 4 深度还胜使用 GT pose 的 CUT3R-Prompt。
- **推理便宜**。证据：表 17 预测未来 2 秒，FR3D 峰值显存 5.75 GB、延迟 0.85 s，Vista 是 11.60 GB、24.57 s。

## 3. 创新点

以前像把自车运动和路边行人的动作画在同一张纸上，纸一揉就分不清谁在动；这篇给两者各发一本账本，只在关键节点对账。

- **新在哪：任务从 2D 未来特征改成未来 3D latent 重建**。对比对象：DINO-Foresight、DINO-WM 等图像特征预测。有用是因为输出直接是几何与位姿，同一坐标系一致，还能复用 3D 重建 head。
- **新在哪：显式解耦 ego-motion 与 world-motion，双流 + 双预测器**。对比对象：共享 spatial feature space 的世界模型。有用是因为相机运动与物体运动叠在一起，拆开后静态区能锚在 3D，动态区单独学。
- **新在哪：在冻结 CUT3R 的 token 空间做 teacher-student distillation**。对比对象：从零训 2D 生成模型或换专用 decoder。有用是因为只训 Waymo 就继承 zero-shot 能力，成本低。
- **新在哪：训练时把 student 的预测塞回上下文**。对比对象：只用 teacher token 的单步训练。有用是因为模型提前见到自己的 noisy token，减少 rollout drift，与测试一致。
- **新在哪：用双向 cross-attention 绑住 pose 与 spatial 两项任务**。对比对象：各自独立预测（A3 与 A5 的差别）。有用是因为 pose 解释静态几何的投影变化，depth 反推相机位置。

## 4. 方法

### 4.1 整体流程

```mermaid
flowchart LR
  A["上下文图像 I（N=4）"] --> B["冻结 CUT3R 编码器 E"]
  B --> C["逐帧 token F"]
  C --> D["冻结 D_F / D_s 与 state s"]
  D --> E1["z′ 与 F′（state-enriched）"]
  E1 --> P["M_z：Pose Masked Transformer"]
  E1 --> Q["M_F：Spatial Masked Transformer"]
  P <-->|"4 层 cross-attention：info share"| Q
  P --> R["预测 z′（t=N+1）"]
  Q --> S["预测 F′（t=N+1）"]
  R --> T["冻结 CUT3R decoder 与 head"]
  S --> T
  T --> U["未来 ego pose 与 3D 重建"]
  R --> V["自回归：预测 token 加回上下文"]
  S --> V
  V --> P
  V --> Q
  W["完整 N+1 帧（含未来帧）"] --> X["冻结 CUT3R teacher"]
  X --> Y["state-enriched 标签 token"]
  Y --> Z["SmoothL1 损失"]
  R --> Z
  S --> Z
```

一句话解释这张图：冻结的 CUT3R 先把图像变成带状态的 pose / spatial token，两个 masked transformer 各自把 token 往未来推一步，并在 4 层 cross-attention 里交换信息；训练时冻结的 CUT3R 看过完整 N+1 帧，用它的 token 做标签。

![](assets/fr3d/fig2_p3.png)

图 2：FR3D 的总体流程：输入上下文图像，两个 masked transformer 联合预测未来 ego pose 与空间 token，再由 CUT3R 的 head 解码。

读图结论：图上同时有 train time 的 teacher 分支（含未来帧、Smooth L1 损失）和 test time 的纯上下文分支；真正推理时看不到未来帧，未来 token 靠自回归生成。整条流程像一个机场中转站：CUT3R 安检口给每帧打上带历史信息的行李牌，两条分拣线一条管机长、一条管货物，出口再用 CUT3R 的 decoder 把行李还原成深度和位姿。

### 4.2 模块拆解

**模块一：冻结 CUT3R，把每帧变成 state-enriched token**

为什么需要：预测器需要一个既有三维几何含义、又能被现成 decoder 读成深度和位姿的内部表示。自己定义新 token 的话，decoder 也要一起训练，吃不到 CUT3R 的预训练先验。

怎么做：上下文的 N=4 帧先过一次 CUT3R 编码器；每帧图像 token 与上一时刻的 state 经 CUT3R 的两个 transformer decoder 做 cross-attention，得到带状态的 pose token $z'_t$ 与 spatial token $F'_t$，同时刷新 state $s_t$。推理时 token 已经隐含 state，所以不需要再更新 CUT3R 的 state。

这个公式在算：把 N 帧上下文图像逐帧编码成 token 网格。

$$
F=\mathcal{E}(I)\in\mathbb{R}^{N\times D\times H_F\times W_F}
$$

- $I\in\mathbb{R}^{N\times3\times H\times W}$：上下文图像，N=4 帧，H×W 为分辨率。
- $\mathcal{E}$：冻结的 CUT3R 图像编码器。
- $F\in\mathbb{R}^{N\times D\times H_F\times W_F}$：逐帧图像 token，D 是 token 特征维，$H_F\times W_F$ 是 token 网格分辨率。
- 实现里空间分支的网格为 21×32×3328，pose token 为 1×1×768；这两组数字原文在 4.1.3 节给出，上面的 D 与 $H_F\times W_F$ 没有逐项标数。

这个公式在算：让当前帧 token 与上一时刻的 state 通过交叉注意力互相读一次，得到带历史信息的 pose token、spatial token，并刷新 state。

$$
[z'_t,F'_t],s_t=D_F([z,F_t])\leftrightarrows D_s(s_{t-1})
$$

- $z$：送进 $D_F$ 的 pose token；$z'_t$：带状态后的 pose token，实现中 1×1×768。
- $F_t$：第 t 帧图像 token；$F'_t$：带状态的 spatial token，实现中每帧 21×32、通道 3328。
- $s_{t-1},s_t\in\mathbb{R}^{768\times768}$：上一时刻与更新后的 state（CUT3R 的隐状态矩阵）。
- $D_F,D_s$：CUT3R 的图像 token decoder 与 state decoder，二者都冻结；$\leftrightarrows$ 表示选定层之间的 cross-attention 交互。

**模块二：两条 latent stream 与两个 masked transformer**

为什么需要：在共享的 spatial feature space 里预测，相机运动与场景物体运动叠在同一个 token 上，模型分不清是自己在动还是别人在动。论文加开一条 pose latent stream，把这两类运动分给两个预测器：$M_z$ 猜下一时刻 pose token，$M_F$ 猜下一时刻 spatial token。两条流还要在 4 层 cross-attention 里互相读，因为 pose 能解释静态几何的投影变化，depth 也能反推相机位置。

怎么做：训练时未来时刻的 token 换成学到的 mask token，一次前向补出，不做多轮迭代式 mask 补全。spatial 支路在时空网格上跑，每层先跨帧 temporal self-attention，再做帧内 spatial self-attention；pose 支路只做 temporal self-attention。两条流之间插 4 层双向 cross-attention。

这个公式在算：从 N=4 帧的带状态 pose token 与 spatial token 出发，由两个 masked transformer 分别预测下一时刻的 pose token 和 spatial token，中间交换信息。

$$
[z'_{t_{N+1}},F'_{t_{N+1}}]=M_z([z'_{t_1},\dots,z'_{t_N}])\leftrightarrows M_F([F'_{t_1},\dots,F'_{t_N}])
$$

- $z'_{t_i}$：上下文第 i 帧的 state-enriched pose token，形状 1×1×768，i=1…N，N=4。
- $F'_{t_i}$：上下文第 i 帧的 state-enriched spatial token，形状 21×32×3328。
- $M_z$：Pose Masked Transformer，4 层、4 个 attention head、hidden dimension 1152。
- $M_F$：Spatial Masked Transformer，12 层、8 个 attention head、hidden dimension 1152。
- $\leftrightarrows$：info share，即 4 层双向 cross-attention，等间距插在两个 transformer 的深度里。
- 输出 $z'_{t_{N+1}}$、$F'_{t_{N+1}}$ 由冻结的 CUT3R head 解成相机内参（camera intrinsics）、相机位姿和多视角一致深度。

解耦在这里的具体含义是：**两个 latent stream**（pose token / spatial token）加**两个各自独立的 masked transformer**（$M_z$ / $M_F$）。它们不是完全断开，而是在 4 个节点由 cross-attention 连通。论文对 disentanglement 的定义是：把视觉空间观察到的运动分成 ego 与 world 两个不同但相连的来源。

**模块三：teacher-student 蒸馏与自回归训练**

为什么需要：从头学一个 3D 世界模型需要大规模数据和算力；CUT3R 已经学过空间常识。把这些知识蒸馏进预测器，比重新训练 decoder 便宜，也把 CUT3R 的 zero-shot 能力带了过来。

怎么做：给一段 N+1 帧的图像序列，冻结 teacher CUT3R 在每个时刻预计算 state-enriched tokens；student 只拿前 N 个时刻的 token，预测第 N+1 个时刻。两者逐 token 做 smooth L1，pose 项乘 $\lambda=10$。

这个公式在算：学生预测的下一时刻 pose token 与老师标签的距离，以及所有空间位置上逐 token 的距离；两项再按 $\lambda$ 加权。

$$
L_{pose}=\mathbb{E}_{s\sim\mathcal{S}}\big[\ell(\tilde z'_{t_{N+1}},z'_{t_{N+1}})\big]
$$

$$
L_{spatial}=\mathbb{E}_{s\sim\mathcal{S}}\left[\frac{1}{|\Omega|}\sum_{p\in\Omega}\ell\big(\tilde F'_{t_{N+1}}(p),F'_{t_{N+1}}(p)\big)\right]
$$

$$
L=L_{spatial}+\lambda L_{pose}
$$

- $\mathcal{S}$：训练序列集合，$s\sim\mathcal{S}$ 表示从中采样一条序列。 
- $\tilde z'_{t_{N+1}}$、$\tilde F'_{t_{N+1}}$：teacher 的 pose / spatial token 标签，形状分别为 1×1×768 和 21×32×3328。
- $z'_{t_{N+1}}$、$F'_{t_{N+1}}$：student 的预测。
- $\ell$：Smooth L1 损失，大误差时像 L1、小误差时像 L2，阈值 $\beta=0.1$。
- $\Omega$：空间 token 位置集合；$p\in\Omega$ 是一个位置；$|\Omega|$ 是位置数，对应 21×32 的网格。
- $\lambda=10$：固定的 loss 权重，原文说自己不声称对 $\lambda$ 最优。

**标签从哪来**：teacher 的标签来自冻结 CUT3R 对完整 N+1 帧（含未来帧）算出的 state-enriched tokens，既不是 RGB，也不是 depth 图，也不是人工标注。CUT3R 的 encoder、decoder、head 在训练中都不更新，标签只监督 student 的两个 masked transformer。

**自回归**：推理时没有 teacher token，也没有未来帧；如果训练只见 teacher 的完美上下文，一进自回归就会因自己的误差越滚越偏。训练时把 context 里一部分 token 换成 student 自己的预测，用 sliding window 逐步提高这个比例；context 长度固定 N=4，rollout horizon 从单步逐渐加长，上限 5 步。原文说这有两个好处：对自预测的 noisy token 更鲁棒，并变相扩充训练数据。像学骑车，家长一开始扶后座，然后慢慢松手。

### 4.3 关键细节

- **冻结与缓存**：CUT3R 全程冻结，训练前把全部训练序列的 CUT3R 特征算好并缓存；训练只跑两个小 transformer。
- **尺寸**：spatial transformer 12 层 / 8 头 / hidden 1152，pose transformer 4 层 / 4 头 / hidden 1152；两条流之间 4 层 cross-attention。spatial token 21×32×3328，pose token 1×1×768，state 768×768。
- **训练设置**：context N=4，rollout 上限 5 步；AdamW（β1=0.9，β2=0.99），effective batch 32，8 张 NVIDIA A100；学习率 pretraining 1×10−4、finetuning 5×10−5，cosine annealing；SmoothL1 的 β=0.1，λ=10。

## 5. 实验结果

读这些数字像看体检报告：不能只看总分，还要看哪个时域、哪个指标在拉开差距。

**实验设置**

- **数据集与切分**：训练用 Waymo Open Dataset（oracle CUT3R 的训练分布内）；KITTI 与 nuScenes 做 zero-shot，两者对 FR3D 和 oracle 都是分布外。附录 E 在 Dynamic-RE10K 上 fine-tune 室内动态场景。KITTI 评测 512×144，nuScenes 512×288，Waymo 主表 512×336。Waymo 的 train / val 切分与主表用哪个 split 原文未给；附录 D 用 Waymo val split。表 5 还筛出 Waymo 无 ego-camera motion 的场景，条数原文未给。
- **骨干模型**：冻结的 CUT3R，state 768×768，在 32 个数据集上预训练约一个月；它用两个 transformer decoder 把 state 读进每帧 token。FR3D 只训两个 masked transformer：spatial 12 层 / 8 头 / hidden 1152，pose 4 层 / 4 头 / hidden 1152，之间 4 层 cross-attention；空间 token 21×32×3328，pose token 1×1×768。
- **训练预算**：8 张 NVIDIA A100，effective batch 32；AdamW（β1=0.9，β2=0.99），学习率 1×10−4 预训练、5×10−5 微调，cosine annealing；先若干 pretraining epochs，再少量 finetuning epochs。epoch 数、训练样本数、总 GPU hours、时长原文未给。context 固定 4 帧，训练 rollout 上限 5 步；λ=10，SmoothL1 的 β=0.1。
- **基线**：上界 CUT3R（Oracle）访问被测序列全部图像（上下文加未来帧），是 oracle 参照，不是可部署模型。下界 Copy Last 只把最后观察到的 3D scene tokens 复制到未来，无 pose 输出。DINO-Foresight（去掉主成分分析（PCA）下投影、用 DINOv2 全特征分辨率、深度改回归、与本文同训练集）是 2D 特征预测基线；CUT3R-Foresight（作者自建）把它的 DINOv2 特征换成 CUT3R 的 scene tokens；另有 CUT3R-Foresight + Mz，与用 CUT3R state readout 加 GT pose 的 CUT3R-Prompt，二者也是作者自建的对照。效率对比 Vista。
- **指标**：深度 AbsR（越低越好）、δ1（越高越好），上限 80 m，预测与 GT 做逐帧 scale-and-shift alignment；附录另报 GT median scaling，趋势一致。位姿 ATE、RPEt、RPER（越低越好），先与 GT 做 Sim(3) alignment（允许旋转、平移和尺度）。解耦分析用 relative depth change（mean absolute log-ratio，%），附录另有 relative depth scale、symmetric Chamfer distance；效率报 peak VRAM (GB) 与 latency (s)。
- **推理设置**：从最后一张 context frame 起算，context 4 帧。至少预测两个额外相机位姿才能做有意义的对齐（两点连成线总能对齐）。KITTI 看 T+0.6 s / 1.0 s / 2.0 s，nuScenes 看 T+0.75 s / 1.25 s / 2.5 s；pose 只报 KITTI T+1.0 s / 2.0 s 与 nuScenes T+1.25 s / 2.5 s。推理按自回归 rollout：预测 token 回到上下文，不访问未来图像，也不更新 CUT3R 的 state（token 已隐含 state）。模型是确定性回归，温度与随机性不适用；推理 batch size 与逐时刻步数原文未给。

**主表（文字提炼，Table 1 深度，本文 vs 最强基线）**

最强基线指除 oracle 外、在该时域该指标上最好的方法。

| 数据集 / 时域 | 指标 | 本文 | 最强基线 | 提升 |
| --- | --- | --- | --- | --- |
| KITTI T+0.6s | AbsR ↓ | 0.116 | 0.128（DINO-Foresight） | 0.012 |
| KITTI T+0.6s | δ1 ↑ | 0.868 | 0.857（DINO-Foresight） | +0.011 |
| KITTI T+1.0s | AbsR ↓ | 0.132 | 0.156（DINO-Foresight） | 0.024 |
| KITTI T+1.0s | δ1 ↑ | 0.835 | 0.807（DINO-Foresight） | +0.028 |
| KITTI T+2.0s | AbsR ↓ | 0.178 | 0.197（DINO-Foresight） | 0.019 |
| KITTI T+2.0s | δ1 ↑ | 0.758 | 0.745（DINO-Foresight） | +0.013 |
| nuScenes T+0.75s | AbsR ↓ | 0.182 | 0.185（CUT3R-Foresight） | 0.003 |
| nuScenes T+0.75s | δ1 ↑ | 0.740 | 0.737（CUT3R-Foresight） | +0.003 |
| nuScenes T+1.25s | AbsR ↓ | 0.197 | 0.205（CUT3R-Foresight） | 0.008 |
| nuScenes T+1.25s | δ1 ↑ | 0.710 | 0.701（CUT3R-Foresight） | +0.009 |
| nuScenes T+2.5s | AbsR ↓ | 0.229 | 0.249（CUT3R-Foresight） | 0.020 |
| nuScenes T+2.5s | δ1 ↑ | 0.660 | 0.638（CUT3R-Foresight） | +0.022 |

oracle CUT3R 在同两个最晚时域：KITTI T+2.0 s 的 AbsR / δ1 为 0.086 / 0.921，nuScenes T+2.5 s 为 0.163 / 0.771。它是访问未来帧的上界参照；FR3D 缩小了和它的距离，但没有超过它。

**主表（文字提炼，Table 2 位姿，本文 / 最强基线）**

位姿基线只有 CUT3R-Foresight + Mz（没有其它可比的 pose 基线）。

| 数据集 / 时域 | ATE ↓ 本文 / 基线 | RPEt ↓ 本文 / 基线 | RPER ↓ 本文 / 基线 |
| --- | --- | --- | --- |
| KITTI T+1.0s | 0.256 / 0.424 | 0.340 / 0.493 | 0.729 / 1.128 |
| KITTI T+2.0s | 0.403 / 0.626 | 0.306 / 0.482 | 0.857 / 1.262 |
| nuScenes T+1.25s | 0.192 / 0.459 | 0.262 / 0.541 | 0.616 / 0.791 |
| nuScenes T+2.5s | 0.437 / 0.812 | 0.335 / 0.608 | 0.660 / 0.997 |

**原文实验图**

![](assets/fr3d/fig1_p1.png)

图 1：FR3D 用单目上下文预测未来动态 3D 重建，能处理双向车流（上）并平滑估计转弯（下）。

读图结论：绿色是 oracle 的轨迹（它看得到未来帧），蓝色是本文只用上下文预测的轨迹，两条在转弯时贴得很近。作者还指出 oracle 的 pose 本身有抖动（jitter），而自回归训练让 FR3D 对这些 noisy token 更稳。

![](assets/fr3d/fig3_p9.png)

图 3：nuScenes 与 KITTI 上的 zero-shot 动态场景定性结果（左 nuScenes，右 KITTI；各两组场景）。

读图结论：只给 4 张 context images，预测点云仍与 oracle 接近；在 KITTI 骑行者转弯、nuScenes 车辆右转与自车左转等场景里，模型同时跟上了自车与他车的运动。

![](assets/fr3d/fig4_p15.png)

图 4（附录 B）：nuScenes 上另一个 zero-shot 转弯场景。

读图结论：context 里转弯才刚开始，预测的蓝色相机轨迹把弯平滑转完，oracle 反而更抖；这支持作者的说法：自回归训练让模型对 teacher token 的 noise 更鲁棒。

![](assets/fr3d/fig5_p16.png)

图 5（附录 B）：两个失败案例，模型把动态物体的纵向与横向运动混在一起。

读图结论：自车在路口减速时，横穿的车辆被预测成横纵混合的运动。它暴露了训练数据偏向纵向运动的局限，需要更多样的数据。

**原文实验表**

![](assets/fr3d/tab1_p6.png)

表 1：KITTI / nuScenes 上的 zero-shot 深度对比，按三个时域报 AbsR 与 δ1。

读图结论：FR3D 在所有时域和两个指标上都优于三个非 oracle 基线，但同一时域与 oracle 的差距还在，说明访问未来帧确实带来额外信息。

![](assets/fr3d/tab2_p6.png)

表 2：KITTI / nuScenes 上的 zero-shot 位姿对比。

读图结论：FR3D 的 12 个数值全部优于 CUT3R-Foresight + Mz，但距离 oracle 上界仍远，尤其是 RPER。

![](assets/fr3d/tab3_p7.png)

表 3：Waymo 上的组件消融，A0–A9。

读图结论：A3 只加 pose model，深度与 A2 持平；A4 的 autoregressive 带来小幅且随时域增大的深度增益，pose 的 ATE / RPEt 改善但 RPER 变差；A5 的 info share 大幅提升；A6 深度最好，pose 与 A5 互有胜负；A9 说明高分辨率 fine-tune 后全面变好。

![](assets/fr3d/tab4_p8.png)

表 4：Waymo 上的深度对比（512×336），另比 CUT3R-Prompt 与 DINO-Foresight。

读图结论：即便给 CUT3R 的 state readout 喂 GT pose，CUT3R-Prompt 在两个时域仍输给 FR3D；作者用这一点说明只在 Waymo 上蒸馏训练也有效。

![](assets/fr3d/tab5_p8.png)

表 5：固定相机子集上的解耦分析，按 static / dynamic 区域报 relative depth change（%），并分成带 / 不带 frame-wise scale alignment。

读图结论：static 区域的变化远小于 dynamic 区域；对齐后 static 只剩 0.4–1.6%，说明预测出的场景动态不是把相机运动误当成物体运动。

![](assets/fr3d/tab6_p8.png)

表 6：静态 / 动态场景下的位姿误差。

读图结论：FR3D 的 pose 误差对 scene motion 不敏感：1 s 内几乎一致，2 s 时 dynamic 的 ATE 0.51 还略低于 static 的 0.59，RPER 也是动态更低；作者据此说 pose forecasting 是 motion-robust 的。

**附录里的定量结果（原文 Table 7–18，未另裁图）**

- 表 7 / 8：静态与动态区深度（224×224）。T+2.0 s 静态 FR3D 0.145 / 0.794，CUT3R-Foresight 0.170 / 0.751；动态 0.337 / 0.542 对 0.353 / 0.521。
- 表 9–13：更短的时域、GT median scaling 与静态 / 动态重评，趋势与主表一致；表 11 说 info share 对长时域更有利。
- 表 14：scale drift，relative depth scale 从 T+0.2 s 的 1.54 降到 T+2.0 s 的 1.18，oracle 约 1.67–1.68。
- 表 15：shape stability，symmetric Chamfer distance；FR3D 0.157 / 0.141 / 0.141，CUT3R 0.148 / 0.143 / 0.146。
- 表 16：Dynamic-RE10K，FR3D fine-tuned 的 T+1 / +3 / +5 深度 AbsR 0.02 / 0.06 / 0.10，δ1 0.99 / 0.96 / 0.90；Copy Last 0.03 / 0.08 / 0.12、0.98 / 0.91 / 0.86。pose 的 T+3 是 ATE 0.01 / RPEt 0.03 / RPER 0.51，T+5 为 0.02 / 0.04 / 0.63。
- 表 17 / 18：预测未来 2 秒 FR3D 5.75 GB、0.85 s，Vista 11.60 GB、24.57 s；4 帧 context 0.175 s，10 帧预测 0.545 s，总 0.854 s（A100-SXM4-40GB）。

**消融告诉我们什么**：A0 是 CUT3R（Oracle）@224，A1 Copy Last @224，A2 是只用 spatial 分支的 CUT3R-Foresight @224；A3 = A2 + $M_z$，A4 = A3 + autoregressive，A5 = A3 + info share；A6 = A4 + A5，就是 FR3D @224。A7–A9 是 512×336 的 oracle / Copy Last / FR3D。A2→A3 只加 pose token，深度不动；A3→A4 深度小升，pose 的 ATE / RPEt 变好但 RPER 变差；A3→A5 的 info share 提升最大；A6 深度最强，pose 与 A5 互有胜负。我的推断：真正关键的是双向 cross-attention，而不是把两个 task 的头硬拼。

**这些实验够不够支撑结论**：zero-shot 跨两个分布外数据集、六个时域、完整消融、解耦分析与效率数字互相能对上，基本够。缺口：只训 Waymo，zero-shot 只测驾驶；室内 Dynamic-RE10K 只有深度、无 GT pose，按 oracle 评。没有多 seed、方差或置信区间；没有和 3D occupancy / 点云类 world model 比；没有 λ、β、cross-attention 层数消融。oracle 只是看未来帧的 CUT3R，不是严格上界；尺度对齐也掩盖了 Table 14 的 drift。

## 6. 局限性

局限像一张只画了主路的导航地图：市区两秒内够用，一拐进横街或开久了，比例尺就开始骗人。

**作者自己承认的**：训练数据对动态物体的纵向运动有 bias，遇到横向运动（cross traffic）时会把横向与纵向运动混在一起（图 5）；作者说更多样的数据可缓解。预测还有 scale drift，且每滚一次就变差，作者认为加入几何约束可能有所帮助。Impact statement 还提到：明显的分布偏移、传感器噪声、对抗输入和长尾场景会导致退化，并建议未来加入不确定性建模。

**我看出来的**：

- **隐形假设**：3.3 节明说方法假设 camera intrinsics 保持不变；若内参变了，pose 与 depth 的解锁关系就不成立。它也没有动作输入，把 ego-motion 当 action 只是隐式代理，不能按指定动作生成未来（我的推断）。
- **机制边界**：整个 student 都活在冻结 CUT3R 的 token 空间里；CUT3R 在分布外产生错误 token，student 没有机会自行修正。推理又不更新 CUT3R 的 state，误差只能沿 token 传递。
- **边界条件**：训练 rollout 最多 5 步，超过测试时域后是否可用没有证据；Table 14 的 scale drift 就在长端变大。
- **缺的对比**：没有和 OccWorld、Drive-OccWorld 这类 3D occupancy world model 或 4D 点云生成模型做定量比较，3D world modeling 的定位还缺跨范式对照。

## 7. 一句话总结

用一句大白话：FR3D 把目标从猜下一段视频改成猜下一段 3D 场景和相机轨迹，用冻结的 3D 重建基础模型当老师，只看过去四帧就能预测两秒后的立体世界。

类比：一个只看过四张街景照片的司机，要在脑子里画出两秒后的立体街景和方向盘转角；他靠的是早已学会的空间常识，不是重新学认路。

核心公式：

$$
\boxed{L=L_{spatial}+\lambda L_{pose},\qquad \lambda=10}
$$

一句话读这个式子：空间 token 的误差照常算，pose token 的误差按 10 倍权重加上去。

## 8. 可复用点

方法卡：[[../../../30 方法卡片/冻结重建模型的潜空间蒸馏]]、[[../../../30 方法卡片/自运动解耦的潜空间预测]]。

拆这套方法像拆一台乐高车：先找能转着用的底盘（冻结 3D 基础模型），再看两个方向盘怎么接线（双流 + 信息共享），最后看怎么在没答案时练（教师蒸馏 + 自回归）。

- 如果我要在自己的项目里用：找一个已经学好了 3D 几何的冻结基础模型，把你的预测任务写进它的 token 空间，用它的 encoder / decoder / head 做标签和读出，别重新训 decoder。
- 凡是环境与智能体自身会混在一起的预测任务，先各给一个 token stream 和 predictor，再用少量双向 cross-attention 交换信息；完全共享会混，完全断开会丢约束。
- 训练自回归模型时，固定 context 长度，用 sliding window 逐步把 teacher token 换成 student token，rollout horizon 从 1 步加到 5 步；这是便宜的课程学习。
- 需要省算力时先缓存冻结模型的输出：本文把所有训练序列的 CUT3R 特征提前算好缓存，训练只跑两个小 transformer。
- 做 zero-shot 对照时同时放三根线：oracle（看未来）、最强 baseline、Copy Last（下界）。不然只跟弱基线比会看不出 gap。
- 训练不收敛时先查：latent token 的 SmoothL1 数值量与 pose loss 是否悬殊；本文 λ=10 是固定手选、未声称最优，换任务要自己调。

## 9. 我的疑问

这些问题像拿到别人的菜谱：材料、火候都写了，但几克盐、几分钟还是得自己试。

- 训练样本数、epoch 数、总 GPU hours、实际训练时长原文只写 several 与 a small number，没有数字，复现预算算不出来。
- sliding window 的替换比例、开始时机、每个 horizon 采样多少步都没给；context 固定 N=4，rollout 上限 5 步，但推理时是否严格 5 步、和评测 T+2.0 s / 2.5 s 怎么对应，原文未给。表 18 还出现 "Forecast for 10 frames"，与 5-step 的关系也没解释。
- 式 (2) 的 $z$ 没有在记号表里单独定义，记号表只列了 $z'_t$。我按送入 decoder 的 pose token 来理解，原文没把 $z$ 与 $z'_t$ 的区别说清。
- 论文没有 τ 这个符号；损失阈值用 $\beta=0.1$，时域用 T+K。我按原文符号写，没有硬造 τ。
- oracle 是上界的说法只是参照：它看得到未来帧，但作者自己指出它的 pose 有 jitter；能不能把它当严格上界，我的判断是只能当经验参照。
- 解耦的量化证据只有 static / dynamic 区域的 relative depth change；两个 latent stream 仍通过 4 层 cross-attention 强耦合，论文没有测两个流之间还有多少信息泄漏。这是我没有看到直接证据的地方。
