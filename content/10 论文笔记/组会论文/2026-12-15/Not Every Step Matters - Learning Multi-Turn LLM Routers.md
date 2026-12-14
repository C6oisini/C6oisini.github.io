---
title: "Not Every Step Matters: Learning Multi-Turn LLM Routers"
authors: []
year: 2026
venue: ICLR 2027 submission (double-blind)
url: https://openreview.net/forum?id=6RIl9QzFfV
status: 已读
rating: null
topics:
  - 组会论文
tags:
  - 论文
limitations:
  - pivotal 标签依赖候选面板与有限树
  - Q_perf 取记录树内最优，非成功率
  - 固定 D(s) 阈值依赖奖励尺度可比
  - 成本头依赖固定价格混合，非实时用量
created: 2026-12-14
updated: 2026-12-14
---

> 一句话：多轮任务里，只在换模型真能改变结局的步骤上仔细挑模型。

材料来源：本地 PDF `/tmp/groupmeeting-2026-12-15/noteverystep.pdf` 与同目录文本；匿名投稿，作者栏留空。

## 0. 读之前你需要知道

**术语卡**

- **pivotal（关键性）/ pivotal state（关键状态）**：固定任务和当前历史，改选候选模型就会让最终结果明显不同，这样的状态叫 pivotal state。生活类比：同一道菜换厨师，试吃的最高分和最低分差出半分以上，才算这道菜的关键选择。
- **反事实 rollout 树（counterfactual rollout tree）**：从同一历史分叉，每条边让一个候选模型走一步，再往下跑到终局，所有记录连成一棵树。生活类比：同一路口让不同司机分别开，记下最后谁到了终点。
- **Q_perf**：从某个模型选择往下，树里能找到的最好终局回报。生活类比：问选了这位司机后面最好能开到哪里，不是问他平均违章几次。
- **D(s)**：同一状态上，各候选模型 Q_perf 的最大值减最小值，本文以 $D(s)\ge 1/2$ 判 pivotal。
- **蒙特卡洛树搜索（MCTS）**：Monte Carlo Tree Search；用有限次模拟分配预算，不枚举整棵树。生活类比：下棋只把可能翻盘的几路算深。
- **锚定交叉熵（Anchored CE）**：本文的三项损失 $L_{\mathrm{rank}} + L_{\mathrm{perf}} + L_{\mathrm{cost}}$；排名项教比较，锚定项把分数拉回回报尺度，成本项教省钱。生活类比：既要排名，又要记住分数的绝对单位，还要记价格表。
- **$L_{\mathrm{rank}}$ / $L_{\mathrm{perf}}$ / $L_{\mathrm{cost}}$**：分别是同状态模型排序损失、逐点 performance 回归损失、cost-to-go 回归损失；三者都更新共享编码器。
- **λ / d(s)**：λ 是推理时的总体成本权重，λ = 0 只看性能；d(s) 是当前状态下预测的前两名性能分差。
- **ALL-STRONG / ALL-CHEAP**：永远用最强模型 sonnet-4-6 / 永远用最便宜模型 gpt-oss-120b 的两个固定基线。

**它站在谁肩上**

- RouteLLM（2024）与 RouterBench（2024）：用偏好数据或离线题库为一次提问选模型。不够用在于整段 query 只选一次，看不到执行中环境反馈带来的变化。
- STEER（2025）与 TRIM（2026）：在推理轨迹内部按置信度或过程分（process score）做逐步路由（stepwise routing）。前者偏小模型不确定就换，后者偏哪步关键；本文换问法：同一状态换模型会不会改变最终结果。
- DialRouter（2026）等顺序路由：已经比较对话分支或使用 session 信号。不够用在于没有把模型身份之间的结果差，单独拿来筛训练数据。

## 1. 动机

生活类比：接力赛跑到一半，教练可以从五名跑者里换一个人跑下一棒。有的棒次谁上都差不多，有的棒次换人就定输赢。把每一棒都当作同样的决策来管，等于把注意力平均撒在没有差别的棒次上。

**以前怎么做**：主流路由器按一次 query 选模型，或在一串推理中按置信度、过程分选小模型和大模型。智能体（Agent）每做一步都会收到环境观察，下一条历史随之改变，模型还要再选一次。

**为什么不行**：步难不等于换模型有用。如果五个模型都在这步算错，或者都能做对，这个难点没有路由价值。作者用两类反例说明：一个看似必要的 SQL 查询（query the molecule ID）被 Qwen3-235B 选成 label，但后面改回来，最终都成功，于是它是 non-pivotal；一个只需点购买的简单步骤，四个模型成功、一个模型多点一次 features 检查后没成功，于是它是 pivotal。只看一条轨迹成功或失败，也答不出当时换一个模型会不会翻盘。

**为什么现在能做**：原文没有单列这一节。我的推断是，MCTS 能在有限预算下保存同一状态的多模型分支，0.6B 的 embedding 小模型也足够便宜，使逐状态训练和逐观察在线路由都可行。它依赖的不是突然变强的新能力，而是把反事实比较变成可收集的数据。

## 2. 贡献

生活类比：贡献像先砍掉体检套餐里的大多数项目：发现真正会改诊断结果的项目只占少数，再只验这几项，反而更准。

- **模型选择的价值高度集中**。证据：Table 1 的三个域 pivotal-state share 只有 14.9–27.9%；pivotal-only oracle replay 在 InterCode-SQL 和 SWE-bench 达全步 oracle 的 100%，在 WebShop 达 79%；non-pivotal-only oracle replay 只剩 36%、63%、5%。
- **只训 pivotal 样本更省且更好**。证据：主线只用 248,734 / 761,656 个 state–model examples，占 32.7%；三域 success 为 0.422/0.573/0.710，高于使用 100% 数据的 all decision states，也高于十五种保留全状态的尝试。
- **主路由以更低成本追平或超过 ALL-STRONG**。证据：源域三项全胜，六项 benchmark 中五项不输；In-domain Avg. 0.568 对 0.520，OOD Avg. 0.618 对 0.623，只差 0.005；473-task suite 的 expected cost 从 $290.95 降到 $151.75，降 47.8%。
- **成本可按状态软调**。证据：改动 Eq. 9 的 λ 得到不同 operating points；SQL 上 λ = 0.4 时 success 0.406、$0.0176 per task，ACRouter 是 0.387、$0.0233（Figure 3）。

## 3. 创新点

生活类比：像公司做预算，把所有部门一刀切省钱往往伤到关键项目，只在省不省不影响结果的地方省才划算。本文把这套判断装进路由。

- **新在哪：pivotal 由反事实结果差定义，不由步骤难度定义**。对比对象：ATLAS 的 critical steps、CARL 的 action entropy，以及 STEER、TRIM 的置信度或过程分。有用是因为难而全错的步骤不该花高价，简单但能分胜负的步骤才值得挑模型。
- **新在哪：把监督预算从状态覆盖改成 pivotal 对比覆盖**。对比对象：全状态监督，以及保留全状态的 reweighting、gating、自适应温度等十五种机制。有用是因为 32.7% 的样本在三域都赢了这些对照。
- **新在哪：收集时优先扩模型分歧大的子树**。对比对象：plain MCTS 和统一任务预算。有用是因为方差奖励 $U_{\mathrm{sub}}$ 能把搜索引向深层才出现的模型差异，训练树的 pivotal-state share 因此提高。
- **新在哪：Anchored CE 同时保留排名和绝对尺度**。对比对象：逐点 MSE 和纯 CE。有用是因为 Eq. 9 要拿性能分差与成本差比较，没有 performance anchor 时分数没有可比的单位；Qwen 的 In-domain Avg. 从 MSE 的 0.457、CE 的 0.507 升到 0.568。
- **新在哪：推理时按预测分差调成本权重**。对比对象：每一步用同一个固定 λ。有用是因为领先模型差距大时该保性能，差距小时才该省钱，固定系数做不到这种分段。

## 4. 方法

生活类比：复习时，整套模拟卷都做不等于提分；只在会拉开排名的那些题上反复练，才可能用更少时间拿更高分。这篇把会拉开排名的题换成换模型会拉开最终结果的步骤。

### 4.1 整体流程

```mermaid
flowchart LR
  S["任务 + 当前历史 s"] --> B["MCTS 收集<br/>展开 state–model 边"]
  B --> T["counterfactual rollout tree<br/>同一 s 下并列候选模型"]
  T --> Q["叶子回报回传 Q_perf<br/>取最大，不取期望"]
  Q --> D{"D(s) ≥ 1/2 ?"}
  D -->|是| P["pivotal state<br/>248,734 条 state–model 样本"]
  D -->|否| X["不进主训练"]
  P --> L["Anchored CE<br/>L_rank + L_perf + L_cost"]
  L --> R["编码器 + 双头<br/>Q̂_perf、Q̂_cost"]
  R --> I["Eq. 9 逐状态推理<br/>π_λ(s)"]
  I --> A["选定模型执行一步 → 新历史 s′"]
  A --> B
```

一句话解释这张图：收集阶段让同一历史并列试不同模型，从叶子把最好回报往回填成 Q_perf；只有落差够大的状态留下算三种损失，得到能预测性能与成本的双头 router；推理时用 Eq. 9 在每个新历史重新选模型。

### 4.2 模块拆解

**模块一：pivotal 是反事实结果差，不是步骤难度**

为什么需要：一个难点如果所有候选模型都失败，换模型没有价值；一个关键步骤如果所有模型都能过，换模型也没有价值。要看的是模型动作之后的终局，并且允许后面补救。

怎么做：状态 $s$ 下，路由器选模型 $m\in M$ 生成下一个动作。每条出边调用一个模型，后续步骤还能用任意候选模型。把每个模型选择下面能找到的最好终局回报往回填：

$$
Q_{\mathrm{perf}}(s,m)=
\begin{cases}
r(s,m), & \text{该边终止},\\[2pt]
\max_{m'\in A(s'_m)}Q_{\mathrm{perf}}(s'_m,m'), & \text{否则}.
\end{cases}
$$

- $s$：当前状态，包含任务和到此为止的交互历史；编码后是 1024 维向量。
- $m$：触发下个动作的模型，取值于五模型面板 $M$。
- $A(s)$：在 $s$ 上已经展开过分支的模型集合，是 $M$ 的子集；decision state 至少展开两个模型。
- $s'_m$：选 $m$ 执行一步后到达的状态，仍是文本形式的任务与历史。
- $r(s,m)$：该边终止时的标量终局回报，文中在 $[0,1]$ 内，SQL、SWE-bench 多为 0/1，WebShop 为 graded。
- $Q_{\mathrm{perf}}$：从该模型选择往下的最好终局回报，标量在 $[0,1]$。

这里取 max 是回溯式上界：它回答选了 $m$ 后还来得及做到多好，不要求 $m$ 独自收尾。它不估计选 $m$ 的成功概率；树里没记录到成功的分支，出树后仍可能成功。

定义 pivotal 还差一个门槛：

$$
D(s)=\max_{m\in A(s)}Q_{\mathrm{perf}}(s,m)-\min_{m\in A(s)}Q_{\mathrm{perf}}(s,m),
\qquad s\text{ is pivotal if }D(s)\ge \tfrac12.
$$

$D(s)$ 是同一状态上各模型最好可得回报的跨度，标量。二值奖励下，它意味着至少一个模型选择找到过成功续写、另一个没有；graded reward 下表示回报差至少 0.5。标签只相对当前候选面板和已收集树成立，增加分支或后续续写都可能改它。

**模块二：用 MCTS 把预算投向能暴露差异的比较**

为什么需要：若穷举模型序列，深度 $T$ 时有 $|M|^T$ 条；五模型、10 步时超过一千万条，只能采样部分树。

怎么做：每次迭代沿树策略走到一个未试过的模型或终局，再 rollout 到终局；终端回报更新路径上的访问统计，rollout 转移也留在收集树里，轨迹最多 $T=10$ 个 environment steps。收集先做 150-iteration MCTS probe，以新终端节点中成功的比例估 $p_i$，即任务 $i$ 的 probe solve-rate。第二阶段预算为

$$
n_i\propto \frac{1}{\sqrt{p_i+\alpha/p_i}},\qquad \alpha=0.01.
$$

- $p_i$：任务 $i$ 的 probe solve-rate，范围 $[0,1]$。
- $n_i$：分给任务 $i$ 的额外 MCTS 迭代数，是无量纲单元。
- $\alpha=0.01$：调节形状的常数；$p_i$接近 0.1 时 $n_i$ 最大，接近 0 或 1 时变小。
- $p_i=0$：原文不给额外预算。额外池共 $3000|S|$ 次迭代，$S=\{i:p_i>0\}$，再按上式分给保留下来的任务。

这样更多预算给结果混合的任务，不是最难的任务。树内选分支时，用 $U(s)=\operatorname{Var}_{m\in A(s)}\hat Q(s,m)$ 作在线方差代理，再沿子树 max-back 成 $U_{\mathrm{sub}}(s,m)$：

$$
\operatorname{score}(m)=\hat Q(s,m)
+\bigl(C+\beta U_{\mathrm{sub}}(s,m)\bigr)\sqrt{\frac{\ln N(s)}{N(s,m)}},
\qquad C=1.4,\ \beta=2.
$$

- $\hat Q(s,m)$：搜索中的价值估计，标量，不是最终回溯的 $Q_{\mathrm{perf}}$。
- $N(s)$：状态访问次数；$N(s,m)$：该模型边的访问次数，均为非负整数。
- $C=1.4$：UCB1 探索系数；$\beta=2$：方差奖励的放大系数。
- $U_{\mathrm{sub}}$：子树里模型选择方差的 max-back 值，标量；深层分歧大也能给这个分支加分。
- score：本轮 MCTS 要展开的模型分，越大越先选。

$U_{\mathrm{sub}}$ 只在搜索时引导探索，最终 pivotal 标签仍用完整收集树的 $D(s)$。

**模块三：两个逐点目标和同状态 rank 目标**

为什么需要：只回归 $Q_{\mathrm{perf}}$ 会花力气拟合所有模型共享的状态难度，而路由只关心模型之间的相对差。作者还预测剩余成本，因为同一选择既改结果也改之后还花多少钱。

共享历史编码器接两个头。performance 目标逐点回归：

$$
\mathcal L_{\mathrm{perf}}(s,m)=\bigl(\hat Q_{\mathrm{perf}}(s,m)-Q_{\mathrm{perf}}(s,m)\bigr)^2.
$$

- $\hat Q_{\mathrm{perf}}(s,m)$：performance head 的 sigmoid 输出，标量在 $[0,1]$；每个状态对五个模型各出一个分。
- $Q_{\mathrm{perf}}(s,m)$：Eq. 1 回溯目标，标量在 $[0,1]$。
- $\mathcal L_{\mathrm{perf}}$：单个 state–model 的平方误差，标量。

成本用带 target network 的 cost-to-go 目标：

$$
\mathcal L_{\mathrm{cost}}(s,m)=
\left(\hat Q_{\mathrm{cost}}(s,m)-
\left[c(m)+\gamma\min_{m'\in A(s'_m)}\bar Q_{\mathrm{cost}}(s'_m,m')\right]\right)^2.
$$

- $\hat Q_{\mathrm{cost}}(s,m)$：cost head 的 softplus 输出，非负标量。
- $c(m)$：模型 $m$ 的固定无量纲混合价格比，以 sonnet 归一为 1；不用单次调用的真实 token 数。
- $\gamma=0.99$：折扣因子；该边终止时后续成本为 0。
- $\bar Q_{\mathrm{cost}}$：target network 的成本预测；每 500 个 optimizer step 硬更新。
- $\min_{m'}$：沿该模型之后最省的候选续写估后续花费。

逐点回归之外，再把同一状态模型拉出来排序。设 $\hat p(m\mid s)$ 是预测 performance scores 的 softmax，目标软分布用回溯回报的 softmax：

$$
\mathcal L_{\mathrm{rank}}(s)=
-\sum_{m\in A(s)}p_\tau(m\mid s)\log \hat p(m\mid s),
\qquad
p_\tau(m\mid s)=\frac{\exp(Q_{\mathrm{perf}}(s,m)/\tau)}
{\sum_{m'\in A(s)}\exp(Q_{\mathrm{perf}}(s,m')/\tau)},\ \tau=0.5.
$$

- $A(s)$：只对同一历史展开过的模型做归一化，向量长度是展开模型数；不把未展开模型算进来。
- $p_\tau(m\mid s)$：从回溯回报导出的软目标，总和为 1，保留并列和高低差。
- $\hat p(m\mid s)$：预测 performance scores 经 softmax 的模型分布，总和为 1。
- $\tau=0.5$：目标温度；越小越接近 argmax，越大越平。
- $\mathcal L_{\mathrm{rank}}(s)$：这个状态的交叉熵，标量。

给模型全体加同一个常数不改排序，所以减去平均回报不改变目标分布。最终损失把三项相加：

$$
\mathcal L_{\mathrm{ours}}=\mathcal L_{\mathrm{rank}}+\mathcal L_{\mathrm{perf}}+\mathcal L_{\mathrm{cost}}.
$$

三项权重都是 1 且都更新共享编码器。$\mathcal L_{\mathrm{perf}}$ 是 anchor，把预测分差拉回回报的绝对单位，供 Eq. 9 与成本比较。纯 CE 只删 $\mathcal L_{\mathrm{perf}}$，逐点 MSE 只删 $\mathcal L_{\mathrm{rank}}$；两者都保留成本监督。这个三项目标叫 Anchored CE。

**模块四：pivotality-aware inference 用预测分差调成本**

为什么需要：每一步固定同一成本系数太粗，领先模型分差大时省小钱会误事，分差小时不省钱又浪费。

怎么做：对当前历史预测每个模型的性能与成本，把最高与次高预测性能的差距记为 $d(s)$，按下面规则选模型：

$$
\pi_\lambda(s)=\arg\max_{m\in M}\left[
\hat Q_{\mathrm{perf}}(s,m)
-\lambda\frac{r}{r+d(s)}\hat Q_{\mathrm{cost}}(s,m)
\right],\qquad r=0.05.
$$

- $\pi_\lambda(s)$：当前步选中的模型。
- $d(s)$：前两名预测 performance score 的差，标量在 $[0,1]$；并列时为 0。
- $r=0.05$：正数常数，决定从重成本到重性能的过渡尺度。
- $\lambda\ge0$：总成本权重；$\lambda=0$ 时只取预测性能最高的模型，主结果用这个设置。
- $r/(r+d(s))$：当 $d(s)$ 大时变小，几乎只看性能；当 $d(s)$ 小时接近 1，把成本惩罚放回来。
- $\hat Q_{\mathrm{cost}}$：非负成本预测，单位已由固定价格混合归一。

每次环境观察后都用更新历史重算；router 只看当前历史，但预测目标指向下一步之后的表现和花费。

### 4.3 关键细节

- **编码器与双头**：主模型全量微调 Qwen3-Embedding-0.6B；1024 维 embedding 过 1024→512→256 的 MLP（每层 ReLU + LayerNorm），再接两个线性头，输出五个 sigmoid performance scores 与五个 softplus nonnegative cost scores。EmbeddingGemma-300m 变体只换 text encoder。
- **长历史处理**：输入最多 2048 tokens，左截断，优先留最近的 agent steps；没有另外拼接 model-history feature。
- **样本漏斗**：decision states 至少展开两个模型；全树 204,816 个 decision states 产生 761,656 个 state–model examples。按 $D(s)\ge1/2$ 只留 62,393 个 pivotal states、248,734 个 examples，占 32.7%。
- **优化协议**：1 epoch，AdamW，lr $10^{-5}$ 余弦退到 $10^{-6}$；8 张 GPU（卡型原文未给），每卡 8 条、无梯度累积、effective batch 64；bf16 与 gradient checkpointing；三个种子只改初始化与数据顺序。
- **其它超参**：$\tau=0.5$、$\gamma=0.99$、三项等权、target network 每 500 step 更新；收集轨迹上限 $T=10$，SWE-bench 在线评测上限 50 calls。

## 5. 实验结果

生活类比：看这张表像看球队换人，不只问换了谁，要问换完后比分和工资单各变多少。

**实验设置**

- 数据集与切分：InterCode-SQL、WebShop、SWE-bench Verified 的任务全集为 338、200、500，按根任务 60/20/20 分 train/dev/test：SQL 202/68/68，WebShop 120/40/40，SWE-bench 300/100/100。同一根任务的所有后代状态同区，收集和训练只用 training roots。源域评测用 68、40、100 个 task；OOD 用 ALFWorld 50、InterCode CTF 100、τ-bench retail 115，均无收集或训练根任务。
- 骨干模型：主 router 编码器是 Qwen3-Embedding-0.6B，另有 EmbeddingGemma-300m（Gemma）变体。五模型 panel 是 sonnet-4-6、haiku-4-5、deepseek-v3.2、qwen3-235b、gpt-oss-120b。
- 训练预算：761,656 个 state–model examples，筛后 248,734 个（32.7%；62,393 个 pivotal states）；1 epoch，AdamW lr $10^{-5}$ 余弦到 $10^{-6}$，8 GPU、effective batch 64、bf16、三个 seeds。长历史至 2048 tokens，左截断。
- 基线：RANDOM 是 uniform per-step routing；ALL-STRONG 是 sonnet-4-6，ALL-CHEAP 是 gpt-oss-120b；prior routers 有 task-level 的 ACRouter、multi-round 的 Router-R1、query-level 的 PROTEUS 与 RouteLLM。训练目标对照为 MSE、CE、Anchored CE，编码器对照为 Gemma、Qwen。Router-R1 的适配是 offline-tree adaptation，作者说不是 faithful reproduction。
- 指标：performance 用 success / success rate，越高越好；InterCode-SQL 的 success 按 exact 判，只有最终提交的 query 返回完整正确结果才算 success；WebShop 用官方 graded terminal reward∈[0,1]；SWE-bench Verified 用 official resolved rate（FAIL TO PASS 和 PASS TO PASS 测试）；ALFWorld、InterCode CTF 用官方 terminal task-success indicators。Cost 是 mean API price in US dollars per task，累加轨迹中每次模型调用，越低越好。Avg. 对域内三项等权平均。
- 推理设置：fully online，每次环境观察后 router 选一个 panel model，该模型在官方环境执行下一动作；panel 全部 temperature 0。Table 2 用 λ = 0；成本扫描用本文 λ∈{0.2, 0.4, 0.8} 对 fixed λ∈{0.01, 0.1, 0.2}，r = 0.05。Interaction limits：InterCode-SQL 10 steps、WebShop 10 steps、SWE-bench Verified 50 configured calls、ALFWorld 35 steps、InterCode CTF 10 steps；τ-bench retail 原文未给。所有 learned 行是三 seed 的 mean ± std。

**主表文字提炼（λ = 0；最强固定模型基线 ALL-STRONG）**

| 方法 | InterCode-SQL | WebShop | SWE-bench | In-domain Avg. | OOD Avg. |
| --- | --- | --- | --- | --- | --- |
| ALL-STRONG | 0.358 | 0.551 | 0.650 | 0.520 | 0.623 |
| 本文 Qwen + Anchored CE | 0.422 | 0.573 | 0.710 | 0.568 | 0.618 |
| 本文 − ALL-STRONG | +0.064 | +0.022 | +0.060 | +0.048 | −0.005 |

本文在源域三项全赢，也超过最强 prior router Router-R1 的 In-domain Avg. 0.478。OOD 上它追平 ALFWorld 的 0.893，CTF 以 0.280 超过 ALL-STRONG 的 0.260，τ-bench 以 0.681 输给 0.716；OOD Avg. 仍低于 ALL-STRONG 0.005，所以只能说六项中五项不输，不能说 OOD 全胜。OOD 上最强 prior router RouteLLM 的 Avg. 是 0.570。

Table 1 的 pivotal-state share 来自独立 plain-MCTS audit：SQL、WebShop、SWE-bench 的 held-out task 各一棵 3000-iteration tree（68/40/100 个任务），同五模型 panel，审计树从不用于训练。

目标排序也支持设计：从 MSE 到 CE，Gemma 源域平均 0.443→0.488，Qwen 0.457→0.507；加 performance anchor 后到 0.505 与 0.568。成本上，本文在六个 benchmark 都低于 ALL-STRONG，OOD macro cost 降 26.4%；按任务量加权，473-task suite 的 expected cost 从 $290.95 降到 $151.75，省 $139.20，即 47.8%。

**原文实验图**

![](assets/noteverystep/fig1_p2.png)

图 1：同一 SQL 历史下，第 2 步不同 schema-inspection actions 的下游价值接近，第 3 步不同 aggregation plans 才拉开差距，D 分别为 0.08 与 0.88。读图结论：必要或困难的步骤未必 pivotal，换模型是否改变最终结果才是定义。

![](assets/noteverystep/fig2_p5.png)

图 2：左两栏是分配规则与 task budgets，右栏比较 plain MCTS（灰）与 final pipeline（绿），并拆出 task gate 与 β = 0 到 Eq. 3 的 matched exploration change。读图结论：最终收集树的 pivotal-state share 为 39.7%、24.6%、24.2%，比 plain MCTS 的 23.8%、10.5%、16.4% 高 15.9、14.1、7.8 个百分点；这是经干预的训练树，不是独立审计的 14.9–27.9%。

![](assets/noteverystep/fig3_p8.png)

图 3：三个源域的 success–mean cost ($/task) 曲线；红线扫 λ 的 Eq. 9，标记是 baseline 与 λ = 0 的 router。读图结论：SQL 的 λ = 0.4 点 0.406、$0.0176 已超过 ACRouter 的 0.387、$0.0233；WebShop 的 λ = 0.2 点 0.501、$0.0180 也超过 ACRouter 的 0.487、$0.0255；SWE-bench 的 0.500、$0.369 接近 ACRouter 的 0.523，但省 62% cost。

![](assets/noteverystep/fig4_p9.png)

图 4：固定 λ（灰）与 Eq. 9 的 state-dependent 成本惩罚（红）对比，两条线共享 λ = 0 端点。读图结论：固定系数很脆，SQL 从 λ = 0 增到 0.01，success 从 0.422 降到 0.377 而 cost 降得不多；SWE-bench 同一步把 0.710 降到 0.440。按预测分差调权在相同实际成本下多数点不差，但收益不均，SWE-bench 还非单调。

**原文实验表**

![](assets/noteverystep/tab1_p4.png)

表 1：held-out tasks 的 within-tree oracle upper bound 与 restricted oracle-guided replay，括号是 all-step oracle return 的比例。读表结论：三个域 pivotal-state share 为 27.9%、21.5%、14.9%；ORACLE at pivotal steps only 为 0.956、0.762、0.730，即全步的 100%、79%、100%；non-pivotal-only 只剩 36%、63%、5%。这是树内 oracle 上界，不是可部署的策略。

![](assets/noteverystep/tab2_p7.png)

表 2：λ = 0 的 main online routing performance，三 seed 的 mean ± std；粗体和下划线标出各列最好的方法。读表结论：Qwen + Anchored CE 的 In-domain Avg. 0.568 高于 ALL-STRONG 的 0.520，OOD Avg. 0.618 略低于它的 0.623；同时 MSE→CE→Anchored CE 的排序支持本文目标。

![](assets/noteverystep/tab3_p8.png)

表 3：pivotal-only 与 all-state 训练对照，三 seed 的 mean ± std；中间行是十五种保留全状态的 pivotal-aware 机制的逐列最好结果。读表结论：all decision states 用 100% 数据得到 0.373、0.481、0.653，best all-state attempt 为 0.402、0.566、0.703，pivotal only 只用 32.7% 数据却得到 0.422、0.573、0.710。

![](assets/noteverystep/tab4_p9.png)

表 4：同一历史下不同动作可以保住或改变终局。读表结论：SQL 126 是 non-pivotal，Qwen3-235B 选了错列但后续改回、仍 success，其他四模型也 success；WebShop 157 是 pivotal，Sonnet 4.6 点 click[features] 没有 recorded success，其他四模型点 click[buy now] 都 success。步骤难不难、重不重要，都不能单独推出 pivotal。

**消融告诉我们什么**：Table 3 固定了 Qwen encoder、Anchored CE、优化协议和 λ = 0，只改训练状态，所以可以把三域增益归到 pivotal 过滤；十五种保留全状态的 reweighting、gating、温度等尝试，逐列最好也仍低于它。Table 1 是树内 oracle 分解，不能当成可训练成绩。Figure 4 支持按预测分差调成本，同时承认更强惩罚仍可能伤性能。

**这些实验够不够支撑结论**：六项 benchmark 全在线、三 seeds、OOD 不参与收集或训练，比离线 routing accuracy 更接近实际。缺口也明显：47.8% 只算在线推理的 API price，未算生成反事实树的一次性成本；OOD Avg. 仍比 ALL-STRONG 低 0.005；D.5 的 linear probe 只有 0.55 accuracy（chance 为 0.50），换 4B encoder、EmbeddingGemma 或 pairwise probe 也没明显改善，说明状态的 representation separability 仍是瓶颈。

## 6. 局限性

生活类比：把这篇的边界想成走廊里的摄像头只拍到前 10 米，后面发生什么，画面里没有，不能当成没发生。

**作者自己承认的**：pivotal 是相对候选模型和当前历史定义的，加模型分支或后续续写（continuation）都会改标签；Q_perf 只表示树里找到过好续写，不估计成功率，未记录成功的分支在树外仍可能成功；成本惩罚更强时性能仍可能下降，SWE-bench 非单调。

**我看出来的**：

- 隐形假设：2048 tokens 的左截断历史足以让 0.6B embedding 判断模型差异。我的推断是，长 SWE 轨迹的早期诊断被截掉时，分差预测会失真；原文没有做这项审计。
- 边界条件：标签绑定固定五模型面板。换型号、加模型或换定价，都要重算 D(s) 和成本头；作者也承认这个相对性。
- 缺的对比：47.8% 的 saving 不含反事实树收集费；原文未给每任务平均 rollout 成本，也没和同样把数据收集成本算进去的 router 比。
- 缺的对照：主结果用相对昂贵的 ALL-STRONG 做成本锚，不是对最便宜可行策略；OOD 没有稳定优势，六项中只五项不输。representation probe 的 0.55 也说明编码器不是解决全局瓶颈的钥匙。

## 7. 一句话总结

一句话：先找出换模型会改变结局的少数步骤，把训练和较真的成本集中在那里，其余步骤大胆省钱。

生活类比：十道门只在一道门后有两个岔口，守门人不用每道门都盘问，只在该分岔处认真选路。

核心公式：

$$
\boxed{D(s)=\max_{m\in A(s)}Q_{\mathrm{perf}}(s,m)-\min_{m\in A(s)}Q_{\mathrm{perf}}(s,m)\ \ge\ \tfrac12}
$$

一句话读：同一状态上各候选模型最好可得回报的落差达到半分，才是 pivotal。

## 8. 可复用点

方法卡：[[../../../30 方法卡片/反事实关键状态筛选]]、[[../../../30 方法卡片/状态相关成本惩罚]]。

生活类比：像做预算，先找真正影响结果的开支项，再决定省哪里。

- 在自己的 agent 项目里，不要按步数配额或看起来难来选监督。先为同一 state 扩至少两个模型分支，再用 $D(s)\ge1/2$ 过滤，训练轻量 state encoder 比较模型。
- 数据收集先做 150-iteration probe；$p_i=0$ 的任务直接不要，剩余按 $n_i\propto1/\sqrt{p_i+\alpha/p_i}$ 分预算。探索时把方差信号 max-back 到父边；最终标签仍用完整树的 $D(s)$，不要用 online $U_{\mathrm{sub}}$ 代替。
- 训练排名模型时保留一个 pointwise performance anchor；否则排序学对了，性能 gap 也没有绝对单位。成本头单独设 target network，不要拿真实 token 数临时改 target。
- 推理时先用 λ = 0 测性能，要省钱再开 λ；用 $r/(r+d(s))$ 只在预测前两名靠近时把成本惩罚放满。λ 要与 reward 尺度一起调，不能直接拿别的论文的数值。
- 不收敛时先查：history 是否被 2048 token 左截断掉、cost target 是否把 price 尺度压偏、以及 performance scores 是否挤在一起。作者的 linear probe 只有 0.55，encoder 容量或可分性可能才是瓶颈。

## 9. 我的疑问

生活类比：这些疑问像看地图时找不到比例尺，关键路线画了，花费和边界还要自己问。

- Table 7 只列了五个 benchmark 的 interaction limit，τ-bench retail 没有这一行；它的步数上限是多少，原文未给。这会影响 OOD cost 是否同口径可比。
- 47.8% 只算在线 agent calls 的 API cost；为收集 2,155,832 条 phase-two transitions 花了多少模型调用费，原文未给。收集成本占一次部署的比例到底多大？
- 路由输入只留最后 2048 tokens。SWE-bench 可跑 50 calls，历史被左截断时早期诊断会丢多少，原文没有消融。
- Router-R1 是 offline-tree adaptation，作者自己说不是 faithful reproduction；在这个弱对照上得到的超过 prior router 还要打多少折？
- OOD Avg. 0.618 比 ALL-STRONG 0.623 低 0.005，落在三 seed 的波动里；更保守的写法是否应该只说打平？
