---
title: Reinforced Fast Weights via Next-Sequence Prediction
authors:
  - Hee Seung Hwang
  - Xindi Wu
  - Sanghyuk Chun
  - Olga Russakovsky
  - Zhiwei Deng
year: 2026
venue: NeurIPS 2026
url: https://arxiv.org/abs/2602.16704
status: 已读
rating: null
topics:
  - Test-Time Training
limitations:
  - 固定 k=5、c=8，未按模型调参
  - 奖励用隐状态余弦，未校准到 token 正确
  - NTP 项未消融，无法分离 NSP 贡献
  - TTT 需逐 prompt 更新，参数范围未说明
tags:
  - 论文
created: 2026-12-09
updated: 2026-12-09
---

> 一句话：给一类边读边记的模型换训练目标：不再只猜下一个词，而是把接下来几个词一起猜对。

## 0. 读之前你需要知道

**术语卡**

- **快权重（fast weights）**：模型读输入时现场改写的一小块参数或记忆矩阵，每读一个 token 或一小块就更新一次。生活类比：不是把整本书搬回家，而是在便利贴上边看边记，便利贴就那么大。
- **DeltaNet**：用 delta 规则更新固定大小记忆的线性注意力模型；参数冻结，记忆状态随 token 递推。生活类比：一本可以反复擦写的账本，每来一笔就修正旧账。
- **LaCT**：把测试时训练做成大块更新的快权重模型，LaCT-760M 是本文两个骨干之一。生活类比：每读完一章才整理一次笔记，而不是每读一句就整理。
- **下一 token 预测（next-token prediction, NTP）**：给定前文，最大化真实下一个词的概率。生活类比：照着剧本提词，永远只练下一个字。
- **下一序列预测（next-sequence prediction, NSP）**：在选定位置让模型自己写 $k$ 个词，再对整段打分。生活类比：合上剧本，自己演五句，再看演得对不对。
- **rollout**：模型从某个前缀开始，按自己的概率分布一个词一个词生成的一段续写。生活类比：让学生独立写完一小段，而不是填空。
- **熵（entropy）**：下一个词的概率分布有多分散；熵高表示模型拿不准。生活类比：四个选项都像对的，比只有一个明显答案更让人犹豫。
- **GRPO**：Group Relative Policy Optimization，把同一组 rollout 的奖励标准化成优势，再按优势调概率。生活类比：同一场考试按排名给分，高于平均的加分，低于平均的减分。
- **测试时训练（test-time training, TTT）**：推理时用当前输入对模型做几步梯度更新，再回答。生活类比：开卷考试允许先在草稿纸上演算，再写答案。
- **隐状态（hidden state）**：模型在吐出词之前内部的向量表示。生活类比：话到嘴边之前的那个意思。

**它站在谁肩上**

- DeltaNet（Yang et al., 2024）：用 delta 规则更新线性注意力的状态，训练可并行，推理只要固定大小记忆。不够：它只用 NTP 训练，记忆在长文里会漂。
- LaCT / Test-Time Training Done Right（Zhang et al., 2025）：把测试时训练的更新单位放大到大块，并放出 760M 语言模型。不够：训练目标还是逐 token 的 NTP。
- 多 token 预测（Gloeckle et al., 2024）：在最后一层接 $k$ 个独立预测头，一次预测 $k$ 个 token。不够：各头独立算交叉熵，既看不到 token 之间的依赖，也固定了预测跨度。

## 1. 动机

想象你在读一份一百页的案卷，手边只有一张巴掌大的便利贴。每读一句，你都要把旧笔记擦掉一点，腾地方写新的。读到第六十页时，前面的人名、时间、金额已经挤成一团。

现在考你一道需要跨三处证据的题。你答不出来，不是因为没读过，而是因为你的笔记在边读边擦的过程中把关键信息弄丢了。

**以前怎么做**：快权重模型就是这张便利贴。它把历史压进一个固定大小的矩阵 $W$，每来一个 token 就用梯度更新一次，回答时用 query 去查这份记忆。训练它用的还是标准 Transformer 的 NTP：每个位置都拿真实的下一个词算交叉熵。

**为什么不行**：NTP 的训练方式是老师把正确答案按在桌上，模型只需猜下一个词。模型从没见过自己写错之后会发生什么。一旦推理时它写错一个词，这个错词会被写进快权重，后面的记忆越走越偏。

论文原话是 “NTP is a suboptimal objective for fast weight models.” 它在说：NTP 对快权重模型不是最优目标。因为 NTP 只在单个位置上给监督，不检查记忆状态在模型自己走了几步之后还准不准。

另一个问题是 NTP 对每个位置一视同仁：长文里大量 token 闭着眼都能猜对，均匀求和把算力平摊了，梯度没有集中在难的地方。

**为什么现在能做**：三个条件凑齐了：公开的快权重 checkpoint 可直接微调，GRPO 这类 critic-free RL 已成熟，RULER/LongBench 能测出记忆有没有用。原文没有单独论证时机，这一段是我的归纳。

## 2. 贡献

- **把 NTP 的不足说清楚，并提出 NSP 目标**。证据：Eq. (3) 把监督从单个 token 扩展到选定位置上的 $k$ 个 token；摘要把 NSP 定义为 “a sequence-level extension of NTP”。
- **给出可执行的 ReFINE 框架**。证据：Fig. 2 的四步流水线（熵选位置、生成 rollout、算奖励、GRPO 更新）；Tables 5–6 分别拆奖励函数和选位置策略。
- **在三个训练阶段都涨点**。证据：LaCT-760M 在 RULER 两项 QA 的平均分上，相对 SFT 涨 8.5%（mid-training）、15.3%（post-training）、9.5%（TTT）；DeltaNet-1.3B 涨 20.3%、11.0%、15.0%。
- **LongBench 12 任务平均分大幅上涨**。证据：LaCT 从 SFT 的 13.5 到 16.9（+25%），DeltaNet 从 15.7 到 17.0（+8%）。
- **快权重漂移变小**。证据：Fig. 4 里 DeltaNet 的记忆矩阵漂移在 QMSum 和 SAMSum 上都低于 SFT；Fig. 1c 里输出表示的漂移也低于 SFT。

先把数字口径说清楚：8.5%、15.3%、9.5% 都是**相对 SFT 的百分比**，不是涨了 8.5 个百分点。按 Table 3 算，LaCT 的 SQuADQA 平均分从 13.2 到 14.7，只涨 1.5 分；两项 QA 平均从 14.7 到 15.95，绝对涨 1.25 分，相对才是 8.5%。

## 3. 创新点

- **新在监督单位**。对比对象：NTP 监督一个 token，MTP 用 $k$ 个独立头各管一个 token。ReFINE 让模型自己生成 $k$ 个 token，再对整段给一个奖励。有用是因为：整段奖励能看到 token 依赖，也能容忍换一种说法但意思对。
- **新在练哪里**。对比对象：SFT 对全序列均匀算 loss；SFT* 只把高熵位置的 CE 加权。ReFINE 把序列切成 $c$ 段，每段按熵采样一个位置做 rollout。有用是因为：算力集中在真正拿不准的地方，位置又分散在全文中。
- **新在奖励怎么来**。对比对象：精确匹配只认字面，交叉熵对同义改写罚得太重。ReFINE 用预测与真实 token 的隐状态余弦相似度当奖励，不需要外部奖励模型。有用是因为：它自监督，且给意思接近的续写一个平滑正分。
- **新在一个框架贯穿三个阶段**。对比对象：多数 TTT 方法只处理推理阶段，mid-training 和 post-training 各有一套做法。ReFINE 只换数据、奖励和 $\lambda_{\mathrm{RL}}$，流水线不变。有用是因为：同一套代码可以在三个环节复用。

## 4. 方法

### 4.1 整体流程

```mermaid
flowchart LR
  A[长序列 S] --> B[前向策略模型<br/>算每个位置的 NTP 熵]
  B --> C[平滑熵<br/>切成 c 段]
  C --> D[每段按熵采样一个位置]
  D --> E[截断前缀<br/>生成 k-token rollout]
  E --> F[取预测/真实续写的<br/>最后一层隐状态]
  F --> G[余弦相似度或<br/>精确匹配奖励]
  G --> H[同序列奖励标准化<br/>算 advantage]
  H --> I[GRPO 更新 θ<br/>加 NTP 项防遗忘]
```

一句话解释：先在长文里挑出 $c$ 个模型最没把握的位置，让它从每个位置各写 $k$ 个词，再用写出来的内部表示像不像真实续写打分，最后按分数调模型。

### 4.2 模块拆解

**（1）快权重为什么需要新目标**

标准 Transformer 把历史 token 的 key/value 全存进 KV cache，上下文越长，显存越大。快权重模型换一种做法：维护一个固定大小的矩阵 $W_t$，每读一个 token 就更新一次。论文给的通用更新式是

$$
W_{t+1} \leftarrow W_t - \eta \nabla_{W_t} \ell\left(W_t k_t, v_t\right)
$$

先说这个式子在算什么：把当前 token 的 key $k_t$ 和 value $v_t$ 当成一条训练样本，对记忆矩阵 $W_t$ 做一步梯度下降，让用 $k_t$ 查 $W$ 得到的值更接近 $v_t$。

- $W_t$：第 $t$ 步的快权重矩阵，大小固定，不随上下文长度增长。
- $k_t, v_t$：当前 token 的 key 和 value 向量。
- $\eta$：快权重的学习率，控制这一步改写多少。
- $\ell$：关联损失，衡量 $W_t k_t$ 与 $v_t$ 的差距。

读出时用 query 去乘记忆：

$$
o_t = W_t q_t
$$

- $q_t$：当前 token 的 query 向量。
- $o_t$：从记忆里取回的输出。

DeltaNet 和 LaCT 的区别就在这里：DeltaNet 的参数冻结，更新的是一个可并行扫描的记忆状态；LaCT 则把快权重本身当成可更新的参数，按大块做测试时训练。ReFINE 不挑这两种机制，两种都试。

**（2）NTP 的两个毛病**

NTP 的损失是

$$
\mathcal{L}_{\mathrm{NTP}} = \sum_{t} -\log p\left(x_{t+1} \mid x_{\leq t}\right)
$$

先说这个式子在算什么：对序列里每个位置，算模型给真实下一个 token 的概率，取负对数，再全部加起来。

- $x_{\leq t}$：从开头到第 $t$ 个 token 的前缀。
- $x_{t+1}$：真实的下一个 token。
- $p(\cdot)$：模型输出的条件概率。

这个式子里，每个加项只关心下一个词。它不关心模型在整段续写里是否前后一致，也不关心哪些位置更值得练。更关键的是，训练时前缀 $x_{\leq t}$ 全是真实 token；模型没有机会在自己写错的前缀上练习恢复。

**（3）NSP：把监督从一个词改成一段话**

NSP 的定义是

$$
\mathcal{L}_{\mathrm{NSP}} = \sum_{t \in \mathcal{T}^{*}} \mathcal{L}_{\mathrm{seq}}\left(\hat{x}_{t+1:t+k}, x_{t+1:t+k}\right), \quad k>1
$$

先说这个式子在算什么：只在选定的位置集合 $\mathcal{T}^{*}$ 上，比较模型生成的 $k$ 个 token 与真实 $k$ 个 token 的差异。

- $\mathcal{T}^{*}$：选出来的位置集合，最多 $c$ 个，后面讲怎么选。
- $\hat{x}_{t+1:t+k}$：模型从位置 $t$ 开始自己生成的 $k$ 个 token。
- $x_{t+1:t+k}$：真实的 $k$ 个 token。
- $\mathcal{L}_{\mathrm{seq}}$：整段续写的差异度量，不要求逐字相同。
- $k$：rollout 长度，本文默认 5。

最直接的做法是让 $\mathcal{L}_{\mathrm{seq}}$ 等于 $k$ 个位置的交叉熵。但这样有两个问题。第一，对每个位置都生成 $k$ 个词，长文里算不起。第二，交叉熵只认唯一参考，`automobiles move quickly` 和 `cars are fast` 意思一样，却会被罚得很重。

所以他们把 NSP 写成期望奖励最大化的形式：

$$
\mathcal{L}_{\mathrm{seq}} = -\mathbb{E}_{\hat{x}_{t+1:t+k}\sim\pi_{\theta}(\cdot\mid x_{\leq t})}\left[R\left(\hat{x}_{t+1:t+k}, x_{t+1:t+k}\right)\right]
$$

先说这个式子在算什么：让模型自己采样一段续写，按奖励 $R$ 打分，再让平均奖励尽量高。负号是因为优化器习惯最小化损失。

- $\pi_{\theta}$：参数为 $\theta$ 的策略模型，也就是被训练的语言模型。
- $\hat{x}_{t+1:t+k}\sim\pi_{\theta}(\cdot\mid x_{\leq t})$：从模型自己的分布里采样 $k$ 个 token，不是拿真实 token 喂进去。
- $R$：这一段续写的奖励，越大越好。

这一步是整篇论文的转折点：NSP 本来是一个多 token 的监督目标，因为直接算交叉熵太贵、太死，被改写成了采样 + 打分的 RL 问题。生活类比：与其让老师逐字对照标准答案，不如让学生自己写一段，老师按意思对不对给分。

**（4）熵选位置：把力气花在拿不准的地方**

对每个位置 $t$，先算 NTP 熵

$$
H_t = \mathcal{H}\left(\pi_{\theta}\left(\cdot \mid x_{\leq t-1}\right)\right)
$$

- $H_t$：模型在位置 $t$ 对下一个词的不确定程度。
- $\mathcal{H}$：熵函数，分布越分散，熵越大。

然后对熵序列做一维平均池化，核大小为 $w$，得到平滑后的 $\tilde{H}_t$。再把序列切成 $c$ 个等长 chunk $S_1,\dots,S_c$，在每个 chunk 内按熵的 softmax 采样一个位置：

$$
p_i(t) = \frac{e^{\tilde{H}_t}}{\sum_{t' \in \mathcal{T}_i} e^{\tilde{H}_{t'}}}, \quad \mathcal{T}_i = \{t' \mid x_{t'} \in S_i\}
$$

先说这个式子在算什么：在第 $i$ 个 chunk 里，每个位置被选中的概率与它的平滑熵成指数正比；熵越高，越可能被选中，但低熵位置也不是完全没机会。

- $p_i(t)$：chunk $i$ 里位置 $t$ 被选中的概率。
- $\tilde{H}_t$：平滑后的熵。
- $\mathcal{T}_i$：第 $i$ 个 chunk 里的所有位置。
- $c$：chunk 数，本文默认 8。

先分 chunk 再采样，是为了保证全文均匀覆盖：如果直接在全序列按熵采样，$c$ 个位置很可能全挤在同一段，其他地方没人管。生活类比：老师让每一排都派一个学生，但优先叫看起来最困惑的。

**（5）rollout 与奖励：不比对字，比对意思**

对每个被选中的位置 $t_i$，把原序列截断到 $t_i$，让模型生成 $k$ 个 token，得到 $\hat{x}_{t_i+1:t_i+k}$。然后取最后一层、输出层之前的隐状态：

$$
h_k^{\mathrm{pred}}(t_i) = \left(h^{\mathrm{pred}}(t_i+1), \dots, h^{\mathrm{pred}}(t_i+k)\right)
$$

$$
h_k^{\mathrm{gt}}(t_i) = \left(h^{\mathrm{gt}}(t_i+1), \dots, h^{\mathrm{gt}}(t_i+k)\right)
$$

- $h^{\mathrm{pred}}(t_i+j)$：模型生成的第 $j$ 个 token 的隐状态。
- $h^{\mathrm{gt}}(t_i+j)$：真实第 $j$ 个 token 的隐状态。
- $h_k^{\mathrm{pred}}, h_k^{\mathrm{gt}} \in \mathbb{R}^{k \times d}$：$k$ 个 $d$ 维向量拼成的矩阵。

奖励是逐位置余弦相似度的平均：

$$
R_k^{\varphi}(t_i) = \frac{1}{k}\sum_{j=1}^{k}\varphi\left(h^{\mathrm{pred}}(t_i+j), h^{\mathrm{gt}}(t_i+j)\right)
$$

先说这个式子在算什么：把生成的每个 token 的内部表示与真实 token 的内部表示比方向，$k$ 个位置取平均，得到这一段续写的分数。

- $\varphi$：相似度函数，本文用余弦相似度。
- $R_k^{\varphi}(t_i)$：位置 $t_i$ 处、长度 $k$ 的余弦奖励，取值大致在 $[-1,1]$。

为什么不直接比 token？因为同一个意思可以有很多说法。模型写 `cars are fast`，真实写 `automobiles move quickly`，字面完全不同，但隐状态可能很接近。余弦奖励给这种意思对的续写一个高分，给字面像但意思错的续写一个低分。生活类比：阅卷老师看的是论点对不对，不是有没有用标准答案里的原词。

对需要强记忆的场景（比如 TTT 里的检索），他们改用二值精确匹配奖励：

$$
R_k^{\mathrm{binary}}(t_i) = \frac{1}{k}\sum_{j=1}^{k}\mathbb{I}\left[x_{t_i+j} = \hat{x}_{t_i+j}\right]
$$

- $\mathbb{I}[\cdot]$：指示函数，条件成立为 1，否则为 0。
- $R_k^{\mathrm{binary}}$：$k$ 个位置里字面完全匹配的比例。

post-training 用混合奖励 $R_k^{\mathrm{hybrid}} = R_k^{\varphi} + R_k^{\mathrm{binary}}$，因为训练和测试分布接近，既要泛化也要记准。TTT 直接用 $R^{\mathrm{binary}}$，因为目标是把当前 prompt 记牢，字面匹配更直接。

原文没解释清楚：$h^{\mathrm{gt}}$ 是在什么前缀上算的？是在模型自己生成的 rollout 前缀后面接真实 token，还是在真实前缀后面接真实 token？两种算法会让奖励的含义不同。我倾向于是前者（否则奖励只反映真实续写内部的表示，与模型无关），但原文没有明说，复现时要看代码确认。

**（6）GRPO：按同序列内的相对好坏更新**

对一条序列 $S$，有 $c$ 个 rollout 和 $c$ 个奖励 $R_1,\dots,R_c$。先把它们标准化：

$$
A_i = \frac{R_i - \mathrm{mean}(R_{1:c})}{\mathrm{std}(R_{1:c})}
$$

- $A_i$：第 $i$ 个 rollout 的优势。
- $\mathrm{mean}, \mathrm{std}$：同一条序列内 $c$ 个奖励的均值和标准差。

然后按 GRPO 的目标更新策略，让高优势的 rollout 概率上升、低优势的下降。最终损失是两项相加：

$$
\mathcal{L} = \lambda_{\mathrm{RL}}\mathcal{L}_{\mathrm{NSP}} + \lambda_{\mathrm{SFT}}\mathcal{L}_{\mathrm{NTP}}
$$

- $\lambda_{\mathrm{RL}}$：RL 项权重，mid/post-training 为 0.2，TTT 为 0.4。
- $\lambda_{\mathrm{SFT}}$：NTP 项权重，三个阶段都是 1.0。

这个式子在说：ReFINE 不是把 NTP 扔掉，而是在 NTP 旁边加一个序列级的 RL 项。NTP 项负责别把原来的语言能力忘了，RL 项负责学会在关键位置把一段话写对。生活类比：平时作业（NTP）不能停，但每周加一次模拟考（NSP），按模拟考的表现调整复习重点。

一个值得注意的设计：GRPO 的分组不是同一个前缀采样多条 rollout，而是同一条序列里 $c$ 个不同前缀各采样一条。标准 GRPO 比的是同一道题的不同答案，这里比的是同一篇文章不同位置的表现；不同位置难度不同，标准化后的优势未必全是这段写得好不好。原文没有讨论这一点，我的判断是它会加大方差。

### 4.3 关键细节

- **默认超参**：$k=5$，$c=8$，每个位置 $n=1$ 条 rollout，学习率 $10^{-6}$，采样温度 1.0，最大 prompt 长度 16,384，PPO mini-batch 32（mid）/16（post）/4（TTT），actor 梯度裁剪 0.2，Adam $(\beta_1,\beta_2)=(0.9,0.999)$，weight decay 0.01。
- **没有 KL 惩罚，也没有熵奖励**：KL 系数和熵系数都设为 0。策略可以离旧策略很远，靠 NTP 项兜底。
- **熵平滑核 $w$ 原文未给**：正文只说用一维平均池化，Table E.1 没有列 $w$ 的值。
- **TTT 的更新步数和参数范围原文未给**：给了学习率、batch 和 $\lambda_{\mathrm{RL}}$，没说更新哪些参数、更新几步、每条 prompt 要多久。这是复现空白。
- **rollout 很贵**：ReFINE 每一步比 SFT 慢 11 倍（DeltaNet-1.3B）到 23 倍（LaCT-760M）。原因之一是每个截断前缀都要重新前向一遍；vLLM/veRL 还不支持快权重模型的 rollout 生成。
- **代码**：https://github.com/princetonvisualai/ReFINE

## 5. 实验结果

**实验设置**

- **数据集与切分**：mid-training 用 Long-Data-Collections 的 200M token 子集，1 个 epoch；这个语料是 LaCT 的预训练数据，共 68.8B token。评测用 RULER NIAH 的 4K/8K/16K 三档，每档 500 题；Booksum 验证集 9,600 条，测 NTP accuracy 和 CE loss。post-training 用 RULER 合成的 SQuADQA 和 HotpotQA，各 1,600 条训练、200 条测试。LongBench 取 12 个英文子任务，过滤到不超过 16K token，去掉 MuSiQue 和 GovReport，因为它们在 16K 以下不足 20 条。
- **骨干模型**：LaCT-760M 和 DeltaNet-1.3B，都是预训练好的快权重模型，没有先做指令微调；附录把 mid-training 扩到 DeltaNet-2.7B。LaCT 更新快权重参数，DeltaNet 冻结参数、只更新可并行扫描的记忆状态。
- **训练预算**：mid/post-training 用 8 张 L40，TTT 用 4 张 L40；mid-training 在 16K 上下文、200M token 上大约 24 小时，batch 128；post-training batch 64；TTT batch 8。post-training 和 TTT 的步数原文未给。mid-training 的 100 步是 Tab. G.4 里的设置，按 batch 128 × 16K 推算正好约 210M token，和 200M token、1 epoch 对得上。
- **基线**：主表对比 SFT（同样的 NTP 微调）；附录加三个对照：SFT*（把高熵位置的 $k$ 个 token 的 CE 乘以 2）、MTP（把最后一层复制成 $k=4$ 个头，每个头预测一个 token，推理时只留一个头）、compute-matched SFT（LaCT 2,500 步、DeltaNet 1,400 步，是 ReFINE 100 步的 25×/14×）。post-training 还对比 Nested SFT。
- **指标**：RULER 报 recall；LongBench 各子任务用官方指标（F1、ROUGE、accuracy、code similarity）；Booksum 报 NTP accuracy 和 CE loss；漂移用 Frobenius norm。分数越高越好，漂移越低越好。
- **推理设置**：采样温度 1.0，最大 prompt 16,384，$k=5$，$c=8$，$n=1$，KL 系数 0；TTT 用 $R^{\mathrm{binary}}$、$\lambda_{\mathrm{RL}}=0.4$。最终答案的 max new tokens、beam/top-p 等解码参数原文未给。

主表只留关键行，最强基线按每个设置实际最强的对照填。

| 设置 | 指标 | 本文 | 最强基线 | 提升 |
| --- | --- | --- | --- | --- |
| LaCT-760M，mid-training | RULER MK-NIAH Avg | 47.7 | SFT 46.6 | +1.1 pp |
| LaCT-760M，mid-training | RULER SQuADQA Avg | 14.7 | SFT 13.2 | +1.5 pp |
| LaCT-760M，mid-training | RULER HotpotQA Avg | 17.2 | SFT 16.2 | +1.0 pp |
| LaCT-760M，post-training | RULER SQuADQA Avg | 25.5 | Nested SFT 21.8 | +3.7 pp |
| LaCT-760M，TTT | RULER SQuADQA Avg | 27.0 | SFT TTT 24.5 | +2.5 pp |
| LaCT-760M，mid-training | LongBench 12-task Avg | 16.9 | SFT 13.5 | +3.4 pp |
| DeltaNet-1.3B，mid-training | RULER MK-NIAH Avg | 18.4 | SFT 16.9 | +1.5 pp |
| DeltaNet-1.3B，mid-training | LongBench 12-task Avg | 17.0 | SFT 15.7 | +1.3 pp |

**原文实验图**

![](assets/ReFINE/fig1_p3.png)

图 1：左边是快权重结构，中间是 NTP 与 ReFINE 的监督差别，右边是输出表示漂移（预测与真实轨迹最后一层表示的欧氏距离，误差条为 50 次生成的 ±1σ）。读图结论：ReFINE 把 DeltaNet 的漂移压到 0.37–0.44，但 Transformer 仍在 0.21 左右，差距未消失；是缓解，不是追平。

![](assets/ReFINE/fig2_p4.png)

图 2：ReFINE 的四步流水线。读图结论：奖励在隐状态空间算，不是比对 token；每个截断前缀都要单独前向，$c=8$ 就是 8 次前缀开销，这解释了 11×/23× 的慢速。

![](assets/ReFINE/fig3_p7.png)

图 3：Booksum 上的 NTP accuracy 随训练步数变化。读图结论：DeltaNet 的 ReFINE 在 50 步左右见顶，100 步时只比 SFT 高约 0.1 分；LaCT 的 ReFINE 涨到约 30.6，SFT 几乎平在 29.5。ReFINE 连 NTP 都训得更好，这个结论在 LaCT 上很清楚，在 DeltaNet 上幅度很小。误差条是 3 次试验的最小/最大值。

![](assets/ReFINE/fig4_p9.png)

图 4：DeltaNet-1.3B 的快权重漂移（预测与真实轨迹诱导出的记忆矩阵之间的 Frobenius 范数，误差条为 20 次生成的 ±1σ）。读图结论：三条曲线都随步数上升，ReFINE 在每一步都低于 SFT；QMSum 上差距随步数拉大，SAMSum 上比较稳定。它和 Fig. 1c 的输出表示距离不是同一个量。

![](assets/ReFINE/fig5_p9.png)

图 5：$k$ 和 $c$ 的消融。读图结论：DeltaNet 在 $k=5$ 最高，LaCT 在 $k=3$ 最高、$k=5$ 已回落；$c$ 从 2 到 8 两个模型都单调涨。正文说平均分涨到 $k=5$ 才降，这只对 DeltaNet 成立。主实验统一用 $k=5$，LaCT 的主结果没有落在它自己的最优 $k$ 上。

**原文实验表**

![](assets/ReFINE/tab2_p6.png)

表 2：RULER NIAH 四个子任务。读表结论：S-NIAH 已接近满分（95–100）；差距在 MK/MQ/MV。DeltaNet 的 MK-NIAH 在 16K 上只有 8.8，+8.8% 是低基数上的相对提升。

![](assets/ReFINE/tab3_p6.png)

表 3：多文档 QA，三种训练阶段叠起来看。读表结论：最好的一行总是 mid ReFINE + post Nested ReFINE + TTT ReFINE；但 TTT 在 Nested ReFINE 之上只再涨 1.5 分（SQuAD）和 3.2 分（Hotpot），小于 post-training 那一步。DeltaNet 的 SQuAD 到 12.3，仍很低。

![](assets/ReFINE/tab4_p7.png)

表 4：LongBench 12 个任务。读表结论：平均分涨得多，但任务之间很不均匀。LaCT 的 HP 从 11.7 到 19.6、2W 从 9.8 到 18.0，涨幅很大；TTT 之后 QM 从 14.3 掉到 13.9、TQ 从 12.9 掉到 11.8。只看 Avg 会把这些回落盖掉。

![](assets/ReFINE/tab5_p9.png)

表 5：奖励函数消融。读表结论：$R^{\varphi}$ 在 LaCT 上比 $R^{\mathrm{binary}}$ 高 0.3 分，在 DeltaNet 上高 0.5 分；$R^{\mathrm{NED}}$ 与 $R^{\varphi}$ 基本打平。表里没有误差条，0.3–0.5 分的差距是否稳定，未答。

![](assets/ReFINE/tab6_p9.png)

表 6：选位置策略消融。读表结论：`arg min H` 在两个模型上都比 `arg max H` 高，熵加权采样只比 `arg min H` 高 0.3/0.2 分。这削弱了**高熵位置最值得练**的简单解释：真正起作用的可能是每段都选一个、把位置铺开，而不是专挑最不确定的。

**消融告诉我们什么**

- $k$：DeltaNet 的最优值是 5，LaCT 是 3；$k=7$ 时两个模型都明显下降，作者归因于奖励随长度变长而变钝（Fig. G.3 里 $k$ 越大，奖励均值和方差都越小）。
- $c$：从 2 到 8 单调涨，说明每条序列多练几个位置比把每个位置练得更深更划算；代价是 rollout 数线性增加。
- 额外基线：SFT* 和 MTP 在个别子任务上能赢（比如 LaCT 的 S-NIAH，MTP 97.2 对 ReFINE 96.3），但平均分不如 ReFINE。按 Table G.1 算，LaCT 四个 NIAH 子任务的平均，MTP 50.35 对 ReFINE 50.48，只差 0.13 分。
- 算力对齐：Table G.4 里，LaCT 的 ReFINE 16.9 对 compute-matched SFT 14.7，优势很清楚；DeltaNet 是 17.0 对 16.8，只差 0.2 分，CM-SFT 在 MF、2W、MN、SS、TC 五个任务上更高。

**这些实验够不够支撑结论**

两个架构、三个阶段、多个基准的平均分都涨；消融拆了奖励和选位置；算了 compute-matched；扩到 2.7B；短上下文没有明显遗忘（ReFINE 45.0 对 SFT 45.0，DeltaNet 50.2 对 50.4）。

不够的部分：

- 主表没有误差条，也没有多 seed。Table 5/6 的差距只有 0.2–0.5 分，单次运行的噪声完全可能吃掉。
- DeltaNet 在算力对齐后只赢 0.2 分，且五个子任务更低；“consistently outperforms”在 DeltaNet 上站得不够稳。
- $k$、$c$、奖励函数的消融都直接在 LongBench 上做，主表也在 LongBench 上报，原文没有说明独立验证集；如果默认值是按这张表选的，就有调参泄漏的风险。
- 只测到 16K，只测英文；RULER QA 是合成数据；S-NIAH 已经饱和。
- 没有 $\lambda_{\mathrm{RL}}$ 的消融。ReFINE 的损失始终包含 $\lambda_{\mathrm{SFT}}=1.0$ 的 NTP 项，所以实验比较的是 NTP + RL 与 NTP，不是纯 NSP 与纯 NTP。涨点里有多少来自 RL 项、多少来自多出来的梯度，分不开。

## 6. 局限性

**作者自己承认的**：余弦奖励在 rollout 太长时会变钝，$k$ 继续加大的收益递减；最优 $k$ 依赖上下文，固定值不是最终解。未来需要让快权重在截断前缀之间高效传递，否则 rollout 太贵。

**我看出来的**：

- **隐形假设：隐状态余弦能代表 token 正确**。奖励只看最后一层表示的方向，不看词是否真的对。对需要逐字检索的任务，这个信号可能给出表示很像但答案错的高分；作者在 TTT 换成二值奖励，说明这个信号在逐字检索上不够用。这个切换是补丁，不是原目标自然推出来的。
- **隐形假设：不同前缀的奖励可以放在一起标准化**。GRPO 的组是同一序列的 $c$ 个位置，不是同一前缀的多条采样。不同位置的难度不同，标准化后的优势混入了这个位置本来就更难的因素。
- **边界条件：$k$ 和 $c$ 固定**。Fig. 5 已经显示 LaCT 在 $k=3$ 更好，主实验仍用 $k=5$；如果换模型、换上下文长度，默认值未必成立。
- **边界条件：上下文只到 16K**。论文的长上下文是 4K/8K/16K，不是 128K 或 1M；快权重在更长上下文里的漂移会不会更严重，没有测。
- **缺的对比：$\lambda_{\mathrm{RL}}=0$**。没有这个消融，就无法把序列级监督的贡献和多训了一个 RL 项的贡献分开。

## 7. 一句话总结

这篇论文在说：快权重模型的毛病不是记不住，而是没人教它在自己写错之后把记忆拉回来；ReFINE 的办法是在几个关键位置让它脱稿写一小段，按意思像不像打分，再把这套打分变成梯度。

生活类比：以前是照着剧本练提词，现在每周加一场脱稿模拟考，考完按整体演得像不像调整，而不是逐字对台词。

核心公式：

$$
\boxed{\mathcal{L}_{\mathrm{NSP}}=\sum_{t\in\mathcal{T}^{*}}\mathcal{L}_{\mathrm{seq}}\left(\hat{x}_{t+1:t+k},x_{t+1:t+k}\right)}
$$

## 8. 可复用点

- **如果我要在自己的项目里用**：先找模型里会被自己预测污染的状态（快权重、循环记忆、压缩摘要），在训练时加一条从该状态脱稿写 $k$ 步的辅助损失；不要一上来就替换主损失，先用 $\lambda_{\mathrm{RL}}=0.2$ 加在旁边。
- **如果显存/算力不够**：先把 $c$ 降到 2–4，$k$ 取 3–5；$c$ 的收益比 $k$ 更单调，$k=7$ 时两个模型都下降。
- **如果训练不收敛**：先看同一序列内 $c$ 个奖励的方差。方差接近 0，优势全为 0，RL 项等于没开；这时要么增大 $c$，要么换更锐利的奖励（二值），要么检查 rollout 长度是不是太长。
- **工程上最该先做的**：缓存/复用截断前缀的快权重状态。现在每个前缀都要重算，$c=8$ 就是 8 倍前缀开销；不解决这个，ReFINE 的训练成本很难降下来。
- **评测时**：至少同时报 same-step SFT 和 compute-matched SFT。只看 same-step，容易把多花 10–20 倍算力误读成目标更好。

## 9. 我的疑问

- 为什么 `arg min H` 会比 `arg max H` 好？如果低熵位置才是事实性 token 密集区，高熵 = 值得练的动机就要重写。
- $h^{\mathrm{gt}}$ 到底在哪个前缀上算？是模型自己的 rollout 前缀，还是真实前缀？这决定奖励衡量的是纠错能力还是表示相似度。
- 同一序列 $c$ 个不同前缀的奖励标准化，和标准 GRPO 的同题多采样相比，方差和偏差各有多大？有没有做过 $n>1$ 的对照？
- 如果把 $\lambda_{\mathrm{RL}}$ 设为 0，只保留同样步数和数据，分数会掉多少？没有这个对照，NSP 本身有效与多了一个 RL 项仍混在一起。
