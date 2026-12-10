---
title: "TEMPO: Scaling Test-time Training for Large Reasoning Models"
authors:
  - Qingyang Zhang
  - Xinke Kong
  - Haitao Wu
  - Qinghua Hu
  - Minghao Wu
  - Baosong Yang
  - Yu Cheng
  - Yun Luo
  - Ganqu Cui
  - Changqing Zhang
year: 2026
venue: arXiv preprint
url: https://arxiv.org/abs/2604.19295
status: 已读
rating: null
topics:
  - Test-Time Training
limitations:
  - 假设 critic 在 DL 上学到的正确性判断可迁移到 Du
  - 用 critic 打分当奖励，M 步优化的是 critic 盲区
  - EM 下界要求精确后验，critic 近似使单调性不成立
  - 标注依赖未消失，只是从测试题挪到校准集
tags:
  - 论文
created: 2026-12-10
updated: 2026-12-10
---

> 一句话：让模型在考试时继续学，但每隔一阵回有答案的习题上，把判卷的直觉重新校准。

## 0. 读之前你需要知道

**术语卡**

- **大推理模型（Large Reasoning Model，LRM）**：先写很长一段推理再给答案的模型，DeepSeek-R1、o1 这一类。生活类比：考试时把草稿纸写满、最后才写答案的学生。本文三个骨干都是这个路数。
- **测试时训练（Test-Time Training，TTT）**：推理阶段真的改模型参数，不只是多采几条回答。生活类比：边考试边改自己的解题习惯。只多采样、不改参数的那一半叫测试时扩展（Test-Time Scaling，TTS），本文要和它分开。
- **可验证奖励的强化学习（Reinforcement Learning with Verifiable Rewards，RLVR）**：答案能用规则自动判对错，对了给 1、错了给 0，拿这个信号做强化学习。生活类比：自动阅卷机。它要标注答案，这正是 TTT 想省掉的东西。
- **近端策略优化（Proximal Policy Optimization，PPO）**：一种策略梯度算法，每一步只允许策略改动一点点，防止更新过猛把模型带崩。生活类比：下山时每次只挪一小步，宁愿多走几步也不冲下悬崖。
- **组相对策略优化（Group Relative Policy Optimization，GRPO）**：同一道题采一组回答，用组内平均分当基准算优势，省掉价值网络。生活类比：班里排名，不看绝对分，只看比平均高多少。
- **自奖励（self-rewarding）**：奖励不是人标的，是模型自己生成的信号，比如多数投票、熵（entropy，输出分布的混乱程度）、置信度。生活类比：自己给自己批卷。
- **伪标签（pseudo-label）**：没有真答案时，用投票之类的办法猜出来的答案。生活类比：同学对答案对出来的那个数，不一定对。
- **策略（policy）与演员（actor）**：策略是给定题目、模型给每条回答分配的概率。本文把被训练的那个模型叫 actor。生活类比：演员，负责演。
- **评论家（critic）/ 价值模型（value model）**：另一个模型，读题目和已经写出的前缀，输出一个标量，表示这条回答最后答对的概率有多大。生活类比：评委看选手演到一半，预测他最后能不能拿奖。
- **期望最大化（Expectation-Maximization，EM）**：两步循环。E 步先猜看不见的隐变量，这里指这条回答对不对；M 步按这个猜测更新参数。生活类比：先猜谁是小偷，再按这个猜测重排证据，猜得更准后再排一次。
- **证据下界（Evidence Lower Bound，ELBO）**：直接最大化 $\log P(\mathrm{Correct}\mid x)$ 算不动，就找一个永远比它小的量去最大化。生活类比：用一根比人矮的竹竿量身高，杆子贴得越紧，读数越接近真身高。
- **KL 散度（Kullback-Leibler divergence）**：衡量两个概率分布差多远，相同为 0，越大越不像。生活类比：两个人说话的口音差别。
- **辅助分布 $q(y\mid x)$**：自己引进来的一个分布，理想情况下等于在答对的前提下各条回答出现的概率。生活类比：一份哪些解法更可能对的名单，E 步就是在修这份名单。
- **avg@16 / pass@8**：avg@16 是每题采 16 条、逐条判对错再平均；pass@8 是每题采 8 条、至少一条对就算过。生活类比：16 次模拟考的平均分，和 8 次里最好那次有没有过线。
- **多样性坍塌（diversity collapse）**：平均分在涨，pass@k 在掉，模型只会一种解法。生活类比：全班都背同一个模板，平均分上去了，换一道变式就全军覆没。

**它站在谁肩上**

- TTRL（Zuo et al., 2025）：对同一道题采多条回答，票数最多的答案当伪标签，再在无标注测试题上做 RL。它第一次证明 TTT 在 LRM 上能涨分。不够的地方：奖励是二值的、自己生成的，训久了会漂。
- EMPO（Zhang et al., 2025）：用熵这类内在信号当奖励，完全不要标签。不够的地方：熵奖励的是敢不敢说，不是说得对不对，同样会自我强化。
- RLVR + PPO（Lambert et al., 2024；Yu et al., 2025 的 DAPO 配方）：用有标注的题和规则奖励把推理能力训出来。不够的地方：每道题都要标，测试时的新题没有标。
- 视觉里的测试时适应（Tent，Wang et al., 2021；COME，Zhang et al., 2025）：在测试样本上用熵最小化更新参数。不够的地方：只让模型更自信，不保证更正确。
- Theta-Evolve（Wang et al., 2025）：在开放问题上做测试时学习，同样用自生成信号。不够的地方：还是缺一个外部校准的环节。

## 1. 动机

一个学生有一本很厚的习题集，最后一页没有答案。他每做完一套，就自己给自己判分：同一道题做五遍，哪个答案出现最多，就当成标准答案，然后照着这份标准答案改错题本。前几周分数涨得很快。到第二个月，他发现自己每道题都只写同一种解法，分数也不动了。用来判分的那个感觉，已经被他自己的写法带偏了。

这篇论文给这个学生加了一个动作：每隔一段时间，回到一本有答案的小册子上，重新校准自己的判分感觉，再回去做无答案的题。

**以前怎么做**：两条路。一条是 RLVR，每道训练题都配好答案，答对给 1、答错给 0，用 PPO 或 GRPO 更新。这条路成绩最好，但每道新题都要有人标。另一条是自奖励 TTT，TTRL 用多数投票当伪标签，EMPO 用熵当奖励，两条都不需要测试时的标签。

**为什么不行**：自奖励的信号是模型自己产出的，模型一变强，信号就跟着偏。原文的说法是 "the self-generated reward signal increasingly drifts as the policy model evolves"，意思是模型越训越自信，它给自己打的分越来越脱离真实对错。症状有两个：分数到顶不动，以及 pass@k 掉。第二个更隐蔽，平均分还在涨，但模型只会一种解法，多采几条也采不出新答案。

**为什么现在能做**：三件事凑齐了。第一，LRM 已经能写出长推理链，TTT 有东西可改。第二，TTRL/EMPO 已经证明在无标签测试题上跑 RL 能涨分，说明这个循环成立，缺的只是校准。第三，有标签的 RL 数据是现成的，DAPO-Math-17K 和 Dolci-RL-Zero-General 拿来就能用，抽一小份当校准集不需要重新标注。原文还提到 Cursor 把实时 RL 用在 Composer 上，说明工业界已经在为推理时继续学买单。我的判断是第三点最关键，校准集不用大，只要和测试分布接近。

## 2. 贡献

- **把 TTT 跑成能持续涨分的循环**。证据：OLMO3-7B 在 AIME 2024 上 avg@16 从 33.0 到 51.1，Qwen3-14B 从 42.3 到 65.8，Qwen3-8B 从 26.3 到 42.7（Table 1）。
- **指出以前的方法缺的是 E 步**。证据：把 critic 冻住、只做 M 步，曲线在约 100 步后变平；恢复校准后继续涨（Figure 6）。TTRL 的辅助分布被写成二值多数指示乘以当前策略（Eq 13）。
- **数学之外的推理任务也能用**。证据：OLMO3-7B 在 BBH 上 +21.4、AGI Eval 上 +24.5、ZebraLogic 上 +12.9、GPQA-Diamond 的 Avg@8 上 +10.5（Table 2，都是相对 Zero-RL 的绝对提升）。
- **多样性没有塌**。证据：Beyond AIME 上 TTRL 的 pass@16 从约 0.42 掉到约 0.22，TEMPO 维持在 0.40 到 0.47（Figure 3）；Qwen3-14B 在 AIME 2024 上 pass@8 是 73.3，TTRL 是 56.7。

打个比方：把这篇论文当成一份诊断书加一套训练方案更合适。诊断书说以前卡住是因为判卷的那把尺子没校准，训练方案说每练一阵就回去校一次尺子。

## 3. 创新点

- **把测试时该不该信自己写成隐变量问题**。对比对象：TTRL 和 EMPO 直接把启发式分数当奖励。新在：把这条回答对不对当隐变量，用 EM 分解目标，给出缺了哪一步的诊断。有用是因为诊断直接指向补丁，在有标签数据上重新校准 critic。原文的原话是 "existing self-rewarding methods are degenerate variants that execute only the M-step"，意思是以前的方法只做了 M 步。
- **E 步用有标签数据反复重训 critic**。对比对象：一次性训好就冻住的奖励模型。新在：critic 跟着 policy 一起演化。有用是因为 Figure 6 显示冻住的 critic 约 100 步后就跟不上，评分开始噪声化。
- **奖励生成与策略优化解耦**。对比对象：self-rewarding 里同一个模型既生成又判分。新在：判分的是另一个模型，而且定期回到外部监督。有用是因为它打断了越自信越判自己好的正反馈。
- **连续打分代替二值投票**。对比对象：TTRL 的 0/1 多数一致、EMPO 的熵。新在：$V_\phi$ 给每条回答一个连续质量分，还用 token 级 value 当 baseline。有用是因为不必奖励最常见的解法，缓解多样性坍塌。

打个比方：以前的判卷是学生自己估分，这篇请了一个每学期回培训班复训一次的阅卷老师。

## 4. 方法

TEMPO 的全名是 Test-time Expectation-Maximization Policy Optimization，直译是测试时期望最大化策略优化。名字里的两个词对应两步：E 步估后验，M 步更新策略。

### 4.1 整体流程

```mermaid
flowchart LR
  DL[有标签数据 DL] --> INIT[RLVR 初始化 actor 和 critic]
  INIT --> E[E 步：用 DL 重训 critic]
  E --> M[M 步：在 Du 上采回答并更新 policy]
  DU[无标签测试题 Du] --> M
  M -->|下一轮| E
  M --> OUT[更新后的 policy]
```

一句话解释：上面这条环是 E 步，下面这条环是 M 步；两条数据流都指向同一个 actor，但只有 E 步会碰有标签数据。

![](assets/TEMPO/fig2_p5.png)

图 2：数据流。无标签题 $x^u$ 进 Policy Model 生成 $y^u$，交给 Critic Model 打分，分数回到 Policy Refinement；有标签题 $x^l$ 生成 $y^l$，连同真实奖励 $r$ 一起进 Critic Calibration 更新 critic。这张图要说的是：critic 的分数不是凭空来的，它每转一圈都要用 $D_L$ 上的真奖励重新接地一次。

### 4.2 模块拆解

**模块一：把答对写成边缘概率，再找一个下界**

为什么需要：测试题没有标签，直接最大化答对的概率没有可算的式子。得先把答对拆成先采一条回答、再判这条回答对不对。

怎么做：对每道题 $x$，把所有可能的回答 $y$ 按策略概率加权，得到答对的边缘概率。这个式子还是算不动，因为要对所有回答求和。引入一个辅助分布 $q(y\mid x)$，用 Jensen 不等式（先平均再取 log，不大于先取 log 再平均）把它变成下界。

公式：

$$
J(\theta)=\mathbb{E}_{x}\left[\log P(\mathrm{Correct}\mid x;\theta)\right]
$$

$$
P(\mathrm{Correct}\mid x;\theta)=\sum_{y}P(\mathrm{Correct}\mid x,y)\,\pi_{\theta}(y\mid x)
$$

先说这两个式子在算什么：第一个是总目标，让模型在测试题上答对的概率尽量高；第二个把答对的概率拆成每条回答的概率乘这条回答正确的概率再求和。

- $x$：一道题，来自无标签测试集 $D_u$。
- $y$：一条完整回答，长度记为 $T$。
- $\pi_\theta(y\mid x)$：当前策略给这条回答的概率，$\theta$ 是模型参数。
- $P(\mathrm{Correct}\mid x,y)$：这条回答正确的概率。有标签时它是 0 或 1，没标签时正是我们要估的量。

然后引 $q$：

$$
J(\theta)=\sum_{x\in D_u}\log\sum_{y}q(y\mid x)\frac{P(\mathrm{Correct}\mid y,x)\,\pi_{\theta}(y\mid x)}{q(y\mid x)}
$$

$$
J(\theta)=\sum_{x\in D_u}\left[\sum_{y}q(y\mid x)\log\frac{P(\mathrm{Correct}\mid y,x)\,\pi_{\theta}(y\mid x)}{q(y\mid x)}+\mathrm{KL}\left(q(y\mid x)\,\|\,P(y\mid x,\mathrm{Correct})\right)\right]
$$

先说这两个式子在算什么：第一个只是把 $q/q$ 乘进去，值不变；第二个用 Jensen 把 log 里的求和翻到外面，得到可算的下界加一个非负的 KL。

- $q(y\mid x)$：辅助分布，对所有 $y$ 求和为 1。
- $\mathrm{KL}(\cdot\|\cdot)$：两个分布的差距，永远大于等于 0，只有两个分布完全相同时为 0。
- 第一项记作 $\mathcal{L}(q,\theta)$，就是下界；第二项是下界和真目标之间的缝。

一句话读出这个分解：最大化下界等于做两件事，一是提高看起来对的回答的似然，二是把 $q$ 往真实后验 $P(y\mid x,\mathrm{Correct})$ 推。$q$ 越准，缝越小，下界越紧。原文在式 (2) 和式 (3) 里把 $P(\mathrm{Correct}\mid x,y)$ 和 $P(\mathrm{Correct}\mid y,x)$ 混着写，指的是同一个量。

**模块二：E 步，用 critic 估后验**

为什么需要：$q$ 的最优解是后验，后验里有一项 $P(\mathrm{Correct}\mid y,x)$，测试时不知道。得找一个能在有标签数据上学会它的东西。

怎么做：在 $D_L$ 上训一个 critic $V_\phi(x,y_t)$，输入题目和到第 $t$ 个 token（词元，模型处理文本的最小单位）的前缀，输出一个标量，用 0/1 正确性 $I$ 做平方误差回归。训好后，用最后一位的 $V_\phi(x,y_T)$ 当这条回答正确的概率，乘上策略概率，就得到 $q$。

公式：

$$
q^{*}(y\mid x)=P(y\mid x,\mathrm{Correct})=\frac{P(\mathrm{Correct}\mid y,x)\,\pi_{\theta_0}(y\mid x)}{P(\mathrm{Correct}\mid x)}
$$

$$
\mathcal{L}_{\mathrm{critic}}(\phi)=\mathbb{E}_{(x,y,I)\sim D_L}\left\|V_{\phi}(x,y_t)-I\right\|_2^2
$$

$$
q(y\mid x)\propto V_{\phi}(x,y_T)\,\pi_{\theta_0}(y\mid x)
$$

先说这三个式子在算什么：第一个是贝叶斯公式，把后验写成似然乘先验除以归一化项；第二个是 critic 的训练目标，让它的逐 token 预测逼近最终对错；第三个是把后验里未知的似然换成 critic 的最后一位打分。

- $\theta_0$：E 步时冻住的策略参数。
- $V_\phi(x,y_t)$：critic 在第 $t$ 个 token 处的打分，$\phi$ 是 critic 参数。
- $y_T$：回答的最后一个 token，用它的打分代表整条回答。
- $I\in\{0,1\}$：这条回答最终对不对。
- $D_L$：有标签数据集。
- $\propto$：正比于，省掉了归一化常数。

这一步的效果是给策略采出来的每条回答乘一个质量权重。打高分的回答在 M 步权重大，打低分的权重小。原文的说法是 "the critic is periodically updated using verifiable rewards from a labeled dataset"，意思是 critic 的校准信号来自有标签数据，不是模型自己的判断。原文没有说 $V_\phi$ 是否经过 sigmoid（把任意实数压到 0 到 1 的函数），但式 (7) 要求它当正权重用，我的推断是输出被约束在非负区间。

**模块三：M 步，把加权最大似然落成策略梯度**

为什么需要：$q$ 固定后，要更新策略，让高分回答的概率变大。

怎么做：先写加权最大似然，把与 $\theta$ 无关的项丢掉；再把 $\pi_{\theta_0}$ 当采样分布，把求和读成期望；最后用策略梯度实现，奖励取 critic 的末位打分，baseline 取 critic 对前缀的打分。

公式：

$$
\theta_{\mathrm{new}}=\arg\max_{\theta}\sum_{x\in D_u}\sum_{y}q(y\mid x)\log\left(P(\mathrm{Correct}\mid y,x)\,\pi_{\theta}(y\mid x)\right)
$$

$$
\theta_{\mathrm{new}}=\arg\max_{\theta}\sum_{x\in D_u}\sum_{y}V_{\phi}(x,y_T)\,\pi_{\theta_0}(y\mid x)\log\pi_{\theta}(y\mid x)
$$

先说这两个式子在算什么：第一个是按 $q$ 的权重做最大似然；第二个把 $q$ 的近似代进去，权重变成 critic 打分乘旧策略概率。

- $\theta_{\mathrm{new}}$：这一步更新后的策略参数。
- 求和里的 $P(\mathrm{Correct}\mid y,x)$ 与 $\theta$ 无关，优化时可以丢掉。

原文接着把 $\pi_{\theta_0}$ 读成采样分布，得到式 (10)：

$$
\theta_{\mathrm{new}}=\arg\max_{\theta}\sum_{x\in D_u}\sum_{y}V_{\phi}(x,y_T)\log\pi_{\theta}(y\mid x)
$$

式 (10) 把 $\pi_{\theta_0}$ 从求和里拿掉，把求和读成从 $\pi_{\theta_0}$ 采样的期望。严格说这是一个近似：$\sum_y V\log\pi_\theta$ 和 $\mathbb{E}_{y\sim\pi_{\theta_0}}[V\log\pi_\theta]$ 差了一个采样分布。落地时把这个权重当成奖励信号，用策略梯度实现，这一步见式 (11) 和式 (12)：

$$
A_t=R-V_{\phi}(x,y_{1:t}),\qquad R=V_{\phi}(x,y_T)
$$

$$
\mathcal{L}_{\mathrm{policy}}(\theta)=-\mathbb{E}_{x\in D_u,\,y\sim\pi_{\theta}}\left[\sum_{t=1}^{T}A_t\log\pi_{\theta}(y_t\mid x,y_{<t})\right]
$$

先说这两个式子在算什么：第一个算每个 token 的优势，等于整条回答的最终得分减去 critic 在写到这个 token 时的预期得分；第二个是策略梯度损失，优势为正的 token 提高概率，为负的压低概率。

- $R$：整条回答的奖励，取 critic 的末位打分，不是真实标签。
- $V_\phi(x,y_{1:t})$：critic 看到前 $t$ 个 token 时给的预期得分，充当 baseline。
- $A_t$：第 $t$ 个 token 的优势，标量。
- $\pi_\theta(y_t\mid x,y_{<t})$：给定题目和前文，模型给第 $t$ 个 token 的概率。

直觉：如果写到第 $t$ 步时评委只预期 0.3，最后却给了 0.8，那么这一步之后的写法比预期好，$A_t$ 为正，这条 token 被鼓励。反过来，前面写得好、后面写崩了，$A_t$ 为负，后面的 token 被压低。


**模块四：交替循环**

为什么需要：E 步和 M 步各自只做一半，必须交替，critic 才能跟得上策略。

怎么做：先用 RLVR 在 $D_L$ 上把 actor 和 critic 初始化；然后每一轮先做 E 步（从 $D_L$ 采样、更新 critic），再做 M 步（从 $D_u$ 采样、生成回答、算优势、更新 policy）。循环 $N$ 轮。

```text
输入：有标签集 DL，无标签测试集 Du，初始策略 πθ0，初始 critic Vφ0，总轮数 N
1 在 DL 上用 RLVR 训 actor 和 critic
2 for k = 1 to N:
3   E 步：从 DL 采样 (x, y, I)，按式 (6) 更新 critic
4   M 步：从 Du 采样 x，用 πθ 生成 y
5          按式 (11) 算优势 At
6          按式 (12) 更新 policy
7 返回 πθN
```

一句话解释这张算法卡：E 步花在有答案的数据上，M 步花在没答案的数据上，两条数据流每轮各走一次。

### 4.3 关键细节

- **初始化**：actor 和 critic 都先在 $D_L$ 上用 PPO 做 RLVR。数学用 DAPO-Math-17K，通用推理用 Dolci-RL-Zero-General（12.8K 条）。
- **batch**：8B 及以下用 batch size 256、mini-batch 64；14B 受显存限制用 128 和 32。
- **长度**：最大回答长度 16K token。
- **稳定性**：按 GSPO（Group Sequence Policy Optimization）的建议做 sequence clip（序列级裁剪，限制新旧策略的概率比），dual-clip ratio 取 $3\times10^{-4}$ 和 $5\times10^{-4}$。
- **主结果步数**：Qwen3-14B 的主表数字对应 224 步（Figure 4 的图注）。Figure 5 的起点是已经跑了 192 步 PPO 的 OLMO3。
- **裁判**：通用推理任务用 gpt-oss-120b 判对错。
- **原文未给**：学习率、优化器、E 步和 M 步的步数比例、每轮 E 步更新几次 critic、critic 的规模和初始化方式（是不是同骨干加一个输出标量的 value head）、温度与 top-p、seed 数、GPU 数、$D_u$ 上跑几个 epoch（同一批数据过几遍）、$V_\phi$ 是否过 sigmoid。

## 5. 实验结果

读这一节像看体检报告：先看主项（数学），再看留出项（没练过的题），最后看单项有没有掉（pass@8 和通用推理）。

**实验设置**

- **数据集与切分**：数学的 $D_L$ 是 DAPO-Math-17K，$D_u$ 是 AIME 2024、AIME 2025、Beyond AIME 三套；AIME 2026 和 OlymMath（官方写作 OlymMATH）是留出集。通用推理的 $D_L$ 是 Dolci-RL-Zero-General（12.8K），$D_u$ 是 BBH、AGI Eval、ZebraLogic；GPQA-Diamond 是留出集。要点：主表里的 AIME 24/25 和 Beyond AIME 是 TTT 训练过的题，AIME 26 和 OlymMath 才是没训过的。
- **骨干模型**：OLMO3-7B-Base、Qwen3-8B-Base、Qwen3-14B-Base。每个都配一个 actor 和一个 critic。
- **训练预算**：batch 256 / mini-batch 64（8B 及以下），128 / 32（14B）；最大回答长度 16K；14B 的主结果跑 224 步；图里的曲线跑到 200 到 350 步。GPU 型号与总卡时原文未给。
- **基线**：Zero-RL (PPO)、TTRL、EMPO。另外列了几个前沿模型当参照：Oat-Zero-7B、MiMo-Zero-RL-7B、OLMO3.1-Zero-RL-7B，通用任务还有 General-Reasoner-7B/14B。
- **指标**：avg@16（每题采 16 条、逐条判对错再平均）、pass@8（每题采 8 条、至少一条对的比例）；通用任务用 Avg@1、Avg@8、Pass@8。都是越高越好。通用任务的判分由 gpt-oss-120b 做。
- **推理设置**：每题 16 条采样；最大回答长度 16K；温度和 top-p（控制采样随机性的两个参数）原文未给。

主表只留 avg@16，按模型分三块。最强基线取 Zero-RL、TTRL、EMPO 里该格最高的那个，提升是本文减最强基线。

| 模型 | 数据集 | 指标 | 本文 | 最强基线（方法） | 提升 |
| --- | --- | --- | --- | --- | --- |
| OLMO3-7B-Base | Beyond AIME | avg@16 | 24.5 | 21.8（TTRL） | +2.7 |
| OLMO3-7B-Base | AIME 24 | avg@16 | 51.1 | 41.6（EMPO） | +9.5 |
| OLMO3-7B-Base | AIME 25 | avg@16 | 37.0 | 27.1（TTRL） | +9.9 |
| OLMO3-7B-Base | AIME 26（留出） | avg@16 | 30.1 | 26.7（Zero-RL） | +3.4 |
| OLMO3-7B-Base | OlymMath（留出） | avg@16 | 23.5 | 18.9（TTRL / Zero-RL） | +4.6 |
| Qwen3-8B-Base | Beyond AIME | avg@16 | 20.0 | 18.7（TTRL） | +1.3 |
| Qwen3-8B-Base | AIME 24 | avg@16 | 42.7 | 32.3（EMPO） | +10.4 |
| Qwen3-8B-Base | AIME 25 | avg@16 | 40.8 | 33.3（EMPO） | +7.5 |
| Qwen3-8B-Base | AIME 26（留出） | avg@16 | 24.2 | 21.9（Zero-RL） | +2.3 |
| Qwen3-8B-Base | OlymMath（留出） | avg@16 | 18.7 | 15.0（Zero-RL） | +3.7 |
| Qwen3-14B-Base | Beyond AIME | avg@16 | 29.3 | 27.6（EMPO） | +1.7 |
| Qwen3-14B-Base | AIME 24 | avg@16 | 65.8 | 55.6（EMPO） | +10.2 |
| Qwen3-14B-Base | AIME 25 | avg@16 | 44.6 | 44.6（EMPO） | 0.0 |
| Qwen3-14B-Base | AIME 26（留出） | avg@16 | 38.8 | 38.1（Zero-RL） | +0.7 |
| Qwen3-14B-Base | OlymMath（留出） | avg@16 | 25.8 | 24.2（Zero-RL） | +1.6 |

读这张表先看两件事。第一，论文自己的 Improvement via TTT 是相对 Zero-RL 算的，所以数字更大；比如 Qwen3-14B 在 AIME 24 上是 +23.5 对 Zero-RL，+10.2 对最强的 EMPO。第二，留出集那两列的提升明显小：14B 只有 +0.7 和 +1.6，7B/8B 还有 +2.3 到 +4.6。主表的涨幅大部分来自 TTT 训练过的那三套题。

![](assets/TEMPO/fig1_p1.png)

图 1：AIME 2024 上的可扩展性。TTRL（灰）在 120 步左右爬到约 0.42，撑到 200 步附近，之后掉到 0.35 上下；TEMPO（蓝）从 0.33 一路走到 350 步的 0.53，大约在 125 步穿过灰线。这张图要证明的是两条曲线的后半段分叉：同样是继续加测试时算力，一条在掉，一条在涨。原文把灰线的掉落归因于奖励漂移，图本身只给了现象。

![](assets/TEMPO/tab1_p7.png)

表 1：数学主结果，五个基准、三个模型、两种指标。看原表时注意三点。一是 Pass@K 那一列的表注写的是 pass@8 over 16 independent samples，正文却把它叫 pass@k，两套口径混着用。二是 TTRL 和 EMPO 的 Pass@K 经常低于 Zero-RL，比如 OLMO3 在 AIME 24 上是 45.6 和 43.3，Zero-RL 是 56.1，这就是多样性坍塌在数字上的样子。三是 Qwen3-14B 的 Improvement via TTT 那一行出现了 -3.7 和 -1.4，分别对应 Beyond AIME 和 OlymMath 的 pass@8，说明 14B 的 TEMPO 并不是每一格都高于训练前的自己。

**多样性**

| 模型 | 数据集 | 本文 pass@8 | 最强基线（方法） | 提升 |
| --- | --- | --- | --- | --- |
| OLMO3-7B | AIME 24 | 61.6 | 56.1（Zero-RL） | +5.5 |
| OLMO3-7B | AIME 25 | 52.5 | 41.1（Zero-RL） | +11.4 |
| OLMO3-7B | Beyond AIME | 44.0 | 38.8（Zero-RL） | +5.2 |
| Qwen3-8B | AIME 24 | 61.1 | 53.0（Zero-RL） | +8.1 |
| Qwen3-8B | AIME 25 | 60.4 | 44.8（Zero-RL） | +15.6 |
| Qwen3-14B | AIME 24 | 73.3 | 69.1（Zero-RL） | +4.2 |
| Qwen3-14B | AIME 25 | 60.0 | 59.0（Zero-RL） | +1.0 |
| Qwen3-14B | Beyond AIME | 46.3 | 50.0（Zero-RL） | -3.7 |

这张表把和谁比换成了 Zero-RL。TTRL/EMPO 的 pass@8 经常低于 Zero-RL，所以拿它们当最强基线会显得 TEMPO 赢得很多；换成 Zero-RL 以后，14B 的 +4.2、+1.0、-3.7 说明它只是没把多样性训坏，并没有在每一格上都把训练前的自己甩开。

![](assets/TEMPO/fig3_p8.png)

图 3：Beyond AIME 上 pass@16 随训练步数的变化。TTRL（蓝）从约 0.42 整体一路掉到 260 步的约 0.22；TEMPO（橙）主要在 0.40 到 0.47 之间震荡，中间冲到 0.51，末点约 0.45。开头几步 TTRL 还略高，很快被反超。这张图是全文最直接的多样性证据，它说明 TEMPO 的高平均分不是靠砍掉探索换来的。图只有一条曲线、没有 seed 阴影，抖动本身也说明单点读数不能太当真。

![](assets/TEMPO/fig4_p8.png)

图 4：Qwen3-14B 在 AIME 2024 和 2025 上的 avg@16 继续随步数上升，横轴到 350 步。AIME 2024 从 40 步附近的约 0.53 涨到 350 步的约 0.66，AIME 2025 从约 0.39 涨到约 0.45。图注说主表数字对应 224 步，所以 224 步之后的部分是作者没写进表里的额外收益。我的读图结论是主表确实偏保守；但 224 步附近蓝线大约在 0.62 到 0.63，和表里的 65.8 对不上，作者没有解释这个差。

**通用推理**

| 模型 | 数据集（指标） | 本文 | 最强基线（方法） | 提升 |
| --- | --- | --- | --- | --- |
| OLMO3-7B | BBH（Avg@1） | 68.2 | 52.9（EMPO） | +15.3 |
| OLMO3-7B | AGI Eval（Avg@1） | 62.4 | 50.2（EMPO） | +12.2 |
| OLMO3-7B | ZebraLogic（Avg@1） | 35.1 | 23.5（EMPO） | +11.6 |
| OLMO3-7B | GPQA-Diamond（Avg@8） | 32.4 | 28.5（TTRL） | +3.9 |
| OLMO3-7B | GPQA-Diamond（Pass@8） | 69.4 | 67.6（TTRL） | +1.8 |
| Qwen3-8B | BBH（Avg@1） | 74.2 | 74.9（TTRL） | -0.7 |
| Qwen3-8B | AGI Eval（Avg@1） | 70.1 | 68.5（TTRL） | +1.6 |
| Qwen3-8B | ZebraLogic（Avg@1） | 33.9 | 31.7（TTRL） | +2.2 |
| Qwen3-8B | GPQA-Diamond（Avg@8） | 37.2 | 41.1（TTRL） | -3.9 |
| Qwen3-8B | GPQA-Diamond（Pass@8） | 65.3 | 73.0（TTRL） | -7.7 |

![](assets/TEMPO/tab2_p8.png)

表 2：数学之外的四个域。OLMO3 那一块涨得很猛，BBH 和 AGI Eval 都比最强的自训练基线高十几个点。Qwen3-8B 那一块没那么好：BBH 输 0.7，GPQA-Diamond 的 Avg@8 输 3.9、Pass@8 输 7.7。原文说的是 TEMPO 在 AGI Eval 和 ZebraLogic 上保持优势，这个说法是准确的；但 generalizes to non-math reasoning 这句话容易被读成全面领先，原表不支持这个读法。

**消融**

![](assets/TEMPO/fig5_p9.png)

图 5：从已经收敛的 OLMO3（在 DAPO-Math-17K 上跑了 192 步 PPO）继续训 200 步。蓝线是继续在有标签数据上做 PPO，橙线是在无标签题上做 TEMPO。蓝线一直在 0.32 到 0.39 之间，末点约 0.37；橙线走到约 0.48。这张图要证明的是：模型在有标签分布上已经榨不出东西，涨分只能来自新题。图注写的是 15+ point，图上末点差大约 11 个百分点，起点到终点大约 13.5 个百分点，读数对不上，原因原文没给。

![](assets/TEMPO/fig6_p9.png)

图 6：完整 TEMPO 对冻住 critic 的变体（图例里的 TEMPO M-step only）。前 100 步两条线几乎重合，都在 0.40 附近；100 步之后冻住的那条停在 0.40 上下，完整的继续走到约 0.48。这张图是 E 步必要性的直接证据：critic 不重新校准，前面能撑一阵，后面就带不动了。

**消融告诉我们什么**：两个消融分别拆掉了 TEMPO 的两个设计。冻住 critic 拆掉 E 步，曲线在约 100 步后变平，说明校准不是可有可无的装饰。继续在有标签数据上做 PPO 拆掉新题这个变量，曲线立刻饱和，说明涨分不是多训了 200 步本身带来的。两个消融合起来支撑了作者的核心叙事：涨分来自无标签新题，能不能持续涨取决于 critic 有没有跟着校准。

**这些实验够不够支撑结论**：分三层看。

第一层，在数学上比 TTRL/EMPO 强这句话，Table 1 的 15 个 avg@16 格里有 14 个高于最强基线，1 个打平（Qwen3-14B 的 AIME 25，44.6 对 EMPO 的 44.6），够支撑。

第二层，consistently 和 generalizes 要打折。Table 2 的 Qwen3-8B 有三格输给 TTRL，pass@8 在 Qwen3-14B 上有两格低于 Zero-RL。作者在正文里对这两处的措辞是收着的，但摘要和贡献列表的口气比表更满。

第三层，泛化到没见过的题这个强版本，证据不够。主表涨幅最大的 AIME 24/25/Beyond AIME 就是 TTT 的训练集，真正留出的 AIME 26 和 OlymMath 上，14B 只有 +0.7 和 +1.6。TEMPO 仍然有用；只是 23.5 个点这个数字描述的是在训练题上的拟合能力，不是在新题上的迁移能力。原文把留出集单列出来，这一点是诚实的；摘要只引 AIME 24 的数字，读者容易把两者混起来。

统计上也偏薄。所有数字没有 seed（随机种子）、没有方差、没有置信区间。AIME 一套 30 题，一题就是 3.3 个百分点，avg@16 能压一部分噪声，压不掉题目难度带来的系统差。图 1、3、4、5、6 都是单次运行的曲线，没有阴影带。

## 6. 局限性

这一节像检查一把尺子：它量得准不准，取决于刻度有没有跟着被测物一起变。

**作者自己承认的**：

- 同时维护 actor 和 critic，显存和算力比 TTRL 这类单模型方法高。
- critic 的校准依赖有标签的 $D_L$，$D_L$ 的规模和分布会影响 critic 在域外题上的表现。
- 只在数学、STEM 和逻辑谜题上验证，代码生成这类域没试。
- EM 视角没有形式化的收敛保证。

**我看出来的**：

- **隐形假设**：critic 在 $D_L$ 上学到的什么叫对能迁移到 $D_u$。如果 $D_u$ 的题型、难度、答案形式和 $D_L$ 差得远，E 步校准的就是一个错的对象，而且越校准越自信。
- **机制边界**：M 步的奖励是 critic 自己的打分，不是真实对错。策略会朝让 critic 打高分的方向走，critic 的盲区就是策略的作弊空间。E 步只在 $D_L$ 上把 critic 拉回来，挡不住策略跑到 $D_L$ 覆盖不到的地方。这和 RLHF（人类反馈强化学习）里的 reward hacking（奖励作弊：模型找到奖励的漏洞，分数上去了但事没做对）是同一类问题，原文没有讨论。
- **理论边界**：EM 的单调性要求 $q$ 是当前策略下的精确后验，M 步精确最大化期望完全对数似然。这里 $q$ 是 critic 近似，M 步又把 $\pi_{\theta_0}$ 从求和里拿掉、换成策略梯度，三个条件都不满足。所以收紧 ELBO 是一个解释性的说法，不是一条定理。原文在局限性里承认没有收敛保证，但没有点明这三处近似。
- **标注依赖没有消失**：TTT 省掉的是测试题的标签，$D_L$ 的标签还在，而且每轮 E 步都要用。换到一个完全没有标注的新领域，这套方法跑不起来。
- **缺的对比**：没有在 $D_u$ 上用真标签训练一个上界。有了这个上界，才能判断 TEMPO 离知道答案还差多远。也没有在同等算力下和扩大 $D_L$ 继续做 RLVR 比，Figure 5 只用了原来那份 $D_L$，没有加数据。
- **实验层面的问题**（不进 frontmatter）：主表涨幅主要来自 TTT 训练过的题；没有 seed 和方差；Table 2 里 Qwen3-8B 输给 TTRL；正文 §4.3 的 pass@k 数字和 Table 1 对不上，73.0/64.3 对 73.3/60.0，EMPO 的 Beyond AIME 写成 60.0，表里是 31.4。

## 7. 一句话总结

模型在测试时继续学，靠的是一个外部校准过的打分器；每隔一阵回到有答案的题上，把尺子重新对一遍。类比：运动员每隔几组训练就回去让教练纠正一次动作，而不是一直对着镜子自己练。

核心公式：

$$
\boxed{J(\theta)=\mathcal{L}(q,\theta)+\mathrm{KL}\left(q(y\mid x)\,\|\,P(y\mid x,\mathrm{Correct})\right)}
$$

这个式子说：真目标等于一个可算的下界加上一条缝。E 步把 $q$ 往真实后验推，缝变小；M 步抬下界。两步交替，下界才跟得上真目标。

## 8. 可复用点

这些动作像给自训练循环装一个恒温器：温度偏了就回厂校准，不要一直靠手感。

- 如果我要在自己的项目里用：把自训练拆成采样的人和打分的人两个角色，打分的人每隔 K 步回到一小批有标签数据上重训，别让同一个模型既出题又判卷。
- 训练不收敛时先查：pass@k 是不是在掉。平均分涨、pass@k 掉，说明模型在收敛到单一解法，先补校准，不要先调温度。
- 复现时先固定三件原文没给的事：E 步和 M 步的步数比例、critic 输出是否过 sigmoid、$D_u$ 上跑几个 epoch。这三项直接决定曲线是涨还是塌。
- 读 AIME 类结果先看两件事：这个分数是在 TTT 训练过的题上测的，还是留出题上测的；有没有 seed。30 题一套，一题 3.3 个百分点，没有方差的 +1 分不要当真。
- 代码：https://github.com/QingyangZhang/TEMPO

## 9. 我的疑问

这一节像把论文的实验记录翻到背面，看它没写的那几栏。

- $D_u$ 就是 AIME 2024、AIME 2025、Beyond AIME 三套题；AIME 一套 30 题，Beyond AIME 的题数原文没给。batch 256，主结果 224 步，这是把整套测试题反复训了多少遍？留出集涨得少，是不是因为训练题被拟合得太狠？
- Qwen3 和 OLMO3 的发布都在 AIME 24/25 之后，这两套题都可能进过预训练数据；AIME 26 才是干净的。原文没有交代污染检查，AIME 24 上的 23.5 个点里有多少来自记住原题，读不出来。
- critic 的 $V_\phi$ 到底是概率还是 logit（模型输出的未归一化分数）？式 (7) 要求它当非负权重用，式 (6) 只说 $V_\phi\in\mathbb{R}$，中间少了一个激活函数的说明。
- 每轮 E 步更新几次 critic、用多少条 $D_L$ 样本？Algorithm 1 写的是每轮各一次，正文说 periodically，两处不一致。
- M 步的奖励为什么用 $V_\phi(x,y_T)$ 而不是 $D_L$ 上的真实 $I$？用 critic 自己的打分当奖励，最优策略是让 critic 满意，不是让答案正确。作者没有解释这个选择的代价。
- Table 1 的 Pass@K 到底是 pass@8 还是 pass@16？表注写 pass@8 over 16 independent samples，正文 §4.3 又说 pass@k 73.0 和 64.3，和表里的 73.3 和 60.0 对不上。
- 图 5 的 15+ point 是怎么算的？图上末点差大约 11 个百分点。
