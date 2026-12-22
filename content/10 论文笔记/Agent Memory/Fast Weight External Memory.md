---
title: Fast Weight External Memory
authors:
  - Samuel Yuan
  - Hongning Wang
  - Kaku Benti
year: 2026
venue: arXiv preprint
url: https://arxiv.org/abs/2612.27029
status: 已读
rating: null
topics:
  - Agent Memory
limitations:
  - 固定大小稠密 MLP 在数百次写入后相互干扰
  - 读闸门依赖固定成本前视标签，策略脆弱
  - 需要三阶段训练才能挂载，不能零样本使用
  - 每个记忆只覆盖 256 次写入，结束后重置
tags:
  - 论文
created: 2026-12-22
updated: 2026-12-22
---

> 一句话：给只能看近期内容的模型配一块可擦写的草稿板，被挤出去的旧内容也能在需要时找回来。

## 0. 读之前你需要知道

**术语卡**

- **词元（token）**：模型切开的文本小块，像把话拆成积木。本文 memory token 不是词表词，而是与 token 输入同维的连续向量。
- **上下文窗口（context window）**：模型一次能直接读到的 token 上限。像固定桌面，新资料上来，旧资料被移走。
- **注意力（attention）与 KV 缓存（KV cache）**：每个位置按相关度给别的位置加权取信息，并把历史 token 的 key/value 做成随长度增长的缓存。像会上按相关度听发言，每页书贴一张索引卡。
- **多层感知机（MLP）**：两层全连接网络，先升维再降回。像从一排旋钮读数里组合回答的小机器；本文把外部记忆看作它的权重。
- **快权重（fast weights）**：推理时直接写入的辅助权重。像教科书是慢权重，课堂白板是快权重。
- **权重嵌入（weight embedding）**：把第 $i$ 个记忆神经元的输入行、输出列拼起来，投成模型能读的向量。像把白板每格写了什么抄给模型。
- **快速权重编程头（fast weight programmer，FWP）**：带自注意力的小 Transformer，读各 weight embedding 位置的隐藏状态，输出该神经元的权重增量。像看完整个白板再决定每格怎么改。
- **门（gate）**：一层线性分类器，决定这一步查记忆还是正常出词。像答不上来时先判断要不要翻笔记。
- **LoRA**：冻结原模型，只加低秩小矩阵学修正。像不改原书，只贴可撕的修正贴。
- **知识蒸馏与 KL 散度**：让学生输出的分布贴近老师；KL 衡量两份分布的差，相同时为 0。像不只抄答案，也学老师对各选项的把握。
- **测试时训练（test-time training）**：推理时用梯度反传改参数。像边考试边改写大脑。FWEM 不做这一步。
- **$\mathcal O(1)$ 状态**：状态参数量不随上下文长度增长。像书再厚，笔记本只有一本；但记笔记时间仍会变长。

**它站在谁肩上**

- **上下文管理与外部文字记忆（2023–2026）**：StreamingLLM 留滚动窗口，迭代摘要压缩旧文，MemGPT、Mem0 把历史存成文本再检索。它们要么扔旧信息，要么留下随长度增长的内存或文本库。
- **测试时训练与神经记忆（2020–2026）**：TTT、Titans 推理时用梯度写记忆，δ-mem 用固定线性更新，Doc-to-LoRA 用超网络直接生成 LoRA。梯度贵且脆，固定规则表达力有限，直接写骨干会随 chunk 叠加而损坏。
- **快权重（1992，2016）**：Schmidhuber、Ba 等人早已把权重本身当临时状态；这篇让预训练语言模型的隐藏状态当写入控制器，且不改主干。

## 1. 动机

先想象你在读一本一千页的推理小说，翻到最后一页，要回答玛丽最后一次出现在哪里。你不可能把一千页都摊在桌上，随手记的便签也早把第三章的地址擦掉了。全上下文是一张无限大的桌子，滚动窗口是只留最近几页，摘要是越写越糊的便签。作者要找第四种办法：给模型一本可以反复擦写的独立小本子。

**以前怎么做**：一条路是把窗口开大，全量保存 token 的 KV 缓存；一条路是滚动窗口、迭代摘要或压缩旧缓存；还有一条路是把历史存成外部文本、用时检索；较新的方法在推理时用梯度写神经记忆（TTT、Titans），或用固定规则写小状态。

**为什么不行**：全上下文在 512K 时已占 28.0 GB，到 1M 增至 43.9 GB，显存随长度增长；固定窗口在 512K BABILong QA1 只有 3.0 分，答案被逐出后就找不到；摘要会丢掉具体名字和数字；外部文本库容量仍随历史增长；测试时反传贵且脆弱，固定线性更新规则又限制表达力。直接往骨干里堆 Doc-to-LoRA 的 chunk 更新还会把内部 MLP 权重冲坏。

**为什么现在能做**：论文未给单一数据或硬件突破；我推断，现成 4B 模型已有足够丰富的隐藏状态，LoRA 能把第三阶段附加参数压到 14.4M，用冻结模型造问答、请全上下文老师蒸馏也便宜。作者用约 125M 训练 token 和 521 个 B200 GPU-hour 训 FWEM，未重训骨干。

## 2. 贡献

- **把长期记忆从上下文长度里解耦出来**。证据：记忆是单独的 52.4M 参数 MLP，每个流一份；窗口固定为 8K，1M token 时峰值显存仍是 12.4 GB（图 3、表 8）。
- **能在 8K 窗口外召回旧上下文，并超过同状态基线**。证据：512K BABILong QA1 得 14.0，追平 YaRN 全上下文 14.0，是固定窗口 3.0 的 4.7 倍；同为 $\mathcal O(1)$ 状态的 6 项里 4 项最好（表 3）。
- **在超长对话和整篇逐出文档上确实能读到窗口外**。证据：1.5M LongMemEval-M 得 11.0，对无文档基线 8.2；60K LongHealth 得 45.2，对无文档基线 39.0，是那里唯一超过自己无文档线的 $\mathcal O(1)$ 方法（表 3、表 4）。
- **学会了何时读，而不是每步都读或只在开头读**。证据：门控读取比完全不读在 512K BABILong QA1 高 12.0 分、在 LongHealth 高 4.4 分；固定 16 次前缀读取在 LongHealth 反而只有 34.0（表 5）。
- **给出一套从重建到 QA 蒸馏的三阶段训练配方**。证据：Stage 1 的留出交叉熵降到 0.62，Stage 2 到 1.80，Stage 3 到 1.62，都低于错误记忆和无记忆对照。

这些贡献像给只能看最近一页的速读员配一本会自动记、会翻、还会判断何时该翻的笔记本，把记不住和推理分开管理。

## 3. 创新点

- **新在哪：记忆是一块独立 MLP 的快权重，不是 KV 缓存、文本库或骨干权重。** 对比对象：全上下文和上下文压缩把记忆放 attention 缓存，MemGPT、Mem0 放文本库，Doc-to-LoRA 写骨干。有用是因为：状态固定，可按用户存放和丢弃，也不改写共享骨干的 MLP。
- **新在哪：把记忆当前写了什么也变成输入，再由 FWP head 一次更新全部神经元。** 对比对象：TTT、Titans 用梯度写，δ-mem 用固定 delta 规则，Doc-to-LoRA 用超网络生成 LoRA。有用是因为：更新是学出来的、非线性的，每个神经元的更新还能靠自注意力参考其他神经元；推理时不用梯度。
- **新在哪：生成过程中按隐藏状态即时插入 memory token。** 对比对象：固定前缀软提示、先检索后作答的 RAG、固定读次数的记忆模块。有用是因为：读的次数和位置随问题变化，可在缺失事实前才读。
- **新在哪：门的标签由再读 $r$ 次能降多少后续 loss 定义。** 对比对象：人工触发规则、强化学习。有用是因为：标签能用一次前向自动算，监督到每个位置；下一词越不确定，门越常打开（图 4）。
- **新在哪：按重建、续写、QA 蒸馏逐级放权。** 对比对象：直接用下游 QA 端到端训随机读头。有用是因为：前两段先学会写读，第三段才放开门并用 LoRA 微调，避免记忆还输出噪声时门就永久关闭。

打个比方：推理能力留在原模型里，旧经验的存入、取出和要不要去取的动作单独训练，像把资料室的钥匙和烧水壶分开管理。

## 4. 方法

这套系统像图书馆：主模型是读者，外部 MLP 是旧书柜；写是归档，读是查书。

### 4.1 整体流程

```mermaid
flowchart LR
  A[旧上下文切成 4096-token 块] --> B[WeightProj 把每个记忆神经元的权重投成 weight embeddings]
  B --> C[预训练语言模型读旧块和权重嵌入]
  C --> D[FWP head 输出每个神经元的 Δw]
  D --> E[残差写回固定大小的记忆 MLP]
  Q[当前问题与最近 8K token] --> F{门：s_t 是否达到 τ}
  F -- 否 --> G[LM head 正常出词]
  F -- 是 --> H[memory head 得到 query]
  H --> I[记忆 MLP 读出 memory token]
  I --> J[memory token 当作下一个输入]
  E --> I
  J --> Q
```

一句话：旧块挤出窗口时写进独立的记忆 MLP，生成时门打开就从同一块 MLP 读回信息；写读都在语言模型的前向里，不要测试时反传。

![](assets/FWEM/fig2_p2.png)

图 2：左是写路径，用旧上下文和当前权重产出权重增量；右是读路径，门在每一位置二选一：正常出词，或用 memory head 读回一个 memory token。

### 4.2 模块拆解

**外部记忆：一个小残差 MLP**

为什么需要：全上下文的 KV 缓存随长度增长；附属小网络状态固定，也方便每个用户单独存一份。怎么做：用一个两层的残差 MLP 当记忆，读入 $x\in\mathbb R^d$ 后返回 $x$ 加上网络输出，两层权重本身就承载记忆。

$$
\operatorname{Mem}(x)=x+W^{M}_{2}\operatorname{GELU}\!\left(W^{M}_{1}x\right)
$$

- $d$：语言模型的隐藏宽度；$d=2{,}560$。
- $W^M_1\in\mathbb R^{n\times d}$：第一层权重，第 $i$ 行是第 $i$ 个神经元的输入权重。
- $W^M_2\in\mathbb R^{d\times n}$：第二层权重，第 $i$ 列是第 $i$ 个神经元的输出权重。
- $n=4d=10{,}240$；$2dn=52.4\text{M}$ 个参数，fp32 下 200 MiB。
- $\operatorname{GELU}$：平滑的非线性激活，本身不存记忆。

把第 $i$ 个神经元的输入行和输出列拼成 $w_i=[(W^M_1)_{i,:};(W^M_2)_{:,i}]\in\mathbb R^{2d}$。初始化 $W^M_1\sim\mathcal N(0,1/d)$、$W^M_2=0$，所以空记忆的 $\operatorname{Mem}(x)=x$。

**写路径：让模型读旧权重，再写新权重**

为什么需要：写入必须知道当前记忆有什么，否则会乱覆盖。怎么做：共享的 $\operatorname{WeightProj}$ 先把每个 $w_i$ 投成 $e_i\in\mathbb R^d$，称 weight embeddings。语言模型读完旧块 $(c_1,\dots,c_L)$ 再接 $e_1,\dots,e_n$；记 $e_i$ 位置的最终层隐藏状态为 $z_i$。FWP head（2 层 Transformer、20 个注意力头、SwiGLU 前馈加输出投影）把整组 $z_i$ 变成每个神经元的增量：

$$
(\Delta w_1,\ldots,\Delta w_n)=\operatorname{FWP}(z_1,\ldots,z_n),\qquad
W^M_1\leftarrow W^M_1+\Delta W^M_1,\quad
W^M_2\leftarrow W^M_2+\Delta W^M_2
$$

- $e_i=\operatorname{WeightProj}(w_i)$：模型可读的权重嵌入。
- $z_i$：在 $e_i$ 位置看到的隐藏状态，已经看到整段旧块和前面的嵌入。
- $\Delta w_i\in\mathbb R^{2d}$：前半写 $\Delta W^M_1$ 第 $i$ 行，后半写 $\Delta W^M_2$ 第 $i$ 列；FWP 的全自注意力让各神经元更新互相参考。
- 增量乘 $1/\sqrt d$；权重嵌入和 memory token 会缩放到 token embedding 的 RMS 尺度。

**读路径：门决定何时读，memory head 读成向量**

为什么需要：没必要每一步都读，固定开头读固定次数也未必覆盖后面才出现的问题。怎么做：位置 $t$ 的最终隐藏状态 $h_t\in\mathbb R^d$ 先过一个线性门：

$$
g_t=\sigma(s_t),\qquad s_t=W^G h_t+b^G
$$

- $W^G\in\mathbb R^{1\times d}$、$b^G\in\mathbb R$：可学的线性门。
- $s_t$ 是 logit；实际比较 $s_t$ 与阈值 $\tau$，默认 $\tau=0$，$g_t\in(0,1)$ 是读概率。
- $s_t<\tau$：照常走 LM head 出词；否则进入 memory head。

memory head 用 $q_t=W^Qh_t$ 去查记忆，再投回输入空间：

$$
q_t=W^Q h_t,\qquad m_t=W^P\!\left(q_t+\operatorname{MLP}(q_t)\right)
$$

- $q_t\in\mathbb R^d$ 是查询；$W^Q,W^P\in\mathbb R^{d\times d}$ 初始化为单位矩阵。
- $m_t\in\mathbb R^d$ 是 memory token，下一步直接当语言模型的输入，不是词表 ID。
- $\operatorname{MLP}(q_t)$ 是上面的残差记忆网络；空记忆时它为 0，$m_t$ 退化成线性的潜变量推理。

最多连续读 64 次、每答案合计 128 次；memory token 不写回记忆，也不跨轮保留。

**怎么监督门**

在训练位置 $t$，令 $\ell_t(r)$ 为额外读 $r$ 次后，后续目标 token 的损失之和。若每读一次的平均降损超过成本 $c$，就把该位置标成正例：

$$
y_t=\mathbf 1\!\left[\max_{r\in R}\frac{\ell_t(0)-\ell_t(r)}{r}>c\right]
$$

- $R$：候选读次数。Stage 1 和固定读 Stage 3 用 $R=\{1\}$；放开门后的 Stage 3 用 $R=\{1,4,8\}$。
- $c$：每读一次的成本（nats）。Stage 1、固定读 Stage 3 用 0.01；放开门后的 Stage 3 用 0.05，标签以对全上下文老师的 forward KL 算。
- $y_t\in\{0,1\}$：用二元交叉熵训练 $W^G,b^G$。训练位置取答案开头和随机位置；Stage 3 放开门时每个答案取两处。

**三阶段训练**

表 1：memory 行的文本先写进记忆、不在上下文里；只有文本 token 计损失，memory token 不算词。

![](assets/FWEM/tab1_p4.png)

表 1：从单篇重建、多篇续写到 QA 蒸馏，门和 LoRA 到第三段才放开。

- **Stage 1 Reconstruction**：一段 $T$ token 的文章切 $K$ 块，顺序写入空记忆，再从上下文删掉。先放 $\lfloor T/4\rfloor$ 个 memory token，之后在随机位置固定读；门被挡住。语言模型冻结，只训投影和读写头，文章长度从 128–256 token 渐增。
- **Stage 2 Continuation**：把多篇文章的段落写进同一记忆，给目标段落前 $k\in[8,16]$ 个 token 让模型续写；前缀不计损失，读节奏同 Stage 1。块长最多 4,096，记忆最多 $N=12$ 次写入（约 50K token）。
- **Stage 3 QA Distillation**：用 Nemotron-3.5-Super-VL-120B 给 1K–4K token 的块写问题；让冻结的 Qwen3.5-4B 生成答案，只留给整块原文答对、不给原文答错的问答。然后给 attention 和 GDN 投影加 LoRA、冻结 MLP、放开门，最多写到 256 块（约 1M token）。

Stage 1 的损失是下一个词交叉熵：

$$
\mathcal L_{\mathrm{CE}}
=-\frac1T\sum_{i=1}^{T}\log p_\theta(c_i\mid c_{<i};W^M)
$$

- $c_i$：第 $i$ 个目标 token；$c_{<i}$ 是它前面的 token。
- $W^M$：写完 $K$ 块后的记忆；$\theta$ 是可训练参数。
- 它算：给定前文和记忆，预测第 $i$ 个原文词的对数概率，平均后取负。

Stage 3 对全上下文老师 $p_0$ 做 forward KL 蒸馏：

$$
\mathcal L_{\mathrm{KD}}
=D_{\mathrm{KL}}\!\left(p_0(a\mid x,q)\,\|\,p_\theta(a\mid q;W^M)\right)
$$

- $x$ 是写进记忆的原文块，$q,a$ 是问题和答案；$p_0$ 是原文 $x$ 全在上下文中的冻结老师，$p_\theta$ 是带记忆的学生。
- 它算：让学生只靠问题和记忆作答的分布，贴近老师看完整原文的分布。
- 另加两条 KL 锚定项，把无记忆 $p_\theta(a\mid q)$ 和错记忆 $p_\theta(a\mid q;\tilde W^M)$ 拉向老师；放开门时两项权重为 0.5，固定读 LoRA 阶段是 1.0 和 0。原文式 11 的老师条件简写为 $p_0(a\mid q)$，式 9 写 $p_0(a\mid x,q)$，符号小不一致但语境仍是看过 $x$ 的老师。

### 4.3 关键细节

- **尺寸**：$d=2{,}560$、$n=10{,}240$；FWP 2 层、20 头、每头 128 维、SwiGLU 中间宽 6,912；$W=8{,}192$、$L=4{,}096$、LoRA rank 16、scale 32。WeightProj 39.3M、FWP 主体 158.6M、输出投影 78.7M、memory head 13.1M、gate 2.6K；FWEM 共 289.7M，Stage 3 LoRA 14.4M。每个流一块 52.4M 参数的记忆。
- **初始化与归一化**：$W^M_1\sim\mathcal N(0,1/d)$、$W^M_2=0$、FWP 输出投影 0、$W^Q,W^P$ 单位阵、门零；进入 MLP、WeightProj、FWP、门和 memory head 的输入做均方根（RMS）归一化，更新乘 $1/\sqrt d$。
- **预算与优化**：Stage 1、2 冻结语言模型，只训约 290M 的投影和读写头；Stage 3 加 14.4M LoRA。全局 batch 16、32,000 步，约 521 个 NVIDIA B200 GPU-hour；训练流约 125M token，PG-19 25%、编程 agent 轨迹 75%；写入约 4.05B token，目标 loss 约 110M token，Stage 3 约 46K 个有效问答块。二维权重用 Muon，其他用 AdamW；Stage 3 读只回传 1 步，梯度裁剪超过近期均值 4 倍的样例，跳过超过 12 倍的异常。
- **推理与代价**：超过 8K 后按 4K 块写记忆再删窗口；系统提示和查询不计入 8K。每写一个 4K 块要加 10,240 个 weight embeddings，所以预填时间仍随长度线性涨；$\mathcal O(1)$ 指状态参数，不是总计算量。换一段流从空记忆开始，训练最多 256 次写入、约 1M token。

## 5. 实验结果

实验像体检：先看召回，再量开销，最后拆门。

**实验设置**

- **数据集与切分**：流式设置含 BABILong QA1–QA5（8K–512K，exact match）、RULER MK1–3、S-NIAH（8K–512K）与 RULER Distance（512K，exact match）、LongMemEval-S / M（115K / 1.5M，Nemotron-120B judge）、NarrativeQA（25K，Word F1）。整篇文档逐出且零上下文：QuALITY（6K，MCQ accuracy）、QASPER（5K，Word F1）、LongHealth（60K，MCQ accuracy）。各数据集样本数和输出上限见原文 Table 11。训练流约 125M token：PG-19 train split 占 25%、编程 agent 轨迹占 75%，切为 1,900 条训练流和 100 条验证流（各 65,536 token）。RULER 用 test split；论文还声明 BABILong 的合成 bAbI 事实不在 PG-19，LongMemEval、LongHealth 不含 PG-19 文本。
- **骨干模型**：Qwen3.5-4B，24 层 Gated DeltaNet（GDN，线性循环层）加 8 层分组查询注意力（GQA），原生上下文 262K，non-thinking 模式。4B 对手在 Qwen3-4B-Instruct-2507 上运行。
- **训练预算**：32,000 步、batch size 16，约 521 个 NVIDIA B200 GPU-hour；FWEM 加 LoRA 可训练 304.1M，每流记忆 52.4M / 200 MiB；写入约 4.05B token，监督目标约 110M token。
- **基线**：同骨干控制组是 No document、Full context（YaRN）、Recent window（8K）、StreamingLLM（8K + GDN）、Iterative summary；另有 δ-mem、Doc-to-LoRA、LCLM 16×、Attention Matching 的 AM-fast（50×）、Cartridges（50×）与 AM（self-study）。
- **指标**：exact match、MCQ accuracy、Word F1、Nemotron-120B judge 越高越好；显存、预填时间和 decode 延迟越低越好。LongMemEval 由 Nemotron-3.5-Super-VL-120B 离线判分。
- **推理设置**：greedy、non-thinking、共享 prompt，默认 $\tau=0$；窗口 8K、写入块 4K，最多连续 64 次 / 每答案 128 次读，生成长度按 Table 11 上限。Full context 用 YaRN：512K 时 2×，最长 1.01M 时 4×。图 3 是单张 B200、batch size 1、64-token decode。

### 5.1 主结果：流式设置与整篇逐出

图 1 的例子是 504K token 的 haystack，Mary 去厨房那句在 454K 处，早已出了最近 8K。Recent window 答不知道，StreamingLLM 输出乱码，512K YaRN 全上下文编出医院；FWEM 在答案前读 11 个 memory token 后答出 kitchen。

![](assets/FWEM/fig1_p1.png)

图 1：它证明的是被逐出窗口的事实仍可被找回，不是普遍胜过全上下文；也显示 11.1、11.2、28.0、12.4 GB 的显存差和逐字输出对错。

表 3 先看同骨干 $\mathcal O(1)$ 状态列，再看全上下文上界，别把 4/6 误读成超过全上下文。

| 数据集 / 任务（长度） | 指标 | 本文（FWEM） | 最强同骨干 $\mathcal O(1)$ 基线 | 差值 | Full context（YaRN） |
| --- | --- | ---: | --- | ---: | ---: |
| BABILong QA1（512K） | exact match ↑ | 14.0 | 3.0（最近窗口 / StreamingLLM / 迭代摘要） | +11.0 | 14.0 |
| LongMemEval-M（1.5M） | Nemotron-120B judge ↑ | 11.0 | 6.8（最近窗口 / 迭代摘要） | +4.2 | 32.8 |
| RULER（512K） | exact match ↑ | 1.7 | 2.3（迭代摘要） | −0.6 | 73.7 |
| BABILong QA1（128K） | exact match ↑ | 24.0 | 17.0（StreamingLLM） | +7.0 | 54.0 |
| LongMemEval-S（115K） | judge ↑ | 17.0 | 15.0（迭代摘要） | +2.0 | 66.6 |
| NarrativeQA（25K） | Word F1 ↑ | 21.5 | 23.4（迭代摘要） | −1.9 | 30.2 |

![](assets/FWEM/tab3_p6.png)

表 3：同为 $\mathcal O(1)$ 的 6 项里 FWEM 领先 4 项；只有 512K BABILong QA1 追平 YaRN 全上下文，另外 5 项仍落后，RULER 的逐字查找没有收益。

4.7 倍是 14.0 对 3.0，不是对 YaRN 的倍数；全上下文除 512K 的 BBL 外仍高很多，例如 128K 的 54.0 对 24.0、RULER 的 73.7 对 1.7。LongMemEval-M 的 No document 为 8.2，比同骨干的 $\mathcal O(1)$ 记忆都高；FWEM 11.0 是唯一越过这条线的。YaRN 4× 脚注写明最长只到 1.01M，1.5M 那格并非真的看完整篇，原文未解释截断口径。BABILong 五任务平均分，FWEM 在 128K 是 28.4 对 27.8、在 512K 是 21.6 对 18.8，全上下文在 512K 仍有 30.2；RULER S-NIAH 从 8K 的 100 降到 128K 的 7，和窗口、StreamingLLM 同轨，512K 时各 $\mathcal O(1)$ 方法都是 3。

四个定性示例见表 2。

![](assets/FWEM/tab2_p5.png)

表 2：这些输出显示门会在被逐出事实前读、会在 8K 窗口内的问题上不读；它展示路径，不是统计证据。

整篇文档全部逐出、零上下文的结果见表 4。$\mathcal O(N)$ 压缩器在短文档上更强，FWEM 只在 LongHealth 上超过无文档线。

| 数据集 / 任务（长度） | 指标 | 本文（FWEM） | 最强其他 $\mathcal O(1)$ 基线 | 差值 | No document | Full context |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| QuALITY（6K） | MCQ accuracy ↑ | 39.9 | 40.9（Doc-to-LoRA，Qwen3-4B） | −1.0 | 40.9 | 72.9 |
| QASPER（5K） | Word F1 ↑ | 13.4 | 18.7（Doc-to-LoRA，Qwen3-4B） | −5.3 | 12.8 | 46.6 |
| LongHealth（60K） | MCQ accuracy ↑ | 45.2 | 32.5（δ-mem，Qwen3-4B） | +12.7 | 39.0 | 78.8 |

![](assets/FWEM/tab4_p6.png)

表 4：整篇逐出时 FWEM 在 QuALITY 低于无文档线、QASPER 只高 0.6，真正超过无文档的只有 60K LongHealth 的 45.2。

δ-mem 和 Doc-to-LoRA 的数来自 Qwen3-4B-Instruct-2507，FWEM 来自 Qwen3.5-4B，不是同骨干直接对照。作者用 LongHealth 与 QuALITY 的全上下文上限接近（79.2 对 78.8、72.4 对 72.9）做旁证，这不是随机对照。6K 文档的写入时间 FWEM 为 0.5 s，δ-mem 0.2 s、Doc-to-LoRA 0.4 s，FWEM 不是最快。

### 5.2 系统效率

![](assets/FWEM/fig3_p7.png)

图 3：$\mathcal O(1)$ 状态把显存压在 12.4 GB，但预填时间仍线性涨；1M 时 FWEM 65 s 比 YaRN 186 s 快，却比 StreamingLLM 22 s 慢。

FWEM 在 16K–1M 的峰值显存都是 12.4 GB，1M 时是 YaRN 43.9 GB 的约三分之一，比 512K 的 28.0 GB 也低一半以上。1M 预填 65 s 对 186 s；512K 是 30.0 对 54.6 s，StreamingLLM 只要 10.9 s。512K decode 为 37.0 ms，比 YaRN 29.8 ms 慢。每写 4K 块追加 10,240 个 weight embeddings，预填成本是真实代价。

### 5.3 消融：读策略和基座能力

表 5 在固定权重下只改读策略。

![](assets/FWEM/tab5_p7.png)

表 5：完全不读在 512K BABILong QA1 只有 2.0，门控有 14.0；每步都读反而 8.0，固定开头读 16 次在 LongHealth 只有 34.0，不如不读。

$\tau$ 从 0 到 +0.5，读次数 10.6 降到 3.1，BBL 少 1.0、LongHealth 少 2.2；降到 −0.5，读次数涨到 41.9，BBL 却只有 11.0、LongHealth 45.0，没换来收益。Every token 的 LongHealth 最高 46.0，但 BBL 只有 8.0，说明读得更多不是更好。这个消融只动读取。

空记忆下检查基座能力，见表 6。

![](assets/FWEM/tab6_p7.png)

表 6：MMLU、GSM8K 略升而 IFEval 低 0.9；作者说训练不伤基座，更准确的说法是没有观察到大幅退化，原文未给置信区间。

### 5.4 可解释性：门在看什么

![](assets/FWEM/fig4_p7.png)

图 4：读概率在语法位置低、在缺失事实的生成位置抬高；下一词熵从最低档到最高档时读率从 1.7% 升到 29.4%（17 倍）；事实从 8K 内移到 8K 外时，开口读的概率跳上去。

子图 (a) 中，门在生成 is 和 the 前分别读 4 次和 3 次，合计 11 个 memory tokens，对应图 1 的读。附录还显示，平均读次数从 8K 窗口内问题的 0.0 到 QASPER 的 40.2；BABILong 从 8K 到 512K，门的开口概率 0.29 升到 0.59，平均读次数 0.0 升到 10.6。没有显式长度特征，且这些是相关性，不是因果证明。

**这些实验够不够支撑结论**

我的判断：它们足以支持一个范围有限的结论，即在 Qwen3.5-4B 上，外挂固定大小权重记忆能在 8K 窗口外召回一部分旧上下文，并在特定长程任务上胜过同状态基线和无文档线。有 8 个基准、同 harness 对照、效率与消融；全上下文与 Zweiger 等已发表分差在 0.5 分内。

但短文档整篇逐出时 $\mathcal O(N)$ 压缩器和无文档线就压住它；RULER 随机串逐字查找没有提升；6 项中只 4 项同状态第一。全上下文在大部分 128K 内仍强很多，FWEM 只在超出原生窗口后更抗退化。它跟 Titans、TTT-E2E、MoNe、Titan-Llama 没有同骨干直接比。主表是 greedy 单次分数，没有 seed 方差或置信区间；Table 12 的区间只覆盖对手复现核对。LongMemEval-M 的 1.5M 全上下文还受 1.01M 上限影响。因此趋势可信，小数点后的分差不能当确定结论。

附录还有两点辅助证据：正确记忆的留出损失始终低于错误记忆和无记忆（Stage 3 为 1.62 对 1.88、2.12）；126 次写入后，前 5% 高频神经元重合率达 58.2%，随机只有 2.6%。失败例是门已经读、内容却混掉，说明容量限制不只在读时机。

## 6. 局限性

**作者自己承认的**：

- 监督的线性门依赖固定成本的前视标签，训练脆，已有失败模式。
- 单个稠密 MLP 的加性更新在数百次写入后互相干扰，限制逐字查找和容量。
- 训练规模不大；只在 4B 级模型上验证。
- 写入大量 weight embeddings 的预填开销，在短流上突出。

**我看出来的**：

- **隐形假设**：被逐出窗口的旧上下文都值得压进同一块固定大小的密集状态。LongHealth 能受益，但 QuALITY、QASPER 上 FWEM 甚至低于无文档线，细粒度事实检索不满足这个假设。
- **边界条件**：训练只覆盖最长 256 次写入、约 1M token 的 episode，每段流都从空记忆开始；长期记忆的动机是 continual learning，实验却没有跨会话保留。它更像长提示压缩器。
- **缺的对比**：没有和 Titans、TTT-E2E、MoNe、Titan-Llama 在配对 4B 设定上直接比；很多对手只在 Qwen3-4B-Instruct-2507 上跑。$\mathcal O(N)$ 压缩器在短文档上更强，论文也没把上限输在哪里讲清。
- **实验没报的**：主结果没有多次运行的方差、置信区间或显著性；空记忆的 IFEval 还低 0.9。Table 6 的不退化只是没看到大变化，不是等价性检验。附录 Table19 中 8K 窗口内的 BABILong QA1，FWEM 为 82.0，窗口和全上下文都是 87.0。
- **我的推断**：门在离线用未来 loss 降幅的标签训练，部署时只靠当前隐藏状态，且读入 memory token 会改变下一步分布，存在 train-test mismatch，原文没有量化。52.4M 参数、200 MiB 是每流一份，用户多时存档要另算。

生活类比：这像一本会自动把每页贴成摘要卡的笔记本。省下了桌面的空间，但纸一多会粘在一起；装订（读写头）还要另外学。

## 7. 一句话总结

**一句话**：把旧上下文写进一块独立、固定大小的神经网络便签里，模型拿不准时自己翻便签，不必改权重，也不必背着全部 KV 缓存。类比：给只能看最近八页的读书人配一本会自动整理和翻查的手写笔记本。

核心公式是把写记忆当成一次前向计算：

$$
\boxed{\;W^M\leftarrow W^M+\operatorname{FWP}\!\left(\operatorname{LM}(c_1,\ldots,c_L,e_1,\ldots,e_n)\right)\;}
$$

这里把 $W^M_1$、$W^M_2$ 的更新合写；$e_i=\operatorname{WeightProj}(w_i)$。FWP 实际输出逐神经元的 $\Delta w_i$，再按规则拆回两行：模型看旧上下文和当前记忆权重，一次吐出整个记忆 MLP 的更新。

## 8. 可复用点

我的转译：

- **接入**：把长期状态放进独立的残差 MLP，不改主模型。每个神经元的输入行、输出列拼成一个 token 投影，让冻结模型读当前权重和新输入块，再由小自注意力头输出权重增量。$W_2=0$、输出头全零，初始就等于没有记忆。
- **训练**：先重建，再续写，最后 QA 蒸馏；前两段冻结语言模型，挡住门并用固定读位置。门一开始就放开会在记忆还输出噪声时永久关门。要加 LoRA，只动 attention 和 GDN 投影，别解冻 MLP。
- **门**：在训练位置比较不读和再读 $r$ 次的后续 loss 差，除以 $r$ 再减每读成本，得 0/1 标签，用二元交叉熵学线性门。成本 $c$ 决定读得多还是省，默认 $\tau=0$；短选择题上 0.05 nats/read 会偏保守。
- **排障与预算**：同时放无记忆、错误记忆和全上下文老师三个对照，看门是否真在降 loss，而非凭格式猜。算不同写入的 top-neuron 重合度；接近随机就该减小写入深度、换稀疏存储或重置。预算按每流 52.4M / 200 MiB，但每 4K 块还要加 10,240 个 weight embeddings，预填随块数线性涨。

这套迁移像把论文的记忆模块当成可插拔档案柜：抽屉尺寸固定，读写前先看清柜里有什么，再把新文件一格格塞进去。

## 9. 我的疑问

- 表 3 的 1.5M LongMemEval-M 写着 Full context（YaRN），脚注却说 YaRN 4× 最长只能到 1.01M。它到底看到了多长，32.8 和 11.0 是否同一可见范围？原文未给细节。
- 式 11 把老师写成 $p_0(a\mid q)$，式 9 却写 $p_0(a\mid x,q)$。如果锚定项的老师真的没看 $x$，无记忆和错记忆该往哪里拉？如果仍看 $x$，就只是漏写条件。这个符号不一致会影响复现。
- 论文用 continual learning 当动机，但每段实验流都从空记忆开始，最多覆盖 256 次写入。用户隔天再来，记忆能保留吗？跨会话问题没有实验。
- 主结果都是单次 greedy 分数，没有多 seed 方差。QASPER 的 13.4 对无文档 12.8 只差 0.6，QuALITY 低 1.0；没有置信区间，不应把这点差当稳定效果。
- Table 20 用 top-5 最近词表邻项不等于后 8 个生成词，称 memory tokens 是 non-lexical。这只能说明它们不像普通词嵌入的最近邻，不能证明不可解码。
