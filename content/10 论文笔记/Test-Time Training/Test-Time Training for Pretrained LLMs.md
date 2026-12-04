---
title: "Test-Time Training for Pretrained LLMs: An Empirical Study of Limited
  Fast-Weight Utilization"
authors: []
year: 2026
venue: ICLR 2027 投稿（双盲在审，作者匿名）
url: null
status: 已读
rating: null
topics:
  - Test-Time Training
tags:
  - 论文
limitations:
  - 快权重只挂在 MLP 下投影，换写入位置未验证
  - 用 λ 等比放大更新，只改幅度不改方向
  - 把 β 选择性当查询相关性，因果链未验证
  - 把 S_OFF 的增益全归外层训练，忽略交互项
created: 2026-12-04
updated: 2026-12-04
---

> 一句话：给预训练模型一张边读边写的便签，训练完发现它几乎不用这张便签。

## 0. 读之前你需要知道

**术语卡**

- **快权重（fast weights）**：推理时会被就地改写的那些参数，改完立刻影响下一步计算，用完可以丢。生活类比：不是拿笔改教科书，是在书页上贴便利贴，读完这本就撕掉。
- **测试时训练（Test-Time Training, TTT）**：模型在推理阶段针对眼前这段输入做几步参数更新，把「读到的内容」写进参数里，而不是只存在注意力的 KV 缓存里。生活类比：考场上允许你把刚看的参考书写进草稿纸，草稿纸就是参数。
- **In-Place TTT**：不加新层，直接把模型已有的某个权重矩阵（这里是门控 MLP 的下投影）当快权重用。生活类比：不新买一本笔记本，直接在现成账本的空白行上写。
- **分块（chunk）**：把长文按固定长度切段，每段做一次「先读后写」，段内用当前权重算输出，段末更新权重。本文固定 4,096 token 一块。
- **门控 MLP 与下投影**：Transformer 每层里那个两倍宽的中间层，两条支路相乘过一个 SiLU 再压回原维度；压回去的那个矩阵叫下投影（down-projection, $W_{down}$）。生活类比：厨房里备菜台很宽（$d_{ff}$），出菜口只有一个盘子宽（$d_{model}$），下投影就是那个出菜口。
- **写入门（write gate, $\beta$）与衰减门（decay gate, $\alpha$）**：前者给每个 token 一个 0 到 1 的写入强度，后者让旧内容按比例衰减。生活类比：写笔记时决定这句话值不值得记、以及旧笔记要不要擦淡一点。
- **持续预训练（continued pretraining, CPT）**：在已有模型上接着用长文本做下一词预测，不改架构。本文的对照组 standard-CPT 就是「同样的语料、同样的课程，但不做推理时更新」。
- **长上下文检索与能力题**：RULER 这类是「在一长串文本里找针」，考的是能不能定位；MMLU、ARC-Challenge 这类是「知识还在不在」，考的是原有本事有没有被写坏。

**它站在谁肩上**

- fast weights（Ba et al., 2016）：提出「慢权重学通识、快权重记当下」的两套权重设想，但当年没有可扩展的写法。
- TTT（Sun et al., 2020）：把「用当前输入做几步自监督更新」变成一种合法的推理机制，主要针对分布偏移。
- TTT layers / Titans（Sun et al., 2024；Behrouz et al., 2026）：把 TTT 做成一层，能长上下文，但要求从零训练。
- In-Place TTT（Feng et al., 2026）：证明可以直接拿预训练模型已有的 MLP 下投影当快权重，不用重训、能分块并行。这篇论文就建在它上面。
- DeltaNet 与 GDN（Schlag et al., 2021；Yang et al., 2024；2025b）：线性注意力的写入规则，本文把它们搬过来当六种内层规则里的三种。
- Priming（Chattopadhyay et al., 2026）：比过不同更新规则的表达力，但那次比较是在从头训练的循环模型里做的，不是在预训练 LLM 上。

## 1. 动机

你在图书馆借了一本很厚的书。不能在书上写字，只能贴便利贴。便利贴有用，但有两个麻烦：一是贴多了会把原文盖住，二是你还得决定哪些句子值得贴。

**以前怎么做**：让模型读长文，基本靠注意力窗口和 KV 缓存。窗口开到 128K 就差不多到顶，再长就要靠检索、压缩、分块摘要这些外挂。

**为什么不行**：外挂都在模型外面，模型自己不会因为「读过」而改变。TTT 的想法是让模型把读到的东西写进参数，记忆随上下文增长而不占窗口。但预训练模型的参数不是空白纸，它已经写满了有用的东西。你往里写新内容，就是在覆盖旧内容。

**为什么现在能做**：In-Place TTT 已经证明这件事在工程上可行——不加层、不改架构、能分块并行，还能直接接在预训练模型后面继续训。于是问题从「能不能写」变成了「写了到底有没有用」。而这个问题必须有一个足够强的对照组才问得出来：本文的 standard-CPT 用同样的 23B + 17B token 长文接着训，Qwen3-4B 在 RULER 128K 上从 51.2 涨到 69.3，涨了 18.1 分。基线这么强，TTT 再多给的那一点点才有讨论价值。

## 2. 贡献

这一节的四条结论像给改装车做马力机测试：不只报总马力，还要分别量出引擎和涡轮各出了多少力。

- **把「TTT 的增益」拆成两半，并证明推理时写入那一半很小**。证据：同一个模型开/关推理时更新（TTT-ON 对 TTT-OFF），六个变体在 RULER 上的差多数落在 ±1 分内；64K 上 Frobenius 与 Frobenius+β 相对 standard-CPT 是 +0.6 / +0.7，而开关自身只贡献 −0.2 / −0.4。
- **找到外层训练抑制写入的机制，而且不同规则用的手段不同**。证据：相对 MLP 输出变化从 0.22 掉到 0.06；Frobenius 靠压小 $\|V\|$，预测误差类规则靠让 $V$ 长大到接近 $O$ 的尺度，带门控的再额外压 $\beta$。
- **用放大系数证明抑制是为了保住预训练能力**。证据：把更新放大到 5 倍，预测误差类规则的 RULER 64K 检索几乎不掉，但 MMLU / ARC-Challenge / HellaSwag / PIQA 的均分从约 63 掉到 49 附近（GDN）与 55 附近（GDN-Residual）。
- **把外层带来的收益定位到 Transformer 自己的行为变化上**。证据：换成查询感知的 QCQ 提示后，128K 上的 TTT-Benefit 从 −1.2 回到 +0.4，TTT-Effect 仍只有 −0.1；同时 TTT-OFF 对针的注意力比 standard-CPT 高 3.9%（全层平均），写入门的选择性 $P99(\beta)/median(\beta)$ 从 1.14 升到 1.29。

## 3. 创新点

这四条的共同点是先分清谁出了力、再谈改造——像查账，不是拍脑袋加预算。

- **把「增益来自哪」做成一个可测的减法**。对比对象：以往 TTT 论文只报 TTT-ON 的总分，把相对基线的全部提升都算给推理时更新。有用是因为：它把「训练把模型改好了」这个混杂因素摘出来，剩下的才是机制本身的贡献。
- **在预训练 LLM 上横向比六种内层规则**。对比对象：In-Place TTT 只做了 Frobenius 一种；Priming 在从头训练的 SSM 上比过规则表达力。有用是因为：它暴露出「规则越强收益越大」这条在预训练权重上不成立——表达力最强的 GDN 在 HELMET 上反而最差（128K 时 +0.5，Delta 是 +0.8，而 standard-CPT 已经把分数抬到 55.3）。
- **用 λ 等比放大更新当反事实探针**。对比对象：只报模型自己学到的那个更新幅度，无法判断「不想写」还是「不会写」。有用是因为：λ 把「能记住」和「不破坏」拆成两条曲线，一条在 λ=5 还不掉，另一条在 λ=3 就开始掉。
- **QCQ 提示格式加注意力与门控探针**。对比对象：RULER 标准的 CQ 格式（文章在前、问题在后）。有用是因为：它证明了外层增益伴随可测的行为变化，而不只是一个分数。

## 4. 方法

### 4.1 整体流程

```mermaid
flowchart LR
  A["长文切成 4096 token 的块"] --> B["第 t 块过门控 MLP, 得到 key K_t"]
  B --> C["用当前快权重 W_t 算输出 O_t"]
  C --> D["构造写入目标 V_t"]
  D --> E["内层: W_t+1 = W_t + Δ_t"]
  E --> B
  C --> F["下一词预测损失"]
  F --> G["外层: 反传, 同时改模型本体与写入通路"]
```

这张图说的是双层循环：内层每读完一块就把这段内容写进 $W$，外层用所有块的下一词预测损失去调模型本体（包括产生 $K$、$V$ 的投影和两个门控），也就是**连「怎么写」这件事本身也在被训练**。

### 4.2 模块拆解

#### 4.2.1 把已有权重当便签

为什么需要：TTT 要有个地方存上下文，但不能为了存东西就新加一层——新层随机初始化，和已经训好的几十亿参数打架，只能从零重训。

怎么做：把每 6 层（layers 0, 6, …, 30）的门控 MLP 下投影 $W \in \mathbb{R}^{d_{ff}\times d_{model}}$ 拿来当可写矩阵。第 $t$ 块输入 $X_t \in \mathbb{R}^{c\times d_{model}}$ 过两条支路得到 key，过因果卷积加投影得到 value，再用当前权重查一遍得到输出：

$$
K_t \equiv Z_t = \phi\left(X_t W_{gate}^{\top}\right)\odot\left(X_t W_{up}^{\top}\right),\qquad V_t = \mathrm{Conv1D}(X_t)\,W_{target}^{\top},\qquad O_t = K_t W_t^{\top}
$$

先说这几个式子在算什么：把这一块的 token 变成「查询的键」$K_t$ 和「要记住的内容」$V_t$，再用矩阵里已有的东西查一遍，查出输出 $O_t$。

- $X_t$：第 $t$ 块的输入，$c\times d_{model}$，本文 $c=4096$。
- $W_{gate},W_{up}$：门控 MLP 的两条上投影，$d_{ff}\times d_{model}$，训练时冻结以外层梯度为准，形状不变。
- $\phi$：SiLU 激活；$\odot$：逐元素乘。
- $K_t$：形状 $c\times d_{ff}$，和 $W$ 的行数对齐，才能左乘。
- $\mathrm{Conv1D}$：短因果卷积，让 $V_t$ 带上邻近 token 的信息；$W_{target}$ 是新增的投影，$d_{model}\times d_{model}$。
- $V_t$：形状 $c\times d_{model}$，和 $W$ 的列数对齐。
- $W_t$：处理第 $t$ 块时的快权重，形状 $d_{ff}\times d_{model}$，等于初始权重加上前面所有块的更新。

写入用 Frobenius 内积当损失，梯度就是一个外积，所以更新是闭式的、不需要反向传播穿进去：

$$
\mathcal{L}_{F} = -\left\langle K_t W_t^{\top},\, V_t\right\rangle_F,\qquad W_{t+1} = W_t + \eta\, V_t^{\top}K_t
$$

这个式子在算：每读完一块，把「这块该记住的目标」乘「这块的键」，按学习率加权叠进矩阵。

- $\langle\cdot,\cdot\rangle_F$：两个矩阵逐元素相乘再求和，取负号表示「让 $O_t$ 和 $V_t$ 越像越好」。
- $\eta$：写入步长，本文固定 3。
- $V_t^{\top}K_t$：形状 $d_{model}\times d_{ff}$，正好和 $W$ 同形。

#### 4.2.2 六种写入规则

为什么需要：Frobenius 只要求「输出像目标」，不管「还差多少」；线性注意力那边早就发现，只写误差（delta 规则）收敛更快、容量更大。问题是这些规则是在从头训练的循环模型里验证的，搬到预训练权重上还成不成立，没人试过。

怎么做：把规则拆成三层开关——目标函数（Frobenius 还是 MSE）、有没有写入门 $\beta$、有没有衰减门 $\alpha$，组合出六个变体加一个对照组。

$$
\mathrm{Delta:}\quad W_{t+1} = W_t + \eta\left(V_t - K_t W_t^{\top}\right)^{\top}K_t
$$

$$
\mathrm{写入门:}\quad \Delta_t = \eta\sum_{i=1}^{c}\beta_{t,i}\,\delta_{t,i},\qquad \beta_t\in[0,1]^{c}
$$

$$
\mathrm{衰减门:}\quad W_{t+1} = \alpha_t W_t + \Delta_t,\qquad \alpha_t = \frac{1}{c}\sum_{i=1}^{c}\alpha_{i,t}
$$

$$
\mathrm{GDN\text{-}Residual:}\quad W_{t+1} = W_0 + \alpha_t\left(W_t - W_0\right) + \eta\left(\beta_t\odot E_t\right)^{\top}K_t
$$

先说这四个式子在算什么：Delta 只写「预测还差多少」（$E_t = V_t - K_t W_t^{\top}$ 是残差），写入门让每个 token 自己决定写多重，衰减门让旧内容按比例变淡，GDN-Residual 则只让增量变淡、让 $W_0$ 那部分原封不动。

- $E_t$：预测误差，$c\times d_{model}$。
- $\beta_{t,i}$：第 $t$ 块第 $i$ 个 token 的写入强度，标量，由该 token 的隐状态经一个线性层加 sigmoid 得到，初始化为 0.90（Frobenius+β）或 0.119（Delta+β、GDN、GDN-Residual）。
- $\delta_{t,i}$：第 $i$ 个 token 单独贡献的更新，$d_{ff}\times d_{model}$。
- $\alpha_{i,t}$：token 级衰减系数，初始 0.9975（GDN）或 0.982（GDN-Residual）。
- $W_0$：初始预训练权重；残差式保证衰减只作用在「新写上去的部分」。

原文 Table 1 把六个变体的配置和更新式列在一起，这张表是全文所有实验的索引：

![](assets/ttt-fastweight/tab1_p4.png)

表 1：所有变体都以外层下一词预测为目标；六种内层规则的差别只在目标函数、写入门、衰减门三处。

#### 4.2.3 把两个来源拆开

为什么需要：TTT-ON 的分数比原始模型高，可能有两个原因——训练把模型本体改强了，或者推理时写入真的有用。只看总分，这两件事混在一起。

怎么做：再训一条完全相同的模型，但推理时把更新关掉（TTT-OFF），于是同一个训练好的模型给你两个分数；再拿一条同语料同课程、从不做内层更新的 standard-CPT 当第三条腿。三个分数相减，就得到两个指标：

$$
\underbrace{S_{\mathrm{ON}}-S_{\mathrm{CPT}}}_{\text{TTT-Benefit}} = \underbrace{\left(S_{\mathrm{OFF}}-S_{\mathrm{CPT}}\right)}_{\text{外层训练带来的}} + \underbrace{\left(S_{\mathrm{ON}}-S_{\mathrm{OFF}}\right)}_{\text{TTT-Effect}}
$$

这个式子在算什么：把「TTT 相对普通持续预训练多出来的分」拆成「模型本体被训练改出来的分」加「推理时那张便签直接贡献的分」。

- $S_{\mathrm{ON}}$：TTT-trained 模型开更新时的准确率。
- $S_{\mathrm{OFF}}$：同一个模型关更新时的准确率。
- $S_{\mathrm{CPT}}$：standard-CPT 基线的准确率。
- 两个差值单位都是 points，正数表示更好。

#### 4.2.4 放大系数 λ 与 QCQ 提示

为什么需要：TTT-Effect 小，可能是「写了但没用」，也可能是「模型故意写得很轻」。要区分这两件事，得手动把写入量调大。

怎么做：训练完后把每个块的更新乘上 λ，$\Delta_t^{(\lambda)} = \lambda\Delta_t$，λ=1 是学到的原样，λ=0 等于关掉。另一边再换一种提示格式：RULER 标准格式是「文章在前、问题在后」（CQ），QCQ 是「问题在前、文章在中、问题再问一遍在后」，让模型带着问题去读。

- λ：标量，本文扫 0 到 5。
- CQ / QCQ：单查询（$\mathrm{RULER}(CQ)$）与查询感知（$\mathrm{RULER}(QCQ)$）两种格式。

### 4.3 关键细节

- 分块 4,096 token，样本先 padding 到块边界再 packing，保证块内 token 来自同一样本；每个新样本开始时重置快权重状态，样本之间不串味。
- 只改每 6 层的下投影（layers 0, 6, …, 30），其余参数在外层照常训练。
- 两阶段课程：Stage 1 用 32K 上下文训 11K 步（23B token），Stage 2 用 128K 上下文再训 2K 步；Stage 2 开新优化器，并把 RoPE 换成 YaRN（factor 4）。
- 优化器 AdamW，峰值学习率 $5\times10^{-6}$，余弦退火到 10%，2% warmup，权重衰减 0.1，梯度裁剪 1.0，全局 batch 64 条序列，bf16 加 FSDP2 加 gradient checkpointing，H100 80GB。
- 内层写入步长固定 3，不随训练变化。
- LLaMA-3.1-8B 只做 Stage 1（32K），用来检验结论是不是只对 Qwen 成立。

## 5. 实验结果

读这一节像看菜谱：先看用什么食材（数据）、多大的锅（骨干模型）、烧了多久（训练预算），再看成品打分。

**实验设置**

- 数据集与切分：训练语料原文只说是「一组长上下文语料」，没给名字与配比。评测用 RULER 的 13 类任务，每任务每长度 100 条样本，长度取 16K / 32K / 64K / 128K；HELMET 取 QA 与 ICL 两部分，QA 是两个 ∞BENCH 任务（∞Bench QA 用 ROUGE-L F1，∞Bench MC 用 accuracy），ICL 是 TREC-Coarse、TREC-Fine、BANKING77、CLINC150、NLU 五个分类数据集；能力保持用 MMLU、PIQA、HellaSwag、ARC-Challenge。切分方式原文未给，训练与测试如何去重也没说。
- 骨干模型：Qwen3-4B-Base 与 LLaMA-3.1-8B，只把每 6 层的 MLP 下投影当快权重，块长 4,096，写入步长 3。
- 训练预算：Stage 1 是 32K 上下文、11K 步、23B token；Stage 2 是 128K 上下文、2K 步、17B token。卡数是 H100 80GB，具体几张原文未给。
- 基线：standard-CPT，同样的语料、同样的课程，但不做内层更新；另有未训练过的原始 backbone 作参照。六个 TTT 变体就是作者自己加的消融对照。
- 指标：Perf. 是准确率；TTT-Benefit 与 TTT-Effect 按 4.2.3 的减法算，单位 points，越高越好。
- 推理设置：RULER 生成上限 64 token、exact-match；HELMET-QA 生成上限 10 token；HELMET-ICL 生成上限 20 token、substring exact match；温度原文未给；64K 对原生 32K 的模型用 YaRN factor 2。

主表只保留每个设置下最好的那个变体——即便这样，提升也很小，而且长端会翻负：

| 数据集 / 长度 | 指标 | 本文（最优变体） | 最强基线（standard-CPT） | 提升 |
| --- | --- | --- | --- | --- |
| RULER 32K | Perf. | 84.9（Frobenius+β） | 84.3 | +0.6 |
| RULER 64K | Perf. | 79.2（Frobenius+β） | 78.5 | +0.7 |
| RULER 128K | Perf. | 68.9（Frobenius） | 69.3 | −0.4 |
| HELMET 64K | Perf. | 64.4（Frobenius+β） | 61.6 | +2.8 |
| HELMET 128K | Perf. | 56.1（Delta） | 55.3 | +0.8 |
| LLaMA RULER 32K | Perf. | 90.7（Frobenius） | 90.3 | +0.4 |
| LLaMA HELMET 64K | Perf. | 52.9（Frobenius） | 54.2 | −1.3 |

真正的证据是同一行里的两个数。下面四行都是「相对基线有涨，但把同一个模型的更新关掉，分数反而更高」：

| 设置 | 变体 | TTT-Benefit | TTT-Effect |
| --- | --- | --- | --- |
| RULER 64K | Frobenius | +0.6 | −0.2 |
| RULER 64K | Frobenius+β | +0.7 | −0.4 |
| HELMET 64K | Delta | +1.3 | −0.2 |
| HELMET 128K | Delta | +0.8 | −0.6 |

**原文实验图**

![](assets/ttt-fastweight/fig1_p6.png)

图 1：外层训练在系统性地削弱写入。(a) 六个变体里五个的相对 MLP 输出变化在 11K 步内单调下降，Frobenius 从 0.22 掉到 0.06，Delta 却几乎平在 0.28；(b) $\|V\|_2$ 从 0.02 长到 0.06，说明预测误差类规则在长大 value、缩小残差；(c) 写入门均值同步下降：Frobenius+β 从左轴 0.12 掉到 0.07，Delta+β 与 GDN 走右轴从 0.9 掉到 0.6。三条曲线形状不同，说明不同规则用的是不同手段。

![](assets/ttt-fastweight/fig2_p7.png)

图 2：把更新放大到原样的 3 到 5 倍，两类能力分道扬镳。(a) 检索端很抗打：Delta+β、GDN、GDN-Residual 到 λ=5 仍守在 65 上下，而不带门控的 Frobenius 在 λ=2 掉到 64、λ=5 掉到 36，Delta 在 λ=2 就掉到 45；(b) 能力端很脆弱：同一批更新作用在一段无关的 128K 上下文之后，GDN 的均分从约 63 掉到 49 附近，GDN-Residual 好一些但只到 55 附近。两条曲线一对照，「抑制是为了不写坏」就有了直接证据。

![](assets/ttt-fastweight/fig3_p9.png)

图 3：外层训练改的是 Transformer 自己的行为。(a) 把更新关掉（TTT-OFF）之后，模型对针的注意力仍比 standard-CPT 高 3.9%，中间层最高到 8.0%——这说明增益体现在「更会看证据」上；(b) 写入门的选择性 $P99(\beta)/median(\beta)$ 一路上升，从 1.14 到 1.29（Frobenius+β 走右轴，从 1.0 到 2.1），也就是从「每句都写」变成「只挑关键句写」。

**原文实验表**

![](assets/ttt-fastweight/tab2_p5.png)

表 2：主结果。RULER 上 TTT-Benefit 在 16K 到 64K 都没到 1 分，到 128K 六个变体平均 −1.2；HELMET 上平均在 +0.9（64K）到 −0.4（16K）之间来回。更关键的是 Ben. 与 Eff. 两列几乎不相关：64K 上给分最多的 Frobenius+β（+0.7）关掉更新只掉 0.4。

![](assets/ttt-fastweight/tab3_p8.png)

表 3：换成查询感知的 QCQ 之后，128K 上的 TTT-Benefit 从 −1.2 变成 +0.4，六个变体平均由负转正；但 TTT-Effect 仍只有 −0.1。同一批模型里，QCQ 下 128K 的 standard-CPT 基线本身也从 69.3 升到 72.2，说明收益大半来自「题目问的方式」，不是来自写入。

![](assets/ttt-fastweight/tab4_p19.png)

表 4：换成 LLaMA-3.1-8B，结论不变。RULER 上 TTT-Benefit 在 ±0.5 内，HELMET 上三个变体在三个长度上全是负的；而且在这台模型上，standard-CPT 本身就把 HELMET 从 52.3 拉低到 49.9——持续预训练先扣了分，TTT 没把它补回来。

![](assets/ttt-fastweight/tab6_p20.png)

表 6：只看 Stage 1（32K，没经过 128K 长上下文阶段）就出现的现象。Delta 在 32K 拿到全文最大的正 TTT-Effect 之一（+1.4），但同长度下它的 TTT-Benefit 只有 +0.8——这条对照把「Stage 2 才出现抑制」这个猜测排除掉了。

![](assets/ttt-fastweight/tab7_p20.png)

表 7：把 HELMET 拆成 QA 与 ICL 两块。QA 上 standard-CPT 在 16K 只有 34.4，TTT 变体在 64K 能加到 +3.6；ICL 上差距小得多，128K 时全部变体都负。这两个子任务的难度差极大，混在一起的平均分会掩盖结构性差异。

**消融告诉我们什么**

- 规则消融不是单调的。表达力最强、在循环模型里最省的 GDN，在 HELMET 上最差（128K 时平均 +0.5 对比 Delta 的 +0.8）；加写入门在 32K/64K 帮 Frobenius（32K 从 −0.8 到 +0.6，64K 从 +0.6 到 +0.7），在 128K 反而更差（−0.4 → −2.4）。
- 长度消融不单调。16K 到 64K 有微弱正收益，128K 普遍翻负。如果 TTT 的卖点是「上下文越长越值」，这个形状正好反着来。
- 骨干消融有效。Qwen3-4B 的 HELMET 从 44.9 涨到 55.3（+10.4），LLaMA 反而从 52.3 掉到 49.9（−2.4）——同样的课程，8B 模型被长文 CPT 弄坏了。
- 阶段消融说明现象不是 Stage 2 才有的，Stage 1 就成立。

**这些实验够不够支撑结论**

支撑得比较硬的部分：解耦证据是同一个模型内部相减，不跨模型，混杂因素少；六个规则 × 两种骨干 × 四个长度，形状一致，不是单点噪声。

不够的部分：全文没有误差棒或方差，而多数差距小于 1 分，RULER 每档只有 100 条样本，一题就是 1 分；没有「随机噪声更新」的对照，无法区分「模型不想用」和「这段信息本来就没用」；能力保持只在 λ>1 时测，λ=1 时的能力损失没有单独列（Table 2 只报 RULER 与 HELMET）；23B + 17B token 相比主流 CPT 少一个量级，抑制曲线还在下降，看不到饱和。

## 6. 局限性

这篇论文像一间只在单个房间测过隔音的房子：测过的地方结论可靠，隔壁什么样它不知道。

**作者自己承认的**：把预训练参数变成动态记忆而不破坏它已有的计算很难；TTT-aware training 的额外收益本身不一致；结论只覆盖 In-Place TTT 这一个框架。原文的说法是 "the direct contribution of inference-time fast-weight updates remains surprisingly small"——推理时更新的直接贡献意外地小。

**我看出来的**

- 隐形假设：TTT-Effect 小就等于「写入没用」。但这批评测（找针、分类、选择题）恰好都是注意力擅长、不需要往参数里写的任务。换一个「必须写」的任务——比如几十轮之后还要记得用户上一轮改的口味——结论可能完全不同。论文第 5 节自己也发现 QCQ 下注意力变强，等于承认这些题主要靠看，不靠记。
- 边界条件：只测了 4B 与 8B、只训了 40B token、只挂了六层。模型越大、层越深，写入对原有计算的干扰方式可能不同，本文给不出外推。
- 缺的对比：没有和「把同样的算力花在更长 CPT 上」比；没有 oracle 上界（比如把答案直接写进 $W$ 看能到什么分），因此「小」到底有多小缺一个参照；也没有和 RAG 或 prompt 里直接塞检索结果比。
- 机制解释有一处跳跃：写入门的选择性上升被当成「更对准查询」的证据，但 target enrichment 只从 1.169 涨到 1.192，幅度很小；而选择性上升本身也可以解释为「模型只写自己有把握的地方」，与查询无关。

## 7. 一句话总结

买了一台高级收纳柜，结果所有东西还是塞回原来的抽屉——训练出来的模型学会了「少写」，因为它一写就碰坏原有的本事。

$$
\boxed{\;S_{\mathrm{ON}}-S_{\mathrm{CPT}} = \left(S_{\mathrm{OFF}}-S_{\mathrm{CPT}}\right) + \left(S_{\mathrm{ON}}-S_{\mathrm{OFF}}\right)\;}
$$

## 8. 可复用点

- 如果我要在自己的项目里加测试时适应（TTA）或快权重，先跑一遍 ON/OFF 对照再决定付不付推理开销：同一个 checkpoint 开/关，差不到 1 分就不要上。
- 训练 TTT 时先画 $\|\Delta O\|/\|O\|$ 随步数的曲线。如果它在快速下降，说明模型在逃离写入，此时相对 CPT 的增益多半来自语料而不是机制。
- 想保住预训练能力，用残差式衰减（只衰减增量、$W_0$ 不动），别直接衰减整个 $W$。
- 判断写入门有没有学到东西，看 $P99(\beta)/median(\beta)$ 而不是均值：均值下降可能只是整体写轻了，分位数之比上升才是变挑剔。
- 做「机制有没有用」的论文，先把增益拆成「训练改的」和「机制本身给的」，再谈贡献。

## 9. 我的疑问

这些问题不推翻主结论，但像装修完才发现没留插座：住得下去，用起来总差一处。

- Stage 2 的 token 数两处对不上：正文写 "up to 10B additional tokens"，附录写 2K 步 17B token。以哪个为准？
- TTT-OFF 到底怎么实现？是把 $\Delta_t$ 置零、还是整段跳过内层循环？前者保留了「读一遍但不写」的计算，后者连前向都省了，两者的算力账完全不同，原文没说。
- 能力评测前的无关上下文，正文说是 NarrativeQA 的 128K passage，附录说是 ∞BENCH 的 128K 上下文。这两个来源的长度分布不一样，会影响「干扰」的强度。
- 如果换成必须写入的任务（长期记忆、个性化），这批规则里会不会有一个突然变得有用？本文的结论可能只对「检索类」任务成立。
- 为什么 Qwen 的 HELMET 被 CPT 拉高 10.4 分，LLaMA 却被拉低 2.4 分？这个差异比 TTT 本身的效应还大，值得单独看。
