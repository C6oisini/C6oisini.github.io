---
title: DoC-TTT：问题后到时，原生快权重写入能否按需复用？
type: 研究提案
status: 待验证
stage: 机制诊断前：先做同一历史的四路配对
revision: v7
target_venue:
  - ICML
  - NeurIPS
  - ICLR
  - AAAI
topics:
  - Test-Time Training
tags:
  - 提案
  - 测试时训练
  - 记忆写入
  - 流式查询
created: 2026-11-16
reviewed: 2026-11-18
updated: 2026-11-29
---

## 研究问题

TTT 将历史输入写入模型的快权重。后续问题如果只能读取已经混合的快权重，就无法区分不同历史块对当前问题的贡献。DocTTT 保留历史写入块，并在查询时选择与当前问题最有用的块进行临时读出，同时让问题和生成继续沿用原生 TTT 更新。

当前实现包含两个读出选择器：

| 选择器                  | 作用                                              | 用途       |
| -------------------- | ----------------------------------------------- | -------- |
| `native`             | native-key 余弦相关性逐层 Top-K                        | LRU01 基线 |
| `next_token_utility` | native-key 候选召回后，用问题 next-token loss 的一阶梯度估计块效用 | 当前优化方案   |

当前优化方案的核心判断是，块的特征相似度只能表示相关性，不能直接表示该块是否改善当前问题的预测。查询问题本身提供了不需要答案标注的 next-token 自监督信号。这个设计参考了 TTT-NTP 将 next-token prediction 作为 test-time 训练信号的思路，也使用了 Titans 关于短期精确依赖和长期记忆分工的观点。[TTT-NTP](https://arxiv.org/abs/2606.21803) [Titans](https://arxiv.org/abs/2501.00663)

## 模型和状态

主模型是 Qwen3-4B 的 step100 TTT checkpoint，使用六个 TTT 层 `[0, 6, 12, 18, 24, 30]`。TTT 块长为 512，权重使用 BF16，KV cache 使用 K1 模式。

对每个 TTT 层 `l`，会话保存以下状态：

- 初始快权重 `W_l^0`
- 已完成历史块的原生写入增量 `Delta W_{l,j}`
- 每个历史块的 native 特征键 `K_{l,j}`
- 未完成块的原生 `h/t` 状态
- 历史 KV 前缀和当前位置
- 共享 LRU 的块 ID、最近访问时间和淘汰计数

日志只保存完整块，未满 512 token 的尾部继续由模型的原生 TTT 状态维护。原文、答案和参考答案不会进入 DocTTT 选择器。

## 写入路径

每个输入事件经过原生 TTT 前向。第 `j` 个完整块在层 `l` 产生原生增量 `Delta W_{l,j}`，并按该层步长 `eta_l` 更新快权重：

$$
W_l \leftarrow W_l + \eta_l \Delta W_{l,j}.
$$

写入事件包括用户历史信息、当前查询、工具观察和模型生成。四类事件默认都允许更新。DocTTT 只改变旧历史的查询读出，不通过选择器丢弃新事件，也不根据答案筛选写入。

## 共享 LRU

所有 TTT 层共享块成员资格和最近访问时间。新块按到达顺序加入缓存，容量超过 `C` 时淘汰最久没有被任意层选中的块。淘汰只删除可独立调节的 dense 日志和 native keys，已经写入持久快权重的贡献仍然保留。

$$
\mathcal{H}_t \subseteq \{0, \ldots, K_t-1\},
\qquad |\mathcal{H}_t| \le C.
$$

旧 LRU01 基线使用 `C=8`、每问读取 `k=4`。当前优化验证使用 `C=64`、`k=4`。LoCoMo 历史大约包含 28 到 55 个完整块，因此 `C=64` 可以保留该数据集中的完整历史。

## 查询选择

### 第一阶段：native-key 候选召回

查询问题 `q` 经过只读前向。对于每个 TTT 层，问题特征和历史块键归一化后计算相关性：

$$
r_{l,j}(q)=
\frac{1}{|Q|}\sum_{u\in Q}
\max_{v\in K_{l,j}}
\frac{\langle q_{l,u},K_{l,j,v}\rangle}
{\|q_{l,u}\|\,\|K_{l,j,v}\|}.
$$

各层的分数在块维度取均值，得到候选召回分数。当前优化方案取分数最高的 8 个候选块。native-key 只负责缩小候选集合，不直接决定最终读出。

### 第二阶段：next-token utility

先构造零读出状态。对当前持久快权重，所有历史块的读出系数设为 0，得到临时残差：

$$
R_l^{(0)} = -\eta_l\sum_j \Delta W_{l,j}.
$$

随后只在最后一个 TTT 层 `l=30` 上对问题做一次只读 forward。问题 token 自己作为 next-token 目标，计算问题片段的交叉熵：

$$
\mathcal{L}(q; R^{(0)})
= -\frac{1}{|q|}\sum_{t=1}^{|q|}
\log p_\theta(q_t\mid q_{<t}, R^{(0)}).
$$

令 `G_l` 为该 loss 对最后一层临时读出残差的梯度。对块 `j`，加入该块会令残差增加 `eta_l Delta W_{l,j}`，所以一阶 loss 降幅估计为：

$$
u_j = -\left\langle G_l,\eta_l\Delta W_{l,j}\right\rangle.
$$

`u_j` 越大，表示该历史块预计越能降低当前问题的 next-token loss。对 8 个候选按 `u_j` 降序排序，选择前 `k=4` 个块。这个估计只使用当前问题 token，不需要答案、参考答案或外部裁判。

一次梯度计算替代了逐候选完整反事实 forward。模型参数全部冻结，只有临时读出残差参与梯度计算。这样保留了 next-token utility 的目标，同时把查询开销控制在可运行范围内。

## 临时读出

选中的块使用硬 `0/1` 门控：

$$
g_j(q)=
\begin{cases}
1,&j\in\operatorname{TopK}(u,k),\\
0,&\text{otherwise}.
\end{cases}
$$

每个层使用相同的最终块集合。实际读出权重为：

$$
W_l^{\mathrm{read}}(q)=W_l^0+
\eta_l\sum_j g_j(q)\Delta W_{l,j}.
$$

实现不会把临时权重写回 BF16。持久快权重仍然是当前完整状态，读出通过 FP32 输出残差实现：

$$
R_l(q)=\eta_l\sum_j(g_j(q)-1)\Delta W_{l,j},
$$

并在对应 down projection 输出上计算：

$$
y_l=(W_l+R_l(q))h_l.
$$

这样可以保留小于 BF16 舍入间隔的读出差异。残差只在当前问题和生成期间存在，查询结束后移除。

## 查询后的原生更新

在临时读出上下文中执行问题和生成。问题和生成继续按照原生 TTT 规则产生新写入：

$$
W_l^{t+1}=W_l^t+
\eta_l\sum_j\Delta W_{l,t,j}^{\mathrm{new}}.
$$

旧块的门控不会乘到新块上。成功后提交新写入、尾部状态、KV 和位置，并触碰本轮被选中的 LRU 块。失败时恢复查询前的快权重、KV、日志、native keys、尾部状态和 LRU 状态。

## 当前运行参数

| 参数             |                           当前优化值 |
| -------------- | ------------------------------: |
| 模型             | Qwen3-4B step100 TTT checkpoint |
| TTT 层          |        `[0, 6, 12, 18, 24, 30]` |
| TTT 块长         |                             512 |
| KV 模式          |                              K1 |
| LRU 容量 `C`     |                              64 |
| 最终读取块数 `k`     |                               4 |
| native-key 候选数 |                               8 |
| utility 梯度层    |                   最后一个 TTT 层 30 |
| 读出门控           |                         硬 `0/1` |
| 读出精度           |             FP32 临时残差，持久权重 BF16 |
| 解码             |        greedy，最多 128 new tokens |
| 数据             |     LoCoMo development，固定 100 题 |

## LoCoMo 验证结果

数据使用之前冻结的 100 题子集，包含 10 段对话、5 个类别各 20 题。所有方法使用相同的 `qwen_chat` 模板、完整历史、独立 QA、BF16 和官方 LoCoMo 评分代码。可回答题 F1 是类别 1 到 4 的均值。

| 方法                  |     可回答题 F1 |        全部得分 |  平均耗时/题 |      峰值显存 |
| ------------------- | ----------: | ----------: | ------: | --------: |
| 原始 Qwen3-4B         |     0.13324 |     0.22659 |  8.15 s |         - |
| step100 直接推理        |     0.13752 |     0.23002 |  7.98 s |         - |
| In-Place TTT        |     0.13335 |     0.22668 |  9.08 s | 16.52 GiB |
| Select TTT          |     0.13736 |     0.22989 | 13.21 s | 16.52 GiB |
| DocTTT-LRU01        |     0.13545 |     0.22836 | 24.40 s | 18.41 GiB |
| **DocTTT NTP 梯度效用** | **0.13960** | **0.23168** | 36.10 s | 19.53 GiB |

NTP 梯度效用方案相对最强的 step100 直接推理基线提升 `0.002076`，即 `0.2076` 个百分点。相对旧 DocTTT-LRU01 提升 `0.004154`。100 题全部完成，没有 OOM 或 Xid79。

机器可读结果位于 `/mnt/chenfan/outputs/locomo-docttt-iter-20261129-ntp-gradient-c64-k4/iteration_summary.json`，方案记录位于同目录的 `scheme.json`。

## 资源和指标

质量指标包括 LoCoMo 可回答题 F1、全部类别得分、类别分项得分、Token F1 和 Exact Match。效率指标包括 ingest/query 平均耗时、生成 token 吞吐、峰值 allocated/reserved 显存、native key 字节数、读出残差字节数和原始日志字节数。选择器还记录 native-key 候选块、最终选中块、每个候选的一阶 utility 值、LRU 占用和淘汰数。

当前 NTP 梯度效用运行的平均查询耗时为 18.21 秒，查询生成吞吐为 2.47 token/s，平均 LRU 占用为 47.61 个块，运行中没有淘汰。耗时增加来自候选召回和一次带临时残差梯度的 next-token loss 计算。

## 三种方法对照

| 方法                 | 历史块读出                                             | 新事件写入                  |
| ------------------ | ------------------------------------------------- | ---------------------- |
| In-Place TTT       | 原生累积快权重                                           | 原生均匀写入                 |
| Select TTT         | 原生累积快权重                                           | query-conditioned 原生写入 |
| DocTTT-LRU01       | native-key 相关性硬读出                                 | 原生均匀写入                 |
| DocTTT NTP utility | native-key 候选召回加 next-token utility 选择，硬 `0/1` 读出 | 原生均匀写入                 |

## 复现入口

普通 LRU01 对比使用 `experiments/comparison/conversation.py`。NTP 迭代运行使用 `experiments/optimization/locomo_docttt_iteration.py`，每次运行创建独立数据盘目录，并写入 `scheme.json`、预测、协议、状态、迭代汇总和对比报告。

完整 LongMemEval 结果见 [LONGMEMEVAL_LRU01.md](../experiments/LONGMEMEVAL_LRU01.md)，接口见 [SESSION_API.md](SESSION_API.md)，指标定义见 [EVALUATION_METRICS.md](../experiments/EVALUATION_METRICS.md)，代码结构见 [CODE_STRUCTURE.md](../CODE_STRUCTURE.md)。

## 复现边界

In-Place TTT 和 Select TTT 的推理路径已在同一 checkpoint 上完成对比，但本地 checkpoint 使用 step100 短序列训练配置，不能视为原论文长上下文 continual-training curriculum 的完整复现。LoCoMo 结果是本项目固定数据和协议下的五方法对比，RULER 仍需单独注明当前覆盖的上下文长度范围。
