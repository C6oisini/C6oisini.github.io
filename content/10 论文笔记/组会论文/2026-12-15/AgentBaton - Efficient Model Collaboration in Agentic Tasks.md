---
title: "AgentBaton: Efficient Model Collaboration in Agentic Tasks"
authors:
  - Junlong Li
  - Jindong Jiang
  - Yonggan Fu
  - Jiarui Yao
  - Hanrong Ye
  - Wonmin Byeon
  - Peter Belcak
  - Hao Zhang
  - Pavlo Molchanov
year: 2026
venue: arXiv 2610.35959 (2026-10-25)
url: https://arxiv.org/abs/2610.35959
status: 已读
rating: null
topics:
  - 组会论文
limitations:
  - 只支持 capable-to-efficient 一次性交接
  - 假设单条轨迹足以判定交接点，未建模不确定性
  - 依赖结构化工具日志，换 harness 或格式需重训
  - 要求 capable 已产出可验证产物，只适合长任务
tags:
  - 论文
created: 2026-12-14
updated: 2026-12-14
---

> 一句话：先让强模型干到能接手，再让便宜模型收尾，省钱还不掉分。

## 0. 读之前你需要知道

**术语卡**

- **模型交接（handoff）**：一个模型停手，另一个模型接过同一条任务。生活类比：接力赛交棒，不是每跑一步都换人。
- **capable model / efficient model**：前者更强也更贵，后者更便宜，但单独做任务常会掉 accuracy。生活类比：老师傅和学徒；学徒便宜，但关键步骤要先由老师傅铺好。
- **capable-to-efficient / efficient-to-capable**：两种交接方向，强模型先做再交班，或便宜模型先做再上交。生活类比：先画图纸再刷墙，和先打样再请工程师定稿，是两种接力顺序。
- **in-context transfer / logfile transfer**：交班时把前史直接放进新模型的 context，或写进环境里的日志让新模型自己查。生活类比：把会议全程录音交给新人，或留一本按时间编号的工作日志。
- **handoff progress**：交接点相对源模型完整基线轨迹的进度；0% 是接收模型单独做。生活类比：按赛程进度，在 30% 还是 75% 处交棒。
- **accuracy / API cost**：成功率（%），越高越好；每条任务平均 API 花费（USD），越低越好。生活类比：做对几道题，以及做完这套题花了多少电费。
- **reasoning effort**：同一模型可调的思考预算档位，本文出现 low、medium、high、xhigh、max。生活类比：考试时允许多打几遍草稿。
- **agent harness**：把模型、工具调用和环境反馈接成循环的外壳。生活类比：给工人配的工位和工具箱。本文用 mini-SWE-agent v2.4.0。
- **AgentBaton**：本文的轻量检测器，每轮读执行历史，判断是否到了可交接点。生活类比：站在场边看节奏、决定何时递棒的人。
- **turn**：一次 assistant 发出一个或多个 tool call、再收到 tool response 的交互。生活类比：打一通电话问清楚，再决定下一步。
- **routing**：按请求或 turn 预先选模型。生活类比：进医院先分诊。本文对照 query-level routing 与 per-turn routing（MTRouter）。
- **agent（智能体）**：模型在循环里做动作、读工具反馈、再修正。生活类比：会自己下单、催快递、看物流的办事员。
- **context（上下文）**：模型当前能看到的指令、历史消息和工具输出。生活类比：桌上摊开的全部材料，超出桌子就得收起来。
- **workspace（工作区）**：任务环境里共享的文件与产物。生活类比：两个人共用的工作台。
- **trajectory（执行轨迹）**：一次任务的 turns、动作和反馈的完整记录。生活类比：行车记录仪。
- **chain-of-thought（思维链）**：模型写出的中间推理。生活类比：解题时留在卷子边上的草稿。
- **prompt-based handoff**：把交接条件写进提示，让执行模型自己决定何时交班。生活类比：让司机自己决定何时交钥匙。
- **token**：模型读写时计数的文本单位。生活类比：作文格子里的字格。
- **rollout**：一次完整的执行尝试。生活类比：同一道题的一次完整作答。
- **checkpoint（检查点）**：源模型基线轨迹中被选来重放和接管的某一轮状态。生活类比：游戏存档。
- **capable-only / efficient-only**：只让 capable model 或只让 efficient model 从头做到尾的单模型对照。生活类比：全请老师傅做，或全交给学徒做。

**它站在谁肩上**

- 请求级路由和级联（2023–2025）：FrugalGPT、RouteLLM、RouterDC 按初始请求选模型。对长时任务不够，因为动作会改 workspace，真实能力需求随反馈变化，初始描述定不下来。
- 多轮路由与编排（2026）：MTRouter 用交互历史做 turn-level routing，Router-R1、ToolOrchestra 等做多轮编排。它们仍偏向每轮选模型；作者认为频繁切换会放大协调与恢复开销。
- 模型 handoff（2026）：The Handoff Tax 用预定义的切换点研究方向、时机和 trajectory transfer；SWE-Router 用探索轨迹决定升级，TACIT-Switch 学小到大的永久交接。它们没有本文这种在线学习何时进行 capable-to-efficient 交接的检测器。

## 1. 动机

冬天修全屋暖气，老师傅先查管道、换阀门、找出漏点，把最难的一段做完；剩下几个散热片放水试压，徒弟照着师傅留下的记号就能干。全程只请老师傅来一次，徒弟从早上干到完工。

**以前怎么做**：一种做法是让 capable model 从开头做到结尾；另一种是 query-level routing，看完初始任务就选一个模型或一条级联。也有工作按 turn 路由，每一轮重新挑模型。

**为什么不行**：capable model 可靠但贵，efficient model 便宜但单独做容易失败。长时 agent 的每一步动作都会改 workspace、产生新反馈，任务所需能力会变化，开头的一句话说不清后面该谁做。上下文全交会拉长预填充（prefill）、增加后续输入长度，还可能把前一个模型的坏假设一起交过去；全不交又会让接棒者看不懂进度。

**为什么现在能做**：便宜的高效模型已经出现，包括低档云模型和能放在本地硬件上的小开源模型，作者提到 NVIDIA DGX Spark 与 Apple Mac Studio。mini-SWE-agent 把每轮动作和工具输出记成可检查的线性历史，2B 级检测器可以在每轮后跑一次；我的推断：这两点让每轮看一眼再决定变得负担得起。

## 2. 贡献

这三条像一家小店的排班实验：先证明何时换人更省，再装一个看进度的报时器，最后和老师傅全包、逐单派工的账本对照。

- **把交接方向、context transfer 和任务进度拆开做受控对照**。证据：Table 1 与 Figure 3 显示 capable-to-efficient 在合适进度能保 accuracy 并大幅降 cost，反向经常掉点或省不了钱。
- **提出 AgentBaton，一个学出来的轻量交接检测器**。证据：11 个 model pairs、2 个 benchmarks 上平均降低 API cost 65.9%，accuracy 大体保持，最高比 capable-only 高 8.8 个百分点。
- **证明学出发棒时机比让模型自报、逐轮路由或固定阈值更实用**。证据：Table 2 的 prompt-based handoff 触发极不稳定；Table 4 中 AgentBaton 比 MTRouter 降 API cost 46.7–86.6%，且四格 accuracy 持平或更高。
- **把 handoff 和 reasoning effort 一起纳入成本—效果前沿**。证据：Figure 1 上 Kimi K3 high 交给 GPT-5.6 Luna 达到 79.6% / $1.60，超过单模型最高的 75.2% / $8.90。

## 3. 创新点

以前像让司机自己决定何时交班，这篇像在场边加一个专职教练：只盯进度、只喊换人，不负责开车。

- **新在哪：把交接时机从每轮路由中拆出来，做成一次性的二分类判断**。对比对象：query-level routing、MTRouter 式 per-turn routing。有用是因为交接后接收方跑到 termination，避免来回切换的协调开销；同一检测器还能跨模型对复用。
- **新在哪：用执行历史学可交接状态，而不是让执行模型自报**。对比对象：prompt-based handoff。有用是因为模型对何时该放手的反应差别很大，独立检测器每轮强制评估，Table 2 显示模型自报并不可靠。
- **新在哪：交接标签从最早可交接点扩成后续每轮的正例**。对比对象：只监督一个时刻的普通分类训练。有用是因为这样能平衡标签，并模拟前面错过了、后面还能触发的场景。
- **新在哪：把 context transfer 作为独立实验因子，和方向、进度交叉**。对比对象：只关心选哪个模型的路由工作。有用是因为同一方向换一种历史交接方式，cost 和 accuracy 都会变，作者据此给每个源模型选固定方式。

## 4. 方法

### 4.1 整体流程

```mermaid
flowchart LR
  T[Original task] --> C[capable model 做一个 turn]
  C --> H[把 action 和 tool response 追加进检测历史]
  H --> D{AgentBaton：可否交接？}
  D -->|HANDOFF_NOT_READY| C
  D -->|HANDOFF_READY| W[接收方继承 workspace]
  W --> X{选 context transfer}
  X -->|in-context transfer| I[交接前对话放进 context]
  X -->|logfile transfer| L[历史写成 .jsonl 日志]
  I --> E[efficient model 继续到 termination]
  L --> E
  E --> S[SUBMIT 或终止]
```

一句话解释这张图：capable model 先开工，AgentBaton 在每个 turn 后判一次；第一次出现 HANDOFF_READY 才把控制权交给 efficient model，之后不再切回，直到 termination。

这就是一次 handoff，不是每轮重新选模型的 per-turn routing。接收方继承同一个 workspace，历史用 in-context transfer 或 logfile transfer 接入。

![](assets/agentbaton/fig2_p3.png)

图 2：一次 handoff 与两种 context transfer 的总览。读图结论：接收方继承同一份 workspace，前史怎样进入新模型的 context 是另一个可切换的接口；无论哪种方式，它都在原环境继续做 turn 直到 SUBMIT。

### 4.2 模块拆解

**模块一：交接接口与两种 context transfer**

为什么需要：比较方向之前，必须先固定交了什么。两边共享 workspace，历史如何交付是单独变量，否则收益分不清来自方向还是信息携带方式。

怎么做：**capable-to-efficient** 是 capable model 先做若干 turns 再交给 efficient model；**efficient-to-capable** 反过来。接收方从选中 checkpoint 的 workspace 继续到 termination。一次 handoff run 的总 cost 是源模型交接前的 cost 加接收方之后的 cost。

**in-context transfer** 把交接前的完整 conversation 放进接收方 context，保留 message roles、assistant responses、tool calls 和对应的 tool outputs。源模型 response format 不同，就把可见文本与工具交互转成接收方的 chat format；源模型不公开思维链（chain-of-thought），就省略 `reasoning_content`，不补造。

**logfile transfer** 把历史写成任务环境里的 `.jsonl`，源模型每个 turn 一条 JSON 记录：turn index、原模型 response、action 列表。每个 action 记原 command 和 tool output，包括 return code、stdout、stderr。接收方开新的 agent session，拿到原始 task instruction、logfile 路径和字段说明，被要求先看最近记录，再用 `cat`、`grep`、`sed` 自己查。

代价：in-context 保留全部信息，却增加 prefill 和后续每轮输入长度，还可能把源模型的无益假设带下去；logfile 不占 context，但接收方要花 turn 去读。生活类比：一份是整场会议录音，一份是按时间编号的工作日志。

**模块二：AgentBaton 的输入、输出与训练标签**

为什么需要：作者先试了 prompt-based handoff，让 capable model 自己判断何时交班。Table 2 里 Kimi K3 在 113 题中交班 0 次，GLM-5.3 只有 6 次；GPT-5.6 Sol 虽然 113 次都交，但 accuracy 62.8% 低于 capable-only 的 68.1%，cost $3.75 也低于 capable-only 的 $5.32，仍不保证划算的 accuracy–cost trade-off。行为差异说明需要独立检测器。

怎么做：AgentBaton 从 Qwen 3.5 2B 初始化。它的输入是 multi-turn conversation，包含引导模式检测的 system instruction、原始 task、capable model 的 actions 与 tool observations，以及之前每次 handoff 决定。每轮后追加当前历史，输出一个 JSON：`{"judgement":"HANDOFF_NOT_READY"}` 或 `{"judgement":"HANDOFF_READY"}`。第一次 READY 才触发交接。

训练数据来自 SWE-rebench V2 随机采的 2,000 tasks。每题从 5 个 capable models 池里随机选 2 个不同的，各自用 mini-SWE-agent 试一遍，共 4,000 trajectories。模型池是 GPT-6 Astra、GPT-5.6 Sol、Claude Opus 5、Kimi K3、GLM-5.3；GPT-6 Astra 用 medium reasoning effort，其余用 max。Codex 回顾每条轨迹，按三条标准标最早合适点：已有实质实现、可运行原型或任务要求产物；执行、测试或检查给了真实任务反馈；剩下的事已经收窄为局部诊断、修复、验证或最终准备。证据只读任务描述和按时间排的 tool calls 与 responses，不看私有 reasoning、事后判分器（verifier）输出、最终奖励（reward）或接收方的后续结果。找不到明确交接点则标 `no_clear_handoff_point`。

标签怎么扩：若一条轨迹标在 turn h，h 之前的决策监督为 NOT_READY，h 处为 READY。h 之后的每个 turn 还各造一个正例：当前 turn 的目标设 READY，更早的决策回复全设 NOT_READY 且不计 loss。这样既平衡正负标签，也模拟前面错过了、后面仍可触发的场景。

![](assets/agentbaton/fig5_p7.png)

图 5：AgentBaton 的在线检测，执行模型与检测器各有一条增长中的消息历史。读图结论：每个 turn 只 APPEND 增量历史，检测器输出标签而不打断执行；只有 HANDOFF_READY 才转给 efficient model，后者继承 workspace 与 context 继续到 completion。

### 4.3 关键细节

- **训练预算**：从 Qwen 3.5 2B 初始化，2 epochs，最大序列长度 32K tokens；超长序列切开截断，短序列 packing。NeMo Automodel，16 张 NVIDIA H100，FSDP2，bfloat16，activation checkpointing；global batch size 16 条 packed sequence，每卡一条。AdamW，学习率 1e-5，β1 = 0.9，β2 = 0.95，ε = 1e-8，weight decay 0.1。训练总时长与单步时间原文未给。
- **上下文截断**：推理时 context 超过 32K，丢掉最旧的一半 historical turns，始终保留 system instruction 和原始 task。生活类比：开会记录太长，撕掉最早的一半，但保留议程和任务本身。
- **延迟**：在 360 次真实输入评估上，输入长度 2K–121K tokens，单张 NVIDIA H100 上 median 338 ms，p95 1.11 s。
- **另一种规模**：作者也训了 Qwen 3.5 9B 版本，但没有看到清楚提升。
- **标注粒度**：一个 turn 是一次 assistant step，含一个或多个 tool calls 及相应 responses；handoff index 和证据 index 按含工具步骤从 0 编号，并保留原 step identifier。
- **成本口径**：API cost 按每次请求报告的 token usage 与 provider 官方价格计算；可本地部署的模型按 0 cost 记。因此 65.9% 是 API 账单口径，不是本地硬件和电力口径。

## 5. 实验结果

读实验像看搬家公司报价：不只看搬了几趟，还要看哪一单是老师傅搬、哪一单是学徒搬、东西有没有损坏。

**实验设置**

- **数据集与切分**：评测用 Terminal-Bench 2.1 与 DeepSWE v1.1，前者覆盖终端工作流（软件工程、科学计算、系统管理），后者是活跃开源仓库里的长时软件工程任务，由程序化判分器（verifier）判分。检测器训练用 SWE-rebench V2 的 2,000 tasks，随机抽样；训练/验证切分、SWE-rebench V2 总任务数、独立重复实验次数原文未给。两个评测 benchmark 的总任务数原文未给，Table 2 的分母显示 DeepSWE v1.1 有 113 tasks。
- **骨干模型**：capable 侧包括 GPT-5.6 Sol、Claude Opus 5、GLM-5.3、Kimi K3、Gemini 3.8 Flash，以及作为 source 的 GPT-5.6 Luna；efficient 侧用 Qwen 3.8 27B 与 GPT-5.6 Luna。检测器从 Qwen 3.5 2B 初始化。主要分析实验把 GPT-5.6 Sol、Kimi K3、GLM-5.3 的 reasoning effort 设为 max，Qwen 3.8 27B 设为 xhigh；Table 3 新增模型的逐项 effort 原文未给。
- **训练预算**：见 4.3：2,000 tasks → 4,000 trajectories，2 epochs，16 张 H100，32K 最大序列，global batch 16 packed sequences，lr 1e-5。
- **基线**：capable-only 与 efficient-only 单模型；prompt-based handoff；固定进度（按 AgentBaton 的 mean progress 设阈值）、固定 turn（按 mean handoff turn 设阈值）的 handoff；逐轮路由 MTRouter；另有 query-level router，用 2,000 条 SWE-rebench V2 rollout 的 success labels 微调 Qwen 3.5 2B，训练集 accuracy 99.55%，却只在一个任务上选 Qwen，基本退化成 capable-only。Table 1 的两种 context transfer 与两个方向互为对照。
- **指标**：accuracy（%）、每条任务 mean recorded API cost（USD）、handoff progress（%）、handoff 次数与相对变化（%）。accuracy 越高越好，API cost 越低越好；handoff progress 只是检测到的平均进度，不是成绩。
- **推理设置**：mini-SWE-agent v2.4.0，shell 动作接口、线性历史。每个 task 两小时 timeout，每 turn 最多生成 16K 新 token。使用 provider 推荐采样参数，没有就保留 serving 默认；temperature 与 seed 原文未给。cost 按 token 用量和官方价格计，本地模型按 0 记。Table 3 主结果对 GPT-5.6 Sol 与 GPT-5.6 Luna 作源时用 logfile transfer，其余源模型用 in-context transfer；附录 C 给出两种 transfer 的完整结果。Table 6 注记说 Qwen baseline 用 1M-token context window。

**主结果表**（Table 3 的若干关键行；按同一 capable 源模型配 capable-only 基线）

| 数据集 / 任务 | 指标 | 本文 | 最强基线（capable-only，同一源模型） | 提升 |
| --- | --- | --- | --- | --- |
| DeepSWE v1.1 | accuracy（%） | 76.1（Claude Opus 5 → GPT-5.6 Luna） | 67.3（Claude Opus 5） | +8.8 pp |
| DeepSWE v1.1 | API cost（$） | 2.92 | 9.91 | −70.5% |
| DeepSWE v1.1 | accuracy（%） | 72.6（Kimi K3 → Qwen 3.8 27B） | 73.5（Kimi K3） | −1.2% 相对 |
| DeepSWE v1.1 | API cost（$） | 1.28 | 4.73 | −72.9% |
| Terminal-Bench 2.1 | accuracy（%） | 87.6（Claude Opus 5 → Qwen 3.8 27B） | 84.3（Claude Opus 5） | +3.9% 相对 |
| Terminal-Bench 2.1 | API cost（$） | 1.13 | 2.83 | −60.1% |

跨全部设置，摘要报告平均降低 API cost 65.9%，accuracy 最高提高 8.8 个百分点；并非每对都涨，22 个（model-pair, benchmark）设置里只有 12 个 accuracy 提高或相对下降不到 5%。论文 Table 3 的最强 single-model capable-only 分别是 DeepSWE 的 Kimi K3 73.5% 与 Terminal-Bench 2.1 的 GPT-5.6 Sol 87.6%；AgentBaton 的最高 accuracy 分别为 76.1% 与 87.6%，后者的 cost 是 $1.13，高于 Sol 的 $0.97。我的推断：前沿是被多个新点撑开的，不是每格都支配最强单模型。

**原文实验图**

![](assets/agentbaton/fig1_p1.png)

图 1：在 DeepSWE v1.1 上扫 reasoning effort 的 accuracy–API cost 前沿。读图结论：绿虚线在低到中成本段位于单模型曲线的左上方，说明 handoff 的收益不只在某一个固定预算。具体可见 Luna xhigh → Qwen 以约 $0.06 保住 56.6% 的 Luna 单独 accuracy（原 $0.21），而 Kimi K3 high → Luna 达 79.6% / $1.60，超过 Opus xhigh 的单模型最高 75.2% / $8.90。

**原文实验表**

![](assets/agentbaton/tab1_p4.png)

表 1：30% 与 75% checkpoint 下，两个方向 × 两种 context transfer 的 accuracy（%）/ API cost（$）。读表结论：不对称明显。efficient-to-capable 用 logfile transfer 在多数格子 accuracy 持平或更高、cost 更低；capable-to-efficient 下 GLM 与 Kimi 多数格在 in-context transfer 更好，GPT 的结果混杂，作者猜测原因是它不暴露完整 chain-of-thought。

![](assets/agentbaton/tab2_p6.png)

表 2：DeepSWE v1.1 上的 prompt-based handoff 基线。读表结论：让 capable model 自己交班不可靠，Kimi K3 为 0/113、GLM-5.3 为 6/113；GPT-5.6 Sol 113/113 都交了，但 accuracy 62.8% 低于 capable-only 的 68.1%，cost 只降到 $3.75（capable-only 为 $5.32），仍不保证划算的 accuracy–cost trade-off。

![](assets/agentbaton/tab3_p8.png)

表 3：AgentBaton 在 11 个 model pairs 与 2 个 benchmarks 上的完整结果。读表结论：检测到的平均 handoff progress 在 DeepSWE 是 26.6–41.1%、在 Terminal-Bench 是 55.6–68.9%，说明不同 benchmark 的可交接阶段不一样；cost 普遍下降，但 accuracy 有涨有跌，作者明确说 12/22 个设置是提高或相对损失小于 5%。

![](assets/agentbaton/tab4_p9.png)

表 4：与 MTRouter、fixed progress、fixed turn 的对照。读表结论：AgentBaton 相对 MTRouter 降 API cost 46.7–86.6%，四个设置的 accuracy 持平或更高；fixed progress 用了未来的源轨迹长度，仍只与 AgentBaton 接近，而 fixed turn 的 accuracy 稳定更低，说明在线看进度比只数轮数强。

![](assets/agentbaton/fig3_p5.png)

图 3：DeepSWE v1.1 上 accuracy 与 mean API cost 随 handoff progress 变化。读图结论：左两幅 efficient-to-capable 的 accuracy 随交接推迟普遍走低，很难同时省钱又保分；右两幅 capable-to-efficient 在合适阶段可贴近 capable-only 横虚线并大幅降 cost，Kimi K3 在 45% 交接为 72.57% / 相对 73.45% 省 61.5%，GPT-5.6 Sol 在 60% 交接为 67.26% / 相对 68.10% 省 47.9%，GLM-5.3 在 30% 交接为 61.1% / 省 82.4%。这张图的 (a–b) 用 logfile transfer，(c–d) 的 GLM/Kimi 用 in-context transfer、GPT 用 logfile transfer。

![](assets/agentbaton/fig4_p6.png)

图 4：三组案例：早交接 Qwen 失败，capable model 继续干一点，下一次 Qwen 成功；案例均来自 DeepSWE v1.1 与 Terminal-Bench 2.1。读图结论：可交接性不取决于过了多少 turn，而取决于 workspace 里是否已经有产物、有反馈、剩余问题是否收窄；即使执行失败也能算有效反馈。IPython 的引号路径在 45% 到 60% 之间被修好，Raman fitting 的坐标变换在 30% 到 45% 之间被验证，write-compressor 在 30% 到 45% 之间把问题定位到编码故障，最后解压出 2370 bytes。

**消融告诉我们什么**：这篇没有拆模块的消融，而是换决策方式的对照。Table 1 说明 context transfer 的优劣依方向而变；Table 2 说明 prompt 自报不够；Table 3 说明换模型对和 benchmark 后收益有方差；Table 4 把学出来的时机和逐轮路由、固定阈值比，固定进度还偷看了未来轨迹长度。Figure 3 则直接展示同一源模型不同进度交出控制权的曲线，直接说明时机重要。

**这些实验够不够支撑结论**：支持一次性 capable-to-efficient 交接值得做，但边界没收干净。评测只有两个 benchmark，Terminal-Bench 2.1 上作者自己说结果没有 DeepSWE 一致，较晚交接也不单调提升 accuracy。模型池是当时的闭源/开放模型快照，换模型、换 harness 或工具日志格式是否还要重训，原文未给。重复次数、置信区间也原文未给；剩下 10/22 个设置的 accuracy 相对下降至少 5%，说明平均 65.9% 不能被读成每对都稳。

## 6. 局限性

这像给团队配了一位只看现场记录的调度员：记录漂亮时判断准，记录缺失或换了工具台，他就得重新学。

**作者自己承认的**：为了简单和受控分析，只研究 one-time handoff，接收方接手后不切回；作者在附录 A 说 Terminal-Bench 2.1 上结果比 DeepSWE 更不一致，晚交接也不是单调更好；context transfer 的偏好依源模型和 checkpoint，GPT-5.6 Sol 的结果混杂，作者还猜测这和不公开完整 chain-of-thought 有关。

**我看出来的**：

- **隐形假设**：交接点可以从可见的执行历史判断。标注器故意不看私有 reasoning、verifier 输出和最终 reward，如果决定成败的信息只在隐藏思考里，标签就不准。
- **边界条件**：只有 capable-to-efficient 一次性交接；反向、多次切换、同档位模型之间的交接没被验证。改变 harness、日志格式或模型家族时，检测器可能失效。
- **缺的对比**：检测器的 precision、recall、校准或误触发成本原文未给；改 context 窗口、标签扩展方式、检测器规模的组件消融原文未给；本地硬件折旧与能耗成本也未计入。
- **代价口径**：可本地部署的 efficient model 按 0 cost 记，65.9% 是 API 账单的降幅，不等于部署总成本同等下降。

## 7. 一句话总结

先让 capable model 把活干到有产物、有反馈、剩下活已收窄的阶段，再让一个 2B 检测器喊交棒，efficient model 接着做到底。

生活类比：装修时老师傅做完水电、做好标记，徒弟照清单刷墙收尾；AgentBaton 是站在旁边看现场、决定何时把工作移交给徒弟的工长。

## 8. 可复用点

方法卡：[[../../../30 方法卡片/模型交接就绪检测]]。

像给交接班定制度：先测该哪个方向交，再定交什么、何时交，最后用账本验收。

- 如果我要在自己的项目里用：先按 turn 记录 action 与 tool output，再训一个只做二分类的小检测器；把选谁做和何时换人分开，别让执行模型自己决定。
- 如果刚开始验证：先用回放 checkpoint 做 30%、75% 的受控实验，看 capable-to-efficient 是否真有窗口；不要直接假定先便宜后贵也可行。
- 训练标签可以复用：给最早可交接点标 READY，之后的每轮补一个错过以后仍可触发的正例，并把前面的判断从 loss 中拿掉的思路，适合任何要求判断阈值的时机任务。
- 如果 context 爆掉：保留 system instruction 和原 task，丢最旧一半历史；生活类比：像翻掉会议记录的前半本但保留议程。
- 评估时至少同时报 capable-only、efficient-only、固定进度、固定 turn 和 per-turn router；固定进度若用了最终轨迹长度，要注明它偷看了未来。

## 9. 我的疑问

这像照着菜谱做菜：盐和火候都给了，可灶台不同、食材批次不同，还得逐项确认。

- 2,000 tasks 的训练切分、验证集、是否有任务级泄漏均原文未给；检测器训练集和两个评测 benchmark 的关系也没展开。若没有独立验证集，阈值与 epoch 怎么选？
- temperature、seed、每设置重复次数、方差或置信区间原文未给。只写 provider 推荐或 serving 默认，独立复现会卡在这。
- 360 次 latency 评估的输入分布、是否包含无 handoff 轨迹、单次 H100 的 batch 大小原文未给。
- 检测器只输入执行历史，不显式输入接收模型；Table 3 说同一 source 的 handoff progress 对两个接收模型相同。那么更换接收方时，原检测器仍最优吗？我的推断：未必，可能要对 model pair 校准。
- Codex 标注的可靠性没有报告，例如多人标注一致性、第二标注员、准确标注的下游上界；没有 false positive / false negative 数，也看不出 HANDOFF_READY 早喊一拍和晚喊一拍的代价差。
- `no_clear_handoff_point` 轨迹是否参与训练、如何参与损失、占比多少原文未给；它们可能正是最难判断的样本。
