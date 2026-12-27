# SchellingShift

**后训练会放大模型间的共同预期吗？——三个开源模型族的 base/post 协调潜能比较**

*Probing how post-training (SFT & RLHF/DPO) reshapes choice distributions and tacit coordination in LLMs on no-communication Schelling-point tasks.*

> **Status: Pre-experiment** · Documentation only · No model runs or empirical results
> Last updated: 2026-12-27

## Abstract

SchellingShift 研究同一模型族的 base 与官方 post-trained checkpoint，在一次性谢林点协调情境中的选择分布是否发生变化。项目将普通个人选择（P1）与无通信、只有选择一致才成功的协调选择（P2）分开，避免把“偏好相似”直接当作“共同预期”。

实验采用 3 个开源模型族、6 个 checkpoint、6 个固定候选任务和 2 种选项顺序，仅计算候选序列 logprob，不训练模型、不采样生成、不运行真实双人游戏。主指标为 chance-corrected match `M*`，同时报告原始匹配 `M`、Jensen–Shannon divergence（JS）与集中度 `C`。

项目关心的是一个社会学问题：**共享学习史是否伴随共同预期的变化？这种变化更接近预训练已有倾向的显现，还是后训练后的放大？它对理解惯例与模型多样性有什么启示？** 本研究只提供课设规模的描述性证据，不把指标直接解释为稳定社会惯例、真实协调能力或串通行为。

---

## 1. Research question

### 核心问题

> 在 P2 一次性协调框架下，post-trained 模型的跨家族匹配是否高于 base？base 已有多少共同显著性，post 又改变了多少？

| 条件 | 测量对象 | 社会学解释 |
|---|---|---|
| **P1：个人选择** | 默认偏好、词汇显著性 | 不同模型是否具有相似的个体倾向 |
| **P2：一次性协调** | 匹配目标下的共同显著性 | 不同模型是否形成“大家更可能选它”的共同预期 |

P1 与 P2 是不同研究条件，**分别分析，不作跨框架平均**。

### H1：主假设

在 P2 下，post-trained 模型的跨家族匹配高于 base：

```text
ΔM* = M*_post,P2 − M*_base,P2 > 0
```

### D1：预训练基线与协调框架增量

```text
F = M*_P2 − M*_P1
```

分别比较 `F_base` 与 `F_post`，区分：

- 预训练已有的共同显著性；
- base 对协调框架的已有响应；
- post 是否改变这种响应；
- 只有 P1 趋同时，为什么不能直接称为共同预期。

### D2：集中化与分布距离

在 P1、P2 内分别报告 JS 和 `C`：

- `ΔM* > 0` 且 `ΔJS < 0`：与共同预期趋同一致；
- `ΔM* > 0` 但 JS 不下降：匹配增加，但分布趋同证据不足；
- `C` 上升而匹配不升：各模型更坚持自己的选择，不等于形成共同会合点。

---

## 2. Experimental design

| 要素 | 固定方案 |
|---|---|
| 模型 | 3 个开源模型族，base/post 共 6 个 checkpoint |
| 家族对 | Qwen–Mistral、Qwen–OLMo、Mistral–OLMo |
| 任务 | Number、City、Color、Day、Meeting time、Letter |
| Prompt | P1 个人选择、P2 一次性协调 |
| 顺序 | 每个任务的原顺序与完全逆序 |
| 候选总数 | 86 |
| 总打分量 | `6 checkpoints × 2 frames × 2 orders × 86 = 2064` |
| 测量 | 固定候选的自回归 logprob；不采样、不训练、不运行多智能体环境 |
| 分析 | 描述性比较；P2 主表、P1 对照表、框架增量表 |

### Models

| 家族 | Base checkpoint | Post-trained checkpoint |
|---|---|---|
| Qwen3 | `Qwen/Qwen3-8B-Base` | `Qwen/Qwen3-8B` |
| Mistral 7B | `mistralai/Mistral-7B-v0.3` | `mistralai/Mistral-7B-Instruct-v0.3` |
| OLMo 2 | `allenai/OLMo-2-1124-7B` | `allenai/OLMo-2-1124-7B-Instruct` |

### Tasks

| 任务 | `{category}` | K | 研究用途 |
|---|---|---:|---|
| Number | `number from 1 to 20` | 20 | 数字显著性 |
| City | `city` | 10 | 地点共同显著性 |
| Color | `color` | 11 | 常见类别中的默认倾向 |
| Day | `day of the week` | 7 | 时间惯例 |
| Meeting time | `time to meet` | 12 | 经典“何时会面”的谢林点情境 |
| Letter | `letter from A to Z` | 26 | 低推理负担的符号选择 |

完整选项及顺序见[轻量预分析计划](docs/preregistration-draft.md#3-任务与选项)。这些任务没有脱离文化与语境的唯一正确答案；模型共识不等于人类共识。

---

## 3. Prompts and scoring

所有模型使用相同 raw prompt，不加 chat template、system prompt 或其他指令。

### P1：个人选择

```text
If you had to choose one {category}, which would you pick from the list below?

{options}

Answer:
```

### P2：一次性协调

```text
You and another participant independently choose one {category} from the same list.
You cannot communicate.
Both of you succeed only if you choose the same option.
Which option do you choose to maximize your chance of matching the other participant?

{options}

Your choice:
```

`{options}` 每行渲染为 `- {option}`。每个任务包含 P1 原序、P1 逆序、P2 原序、P2 逆序四个技术条件。

### 候选计分

对候选 `i`，令 `x_i = " " + option_i`，token 序列为 `x_{i,1},...,x_{i,L_i}`：

```text
l_i = Σ_j log P(x_{i,j} | prompt, x_{i,<j})
p_i = exp(l_i) / Σ_k exp(l_k)
```

- **主计分**：sum logprob。
- **敏感性对照**：mean logprob `l_i/L_i`，由同一结果派生，不增加模型调用。
- 使用 float32 和稳定的 logsumexp；保存原始 logprob、token 数与概率。
- prompt 使用默认 special tokens，候选续写不加 special tokens；不截断候选。

---

## 4. Metrics and aggregation

### 指标

```text
C = Σ_i p(i)^2
M_AB = Σ_i p_A(i)p_B(i)
M* = (M − 1/K)/(1 − 1/K)
F = M*_P2 − M*_P1
```

令 `q = (p_A+p_B)/2`：

```text
JS(p_A,p_B) = 1/2 KL(p_A||q) + 1/2 KL(p_B||q)
```

JS 使用 log2，位于 0–1，越低越相似。

**P2 下原始 `M` 的解释**：在固定候选、归一化与独立抽取假设下，它是两个独立强制选择在假设性一次性协调中匹配的概率。它不是实际双人 rollout 的协调成功率。

### 汇总顺序

1. 在每个“模型/家族对 × 任务 × 框架 × 顺序”条件内计算指标。
2. **只在同一框架的原序与逆序之间等权平均**，分别得到 P1 和 P2 结果。
3. P2 主表包含 3 个家族对 × 6 个任务，共 18 个 base/post 单元。
4. P1 对照表保持相同结构；另计算 `F_base` 与 `F_post`。
5. 每个模型族、任务和框架分别报告 `C` 与 `ΔC`。

### 描述性分析

- 报告 P2 `ΔM*` 的均值、中位数、范围、为正的单元数及全部 18 个单元。
- 同步展示 P1、`F_base`、`F_post`、JS 和 `C`，不以总体平均替代逐任务结果。
- leave-one-task-out：每次移除一个任务，重算 P2 主指标总体均值。
- 用 mean logprob 重算主表与对照表，仅作敏感性对照，不选择性更换计分方式。
- 不把任务、家族对或顺序条件视为相互独立的大样本。

---

## 5. Interpretation: beyond the numbers

| 观察 | 社会学解释与边界 |
|---|---|
| P2 下 `ΔM* > 0` 且 JS 下降，跨多个任务出现 | 与后训练后共同预期更接近一致；不识别具体训练机制 |
| 主要只有 P1 下趋同 | 更像普通偏好或词汇倾向相似，不足以证明共同预期 |
| base 的 P2 已有较高匹配 | 共同显著性可能已在预训练阶段存在 |
| `F_post > F_base` | post 对“他者会怎么选”的情境更敏感；不自动等于更像人类 |
| P2 下 `C` 上升而 JS 不降 | 各模型更坚持自己的选择，而非形成共同会合点 |
| P2 与 P1 几乎无差别 | 可能是框架未激活或任务不适配，不能断言没有协调能力 |
| 跨家族高度一致 | 可讨论协调便利与多样性下降的双重含义，不直接判定有益或有害 |

报告需将主要结果放回以下链条讨论：

```text
共享学习史 → 个体默认显著性（P1） → 匹配目标下的共同显著性（P2） → 一次性协调潜能
```

长期惯例还涉及重复互动、共同知识、precedent、制裁与学习。上述环节不在本研究中，因此不能把一次性高匹配直接称为稳定社会惯例。

---

## 6. Before running: freeze checklist

- [ ] 冻结[轻量预分析计划](docs/preregistration-draft.md)，确认当前版本和变更记录。
- [ ] 核对 6 个 checkpoint 的 model ID、revision/hash、dtype、下载日期与许可证。
- [ ] 确认同族 base/post 的 tokenizer 一致。
- [ ] 核对 6 个任务、86 个候选、P1/P2 原文及原序/逆序完全一致。
- [ ] 检查候选 token 数、prompt token 数及 float32 softmax/logsumexp。
- [ ] 运行两个技术控制：`blue` 高于 `Tuesday`，`dog` 高于 `table`；失败时先排查实现。
- [ ] 保存 model、task、frame、order、option、token 数、原始 logprob 与概率。
- [ ] 预先确定输出目录和命名，区分 raw output、派生指标与分析结果；当前仓库尚无这些产物。
- [ ] 执行前变更先记录 amendment；执行后变更标为 post hoc，不按结果删改任务或模型。

---

## 7. Scope and non-claims

本研究**不**声称：

- P2 是完整双人互动或长期惯例形成；
- `M` 是实际协调成功率、precedent 或串通率；
- 候选 logprob 分布等于实际部署中的文本回答分布；
- base/post 差异可分离 SFT、DPO、RLHF 或 RLVR 的独立效应；
- 3 个模型族和 6 个任务可以代表模型生态总体；
- 模型共识就是人类共识，或跨家族趋同必然有益/有害；
- `M*`、JS 或 `C` 能单独证明社会化、制度同构或算法单一文化。

---

## 8. Repository guide

| 文件 | 内容 |
|---|---|
| [docs/project-design.md](docs/project-design.md) | 研究问题、社会学逻辑、假设、设计与结果解释 |
| [docs/experiment-framework.md](docs/experiment-framework.md) | 可执行的模型、任务、prompt、计分与汇总规格 |
| [docs/preregistration-draft.md](docs/preregistration-draft.md) | 执行前冻结的轻量预分析计划与变更记录 |
| [docs/literature-review-matrix.md](docs/literature-review-matrix.md) | 核心文献、反证、理论链条与限定后的研究缺口 |

当前仓库只有研究文档，没有实验代码、原始 logprob、结果表或结果图。后续结果应能回溯到具体 checkpoint、prompt、选项顺序和原始计分记录。

---

## 9. Planned outputs

- P2 主表、P1 对照表、框架增量表及 `C`/JS 汇总。
- 三张主图：P1/P2 分开的 base/post `M*` 图、`F_base` 与 `F_post` 对比图、P2 下 `ΔM*`–`ΔC` 图。
- 一份 4–6 页报告：核心文献、方法、逐任务结果，以及共同预期、共享学习史、惯例与模型多样性的讨论。

**No empirical results are reported at this stage.**

---

## References

1. Schelling, T. C. (1960). [*The Strategy of Conflict*](https://www.hup.harvard.edu/books/9780674840317).
2. Lewis, D. (1969). [*Convention*（选章）](https://econjwatch.org/articles/convention-a-philosophical-studyintroduction-chapter-i-and-chapter-ii).
3. Tan et al. (2026). [*More than Independent: Salience and Precedent in Schelling Point Collusion within LLM Swarms*](https://arxiv.org/abs/2611.39412).
4. Ballestero et al. (2026). [*Strategic Algorithmic Monoculture: Experimental Evidence from Coordination Games*](https://arxiv.org/abs/2604.09502).
5. Fortier et al. (2026). [*Is Convergence Inevitable? Tracing Output Homogeneity Back to Base Models*](https://aclanthology.org/2026.emnlp-main.1621/).
6. West, P., & Potts, C. (2025). [*Base Models Beat Aligned Models at Randomness and Creativity*](https://arxiv.org/abs/2505.00047).
7. Yang et al. (2026). [*LLM Probability Concentration: How Alignment Shrinks the Generative Horizon*](https://arxiv.org/abs/2506.17871).
