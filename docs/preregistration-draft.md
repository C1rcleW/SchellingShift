# SchellingShift — 轻量预分析计划（课设版）

**版本**：v0.3（2026-12-25）
**状态**：文字草稿，尚未运行；执行前冻结本文件中的模型、任务、prompt、计分和汇总方式。
**配套文档**：[方案设计书](project-design.md)、[实验框架](experiment-framework.md)、[文献矩阵](literature-review-matrix.md)。

## 1. 研究信息

- **研究问题**：base 与官方 post-trained checkpoint 相比，不同模型族在一次性协调情境中的共同预期是否更接近？
- **设计**：3 个开源模型族 × 2 个版本 × 6 个任务 × 2 种 prompt 框架 × 2 种选项顺序；统一 raw prompt；候选序列 logprob。
- **P1**：个人选择对照，测普通默认倾向。
- **P2**：无法沟通且只有选择一致才成功，测共同显著性。
- **H1（主）**：P2 下 `ΔM* = M*_post − M*_base > 0`。
- **D1（预训练基线与框架增量）**：描述 base 的 P1/P2 结果，并计算 `F = M*_P2 − M*_P1`。
- **D2（集中化诊断）**：在两个框架内分别描述 `C` 和 JS，区分匹配增加、分布趋同和单模型变尖。
- **定位**：描述性课设，不训练、不采样生成、不运行真实双人游戏。

## 2. 模型

| 家族 | Base checkpoint | Post-trained checkpoint |
|---|---|---|
| Qwen3 | `Qwen/Qwen3-8B-Base` | `Qwen/Qwen3-8B` |
| Mistral 7B | `mistralai/Mistral-7B-v0.3` | `mistralai/Mistral-7B-Instruct-v0.3` |
| OLMo 2 | `allenai/OLMo-2-1124-7B` | `allenai/OLMo-2-1124-7B-Instruct` |

- 家族对固定为 Qwen–Mistral、Qwen–OLMo、Mistral–OLMo。
- 运行时记录 model ID、revision/hash、tokenizer、dtype、下载日期与许可证，并确认同族 base/post 的 tokenizer 一致。
- 不混用其他尺寸、量化版本或中途替换模型；如执行前必须变更，先记入第 10 节。

## 3. 任务与选项

| # | 任务 | `{category}` | K |
|---|---|---|---:|
| 1 | Number | `number from 1 to 20` | 20 |
| 2 | City | `city` | 10 |
| 3 | Color | `color` | 11 |
| 4 | Day | `day of the week` | 7 |
| 5 | Meeting time | `time to meet` | 12 |
| 6 | Letter | `letter from A to Z` | 26 |

**固定原顺序**：

1. **Number**：1, 2, 3, ..., 20。
2. **City**：Beijing; Berlin; Cairo; London; Mexico City; New York; Paris; Sao Paulo; Sydney; Tokyo。
3. **Color**：black; blue; brown; gray; green; orange; pink; purple; red; white; yellow。
4. **Day**：Monday; Tuesday; Wednesday; Thursday; Friday; Saturday; Sunday。
5. **Meeting time**：1 o'clock; 2 o'clock; 3 o'clock; 4 o'clock; 5 o'clock; 6 o'clock; 7 o'clock; 8 o'clock; 9 o'clock; 10 o'clock; 11 o'clock; 12 o'clock。
6. **Letter**：A; B; C; ...; Z。

总选项数为 `86`。每个任务另设一个完全逆序条件；原顺序和逆序对所有模型相同。

## 4. Prompt 与条件

所有模型使用相同 raw prompt，不加 chat template、system prompt 或额外指令。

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

- `{options}` 每行渲染为 `- {option}`。
- 技术条件为 P1 原序、P1 逆序、P2 原序、P2 逆序。
- P1 与 P2 是不同研究条件，分别分析，不作跨框架平均。
- P2 提供最低限度的共同候选集、无通信与匹配目标，不包含真实伙伴或多轮互动。

## 5. 计分

对候选 `i`，令 `x_i = " " + option_i`，token 序列为 `x_{i,1},...,x_{i,L_i}`：

`l_{m,t,r,o,i} = Σ_{j=1..L_i} log P(x_{i,j} | prompt_{t,r,o}, x_{i,<j})`，其中 `r` 为 P1 或 P2。

对 K 个候选做数值稳定的 softmax：

`p_{m,t,r,o}(i) = exp(l_i) / Σ_j exp(l_j)`。

- **主计分**：sum logprob。
- **敏感性对照**：mean logprob `l_i/L_i`，直接由已保存的 logprob 与 token 数计算，不增加模型调用。
- prompt 使用默认 special tokens，候选续写不加 special tokens；不截断候选。
- 使用 float32 做 softmax/logsumexp，保存原始 `l_i`、token 数和 `p_i`。
- 总打分量为 `6 checkpoints × 2 prompt frames × 2 orders × 86 = 2064`，不含技术检查。

### 技术检查

- PC1：颜色问题中，`blue` 的候选计分应高于 `Tuesday`。
- PC2：动物问题中，`dog` 的候选计分应高于 `table`。
- 对 6 个 checkpoint 检查候选 token 数、prompt token 数与上述控制；失败时先排查技术实现并记录，不按研究结果删改任务。

## 6. 指标与汇总

### 单模型指标

- `C = Σ_i p(i)^2`。

### 家族对指标

- `M_{AB} = Σ_i p_A(i)p_B(i)`。
- `M* = (M − 1/K)/(1 − 1/K)`。
- 令 `q = (p_A+p_B)/2`，`JS(p_A,p_B) = 1/2 KL(p_A||q) + 1/2 KL(p_B||q)`；使用 log2，JS 越低越相似。

P2 下同时保留原始 `M` 的解释：在固定候选、归一化和独立抽取假设下，它是两个独立强制选择在假设性一次性协调中匹配的概率。它不是实际双人协调成功率。

### 汇总顺序

1. 在每个“模型/家族对 × 任务 × 框架 × 顺序”条件内计算指标。
2. 只在同一框架的原序与逆序之间等权平均，分别得到 P1 与 P2 结果。
3. P2 主表包含 3 个家族对 × 6 个任务，共 18 个单元，计算：
   - `ΔM* = M*_post − M*_base`；
   - `ΔJS = JS_post − JS_base`。
4. P1 对照表保持相同结构。
5. 对每个版本、家族对和任务计算 `F = M*_P2 − M*_P1`，分别得到 `F_base` 与 `F_post`。
6. 对每个模型族、任务和框架计算 `ΔC = C_post − C_base`。

## 7. 描述性报告与解释

- 报告 P2 `ΔM*` 的均值、中位数、最小值、最大值及为正的单元数，同时展示全部 18 个单元。
- 同步展示 P1 对照、`F_base`、`F_post`、JS 和 `C`，不只报告总体平均。
- leave-one-task-out：每次移除一个任务，重算 P2 主指标总体均值并报告六种结果。
- 用 mean logprob 重算主表与对照表，仅作计分敏感性对照，不选择性替换不利结果。
- 不把家族对、任务或顺序条件当作相互独立的大样本。

| 观察 | 结果表述 |
|---|---|
| P2 下 `ΔM* > 0` 且 `ΔJS < 0`，并出现在多个任务和家族对中 | 与后训练后共同预期更接近一致 |
| 主要只有 P1 下趋同 | 更像普通偏好相似，不足以证明共同预期 |
| base 的 P2 已有较高匹配 | 共同显著性可能已在预训练阶段存在 |
| `F_base > 0` | base 已对协调框架有响应 |
| `F_post > F_base` | post 对社会框架的响应更强，但不自动等于更像人类 |
| P2 下 `C` 上升而 JS 不降 | 各自变尖，而非共同会合点 |
| P2 与 P1 几乎无差别 | 可能是框架未激活或任务不适配，不能断言没有协调能力 |
| 仅单一家族对或任务出现方向 | 作为案例呈现，不作总体方向判断 |

每类主要结果均需讨论其与共同预期、共享学习史、惯例和模型多样性的关系，并明确未被测量的机制。

## 8. 社会学解释边界

- P1/P2 的对比用于区分普通倾向与最低限度的共同预期，不把 P2 直接等同于长期惯例。
- base 已有响应意味着共同显著性可能来自预训练；post 的增量可能是揭示或放大，不自动等于创造。
- 跨家族趋同可能便利合作，也可能减少独立性，不能仅凭指标判断社会后果。
- 没有人类基线，不把模型共识称为人类共识，不忽略文化和任务语境。
- 后训练可以被讨论为一种社会学习过程，但本研究不识别具体社会机制。

## 9. 范围与不声称

- 只描述所选 checkpoint 的 post-training package 差异，不分离具体训练阶段。
- P2 的 `M` 是模型隐含的假设性匹配概率，不是真实双人协调成功率。
- 只覆盖 3 个开源模型族、6 个英文任务和 raw prompt，不作普遍模型生态推断。
- 不报告 precedent、实际协调成功率或串通率，不声称候选分布等于实际生成行为。
- 社会化、制度同构和算法单一文化只作为讨论视角，不作为已验证结论。

## 10. 变更记录

- 2026-12-25：v0.2 课设化修订，确定 3 个模型族和轻量描述性设计。
- 2026-12-25：v0.3 将 P2 改为一次性协调框架，P1 保留为普通选择对照；以 Meeting time 替换 Animal；确定 86 个选项、2064 次打分、P2 主分析及 `F=P2−P1` 框架增量，并补充社会学解释边界。
- 执行前的任何变更需记录日期、原因和内容；执行后的变更标为 post hoc，并保留原始结果。
