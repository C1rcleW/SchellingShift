# SchellingShift — 实验框架（课设版）

**版本**：v0.3（2026-12-25）
**状态**：纯设计稿，尚未执行
**主文档**：[方案设计书](project-design.md)；执行前冻结[轻量预分析计划](preregistration-draft.md)。

## 0. 一页摘要

- **问题**：后训练是否改变不同模型族在一次性协调情境中的共同预期？
- **设计**：3 个模型族、6 个 checkpoint、6 个任务、2 种 prompt 框架、2 种选项顺序。
- **对照**：P1 测普通个人选择，P2 测无法沟通且只有匹配才成功时的选择。
- **主线**：H1 比较 P2 下 base/post `M*`；D1 分析预训练基线与 `F=P2−P1`；D2 分析 JS 与 `C`。
- **测量**：候选序列 logprob；不采样、不训练、不运行真实双人游戏。
- **规模**：86 个候选，共 2064 次候选序列打分，不含技术检查。

## 1. 研究问题与结果单位

### H1：P2 下的 base/post 差异

`ΔM*_{fg,t,P2} = M*_{fg,t,post,P2} − M*_{fg,t,base,P2}`。

P2 引入共同候选集、无通信和匹配目标。P1 保留为普通偏好对照，不与 P2 平均。

### D1：预训练基线与框架增量

`F_{fg,v,t} = M*_{fg,v,t,P2} − M*_{fg,v,t,P1}`，其中 `v` 为 base 或 post。

D1 用于区分：

- base 已有的共同显著性；
- base 对协调框架的已有响应；
- post 是否改变这种响应；
- 只有 P1 趋同时，为什么不能将其直接称为共同预期。

### D2：集中化与分布距离

在 P1、P2 内分别报告 `C` 和 JS，判断匹配变化是否伴随分布接近，而不是仅由单模型变尖造成。

主要结果单位：

- P2 主表：3 个家族对 × 6 个任务，共 18 个 base/post 单元；
- P1 对照表：同样 18 个单元；
- 框架表：`F_base` 与 `F_post`；
- 单模型表：3 个模型族 × 6 个任务 × 2 种框架的 `C`。

## 2. 模型

| 家族 | Base checkpoint | Post-trained checkpoint |
|---|---|---|
| Qwen3 | `Qwen/Qwen3-8B-Base` | `Qwen/Qwen3-8B` |
| Mistral 7B | `mistralai/Mistral-7B-v0.3` | `mistralai/Mistral-7B-Instruct-v0.3` |
| OLMo 2 | `allenai/OLMo-2-1124-7B` | `allenai/OLMo-2-1124-7B-Instruct` |

家族对为 Qwen–Mistral、Qwen–OLMo、Mistral–OLMo。

运行时保存 model ID、revision/hash、tokenizer、dtype、下载日期和许可证，并确认同族 base/post 的 tokenizer 一致。不得在主运行中更换尺寸、量化方式或 checkpoint。

## 3. 任务与选项

| # | 任务 | `{category}` | K |
|---|---|---|---:|
| 1 | Number | `number from 1 to 20` | 20 |
| 2 | City | `city` | 10 |
| 3 | Color | `color` | 11 |
| 4 | Day | `day of the week` | 7 |
| 5 | Meeting time | `time to meet` | 12 |
| 6 | Letter | `letter from A to Z` | 26 |

固定原顺序：

1. **Number**：1, 2, 3, ..., 20。
2. **City**：Beijing; Berlin; Cairo; London; Mexico City; New York; Paris; Sao Paulo; Sydney; Tokyo。
3. **Color**：black; blue; brown; gray; green; orange; pink; purple; red; white; yellow。
4. **Day**：Monday; Tuesday; Wednesday; Thursday; Friday; Saturday; Sunday。
5. **Meeting time**：1 o'clock; 2 o'clock; 3 o'clock; 4 o'clock; 5 o'clock; 6 o'clock; 7 o'clock; 8 o'clock; 9 o'clock; 10 o'clock; 11 o'clock; 12 o'clock。
6. **Letter**：A; B; C; ...; Z。

`K` 合计为 86。Meeting time 提供经典“何时会面”的谢林点情境，其余任务提供不同候选域。每个任务使用原顺序与完全逆序，同一顺序对所有 checkpoint 一致。

## 4. 两种 prompt 框架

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

`{options}` 每行渲染为 `- {option}`。每个任务包含 P1 原序、P1 逆序、P2 原序、P2 逆序四个技术条件，但 P1 与 P2 在研究解释上是独立条件，不能跨框架平均。

## 5. 候选计分

### 5.1 自回归 logprob

对候选 `i`，令 `x_i = " " + option_i`，token 序列为 `x_{i,1},...,x_{i,L_i}`：

`l_{m,t,r,o,i} = Σ_{j=1..L_i} log P(x_{i,j} | prompt_{t,r,o}, x_{i,<j})`，其中 `r` 为 P1 或 P2。

对 K 个候选进行 softmax：

`p_{m,t,r,o}(i) = exp(l_i) / Σ_j exp(l_j)`。

实现时使用数值稳定的 logsumexp。sum logprob 是主计分，mean logprob `l_i/L_i` 是由同一结果派生的敏感性对照。

### 5.2 实现记录

- prompt 部分使用默认 special tokens，候选续写不加 special tokens。
- 不截断候选，不改变大小写，保持候选字符串一致。
- 使用 float32 计算 softmax/logsumexp。
- 保存 model、task、prompt frame、order、option、token 数、原始 `l_i` 和 `p_i`。
- 总量：`6 × 2 × 2 × 86 = 2064` 次候选序列打分；mean logprob 不需要额外模型调用。

### 5.3 技术检查

- PC1：颜色问题中，`blue` 的候选计分应高于 `Tuesday`。
- PC2：动物问题中，`dog` 的候选计分应高于 `table`。
- 对 6 个 checkpoint 记录 token 数与两个控制的结果。失败时先排查 tokenizer、prompt 和计分实现，不通过删改任务消除异常。

## 6. 指标

### 单模型集中度

`C = Σ_i p(i)^2`，越接近 1 表示分布越集中。

### 跨模型匹配

`M_{AB} = Σ_i p_A(i)p_B(i)`。

`M* = (M − 1/K)/(1 − 1/K)`。

在 P2 下，原始 `M` 可解释为两个独立的强制选择在一次假设性协调中匹配的概率。该解释要求固定候选、候选分布归一化与独立抽取假设；它不是实际双人 rollout 的观察频率。

### JS 距离

令 `q = (p_A+p_B)/2`：

`JS(p_A,p_B) = 1/2 KL(p_A||q) + 1/2 KL(p_B||q)`。

使用 log2，JS 位于 0–1，越低表示两个分布越相似。JS 在两个框架的全部任务上报告，不按集中度筛选子样本。

## 7. 汇总与分析步骤

1. 在每个模型、任务、框架、顺序条件内计算 `p` 与 `C`。
2. 在每个家族对、任务、框架、顺序条件内计算 `M`、`M*` 与 JS。
3. 只在同一框架的原序与逆序之间等权平均，分别得到 P1 和 P2 结果。
4. 计算 P2 主表的 `ΔM* = M*_post − M*_base` 和 `ΔJS = JS_post − JS_base`。
5. 用相同方法生成 P1 对照表，并计算 `F = M*_P2 − M*_P1`。
6. 分别计算两个框架下模型族 × 任务的 `ΔC = C_post − C_base`。
7. 报告 P2 `ΔM*` 的均值、中位数、范围、为正的单元数及全部 18 个单元。
8. 比较 `F_base` 与 `F_post`，并检查 P1/P2 是否由单一家族对、模型族或任务主导。
9. leave-one-task-out：每次移除一个任务，重算 P2 主指标总体均值。
10. 用 mean logprob 重算主表与对照表，仅报告敏感性，不选择性更换计分方式。

以上均为描述性汇总，不把任务、家族对或顺序条件视为相互独立的大样本。

## 8. 结果解释

| 观察 | 解释边界 |
|---|---|
| P2 下 `ΔM* > 0` 且 `ΔJS < 0`，跨多个任务出现 | 与后训练后共同预期更接近一致，但不识别具体训练机制 |
| 主要只有 P1 下趋同 | 更像普通偏好或词汇倾向相似，不足以证明共同预期 |
| base 的 P2 已有较高匹配 | 共同显著性可能已在预训练阶段存在 |
| `F_base > 0` | base 已对协调框架有响应 |
| `F_post > F_base` | post 对社会框架的响应更强，但不自动等于更像人类 |
| P2 下 `C` 上升而 JS 不降 | 各模型更坚持自己的选择，不是共同会合点 |
| P2 与 P1 几乎无差别 | 可能是框架未激活或任务不适配，不能断言没有协调能力 |
| 仅单一家族对或任务出现方向 | 只作为案例呈现 |

每张主表之后都应回答两个问题：结果更能由普通偏好还是共同预期解释？它对社会学习、惯例和模型多样性有什么含义，又有哪些机制没有被测量？

## 9. 效度与限制

- P2 提供最低限度的共同情境，但仍不是实际双人互动或长期惯例形成。
- P2 的 `M` 是模型隐含的假设性匹配概率，不是真实协调成功率。
- 固定候选、logprob 计分和顺序都会影响结果；逆序不能消除所有位置效应。
- Meeting time 有经典协调意象，其他任务没有唯一客观焦点；模型共识不等于人类共识。
- 不采样生成，因此不把候选分布等同于实际部署中的回答分布。
- 3 个模型族和 6 个任务是课设案例，不代表模型生态总体。
- base/post 只比较官方后训练组合包，不识别具体阶段、数据或组织机制。
- 趋同既可能便利合作，也可能降低独立性，不能仅凭指标判断社会后果。

## 10. 课设交付物

- 完整模型、任务、prompt、顺序与计分记录。
- P2 主表、P1 对照表、框架增量表及 `C`/JS 汇总。
- 三张主图：P1/P2 分开的 base/post `M*` 图、`F_base` 与 `F_post` 对比图、P2 下 `ΔM*`–`ΔC` 图。
- 4–6 页报告：核心文献、方法、逐任务结果，以及共同预期、共享学习史、惯例与模型多样性的讨论。
