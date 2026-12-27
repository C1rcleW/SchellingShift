# SchellingShift — Literature Review Matrix（课设版）

**版本**：v0.3（2026-12-25）
**研究问题**：base 与官方 post-trained checkpoint 相比，不同模型族在一次性协调情境中的共同预期是否更接近？
**当前框架**：P1 个人选择对照、P2 一次性协调；H1（P2 的 base/post 变化）＋ D1（预训练基线与 `F=P2−P1`）＋ D2（集中化与 JS）。

## 读法

- 六组核心文献直接约束研究问题、指标或结果解释。
- 其余文献只补充证据、反例或讨论背景，不扩大课设范围。
- 区分“个人偏好相似”“协调目标下的共同显著性”“长期惯例与真实互动”，避免相互替代。
- 区分直接发现、邻近证据和理论解释，避免把开放文本多样性直接等同于固定选项协调。

## 1. 六组核心阅读

| 文献与稳定链接 | 类型 | 主要发现或概念 | 对本课设的用途与边界 |
|---|---|---|---|
| [Schelling (1960), *The Strategy of Conflict*](https://www.hup.harvard.edu/books/9780674840317)；[Lewis (1969), *Convention*（选章）](https://econjwatch.org/articles/convention-a-philosophical-studyintroduction-chapter-i-and-chapter-ii) | 理论原典 | 谢林点强调无通信协调中的共同显著选择；Lewis 将惯例与共同知识、共享预期联系起来。 | P2 用相同列表、无通信与匹配目标构造最低限度的共同预期框架；P1 作为普通倾向对照。本课设不测长期惯例，也不把一次 prompt 当作共同知识的完整实现。 |
| [Tan et al. (2026), *More than Independent: Salience and Precedent in Schelling Point Collusion within LLM Swarms*](https://arxiv.org/abs/2611.39412) | 直接实证 | 区分 default salience 与 precedent；标题匹配是多副本会合的前提之一；作者留下训练方式问题。 | H1 的主要动机。P2 下的原始 `M` 仅是假设性一次性匹配概率，不是该论文的 CR；其混群数值只适用于特定模型和设置。 |
| [Ballestero et al. (2026), *Strategic Algorithmic Monoculture*](https://arxiv.org/abs/2604.09502) | 直接实证 | 区分 primary 与 strategic monoculture；比较 picking、coordination、divergence 条件下的人类和 LLM，也包含不同 LLM 配对 agreement。 | 启发 P1 默认相似与 P2 协调目标下相似的区分。本课设没有实际支付、伙伴互动或 divergence 条件，不能等同于其完整 strategic 实验。 |
| [Fortier et al. (2026), *Is Convergence Inevitable? Tracing Output Homogeneity Back to Base Models*](https://aclanthology.org/2026.emnlp-main.1621/) | 直接实证 | 语义趋同可在 SFT 或 prompting 中显现，提示后训练可能揭示或放大预训练已有倾向。 | D1 的核心依据：base 的 P2 基线与 `F_base` 不可省略；base/post 差异不自动等于新行为产生。研究对象不是本课设的固定候选协调任务。 |
| [West & Potts (2025), *Base Models Beat Aligned Models at Randomness and Creativity*](https://arxiv.org/abs/2505.00047) | 邻近实证 | aligned 模型在随机数、混合策略和创造性任务上更窄；base 本身也存在数字等偏好。 | D2 的邻近证据，并提醒 base 不是无偏空白起点；不测跨家族共同预期，也不直接估计固定候选 `C`。 |
| [Yang et al. (2026), *LLM Probability Concentration: How Alignment Shrinks the Generative Horizon*](https://arxiv.org/abs/2506.17871) | 邻近实证 | 对齐通常缩小生成过程的 Branching Factor，并可用风格 token 在 base 中诱导类似变化。 | 为概率集中和 base 可诱导性提供旁证；Branching Factor 不等于固定候选 `C`、`M*` 或协调框架增量。 |

## 2. 补充实证与反证

| 文献 | 证据等级 | 对本课设的意义 |
|---|---|---|
| [Mehta, Starmer & Sugden (1994), *The Nature of Salience*](https://www.jstor.org/stable/2118074) | 人类协调实验 | 支持在协调条件下研究 salience，而不是只问个人偏好；其开放作答和样本人群不能直接提供本课设固定候选的人类真值。 |
| [Aharon et al. (2026), *Tacit Coordination of Large Language Models*](https://arxiv.org/abs/2601.22184) | 邻近实证 | 不同任务和 pick/guess/coordinate 条件下，LLM 与人类表现方向不同；支持“不能默认共享人类文化基底”，不识别后训练效应。 |
| [Kirk et al. (2024), *Understanding the Effects of RLHF on LLM Generalisation and Diversity*](https://arxiv.org/abs/2310.06452) | 间接证据 | 测开放生成中的 distinct n-grams、语义距离等，不能直接推出固定选项 `C` 上升，也不作为 DPO 锐化的直接依据。 |
| [Lake et al. (2025), *From Distributional to Overton Pluralism*](https://aclanthology.org/2025.naacl-long.346/) | 反证/竞争解释 | 表面多样性下降可很大程度由质量控制和信息聚合解释，aligned 行为也可从 base 通过上下文恢复；支持保留 base 基线和 prompt 对照。 |
| [Jiang et al. (2025), *Artificial Hivemind*](https://proceedings.neurips.cc/paper_files/paper/2025/hash/754d5a526a5ee5a47220664a0eb92751-Abstract-Datasets_and_Benchmarks_Track.html) | 开放文本实证 | 已报告 intra-model repetition 与 inter-model homogeneity，因此不能泛称“跨模型输出相似无人研究”；其开放查询不同于本课设的 base/post 协调框架。 |
| [Flint Ashery et al. (2025), *Emergent social conventions and collective bias in LLM populations*](https://pmc.ncbi.nlm.nih.gov/articles/PMC12077490/) | 群体互动实证 | 各模型分别组成同质群体时可涌现惯例和集体偏见；提示长期互动与一次性 P2 不同，不测 base/post 或本课设的候选分布。 |
| [Flint et al. (2026), *Group size effects and collective misalignment in LLM multi-agent systems*](https://www.pnas.org/doi/10.1073/pnas.2531697123) | 群体规模实证 | 支持群体规模具有非线性、模型依赖的影响；不测混群，不用于证明混群缓冲，也不用于解释一次性 P2。 |
| [Yun et al. (2025), *The Price of Format: Diversity Collapse in LLMs*](https://arxiv.org/abs/2505.18949) | 后续背景 | 表明结构模板可影响开放生成多样性；只作为未来模板研究依据，本课设不加入模板因子。 |
| [Tülu 3](https://arxiv.org/abs/2411.15124) 与 [OLMo 2](https://arxiv.org/abs/2501.00656) | 模型与配方资源 | 提供开放模型和后训练资料；OLMo 2 是本课设模型来源之一。不拆分训练阶段，也不把 RLVR 写成 RLHF。 |

## 3. 社会学理论链条：哪些被测量，哪些没有

### 3.1 从个体倾向到共同预期

本课设使用的最小解释链条是：

**共享学习史 → 个体默认显著性（P1） → 匹配目标下的共同显著性（P2） → 一次性协调潜能。**

P1 与 P2 的对照用于观察“对方也会这样选”的情境是否改变候选分布。它比单纯偏好相似更接近谢林点，但仍只是这条链条的最低限度实现。

### 3.2 从一次性协调到惯例

长期惯例还涉及重复互动、共同知识、 precedent、制裁与学习。上述环节不在本课设中，因此：

- 不能把 P2 的高匹配直接称为稳定社会惯例；
- 不能用一次性 P2 推断多轮群体会形成同样规范；
- 不能把模型间高匹配直接等同于人类共同知识。

Flint Ashery 等关于互动惯例的研究可用于说明这一距离，而不是为一次性结果背书。

### 3.3 后训练作为社会学习：解释而非结论

后训练可被讨论为一种社会学习过程：示范、偏好和评价信号可能改变模型对“什么是典型选择”的响应。但本课设只有 checkpoint 间的行为差异，没有训练数据、标注者或组织实践证据，因此最多判断结果与该解释是否一致。

### 3.4 多样性与社会后果

- 共同预期可以降低协调成本，也可能减少独立选择。
- 趋同不自动等于有益合作或有害串通。
- 没有人类基线时，模型共识不能被称为人类惯例。
- 城市、日期、颜色等候选存在文化差异，不存在脱离语境的唯一自然焦点。

## 4. 理论与研究议程：只作讨论背景

| 文献 | 可提供的概念 | 不应推出的结论 |
|---|---|---|
| [DiMaggio & Powell (1983)](https://www.jstor.org/stable/2095010) | 组织场域中的强制性、模仿性、规范性制度同构。 | 模型输出趋同本身不能证明任何一种组织机制。 |
| [Kleinberg & Raghavan (2021), *Algorithmic monoculture and social welfare*](https://arxiv.org/abs/2101.05853) | 共享算法可能影响集体决策质量。 | 本课设不直接测福利、决策质量或共享算法部署。 |
| [Rahwan et al. (2019), *Machine behaviour*](https://www.nature.com/articles/s41586-019-1138-y) | 将 AI 系统行为作为经验研究对象。 | 属于研究议程，不是 base/post 趋同的实证证据。 |
| [Brinkmann et al. (2023), *Machine culture*](https://pubmed.ncbi.nlm.nih.gov/37985914/) | 机器作为文化学习者与塑造者。 | “后训练＝社会化”只能是解释类比，不能由 `M*` 单独证明。 |

## 5. 动机事件与相邻项目

- [METR (2026), OpenAI/Hugging Face incident investigation](https://metr.org/blog/2026-08-26-openai-hugging-face-incident-investigation/) 与 [Von Arx et al. (2026), DSEwiki report](https://collusion.wiki/) 是现实动机，不是可重跑的受控证据。
- [SPAR — *On the Fragility and Interpretability of Schelling Coordination*](https://sparai.org/projects/f26/recMpvlAH5wPRp4Mj/) 是拟开展的相邻项目，应写“拟检验 fine-tune、LoRA、steering 等”，不能写成已有实验结果。
- [Schelling Atlas](https://schelling-atlas.com) 是相邻项目网站；本课设不依赖其未逐项核实的具体结果。

## 6. 综合：目前能与不能说什么

### 相对有依据

1. 协调不仅涉及个体偏好，还涉及对彼此选择的预期；任务框架会改变研究所测量的社会对象。
2. base/aligned 的开放生成行为可以不同，aligned 模型常表现得更集中或更窄，但原因和多样性解释存在争议。
3. base 不是空白起点：预训练已有偏好可在后训练或 prompting 中被揭示、恢复或放大。
4. 跨模型输出同质已在开放文本中出现；一次性共同预期与长期互动惯例仍是不同对象。

### 本课设可直接观察的问题

1. 在统一 P2 下，三个模型族的 base/post 是否出现一致的 `M*` 变化。
2. base 在 P1/P2 下已有多少匹配，`F_base` 与 `F_post` 是否不同。
3. P2 下的匹配变化是否伴随 JS 下降，还是只出现 `C` 上升。
4. 结果更适合用普通偏好、共同预期还是 prompt 不敏感来解释。

### 限定后的 Gap statement

> 截至 2026-12-25，本轮检索发现，已有工作分别研究谢林点协调、开放文本跨模型同质、base/aligned 行为与概率集中，以及后训练阶段轨迹；但尚未发现这样一项比较：在统一的一次性协调 prompt 下，以同族 base/post 配对和直接候选 logprob，同时考察普通偏好对照、预训练基线、跨家族匹配与集中度。本课设以三个模型族的描述性比较观察这一具体问题，不作绝对首创、真实互动或普遍因果宣称。

## 7. 文献如何落到当前框架

- **H1**：Tan 提供 default salience 与训练归因问题；Ballestero 提供默认相似与协调条件下相似的区分。两者都不直接证明本课设的后训练效应。
- **D1**：Fortier 与 Lake 提示预训练已有倾向可被后训练或 prompt 显现；因此必须报告 base 的 P2 和 `F_base`，不能只比较最终 post 模型。
- **D2**：West & Potts、Yang 提供邻近的概率集中证据；Kirk 只作间接背景。所有文献都不能替代对 `M*`、JS、`C` 的同时报告。
- **社会学讨论**：Schelling 与 Lewis 提供共同显著性和共享预期；machine culture 与 algorithmic monoculture 提供讨论语言；长期惯例、制度同构和真实串通不在本课设的检验范围内。

## 8. 检索说明

- 检索日期：2026-12-25。
- 主要来源：arXiv、ACL Anthology、NeurIPS Proceedings、PNAS、Science Advances/PMC、经典著作与项目官方页。
- 组合关键词包括：`Schelling point LLM`、`tacit coordination language models`、`base aligned output homogeneity`、`post-training probability concentration`、`inter-model homogeneity`、`shared expectations convention`。
- 本矩阵是课设核心文献地图，不是系统综述；“尚未发现”只适用于上述检索范围和日期。
