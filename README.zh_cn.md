# 逻辑链语言模型设计书

版本：0.5（概念设计稿）
状态：用于讨论与技术验证
项目：LCLM（Logical Chain Language Model）

## 1. 文档说明

Key/Value 是模型内部可训练参数区域，不使用外部 ANN/向量数据库作为主记忆。首阶段从零训练可控规模原型，后期按相似度增量融合或扩展逻辑区域。

当前训练路线采用两阶段策略：初期从零训练模型以验证逻辑链架构，随后通过增量训练持续完善。第一阶段优先构建可训练、可测量和可对比的原型。

本文暂把“预言模型”理解为“大语言模型”。如果“预言模型”是有意命名，后续可将名称和目标重新定义。

## 2. 核心思想

基本流程：

```text
输入问题
  -> 分词与问题编码
  -> 激活 Key 区域
  -> 选取相关 Value 区域
  -> Value 区域之间排序、通信、修正
  -> 各区域生成候选表达
  -> 全局表达器组织成自然语言答案
```

核心假设：

1. 知识不必全部存储在一个连续参数空间中，可以组织为大量相对独立的逻辑区域。
2. Key 层保存区域的表层主题、实体、关系和路由信息；Value 层保存具体事实、推导过程、语言表达能力或局部程序。
3. 一个问题通常只需要激活少量区域；激活过程应当是稀疏的。
4. 多个 Value 区域在表达前进行有限的信息交换，有助于发现互补关系、冲突和推理链。
5. 自然语言输出是“规划结果的表达”，而不是每个知识区域直接无约束地输出文本。

## 3. 设计目标与非目标

### 3.1 目标

- 建立 Key/Value 分层逻辑记忆架构。
- 支持问题到知识区域的候选激活；首阶段采用全量打分，后续再评估稀疏计算。
- 支持多个知识区域之间的协作、排序和冲突处理。
- 支持通用对话、语言生成和多步推理；知识问答作为首批可控验证任务之一。
- 提供可观测的激活路径、区域贡献和推理链。
- 能在小规模数据集上完成端到端训练和消融实验。

### 3.2 非目标

- 第一版不承诺训练百亿参数模型。
- 第一版不假设每个 Value 区域都是完全独立的神经网络。
- 第一版不把“相似度高”直接等同于“事实正确”。
- 第一版不允许区域自由生成未经验证的最终答案。
- 第一版不优先追求长上下文，而优先验证路由、协作和表达机制。

## 4. 总体架构

```text
                    +-----------------------+
                    |      输入问题 q       |
                    +-----------+-----------+
                                |
                       Tokenizer / Query Encoder
                                |
                    +-----------v-----------+
                    |       问题向量 zq      |
                    +-----------+-----------+
                                |
                +---------------v----------------+
                |       Key Router（Key 层）     |
                | 全量 Key 打分 + FNN排序（初期）      |
                +---------------+----------------+
                                |
                         Top-K Key 区域
                                |
                +---------------v----------------+
                |       Value Activator           |
                |  读取细节、关系、证据和技能状态    |
                +---------------+----------------+
                                |
                       N 个候选 Value 区域
                                |
                +---------------v----------------+
                |       Collaboration Graph       |
                |  排序、消息传递、冲突检测、重排     |
                +---------------+----------------+
                                |
                     推理计划 / 结构化中间结果
                                |
                +---------------v----------------+
                |       Expression Planner         |
                |  组织段落、句子和论元结构           |
                +---------------+----------------+
                                |
                +---------------v----------------+
                |       Surface Generator          |
                |  生成自然语言、校验并输出           |
                +----------------------------------+
```

系统由六个主要模块组成：

1. Query Encoder：把输入问题编码为一个或多个查询向量。
2. Key Router：在 Key 层计算相关性，选择候选区域。
3. Value Activator：从候选 Key 映射到具体 Value 内容。
4. Collaboration Graph：让激活区域交换受限信息并重新排序。
5. Expression Planner：把推理结果转成语言结构计划。
6. Surface Generator：根据结构计划生成自然语言文本。

## 5. 记忆单元设计

### 5.1 Logic Region

一个逻辑区域是模型的基本知识和能力单元，建议包含：

```text
Region {
  region_id: 唯一标识
  key_parameters: Key 层的可训练参数切片/向量
  key_features: 语义、几何、位置及物理特征向量
  value_parameters: Value 层的可训练参数切片/状态
  value_features: 与 Key 对齐的细节及几何/物理特征向量
  skills: 可选的工具/操作能力描述（执行策略待定）
  dependencies: 依赖的其它区域
  constraints: 适用条件和禁止推断条件
  confidence: 模型估计的区域置信度
  version: 版本号
}
```

一个区域不应无限膨胀。语料先按自然段落和语义逻辑切分，再聚类为区域；同一语义可在不同 Key 子空间形成多个路由入口。重复语义在训练样本/聚类阶段去重。矛盾内容不直接覆盖旧参数，而作为不同条件、来源或时间的区域分别学习。增量内容按相似度与已有区域融合，或新增区域；区域容量按相似性动态扩容。增量更新需记录区域版本并评估旧任务，降低遗忘风险。相似度阈值、具体扩容策略仍需实验确定。

### 5.2 Key 层

Key 层负责“找到可能有用的区域”，不负责完整回答。Key 可以包含四类信息：

- 主题 Key：例如“牛顿第二定律”“合同解除”。
- 实体 Key：人物、地点、组织、对象。
- 关系 Key：因果、包含、时间、比较、条件。
- 任务 Key：解释、计算、分类、翻译、写作。

每个区域可以有多个 Key 向量，以覆盖同一知识在不同问法下的表达。

基础相关性函数：

```text
s(q, k) = cosine(Wq q, Wk k) + b_type + b_graph + b_context
```

其中：

- `q` 是问题编码。
- `k` 是 Key 向量。
- `b_type` 是 Key 类型偏置。
- `b_graph` 是知识图关系偏置。
- `b_context` 是上下文条件偏置。

候选选择：对模型内部 Key 参数全量计算相关性，并由 FNN/MLP 路由器排序；不建立外部 ANN 索引。第一阶段不做高效寻址或稀疏计算。`TopN=50` 是 Key 候选上限，算法自主决定实际激活数。

### 5.3 Value 层

Value 层是模型内部的可训练参数区域，保存回答所需的细节与表达能力。几何/物理信息以向量编码并作用于 Value 区域。程序/工具调用是可选能力，但其执行边界尚未完成设计，不应据此推断可以无约束执行任意代码。内部状态可包含：

1. 神经参数：区域内部的可训练权重或隐状态。
2. 语义表示：段落语义、关系、条件及几何/物理特征的内部表示。
3. 操作能力：由模型发起的可选工具/程序能力，安全策略待确认。

Value 不必等同于一段自然语言。建议内部使用结构化表示：

```text
Value {
  value_id: 唯一标识
  claims: [主语, 谓语, 宾语, 条件]
  evidence: [证据引用]
  latent_state: 隐向量
  answer_fragments: 可表达片段
  operations: 可选的程序操作
  confidence: 置信度
  timestamp: 时间信息
}
```

## 6. 问题编码

输入可以是单轮问题，也可以是对话上下文：

```text
x = [system, history, user_query]
```

Query Encoder 输出：

```text
zq = {semantic_vector, entities, intents, constraints, decomposition}
```

建议第一版使用小型 Transformer 或双向编码器作为 Query Encoder，因为它能快速验证路由机制。后续可以替换为专门的逻辑编码器。

问题分解不是强制步骤，但对于多跳问题应生成子问题：

```text
q -> [q1, q2, ..., qt]
```

每个子问题可以激活不同的 Key 区域，最后通过共享变量或依赖边合并结果。

## 7. Key 激活与深层关联

### 7.1 内部参数路由

第一阶段不构建外部 ANN 索引。路由器直接根据问题表示与模型内部 Key 参数计算相关性：

```text
r_i = Router(zq, key_i, context, graph_features)
A = TopK(r_i, K)
```

`i` 表示内部逻辑区域参数槽位。第一阶段暂不实现高效寻址或稀疏计算，对内部 Key 区域直接打分和排序，因此候选规模受设备和算力限制。后续根据实测结果再决定是否优化寻址与稀疏计算。

### 7.2 FNN 的使用边界

idea.md 中提出可以参考 FNN 找到深层关联。这里将 FNN 理解为前馈神经网络：

```text
r_i = MLP([zq, key_i, zq * key_i, |zq-key_i|])
```

FNN 已确认指前馈神经网络。单纯使用 MLP 只能学习相关性，不能保证逻辑正确，因此需要区域关系、协作阶段和输出校验共同约束。

### 7.3 稀疏门控

训练时采用带温度的 softmax 或 sparsemax，温度控制 Key 相关性分布的集中程度，不用于随机采样：

```text
p_i = softmax(r_i / T)
```

温度控制相关性分布，不用于随机采样；`TopN=50` 是 Key 候选数上限，算法可自主决定实际激活数。Value 区域和协作节点数量分别由 `TopN_value`、`TopN_collab` 控制。初期对内部 Key 全量打分后排序，不做高效寻址或稀疏计算。

需要记录以下路由指标：

- 激活区域数量。
- 路由熵。
- Top-1、Top-K 命中率。
- 不同问题类型的区域复用率。
- 错误答案对应的错误路由比例。

## 8. Value 区域协作

### 8.1 协作对象

每个激活 Value 区域产生局部状态：

```text
h_i = ValueReader(value_i, zq)
```

协作图的节点是 Value 区域，边可以来自：

- 语义相似关系。
- 知识图中的显式关系。
- 历史共同激活统计。
- 依赖和先后关系。
- 证据之间的支持或冲突关系。

### 8.2 消息交换

建议采用 1 至 3 层轻量消息传递，而不是让所有区域无限循环通信：

```text
m_i = Σ_j α_ij Wm h_j
h'_i = Update(h_i, m_i, zq)
```

其中 `α_ij` 由区域关系、相关性和置信度共同决定。

消息内容至少应区分：

- 支持：区域 B 支持区域 A 的结论。
- 补充：B 提供 A 缺少的条件或细节。
- 冲突：B 与 A 的事实、时间或结论不一致。
- 依赖：A 只有在 B 成立时才有效。

### 8.3 排序与重排

初始排序分数：

```text
score_i = a * relevance_i
        + b * confidence_i
        + c * coverage_i
        + d * support_i
        - e * conflict_i
        - f * redundancy_i
```

候选数参数分别为 `TopK_key`、`TopN_value`、`TopN_collab`；`TopN=50` 是 Key 候选上限，实际激活数由算法决定。

## 9. 推理计划

协作结束后，不立即让各 Value 区域直接输出长文本，而是先生成结构化推理计划：

```text
Plan {
  intent: 问题意图
  claims: 有序结论单元
  dependencies: 结论之间的依赖关系
  evidence: 每个结论对应的证据
  uncertainty: 不确定项
  response_style: 输出风格
}
```

典型流程：

```text
问题 -> 子问题 -> 事实/规则 -> 中间结论 -> 最终结论
```

对于简单事实问答，可以只有一个结论节点；对于多步问题，则形成 DAG。禁止无依据地把不同区域的片段拼接成线性答案。

## 10. 表达层设计

### 10.1 表达的分层

表达层分为三步：

1. 内容选择：决定哪些 claim 必须回答。
2. 句法规划：将 claim 组织成句子和段落。
3. 表面生成：把句法结构生成自然语言。

### 10.2 中间表达结构

```text
Paragraph {
  purpose: 背景 / 结论 / 解释 / 例子 / 限制
  sentences: [Sentence]
}

Sentence {
  type: 主谓宾 / 主系表 / 条件句 / 因果句 / 列举句
  subject: 论元
  predicate: 谓词
  object: 论元
  modifiers: 条件、时间、程度、来源
  evidence_refs: 证据引用
}
```

这不是要把所有中文都强行转换成固定语法模板，而是给生成器一个可检查的语义骨架。几何/物理特征向量可作为内容输入，由表达器按任务将其转换为文字、图示或图文结合表达；具体图文输出格式由 API/客户端约定。最终表面生成可以使用 Transformer Decoder 或小型语言生成器。

### 10.3 表达约束

- 句子必须能追溯到一个或多个 claim。
- 不确定结论应使用明确的不确定表达。
- 冲突证据不能被静默合并，应说明差异或请求更多条件。
- 需要计算的内容优先调用程序 Value。
- 引用证据时保留 `evidence_ref`，便于调试和评估。

## 11. 训练方案

### 11.1 两阶段训练路线

第一阶段从零训练模型，以验证逻辑链结构、区域协作和生成能力；后期通过增量训练持续完善已有模型。用户允许使用预训练语言模型，保存/加载和 API 接入在后续阶段提供；初期默认采用从零训练。训练设备由 `.env` 配置，与模型结构解耦。初期不实现高效寻址和稀疏计算，需记录全量 Key 打分的算力、显存和延迟。

### 11.2 阶段一：从零训练与架构验证

使用可控规模的模型和语料从零训练，验证 Key/Value 参数区、区域协作、基础表达和中英/混合输入的端到端流程。数 GB 语料用于此阶段的模型验证，不据此承诺生产级通用能力。

### 11.3 阶段二：独立 Key 路由训练

最终答案损失不回传到 Router。Router 使用问题-区域正样本和难负样本，通过独立路由监督目标训练：

```text
L_route = -log exp(r_pos) / Σ_i exp(r_i)
```

难负样本应来自语义相似但结论不同的区域，避免模型只学主题词匹配。

### 11.4 阶段三：Value 读取训练

给定问题和正确区域，训练 Value Reader 生成结构化 claims、证据和中间状态。

### 11.5 阶段四：协作训练

构造多区域样本，让模型学习：

- 互补信息合并。
- 冲突区域识别。
- 无关区域抑制。
- 多跳依赖排序。

### 11.6 阶段五：模块联合训练（Router 独立优化）

联合优化 Value、协作、规划和表达模块；Router 仍只由独立路由损失训练，不接收最终答案损失梯度：

```text
L_router = λ_route L_route

L_other = λ1 L_lm
        + λ3 L_claim
        + λ4 L_evidence
        + λ5 L_order
        + λ6 L_consistency
        + λ7 L_sparse
```

`L_router` 只更新 Router/Key 路由相关参数；`L_other` 不向 Router 反向传播。`L_sparse` 是激活预算正则，不表示初期实现稀疏计算。`L_consistency` 约束最终表达与结构化计划一致。

## 12. 数据组织

建议建立以下数据格式：

```json
{
  "question": "问题文本",
  "context": "可选上下文",
  "key_regions": ["region_001", "region_017"],
  "values": [
    {
      "claim": ["A", "关系", "B"],
      "evidence": ["source_12"],
      "confidence": 0.92
    }
  ],
  "plan": {
    "steps": ["..."],
    "dependencies": [[0, 1]]
  },
  "answer": "目标答案"
}
```

数据来源可分为：

- 公开问答和指令数据。
- 知识图谱和结构化事实。
- 文档切片及其来源信息。
- 自动生成的多跳推理数据。
- 人工构造的冲突、否定和条件样本。

## 13. 推理时执行流程

```text
1. 编码输入问题和上下文。
2. 生成实体、意图、约束和可选子问题。
3. 对内部 Key 参数打分并生成候选区域。
4. Router 重排并确定实际激活的 Key 数量（候选上限 `TopN=50`，实际数量由算法决策）。
5. 从 Key 映射到 N 个 Value 区域。
6. 读取 Value，生成局部 claims 和状态。
7. 构建协作图并进行有限消息传递。
8. 检测冲突、重复、缺失和不满足条件的区域。
9. 生成结构化推理计划。
10. 生成候选答案。
11. 进行 claim-答案一致性检查。
12. 输出答案及可选的证据、置信度和调试信息。
```

建议将第 11 步作为独立校验器，而不是完全依赖生成器自检。普通模式只返回最终答案；调试模式提供完整运行轨迹、激活区域、结构化计划、证据/来源、工具调用及校验信息。“完整”指可观测的结构化计算记录，不应把模型自由生成的思维文本冒充为可靠内部状态。

## 14. 计算与系统实现

### 14.1 第一版实现建议

- Python + PyTorch。
- Hugging Face Tokenizer 或 SentencePiece。
- Key/Value 参数区作为模型权重的一部分保存，不使用外部 ANN/区域数据库作为主记忆。
- 设备和训练参数可由 `.env` 配置；敏感密钥不得放入训练配置。
- DGL、PyG 或手写稀疏矩阵实现协作图。
- MLflow、Weights & Biases 或本地 JSON 记录实验。

### 14.2 模块接口

```python
class QueryEncoder:
    def encode(self, input_ids, attention_mask) -> QueryState: ...

class KeyRouter:
    def score_internal_regions(self, query: QueryState): ...
    def activate(self, scores, top_k_key: int, temperature: float): ...

class ValueParameters:
    def read(self, region_ids, query: QueryState): ...

class Collaborator:
    def exchange(self, value_states, relations): ...

class Planner:
    def plan(self, query, collaborated_values): ...

class ExpressionGenerator:
    def generate(self, plan): ...

class Verifier:
    def check(self, answer, plan): ...

class ModelAPI:
    def load(self, model_path: str): ...
    def generate(self, request, debug: bool = False): ...
```

API 采用通用请求/响应协议，加载时由调用方指定模型文件路径。具体 HTTP/gRPC/本地调用形式、权重格式和版本兼容策略在实现阶段确定。

### 14.3 并行化

Value 区域的初始计算可以并行。协作阶段只在激活子图中运行，避免全局通信。当前选择纯内部参数区，不按外部 region_id 数据库分片；大规模稀疏计算和缓存方式须以实际模型实现验证。

## 15. 评估指标

### 15.1 路由指标

- Key Recall@K。
- Value Recall@N。
- 路由熵。
- 平均激活区域数。
- 路由延迟和内存占用。

### 15.2 推理指标

- 最终准确率或 F1。
- 多跳推理准确率。
- 条件和否定问题准确率。
- 冲突识别准确率。
- 证据支持率。
- 结构化计划与答案一致率。

### 15.3 语言指标

- 困惑度。
- ROUGE、BLEU 等辅助指标。
- 人工可读性、连贯性和简洁性评分。
- 幻觉率。

### 15.4 必须进行的消融实验

1. 不做稀疏路由，对全部 Key 区域打分。
2. 不做协作，仅使用相关性最高的 Value 区域。
3. 不做冲突相关度判别。
4. 不做表达计划，直接生成答案。
5. 不同 TopN、温度与算法动态激活策略。
6. 不同增量融合/新增区域及容量扩展策略。

## 16. MVP 路线

### MVP-0：从零训练验证

目标：以可控模型规模验证从输入到 Key/Value 区域、协作和自然语言输出的闭环。

- 不以加载预训练模型为首阶段前提；从零训练可控规模的原型。
- 从自然段落和语义逻辑切分语料，按相似度将内容融合到现有区域或新增区域。
- 初期直接对内部 Key 区域打分和排序，不做高效寻址或稀疏计算；记录算力、显存和延迟。
- Key 默认候选数为 50，算法可自主决定实际激活数；Value 和协作区域数单独设定。
- 验证中英及混合输入、基础推理和生成；数 GB 语料只用于验证，不作为达到生产级通用能力的保证。

### MVP-1：可训练路由器

- 引入 MLP Router。
- 使用正负样本训练 Key 激活。
- 增加路由指标和可视化。
- 验证稀疏路由是否优于全量输入。

### MVP-2：协作图

- 增加区域关系图。
- 实现一层消息传递。
- 支持支持、补充、冲突三类关系。
- 加入多跳和冲突数据集。

### MVP-3：结构化表达

- 输出 claims、计划和证据引用。
- 引入句法规划器。
- 对比“直接生成”和“先规划再生成”。

### MVP-4：渐进式训练与扩展

- 联合优化各模块。
- 按相似度将新内容融合到相关区域或新增区域，区域按相似性动态扩容；验证矛盾分区、持续学习和旧任务性能。
- 提供通用 API、加载路径指定、模型保存/加载和版本兼容。
- 扩展多轮对话、开放式生成、推理和中英混合评测。

## 17. 主要风险与应对

### 风险一：初期全量路由成本过高

应对：第一阶段明确接受全量 Key 打分，持续测量显存、延迟和吞吐；只有达到瓶颈后再实现高效寻址和稀疏计算。

### 风险二：Key 层只学到关键词匹配

应对：加入难负样本、多跳问题和关系特征；测量语义相近错误区域的误召回率。

### 风险三：Value 区域之间重复或塌缩

应对：加入区域多样性损失、容量限制和职责标签；监测区域激活分布。

### 风险四：协作产生“多数投票幻觉”

应对：保留证据和来源，不把区域数量当作事实置信度；按 Value 区域交换后的相关性判断矛盾，并验证判断准确度。

### 风险五：增量融合错误或容量失控

应对：依据相似度融合已有区域或新增区域，记录区域扩容；阈值与容量变化设对照实验，评估旧任务表现并保留检查点。

### 风险六：信息交换成本过高

应对：限制候选 Value 数、协作轮数和边数量；只在选中子图上通信。

### 风险七：结构化计划形式化过度

应对：将计划作为可选中间层；对开放式创作任务降低硬约束。

### 风险八：知识更新导致 Key/Value 不一致

应对：区域版本号、时间戳和一致性检查；更新后回归测试相关旧任务。

## 18. 已确认决策与剩余设计缺口

以下列出已确认决策及仍需补充的实现细节。已确认决策已同步反映到前文相关章节。

### 18.1 初始方向问题（已回答）

1. “FNN”具体指什么？是普通前馈神经网络，还是某种已有模型结构？
   - 回答：FNN 指前馈神经网络。
2. Key 层和 Value 层是独立的外部记忆，还是模型内部的可训练参数区域？
   - 回答：可训练参数区域。
3. Value 区域是否允许包含可执行程序或工具调用？
   - 回答：可以。
4. 目标首先是知识问答、通用对话、推理，还是语言生成？
   - 回答：通用对话/推理和语言生成。
5. 逻辑区域由人工构建、从语料自动聚类，还是二者结合？
   - 回答：主要是语料聚类，可以自己渐进式学习和感知。
6. 是否要求答案默认显示推理链和证据，还是只在调试模式显示？
   - 回答：只在调试模式显示。
7. “温度和 TopN”是用于随机采样，还是仅用于控制候选分布和数量？
   - 回答：控制候选分布和数量。
8. 第一阶段可用的 GPU、显存和训练数据规模是多少？
   - 回答：可通过 `.env` 文件调整训练设备，训练数据规模先从几个 GB 语料开始。
9. 是否优先支持中文？是否同时支持英文和中英混合输入？
   - 回答：同时支持。
10. 项目是否允许直接使用预训练语言模型作为基础表达器？是否需要保存/加载模型并提供 API？
    - 回答：允许，可以保存和加载模型，提供 API。

### 18.2 架构与训练决策及剩余细节

11. 决策：Key/Value 使用纯内部参数区；第一阶段不做高效寻址或稀疏计算，直接打分排序。后续再按测量结果优化。
12. 决策：语料按自然段落和语义逻辑切分；重复语义去重，矛盾信息分区域。增量内容按相似度与已有区域融合或新增区域，区域容量按相似性动态扩容；矛盾由 Value 协作交换时的相关度决策。仍需验证相似度阈值、扩容策略和矛盾判断准确性。
13. 决策：模型初期从零训练，后期通过增量训练完善；数 GB 语料用于初始验证，不意味着可达到生产级通用能力。
14. 决策：协作依据相关性决定，可共享且不冻结；最终答案损失不回传到 Router。Key/Value 参数结构和首轮其余模块训练目标仍需实验确定。
15. 决策：温度控制候选分布，不用于随机采样；`TopN=50` 对应 Key 候选数，模型算法可自主决定实际激活数。

### 18.3 安全、服务与范围决策

16. 程序 Value 是否需额外执行边界？
    - 回答：不需要额外执行边界配置。实现时仍不得默认开放任意宿主机代码执行；工具调用方式及结果记录需明确。
17. API 与模型加载方式。
    - 回答：通用协议即可，加载时指定文件路径。具体协议、模型格式和版本兼容策略待实现阶段确定。
18. 几何/物理信息特征的范围。
    - 回答：几何图形用于描述信息特征，也包含物理信息特征。其数据表示、编码及与文本 Key 的对齐待设计。
19. 调试输出范围。
    - 回答：调试模式要完整表达。本设计将其定义为完整的结构化运行轨迹、激活、协作、计划、证据/来源及校验信息；普通模式只返回最终答案。
20. 评估范围。
    - 回答：可扩展。分别评估多轮对话、推理、开放式生成和中英混合能力，不以单一问答指标代表通用能力。

实施前仍需细化内部稀疏寻址、动态路由激活上下限、增量学习容量管理、程序调用策略，以及图文输出格式。


## 19. 当前原型决策

依据已确认回答，采用以下方案推进原型：

- 目标：通用对话、推理和语言生成；先以可控问答和推理任务验证机制，同时支持中英及混合输入。
- Key/Value：纯内部可训练参数区；语料按自然段落与语义逻辑切分、聚类，重复去重，矛盾知识分区域训练；新内容按相似度融合或新增区域，并按相似度动态扩容。
- 路由：FNN/MLP 对全部内部 Key 区域直接打分和排序，初期不做高效寻址/稀疏计算；Key 候选默认 50，实际激活数可由算法自主决策。
- 协作：在激活 Value 子集中按相关性进行信息交换；模块参数共享且不冻结，最终答案损失不回传 Router。
- 表达：先生成 claims 和简单段落计划，再生成自然语言。
- 训练：初期从零训练可控规模模型；后期以增量学习补充和完善相关逻辑区域。
- API：通用协议，加载时指定模型文件路径；设备可由 `.env` 配置。
- 调试：输出完整结构化运行轨迹；普通模式只返回答案。
- 特征：几何及物理信息均编码为向量，作用于 Key 和 Value 区域；表达阶段支持图文结合，图文输出协议仍待定义。
- 评估：分别扩展多轮对话、推理、开放式生成和中英混合基准。

该方案验证从零训练原型中的 Key/Value 参数区和相关性协作是否带来可测量收益；随后依据相似度增量融合或扩展区域。

## 21. 未实现部分、拆解分析与建议

本节按当前仓库代码状态（`src/lclm/`）区分“已实现的原型能力”和“尚未实现的设计目标”。以下建议是后续方案，不代表已落地。当前项目虚拟环境 `.lclm` 中已提供 PyTorch 2.15.0+cu132 与 NumPy；运行检测显示 CUDA 不可用，因此当前可验证路径是 CPU。代码使用原生 PyTorch 实现，不依赖 Hugging Face Transformers；训练框架、byte tokenizer、JSONL 数据读取和 CLI/API 的其他部分状态见下文。

### 最近训练运行记录

- 语料：WikiText-2 raw train（English Wikipedia）；从 Salesforce `Salesforce/wikitext` 的 Hugging Face datasets-server 分页取得前 500 行，过滤空白后得 338 条、约 212 KB JSONL。文件：`corpus/wikitext2_sample.jsonl`，逐行记录来源及上游许可证标记；详细获取范围与复现命令见 `corpus/README.md`。
- 评估隔离：固定 seed 对这 338 条精确去重后按 5% 切分；本次为 321 train / 17 validation，验证样本未用于训练。
- 模型与设备：从零训练原生 PyTorch byte-level Decoder-only Transformer；hidden size 32、1 层、4 heads、context 64、key dimension 32，CPU，300 optimizer steps。检测到的 MX130 虽有 2 GB 显存，但当前 PyTorch CUDA runtime 不可用，故没有在 GPU 上训练。
- 结果：训练结束时 CLI validation loss 3.2666；checkpoint `models/wikitext2-sample.pt` 可重新加载，step=300、参数量 22,880。复载后在同一固定拆分上重算 train loss 3.2291、validation loss 3.2666；生成英文 prompt 的结果仍是乱码。
- 结论与限制：训练管线端到端可运行，但模型未达到语言能力验收，更不代表通用 LLM。WikiText-2 小样本仅用于代码/损失 sanity check；不满足中英通用语料要求。上游许可证标签有版本差异，正式再分发前需确认条款。

### 21.1 真实语言模型骨干与分词器

状态：部分实现。新增 `src/lclm/torch_backend.py` 的原生 PyTorch Decoder-only causal Transformer（可配置层数、维数、上下文、batch、梯度裁剪、CUDA AMP），使用固定 256-byte UTF-8 tokenizer，支持中英混合编码；不依赖 Hugging Face Transformers。现有 NumPy 字符级模型保留为旧实验基线。byte tokenizer 可逆但会把每个 Unicode 字符展开成多个 byte token，序列效率低，尚不是子词 tokenizer；当前小配置和 CPU 环境只适合机制验证，不适合 GB 级预训练。

分析：通用对话、长文本理解和生成需要可扩展模型、训练作业恢复、数据迭代和资源预算。虽有 Transformer 架构，模型规模、数据与训练均不足以达到通用 LLM 能力；不能将“实现 Transformer”视作达到目标。

建议：
- 按用户约束继续使用原生 PyTorch，不引入 Transformers；可独立选用非 Transformers 的 tokenizer 库，但先以稳定 byte tokenizer 作为无需训练词表的基线。
- 先确认设备、显存、存储后，通过 `.env` 设 device、batch、context、precision 和日志参数；CPU 仅跑小型功能测试，显存实测后再提高规模。
- tokenizer、基础 LM、逻辑区模块独立保存/加载，并记录各自版本。
验收：中英混合文本 UTF-8 round-trip；训练分 batch、保存恢复 optimizer/step；短语料过拟合损失下降；另有未见文本评测，避免以记忆训练样本冒充泛化。

### 21.2 Key/Router 的参数化与训练边界

状态：部分实现。PyTorch 路径用原生 FNN 对内部 Key 参数打分，并提供 query-positive/negative 的独立 softmax 路由更新；答案生成训练调用独立 LM optimizer，因此答案损失不回传 Router。文本查询先经固定 byte n-gram 特征哈希和可训练投影，几何/物理向量作为输入特征。仍未有由语料自动标注路由目标的生产数据管线；当前 Key 参数是各区域向量，不是大规模模型内高效寻址的稀疏子网。

分析：路由效果依赖 query→正区域标注及 hard negative 质量。由于设计决定答案损失不回传 Router，语言模型学到的语言表示与 Router 的语义目标不会端到端对齐，需通过独立路由验证集确保检索质量。

建议：
- 使用 JSONL 的 query、positive region、hard negatives 训练 Router；测 Recall@K 并审查错误路由。
- Key 参数更新限于路由监督；LM 与 Router 保持不同 optimizer 和显式梯度边界。
- TopN=50 为 Key 候选上限，算法实际激活数不得超过 50；明确协作数量参数和实际配置。
- 先测全量路由的 N、D、延迟和内存曲线，再决定是否优化；任何稀疏加速都与全量基线做召回一致性比较。

验收：独立路由验证集的 Recall@K 高于随机和固定 n-gram 基线；答案训练前后 Router 参数不变；路由 loss 稳定下降。

### 21.3 Value Reader 与可学习 Value 区

状态：已有受监督生成原型，但还非独立结构解码器。`train_value_reader` 把 query/context 映射成结构化 JSON response 的 teacher-forcing 样本；训练 loss 只计 response token，`parse_structured_response` 做 schema 检查。此功能仍复用字符级 byte LM，没有独立 Reader hidden head，也没有可靠保证从新上下文抽出正确 claim/evidence。

分析：response-only mask 避免 prompt token 主导 loss，但小语料训练仅证明模型可以拟合格式和样例，不足以证明抽取准确或证据忠实。验证必须用留出文档，评估 claim exact/F1、证据 precision/recall 和 malformed JSON 率。

建议：
- 保留 response-only supervised training；整理多领域、中英、否定、条件、冲突样本，并从原文保留 evidence span/source id。
- 后续拆分 claim extraction 与 answer generation 评估；加入 JSON schema 验证和受限解码/修复重试，但不能静默填造字段。
- Value vector 有独立 target-vector 更新原型，仍需以来自数据的监督目标替代手工向量 target。
验收：给定问题和被选 Value，Value Reader 对结构化 claim 的 F1、证据引用正确率达到预先设定基线；更新后旧知识回归不显著退化。

### 21.4 Value 协作图与矛盾处理

状态：部分实现。Value collaboration network 已实现 query/value pair conditioning，messagePassing 结果目前用于 debug trace 和协作处理，但 answer 仍以 Value 原文为主。claim comparator 是确定性 subject/predicate/object 基线，无关系图训练。对否定、时间、条件、来源、单位换算，简单 object unequal 不必然是逻辑矛盾。

分析：相关性可决定信息交换优先级，但单凭相关性高低不能安全判定两个命题矛盾；语义相似并不等价于逻辑冲突。当前输出标记只能作为启发式提示，不可视为事实验证。

建议：
- 将相关度仅用于决定通信边/权重；冲突检测另建带条件、时间、来源、极性和单位的 claim 对比器。
- 先实现明确类型的消息（support/refine/depend/conflict/independent）和有限轮数；验证集覆盖同义、否定、条件冲突、时间更新和多跳依赖。
- 训练之前先做规则基线，再比较小型可学习 cross-attention/GNN；记录边数量和通信轮数。
验收：类型化关系分类的混淆矩阵达到基准；冲突样本不能静默合并；无关区域通信受控。

### 21.5 Planner、表达器与答案校验

状态：部分实现。当前 plan 只汇总已有 claims/evidence，intent 固定为 `respond`，dependencies 为空；答案主要是 Value 文本拼接并加冲突提示。没有语义到句法的规划器、通用表面生成器或真正的 claim-answer entailment verifier。

分析：普通文本拼接难以保证连贯、去重、语法和完整回答；检查答案非空或存在冲突标志不构成事实校验。调试 trace 展示的是显式数据流，不是模型完整内在思维过程。

建议：
- Planner 输出有序 claim 节点、依据、依赖、缺失信息、不确定性和 response style；结构需 schema 校验。
- Surface Generator 使用独立语言 Decoder，将 plan 作为受约束输入；开放式创作允许 plan 弱约束。
- Verifier 对输出句子逐条做 claim coverage/support 检查；低证据或冲突时输出不确定/澄清，而不是择一断言。
- 普通模式只返回用户答案；debug 模式返回激活、消息、结构化计划、来源和校验结果，不把自由生成的 chain-of-thought 作为“真实完整推理”。
验收：结构化计划 schema 通过率、claim 覆盖率、无证据断言率及人工连贯度均单独报告。

### 21.6 几何/物理特征与图文表达

状态：部分接口实现。当前区域可接收固定维向量，几何/物理向量可给路由分数加相似度；没有图像/几何输入编码器、物理量标准化、跨模态对齐训练或图像/图文输出模块。

分析：用调用者预先提供的向量只证明数据入口，不等于模型理解图形或物理关系。不同量纲的物理量未经单位与尺度规范，余弦相似度没有可靠含义。

建议：
- 先限定 MVP 输入：结构化几何特征（坐标系、单位、形状/拓扑描述）和结构化物理量；明确 JSON schema、单位和缺失值规则。
- 图像能力后续增加图像编码器与图文对齐数据；不要把原始图像向量和文本 Key 直接混用，需投影到共享空间并验证检索/问答。
- 输出先支持文本描述和可选结构化绘图指令；真正图文生成需另选模型和媒体协议。
验收：几何关系、单位转换和物理问题分别建测试集；跨模态 retrieval/描述指标达标后才标记为支持。

### 21.7 训练数据管线、渐进学习与训练规模

状态：基础数据路径部分实现。`src/lclm/data.py` 提供 JSONL 流式读取、文本字段检查、精确去重及确定性 train/validation split；`src/lclm/train.py` 可从零训练、评估 validation loss 并保存 checkpoint。当前未实现大规模并行/分块 tokenization、质量/隐私/版权过滤、近重复语义检测和来源治理。NumPy 原型的 `ingest_text` 仍是空行切分与哈希相似度规则；Torch 路径的 `ingest` 也只是相似度合并/新增，尚无正式聚类和防遗忘回归管线。

分析：真实语料存在编码错误、重复段落、隐私/版权、毒性、跨语言和相互矛盾的时效知识。直接更新相关参数可能覆盖旧能力或扩大区域至不可控。

建议：
- 建立清洗、语言识别、段落切分、质量过滤、近重复检测、来源/时间记录和 train/validation/test 去重隔离流程。
- 增量学习分为候选区域匹配、融合/新增决策、参数更新、回归评测、提交版本五步；未通过回归就回滚。
- 记录每轮数据清单、模型/区域版本、随机种子、训练配置、loss 和评测结果。
- 设备从 `.env` 读取只作为配置机制；需实现缺失值校验、CPU/GPU 选择、显存检查和日志脱敏。
验收：数据可重现、模型可恢复到某版本；增量前后旧能力/新能力都有报告；未经验证的数据更新不能覆盖稳定版本。

### 21.8 API、保存/加载与部署

状态：部分实现。新增 `TorchModelAPI` 的进程内 request/response facade，支持指定 checkpoint 路径载入及普通/debug 返回；另有 `python -m lclm.train` JSONL 训练 CLI 和 `.env.example` 配置模板。仍没有 HTTP/gRPC 网络服务器、请求超时/并发策略或完整的格式迁移工具。Torch checkpoint 已原子替换写入，包含 LM、Router、特征投影、协作层、Value 区和 optimizer 状态；还需完善 manifest、版本迁移及校验和。

建议：
- 保持框架无关 request/response schema，按需为 HTTP adapter 选用轻量服务框架。
- API 明确 `query/context/debug/geometry/physical` 输入校验、错误码、超时和普通/调试响应 schema。
- checkpoint manifest 记录 tokenizer、模型、逻辑区域、配置、来源和校验和；仅接受受信任 checkpoint，保持 weights_only 加载。
- 按机器实际 accelerator 设置 `.env` 的 `LCLM_DEVICE`，不要把 CUDA build 可用误当成当前有 GPU。
验收：保存-加载前后固定样例路由/答案及所有 optimizer step 一致；坏版本/损坏文件可报清楚错误；API 合同测试通过。

### 21.9 MVP 建议顺序与当前边界

建议按依赖顺序推进，而非同时追求通用能力：

1. 收敛数据/接口 schema，完善检查点 manifest、坏文件校验和全区域/optimizer state round-trip。
2. 不依赖 Transformers 的原生 PyTorch Decoder-only LM 与 byte tokenizer 已有 baseline；后续在模型/设备预算明确后评估子词 tokenizer 和更大模型规模。
3. 让 Key/Router 使用独立 query-region 标签训练；补 hard-negative 数据集、Recall@K 验收并保持答案损失梯度隔离。
4. 扩展 Value Reader，让结构化 claims/evidence 可由训练数据生成；使协作结果实质进入答案 plan/生成，而不只是 debug feature。
5. 完成语义增量聚类、融合/扩容策略的回归与回滚，增强冲突判别、图文/物理特征基准。
6. 最后做 HTTP 服务、批处理、性能和多轮对话的规模化测试。

当前主实现为“不依赖 Transformers 的原生 PyTorch 小规模从零训练 LCLM 原型”，旧 NumPy 实现保留为概念测试；不应称为通用语言模型或生产级系统。每阶段按独立指标验收；目前已具备 byte-level causal LM、JSONL 训练入口、区域路由/协作的可训练原型和 checkpoint round-trip，但领域泛化、Value 语义抽取、稳健矛盾验证、规模化训练、HTTP 服务仍未达设计目标。

## 22. 结论

LCLM 的目标架构仍是“Key 路由 + Value 表示 + 区域协作 + 结构化表达”，但当前代码只覆盖其中若干概念验证路径。下一步应优先补齐可训练语言模型骨干、真正的 Value 学习、独立 Router 监督、可靠的 claim/冲突校验和可复现数据管线；图文输出与部署 API 应在模型接口稳定后推进。

## 23. 使用 SoulChat 语料训练与测试

语料来源为 `corpus/SoulChatCorpus-sft-multi-Turn.json`（ModelScope `YIRONGCHEN/SoulChatCorpus`，原文件约 907 MB）。为控制 CPU 训练成本，本次从全量 258,353 段对话中按固定 SHA-256 顺序取 20,000 段，转换到 `corpus/soulchat_sample.jsonl`。复现数据说明、许可提醒和完整命令见 `corpus/README.md`。

训练 8,000 步后，留出集 1,000 段的 byte-level validation loss 为 1.9984；同 seed 随机初始化模型在相同验证集上的 loss 为 5.5503。checkpoint 保存在 `models/soulchat-sample.pt`（参数量 24,928），可用 `TorchLCLM.load()` 加载并生成。留出对话生成虽为有效 UTF-8，但内容不连贯；这只是训练管线和 loss 的验证，不是共情、安全或临床能力评估。该数据涉及心理健康对话，模型输出不可替代专业人士意见。

注意：以上 8,000 步指标来自旧的 next-byte 训练方式。Web 实验台现默认使用 prompt/response SFT，另有 BM25 检索训练子集中的历史问答；完全相同的问题可精确回放历史 response，高置信近邻只作为生成上下文。未经人工 relevance 标注的近邻检索不保证语义相关；未对新 SFT 模型做大规模人工质量评测，不能据此声称答案连贯性已达标。

当前已确认的训练缺陷与改进：旧模型把整段多轮对话当作普通字节预测，训练目标没有区分 user 和 assistant；同时模型仅约 25K 参数、byte tokenizer 对中文序列效率低、context=128，且训练数据只是全量 258,353 段中的 20,000 段。Web 训练现在默认改为回答区间监督的 SFT，并对训练切分建立 `.retrieval.json` 旁路索引；仍需用新的 SFT 重新训练 checkpoint，之前生成的 `soulchat-sample.pt` 不会自动获得这些训练改进或检索索引。

Web SFT 按轮次构造 user prompt → assistant response，只对回答 token 计算 loss，以随机 minibatch 训练，并在留出 response pairs 上计算验证 loss。长 prompt 从左侧截断，过长 response 保留开头；SFT checkpoint 会另存同名 `.retrieval.json` 索引。`python -m lclm.train` CLI 仍是整段文本 next-byte 目标，不等同于 Web SFT。

在当前 19,996 条样本的固定 holdout 中抽查 100 个问题，检索阈值 0.85 时覆盖约 9%，候选中约 44% 与 holdout 原问题文本完全相同；阈值 0.95 时覆盖约 4%，接受候选均为原样问题。精确相同文本只是代理指标，非语义相关性标注；近似检索的质量目前尚不能证明。现阶段仅完全归一化相同的问题会直接回放数据中的回答；近似候选只在高分且有区分度时作为 prompt 参考，否则不注入。详细问题清单及建议见 `DESIGN.md`“对话不连贯问题诊断与当前修正”。

## 24. 加载并测试已训练模型

当前示例 checkpoint 为 `models/soulchat-sample.pt`。从仓库根目录执行以下命令，在 CPU 上加载并生成文本：

```bash
PYTHONPATH=src ./.lclm/bin/python - <<'PY'
from lclm.torch_lclm import TorchLCLM

model = TorchLCLM.load("models/soulchat-sample.pt", device="cpu")
print("training step:", model.trainer.step)
print("parameter count:", model.model.num_parameters())
print(model.generate("<user> 我最近总是很焦虑，不知道怎么缓解。\n<assistant>", max_new_tokens=80, temperature=0.7, top_k=20))
PY
```

训练后 checkpoint 默认保存在 `models/` 下；如需使用其它文件，只需将 `TorchLCLM.load()` 的路径改成对应 checkpoint 路径。CPU 是默认可用设备；只有在 PyTorch 能检测到 CUDA 时才指定 `device="cuda"`。

### HTTP API

启动服务：

```bash
PYTHONPATH=src ./.lclm/bin/python -m lclm.serve \
  --checkpoint models/soulchat-sample.pt \
  --host 127.0.0.1 --port 8000 --device cpu
```

服务启动后，在另一个终端请求生成：

```bash
curl -X POST http://127.0.0.1:8000/generate \
  -H 'Content-Type: application/json' \
  -d '{"query":"<user> 我最近有些焦虑，该如何缓解？\n<assistant>","max_new_tokens":80,"debug":true}'
```

响应为 JSON；`answer` 是生成文本，`debug: true` 会额外包含结构化运行轨迹。按 `Ctrl+C` 停止服务。

### Web 实验台

启动本地 Web 页面（默认只监听本机 `127.0.0.1:8001`）：

```bash
PYTHONPATH=src ./.lclm/bin/python -m lclm.web_app --host 127.0.0.1 --port 8001 --device cpu
```

浏览器打开 `http://127.0.0.1:8001`。页面可加载 `models/` 中已有 `.pt` checkpoint、进行多轮对话测试、选择 `corpus/` 下 JSON/JSONL 语料开始后台训练，并查看步数、实时 loss、验证 loss 和训练样本数。大型 SoulChat JSON 会流式解析并按 seed 抽取最多 20,000 条对话，避免将约 907 MB 原文件整体载入内存；Web 训练输出新 checkpoint，不覆盖源模型。训练完成后可刷新模型列表并加载新模型。

该页面是单用户本机实验工具，不包含认证；不要将监听地址改为公网接口或暴露到不可信网络。SoulChat 等心理健康语料生成内容未经临床验证，不能作为专业建议。

运行项目测试：

```bash
PYTHONPATH=src ./.lclm/bin/python -m unittest discover -s tests -v
```

### 能力说明

`wikitext2-sample.pt` 与 `soulchat-sample.pt` 都是小型训练管线验证模型，不是通用语言模型；前者用 WikiText-2 英文子集，后者用 SoulChat 中文子集。它们用于测试 checkpoint 加载和生成路径；即使训练 loss 下降，生成文本仍可能不可读。UTF-8 字节生成会经过合法性约束，但这只能避免无效 UTF-8 字节，不能提升模型本身的语言能力。现有 `soulchat-sample.pt` 仍是旧 next-byte checkpoint；要测试新的 SFT 与召回行为，请先在 Web 实验台训练并加载一个新 checkpoint。
