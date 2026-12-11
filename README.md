# Logical Chain Language Model Design Document

Version: 0.5 (Conceptual Design Draft)
Status: For discussion and technical validation
Project: LCLM (Logical Chain Language Model)

## 1. Document Description

Key/Value are trainable parameter regions internal to the model; external ANN/vector databases are not used as the primary memory. The first stage trains a controllable-scale prototype from scratch. Later, regions may be incrementally merged or expanded according to similarity.

The current training roadmap uses two stages: initially train a model from scratch to validate the logical-chain architecture, then continuously improve it through incremental training. The first stage prioritizes a trainable, measurable, and comparable prototype.

Here, “prophecy model” is provisionally understood to mean “large language model.” If “prophecy model” is an intentional name, the name and objective can be redefined later.

## 2. Core Idea

Basic workflow:

```text
Input question
  -> Tokenization and question encoding
  -> Activate Key regions
  -> Select relevant Value regions
  -> Order, communicate among, and correct Value regions
  -> Each region generates candidate expressions
  -> Global expression module organizes them into a natural-language answer
```

Core hypotheses:

1. Knowledge need not all be stored in one continuous parameter space; it can be organized into many relatively independent logical regions.
2. The Key layer stores surface topics, entities, relations, and routing information for regions; the Value layer stores specific facts, derivations, language-expression capability, or local programs.
3. A question usually needs to activate only a small number of regions; activation should be sparse.
4. Limited information exchange among multiple Value regions before expression can help identify complementarity, conflicts, and reasoning chains.
5. Natural-language output is an “expression of planning results,” rather than unconstrained text emitted directly by each knowledge region.

## 3. Design Goals and Non-Goals

### 3.1 Goals

- Establish a hierarchical Key/Value logical-memory architecture.
- Support candidate activation of knowledge regions from questions; use full scoring initially, then evaluate sparse computation.
- Support collaboration, ordering, and conflict handling among multiple knowledge regions.
- Support general conversation, language generation, and multi-step reasoning; knowledge QA is one of the first controllable validation tasks.
- Provide observable activation paths, regional contributions, and reasoning chains.
- Complete end-to-end training and ablation experiments on small datasets.

### 3.2 Non-Goals

- The first version does not promise to train a model with tens of billions of parameters.
- The first version does not assume every Value region is a completely independent neural network.
- The first version does not equate “high similarity” directly with “factually correct.”
- The first version does not allow regions to freely generate unverified final answers.
- The first version prioritizes validating routing, collaboration, and expression over long-context capability.

## 4. Overall Architecture

```text
                    +-----------------------+
                    |      Input question q |
                    +-----------+-----------+
                                |
                       Tokenizer / Query Encoder
                                |
                    +-----------v-----------+
                    |       Query vector zq |
                    +-----------+-----------+
                                |
                +---------------v----------------+
                |       Key Router (Key layer)  |
                | Full Key scoring + FNN ranking (initially) |
                +---------------+----------------+
                                |
                         Top-K Key regions
                                |
                +---------------v----------------+
                |       Value Activator          |
                | Read details, relations, evidence, and skill state |
                +---------------+----------------+
                                |
                       N candidate Value regions
                                |
                +---------------v----------------+
                |       Collaboration Graph      |
                | Ordering, message passing, conflict detection, reranking |
                +---------------+----------------+
                                |
                     Reasoning plan / structured intermediate results
                                |
                +---------------v----------------+
                |       Expression Planner       |
                | Organize paragraphs, sentences, and argument structure |
                +---------------+----------------+
                                |
                +---------------v----------------+
                |       Surface Generator        |
                | Generate natural language, validate, and output |
                +----------------------------------+
```

The system consists of six main modules:

1. Query Encoder: encodes the input question as one or more query vectors.
2. Key Router: computes relevance in the Key layer and selects candidate regions.
3. Value Activator: maps candidate Keys to specific Value content.
4. Collaboration Graph: enables activated regions to exchange constrained information and be reranked.
5. Expression Planner: turns reasoning results into a language-structure plan.
6. Surface Generator: generates natural-language text from the structure plan.

## 5. Memory Unit Design

### 5.1 Logic Region

A logical region is the model’s basic knowledge and capability unit. It is recommended to include:

```text
Region {
  region_id: unique identifier
  key_parameters: trainable parameter slice/vector in the Key layer
  key_features: semantic, geometric, positional, and physical feature vectors
  value_parameters: trainable parameter slice/state in the Value layer
  value_features: detail and geometric/physical feature vectors aligned with Key
  skills: optional tool/operation capability description (execution policy TBD)
  dependencies: other regions on which this region depends
  constraints: applicable conditions and conditions under which inference is prohibited
  confidence: region confidence estimated by the model
  version: version number
}
```

A region should not grow without bound. First split the corpus by natural paragraphs and semantic logic, then cluster it into regions; the same semantics may have multiple routing entry points in different Key subspaces. Deduplicate repeated semantics during training-sample/clustering stages. Do not directly overwrite old parameters with contradictory content; learn them as separate regions with different conditions, sources, or times. Merge incremental content into existing regions according to similarity, or add new regions; dynamically expand region capacity according to similarity. Record region versions during incremental updates and evaluate old tasks to reduce forgetting. Similarity thresholds and specific expansion strategies still require experiments.

### 5.2 Key Layer

The Key layer is responsible for “finding possibly useful regions,” not for fully answering. A Key can contain four types of information:

- Topic Key: e.g. “Newton’s second law,” “contract termination.”
- Entity Key: people, places, organizations, objects.
- Relation Key: causality, containment, time, comparison, conditions.
- Task Key: explanation, calculation, classification, translation, writing.

Each region can have multiple Key vectors to cover different phrasings of the same knowledge.

Basic relevance function:

```text
s(q, k) = cosine(Wq q, Wk k) + b_type + b_graph + b_context
```

Where:

- `q` is the question encoding.
- `k` is a Key vector.
- `b_type` is a Key-type bias.
- `b_graph` is a knowledge-graph relation bias.
- `b_context` is a context-condition bias.

Candidate selection: compute relevance against all internal model Key parameters, then rank with an FNN/MLP router; do not create an external ANN index. The first stage does not implement efficient addressing or sparse computation. `TopN=50` is the upper limit for Key candidates; the algorithm determines the actual number activated.

### 5.3 Value Layer

The Value layer consists of trainable parameter regions internal to the model and stores the details and expression capabilities required to answer. Geometric/physical information is encoded as vectors and applied to Value regions. Program/tool invocation is an optional capability, but its execution boundary is not fully designed; this must not be taken to mean arbitrary code can be executed without restriction. Internal state may include:

1. Neural parameters: trainable weights or hidden states within a region.
2. Semantic representations: internal representations of paragraph semantics, relations, conditions, and geometric/physical features.
3. Operational capabilities: optional tool/program capabilities initiated by the model; safety policy TBD.

A Value need not be equivalent to a piece of natural-language text. A structured internal representation is recommended:

```text
Value {
  value_id: unique identifier
  claims: [subject, predicate, object, condition]
  evidence: [evidence references]
  latent_state: latent vector
  answer_fragments: expressible fragments
  operations: optional program operations
  confidence: confidence
  timestamp: time information
}
```

## 6. Question Encoding

The input can be a single-turn question or dialogue context:

```text
x = [system, history, user_query]
```

Query Encoder output:

```text
zq = {semantic_vector, entities, intents, constraints, decomposition}
```

A small Transformer or bidirectional encoder is recommended for the first Query Encoder because it enables rapid validation of the routing mechanism. It can later be replaced with a dedicated logic encoder.

Question decomposition is not mandatory, but multi-hop questions should generate subquestions:

```text
q -> [q1, q2, ..., qt]
```

Each subquestion can activate different Key regions; results are finally merged through shared variables or dependency edges.

## 7. Key Activation and Deep Association

### 7.1 Internal-Parameter Routing

No external ANN index is built in the first stage. The router computes relevance directly from the question representation and internal model Key parameters:

```text
r_i = Router(zq, key_i, context, graph_features)
A = TopK(r_i, K)
```

`i` denotes an internal logical-region parameter slot. Efficient addressing and sparse computation are not implemented initially: internal Key regions are directly scored and ranked, so the candidate scale is limited by device and compute resources. Decide whether to optimize addressing and sparse computation later based on measured results.

### 7.2 FNN Usage Boundaries

The `idea.md` proposal suggests referring to an FNN to find deep associations. Here FNN means feed-forward neural network:

```text
r_i = MLP([zq, key_i, zq * key_i, |zq-key_i|])
```

FNN has been confirmed to mean feed-forward neural network. An MLP alone can learn relevance but cannot guarantee logical correctness; region relations, collaboration, and output validation must jointly constrain it.

### 7.3 Sparse Gating

During training, use temperature-scaled softmax or sparsemax; temperature controls the concentration of the Key relevance distribution and is not used for random sampling:

```text
p_i = softmax(r_i / T)
```

Temperature controls the relevance distribution, not random sampling; `TopN=50` is the upper bound on Key candidates, and the algorithm can determine the actual number activated. Value region and collaboration-node counts are controlled separately by `TopN_value` and `TopN_collab`. Initially, score all internal Keys and rank them; do not implement efficient addressing or sparse computation.

Record the following routing metrics:

- Number of activated regions.
- Routing entropy.
- Top-1 and Top-K hit rates.
- Region reuse rate by question type.
- Proportion of incorrect routes among incorrect answers.

## 8. Value Region Collaboration

### 8.1 Collaboration Participants

Each activated Value region produces a local state:

```text
h_i = ValueReader(value_i, zq)
```

Nodes in the collaboration graph are Value regions. Edges may arise from:

- Semantic similarity.
- Explicit relations in the knowledge graph.
- Historical co-activation statistics.
- Dependency and ordering relations.
- Support or conflict relations between evidence.

### 8.2 Message Exchange

Use 1–3 lightweight message-passing layers rather than allowing unlimited communication loops among all regions:

```text
m_i = Σ_j α_ij Wm h_j
h'_i = Update(h_i, m_i, zq)
```

Here, `α_ij` is jointly determined by region relations, relevance, and confidence.

Message content should at least distinguish:

- Support: region B supports the conclusion of region A.
- Supplement: B provides a condition or detail missing from A.
- Conflict: B disagrees with A on facts, time, or conclusion.
- Dependency: A is valid only if B holds.

### 8.3 Ordering and Reranking

Initial ranking score:

```text
score_i = a * relevance_i
        + b * confidence_i
        + c * coverage_i
        + d * support_i
        - e * conflict_i
        - f * redundancy_i
```

Candidate-count parameters are `TopK_key`, `TopN_value`, and `TopN_collab`; `TopN=50` is the upper limit for Key candidates, while the algorithm decides the actual number activated.

## 9. Reasoning Plan

After collaboration, do not immediately let each Value region directly emit long text. First generate a structured reasoning plan:

```text
Plan {
  intent: question intent
  claims: ordered conclusion units
  dependencies: dependencies among conclusions
  evidence: evidence corresponding to each conclusion
  uncertainty: uncertain items
  response_style: output style
}
```

Typical workflow:

```text
Question -> subquestions -> facts/rules -> intermediate conclusions -> final conclusion
```

A simple fact question may have just one conclusion node; a multi-step question forms a DAG. Do not concatenate fragments from different regions into a linear answer without support.

## 10. Expression Layer Design

### 10.1 Expression Stages

The expression layer has three steps:

1. Content selection: decide which claims must be answered.
2. Syntactic planning: organize claims into sentences and paragraphs.
3. Surface generation: generate natural language from the syntactic structure.

### 10.2 Intermediate Expression Structure

```text
Paragraph {
  purpose: background / conclusion / explanation / example / limitation
  sentences: [Sentence]
}

Sentence {
  type: subject-predicate-object / subject-copula-complement / conditional / causal / enumerative
  subject: argument
  predicate: predicate
  object: argument
  modifiers: condition, time, degree, source
  evidence_refs: evidence references
}
```

This is not intended to force all Chinese into fixed grammatical templates; it gives the generator a checkable semantic skeleton. Geometric/physical feature vectors can be content inputs, which the expression module converts according to task into text, diagrams, or mixed text-and-image output; the specific multimodal output format is agreed by the API/client. Final surface generation can use a Transformer Decoder or small language generator.

### 10.3 Expression Constraints

- Every sentence must be traceable to one or more claims.
- Uncertain conclusions must use explicit uncertainty language.
- Conflicting evidence must not be silently merged; explain the difference or request more conditions.
- Prefer invoking a program Value for content requiring calculation.
- Preserve `evidence_ref` when citing evidence for debugging and evaluation.

## 11. Training Plan

### 11.1 Two-Stage Training Roadmap

Initially train the model from scratch to validate the logical-chain structure, regional collaboration, and generation capability; later continuously improve the existing model through incremental training. Users permit using pretrained language models; save/load and API integration will be provided in a later stage. Initially, training from scratch is the default. Training devices are configured through `.env` and decoupled from model structure. Efficient addressing and sparse computation are not initially implemented; record compute, memory, and latency for full Key scoring.

### 11.2 Stage One: Train from Scratch and Validate the Architecture

Train from scratch using a controllable-scale model and corpus to validate the Key/Value parameter regions, regional collaboration, basic expression, and end-to-end flow for Chinese/English/mixed input. A corpus of several GB is for model validation at this stage and does not imply production-grade general capability.

### 11.3 Stage Two: Independent Key Routing Training

Final-answer loss does not backpropagate into the Router. Train the Router using question-region positive examples and hard negatives with an independent routing supervision objective:

```text
L_route = -log exp(r_pos) / Σ_i exp(r_i)
```

Hard negatives should come from semantically similar regions with different conclusions, to prevent the model from learning only topic-word matching.

### 11.4 Stage Three: Value Reading Training

Given a question and correct region, train the Value Reader to generate structured claims, evidence, and intermediate states.

### 11.5 Stage Four: Collaboration Training

Construct multi-region examples so the model learns:

- Merging complementary information.
- Identifying conflicting regions.
- Suppressing irrelevant regions.
- Ordering multi-hop dependencies.

### 11.6 Stage Five: Joint Module Training (Router Optimized Independently)

Jointly optimize Value, collaboration, planning, and expression modules; the Router is still trained only by independent routing loss and receives no gradient from final-answer loss:

```text
L_router = λ_route L_route

L_other = λ1 L_lm
        + λ3 L_claim
        + λ4 L_evidence
        + λ5 L_order
        + λ6 L_consistency
        + λ7 L_sparse
```

`L_router` updates only Router/Key routing-related parameters; `L_other` does not backpropagate into the Router. `L_sparse` is an activation-budget regularizer, not an indication that sparse computation is implemented initially. `L_consistency` constrains the final expression to agree with the structured plan.

## 12. Data Organization

The following data format is recommended:

```json
{
  "question": "Question text",
  "context": "Optional context",
  "key_regions": ["region_001", "region_017"],
  "values": [
    {
      "claim": ["A", "relation", "B"],
      "evidence": ["source_12"],
      "confidence": 0.92
    }
  ],
  "plan": {
    "steps": ["..."],
    "dependencies": [[0, 1]]
  },
  "answer": "Target answer"
}
```

Data sources may include:

- Public QA and instruction data.
- Knowledge graphs and structured facts.
- Document chunks and their source information.
- Automatically generated multi-hop reasoning data.
- Manually constructed conflict, negation, and conditional examples.

## 13. Inference-Time Execution Flow

```text
1. Encode input question and context.
2. Generate entities, intent, constraints, and optional subquestions.
3. Score internal Key parameters and generate candidate regions.
4. Router reranks and determines the actual number of Key regions activated (candidate limit `TopN=50`; algorithm decides actual count).
5. Map Keys to N Value regions.
6. Read Values and generate local claims and states.
7. Build a collaboration graph and perform limited message passing.
8. Detect conflicts, duplicates, omissions, and regions that fail conditions.
9. Generate a structured reasoning plan.
10. Generate candidate answers.
11. Check consistency between claims and answer.
12. Output the answer and optional evidence, confidence, and debugging information.
```

Step 11 should be a separate verifier rather than relying entirely on generator self-checking. Normal mode returns only the final answer; debug mode provides the complete execution trace, activated regions, structured plan, evidence/source, tool calls, and validation information. “Complete” means observable structured computation records; do not present freely generated reasoning text as reliable internal state.

## 14. Computation and System Implementation

### 14.1 First-Version Implementation Recommendations

- Python + PyTorch.
- Hugging Face Tokenizer or SentencePiece.
- Store Key/Value parameter regions as part of model weights; do not use an external ANN/region database as primary memory.
- Device and training parameters may be configured through `.env`; do not put sensitive keys in training configuration.
- DGL, PyG, or a hand-written sparse-matrix implementation for the collaboration graph.
- MLflow, Weights & Biases, or local JSON for experiment tracking.

### 14.2 Module Interfaces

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

The API uses a generic request/response protocol, with the caller specifying the model file path on load. The specific HTTP/gRPC/local-call form, weight format, and version compatibility strategy will be determined during implementation.

### 14.3 Parallelization

Initial computation for Value regions can be parallelized. Run collaboration only on the activated subgraph to avoid global communication. The current choice is a purely internal parameter region, not sharding by an external `region_id` database; large-scale sparse computation and caching must be validated against an actual model implementation.

## 15. Evaluation Metrics

### 15.1 Routing Metrics

- Key Recall@K.
- Value Recall@N.
- Routing entropy.
- Average number of activated regions.
- Routing latency and memory use.

### 15.2 Reasoning Metrics

- Final accuracy or F1.
- Multi-hop reasoning accuracy.
- Accuracy on conditional and negation questions.
- Conflict-identification accuracy.
- Evidence support rate.
- Consistency rate between structured plans and answers.

### 15.3 Language Metrics

- Perplexity.
- Auxiliary metrics such as ROUGE and BLEU.
- Human ratings of readability, coherence, and concision.
- Hallucination rate.

### 15.4 Required Ablation Experiments

1. No sparse routing: score all Key regions.
2. No collaboration: use only the highest-relevance Value region.
3. No conflict-relevance judgment.
4. No expression plan: generate answers directly.
5. Different TopN, temperatures, and algorithmically dynamic activation strategies.
6. Different incremental merge/new-region and capacity-expansion strategies.

## 16. MVP Roadmap

### MVP-0: Validate Training from Scratch

Goal: validate the end-to-end loop from input through Key/Value regions and collaboration to natural-language output at a controllable model scale.

- Loading a pretrained model is not a prerequisite for the first stage; train a controllable-scale prototype from scratch.
- Split the corpus into natural paragraphs and semantic logic; merge content into existing regions according to similarity or add new regions.
- Initially score and rank internal Key regions directly, without efficient addressing or sparse computation; record compute, memory, and latency.
- Default Key candidate count is 50; the algorithm can decide actual activation count. Set Value and collaboration-region counts separately.
- Validate Chinese, English, and mixed input, basic reasoning, and generation; several GB of corpus is for validation only and does not guarantee production-grade general capability.

### MVP-1: Trainable Router

- Introduce an MLP Router.
- Train Key activation with positive and negative examples.
- Add routing metrics and visualization.
- Verify whether sparse routing outperforms full input.

### MVP-2: Collaboration Graph

- Add a region-relation graph.
- Implement one layer of message passing.
- Support support, supplement, and conflict relations.
- Add multi-hop and conflict datasets.

### MVP-3: Structured Expression

- Output claims, plans, and evidence references.
- Introduce a syntactic planner.
- Compare “direct generation” with “plan first, then generate.”

### MVP-4: Progressive Training and Expansion

- Jointly optimize the modules.
- Merge new content into relevant regions or add regions according to similarity; dynamically expand regions according to similarity. Validate conflict partitioning, continual learning, and old-task performance.
- Provide a generic API, caller-specified load path, model save/load, and version compatibility.
- Extend multi-turn dialogue, open-ended generation, reasoning, and Chinese-English mixed evaluation.

## 17. Main Risks and Mitigations

### Risk 1: Full Routing Cost Is Too High Initially

Mitigation: explicitly accept full Key scoring in stage one and continually measure memory, latency, and throughput; implement efficient addressing and sparse computation only after a bottleneck is reached.

### Risk 2: Key Layer Learns Only Keyword Matching

Mitigation: add hard negatives, multi-hop questions, and relation features; measure false-retrieval rate for semantically similar but incorrect regions.

### Risk 3: Value Regions Duplicate or Collapse

Mitigation: add region-diversity loss, capacity limits, and role labels; monitor region activation distribution.

### Risk 4: Collaboration Produces “Majority-Vote Hallucinations”

Mitigation: retain evidence and sources, and do not treat region count as factual confidence; judge contradictions based on relevance after Value-region exchange and validate judgment accuracy.

### Risk 5: Incremental Merging Is Incorrect or Capacity Gets Out of Control

Mitigation: merge into existing regions or add new ones based on similarity, record region expansion, use controlled experiments for thresholds and capacity changes, evaluate old-task performance, and retain checkpoints.

### Risk 6: Information-Exchange Cost Is Too High

Mitigation: limit candidate Value count, collaboration rounds, and edge count; communicate only on the selected subgraph.

### Risk 7: Structured Plans Are Overly Formalized

Mitigation: make the plan an optional intermediate layer; relax hard constraints for open-ended creative tasks.

### Risk 8: Knowledge Updates Make Key/Value Inconsistent

Mitigation: use region version numbers, timestamps, and consistency checks; regression-test relevant old tasks after updates.

## 18. Confirmed Decisions and Remaining Design Gaps

The following lists confirmed decisions and implementation details still requiring elaboration. Confirmed decisions are reflected in the relevant sections above.

### 18.1 Initial Direction Questions (Answered)

1. What exactly does “FNN” mean? An ordinary feed-forward neural network or an existing model architecture?
   - Answer: FNN means feed-forward neural network.
2. Are the Key and Value layers independent external memory or trainable parameter regions inside the model?
   - Answer: Trainable parameter regions.
3. May Value regions contain executable programs or tool calls?
   - Answer: Yes.
4. Is the initial target knowledge QA, general conversation, reasoning, or language generation?
   - Answer: General conversation/reasoning and language generation.
5. Are logical regions built manually, automatically clustered from the corpus, or both?
   - Answer: Primarily corpus clustering; the model can learn and perceive progressively by itself.
6. Must answers show reasoning chains and evidence by default, or only in debug mode?
   - Answer: Only in debug mode.
7. Are “temperature and TopN” for random sampling or only for controlling candidate distribution and count?
   - Answer: They control candidate distribution and count.
8. What GPU, memory, and training-data scale are available initially?
   - Answer: Training device can be adjusted through `.env`; begin with several GB of corpus.
9. Is Chinese prioritized? Is English and mixed Chinese-English input also supported?
   - Answer: Support all of them.
10. May the project directly use a pretrained language model as the base expression module? Is model save/load and an API required?
    - Answer: Yes, permitted; models can be saved and loaded, and an API provided.

### 18.2 Architecture and Training Decisions and Remaining Details

11. Decision: use purely internal Key/Value parameter regions; no efficient addressing or sparse computation in the first stage, directly score and rank. Optimize later based on measurements.
12. Decision: split the corpus by natural paragraphs and semantic logic; deduplicate repeated semantics and place contradictory information in separate regions. Merge incremental content into existing regions or add regions by similarity; dynamically expand region capacity by similarity. Contradictions are decided by relevance during Value collaboration. Similarity thresholds, expansion strategy, and contradiction-judgment accuracy still require validation.
13. Decision: initially train from scratch, then improve through incremental training; several GB of corpus is for initial validation and does not imply production-grade general capability.
14. Decision: collaboration is relevance-based; parameters can be shared and are not frozen; final-answer loss does not backpropagate to Router. Key/Value parameter structure and training objectives for the other first-round modules still require experiments.
15. Decision: temperature controls candidate distribution, not random sampling; `TopN=50` is the Key candidate count and the model algorithm can decide the actual number activated.

### 18.3 Safety, Serving, and Scope Decisions

16. Do program Values require additional execution boundaries?
    - Answer: No additional execution-boundary configuration is required. Implementation must still not default to arbitrary host-machine code execution; tool invocation methods and result logging must be specified.
17. API and model-loading method.
    - Answer: A generic protocol is sufficient; specify the file path at load time. The specific protocol, model format, and version compatibility strategy are TBD during implementation.
18. Scope of geometric/physical information features.
    - Answer: Geometric figures describe information features and include physical-information features. Their data representation, encoding, and alignment with text Keys remain to be designed.
19. Scope of debug output.
    - Answer: Debug mode should express the full trace. This design defines it as the complete structured execution trace, activation, collaboration, plan, evidence/source, and validation information; normal mode returns only the final answer.
20. Evaluation scope.
    - Answer: It can be extended. Evaluate multi-turn dialogue, reasoning, open-ended generation, and Chinese-English mixed capability separately; do not use a single QA metric to represent general capability.

Before implementation, internal sparse addressing, dynamic routing activation bounds, incremental-learning capacity management, program-call policy, and multimodal output format still need to be elaborated.

## 19. Current Prototype Decisions

Based on the confirmed answers, proceed with the prototype as follows:

- Goal: general conversation, reasoning, and language generation; first validate the mechanism on controllable QA and reasoning tasks, while supporting Chinese, English, and mixed input.
- Key/Value: purely internal trainable parameter regions; split and cluster the corpus by natural paragraphs and semantic logic, deduplicate repeated content, and train contradictory knowledge in separate regions. Merge new content or add regions based on similarity, and dynamically expand capacity by similarity.
- Routing: FNN/MLP directly scores and ranks all internal Key regions; initially no efficient addressing/sparse computation. Default Key candidate limit is 50; actual activation count may be decided by the algorithm.
- Collaboration: exchange information by relevance within the activated Value subset; module parameters are shared and not frozen; final-answer loss does not backpropagate to Router.
- Expression: first generate claims and a simple paragraph plan, then generate natural language.
- Training: initially train a controllable-scale model from scratch; later use incremental learning to supplement and improve relevant logical regions.
- API: generic protocol, with model file path specified at load time; device can be configured through `.env`.
- Debugging: output the complete structured execution trace; normal mode returns only the answer.
- Features: geometric and physical information are encoded as vectors and applied to Key and Value regions; expression supports mixed text-and-image output, though its protocol remains TBD.
- Evaluation: separately extend benchmarks for multi-turn dialogue, reasoning, open-ended generation, and Chinese-English mixed input.

This plan tests whether Key/Value parameter regions and relevance-based collaboration provide measurable gains in a from-scratch prototype; subsequently merge or expand regions incrementally based on similarity.

## 21. Unimplemented Parts, Breakdown Analysis, and Recommendations

This section distinguishes “prototype capabilities already implemented” from “design goals not yet implemented” based on the current repository code (`src/lclm/`). Recommendations below are future plans and do not mean they have been delivered. The project virtual environment `.lclm` currently provides PyTorch 2.15.0+cu132 and NumPy; runtime detection reports CUDA unavailable, so CPU is currently the verifiable path. The code uses native PyTorch and does not depend on Hugging Face Transformers; see below for the status of the training framework, byte tokenizer, JSONL data reader, and other CLI/API components.

### Recent Training Run Record

- Corpus: WikiText-2 raw train (English Wikipedia); retrieved the first 500 rows page-by-page from the Hugging Face datasets-server for `Salesforce/Salesforce/wikitext`, then filtered blanks to obtain 338 records, about 212 KB JSONL. File: `corpus/wikitext2_sample.jsonl`, with source and upstream license marker recorded per line; see `corpus/README.md` for retrieval scope and reproduction commands.
- Evaluation isolation: exact-deduplicate these 338 records using a fixed seed, then split 5%; this run used 321 train / 17 validation, and validation samples were not used for training.
- Model and device: native PyTorch byte-level Decoder-only Transformer trained from scratch; hidden size 32, 1 layer, 4 heads, context 64, key dimension 32, CPU, 300 optimizer steps. The detected MX130 has 2 GB of memory, but the current PyTorch CUDA runtime is unavailable, so no GPU training occurred.
- Results: CLI validation loss at completion was 3.2666; checkpoint `models/wikitext2-sample.pt` reloads successfully, at step=300 with 22,880 parameters. After reload, recomputed loss on the same fixed split was train loss 3.2291 and validation loss 3.2666; generation from an English prompt remained gibberish.
- Conclusion and limitations: the training pipeline runs end to end, but the model has not passed language-capability acceptance and does not represent a general LLM. The small WikiText-2 sample is only a code/loss sanity check and does not meet the requirement for general Chinese-English corpus. Upstream license labels vary by version; confirm terms before formal redistribution.

### 21.1 Real Language-Model Backbone and Tokenizer

Status: Partially implemented. Added native PyTorch Decoder-only causal Transformer in `src/lclm/torch_backend.py` (configurable layer count, dimensions, context, batch, gradient clipping, CUDA AMP), using a fixed 256-byte UTF-8 tokenizer and supporting mixed Chinese-English encoding; no Hugging Face Transformers dependency. The existing NumPy character-level model remains as an old experimental baseline. The byte tokenizer is reversible, but expands each Unicode character into multiple byte tokens, making sequences inefficient; it is not a subword tokenizer. The current small configuration and CPU environment are suitable only for mechanism validation, not GB-scale pretraining.

Analysis: General conversation, long-text understanding, and generation require a scalable model, resumable training jobs, data iteration, and resource budgets. Although there is a Transformer architecture, model scale, data, and training are insufficient for general-LLM capability; “implemented a Transformer” must not be treated as having achieved the goal.

Recommendations:
- Continue using native PyTorch per the user’s constraint; do not introduce Transformers. A non-Transformers tokenizer library can be selected independently, but first use the stable byte tokenizer baseline that requires no trained vocabulary.
- Confirm device, memory, and storage first, then set device, batch, context, precision, and logging parameters through `.env`; use CPU only for small functional tests and increase scale only after measuring memory.
- Save/load the tokenizer, base LM, and logic-region modules independently and record each version.

Acceptance: UTF-8 round-trip for mixed Chinese-English text; training batches and saves/restores optimizer/step; loss decreases when overfitting a short corpus; also evaluate unseen text to avoid mistaking training-sample memorization for generalization.

### 21.2 Key/Router Parameterization and Training Boundaries

Status: Partially implemented. The PyTorch path uses a native FNN to score internal Key parameters and provides independent softmax routing updates for query-positive/negative examples; answer-generation training calls a separate LM optimizer, so answer loss does not backpropagate into Router. Text queries first pass through fixed byte n-gram feature hashing and a trainable projection; geometric/physical vectors are input features. There is still no production data pipeline that automatically labels routing targets from a corpus; current Key parameters are region vectors, not sparse subnetworks with efficient addressing in a large-scale model.

Analysis: Routing quality depends on query-to-positive-region annotations and hard-negative quality. Because the design prevents answer loss from reaching Router, language representations learned by the LM and Router’s semantic objective are not end-to-end aligned; retrieval quality must be ensured with a separate routing validation set.

Recommendations:
- Train the Router from JSONL query, positive region, and hard negatives; measure Recall@K and inspect routing errors.
- Restrict Key parameter updates to routing supervision; keep LM and Router on separate optimizers with an explicit gradient boundary.
- `TopN=50` is the upper limit for Key candidates, and actual activated count must not exceed 50; specify the collaboration-count parameter and actual configuration.
- First measure full-routing curves for N, D, latency, and memory, then decide whether to optimize; compare any sparse acceleration against the full baseline for recall consistency.

Acceptance: Recall@K on an independent routing validation set exceeds random and fixed n-gram baselines; Router parameters remain unchanged before and after answer training; routing loss decreases stably.

### 21.3 Value Reader and Learnable Value Regions

Status: A supervised generation prototype exists, but it is not yet an independent structured decoder. `train_value_reader` maps query/context to teacher-forcing samples of structured JSON responses; loss counts response tokens only, and `parse_structured_response` checks the schema. This feature still reuses the character-level byte LM, has no independent Reader hidden head, and cannot reliably guarantee correct claim/evidence extraction from new context.

Analysis: Response-only masking prevents prompt tokens from dominating loss, but small-corpus training proves only that the model can fit formats and examples; it is not enough to demonstrate extraction accuracy or evidence faithfulness. Validation must use held-out documents and evaluate claim exact/F1, evidence precision/recall, and malformed JSON rate.

Recommendations:
- Retain response-only supervised training; curate multi-domain, Chinese-English, negation, conditional, and conflict examples, preserving evidence spans/source IDs from original text.
- Later separate claim extraction and answer generation evaluation; add JSON-schema validation and constrained decoding/repair retries, but do not silently fabricate fields.
- A prototype independently updates Value vectors using target vectors; replace hand-crafted vector targets with supervised targets derived from data.

Acceptance: Given a question and selected Value, the Value Reader reaches a prespecified baseline for structured-claim F1 and evidence-reference accuracy; old knowledge does not materially regress after updates.

### 21.4 Value Collaboration Graph and Conflict Handling

Status: Partially implemented. The Value collaboration network implements query/Value pair conditioning; message-passing results currently serve the debug trace and collaboration processing, but the answer still primarily uses original Value text. The claim comparator is a deterministic subject/predicate/object baseline with no relation-graph training. For negation, time, conditions, sources, and unit conversion, simple object inequality does not necessarily imply a logical contradiction.

Analysis: Relevance can determine information-exchange priority, but relevance alone cannot safely establish that two propositions contradict one another; semantic similarity is not equivalent to logical conflict. Current output labels can only serve as heuristic prompts, not factual verification.

Recommendations:
- Use relevance only to determine communication edges/weights; build a separate claim comparator for conflict detection that handles conditions, time, source, polarity, and units.
- First implement explicit message types (`support/refine/depend/conflict/independent`) and a limited number of rounds; validation data should cover synonyms, negation, conditional conflict, temporal updates, and multi-hop dependencies.
- Establish a rule-based baseline before training, then compare a small learnable cross-attention/GNN; record edge count and communication rounds.

Acceptance: The confusion matrix for typed relation classification meets baseline; conflict examples are not silently merged; communication with irrelevant regions is controlled.

### 21.5 Planner, Expression Module, and Answer Verification

Status: Partially implemented. The current plan only aggregates existing claims/evidence, intent is fixed as `respond`, and dependencies are empty; answers are mainly concatenated Value text with conflict prompts. There is no semantic-to-syntactic planner, general surface generator, or genuine claim-answer entailment verifier.

Analysis: Plain text concatenation cannot ensure coherence, deduplication, grammar, or a complete answer; checking that an answer is nonempty or has a conflict marker is not factual verification. The debug trace shows explicit data flow, not the model’s complete internal reasoning process.

Recommendations:
- Planner outputs ordered claim nodes, support, dependencies, missing information, uncertainty, and response style; validate the structure against a schema.
- Use a separate language Decoder for the Surface Generator, with the plan as constrained input; allow weaker plan constraints for open-ended creative work.
- Verifier checks claim coverage/support sentence by sentence; when evidence is weak or conflicting, express uncertainty or ask for clarification rather than asserting one side.
- Normal mode returns only the user-facing answer; debug mode returns activations, messages, structured plan, sources, and validation results, without presenting freely generated chain-of-thought as “true complete reasoning.”

Acceptance: Report structured-plan schema pass rate, claim coverage, unsupported-assertion rate, and human coherence separately.

### 21.6 Geometric/Physical Features and Text-and-Image Expression

Status: Partial interfaces implemented. Regions can currently receive fixed-dimensional vectors, and geometric/physical vectors can add similarity to routing scores; there is no image/geometric input encoder, physical-quantity normalization, cross-modal alignment training, or image/text-and-image output module.

Analysis: Caller-provided vectors prove only that a data input exists; they do not mean the model understands diagrams or physical relations. Without unit and scale normalization, cosine similarity among physical quantities of different dimensions has no reliable meaning.

Recommendations:
- First limit MVP inputs to structured geometric features (coordinate system, units, shape/topology description) and structured physical quantities; specify JSON schema, units, and missing-value rules.
- Add an image encoder and text-image alignment data later for image capability; do not directly mix raw image vectors with text Keys. Project them into a shared space and validate retrieval/QA.
- Initially support text descriptions and optional structured drawing instructions; genuine text-and-image generation requires a separate model and media protocol.

Acceptance: Create separate test sets for geometric relations, unit conversion, and physics questions; mark as supported only after cross-modal retrieval/description metrics meet target.

### 21.7 Training Data Pipeline, Progressive Learning, and Training Scale

Status: Basic data path partially implemented. `src/lclm/data.py` provides JSONL streaming, text-field validation, exact deduplication, and deterministic train/validation split; `src/lclm/train.py` can train from scratch, evaluate validation loss, and save checkpoints. Large-scale parallel/chunked tokenization, quality/privacy/copyright filtering, semantic near-duplicate detection, and source governance are not implemented. NumPy prototype `ingest_text` remains an empty-line split plus hash-similarity rule; Torch-path `ingest` only merges/adds by similarity and lacks formal clustering and an anti-forgetting regression pipeline.

Analysis: Real corpora contain encoding errors, repeated paragraphs, privacy/copyright concerns, toxicity, cross-language content, and conflicting time-sensitive knowledge. Directly updating relevant parameters can overwrite old capabilities or cause regions to grow uncontrollably.

Recommendations:
- Build a pipeline for cleaning, language identification, paragraph splitting, quality filtering, near-duplicate detection, source/time recording, and deduplicated train/validation/test isolation.
- Divide incremental learning into five steps: candidate-region matching, merge/add decision, parameter update, regression evaluation, and version commit; roll back if regression fails.
- Record each round’s data manifest, model/region versions, random seed, training configuration, loss, and evaluation results.
- Reading device from `.env` is only a configuration mechanism; implement missing-value validation, CPU/GPU selection, memory checks, and log redaction.

Acceptance: Data is reproducible and the model can be restored to a specific version; old and new capabilities are both reported before and after incremental learning; unvalidated data updates cannot overwrite the stable version.

### 21.8 API, Save/Load, and Deployment

Status: Partially implemented. The new `TorchModelAPI` is an in-process request/response facade supporting loading a specified checkpoint path and normal/debug responses; there is also a `python -m lclm.train` JSONL training CLI and `.env.example` configuration template. There is still no HTTP/gRPC network server, request timeout/concurrency policy, or complete format-migration tool. Torch checkpoints are written with atomic replacement and contain LM, Router, feature projection, collaboration layer, Value region, and optimizer states; manifest, version migration, and checksums still need improvement.

Recommendations:
- Keep a framework-independent request/response schema and select a lightweight serving framework for an HTTP adapter if needed.
- The API should validate `query/context/debug/geometry/physical` input and specify error codes, timeouts, and normal/debug response schemas.
- Checkpoint manifest records tokenizer, model, logic regions, configuration, source, and checksum; accept only trusted checkpoints and retain `weights_only` loading.
- Set `.env` `LCLM_DEVICE` according to the machine’s actual accelerator; do not mistake an available CUDA build for an available GPU.

Acceptance: Before/after save-load, fixed-sample routing/answers and every optimizer step are consistent; invalid versions/corrupt files produce clear errors; API contract tests pass.

### 21.9 Recommended MVP Order and Current Boundaries

Proceed in dependency order rather than pursuing general capability all at once:

1. Stabilize data/interface schemas; improve checkpoint manifest, corrupt-file checks, and full-region/optimizer-state round-trip.
2. A native PyTorch Decoder-only LM and byte tokenizer independent of Transformers already provide a baseline; later evaluate subword tokenization and larger model scales once model/device budgets are clear.
3. Train Key/Router using independent query-region labels; add a hard-negative dataset and Recall@K acceptance while keeping answer-loss gradients isolated.
4. Extend Value Reader so training data can produce structured claims/evidence; make collaboration results materially feed the answer plan/generation rather than serving only as a debug feature.
5. Complete regression and rollback for semantic incremental clustering and merge/expansion policies; strengthen conflict judgment and image/physical-feature benchmarks.
6. Finally implement HTTP serving, batching, performance, and scale testing for multi-turn dialogue.

The current main implementation is a “small-scale, from-scratch LCLM prototype using native PyTorch without Transformers”; the old NumPy implementation remains a concept test. It must not be called a general language model or production-grade system. Accept each stage against independent metrics. Current capabilities include a byte-level causal LM, JSONL training entry point, trainable prototypes for region routing/collaboration, and checkpoint round-trip, but domain generalization, semantic extraction by Value, robust contradiction verification, large-scale training, and HTTP serving remain short of the design goals.

## 22. Conclusion

LCLM’s target architecture remains “Key routing + Value representation + regional collaboration + structured expression,” but current code covers only some proof-of-concept paths. The next priorities should be a trainable language-model backbone, genuine Value learning, independent Router supervision, reliable claim/conflict verification, and a reproducible data pipeline; image/text output and deployment APIs should follow once the model interface is stable.

## 23. Training and Testing with the SoulChat Corpus

The corpus is `corpus/SoulChatCorpus-sft-multi-Turn.json` (ModelScope `YIRONGCHEN/SoulChatCorpus`, original file about 907 MB). To control CPU training cost, 20,000 conversations were selected from all 258,353 using a fixed SHA-256 order and converted to `corpus/soulchat_sample.jsonl`. See `corpus/README.md` for reproducible data notes, license reminders, and complete commands.

After 8,000 training steps, byte-level validation loss on the 1,000-conversation holdout set was 1.9984; a randomly initialized model with the same seed had loss 5.5503 on the same validation set. The checkpoint is saved at `models/soulchat-sample.pt` (24,928 parameters) and can be loaded and used to generate with `TorchLCLM.load()`. Generated held-out dialogue was valid UTF-8 but incoherent; this validates only the training pipeline and loss, not empathy, safety, or clinical capability. The data concerns mental-health dialogue; model outputs are not a substitute for professional advice.

Note: the 8,000-step metrics above come from the old next-byte training method. The Web workbench now defaults to prompt/response SFT and also has historical QA from the training subset in a BM25 retrieval index; an exactly identical question can replay the historical response, while high-confidence near neighbors are only used as generation context. Near-neighbor retrieval without human relevance labels is not guaranteed to be semantically relevant; the new SFT model has not received large-scale human quality evaluation, so this does not justify claiming that answer coherence meets the target.

Confirmed current training defects and improvements: the old model treated the entire multi-turn conversation as ordinary byte prediction, without distinguishing user and assistant; the model also has only about 25K parameters, the byte tokenizer is inefficient for Chinese sequences, context=128, and training data is only 20,000 of the total 258,353 conversations. Web training now defaults to SFT with supervision over the answer span and creates a `.retrieval.json` sidecar index for the training split. A new SFT checkpoint still needs to be trained; the previously generated `soulchat-sample.pt` does not automatically gain these training improvements or the retrieval index.

Web SFT constructs user-prompt → assistant-response examples by turn, computes loss only on answer tokens, trains with random minibatches, and computes validation loss on held-out response pairs. Long prompts are truncated from the left; an overlong response retains its beginning. The SFT checkpoint also saves an index with the same basename and `.retrieval.json` extension. The `python -m lclm.train` CLI still uses a whole-text next-byte objective and is not equivalent to Web SFT.

In a fixed holdout of the current 19,996 samples, a check of 100 questions found about 9% coverage at retrieval threshold 0.85, and about 44% of candidates exactly matched the original holdout question text; at threshold 0.95, coverage was about 4%, and all accepted candidates were verbatim questions. Exact text matching is only a proxy metric, not human semantic-relevance labeling; the quality of approximate retrieval has not yet been established. At present, only exactly normalized identical questions directly replay the response in the data; approximate candidates are injected as prompt references only when the score is high and discriminative, otherwise they are not injected. See “Diagnosis and Current Fixes for Incoherent Dialogue” in `DESIGN.md` for detailed issue lists and recommendations.

## 24. Load and Test a Trained Model

The example checkpoint currently available is `models/soulchat-sample.pt`. From the repository root, run the following command to load and generate text on CPU:

```bash
PYTHONPATH=src ./.lclm/bin/python - <<'PY'
from lclm.torch_lclm import TorchLCLM

model = TorchLCLM.load("models/soulchat-sample.pt", device="cpu")
print("training step:", model.trainer.step)
print("parameter count:", model.model.num_parameters())
print(model.generate("<user> 我最近总是很焦虑，不知道怎么缓解。\n<assistant>", max_new_tokens=80, temperature=0.7, top_k=20))
PY
```

Training checkpoints are saved under `models/` by default. To use another file, change the path passed to `TorchLCLM.load()`. CPU is the default available device; specify `device="cuda"` only if PyTorch detects CUDA.

### HTTP API

Start the service:

```bash
PYTHONPATH=src ./.lclm/bin/python -m lclm.serve \
  --checkpoint models/soulchat-sample.pt \
  --host 127.0.0.1 --port 8000 --device cpu
```

After the service starts, request generation from another terminal:

```bash
curl -X POST http://127.0.0.1:8000/generate \
  -H 'Content-Type: application/json' \
  -d '{"query":"<user> 我最近有些焦虑，该如何缓解？\n<assistant>","max_new_tokens":80,"debug":true}'
```

The response is JSON; `answer` contains generated text, and `debug: true` additionally includes a structured execution trace. Press `Ctrl+C` to stop the service.

### Web Workbench

Start the local Web page (by default it listens only on the local machine at `127.0.0.1:8001`):

```bash
PYTHONPATH=src ./.lclm/bin/python -m lclm.web_app --host 127.0.0.1 --port 8001 --device cpu
```

Open `http://127.0.0.1:8001` in a browser. The page can load existing `.pt` checkpoints from `models/`, test multi-turn dialogue, select JSON/JSONL corpora under `corpus/` to start background training, and show step count, live loss, validation loss, and training-sample count. Large SoulChat JSON is parsed as a stream and up to 20,000 conversations are sampled by seed, avoiding loading the entire roughly 907 MB source file into memory. Web training writes a new checkpoint and does not overwrite the source model. After training, refresh the model list and load the new model.

This page is a single-user local experiment tool and has no authentication; do not change the listening address to a public interface or expose it to an untrusted network. Outputs from SoulChat and other mental-health corpora have not been clinically validated and are not professional advice.

Run the project tests:

```bash
PYTHONPATH=src ./.lclm/bin/python -m unittest discover -s tests -v
```

### Capability Notes

`wikitext2-sample.pt` and `soulchat-sample.pt` are both small models for validating the training pipeline, not general language models; the former uses an English WikiText-2 subset and the latter a Chinese SoulChat subset. They are for testing checkpoint loading and generation paths; generated text may remain unreadable even when training loss decreases. UTF-8 byte generation applies validity constraints, but this only prevents invalid UTF-8 bytes and does not improve the model’s language capability. The existing `soulchat-sample.pt` remains the old next-byte checkpoint; to test the new SFT and retrieval behavior, first train and load a new checkpoint in the Web workbench.
