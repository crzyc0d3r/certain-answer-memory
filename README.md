# certain-answer-memory

**Consistent Query Answering Memory Under Partial Evidence Orders**

Versioned key-constraint memory store with partial priority ordering, dependency derivation rules, and preferred-repair certain-answer evaluation.

- **Upstream Reference**: [arXiv:2612.24625 (Abstract)](https://arxiv.org/abs/2612.24625) | [arXiv:2612.24625v1 (HTML)](https://arxiv.org/html/2612.24625v1)
- **Runtime**: Python $\ge 3.10$, standard library only (`requirements.txt` has zero third-party dependencies).

---

## Problem Statement

Persistent agent memories typically assume conflicts among remembered facts always admit a single total-order winner—such as last-write-wins timestamps, insertion sequence tie-breaking, or heuristic model guesses. In practice, operational and conversational evidence is **partially ordered**:

1. **Undated claims**: Notes and extracted facts frequently lack reliable timestamps (`valid_time = None`).
2. **Heterogeneous trust tiers**: Verified audit records outrank conversational notes, while two independent reports at the same trust tier may conflict without ordering metadata.
3. **Versioned deletions & chained dependencies**: Retractions compete with assertions under the same evidence order, and uncertainty on an upstream key propagates through multi-hop derivation rules (sometimes diverging, sometimes converging downstream).

When incomparable versions conflict, picking an arbitrary winner silently fabricates unsupported answers and becomes sensitive to insertion order. `certain-answer-memory` models memory as a **prioritized functional key-constraint database** and answers rooted path queries using **Consistent Query Answering (CQA)** over all maximal preferred repairs—returning `CERTAIN` if and only if every preferred repair agrees, and abstaining with `UNDETERMINED` plus a minimal conflict witness otherwise.

---

## Formal Model

### 1. Functional Key Schema & Content-Addressed Store
Every key $K = (\text{entity}, \text{attribute})$ satisfies a functional constraint (at most one active value in any consistent world). Stored versions are content-addressed via SHA-256 digests so internal state, repair identifiers, query outputs, and conflict witnesses are strictly **order-independent** across arbitrary insertion permutations:

- **Fact version**: $f = (K, v, \tau, t)$ with non-null value $v$, integer trust tier $\tau \in \mathbb{Z}$, and optional timestamp $t \in \mathbb{R} \cup \{\bot\}$.
- **Deletion version**: $d = (K, \bot_{\text{del}}, \tau, t)$ retracting key $K$ at trust tier $\tau$ and optional timestamp $t$.
- **Dependency rule**: $R : (K_1, \dots, K_m) \to K_{\text{target}}$ deriving target `FactVersion` candidates inside each repair branch with weakest-link trust propagation $\tau_{\text{derived}} = \min(\tau_R, \min_i \tau_i)$ and timestamp $\max_i t_i$ when all antecedents are dated (or $\bot$ if any antecedent is undated).

### 2. Partial Priority Order ($\succ$)
For any two versions $u, w$ competing on the same functional key $K$, $u$ **strictly dominates** $w$ ($u \succ w$) iff:

$$u.\tau > w.\tau \quad \lor \quad \bigl(u.\tau = w.\tau \;\land\; u.t \neq \bot \;\land\; w.t \neq \bot \;\land\; u.t > w.t\bigr)$$

Undated versions ($t = \bot$) at equal trust—or distinct claims sharing identical $(\tau, t)$—are **incomparable** ($u \not\succ w$ and $w \not\succ u$).

### 3. Maximal Preferred Repairs & Dependency Closure
Keys are partitioned into independent dependency components and topologically stratified via Tarjan's Strongly Connected Components (with bounded fixed-point convergence for cyclic rules). At each stratum, dominated versions on key $K$ are pruned to $\max_{\succ}(V_K)$ and grouped by distinct outcome state (`VALUE(v)` vs `DELETED`), branching partial worlds into the exact set of maximal preferred repairs $\mathcal{I}_{\succ}(\mathcal{M})$.

### 4. Certain-Answer Path Query Evaluation
Given a rooted functional path query $q = e_0 . a_1 . a_2 \dots a_k$:

- If $\forall I_1, I_2 \in \mathcal{I}_{\succ}(\mathcal{M}),\; q(I_1) = q(I_2) = y$, the engine returns `CertainResult(status="CERTAIN", value=y, witnesses=(), repair_count=N)`.
- Otherwise, the engine returns `CertainResult(status="UNDETERMINED", value=None, witnesses=W, repair_count=N)`, where $W$ projects out unrelated store keys and strips shared non-conflicting path prefixes to pinpoint the minimal root `divergence_key` and causal lineage for each distinct candidate value.

---

## Architecture Pipeline

```mermaid
flowchart LR
    A["Raw Transcript or API Calls"] --> B["TranscriptAdapter (LLM HTTP or Deterministic Parser)"]
    B --> C["MemoryStore (Content-Addressed Facts, Deletions, Rules)"]
    C --> D["Partial-Order Comparator & DAG Pruner (trust, valid_time)"]
    D --> E["Tarjan SCC & Dependency Closure Across Repair Branches"]
    E --> F["Maximal Preferred Repairs"]
    F --> G["Rooted PathQuery Evaluator"]
    G --> H{"All Preferred Repairs Agree?"}
    H -- "Yes" --> I["CertainResult: CERTAIN + Deterministic Value"]
    H -- "No" --> J["CertainResult: UNDETERMINED + Minimal Conflict Witnesses"]
```

---

## CODE MAP

| File | Responsibility |
| :--- | :--- |
| `certain_answer_memory/__init__.py` | Public package exports for store types, priority comparators, repair generators, query results, and transcript adapters. |
| `certain_answer_memory/store.py` | Order-independent `MemoryStore`, `FactKey`, content-addressed `FactVersion` & `DeletionVersion`, and `DependencyRule` definitions. |
| `certain_answer_memory/repairs.py` | Strict partial-order comparator (`strictly_dominates`), dominance DAG builder, Tarjan SCC topological dependency closure, and maximal preferred-repair generator. |
| `certain_answer_memory/query.py` | Rooted `PathQuery` parser/evaluator, component-factorized repair evaluation, `CertainResult`, and minimal causal `ConflictWitness` extraction. |
| `certain_answer_memory/llm_adapter.py` | Optional stdlib `urllib.request` JSON adapter (`OPENAI_API_KEY` / `ANTHROPIC_API_KEY`) with automatic deterministic rule-based transcript and question parsing fallback. |
| `certain_answer_memory/cli.py` | Command-line runner supporting `--demo`, `--transcript`, `--query`, `--show-repairs`, and `--json`. |
| `certain_answer_memory/__main__.py` | Module entry point enabling `python -m certain_answer_memory`. |
| `tests/__init__.py` | Unit test package marker. |
| `tests/test_certain_answer_memory.py` | Verification suite covering 720-permutation order independence, partial-order abstention, multi-hop convergent/divergent dependency cascades, deletions, and adapter fallback. |

---

## Run & Test Instructions

### 1. Run the Built-in Demonstration CLI
```bash
python -m certain_answer_memory --demo
python -m certain_answer_memory --demo --json
```

### 2. Query a Transcript From the Command Line
```bash
python -m certain_answer_memory \
  --transcript "[note] app.region = us-east
[note] app.region = us-west
RULE app.region -> app.country: us-east => US, us-west => US" \
  --query "app.region" \
  --query "What is app's country?" \
  --show-repairs
```

### 3. Run the Unit Test Suite
```bash
python -m unittest discover -s tests -v
```

### 4. Python API Usage
```python
from certain_answer_memory import MemoryStore, evaluate_query

store = MemoryStore()
store.add_fact("cluster.node", "node-eu-a", trust=2)
store.add_fact("cluster.node", "node-eu-b", trust=2)
store.add_rule(
    "cluster.node",
    "cluster.rack",
    mapping={"node-eu-a": "rack-1", "node-eu-b": "rack-2"},
)
store.add_rule(
    "cluster.rack",
    "cluster.jurisdiction",
    mapping={"rack-1": "EU-GDPR", "rack-2": "EU-GDPR"},
)

print(evaluate_query(store, "cluster.rack"))
# CertainResult(status='UNDETERMINED', value=None, witnesses=(...), repair_count=2)

print(evaluate_query(store, "cluster.jurisdiction"))
# CertainResult(status='CERTAIN', value='EU-GDPR', witnesses=(), repair_count=2)
```

### 5. Optional Environment-Variable LLM Adapter
When no API keys are configured, `TranscriptAdapter` automatically uses the deterministic rule-based parser with zero network calls. To enable live LLM extraction and natural-language query translation via stdlib `urllib.request`:

```bash
# Option A: OpenAI Chat Completions API
export OPENAI_API_KEY="sk-..."
export OPENAI_MODEL="gpt-4o-mini"

# Option B: Anthropic Messages API
export ANTHROPIC_API_KEY="sk-ant-..."
export ANTHROPIC_MODEL="<configured-provider-model-id>"
```

---

## References

- *Consistent Query Answering Memory Under Partial Evidence Orders*, [https://arxiv.org/abs/2612.24625](https://arxiv.org/abs/2612.24625) ([HTML version](https://arxiv.org/html/2612.24625v1)).
