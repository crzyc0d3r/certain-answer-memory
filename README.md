# certain-answer-memory

**Consistent Query Answering Memory Under Partial Evidence Orders**

Versioned key-constraint memory store with partial priority ordering, dependency derivation rules, and preferred-repair certain-answer evaluation.

- **Upstream Reference**: [arXiv:2612.24625 (Abstract)](https://arxiv.org/abs/2612.24625) | [arXiv:2612.24625v1 (HTML)](https://arxiv.org/html/2612.24625v1)
- **Runtime**: Python 3.10 or newer, standard library only (`requirements.txt` has zero third-party dependencies).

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
Every key $`K = (\text{entity}, \text{attribute})`$ satisfies a functional constraint (at most one active value in any consistent world). Stored versions are content-addressed via SHA-256 digests so internal state, repair identifiers, query outputs, and conflict witnesses are strictly **order-independent** across arbitrary insertion permutations:

- **Fact version**: $`f = (K, v, \tau, t)`$ with non-null value $`v`$, integer trust tier $`\tau \in \mathbb{Z}`$, and optional timestamp $`t \in \mathbb{R} \cup \{\bot\}`$.
- **Deletion version**: $`d = (K, \bot_{\text{del}}, \tau, t)`$ retracting key $`K`$ at trust tier $`\tau`$ and optional timestamp $`t`$.
- **Dependency rule**: $`R : (K_1, \dots, K_m) \to K_{\mathrm{target}}`$ derives a `FactVersion` inside each repair branch. The default trust is $`\min_i \tau_i`$, capped at the rule's trust $`\tau_R`$ when specified. With `trust_policy="fixed"`, trust is always $`\tau_R`$. The timestamp is $`\max_i t_i`$ if all inputs are dated and $`\bot`$ otherwise.

### 2. Partial Priority Order
For versions $`u`$ and $`w`$ of the same key, higher trust wins. At equal trust, a later timestamp wins only if both versions are dated. The strict priority relation is

```math
\begin{aligned}
u \succ w \iff {} & \tau_u > \tau_w \\[4pt]
& \lor \bigl(\tau_u = \tau_w \land t_u \ne \bot \land t_w \ne \bot \land t_u > t_w\bigr).
\end{aligned}
```

Undated versions ($`t = \bot`$) at equal trust—or distinct claims sharing identical $`(\tau, t)`$—are **incomparable** ($`u \not\succ w`$ and $`w \not\succ u`$).

### 3. Maximal Preferred Repairs & Dependency Closure
Keys are partitioned into independent dependency components and topologically stratified via Tarjan's Strongly Connected Components (with bounded fixed-point convergence for cyclic rules). At each stratum, dominated versions on key $`K`$ are pruned to $`\max_{\succ}(V_K)`$ and grouped by distinct outcome state (`VALUE(v)` vs `DELETED`), branching partial worlds into the exact set of maximal preferred repairs $`\mathcal{I}_{\succ}(\mathcal{M})`$.

### 4. Certain-Answer Path Query Evaluation
A rooted query $`q = e_0.a_1.a_2 \dots a_k`$ follows attributes starting at $`e_0`$.

- If the same value $`y`$ satisfies $`q(I)=y`$ for every repair $`I \in \mathcal{I}_{\succ}(\mathcal{M})`$, the engine returns `CertainResult(status="CERTAIN", value=y, witnesses=(), repair_count=N)`.
- Otherwise, the engine returns `CertainResult(status="UNDETERMINED", value=None, witnesses=W, repair_count=N)`, where $`W`$ projects out unrelated store keys and strips shared non-conflicting path prefixes to pinpoint the minimal root `divergence_key` and causal lineage for each distinct candidate value.

---

## Architecture Pipeline

![A query is certain only when every preferred repair yields the same result.](docs/architecture.svg)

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
| `docs/architecture.svg` | Vector pipeline diagram illustrating repair pruning, dependency closure, and certain-answer evaluation. |
| `use_cases/__init__.py` | Practical operational use-case exports and deterministic runner (`run_all_use_cases`). |
| `use_cases/__main__.py` | Command-line runner enabling `python -m use_cases [--json] [--seed N] [--case SLUG]`. |
| `use_cases/incident_escalation.py` | Production incident on-call escalation & runbook routing with multi-hop path queries, convergent SLA derivation, SRE overrides, and order-invariance verification. |
| `use_cases/entitlement_audit.py` | Zero-trust IAM entitlement compliance auditing with multi-source policy rules, diamond correlation, revocation cascades, transcript ingestion, and priority DAG metrics. |
| `use_cases/deployment_reconciliation.py` | Multi-region agent deployment & config reconciliation with dated-vs-undated hotfix conflicts, diamond compatibility invariants, bidirectional cyclic failover rules, and explicit pins. |
| `benchmarks/__init__.py` | Benchmark package exports (`NaiveLWWStore`, `run_benchmarks`). |
| `benchmarks/bench_use_cases.py` | Offline latency, peak-memory, and soundness benchmark suite comparing `certain_answer_memory` against a trust/timestamp-aware Last-Write-Wins baseline. |
| `tests/__init__.py` | Unit test package marker. |
| `tests/test_certain_answer_memory.py` | Core verification suite covering 720-permutation order independence, partial-order abstention, multi-hop convergent/divergent dependency cascades, cyclic SCCs, deletions, and adapter fallback. |
| `tests/test_use_cases.py` | End-to-end unit tests for all three practical use cases, input validation, defensive copying, `PYTHONHASHSEED` invariance, and offline benchmark contracts. |

---

## Practical Use Cases

The `use_cases/` package implements three standalone, offline operational workflows that exercise different combinations of `certain_answer_memory`'s core mechanisms:

1. **Production Incident On-Call Escalation & Runbook Routing (`use_cases/incident_escalation.py`)**
   - Ingests conflicting undated Slack notes, dated CMDB syncs, versioned pager retirements (`DeletionVersion`), and authoritative SRE commander overrides into `MemoryStore`.
   - Evaluates 3-hop rooted `PathQuery` chains (`<service>.owner_team.primary_oncall.pager_channel`) alongside derived `compliance_sla` rules, abstaining (`HOLD_AND_ESCALATE_IC`) with stripped minimal `ConflictWitness` diagnostics when ownership diverges while still deriving convergent `CERTAIN` SLAs, then verifying exact transition to `AUTO_PAGE` / `FALLBACK_BACKUP_ROTATION` after overrides and across shuffled ingestion orders.

2. **Zero-Trust Identity & Access Entitlement Compliance Auditing (`use_cases/entitlement_audit.py`)**
   - Combines structured directory records with offline audit-ticket transcripts parsed by `TranscriptAdapter` and entity-verified natural-language queries translated by `translate_question_deterministic`.
   - Exercises multi-source `DependencyRule` policies (`(role, clearance) -> prod_db_access`), genuine two-axis diamond branch correlation (`u_ben`: `iam_profile -> {role, clearance} -> prod_db_access`, where conflicting profiles `oncall_dba_l2 -> (dba, L2)` and `senior_dev_l3 -> (developer, L3)` leave both `role` and `clearance` `UNDETERMINED` while converging to `CERTAIN("READ_ONLY")`, whereas uncorrelated Cartesian cross-pairs `(dba, L3) -> ALLOW` and `(developer, L2) -> DENY` would diverge), authoritative offboarding revocation cascades (`DENY`), incomparable undated revocations (`QUARANTINE_REVIEW`), priority DAG pruning metrics (`build_priority_dag`), and component factorization (`connected_key_components`, `count_preferred_repairs`, `generate_component_repairs`).

3. **Multi-Region Agent Deployment & Config Reconciliation (`use_cases/deployment_reconciliation.py`)**
   - Reconciles out-of-order regional agent reports, active dated CI manifests vs. undated emergency hotfix notes (`maximal_undominated_versions`), branch-correlated diamond slot-compatibility invariants (`schema_compatible = True` even under slot conflict), bidirectional reinforcing cyclic failover rules (`active_region <-> failover_region` solved via Tarjan SCC fixed-point closure, including `dr-standby-svc` which reports only `failover_region` and relies on the reverse `failover_region -> active_region` edge to derive `active_region` and `tls_profile`), explicit high-trust canary endpoint pins, and 3-hop TLS rollout gating (`<app>.active_region.ingress_gw.tls_profile`).

### Run Practical Use Cases
```bash
python -m use_cases
python -m use_cases --json --seed 42
python -m use_cases --case incident_escalation --json
```

---

## Benchmarks

`benchmarks/bench_use_cases.py` measures real wall-clock execution latency (`time.perf_counter`, untimed warmup, `tracemalloc` isolated to a dedicated memory pass) and compares `certain_answer_memory` against `NaiveLWWStore`—a trust- and timestamp-aware Last-Write-Wins baseline that breaks incomparable partial-order conflicts by arrival order—comparing canonical ingestion against 12 non-canonical permutations (1 reversed and 11 seeded-shuffled; 13 orderings evaluated in total). Ground-truth ambiguity and expected values are computed by an independent repair-multiplicity oracle (`generate_preferred_repairs` resolved directly over repair branch maps, independent of `evaluate_query`) to empirically measure exact-match accuracy on certain queries, unsafe-guess rates on ambiguous queries, whole-workload order invariance, and per-query order invariance.

### Run Benchmarks
```bash
python -m benchmarks.bench_use_cases
python -m benchmarks.bench_use_cases --json --runs 20 --seed 42
```

### Measured Local Results (`--runs 20 --seed 42`, Python 3.13.9, Windows, offline)

| Use Case | Queries (Certain / Ambig.) | Preferred Repairs | Mean (ms) | P50 (ms) | P95 (ms) | Throughput (ops/s) | Peak Mem (KB) | Unsafe Guess Rate (Certain vs. LWW) | Whole-Workload Order Inv. (Certain vs. LWW) | Per-Query Order Inv. (Certain vs. LWW) | Naive LWW Mean (ms) / Peak (KB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `incident_escalation` | 20 (12 / 8) | 64 | 5.56 | 5.60 | 5.75 | 179.8 | 105.8 | 0.0% vs. 100.0% | 100.0% vs. 0.0% | 100.0% vs. 60.0% | 0.46 / 7.5 |
| `entitlement_audit` | 30 (22 / 8) | 16 | 6.43 | 6.43 | 6.63 | 155.6 | 68.0 | 0.0% vs. 100.0% | 100.0% vs. 0.0% | 100.0% vs. 73.3% | 0.47 / 7.4 |
| `deployment_reconciliation` | 54 (45 / 9) | 32 | 21.08 | 21.13 | 21.58 | 47.4 | 170.4 | 0.0% vs. 100.0% | 100.0% vs. 0.0% | 100.0% vs. 83.3% | 2.24 / 20.9 |

> **Latency vs. Soundness Tradeoff**: `NaiveLWWStore` executes in ~0.5–2.2 ms (~7–21 KB peak) because it collapses each key into a single arrival-order guess—achieving **100.0% exact match on certain queries** across permutations, but producing **100.0% unsafe guesses** on partially ordered conflicts, **0.0% whole-workload order invariance**, and **60.0%–83.3% per-query order invariance** (flipping on 100% of ambiguous queries across permutations). `certain_answer_memory` trades ~5.6–21.1 ms (~68–170 KB peak) per full multi-entity reconciliation pass for **100.0% exact match on certain queries**, **0.0% unsafe guesses**, minimal causal conflict witnesses, and **100.0% whole-workload and per-query permutation invariance**.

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
