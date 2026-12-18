"""Honest offline benchmarks for practical use cases built on certain_answer_memory.

Measures real wall-clock latency (`time.perf_counter`) and peak allocation memory
(`tracemalloc`, isolated from the timing pass) for each practical use case, and
empirically scores both `certain_answer_memory` and a realistic trust-and-timestamp-aware
Last-Write-Wins (LWW) baseline against an independent repair-multiplicity oracle across
permuted ingestion orders.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
import tracemalloc
from typing import Any, Callable, Mapping, Sequence

from certain_answer_memory import (
    DeletionVersion,
    DependencyRule,
    FactKey,
    FactVersion,
    MemoryStore,
    PathQuery,
    canonical_value_token,
    count_preferred_repairs,
    evaluate_query,
    generate_preferred_repairs,
)
from use_cases import (
    deployment_reconciliation,
    entitlement_audit,
    incident_escalation,
)


class NaiveLWWStore:
    """Realistic trust/timestamp-aware Last-Write-Wins baseline (total-order guesser).

    Respects higher trust and later valid_time when both versions are dated, but
    silently breaks incomparable partial-order conflicts (undated notes,
    dated-vs-undated hotfixes, equal-trust undated deletions) by overwriting with
    the most recently inserted record rather than preserving ambiguity.
    """

    def __init__(self) -> None:
        self._active: dict[FactKey, FactVersion | DeletionVersion] = {}
        self._rules: list[DependencyRule] = []

    def _should_replace(
        self,
        existing: FactVersion | DeletionVersion | None,
        incoming: FactVersion | DeletionVersion,
    ) -> bool:
        if existing is None:
            return True
        if incoming.trust > existing.trust:
            return True
        if incoming.trust < existing.trust:
            return False
        if incoming.valid_time is not None and existing.valid_time is not None:
            return incoming.valid_time >= existing.valid_time
        # Incomparable partial-order case -> naive LWW silently picks the newer arrival
        return True

    def ingest_items(
        self,
        items: Sequence[FactVersion | DeletionVersion | DependencyRule],
    ) -> None:
        for item in items:
            if isinstance(item, DependencyRule):
                self._rules.append(item)
            else:
                cur = self._active.get(item.key)
                if self._should_replace(cur, item):
                    self._active[item.key] = item

        # Propagate rules iteratively up to fixed point over the single guessed world
        for _ in range(max(1, len(self._rules) + 2)):
            changed = False
            for rule in self._rules:
                src_versions: list[FactVersion] = []
                ready = True
                for src_key in rule.source_keys:
                    ver = self._active.get(src_key)
                    if ver is None or not isinstance(ver, FactVersion):
                        ready = False
                        break
                    src_versions.append(ver)
                if not ready:
                    continue
                derived = rule.derive_version(src_versions)
                if derived is None:
                    continue
                cur_target = self._active.get(rule.target_key)
                if cur_target is None or (
                    cur_target.outcome_token != derived.outcome_token
                    and self._should_replace(cur_target, derived)
                ):
                    self._active[rule.target_key] = derived
                    changed = True
            if not changed:
                break

    def query_path(self, query: PathQuery | str) -> Any:
        pq = PathQuery.parse(query)
        entity = pq.root
        for idx, attr in enumerate(pq.path):
            ver = self._active.get(FactKey(entity=entity, attribute=attr))
            if ver is None or ver.is_deletion or ver.value is None:
                return None
            if idx == len(pq.path) - 1:
                return ver.value
            if isinstance(ver.value, str) and ver.value.strip():
                entity = ver.value.strip()
            elif isinstance(ver.value, int) and not isinstance(ver.value, bool):
                entity = str(ver.value)
            else:
                return None
        return None


def _percentile(sorted_samples: Sequence[float], pct: float) -> float:
    if not sorted_samples:
        raise ValueError("Cannot compute percentile of empty samples.")
    if len(sorted_samples) == 1:
        return sorted_samples[0]
    pos = (len(sorted_samples) - 1) * (pct / 100.0)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_samples[lo]
    weight = pos - lo
    return sorted_samples[lo] * (1.0 - weight) + sorted_samples[hi] * weight


def _measure_peak_memory_kb(fn: Callable[[], Any]) -> float:
    """Measure peak allocation in KB without disrupting caller-owned tracemalloc sessions.

    When the caller already owns an active `tracemalloc` session, avoid calling
    `tracemalloc.reset_peak()` (which would discard the caller's historical peak)
    and instead compute positive allocation deltas across `take_snapshot()` while
    the callable's return value remains live.
    """
    was_tracing = tracemalloc.is_tracing()
    if was_tracing:
        snap_before = tracemalloc.take_snapshot()
        result = fn()
        snap_after = tracemalloc.take_snapshot()
        del result
        delta_bytes = sum(
            stat.size_diff
            for stat in snap_after.compare_to(snap_before, "filename")
            if stat.size_diff > 0
            and (
                not stat.traceback
                or stat.traceback[0].filename != tracemalloc.__file__
            )
        )
        return round(max(delta_bytes / 1024.0, 0.001), 3)

    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        result = fn()
        _, peak_bytes = tracemalloc.get_traced_memory()
        del result
    finally:
        tracemalloc.stop()
    return round(max(peak_bytes / 1024.0, 0.001), 3)


def _resolve_path_on_branches(
    branches: Mapping[FactKey, Any],
    query: PathQuery,
) -> Any:
    """Independently resolve a rooted PathQuery directly over a repair's branch mapping."""
    entity = query.root
    for idx, attr in enumerate(query.path):
        branch = branches.get(FactKey(entity=entity, attribute=attr))
        if branch is None or branch.is_absent or branch.is_deleted or branch.value is None:
            return None
        if idx == len(query.path) - 1:
            return branch.value
        val = branch.value
        if isinstance(val, str) and val.strip():
            entity = val.strip()
        elif isinstance(val, int) and not isinstance(val, bool):
            entity = str(val)
        else:
            return None
    return None


def _independent_ground_truth(
    items: Sequence[FactVersion | DeletionVersion | DependencyRule],
    queries: Sequence[PathQuery],
) -> list[dict[str, Any]]:
    """Compute independent repair-multiplicity ground truth without invoking `evaluate_query`."""
    oracle_store = MemoryStore().clone_from_items(items)
    repairs = generate_preferred_repairs(oracle_store)
    ground_truth: list[dict[str, Any]] = []
    for query in queries:
        outcomes: dict[str, Any] = {}
        for repair in repairs:
            val = _resolve_path_on_branches(repair.branches, query)
            outcomes[canonical_value_token(val)] = val
        if len(outcomes) == 1:
            sole_token, sole_val = next(iter(outcomes.items()))
            ground_truth.append(
                {
                    "ambiguous": False,
                    "expected_value": sole_val,
                    "expected_token": sole_token,
                    "outcome_tokens": {sole_token},
                }
            )
        else:
            ground_truth.append(
                {
                    "ambiguous": True,
                    "expected_value": None,
                    "expected_token": None,
                    "outcome_tokens": set(outcomes.keys()),
                }
            )
    return ground_truth


def _is_explicit_abstention(value: Any) -> bool:
    if value == "UNDETERMINED":
        return True
    if isinstance(value, Mapping) and value.get("status") == "UNDETERMINED":
        return True
    if getattr(value, "status", None) == "UNDETERMINED":
        return True
    return False


def _is_abstaining_value(value: Any, oracle_tokens: set[str]) -> bool:
    """Return True iff `value` represents abstention rather than picking a competing branch.

    Explicit `"UNDETERMINED"` markers always count as abstention. Returning `None`
    counts as abstention only when `None` is NOT itself one of the competing branch
    outcomes in `oracle_tokens` (e.g., on a deletion conflict `{ALLOW, None}`, returning
    `None` silently picks the deleted branch rather than abstaining).
    """
    if _is_explicit_abstention(value):
        return True
    if value is None and canonical_value_token(None) not in oracle_tokens:
        return True
    return False


def _naive_made_unsafe_guess(
    observed_values: Sequence[Any],
    oracle_tokens: set[str],
) -> bool:
    """Return True iff the naive baseline emitted a non-abstaining answer on an ambiguous query."""
    if not observed_values:
        return False
    return not all(_is_abstaining_value(v, oracle_tokens) for v in observed_values)


def _prepare_incident_workload(
    seed: int,
) -> tuple[list[FactVersion | DeletionVersion | DependencyRule], list[PathQuery]]:
    scenario = incident_escalation.build_incident_scenario(seed=seed, num_services=10)
    items = incident_escalation.scenario_to_items(scenario)
    queries: list[PathQuery] = []
    for svc in scenario["services"]:
        queries.append(PathQuery(root=svc, path=("owner_team", "primary_oncall", "pager_channel")))
        queries.append(PathQuery(root=svc, path=("compliance_sla",)))
    return items, queries


def _prepare_entitlement_workload(
    seed: int,
) -> tuple[list[FactVersion | DeletionVersion | DependencyRule], list[PathQuery]]:
    scenario = entitlement_audit.build_entitlement_scenario(seed=seed, num_principals=10)
    items = entitlement_audit.scenario_to_items(scenario)
    queries: list[PathQuery] = []
    for principal in scenario["principals"]:
        queries.append(PathQuery(root=principal, path=("prod_db_access",)))
        queries.append(PathQuery(root=principal, path=("role",)))
        queries.append(PathQuery(root=principal, path=("clearance",)))
    return items, queries


def _prepare_deployment_workload(
    seed: int,
) -> tuple[list[FactVersion | DeletionVersion | DependencyRule], list[PathQuery]]:
    scenario = deployment_reconciliation.build_deployment_scenario(seed=seed, num_apps=9)
    items = deployment_reconciliation.scenario_to_items(scenario)
    queries: list[PathQuery] = []
    for app in scenario["apps"]:
        queries.append(PathQuery(root=app, path=("release_slot",)))
        queries.append(PathQuery(root=app, path=("active_region",)))
        queries.append(PathQuery(root=app, path=("failover_region",)))
        queries.append(PathQuery(root=app, path=("schema_compatible",)))
        queries.append(PathQuery(root=app, path=("canary_endpoint",)))
        queries.append(PathQuery(root=app, path=("active_region", "ingress_gw", "tls_profile")))
    return items, queries


def _evaluate_certain_pass(
    items: Sequence[FactVersion | DeletionVersion | DependencyRule],
    queries: Sequence[PathQuery],
) -> tuple[MemoryStore, list[dict[str, Any]]]:
    store = MemoryStore().clone_from_items(items)
    results = [evaluate_query(store, q).to_dict() for q in queries]
    return store, results


def _evaluate_naive_pass_with_store(
    items: Sequence[FactVersion | DeletionVersion | DependencyRule],
    queries: Sequence[PathQuery],
) -> tuple[NaiveLWWStore, list[Any]]:
    naive = NaiveLWWStore()
    naive.ingest_items(items)
    results = [naive.query_path(q) for q in queries]
    return naive, results


def _evaluate_naive_pass(
    items: Sequence[FactVersion | DeletionVersion | DependencyRule],
    queries: Sequence[PathQuery],
) -> list[Any]:
    _, results = _evaluate_naive_pass_with_store(items, queries)
    return results


def _benchmark_single(
    slug: str,
    items: list[FactVersion | DeletionVersion | DependencyRule],
    queries: list[PathQuery],
    *,
    runs: int,
    seed: int,
) -> dict[str, Any]:
    # 1. Warmup pass (untimed) so module imports and caches stabilize fairly
    canonical_store, canonical_results = _evaluate_certain_pass(items, queries)
    canonical_naive = _evaluate_naive_pass(items, queries)

    # 2. Wall-clock timing pass (no new tracemalloc session started here)
    certain_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        _evaluate_certain_pass(items, queries)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        certain_ms.append(max(elapsed_ms, 1e-6))

    naive_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        _evaluate_naive_pass(items, queries)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        naive_ms.append(max(elapsed_ms, 1e-6))

    # 3. Dedicated peak memory passes via guarded tracemalloc
    peak_memory_kb = _measure_peak_memory_kb(lambda: _evaluate_certain_pass(items, queries))
    naive_peak_memory_kb = _measure_peak_memory_kb(
        lambda: _evaluate_naive_pass_with_store(items, queries)
    )

    # 4. Independent ground-truth repair-multiplicity oracle (never calls `evaluate_query`)
    ground_truth = _independent_ground_truth(items, queries)
    ambiguous_indices = [idx for idx, gt in enumerate(ground_truth) if gt["ambiguous"]]
    certain_indices = [idx for idx, gt in enumerate(ground_truth) if not gt["ambiguous"]]

    # 5. Soundness & order-invariance comparison across reversed + seeded permutations
    rng = random.Random(seed)
    orderings: list[list[FactVersion | DeletionVersion | DependencyRule]] = [list(reversed(items))]
    for _ in range(11):
        perm = list(items)
        rng.shuffle(perm)
        orderings.append(perm)

    perm_certain_runs: list[list[dict[str, Any]]] = []
    perm_naive_runs: list[list[Any]] = []
    certain_whole_hits = 0
    naive_whole_hits = 0
    canonical_naive_tokens = [canonical_value_token(v) for v in canonical_naive]

    for perm in orderings:
        _, perm_certain = _evaluate_certain_pass(perm, queries)
        perm_certain_runs.append(perm_certain)
        if perm_certain == canonical_results:
            certain_whole_hits += 1

        perm_naive = _evaluate_naive_pass(perm, queries)
        perm_naive_runs.append(perm_naive)
        if [canonical_value_token(v) for v in perm_naive] == canonical_naive_tokens:
            naive_whole_hits += 1

    # Per-query order invariance across all permutations
    certain_invariant_queries = sum(
        1
        for idx in range(len(queries))
        if all(perm_res[idx] == canonical_results[idx] for perm_res in perm_certain_runs)
    )
    naive_invariant_queries = sum(
        1
        for idx in range(len(queries))
        if all(
            canonical_value_token(perm_res[idx]) == canonical_naive_tokens[idx]
            for perm_res in perm_naive_runs
        )
    )

    # Empirically score both systems against the independent oracle across all orderings
    all_certain_runs = [canonical_results, *perm_certain_runs]
    all_naive_runs = [canonical_naive, *perm_naive_runs]
    certain_unsafe_guesses = sum(
        1
        for idx in ambiguous_indices
        if any(run[idx]["status"] != "UNDETERMINED" for run in all_certain_runs)
    )
    certain_exact_matches = sum(
        1
        for idx in certain_indices
        if all(
            run[idx]["status"] == "CERTAIN"
            and canonical_value_token(run[idx]["value"])
            == ground_truth[idx]["expected_token"]
            for run in all_certain_runs
        )
    )
    naive_certain_exact_matches = sum(
        1
        for idx in certain_indices
        if all(
            canonical_value_token(run[idx]) == ground_truth[idx]["expected_token"]
            for run in all_naive_runs
        )
    )
    naive_unsafe_guesses = sum(
        1
        for idx in ambiguous_indices
        if _naive_made_unsafe_guess(
            [run[idx] for run in all_naive_runs],
            ground_truth[idx]["outcome_tokens"],
        )
    )

    ambiguous_count = len(ambiguous_indices)
    certain_count = len(certain_indices)

    certain_ms_sorted = sorted(certain_ms)
    mean_ms = sum(certain_ms_sorted) / len(certain_ms_sorted)
    p50_ms = _percentile(certain_ms_sorted, 50.0)
    p95_ms = max(p50_ms, _percentile(certain_ms_sorted, 95.0))
    ops_per_sec = 1000.0 / mean_ms

    naive_ms_sorted = sorted(naive_ms)
    naive_mean_ms = sum(naive_ms_sorted) / len(naive_ms_sorted)
    naive_p50_ms = _percentile(naive_ms_sorted, 50.0)
    naive_p95_ms = max(naive_p50_ms, _percentile(naive_ms_sorted, 95.0))

    return {
        "slug": slug,
        "runs": runs,
        "mean_ms": round(mean_ms, 4),
        "p50_ms": round(p50_ms, 4),
        "p95_ms": round(p95_ms, 4),
        "ops_per_sec": round(ops_per_sec, 2),
        "peak_memory_kb": peak_memory_kb,
        "baseline": {
            "naive_lww_mean_ms": round(naive_mean_ms, 4),
            "naive_lww_p50_ms": round(naive_p50_ms, 4),
            "naive_lww_p95_ms": round(naive_p95_ms, 4),
            "naive_lww_peak_memory_kb": naive_peak_memory_kb,
        },
        "quality_metrics": {
            "queries_evaluated": len(queries),
            "certain_queries": certain_count,
            "ambiguous_queries": ambiguous_count,
            "certain_exact_match_rate": (
                round(certain_exact_matches / certain_count, 4)
                if certain_count > 0
                else 1.0
            ),
            "naive_lww_certain_exact_match_rate": (
                round(naive_certain_exact_matches / certain_count, 4)
                if certain_count > 0
                else 1.0
            ),
            "certain_memory_unsafe_guess_rate": (
                round(certain_unsafe_guesses / ambiguous_count, 4)
                if ambiguous_count > 0
                else 0.0
            ),
            "naive_lww_unsafe_guess_rate": (
                round(naive_unsafe_guesses / ambiguous_count, 4)
                if ambiguous_count > 0
                else 0.0
            ),
            "certain_memory_order_invariance": round(
                certain_whole_hits / len(orderings), 4
            ),
            "certain_memory_per_query_order_invariance": round(
                certain_invariant_queries / len(queries), 4
            ),
            "naive_lww_whole_workload_order_invariance": round(
                naive_whole_hits / len(orderings), 4
            ),
            "naive_lww_per_query_order_invariance": round(
                naive_invariant_queries / len(queries), 4
            ),
            "preferred_repairs": count_preferred_repairs(canonical_store),
        },
    }


def run_benchmarks(*, runs: int = 20, seed: int = 42) -> dict[str, list[dict[str, Any]]]:
    """Run all use-case benchmarks deterministically and return JSON-ready payload."""
    if isinstance(runs, bool) or not isinstance(runs, int) or runs < 1:
        raise ValueError("runs must be an integer >= 1.")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer.")

    workloads = (
        (incident_escalation.SLUG, *_prepare_incident_workload(seed)),
        (entitlement_audit.SLUG, *_prepare_entitlement_workload(seed)),
        (deployment_reconciliation.SLUG, *_prepare_deployment_workload(seed)),
    )

    results = [
        _benchmark_single(slug, items, queries, runs=runs, seed=seed)
        for slug, items, queries in workloads
    ]
    return {"benchmarks": results}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="benchmarks.bench_use_cases",
        description="Offline latency, memory, and soundness benchmarks for practical use cases.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON output.",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=20,
        help="Number of timed iterations per use case (default: 20, must be >= 1).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic PRNG seed (default: 42).",
    )
    return parser


def _print_human(payload: dict[str, list[dict[str, Any]]]) -> None:
    print("certain-answer-memory :: Practical Use-Case Benchmarks (Offline)")
    print("=" * 78)
    header = (
        f"{'Use Case':<27} {'Mean(ms)':>9} {'P50(ms)':>9} {'P95(ms)':>9} "
        f"{'Ops/s':>9} {'PeakKB':>9} {'LWW Guess':>10}"
    )
    print(header)
    print("-" * len(header))
    for entry in payload["benchmarks"]:
        qm = entry["quality_metrics"]
        bl = entry["baseline"]
        print(
            f"{entry['slug']:<27} "
            f"{entry['mean_ms']:>9.3f} "
            f"{entry['p50_ms']:>9.3f} "
            f"{entry['p95_ms']:>9.3f} "
            f"{entry['ops_per_sec']:>9.1f} "
            f"{entry['peak_memory_kb']:>9.1f} "
            f"{qm['naive_lww_unsafe_guess_rate'] * 100:>9.1f}%"
        )
        print(
            f"  quality: queries={qm['queries_evaluated']} "
            f"(certain={qm['certain_queries']}, ambiguous={qm['ambiguous_queries']}), "
            f"exact_match(certain={qm['certain_exact_match_rate'] * 100:.1f}% vs "
            f"lww={qm['naive_lww_certain_exact_match_rate'] * 100:.1f}%), "
            f"certain_unsafe={qm['certain_memory_unsafe_guess_rate'] * 100:.1f}%, "
            f"order_inv[whole](certain={qm['certain_memory_order_invariance'] * 100:.1f}% vs "
            f"lww={qm['naive_lww_whole_workload_order_invariance'] * 100:.1f}%), "
            f"order_inv[per_query](certain={qm['certain_memory_per_query_order_invariance'] * 100:.1f}% vs "
            f"lww={qm['naive_lww_per_query_order_invariance'] * 100:.1f}%), "
            f"repairs={qm['preferred_repairs']}"
        )
        print(
            f"  baseline(NaiveLWWStore): mean={bl['naive_lww_mean_ms']:.3f}ms, "
            f"p50={bl['naive_lww_p50_ms']:.3f}ms, p95={bl['naive_lww_p95_ms']:.3f}ms, "
            f"peak={bl['naive_lww_peak_memory_kb']:.1f}KB"
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.runs < 1:
        parser.error("--runs must be >= 1.")

    payload = run_benchmarks(runs=args.runs, seed=args.seed)
    if args.as_json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        _print_human(payload)
    return 0


if __name__ == "__main__":
    sys.exit(main())
