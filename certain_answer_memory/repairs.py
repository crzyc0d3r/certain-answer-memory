"""Partial-order DAG comparator, preferred-repair generator, and dependency closure."""

from __future__ import annotations

from collections import deque
import copy
from dataclasses import dataclass
import hashlib
import itertools
import json
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Sequence

from .store import (
    DependencyRule,
    DeletionVersion,
    FactKey,
    FactVersion,
    KeyInput,
    KeyVersion,
    MemoryStore,
)


class CyclicDependencyError(RuntimeError):
    """Raised when cyclic dependency rules fail to converge to a finite fixed point."""


def strictly_dominates(higher: KeyVersion, lower: KeyVersion) -> bool:
    """Return True iff `higher` strictly dominates `lower` under the partial evidence order.

    Partial priority order on versions of the same functional key:
      1. Higher integer `trust` strictly dominates lower `trust`.
      2. At equal `trust`, later `valid_time` strictly dominates earlier `valid_time`
         when BOTH versions carry a non-null `valid_time`.
      3. Undated or equal-(trust, valid_time) conflicting versions are incomparable.
    """
    if higher.key != lower.key:
        raise ValueError(
            f"Cannot compare priority across distinct keys: {higher.key} vs {lower.key}"
        )
    if higher.trust > lower.trust:
        return True
    if higher.trust < lower.trust:
        return False
    if higher.valid_time is not None and lower.valid_time is not None:
        return higher.valid_time > lower.valid_time
    return False


def compare_priority(left: KeyVersion, right: KeyVersion) -> str:
    """Classify the partial-order relation between two versions of the same key."""
    if strictly_dominates(left, right):
        return "DOMINATES"
    if strictly_dominates(right, left):
        return "DOMINATED_BY"
    return "INCOMPARABLE"


def build_priority_dag(versions: Sequence[KeyVersion]) -> dict[str, tuple[str, ...]]:
    """Build the canonical dominance DAG `winner_id -> tuple(dominated_ids)` for one key."""
    ordered = sorted(versions, key=lambda v: v.version_id)
    adjacency: dict[str, tuple[str, ...]] = {}
    for candidate in ordered:
        dominated = [
            other.version_id
            for other in ordered
            if other.version_id != candidate.version_id
            and strictly_dominates(candidate, other)
        ]
        dominated.sort()
        adjacency[candidate.version_id] = tuple(dominated)
    return adjacency


def maximal_undominated_versions(versions: Sequence[KeyVersion]) -> tuple[KeyVersion, ...]:
    """Return all maximal (undominated) versions under `strictly_dominates` in canonical order."""
    if not versions:
        return ()
    dedup: dict[str, KeyVersion] = {v.version_id: v for v in versions}
    unique_versions = [dedup[v_id] for v_id in sorted(dedup.keys())]
    undominated: list[KeyVersion] = []
    for candidate in unique_versions:
        if any(
            other.version_id != candidate.version_id
            and strictly_dominates(other, candidate)
            for other in unique_versions
        ):
            continue
        undominated.append(candidate)
    undominated.sort(key=lambda v: (v.outcome_token, v.version_id))
    return tuple(undominated)


@dataclass(frozen=True)
class KeyBranch:
    """One maximal consistent state assignment for a single functional `key`."""

    key: FactKey
    value: Any
    is_deleted: bool
    is_absent: bool
    outcome_token: str
    active_versions: tuple[KeyVersion, ...]
    consistent_versions: tuple[KeyVersion, ...]

    @classmethod
    def absent(cls, key: FactKey) -> "KeyBranch":
        return cls(
            key=key,
            value=None,
            is_deleted=False,
            is_absent=True,
            outcome_token='["absent",null]',
            active_versions=(),
            consistent_versions=(),
        )


def prune_key_branches(
    key: FactKey,
    versions: Sequence[KeyVersion],
) -> tuple[KeyBranch, ...]:
    """Prune dominated versions on `key` and partition survivors into maximal branches."""
    if not versions:
        return (KeyBranch.absent(key),)

    dedup: dict[str, KeyVersion] = {v.version_id: v for v in versions}
    all_unique = [dedup[v_id] for v_id in sorted(dedup.keys())]
    undominated = maximal_undominated_versions(all_unique)

    grouped_active: dict[str, list[KeyVersion]] = {}
    for ver in undominated:
        grouped_active.setdefault(ver.outcome_token, []).append(ver)

    branches: list[KeyBranch] = []
    for token in sorted(grouped_active.keys()):
        active = tuple(sorted(grouped_active[token], key=lambda v: v.version_id))
        # Maximal consistent subset on `key` for this outcome: all versions sharing `token`
        # that are not strictly dominated by any conflicting version.
        consistent = tuple(
            sorted(
                (
                    v
                    for v in all_unique
                    if v.outcome_token == token
                    and not any(
                        w.outcome_token != token and strictly_dominates(w, v)
                        for w in all_unique
                    )
                ),
                key=lambda v: v.version_id,
            )
        )
        sample = active[0]
        branches.append(
            KeyBranch(
                key=key,
                value=None if sample.is_deletion else sample.value,
                is_deleted=sample.is_deletion,
                is_absent=False,
                outcome_token=token,
                active_versions=active,
                consistent_versions=consistent,
            )
        )
    return tuple(branches)


def _compute_repair_id(branches: Mapping[FactKey, KeyBranch]) -> str:
    payload = [
        [
            key.entity,
            key.attribute,
            branches[key].outcome_token,
            [v.version_id for v in branches[key].active_versions],
        ]
        for key in sorted(branches.keys())
        if not branches[key].is_absent
    ]
    encoded = json.dumps(payload, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    digest = hashlib.sha256(encoded).hexdigest()[:16]
    return f"repair:{digest}"


@dataclass(frozen=True)
class PreferredRepair:
    """One complete maximal preferred repair (consistent world closed under dependencies)."""

    branches: Mapping[FactKey, KeyBranch]
    repair_id: str

    @classmethod
    def from_branches(cls, branches: Mapping[FactKey, KeyBranch]) -> "PreferredRepair":
        ordered = {k: branches[k] for k in sorted(branches.keys())}
        return cls(branches=MappingProxyType(ordered), repair_id=_compute_repair_id(ordered))

    def __deepcopy__(self, memo: dict[int, Any]) -> "PreferredRepair":
        copied_branches = {
            copy.deepcopy(k, memo): copy.deepcopy(v, memo)
            for k, v in self.branches.items()
        }
        clone = PreferredRepair(
            branches=MappingProxyType(copied_branches),
            repair_id=self.repair_id,
        )
        memo[id(self)] = clone
        return clone

    def get_branch(self, key: KeyInput) -> KeyBranch:
        parsed = FactKey.parse(key)
        branch = self.branches.get(parsed)
        if branch is None:
            return KeyBranch.absent(parsed)
        return branch

    def get_value(self, key: KeyInput) -> Any:
        return self.get_branch(key).value

    def active_versions(self) -> tuple[KeyVersion, ...]:
        versions: list[KeyVersion] = []
        for key in sorted(self.branches.keys()):
            versions.extend(self.branches[key].active_versions)
        return tuple(versions)

    def version_index(self) -> dict[str, KeyVersion]:
        index: dict[str, KeyVersion] = {}
        for key in sorted(self.branches.keys()):
            for ver in self.branches[key].consistent_versions:
                index[ver.version_id] = ver
            for ver in self.branches[key].active_versions:
                index[ver.version_id] = ver
        return index

    def as_dict(self) -> dict[str, Any]:
        return {
            key.label: self.branches[key].value
            for key in sorted(self.branches.keys())
            if self.branches[key].value is not None
        }


def _tarjan_sccs_topological(
    keys: Sequence[FactKey],
    rules: Sequence[DependencyRule],
) -> list[tuple[FactKey, ...]]:
    """Compute Strongly Connected Components of keys in forward topological order."""
    ordered_keys = sorted(set(keys))
    outgoing: dict[FactKey, list[FactKey]] = {k: [] for k in ordered_keys}
    for rule in sorted(rules, key=lambda r: r.rule_id):
        for src in rule.source_keys:
            if src in outgoing and rule.target_key in outgoing:
                outgoing[src].append(rule.target_key)
    for k in ordered_keys:
        outgoing[k] = sorted(set(outgoing[k]))

    index_counter = 0
    indices: dict[FactKey, int] = {}
    lowlink: dict[FactKey, int] = {}
    stack: list[FactKey] = []
    on_stack: set[FactKey] = set()
    reverse_topo_sccs: list[tuple[FactKey, ...]] = []

    def strongconnect(node: FactKey) -> None:
        nonlocal index_counter
        indices[node] = index_counter
        lowlink[node] = index_counter
        index_counter += 1
        stack.append(node)
        on_stack.add(node)

        for neighbor in outgoing[node]:
            if neighbor not in indices:
                strongconnect(neighbor)
                lowlink[node] = min(lowlink[node], lowlink[neighbor])
            elif neighbor in on_stack:
                lowlink[node] = min(lowlink[node], indices[neighbor])

        if lowlink[node] == indices[node]:
            component: list[FactKey] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                component.append(w)
                if w == node:
                    break
            component.sort()
            reverse_topo_sccs.append(tuple(component))

    for key in ordered_keys:
        if key not in indices:
            strongconnect(key)

    reverse_topo_sccs.reverse()
    return reverse_topo_sccs


def _fire_rules_for_key(
    target_key: FactKey,
    rules: Sequence[DependencyRule],
    partial_assignment: Mapping[FactKey, KeyBranch],
) -> list[FactVersion]:
    """Derive all `FactVersion`s on `target_key` triggered by `rules` in `partial_assignment`."""
    derived: dict[str, FactVersion] = {}
    for rule in rules:
        if rule.target_key != target_key:
            continue
        source_fact_lists: list[list[FactVersion]] = []
        possible = True
        for src_key in rule.source_keys:
            src_branch = partial_assignment.get(src_key)
            if src_branch is None or src_branch.is_absent or src_branch.is_deleted:
                possible = False
                break
            fact_vers = [
                v for v in src_branch.active_versions if isinstance(v, FactVersion)
            ]
            if not fact_vers:
                possible = False
                break
            source_fact_lists.append(fact_vers)
        if not possible:
            continue

        for combo in itertools.product(*source_fact_lists):
            cand = rule.derive_version(combo)
            if cand is not None:
                derived[cand.version_id] = cand

    return [derived[v_id] for v_id in sorted(derived.keys())]


def _assignment_signature(
    keys: Sequence[FactKey],
    assignment: Mapping[FactKey, KeyBranch],
) -> tuple[tuple[FactKey, str, tuple[str, ...]], ...]:
    return tuple(
        (
            k,
            assignment[k].outcome_token,
            tuple(v.version_id for v in assignment[k].active_versions),
        )
        for k in keys
    )


def _outcome_only_signature(
    keys: Sequence[FactKey],
    assignment: Mapping[FactKey, KeyBranch],
) -> tuple[tuple[FactKey, str], ...]:
    return tuple((k, assignment[k].outcome_token) for k in keys)


def _extend_with_cyclic_scc(
    store: MemoryStore,
    scc_keys: tuple[FactKey, ...],
    scc_rules: Sequence[DependencyRule],
    partial: dict[FactKey, KeyBranch],
    max_fixpoint_steps: int,
) -> list[dict[FactKey, KeyBranch]]:
    """Evaluate a cyclic SCC via bounded fixed-point branching."""
    scc_set = set(scc_keys)
    external_rules = [
        r for r in scc_rules if all(src not in scc_set for src in r.source_keys)
    ]

    # Seed each key in the SCC with base versions + external incoming derivations
    base_and_ext: dict[FactKey, list[KeyVersion]] = {}
    initial_per_key_branches: list[tuple[KeyBranch, ...]] = []
    for k in scc_keys:
        seed = list(store.versions_for(k)) + _fire_rules_for_key(k, external_rules, partial)
        base_and_ext[k] = seed
        initial_per_key_branches.append(prune_key_branches(k, seed))

    worklist: deque[tuple[dict[FactKey, KeyBranch], int]] = deque()
    visited_sigs: set[tuple[tuple[FactKey, str, tuple[str, ...]], ...]] = set()

    for combo in itertools.product(*initial_per_key_branches):
        state = dict(partial)
        for branch in combo:
            state[branch.key] = branch
        sig = _assignment_signature(scc_keys, state)
        if sig not in visited_sigs:
            visited_sigs.add(sig)
            worklist.append((state, 0))

    fixpoints: dict[tuple[tuple[FactKey, str, tuple[str, ...]], ...], dict[FactKey, KeyBranch]] = {}
    internal_rules = [
        r for r in scc_rules if any(src in scc_set for src in r.source_keys)
    ]

    while worklist:
        current_state, depth = worklist.popleft()
        if depth > max_fixpoint_steps:
            key_names = ", ".join(k.label for k in scc_keys)
            raise CyclicDependencyError(
                f"Non-convergent dependency cycle exceeded {max_fixpoint_steps} steps "
                f"across keys: {key_names}"
            )

        next_per_key_branches: list[tuple[KeyBranch, ...]] = []
        for k in scc_keys:
            cur_active = current_state[k].active_versions
            cur_active_ids = {v.version_id for v in cur_active}
            raw_derived = _fire_rules_for_key(k, internal_rules, current_state)
            kept_derived: dict[str, KeyVersion] = {}
            for cand in raw_derived:
                if cand.version_id in cur_active_ids:
                    kept_derived[cand.version_id] = cand
                    continue
                # Skip circular self-reinforcement already covered by base/external versions
                if any(
                    existing.outcome_token == cand.outcome_token
                    and (
                        strictly_dominates(existing, cand)
                        or (
                            existing.trust == cand.trust
                            and existing.valid_time == cand.valid_time
                        )
                    )
                    for existing in base_and_ext[k]
                ):
                    continue
                # Preserve existing equal-or-stronger active provenance when re-derived on this step
                matching_active = [
                    existing
                    for existing in cur_active
                    if existing.outcome_token == cand.outcome_token
                    and (
                        strictly_dominates(existing, cand)
                        or (
                            existing.trust == cand.trust
                            and existing.valid_time == cand.valid_time
                        )
                    )
                ]
                if matching_active:
                    for existing in matching_active:
                        kept_derived[existing.version_id] = existing
                    continue
                kept_derived[cand.version_id] = cand
            combined = base_and_ext[k] + [
                kept_derived[v_id] for v_id in sorted(kept_derived.keys())
            ]
            next_per_key_branches.append(prune_key_branches(k, combined))

        cur_sig = _assignment_signature(scc_keys, current_state)
        cur_out_sig = _outcome_only_signature(scc_keys, current_state)

        next_states: list[dict[FactKey, KeyBranch]] = []
        for combo in itertools.product(*next_per_key_branches):
            nxt = dict(partial)
            for branch in combo:
                nxt[branch.key] = branch
            nxt_sig = _assignment_signature(scc_keys, nxt)
            if nxt_sig == cur_sig:
                fixpoints[cur_sig] = current_state
            else:
                next_states.append(nxt)

        for nxt in next_states:
            nxt_sig = _assignment_signature(scc_keys, nxt)
            nxt_out_sig = _outcome_only_signature(scc_keys, nxt)
            # If values stabilized and only self-reinforcing derived witness IDs wrapped once,
            # check one additional step so provenance stabilizes cleanly.
            if nxt_sig not in visited_sigs:
                visited_sigs.add(nxt_sig)
                next_depth = depth + (0 if nxt_out_sig == cur_out_sig and depth == 0 else 1)
                worklist.append((nxt, next_depth))

    if not fixpoints:
        key_names = ", ".join(k.label for k in scc_keys)
        raise CyclicDependencyError(
            f"No consistent fixed-point repair exists for cyclic dependency rules on: {key_names}"
        )

    return [fixpoints[sig] for sig in sorted(fixpoints.keys())]


def connected_key_components(store: MemoryStore) -> tuple[tuple[FactKey, ...], ...]:
    """Partition store keys into independent undirected dependency components."""
    all_keys = store.keys()
    if not all_keys:
        return ()

    adj: dict[FactKey, set[FactKey]] = {k: set() for k in all_keys}
    for rule in store.rules():
        involved = list(rule.source_keys) + [rule.target_key]
        for a in involved:
            for b in involved:
                if a != b:
                    adj[a].add(b)

    visited: set[FactKey] = set()
    components: list[tuple[FactKey, ...]] = []
    for start in all_keys:
        if start in visited:
            continue
        comp: list[FactKey] = []
        bfs: deque[FactKey] = deque([start])
        visited.add(start)
        while bfs:
            cur = bfs.popleft()
            comp.append(cur)
            for nxt in sorted(adj[cur]):
                if nxt not in visited:
                    visited.add(nxt)
                    bfs.append(nxt)
        comp.sort()
        components.append(tuple(comp))

    components.sort()
    return tuple(components)


def evaluate_keys_repairs(
    store: MemoryStore,
    keys_subset: Iterable[FactKey],
    *,
    max_fixpoint_steps: int = 32,
) -> tuple[PreferredRepair, ...]:
    """Generate maximal preferred repairs over a closed dependency subset of keys."""
    if max_fixpoint_steps < 1:
        raise ValueError("max_fixpoint_steps must be >= 1.")
    target_keys = tuple(sorted(set(keys_subset)))
    if not target_keys:
        return (PreferredRepair.from_branches({}),)

    key_set = set(target_keys)
    relevant_rules = tuple(
        r
        for r in store.rules()
        if r.target_key in key_set and all(src in key_set for src in r.source_keys)
    )
    rules_by_target: dict[FactKey, list[DependencyRule]] = {k: [] for k in target_keys}
    for rule in relevant_rules:
        rules_by_target[rule.target_key].append(rule)

    sccs = _tarjan_sccs_topological(target_keys, relevant_rules)
    partial_repairs: list[dict[FactKey, KeyBranch]] = [{}]

    for scc in sccs:
        is_cyclic = len(scc) > 1 or any(
            scc[0] in r.source_keys for r in rules_by_target[scc[0]]
        )
        next_partials: list[dict[FactKey, KeyBranch]] = []

        if not is_cyclic:
            key = scc[0]
            incoming_rules = rules_by_target[key]
            base_versions = list(store.versions_for(key))
            for partial in partial_repairs:
                derived_versions = (
                    _fire_rules_for_key(key, incoming_rules, partial)
                    if incoming_rules
                    else []
                )
                branches = prune_key_branches(key, base_versions + derived_versions)
                for branch in branches:
                    extended = dict(partial)
                    extended[key] = branch
                    next_partials.append(extended)
        else:
            scc_rules = [
                r for k in scc for r in rules_by_target[k]
            ]
            for partial in partial_repairs:
                extended_list = _extend_with_cyclic_scc(
                    store=store,
                    scc_keys=scc,
                    scc_rules=scc_rules,
                    partial=partial,
                    max_fixpoint_steps=max_fixpoint_steps,
                )
                next_partials.extend(extended_list)

        partial_repairs = next_partials

    repairs = [PreferredRepair.from_branches(p) for p in partial_repairs]
    repairs.sort(key=lambda r: r.repair_id)
    return tuple(repairs)


def generate_component_repairs(
    store: MemoryStore,
    *,
    max_fixpoint_steps: int = 32,
) -> tuple[tuple[tuple[FactKey, ...], tuple[PreferredRepair, ...]], ...]:
    """Compute maximal preferred repairs independently for each connected dependency component."""
    if max_fixpoint_steps < 1:
        raise ValueError("max_fixpoint_steps must be >= 1.")
    cached = store._get_cached_component_repairs(max_fixpoint_steps)
    if cached is not None:
        return cached
    components = connected_key_components(store)
    results: list[tuple[tuple[FactKey, ...], tuple[PreferredRepair, ...]]] = []
    for comp in components:
        comp_repairs = evaluate_keys_repairs(
            store,
            comp,
            max_fixpoint_steps=max_fixpoint_steps,
        )
        results.append((comp, comp_repairs))
    frozen = tuple(results)
    store._set_cached_component_repairs(max_fixpoint_steps, frozen)
    return frozen


def count_preferred_repairs(
    store: MemoryStore,
    *,
    max_fixpoint_steps: int = 32,
) -> int:
    """Return exact global maximal preferred repair count without Cartesian blowup."""
    comp_repairs = generate_component_repairs(
        store,
        max_fixpoint_steps=max_fixpoint_steps,
    )
    if not comp_repairs:
        return 1
    total = 1
    for _, repairs in comp_repairs:
        total *= len(repairs)
    return total


def generate_preferred_repairs(
    store: MemoryStore,
    *,
    max_fixpoint_steps: int = 32,
) -> tuple[PreferredRepair, ...]:
    """Materialize all global maximal preferred repairs in canonical order."""
    all_keys = store.keys()
    if not all_keys:
        return (PreferredRepair.from_branches({}),)
    return evaluate_keys_repairs(
        store,
        all_keys,
        max_fixpoint_steps=max_fixpoint_steps,
    )
