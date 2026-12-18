"""Rooted path query evaluator and minimal conflict witness extractor."""

from __future__ import annotations

from dataclasses import dataclass
import itertools
from typing import Any, Literal, Mapping, Sequence, Union

from .repairs import (
    KeyBranch,
    PreferredRepair,
    generate_component_repairs,
)
from .store import (
    DeletionVersion,
    FactKey,
    FactVersion,
    GLOBAL_ENTITY,
    KeyVersion,
    MemoryStore,
    canonical_value_token,
)

CertainStatus = Literal["CERTAIN", "UNDETERMINED"]


@dataclass(frozen=True, order=True)
class PathQuery:
    """Rooted functional path query traversing `root -> path[0] -> path[1] -> ...`."""

    root: str
    path: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.root, str) or not self.root.strip():
            raise ValueError("PathQuery.root must be a non-empty string.")
        if not self.path:
            raise ValueError("PathQuery.path must contain at least one attribute hop.")
        cleaned_hops: list[str] = []
        for hop in self.path:
            if not isinstance(hop, str) or not hop.strip():
                raise ValueError("Every hop in PathQuery.path must be a non-empty string.")
            cleaned_hops.append(hop.strip())
        object.__setattr__(self, "root", self.root.strip())
        object.__setattr__(self, "path", tuple(cleaned_hops))

    @classmethod
    def parse(
        cls,
        raw: Union[
            "PathQuery",
            FactKey,
            tuple[str, Sequence[str]],
            Sequence[str],
            str,
        ],
    ) -> "PathQuery":
        """Parse `'alice.team.lead'`, `'alice -> team -> lead'`, `'key'`, `FactKey`, or tuple."""
        if isinstance(raw, cls):
            return raw
        if isinstance(raw, FactKey):
            return cls(root=raw.entity, path=(raw.attribute,))
        if isinstance(raw, str):
            text = raw.strip()
            if not text:
                raise ValueError("Query string cannot be empty.")
            if "->" in text:
                segments = [seg.strip() for seg in text.split("->")]
            else:
                segments = [seg.strip() for seg in text.split(".")]
            if any(not seg for seg in segments):
                raise ValueError(f"Malformed path query string: {raw!r}")
            if len(segments) == 1:
                return cls(root=GLOBAL_ENTITY, path=(segments[0],))
            return cls(root=segments[0], path=tuple(segments[1:]))
        if (
            isinstance(raw, tuple)
            and len(raw) == 2
            and isinstance(raw[0], str)
            and isinstance(raw[1], (list, tuple))
            and not isinstance(raw[1], str)
        ):
            return cls(root=raw[0], path=tuple(raw[1]))
        if isinstance(raw, (list, tuple)):
            if not raw or not all(isinstance(seg, str) for seg in raw):
                raise ValueError("Sequence path query must be a non-empty sequence of strings.")
            if len(raw) == 1:
                return cls(root=GLOBAL_ENTITY, path=(raw[0],))
            return cls(root=raw[0], path=tuple(raw[1:]))
        raise TypeError(f"Unsupported query representation: {type(raw).__name__}")

    @property
    def label(self) -> str:
        if self.root == GLOBAL_ENTITY and len(self.path) == 1:
            return self.path[0]
        if self.root == GLOBAL_ENTITY:
            return ".".join(self.path)
        return ".".join((self.root, *self.path))

    def __str__(self) -> str:
        return self.label


QueryInput = Union[PathQuery, FactKey, tuple[str, Sequence[str]], Sequence[str], str]


@dataclass(frozen=True)
class WitnessFact:
    """Single causal version/state along a conflicting repair trajectory."""

    key: FactKey
    kind: Literal["FACT", "DERIVED_FACT", "DELETION", "ABSENT"]
    value: Any
    trust: int | None
    valid_time: float | None
    version_id: str
    source: str = ""
    derived_by: str | None = None
    derived_from: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "key": self.key.label,
            "kind": self.kind,
            "value": self.value,
            "trust": self.trust,
            "valid_time": self.valid_time,
            "version_id": self.version_id,
        }
        if self.source:
            payload["source"] = self.source
        if self.derived_by is not None:
            payload["derived_by"] = self.derived_by
            payload["derived_from"] = list(self.derived_from)
        return payload


@dataclass(frozen=True)
class ConflictWitness:
    """Minimal conflict witness for one distinct candidate answer under preferred repairs."""

    candidate_value: Any
    divergence_key: FactKey
    facts: tuple[WitnessFact, ...]
    repair_id: str

    @property
    def version_ids(self) -> tuple[str, ...]:
        return tuple(item.version_id for item in self.facts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_value": self.candidate_value,
            "divergence_key": self.divergence_key.label,
            "repair_id": self.repair_id,
            "facts": [fact.to_dict() for fact in self.facts],
        }


@dataclass(frozen=True)
class CertainResult:
    """Result of evaluating a rooted path query across all maximal preferred repairs."""

    status: CertainStatus
    value: Any
    witnesses: tuple[ConflictWitness, ...]
    repair_count: int

    @property
    def is_certain(self) -> bool:
        return self.status == "CERTAIN"

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "value": self.value,
            "repair_count": self.repair_count,
            "witnesses": [w.to_dict() for w in self.witnesses],
        }


def _entity_from_hop_value(value: Any) -> str | None:
    if isinstance(value, str):
        cleaned = value.strip()
        return cleaned if cleaned else None
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    return None


def evaluate_path_on_repair(
    repair: PreferredRepair,
    query: PathQuery,
) -> tuple[Any, tuple[FactKey, ...]]:
    """Evaluate `query` on a single `PreferredRepair`, returning `(value, touched_keys)`."""
    current_entity = query.root
    touched: list[FactKey] = []

    for idx, attr in enumerate(query.path):
        step_key = FactKey(entity=current_entity, attribute=attr)
        touched.append(step_key)
        branch = repair.get_branch(step_key)
        if branch.is_absent or branch.is_deleted or branch.value is None:
            return None, tuple(touched)
        if idx == len(query.path) - 1:
            return branch.value, tuple(touched)
        next_entity = _entity_from_hop_value(branch.value)
        if next_entity is None:
            return None, tuple(touched)
        current_entity = next_entity

    return None, tuple(touched)


def _append_version_lineage(
    version: KeyVersion,
    version_lookup: Mapping[str, KeyVersion],
    emitted_ids: set[str],
    accumulator: list[WitnessFact],
    visiting: set[str],
) -> None:
    """Recursively emit upstream root-cause versions before derived versions."""
    if version.version_id in emitted_ids or version.version_id in visiting:
        return
    visiting.add(version.version_id)

    if isinstance(version, FactVersion) and version.derived_by is not None:
        for parent_id in version.derived_from:
            parent = version_lookup.get(parent_id)
            if parent is not None:
                _append_version_lineage(
                    parent,
                    version_lookup,
                    emitted_ids,
                    accumulator,
                    visiting,
                )
        accumulator.append(
            WitnessFact(
                key=version.key,
                kind="DERIVED_FACT",
                value=version.value,
                trust=version.trust,
                valid_time=version.valid_time,
                version_id=version.version_id,
                source=version.source,
                derived_by=version.derived_by,
                derived_from=version.derived_from,
            )
        )
    elif isinstance(version, FactVersion):
        accumulator.append(
            WitnessFact(
                key=version.key,
                kind="FACT",
                value=version.value,
                trust=version.trust,
                valid_time=version.valid_time,
                version_id=version.version_id,
                source=version.source,
            )
        )
    elif isinstance(version, DeletionVersion):
        accumulator.append(
            WitnessFact(
                key=version.key,
                kind="DELETION",
                value=None,
                trust=version.trust,
                valid_time=version.valid_time,
                version_id=version.version_id,
                source=version.source,
            )
        )

    visiting.remove(version.version_id)
    emitted_ids.add(version.version_id)


def _extract_causal_trace(
    repair: PreferredRepair,
    touched_keys: Sequence[FactKey],
) -> tuple[WitnessFact, ...]:
    """Build the ordered causal lineage for `touched_keys` inside `repair`."""
    version_lookup = repair.version_index()
    emitted_ids: set[str] = set()
    trace: list[WitnessFact] = []

    for step_key in touched_keys:
        branch = repair.get_branch(step_key)
        if branch.is_absent or not branch.active_versions:
            absent_id = f"absent:{step_key.label}"
            if absent_id not in emitted_ids:
                emitted_ids.add(absent_id)
                trace.append(
                    WitnessFact(
                        key=step_key,
                        kind="ABSENT",
                        value=None,
                        trust=None,
                        valid_time=None,
                        version_id=absent_id,
                    )
                )
        else:
            primary_version = branch.active_versions[0]
            _append_version_lineage(
                primary_version,
                version_lookup,
                emitted_ids,
                trace,
                set(),
            )

    return tuple(trace)


def _relevant_repairs_for_query(
    store: MemoryStore,
    query: PathQuery,
    *,
    max_fixpoint_steps: int = 32,
) -> tuple[tuple[PreferredRepair, ...], int]:
    """Factorize repairs across independent dependency components touched by `query`."""
    comp_entries = generate_component_repairs(
        store,
        max_fixpoint_steps=max_fixpoint_steps,
    )
    if not comp_entries:
        empty_repair = PreferredRepair.from_branches({})
        return (empty_repair,), 1

    total_repair_count = 1
    key_to_comp: dict[FactKey, int] = {}
    for idx, (comp_keys, repairs) in enumerate(comp_entries):
        total_repair_count *= len(repairs)
        for k in comp_keys:
            key_to_comp[k] = idx

    relevant_indices: set[int] = set()
    candidate_entities: set[str] = {query.root}

    for hop_idx, attr in enumerate(query.path):
        next_entities: set[str] = set()
        for ent in sorted(candidate_entities):
            hop_key = FactKey(entity=ent, attribute=attr)
            comp_idx = key_to_comp.get(hop_key)
            if comp_idx is None:
                continue
            relevant_indices.add(comp_idx)
            if hop_idx < len(query.path) - 1:
                for comp_repair in comp_entries[comp_idx][1]:
                    val = comp_repair.get_value(hop_key)
                    nxt = _entity_from_hop_value(val)
                    if nxt is not None:
                        next_entities.add(nxt)
        candidate_entities = next_entities
        if not candidate_entities:
            break

    # Untouched components fix to their canonically minimum repair_id representative
    base_branches: dict[FactKey, KeyBranch] = {}
    for idx, (_, repairs) in enumerate(comp_entries):
        if idx not in relevant_indices:
            base_branches.update(repairs[0].branches)

    ordered_rel = sorted(relevant_indices)
    if not ordered_rel:
        composed = PreferredRepair.from_branches(base_branches)
        return (composed,), total_repair_count

    rel_repair_lists = [comp_entries[idx][1] for idx in ordered_rel]
    composed_repairs: list[PreferredRepair] = []
    for combo in itertools.product(*rel_repair_lists):
        merged = dict(base_branches)
        for part_repair in combo:
            merged.update(part_repair.branches)
        composed_repairs.append(PreferredRepair.from_branches(merged))

    composed_repairs.sort(key=lambda r: r.repair_id)
    return tuple(composed_repairs), total_repair_count


def evaluate_query(
    store: MemoryStore,
    query: QueryInput,
    *,
    max_fixpoint_steps: int = 32,
) -> CertainResult:
    """Evaluate rooted `PathQuery` across all maximal preferred repairs of `store`."""
    parsed_query = PathQuery.parse(query)
    repairs, total_repair_count = _relevant_repairs_for_query(
        store,
        parsed_query,
        max_fixpoint_steps=max_fixpoint_steps,
    )

    outcomes_by_token: dict[
        str,
        list[tuple[Any, PreferredRepair, tuple[WitnessFact, ...]]],
    ] = {}

    for repair in repairs:
        val, touched = evaluate_path_on_repair(repair, parsed_query)
        token = canonical_value_token(val)
        trace = _extract_causal_trace(repair, touched)
        outcomes_by_token.setdefault(token, []).append((val, repair, trace))

    if len(outcomes_by_token) == 1:
        sole_group = next(iter(outcomes_by_token.values()))
        certain_value = sole_group[0][0]
        return CertainResult(
            status="CERTAIN",
            value=certain_value,
            witnesses=(),
            repair_count=total_repair_count,
        )

    # Select canonical minimal witness trace for each distinct candidate value
    selected: list[tuple[str, Any, PreferredRepair, tuple[WitnessFact, ...]]] = []
    for token in sorted(outcomes_by_token.keys()):
        candidates = outcomes_by_token[token]
        candidates.sort(
            key=lambda item: (
                len(item[2]),
                tuple(wf.version_id for wf in item[2]),
                item[1].repair_id,
            )
        )
        best_val, best_repair, best_trace = candidates[0]
        selected.append((token, best_val, best_repair, best_trace))

    # Strip shared causal facts identical across all conflicting witness branches
    common_version_ids = set.intersection(
        *(set(wf.version_id for wf in item[3]) for item in selected)
    )
    selected_repairs = [item[2] for item in selected]
    key_diverges_cache: dict[FactKey, bool] = {}

    def _key_diverges(key: FactKey) -> bool:
        diverges = key_diverges_cache.get(key)
        if diverges is None:
            tokens = {repair.get_branch(key).outcome_token for repair in selected_repairs}
            diverges = len(tokens) > 1
            key_diverges_cache[key] = diverges
        return diverges

    witnesses: list[ConflictWitness] = []
    for _, cand_val, best_repair, full_trace in selected:
        diff_facts = tuple(
            wf for wf in full_trace if wf.version_id not in common_version_ids
        )
        if not diff_facts:
            diff_facts = full_trace
        divergence_key = next(
            (wf.key for wf in diff_facts if _key_diverges(wf.key)),
            diff_facts[-1].key,
        )
        witnesses.append(
            ConflictWitness(
                candidate_value=cand_val,
                divergence_key=divergence_key,
                facts=diff_facts,
                repair_id=best_repair.repair_id,
            )
        )

    return CertainResult(
        status="UNDETERMINED",
        value=None,
        witnesses=tuple(witnesses),
        repair_count=total_repair_count,
    )
