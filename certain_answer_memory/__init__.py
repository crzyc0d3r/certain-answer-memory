"""Consistent Query Answering Memory Under Partial Evidence Orders."""

from __future__ import annotations

from .llm_adapter import (
    ExtractedDeletion,
    ExtractedFact,
    ExtractedRule,
    ExtractionBundle,
    TranscriptAdapter,
    extract_deterministic,
    translate_question_deterministic,
)
from .query import (
    CertainResult,
    ConflictWitness,
    PathQuery,
    WitnessFact,
    evaluate_path_on_repair,
    evaluate_query,
)
from .repairs import (
    CyclicDependencyError,
    KeyBranch,
    PreferredRepair,
    build_priority_dag,
    compare_priority,
    connected_key_components,
    count_preferred_repairs,
    generate_component_repairs,
    generate_preferred_repairs,
    maximal_undominated_versions,
    prune_key_branches,
    strictly_dominates,
)
from .store import (
    DeletionVersion,
    DependencyRule,
    FactKey,
    FactVersion,
    GLOBAL_ENTITY,
    MemoryStore,
    NO_DERIVATION,
    build_dependency_rule,
    canonical_value_token,
    normalize_valid_time,
)

__all__ = [
    "CertainResult",
    "ConflictWitness",
    "CyclicDependencyError",
    "DeletionVersion",
    "DependencyRule",
    "ExtractedDeletion",
    "ExtractedFact",
    "ExtractedRule",
    "ExtractionBundle",
    "FactKey",
    "FactVersion",
    "GLOBAL_ENTITY",
    "KeyBranch",
    "MemoryStore",
    "NO_DERIVATION",
    "PathQuery",
    "PreferredRepair",
    "TranscriptAdapter",
    "WitnessFact",
    "build_dependency_rule",
    "build_priority_dag",
    "canonical_value_token",
    "compare_priority",
    "connected_key_components",
    "count_preferred_repairs",
    "evaluate_path_on_repair",
    "evaluate_query",
    "extract_deterministic",
    "generate_component_repairs",
    "generate_preferred_repairs",
    "maximal_undominated_versions",
    "normalize_valid_time",
    "prune_key_branches",
    "strictly_dominates",
    "translate_question_deterministic",
]

__version__ = "0.1.0"
