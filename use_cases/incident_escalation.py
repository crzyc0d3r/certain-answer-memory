"""Production Incident On-Call Escalation & Runbook Routing use case.

Demonstrates partial priority ordering across undated Slack runbook notes,
dated CMDB snapshots, versioned pager retirements, multi-hop rooted path
queries, convergent SLA derivation under upstream ownership ambiguity,
authoritative SRE overrides, and ingestion order-independence.
"""

from __future__ import annotations

import copy
import math
import random
import re
from typing import Any, Mapping, Sequence

from certain_answer_memory import (
    CertainResult,
    DeletionVersion,
    DependencyRule,
    FactKey,
    FactVersion,
    MemoryStore,
    PathQuery,
    build_dependency_rule,
    count_preferred_repairs,
    evaluate_query,
)

SLUG = "incident_escalation"
TITLE = "Production Incident On-Call Escalation & Runbook Routing"
SUMMARY = (
    "Reconciles conflicting undated runbook notes, dated CMDB snapshots, and "
    "authoritative SRE overrides to auto-page certain owners while abstaining "
    "with minimal conflict witnesses when ownership is undetermined."
)

_ENTITY_ID_RE = re.compile(r"^[A-Za-z0-9_:-]+$")


def _require_int(value: Any, name: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer.")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}.")
    return value


def _validate_record(raw: Any, label: str) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise ValueError(f"{label} entries must be mappings.")
    kind = raw.get("kind")
    if kind not in ("fact", "deletion"):
        raise ValueError(f"{label} record kind must be 'fact' or 'deletion', got {kind!r}.")
    key = raw.get("key")
    if not isinstance(key, str) or not key.strip():
        raise ValueError(f"{label} record key must be a non-empty string.")
    # Validate key syntax via core parser
    FactKey.parse(key)
    trust = _require_int(raw.get("trust", 1), f"{label}.trust")
    valid_time = raw.get("valid_time")
    if valid_time is not None:
        if isinstance(valid_time, bool) or not isinstance(valid_time, (int, float, str)):
            raise ValueError(f"{label}.valid_time must be a finite number, ISO string, or None.")
        if isinstance(valid_time, float) and not math.isfinite(valid_time):
            raise ValueError(f"{label}.valid_time must be finite.")
    if "source" in raw:
        raw_source = raw["source"]
        if not isinstance(raw_source, str):
            raise ValueError(f"{label}.source must be a string.")
        source = raw_source.strip()
    else:
        source = ""
    if kind == "fact":
        if "value" not in raw or raw["value"] is None:
            raise ValueError(f"{label} fact record for {key!r} must provide a non-None value.")
        return {
            "kind": "fact",
            "key": key.strip(),
            "value": copy.deepcopy(raw["value"]),
            "trust": trust,
            "valid_time": valid_time,
            "source": source,
        }
    if "reason" in raw:
        raw_reason = raw["reason"]
        if not isinstance(raw_reason, str):
            raise ValueError(f"{label}.reason must be a string.")
        reason = raw_reason.strip()
    else:
        reason = ""
    return {
        "kind": "deletion",
        "key": key.strip(),
        "trust": trust,
        "valid_time": valid_time,
        "source": source,
        "reason": reason,
    }


def _validate_rule(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise ValueError("Rule entries must be mappings.")
    source = raw.get("source")
    target = raw.get("target")
    mapping = raw.get("mapping")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("Rule 'source' must be a non-empty string.")
    if not isinstance(target, str) or not target.strip():
        raise ValueError("Rule 'target' must be a non-empty string.")
    FactKey.parse(source)
    FactKey.parse(target)
    if not isinstance(mapping, Mapping) or not mapping:
        raise ValueError("Rule 'mapping' must be a non-empty mapping.")
    cleaned_map: dict[Any, Any] = {}
    for k, v in mapping.items():
        if v is None:
            raise ValueError("Rule mapping values cannot be None.")
        cleaned_map[copy.deepcopy(k)] = copy.deepcopy(v)
    rule_trust = raw.get("trust")
    if rule_trust is not None:
        rule_trust = _require_int(rule_trust, "rule.trust")
    if "name" in raw:
        raw_name = raw["name"]
        if not isinstance(raw_name, str):
            raise ValueError("rule.name must be a string.")
        rule_name = raw_name.strip()
    else:
        rule_name = ""
    return {
        "source": source.strip(),
        "target": target.strip(),
        "mapping": cleaned_map,
        "trust": rule_trust,
        "name": rule_name,
    }


def _validate_scenario(scenario: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(scenario, Mapping):
        raise ValueError("scenario must be a mapping.")
    raw_services = scenario.get("services")
    if not isinstance(raw_services, Sequence) or isinstance(raw_services, (str, bytes)) or not raw_services:
        raise ValueError("scenario['services'] must be a non-empty sequence of service names.")
    services: list[str] = []
    seen_services: set[str] = set()
    for svc in raw_services:
        if not isinstance(svc, str) or not svc.strip():
            raise ValueError("Every service identifier must be a non-empty string.")
        cleaned = svc.strip()
        if not _ENTITY_ID_RE.fullmatch(cleaned):
            raise ValueError(
                f"Service identifier must match ^[A-Za-z0-9_:-]+$: {cleaned!r}"
            )
        if cleaned in seen_services:
            raise ValueError(f"Duplicate service identifier: {cleaned!r}")
        seen_services.add(cleaned)
        services.append(cleaned)

    raw_records = scenario.get("records")
    if not isinstance(raw_records, Sequence) or isinstance(raw_records, (str, bytes)) or not raw_records:
        raise ValueError("scenario['records'] must be a non-empty sequence of evidence records.")
    records = [_validate_record(rec, "records") for rec in raw_records]

    raw_rules = scenario.get("rules", [])
    if not isinstance(raw_rules, Sequence) or isinstance(raw_rules, (str, bytes)):
        raise ValueError("scenario['rules'] must be a sequence.")
    rules = [_validate_rule(r) for r in raw_rules]

    raw_overrides = scenario.get("overrides", [])
    if not isinstance(raw_overrides, Sequence) or isinstance(raw_overrides, (str, bytes)):
        raise ValueError("scenario['overrides'] must be a sequence.")
    overrides = [_validate_record(ov, "overrides") for ov in raw_overrides]

    return {
        "services": services,
        "records": records,
        "rules": rules,
        "overrides": overrides,
    }


def build_incident_scenario(*, seed: int = 42, num_services: int = 6) -> dict[str, Any]:
    """Build a deterministic production incident routing scenario."""
    seed = _require_int(seed, "seed")
    num_services = _require_int(num_services, "num_services", minimum=1)

    canonical_services = [
        "payments-api",
        "auth-gateway",
        "billing-worker",
        "search-indexer",
        "webhook-dispatcher",
        "telemetry-ingest",
    ]

    sla_map = {
        "checkout-sre": "PCI-SEV1-15M",
        "ledger-sre": "PCI-SEV1-15M",
        "iam-core": "AUTH-SEV1-15M",
        "identity-sre": "AUTH-SEV1-15M",
        "finops-sre": "BILLING-SEV2-30M",
        "search-sre": "SEARCH-SEV2-30M",
        "integrations-sre": "EDGE-SEV2-30M",
        "platform-edge": "EDGE-SEV1-15M",
        "observability-sre": "OBS-SEV3-60M",
    }

    base_team_directory: list[dict[str, Any]] = [
        {"kind": "fact", "key": "checkout-sre.primary_oncall", "value": "priya", "trust": 3, "valid_time": 1700001000, "source": "pagerduty_sync"},
        {"kind": "fact", "key": "priya.pager_channel", "value": "+1-555-0101", "trust": 3, "valid_time": 1700001000, "source": "pagerduty_sync"},
        {"kind": "fact", "key": "ledger-sre.primary_oncall", "value": "marcus", "trust": 3, "valid_time": 1700001000, "source": "pagerduty_sync"},
        {"kind": "fact", "key": "marcus.pager_channel", "value": "+1-555-0102", "trust": 3, "valid_time": 1700001000, "source": "pagerduty_sync"},
        {"kind": "fact", "key": "iam-core.primary_oncall", "value": "elena", "trust": 3, "valid_time": 1700001000, "source": "pagerduty_sync"},
        {"kind": "fact", "key": "elena.pager_channel", "value": "+1-555-0202", "trust": 3, "valid_time": 1700001000, "source": "pagerduty_sync"},
        {"kind": "fact", "key": "finops-sre.primary_oncall", "value": "tomas", "trust": 3, "valid_time": 1700001000, "source": "pagerduty_sync"},
        {"kind": "fact", "key": "tomas.pager_channel", "value": "+1-555-0301", "trust": 2, "valid_time": 1700002000, "source": "cmdb_sync"},
        {"kind": "deletion", "key": "tomas.pager_channel", "trust": 2, "valid_time": None, "source": "undated_cleanup_slack", "reason": "rotation_handoff_note"},
        {"kind": "fact", "key": "search-sre.primary_oncall", "value": "kenji", "trust": 3, "valid_time": 1700001000, "source": "pagerduty_sync"},
        {"kind": "fact", "key": "kenji.pager_channel", "value": "+1-555-0401", "trust": 2, "valid_time": 1700001000, "source": "cmdb_sync"},
        {"kind": "deletion", "key": "kenji.pager_channel", "trust": 2, "valid_time": 1700002000, "source": "cmdb_sync", "reason": "number_rotated"},
        {"kind": "fact", "key": "kenji.pager_channel", "value": "+1-555-0402", "trust": 2, "valid_time": 1700003000, "source": "cmdb_sync"},
        {"kind": "fact", "key": "integrations-sre.primary_oncall", "value": "sara", "trust": 3, "valid_time": 1700001000, "source": "pagerduty_sync"},
        {"kind": "fact", "key": "sara.pager_channel", "value": "+1-555-0501", "trust": 3, "valid_time": 1700001000, "source": "pagerduty_sync"},
        {"kind": "fact", "key": "platform-edge.primary_oncall", "value": "omar", "trust": 3, "valid_time": 1700001000, "source": "pagerduty_sync"},
        {"kind": "fact", "key": "omar.pager_channel", "value": "+1-555-0502", "trust": 3, "valid_time": 1700001000, "source": "pagerduty_sync"},
        {"kind": "fact", "key": "observability-sre.primary_oncall", "value": "liang", "trust": 3, "valid_time": 1700001000, "source": "pagerduty_sync"},
        {"kind": "fact", "key": "liang.pager_channel", "value": "+1-555-0601", "trust": 3, "valid_time": 1700001000, "source": "pagerduty_sync"},
    ]

    per_service_records: dict[str, list[dict[str, Any]]] = {
        "payments-api": [
            {"kind": "fact", "key": "payments-api.owner_team", "value": "legacy-pay", "trust": 1, "valid_time": 1700009000, "source": "old_wiki"},
            {"kind": "fact", "key": "payments-api.owner_team", "value": "checkout-sre", "trust": 2, "valid_time": 1700001000, "source": "cmdb_sync"},
            {"kind": "fact", "key": "payments-api.owner_team", "value": "ledger-sre", "trust": 2, "valid_time": None, "source": "undated_handoff_doc"},
        ],
        "auth-gateway": [
            {"kind": "fact", "key": "auth-gateway.owner_team", "value": "legacy-ops", "trust": 0, "valid_time": 1700009500, "source": "chat_rumor"},
            {"kind": "fact", "key": "auth-gateway.owner_team", "value": "identity-sre", "trust": 2, "valid_time": 1700001000, "source": "cmdb_sync"},
            {"kind": "fact", "key": "auth-gateway.owner_team", "value": "iam-core", "trust": 2, "valid_time": 1700005000, "source": "cmdb_sync"},
        ],
        "billing-worker": [
            {"kind": "fact", "key": "billing-worker.owner_team", "value": "finops-sre", "trust": 3, "valid_time": 1700001000, "source": "service_catalog"},
        ],
        "search-indexer": [
            {"kind": "fact", "key": "search-indexer.owner_team", "value": "search-sre", "trust": 3, "valid_time": 1700001000, "source": "service_catalog"},
        ],
        "webhook-dispatcher": [
            {"kind": "fact", "key": "webhook-dispatcher.owner_team", "value": "integrations-sre", "trust": 1, "valid_time": None, "source": "slack_postmortem_a"},
            {"kind": "fact", "key": "webhook-dispatcher.owner_team", "value": "platform-edge", "trust": 1, "valid_time": None, "source": "slack_postmortem_b"},
        ],
        "telemetry-ingest": [
            {"kind": "fact", "key": "telemetry-ingest.owner_team", "value": "platform-edge", "trust": 1, "valid_time": 1700008000, "source": "slack_note"},
            {"kind": "fact", "key": "telemetry-ingest.owner_team", "value": "observability-sre", "trust": 3, "valid_time": 1700001000, "source": "service_catalog"},
        ],
    }

    per_service_overrides: dict[str, list[dict[str, Any]]] = {
        "payments-api": [
            {"kind": "fact", "key": "payments-api.owner_team", "value": "checkout-sre", "trust": 3, "valid_time": 1700010000, "source": "incident_commander"},
        ],
        "billing-worker": [
            {"kind": "deletion", "key": "tomas.pager_channel", "trust": 3, "valid_time": 1700010000, "source": "hr_offboarding", "reason": "pager_decommissioned"},
        ],
    }

    selected_services = canonical_services[:num_services]
    records: list[dict[str, Any]] = list(base_team_directory)
    rules: list[dict[str, Any]] = []
    overrides: list[dict[str, Any]] = []

    for svc in selected_services:
        records.extend(per_service_records[svc])
        rules.append(
            {
                "source": f"{svc}.owner_team",
                "target": f"{svc}.compliance_sla",
                "mapping": dict(sla_map),
                "trust": None,
                "name": f"{svc}_sla_rule",
            }
        )
        overrides.extend(per_service_overrides.get(svc, []))

    # Deterministically synthesize extra services when num_services > 6
    if num_services > len(canonical_services):
        rng = random.Random(seed)
        resolved_teams = ["iam-core", "search-sre", "observability-sre"]
        for idx in range(len(canonical_services), num_services):
            svc = f"edge-svc-{idx:02d}"
            selected_services.append(svc)
            mode = idx % 3
            if mode == 0:
                # Convergent SLA, divergent ownership (dated vs undated at trust=2)
                records.append(
                    {"kind": "fact", "key": f"{svc}.owner_team", "value": "checkout-sre", "trust": 2, "valid_time": 1700001000 + idx, "source": "cmdb_sync"}
                )
                records.append(
                    {"kind": "fact", "key": f"{svc}.owner_team", "value": "ledger-sre", "trust": 2, "valid_time": None, "source": "runbook_note"}
                )
            elif mode == 1:
                # Resolved by recency after stale low-trust rumor
                winner = resolved_teams[rng.randrange(len(resolved_teams))]
                records.append(
                    {"kind": "fact", "key": f"{svc}.owner_team", "value": "legacy-ops", "trust": 0, "valid_time": 1700090000, "source": "rumor"}
                )
                records.append(
                    {"kind": "fact", "key": f"{svc}.owner_team", "value": "identity-sre", "trust": 2, "valid_time": 1700001000, "source": "cmdb_sync"}
                )
                records.append(
                    {"kind": "fact", "key": f"{svc}.owner_team", "value": winner, "trust": 2, "valid_time": 1700004000 + idx, "source": "cmdb_sync"}
                )
            else:
                # Equal-trust undated Slack conflict
                records.append(
                    {"kind": "fact", "key": f"{svc}.owner_team", "value": "integrations-sre", "trust": 1, "valid_time": None, "source": "slack_a"}
                )
                records.append(
                    {"kind": "fact", "key": f"{svc}.owner_team", "value": "platform-edge", "trust": 1, "valid_time": None, "source": "slack_b"}
                )
            rules.append(
                {
                    "source": f"{svc}.owner_team",
                    "target": f"{svc}.compliance_sla",
                    "mapping": dict(sla_map),
                    "trust": None,
                    "name": f"{svc}_sla_rule",
                }
            )

    return copy.deepcopy(
        {
            "services": selected_services,
            "records": records,
            "rules": rules,
            "overrides": overrides,
        }
    )


def scenario_to_items(
    scenario: Mapping[str, Any],
) -> list[FactVersion | DeletionVersion | DependencyRule]:
    """Validate `scenario` and build canonical store items (versions and rules)."""
    clean = _validate_scenario(scenario)
    return _records_to_items(clean["records"], clean["rules"])


def _records_to_items(
    records: Sequence[Mapping[str, Any]],
    rules: Sequence[Mapping[str, Any]],
) -> list[FactVersion | DeletionVersion | DependencyRule]:
    items: list[FactVersion | DeletionVersion | DependencyRule] = []
    for rec in records:
        if rec["kind"] == "fact":
            items.append(
                FactVersion(
                    key=FactKey.parse(rec["key"]),
                    value=rec["value"],
                    trust=rec["trust"],
                    valid_time=rec["valid_time"],
                    source=rec["source"],
                )
            )
        else:
            items.append(
                DeletionVersion(
                    key=FactKey.parse(rec["key"]),
                    trust=rec["trust"],
                    valid_time=rec["valid_time"],
                    source=rec["source"],
                    reason=rec.get("reason", ""),
                )
            )
    for r in rules:
        items.append(
            build_dependency_rule(
                source=r["source"],
                target=r["target"],
                mapping=r["mapping"],
                trust=r.get("trust"),
                name=r.get("name", ""),
            )
        )
    return items


def _classify_escalation(pager_res: CertainResult) -> str:
    if pager_res.status == "UNDETERMINED":
        return "HOLD_AND_ESCALATE_IC"
    if pager_res.value is None:
        return "FALLBACK_BACKUP_ROTATION"
    return "AUTO_PAGE"


def _evaluate_store_routing(store: MemoryStore, services: Sequence[str]) -> dict[str, dict[str, Any]]:
    routing: dict[str, dict[str, Any]] = {}
    for svc in services:
        pager_query = PathQuery(root=svc, path=("owner_team", "primary_oncall", "pager_channel"))
        owner_query = PathQuery(root=svc, path=("owner_team",))
        sla_query = PathQuery(root=svc, path=("compliance_sla",))

        pager_res = evaluate_query(store, pager_query)
        owner_res = evaluate_query(store, owner_query)
        sla_res = evaluate_query(store, sla_query)

        routing[svc] = {
            "action": _classify_escalation(pager_res),
            "pager_query": pager_query.label,
            "pager": pager_res.to_dict(),
            "owner": owner_res.to_dict(),
            "compliance_sla": sla_res.to_dict(),
        }
    return routing


def evaluate_incident_routing(
    scenario: Mapping[str, Any],
    *,
    seed: int = 42,
    shuffle_trials: int = 8,
) -> dict[str, Any]:
    """Run two-phase incident routing (pre-override and post-override) with order-invariance verification."""
    seed = _require_int(seed, "seed")
    shuffle_trials = _require_int(shuffle_trials, "shuffle_trials", minimum=1)
    clean = _validate_scenario(scenario)

    services = clean["services"]
    base_items = _records_to_items(clean["records"], clean["rules"])
    store = MemoryStore().clone_from_items(base_items)

    pre_routing = _evaluate_store_routing(store, services)
    pre_repairs = count_preferred_repairs(store)

    # Verify strict ingestion order-independence across reversed + seeded permutations
    order_invariance_verified = True
    reversed_store = MemoryStore().clone_from_items(reversed(base_items))
    if _evaluate_store_routing(reversed_store, services) != pre_routing:
        order_invariance_verified = False

    rng = random.Random(seed)
    for _ in range(shuffle_trials):
        shuffled = list(base_items)
        rng.shuffle(shuffled)
        candidate_store = MemoryStore().clone_from_items(shuffled)
        if _evaluate_store_routing(candidate_store, services) != pre_routing:
            order_invariance_verified = False
            break

    # Phase 2: apply authoritative SRE overrides on a fresh store (no mutation of caller state)
    override_items = _records_to_items(clean["overrides"], [])
    post_store = MemoryStore().clone_from_items(base_items + override_items)
    post_routing = _evaluate_store_routing(post_store, services)
    post_repairs = count_preferred_repairs(post_store)

    safe_auto_pages = sum(1 for entry in pre_routing.values() if entry["action"] == "AUTO_PAGE")
    abstained_escalations = sum(
        1 for entry in pre_routing.values() if entry["action"] == "HOLD_AND_ESCALATE_IC"
    )
    backup_fallbacks = sum(
        1 for entry in pre_routing.values() if entry["action"] == "FALLBACK_BACKUP_ROTATION"
    )
    convergent_sla_decisions = sum(
        1
        for entry in pre_routing.values()
        if entry["owner"]["status"] == "UNDETERMINED"
        and entry["compliance_sla"]["status"] == "CERTAIN"
        and entry["compliance_sla"]["value"] is not None
    )
    resolved_after_override = sum(
        1
        for svc in services
        if pre_routing[svc]["pager"]["status"] == "UNDETERMINED"
        and post_routing[svc]["pager"]["status"] == "CERTAIN"
    )
    witness_count = sum(len(entry["pager"]["witnesses"]) for entry in pre_routing.values())

    return copy.deepcopy(
        {
            "metrics": {
                "services_evaluated": len(services),
                "safe_auto_pages": safe_auto_pages,
                "abstained_escalations": abstained_escalations,
                "backup_fallbacks": backup_fallbacks,
                "convergent_sla_decisions": convergent_sla_decisions,
                "resolved_after_override": resolved_after_override,
                "witness_count": witness_count,
                "order_invariance_verified": order_invariance_verified,
                "shuffle_trials": shuffle_trials,
                "pre_override_preferred_repairs": pre_repairs,
                "post_override_preferred_repairs": post_repairs,
            },
            "result": {
                "pre_override": pre_routing,
                "post_override": post_routing,
            },
        }
    )


def run_use_case(
    *,
    seed: int = 42,
    num_services: int = 6,
    shuffle_trials: int = 8,
) -> dict[str, Any]:
    """Execute the incident escalation use case and return structured JSON-ready output."""
    scenario = build_incident_scenario(seed=seed, num_services=num_services)
    output = evaluate_incident_routing(scenario, seed=seed, shuffle_trials=shuffle_trials)
    return {
        "slug": SLUG,
        "title": TITLE,
        "summary": SUMMARY,
        "metrics": output["metrics"],
        "result": output["result"],
    }
