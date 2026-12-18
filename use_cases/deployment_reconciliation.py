"""Multi-Region Agent Deployment & Config Reconciliation use case.

Demonstrates reconciliation of out-of-order regional agent reports, dated CI
manifests vs undated emergency hotfix notes, branch-correlated diamond
compatibility invariants, convergent bidirectional cyclic failover-region rules,
explicit high-trust pins overriding lower-trust derived defaults, rooted
multi-hop TLS path queries, and strict permutation order-independence.
"""

from __future__ import annotations

import copy
import math
import random
import re
from typing import Any, Mapping, Sequence

from certain_answer_memory import (
    DeletionVersion,
    DependencyRule,
    FactKey,
    FactVersion,
    MemoryStore,
    PathQuery,
    build_dependency_rule,
    count_preferred_repairs,
    evaluate_query,
    maximal_undominated_versions,
)

_ENTITY_ID_RE = re.compile(r"^[A-Za-z0-9_:-]+$")

SLUG = "deployment_reconciliation"
TITLE = "Multi-Region Agent Deployment & Config Reconciliation"
SUMMARY = (
    "Reconciles out-of-order regional agent reports, undated hotfix notes, "
    "diamond slot-compatibility invariants, and bidirectional failover-region "
    "rules to gate rollouts with order-independent certainty."
)

FAILOVER_PAIR_MAP: dict[str, str] = {
    "us-east-1": "us-west-2",
    "us-west-2": "us-east-1",
    "eu-central-1": "eu-west-1",
    "eu-west-1": "eu-central-1",
}

REGION_TOPOLOGY_RECORDS: tuple[dict[str, Any], ...] = (
    {"kind": "fact", "key": "us-east-1.ingress_gw", "value": "gw-us-e", "trust": 3, "valid_time": 1700001000, "source": "infra_tf"},
    {"kind": "fact", "key": "us-west-2.ingress_gw", "value": "gw-us-w", "trust": 3, "valid_time": 1700001000, "source": "infra_tf"},
    {"kind": "fact", "key": "eu-central-1.ingress_gw", "value": "gw-eu-c", "trust": 3, "valid_time": 1700001000, "source": "infra_tf"},
    {"kind": "fact", "key": "eu-west-1.ingress_gw", "value": "gw-eu-w", "trust": 3, "valid_time": 1700001000, "source": "infra_tf"},
    {"kind": "fact", "key": "gw-us-e.tls_profile", "value": "TLS1.3-FIPS", "trust": 3, "valid_time": 1700001000, "source": "sec_policy"},
    {"kind": "fact", "key": "gw-us-w.tls_profile", "value": "TLS1.3-FIPS", "trust": 3, "valid_time": 1700001000, "source": "sec_policy"},
    {"kind": "fact", "key": "gw-eu-c.tls_profile", "value": "TLS1.3-EU", "trust": 3, "valid_time": 1700001000, "source": "sec_policy"},
    {"kind": "fact", "key": "gw-eu-w.tls_profile", "value": "TLS1.3-EU", "trust": 3, "valid_time": 1700001000, "source": "sec_policy"},
)


def _require_int(value: Any, name: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer.")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}.")
    return value


def _validate_record(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise ValueError("Deployment evidence records must be mappings.")
    kind = raw.get("kind")
    if kind not in ("fact", "deletion"):
        raise ValueError(f"Record kind must be 'fact' or 'deletion', got {kind!r}.")
    key = raw.get("key")
    if not isinstance(key, str) or not key.strip():
        raise ValueError("Record 'key' must be a non-empty string.")
    FactKey.parse(key)
    trust = _require_int(raw.get("trust", 1), "record.trust")
    valid_time = raw.get("valid_time")
    if valid_time is not None:
        if isinstance(valid_time, bool) or not isinstance(valid_time, (int, float, str)):
            raise ValueError("record.valid_time must be a finite number, ISO string, or None.")
        if isinstance(valid_time, float) and not math.isfinite(valid_time):
            raise ValueError("record.valid_time must be finite.")
    if "source" in raw:
        raw_source = raw["source"]
        if not isinstance(raw_source, str):
            raise ValueError("record.source must be a string.")
        source = raw_source.strip()
    else:
        source = ""
    if kind == "fact":
        if "value" not in raw or raw["value"] is None:
            raise ValueError(f"Fact record for {key!r} must have a non-None value.")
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
            raise ValueError("deletion record.reason must be a string.")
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


def _validate_scenario(scenario: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(scenario, Mapping):
        raise ValueError("scenario must be a mapping.")
    raw_apps = scenario.get("apps")
    if not isinstance(raw_apps, Sequence) or isinstance(raw_apps, (str, bytes)) or not raw_apps:
        raise ValueError("scenario['apps'] must be a non-empty sequence of app identifiers.")
    apps: list[str] = []
    seen: set[str] = set()
    for app in raw_apps:
        if not isinstance(app, str) or not app.strip():
            raise ValueError("App identifiers must be non-empty strings.")
        cleaned = app.strip()
        if not _ENTITY_ID_RE.fullmatch(cleaned):
            raise ValueError(
                f"App identifier must match ^[A-Za-z0-9_:-]+$: {cleaned!r}"
            )
        if cleaned in seen:
            raise ValueError(f"Duplicate app identifier: {cleaned!r}")
        seen.add(cleaned)
        apps.append(cleaned)

    raw_records = scenario.get("records")
    if not isinstance(raw_records, Sequence) or isinstance(raw_records, (str, bytes)) or not raw_records:
        raise ValueError("scenario['records'] must be a non-empty sequence of records.")
    records = [_validate_record(rec) for rec in raw_records]

    return {
        "apps": apps,
        "records": records,
    }


def build_deployment_scenario(*, seed: int = 42, num_apps: int = 6) -> dict[str, Any]:
    """Build a deterministic multi-region deployment reconciliation scenario."""
    seed = _require_int(seed, "seed")
    num_apps = _require_int(num_apps, "num_apps", minimum=1)

    canonical_apps = [
        "checkout-svc",
        "orders-svc",
        "ledger-svc",
        "catalog-svc",
        "notify-svc",
        "dr-standby-svc",
    ]

    per_app_records: dict[str, list[dict[str, Any]]] = {
        # 1. Dated CI manifest vs undated manual hotfix at equal trust -> slot UNDETERMINED,
        #    diamond schema_compatible CERTAIN (True), failover_region CERTAIN
        "checkout-svc": [
            {"kind": "fact", "key": "checkout-svc.release_slot", "value": "blue", "trust": 2, "valid_time": 1700010000, "source": "ci_pipeline"},
            {"kind": "fact", "key": "checkout-svc.release_slot", "value": "green", "trust": 2, "valid_time": None, "source": "hotfix_sticky_note"},
            {"kind": "fact", "key": "checkout-svc.active_region", "value": "us-east-1", "trust": 3, "valid_time": 1700010000, "source": "global_dns"},
        ],
        # 2. Out-of-order CI manifests + stale low-trust probe -> fully CERTAIN READY_TO_DEPLOY
        "orders-svc": [
            {"kind": "fact", "key": "orders-svc.release_slot", "value": "blue", "trust": 1, "valid_time": 1700099999, "source": "stale_canary_probe"},
            {"kind": "fact", "key": "orders-svc.release_slot", "value": "green", "trust": 2, "valid_time": 1700020000, "source": "ci_pipeline"},
            {"kind": "fact", "key": "orders-svc.release_slot", "value": "blue", "trust": 2, "valid_time": 1700010000, "source": "ci_pipeline"},
            {"kind": "fact", "key": "orders-svc.active_region", "value": "eu-central-1", "trust": 2, "valid_time": 1700020000, "source": "regional_agent"},
        ],
        # 3. Multi-branch cyclic failover-region conflict (us-east-1 <-> us-west-2):
        #    active_region & failover_region UNDETERMINED, yet TLS profile converges to TLS1.3-FIPS!
        "ledger-svc": [
            {"kind": "fact", "key": "ledger-svc.release_slot", "value": "blue", "trust": 3, "valid_time": 1700010000, "source": "release_controller"},
            {"kind": "fact", "key": "ledger-svc.active_region", "value": "us-east-1", "trust": 2, "valid_time": None, "source": "agent_us_east"},
            {"kind": "fact", "key": "ledger-svc.active_region", "value": "us-west-2", "trust": 2, "valid_time": None, "source": "agent_us_west"},
        ],
        # 4. Ambiguous release_slot (blue vs green) with explicit trust=3 canary_endpoint pin
        #    overriding lower-trust derived canary_endpoint
        "catalog-svc": [
            {"kind": "fact", "key": "catalog-svc.release_slot", "value": "blue", "trust": 2, "valid_time": None, "source": "agent_a"},
            {"kind": "fact", "key": "catalog-svc.release_slot", "value": "green", "trust": 2, "valid_time": None, "source": "agent_b"},
            {"kind": "fact", "key": "catalog-svc.canary_endpoint", "value": "https://pinned-catalog.internal", "trust": 3, "valid_time": 1700015000, "source": "release_controller_pin"},
            {"kind": "fact", "key": "catalog-svc.active_region", "value": "eu-west-1", "trust": 3, "valid_time": 1700010000, "source": "global_dns"},
        ],
        # 5. Clean authoritative deployment -> READY_TO_DEPLOY
        "notify-svc": [
            {"kind": "fact", "key": "notify-svc.release_slot", "value": "green", "trust": 3, "valid_time": 1700012000, "source": "release_controller"},
            {"kind": "fact", "key": "notify-svc.active_region", "value": "eu-west-1", "trust": 3, "valid_time": 1700012000, "source": "global_dns"},
        ],
        # 6. DR standby app reporting only failover_region (no base active_region):
        #    reverse cyclic rule (failover_region -> active_region) is required via Tarjan SCC
        #    fixed-point closure to derive active_region="us-east-1" and tls_profile="TLS1.3-FIPS"
        "dr-standby-svc": [
            {"kind": "fact", "key": "dr-standby-svc.release_slot", "value": "green", "trust": 3, "valid_time": 1700012000, "source": "release_controller"},
            {"kind": "fact", "key": "dr-standby-svc.failover_region", "value": "us-west-2", "trust": 3, "valid_time": 1700012000, "source": "dr_coordinator"},
        ],
    }

    selected_apps = canonical_apps[:num_apps]
    records: list[dict[str, Any]] = [dict(rec) for rec in REGION_TOPOLOGY_RECORDS]
    for app in selected_apps:
        records.extend(per_app_records[app])

    if num_apps > len(canonical_apps):
        rng = random.Random(seed)
        regions = ["us-east-1", "us-west-2", "eu-central-1", "eu-west-1"]
        for idx in range(len(canonical_apps), num_apps):
            app = f"micro-svc-{idx:02d}"
            selected_apps.append(app)
            mode = idx % 3
            region = regions[rng.randrange(len(regions))]
            if mode == 0:
                # Dated CI manifest vs undated hotfix
                records.append({"kind": "fact", "key": f"{app}.release_slot", "value": "blue", "trust": 2, "valid_time": 1700010000 + idx, "source": "ci_pipeline"})
                records.append({"kind": "fact", "key": f"{app}.release_slot", "value": "green", "trust": 2, "valid_time": None, "source": "hotfix_sticky_note"})
                records.append({"kind": "fact", "key": f"{app}.active_region", "value": region, "trust": 3, "valid_time": 1700010000, "source": "global_dns"})
            elif mode == 1:
                # Clean recency resolution
                records.append({"kind": "fact", "key": f"{app}.release_slot", "value": "blue", "trust": 2, "valid_time": 1700010000, "source": "ci_pipeline"})
                records.append({"kind": "fact", "key": f"{app}.release_slot", "value": "green", "trust": 2, "valid_time": 1700020000 + idx, "source": "ci_pipeline"})
                records.append({"kind": "fact", "key": f"{app}.active_region", "value": region, "trust": 3, "valid_time": 1700020000, "source": "global_dns"})
            else:
                # Cyclic region conflict inside one geographic pair
                pair = ("us-east-1", "us-west-2") if idx % 2 == 0 else ("eu-central-1", "eu-west-1")
                records.append({"kind": "fact", "key": f"{app}.release_slot", "value": "blue", "trust": 3, "valid_time": 1700010000, "source": "release_controller"})
                records.append({"kind": "fact", "key": f"{app}.active_region", "value": pair[0], "trust": 2, "valid_time": None, "source": "agent_a"})
                records.append({"kind": "fact", "key": f"{app}.active_region", "value": pair[1], "trust": 2, "valid_time": None, "source": "agent_b"})

    return copy.deepcopy({"apps": selected_apps, "records": records})


def scenario_to_items(
    scenario: Mapping[str, Any],
) -> list[FactVersion | DeletionVersion | DependencyRule]:
    """Validate `scenario` and build canonical store items (versions and rules)."""
    clean = _validate_scenario(scenario)
    return _build_app_items(clean["apps"], clean["records"])


def _build_app_items(
    apps: Sequence[str],
    records: Sequence[Mapping[str, Any]],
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

    for app in apps:
        db_blue = f"{app}-db-blue"
        db_green = f"{app}-db-green"
        cache_blue = f"{app}-cache-blue"
        cache_green = f"{app}-cache-green"
        escaped_app = app.replace("{", "{{").replace("}", "}}")

        # Diamond fan-out from release_slot
        items.append(
            build_dependency_rule(
                source=FactKey(app, "release_slot"),
                target=FactKey(app, "db_cluster"),
                mapping={"blue": db_blue, "green": db_green},
                name=f"{app}_slot_to_db",
            )
        )
        items.append(
            build_dependency_rule(
                source=FactKey(app, "release_slot"),
                target=FactKey(app, "cache_tier"),
                mapping={"blue": cache_blue, "green": cache_green},
                name=f"{app}_slot_to_cache",
            )
        )
        # Diamond join: branch-correlated compatibility invariant
        items.append(
            build_dependency_rule(
                sources=[FactKey(app, "db_cluster"), FactKey(app, "cache_tier")],
                target=FactKey(app, "schema_compatible"),
                mapping={
                    (db_blue, cache_blue): True,
                    (db_green, cache_green): True,
                    (db_blue, cache_green): False,
                    (db_green, cache_blue): False,
                },
                name=f"{app}_schema_compat",
            )
        )
        # Derived canary endpoint (can be overridden by higher-trust explicit pin)
        items.append(
            build_dependency_rule(
                source=FactKey(app, "release_slot"),
                target=FactKey(app, "canary_endpoint"),
                template=f"https://{escaped_app}-{{0}}.internal",
                name=f"{app}_canary_template",
            )
        )
        # Bidirectional reinforcing cyclic failover rules
        items.append(
            build_dependency_rule(
                source=FactKey(app, "active_region"),
                target=FactKey(app, "failover_region"),
                mapping=FAILOVER_PAIR_MAP,
                name=f"{app}_active_to_failover",
            )
        )
        items.append(
            build_dependency_rule(
                source=FactKey(app, "failover_region"),
                target=FactKey(app, "active_region"),
                mapping=FAILOVER_PAIR_MAP,
                name=f"{app}_failover_to_active",
            )
        )

    return items


def _evaluate_apps(store: MemoryStore, apps: Sequence[str]) -> dict[str, dict[str, Any]]:
    evaluated: dict[str, dict[str, Any]] = {}
    for app in apps:
        slot_key = FactKey(app, "release_slot")
        slot_res = evaluate_query(store, slot_key)
        region_res = evaluate_query(store, FactKey(app, "active_region"))
        failover_res = evaluate_query(store, FactKey(app, "failover_region"))
        compat_res = evaluate_query(store, FactKey(app, "schema_compatible"))
        canary_res = evaluate_query(store, FactKey(app, "canary_endpoint"))
        tls_query = PathQuery(root=app, path=("active_region", "ingress_gw", "tls_profile"))
        tls_res = evaluate_query(store, tls_query)

        ready = (
            slot_res.status == "CERTAIN"
            and slot_res.value is not None
            and region_res.status == "CERTAIN"
            and region_res.value is not None
            and failover_res.status == "CERTAIN"
            and failover_res.value is not None
            and compat_res.status == "CERTAIN"
            and compat_res.value is True
            and canary_res.status == "CERTAIN"
            and canary_res.value is not None
            and tls_res.status == "CERTAIN"
            and tls_res.value is not None
        )

        # Detect active dated-vs-undated hotfix conflict on maximal undominated versions
        hotfix_conflict = False
        if slot_res.status == "UNDETERMINED":
            slot_versions = maximal_undominated_versions(store.versions_for(slot_key))
            for i in range(len(slot_versions)):
                for j in range(i + 1, len(slot_versions)):
                    a, b = slot_versions[i], slot_versions[j]
                    if (
                        (a.valid_time is None) != (b.valid_time is None)
                        and a.outcome_token != b.outcome_token
                    ):
                        hotfix_conflict = True
                        break
                if hotfix_conflict:
                    break

        evaluated[app] = {
            "gate": "READY_TO_DEPLOY" if ready else "BLOCK_ROLLOUT",
            "hotfix_incomparable_conflict": hotfix_conflict,
            "release_slot": slot_res.to_dict(),
            "active_region": region_res.to_dict(),
            "failover_region": failover_res.to_dict(),
            "schema_compatible": compat_res.to_dict(),
            "canary_endpoint": canary_res.to_dict(),
            "tls_profile": tls_res.to_dict(),
        }
    return evaluated


def reconcile_deployments(
    scenario: Mapping[str, Any],
    *,
    seed: int = 42,
    replay_permutations: int = 10,
) -> dict[str, Any]:
    """Reconcile multi-region deployment configs and verify strict permutation order-independence."""
    seed = _require_int(seed, "seed")
    replay_permutations = _require_int(replay_permutations, "replay_permutations", minimum=1)
    clean = _validate_scenario(scenario)

    apps = clean["apps"]
    items = _build_app_items(apps, clean["records"])
    canonical_store = MemoryStore().clone_from_items(items)
    canonical_eval = _evaluate_apps(canonical_store, apps)
    global_repairs = count_preferred_repairs(canonical_store)

    # Out-of-order distributed agent replay check (reversed + seeded permutations)
    matches = 0
    total_replays = 1 + replay_permutations

    rev_store = MemoryStore().clone_from_items(reversed(items))
    if _evaluate_apps(rev_store, apps) == canonical_eval and count_preferred_repairs(rev_store) == global_repairs:
        matches += 1

    rng = random.Random(seed)
    for _ in range(replay_permutations):
        shuffled = list(items)
        rng.shuffle(shuffled)
        cand_store = MemoryStore().clone_from_items(shuffled)
        if _evaluate_apps(cand_store, apps) == canonical_eval and count_preferred_repairs(cand_store) == global_repairs:
            matches += 1

    ready_count = sum(1 for entry in canonical_eval.values() if entry["gate"] == "READY_TO_DEPLOY")
    blocked_count = sum(1 for entry in canonical_eval.values() if entry["gate"] == "BLOCK_ROLLOUT")
    diamond_invariants_certain = sum(
        1
        for entry in canonical_eval.values()
        if entry["schema_compatible"]["status"] == "CERTAIN"
        and entry["schema_compatible"]["value"] is True
    )
    hotfix_conflicts_detected = sum(
        1 for entry in canonical_eval.values() if entry["hotfix_incomparable_conflict"]
    )
    convergent_tls_under_region_conflict = sum(
        1
        for entry in canonical_eval.values()
        if entry["active_region"]["status"] == "UNDETERMINED"
        and entry["tls_profile"]["status"] == "CERTAIN"
        and entry["tls_profile"]["value"] is not None
    )
    pinned_endpoints_overriding_conflict = sum(
        1
        for entry in canonical_eval.values()
        if entry["release_slot"]["status"] == "UNDETERMINED"
        and entry["canary_endpoint"]["status"] == "CERTAIN"
        and entry["canary_endpoint"]["value"] is not None
    )
    reverse_failover_derivations = sum(
        1
        for app, entry in canonical_eval.items()
        if not canonical_store.versions_for(FactKey(app, "active_region"))
        and entry["active_region"]["status"] == "CERTAIN"
        and entry["active_region"]["value"] is not None
    )

    return copy.deepcopy(
        {
            "metrics": {
                "apps_reconciled": len(apps),
                "ready_to_deploy": ready_count,
                "blocked_by_conflict": blocked_count,
                "diamond_invariants_certain": diamond_invariants_certain,
                "hotfix_conflicts_detected": hotfix_conflicts_detected,
                "convergent_tls_under_region_conflict": convergent_tls_under_region_conflict,
                "pinned_endpoints_overriding_conflict": pinned_endpoints_overriding_conflict,
                "reverse_failover_derivations": reverse_failover_derivations,
                "replay_permutations_tested": total_replays,
                "order_invariance_rate": round(matches / total_replays, 6),
                "global_preferred_repairs": global_repairs,
            },
            "result": {
                "apps": canonical_eval,
            },
        }
    )


def run_use_case(
    *,
    seed: int = 42,
    num_apps: int = 6,
    replay_permutations: int = 10,
) -> dict[str, Any]:
    """Execute the multi-region deployment reconciliation use case."""
    scenario = build_deployment_scenario(seed=seed, num_apps=num_apps)
    output = reconcile_deployments(
        scenario,
        seed=seed,
        replay_permutations=replay_permutations,
    )
    return {
        "slug": SLUG,
        "title": TITLE,
        "summary": SUMMARY,
        "metrics": output["metrics"],
        "result": output["result"],
    }
