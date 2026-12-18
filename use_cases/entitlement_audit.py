"""Zero-Trust Identity & Access Entitlement Compliance Auditing use case.

Demonstrates multi-source dependency rules (`(role, clearance) -> prod_db_access`),
diamond branch correlation (`iam_profile -> {role, clearance} -> prod_db_access`),
versioned revocation cascades (authoritative offboarding vs incomparable undated
revocation vs dated re-grant), deterministic offline transcript ingestion via
`TranscriptAdapter`, priority DAG pruning metrics, and component factorization.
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
    TranscriptAdapter,
    build_dependency_rule,
    build_priority_dag,
    connected_key_components,
    count_preferred_repairs,
    evaluate_query,
    generate_component_repairs,
    translate_question_deterministic,
)

_ENTITY_ID_RE = re.compile(r"^[A-Za-z0-9_:-]+$")

SLUG = "entitlement_audit"
TITLE = "Zero-Trust Identity & Access Entitlement Compliance Auditing"
SUMMARY = (
    "Audits multi-source IAM roles, clearance tiers, offboarding revocations, "
    "and audit-ticket transcripts using multi-source dependency rules and "
    "priority DAG pruning to allow, deny, or quarantine access."
)

ACCESS_POLICY_MATRIX: dict[tuple[str, str], str] = {
    ("dba", "L3"): "ALLOW",
    ("sre", "L3"): "ALLOW",
    ("dba", "L2"): "READ_ONLY",
    ("sre", "L2"): "READ_ONLY",
    ("developer", "L3"): "READ_ONLY",
    ("developer", "L2"): "DENY",
    ("contractor", "L1"): "DENY",
    ("contractor", "L2"): "DENY",
}

PROFILE_ROLE_MAP: dict[str, str] = {
    "oncall_dba_l3": "dba",
    "oncall_sre_l3": "sre",
    "oncall_dba_l2": "dba",
    "senior_dev_l3": "developer",
    "dev_standard_l2": "developer",
    "contractor_temp_l1": "contractor",
}

PROFILE_CLEARANCE_MAP: dict[str, str] = {
    "oncall_dba_l3": "L3",
    "oncall_sre_l3": "L3",
    "oncall_dba_l2": "L2",
    "senior_dev_l3": "L3",
    "dev_standard_l2": "L2",
    "contractor_temp_l1": "L1",
}


def _require_int(value: Any, name: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer.")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}.")
    return value


def _validate_record(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise ValueError("Entitlement evidence records must be mappings.")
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
    raw_principals = scenario.get("principals")
    if (
        not isinstance(raw_principals, Sequence)
        or isinstance(raw_principals, (str, bytes))
        or not raw_principals
    ):
        raise ValueError("scenario['principals'] must be a non-empty sequence of principal IDs.")

    principals: list[str] = []
    seen: set[str] = set()
    for p in raw_principals:
        if not isinstance(p, str) or not p.strip():
            raise ValueError("Principal IDs must be non-empty strings.")
        cleaned = p.strip()
        if not _ENTITY_ID_RE.fullmatch(cleaned):
            raise ValueError(
                f"Principal ID must match ^[A-Za-z0-9_:-]+$: {cleaned!r}"
            )
        if cleaned in seen:
            raise ValueError(f"Duplicate principal ID: {cleaned!r}")
        seen.add(cleaned)
        principals.append(cleaned)

    raw_records = scenario.get("records")
    if not isinstance(raw_records, Sequence) or isinstance(raw_records, (str, bytes)) or not raw_records:
        raise ValueError("scenario['records'] must be a non-empty sequence of records.")
    records = [_validate_record(rec) for rec in raw_records]

    transcript = scenario.get("transcript", "")
    if not isinstance(transcript, str):
        raise ValueError("scenario['transcript'] must be a string.")

    raw_policy = scenario.get("policy_matrix", ACCESS_POLICY_MATRIX)
    if not isinstance(raw_policy, Mapping) or not raw_policy:
        raise ValueError("scenario['policy_matrix'] must be a non-empty mapping.")
    policy_matrix: dict[tuple[str, str], str] = {}
    for pair, decision in raw_policy.items():
        if (
            not isinstance(pair, (tuple, list))
            or len(pair) != 2
            or not all(isinstance(part, str) and part.strip() for part in pair)
        ):
            raise ValueError("policy_matrix keys must be (role, clearance) string pairs.")
        if not isinstance(decision, str) or decision not in ("ALLOW", "READ_ONLY", "DENY"):
            raise ValueError(
                f"policy_matrix values must be 'ALLOW', 'READ_ONLY', or 'DENY', got {decision!r}."
            )
        cleaned_pair = (pair[0].strip(), pair[1].strip())
        if cleaned_pair in policy_matrix:
            raise ValueError(
                f"Duplicate policy_matrix key after stripping whitespace: {cleaned_pair!r}."
            )
        policy_matrix[cleaned_pair] = decision

    return {
        "principals": principals,
        "records": records,
        "transcript": transcript,
        "policy_matrix": policy_matrix,
    }


def build_entitlement_scenario(*, seed: int = 42, num_principals: int = 6) -> dict[str, Any]:
    """Build a deterministic zero-trust IAM entitlement compliance audit scenario."""
    seed = _require_int(seed, "seed")
    num_principals = _require_int(num_principals, "num_principals", minimum=1)

    canonical_principals = [
        "u_ava",
        "u_ben",
        "u_clara",
        "u_diego",
        "u_farah",
        "u_gavin",
    ]

    per_principal_records: dict[str, list[dict[str, Any]]] = {
        # 1. Clear authoritative allow; lower-trust stale role pruned by trust dominance
        "u_ava": [
            {"kind": "fact", "key": "u_ava.role", "value": "developer", "trust": 1, "valid_time": 1700009000, "source": "stale_ticket"},
            {"kind": "fact", "key": "u_ava.role", "value": "dba", "trust": 3, "valid_time": 1700001000, "source": "hr_directory"},
            {"kind": "fact", "key": "u_ava.clearance", "value": "L3", "trust": 3, "valid_time": 1700001000, "source": "security_vault"},
        ],
        # 2. True two-axis diamond branch correlation: iam_profile conflicts between
        #    oncall_dba_l2 -> (dba, L2) -> READ_ONLY and senior_dev_l3 -> (developer, L3) -> READ_ONLY.
        #    Both role (dba vs developer) AND clearance (L2 vs L3) diverge across branches, and
        #    uncorrelated Cartesian cross-pairs (dba, L3)->ALLOW / (developer, L2)->DENY would
        #    diverge, yet branch-correlated evaluation proves prod_db_access is CERTAIN READ_ONLY!
        "u_ben": [
            {"kind": "fact", "key": "u_ben.iam_profile", "value": "oncall_dba_l2", "trust": 2, "valid_time": None, "source": "idp_group_a"},
            {"kind": "fact", "key": "u_ben.iam_profile", "value": "senior_dev_l3", "trust": 2, "valid_time": None, "source": "idp_group_b"},
        ],
        # 3. Authoritative HR offboarding revocation dominates IdP grant -> cascade DENY
        "u_clara": [
            {"kind": "fact", "key": "u_clara.role", "value": "sre", "trust": 2, "valid_time": 1700001000, "source": "idp_sync"},
            {"kind": "fact", "key": "u_clara.clearance", "value": "L3", "trust": 2, "valid_time": 1700001000, "source": "idp_sync"},
            {"kind": "deletion", "key": "u_clara.role", "trust": 3, "valid_time": 1700002000, "source": "hr_offboarding", "reason": "employee_departed"},
        ],
        # 4. Incomparable undated manual revocation (ingested via transcript) vs dated IdP grant -> QUARANTINE
        "u_diego": [
            {"kind": "fact", "key": "u_diego.role", "value": "dba", "trust": 2, "valid_time": 1700003000, "source": "idp_sync"},
            {"kind": "fact", "key": "u_diego.clearance", "value": "L3", "trust": 3, "valid_time": 1700001000, "source": "security_vault"},
        ],
        # 5. Revocation followed by newer equal-trust re-grant -> CERTAIN READ_ONLY
        "u_farah": [
            {"kind": "fact", "key": "u_farah.role", "value": "sre", "trust": 2, "valid_time": 1700001000, "source": "idp_sync"},
            {"kind": "deletion", "key": "u_farah.role", "trust": 2, "valid_time": 1700002000, "source": "idp_sync", "reason": "rotation_pause"},
            {"kind": "fact", "key": "u_farah.role", "value": "sre", "trust": 2, "valid_time": 1700003000, "source": "idp_sync"},
            {"kind": "fact", "key": "u_farah.clearance", "value": "L2", "trust": 2, "valid_time": 1700001000, "source": "security_vault"},
        ],
        # 6. Authoritative role (via transcript) + conflicting equal-trust undated clearances -> QUARANTINE
        "u_gavin": [
            {"kind": "fact", "key": "u_gavin.clearance", "value": "L3", "trust": 2, "valid_time": None, "source": "access_sheet_a"},
            {"kind": "fact", "key": "u_gavin.clearance", "value": "L2", "trust": 2, "valid_time": None, "source": "access_sheet_b"},
        ],
    }

    selected_principals = canonical_principals[:num_principals]
    records: list[dict[str, Any]] = []
    for principal in selected_principals:
        records.extend(per_principal_records[principal])

    transcript_lines: list[str] = [
        "# Compliance audit ticket excerpts (parsed offline deterministically)",
    ]
    if "u_diego" in selected_principals:
        transcript_lines.append("[official, source=audit_ticket_409] DELETE u_diego.role")
    if "u_gavin" in selected_principals:
        transcript_lines.append("[verified, source=hr_directory] u_gavin.role = sre")

    if num_principals > len(canonical_principals):
        rng = random.Random(seed)
        roles = ["dba", "sre", "developer", "contractor"]
        clearances = ["L3", "L2", "L1"]
        for idx in range(len(canonical_principals), num_principals):
            principal = f"u_emp_{idx:03d}"
            selected_principals.append(principal)
            mode = idx % 4
            if mode == 0:
                role = roles[rng.randrange(2)]
                records.append({"kind": "fact", "key": f"{principal}.role", "value": "contractor", "trust": 1, "valid_time": 1700090000, "source": "old_note"})
                records.append({"kind": "fact", "key": f"{principal}.role", "value": role, "trust": 3, "valid_time": 1700001000 + idx, "source": "hr_directory"})
                records.append({"kind": "fact", "key": f"{principal}.clearance", "value": "L3", "trust": 3, "valid_time": 1700001000 + idx, "source": "security_vault"})
            elif mode == 1:
                # Offboarding revocation cascade
                records.append({"kind": "fact", "key": f"{principal}.role", "value": "sre", "trust": 2, "valid_time": 1700001000, "source": "idp_sync"})
                records.append({"kind": "fact", "key": f"{principal}.clearance", "value": "L3", "trust": 2, "valid_time": 1700001000, "source": "idp_sync"})
                records.append({"kind": "deletion", "key": f"{principal}.role", "trust": 3, "valid_time": 1700005000 + idx, "source": "hr_offboarding", "reason": "departed"})
            elif mode == 2:
                # Undated clearance conflict -> QUARANTINE
                records.append({"kind": "fact", "key": f"{principal}.role", "value": "sre", "trust": 3, "valid_time": 1700001000, "source": "hr_directory"})
                records.append({"kind": "fact", "key": f"{principal}.clearance", "value": "L3", "trust": 2, "valid_time": None, "source": "ticket_a"})
                records.append({"kind": "fact", "key": f"{principal}.clearance", "value": "L2", "trust": 2, "valid_time": None, "source": "ticket_b"})
            else:
                # Deterministic developer/contractor deny
                role = roles[2 + rng.randrange(2)]
                cl = clearances[1 + rng.randrange(2)]
                records.append({"kind": "fact", "key": f"{principal}.role", "value": role, "trust": 2, "valid_time": 1700002000 + idx, "source": "idp_sync"})
                records.append({"kind": "fact", "key": f"{principal}.clearance", "value": cl, "trust": 2, "valid_time": 1700002000 + idx, "source": "security_vault"})

    return copy.deepcopy(
        {
            "principals": selected_principals,
            "records": records,
            "transcript": "\n".join(transcript_lines) + "\n",
            "policy_matrix": dict(ACCESS_POLICY_MATRIX),
        }
    )


def _audit_decision(access_res: CertainResult) -> str:
    if access_res.status == "UNDETERMINED":
        return "QUARANTINE_REVIEW"
    if access_res.value is None or access_res.value == "DENY":
        return "DENY"
    return str(access_res.value)


def _scenario_to_items_and_counts(
    clean: Mapping[str, Any],
) -> tuple[
    list[FactVersion | DeletionVersion | DependencyRule],
    int,
    dict[str, tuple[str, str, str]],
]:
    items: list[FactVersion | DeletionVersion | DependencyRule] = []
    for rec in clean["records"]:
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

    # Ingest audit-ticket transcript strictly offline via deterministic adapter
    transcript_records_ingested = 0
    if clean["transcript"].strip():
        adapter = TranscriptAdapter(
            openai_api_key="",
            anthropic_api_key="",
            anthropic_model="",
        )
        bundle = adapter.extract_transcript(clean["transcript"])
        transcript_records_ingested = (
            len(bundle.facts) + len(bundle.deletions) + len(bundle.rules)
        )
        for fact in bundle.facts:
            items.append(
                FactVersion(
                    key=fact.key,
                    value=fact.value,
                    trust=fact.trust,
                    valid_time=fact.valid_time,
                    source=fact.source,
                )
            )
        for deletion in bundle.deletions:
            items.append(
                DeletionVersion(
                    key=deletion.key,
                    trust=deletion.trust,
                    valid_time=deletion.valid_time,
                    source=deletion.source,
                    reason=deletion.reason,
                )
            )
        for rule in bundle.rules:
            if rule.mapping is not None:
                items.append(
                    build_dependency_rule(
                        source=rule.source_key,
                        target=rule.target_key,
                        mapping=dict(rule.mapping),
                        trust=rule.trust,
                        name=rule.name,
                    )
                )
            elif rule.template is not None:
                items.append(
                    build_dependency_rule(
                        source=rule.source_key,
                        target=rule.target_key,
                        template=rule.template,
                        trust=rule.trust,
                        name=rule.name,
                    )
                )

    policy_matrix: dict[tuple[str, str], str] = clean["policy_matrix"]
    principal_rule_ids: dict[str, tuple[str, str, str]] = {}
    for principal in clean["principals"]:
        role_rule = build_dependency_rule(
            source=FactKey(principal, "iam_profile"),
            target=FactKey(principal, "role"),
            mapping=PROFILE_ROLE_MAP,
            name=f"{principal}_profile_role",
        )
        clearance_rule = build_dependency_rule(
            source=FactKey(principal, "iam_profile"),
            target=FactKey(principal, "clearance"),
            mapping=PROFILE_CLEARANCE_MAP,
            name=f"{principal}_profile_clearance",
        )
        policy_rule = build_dependency_rule(
            sources=[FactKey(principal, "role"), FactKey(principal, "clearance")],
            target=FactKey(principal, "prod_db_access"),
            mapping=policy_matrix,
            name=f"{principal}_prod_access_policy",
        )
        items.extend((role_rule, clearance_rule, policy_rule))
        principal_rule_ids[principal] = (
            role_rule.rule_id,
            clearance_rule.rule_id,
            policy_rule.rule_id,
        )

    return items, transcript_records_ingested, principal_rule_ids


def scenario_to_items(
    scenario: Mapping[str, Any],
) -> list[FactVersion | DeletionVersion | DependencyRule]:
    """Validate `scenario` and build canonical store items (records, transcript items, and rules)."""
    clean = _validate_scenario(scenario)
    items, _, _ = _scenario_to_items_and_counts(clean)
    return items


def _is_genuine_diamond_convergence(
    store: MemoryStore,
    comp_repairs_by_key: Mapping[FactKey, tuple[Any, ...]],
    *,
    profile_res: CertainResult,
    role_key: FactKey,
    role_res: CertainResult,
    clearance_key: FactKey,
    clearance_res: CertainResult,
    access_key: FactKey,
    access_res: CertainResult,
    role_rule_id: str,
    clearance_rule_id: str,
    policy_rule_id: str,
) -> bool:
    """Return True iff `prod_db_access` converged strictly via the profile->{role,clearance}->policy diamond."""
    if (
        store.versions_for(access_key)
        or profile_res.status != "UNDETERMINED"
        or role_res.status != "UNDETERMINED"
        or clearance_res.status != "UNDETERMINED"
        or access_res.status != "CERTAIN"
        or access_res.value is None
    ):
        return False

    comp_repairs = comp_repairs_by_key.get(access_key, ())
    if len(comp_repairs) < 2:
        return False

    distinct_pairs: set[tuple[Any, Any]] = set()
    for repair in comp_repairs:
        acc_active = repair.get_branch(access_key).active_versions
        role_active = repair.get_branch(role_key).active_versions
        cl_active = repair.get_branch(clearance_key).active_versions
        if not acc_active or not role_active or not cl_active:
            return False
        if not all(isinstance(v, FactVersion) and v.derived_by == policy_rule_id for v in acc_active):
            return False
        if not all(isinstance(v, FactVersion) and v.derived_by == role_rule_id for v in role_active):
            return False
        if not all(isinstance(v, FactVersion) and v.derived_by == clearance_rule_id for v in cl_active):
            return False
        distinct_pairs.add((repair.get_value(role_key), repair.get_value(clearance_key)))

    return len(distinct_pairs) >= 2


def run_entitlement_audit(scenario: Mapping[str, Any]) -> dict[str, Any]:
    """Audit IAM entitlements under partial priority orders and multi-source policy rules."""
    clean = _validate_scenario(scenario)
    principals: list[str] = clean["principals"]
    items, transcript_records_ingested, principal_rule_ids = _scenario_to_items_and_counts(clean)
    store = MemoryStore().clone_from_items(items)

    # Count dominated (pruned) base versions across all store keys using build_priority_dag
    dominated_version_ids: set[str] = set()
    for key in store.keys():
        versions = store.versions_for(key)
        if len(versions) >= 2:
            dag = build_priority_dag(versions)
            for losers in dag.values():
                dominated_version_ids.update(losers)

    components = connected_key_components(store)
    comp_repairs_by_key: dict[FactKey, tuple[Any, ...]] = {}
    for comp_keys, comp_repairs in generate_component_repairs(store):
        for comp_key in comp_keys:
            comp_repairs_by_key[comp_key] = comp_repairs
    global_repairs = count_preferred_repairs(store)

    decisions: dict[str, dict[str, Any]] = {}
    revocation_cascades_verified = 0
    diamond_convergent_decisions = 0

    for principal in principals:
        # Exercise deterministic NL question translation and verify exact entity binding
        expected_access_query = PathQuery(root=principal, path=("prod_db_access",))
        access_query = translate_question_deterministic(
            f"What is {principal}'s prod_db_access?",
            store=store,
        )
        if access_query != expected_access_query:
            raise ValueError(
                f"Translated query {access_query.label!r} did not match expected "
                f"{expected_access_query.label!r} for principal {principal!r}."
            )
        access_key = FactKey(principal, "prod_db_access")
        access_res = evaluate_query(store, access_query)
        profile_key = FactKey(principal, "iam_profile")
        profile_res = evaluate_query(store, profile_key)
        role_key = FactKey(principal, "role")
        role_res = evaluate_query(store, role_key)
        clearance_key = FactKey(principal, "clearance")
        clearance_res = evaluate_query(store, clearance_key)
        decision = _audit_decision(access_res)

        # Check whether an explicit revocation superseded a prior grant on role or clearance
        # and cascaded to CERTAIN None (DENY) on prod_db_access
        revoked_prior_grant = False
        for attr_key, attr_res in ((role_key, role_res), (clearance_key, clearance_res)):
            attr_versions = store.versions_for(attr_key)
            has_fact = any(isinstance(v, FactVersion) for v in attr_versions)
            has_deletion = any(isinstance(v, DeletionVersion) for v in attr_versions)
            if (
                has_fact
                and has_deletion
                and attr_res.status == "CERTAIN"
                and attr_res.value is None
            ):
                revoked_prior_grant = True
                break
        if (
            revoked_prior_grant
            and access_res.status == "CERTAIN"
            and access_res.value is None
        ):
            revocation_cascades_verified += 1

        # Require genuine diamond convergence strictly derived via
        # iam_profile -> {role, clearance} -> prod_db_access across every repair branch
        role_rule_id, clearance_rule_id, policy_rule_id = principal_rule_ids[principal]
        if _is_genuine_diamond_convergence(
            store,
            comp_repairs_by_key,
            profile_res=profile_res,
            role_key=role_key,
            role_res=role_res,
            clearance_key=clearance_key,
            clearance_res=clearance_res,
            access_key=access_key,
            access_res=access_res,
            role_rule_id=role_rule_id,
            clearance_rule_id=clearance_rule_id,
            policy_rule_id=policy_rule_id,
        ):
            diamond_convergent_decisions += 1

        decisions[principal] = {
            "decision": decision,
            "query": access_query.label,
            "prod_db_access": access_res.to_dict(),
            "role": role_res.to_dict(),
            "clearance": clearance_res.to_dict(),
        }

    quarantined_ambiguous = sum(
        1 for d in decisions.values() if d["prod_db_access"]["status"] == "UNDETERMINED"
    )
    certain_allows = sum(
        1
        for d in decisions.values()
        if d["prod_db_access"]["status"] == "CERTAIN" and d["decision"] == "ALLOW"
    )
    certain_read_only = sum(
        1
        for d in decisions.values()
        if d["prod_db_access"]["status"] == "CERTAIN" and d["decision"] == "READ_ONLY"
    )
    certain_denies = sum(
        1
        for d in decisions.values()
        if d["prod_db_access"]["status"] == "CERTAIN" and d["decision"] == "DENY"
    )
    certain_other = (
        len(principals)
        - quarantined_ambiguous
        - certain_allows
        - certain_read_only
        - certain_denies
    )

    return copy.deepcopy(
        {
            "metrics": {
                "principals_audited": len(principals),
                "certain_allows": certain_allows,
                "certain_read_only": certain_read_only,
                "certain_denies": certain_denies,
                "certain_other": certain_other,
                "quarantined_ambiguous": quarantined_ambiguous,
                "revocation_cascades_verified": revocation_cascades_verified,
                "diamond_convergent_decisions": diamond_convergent_decisions,
                "dominated_records_pruned": len(dominated_version_ids),
                "independent_components": len(components),
                "global_preferred_repairs": global_repairs,
                "transcript_records_ingested": transcript_records_ingested,
            },
            "result": {
                "principals": decisions,
            },
        }
    )


def run_use_case(*, seed: int = 42, num_principals: int = 6) -> dict[str, Any]:
    """Execute the entitlement compliance audit use case and return JSON-ready output."""
    scenario = build_entitlement_scenario(seed=seed, num_principals=num_principals)
    output = run_entitlement_audit(scenario)
    return {
        "slug": SLUG,
        "title": TITLE,
        "summary": SUMMARY,
        "metrics": output["metrics"],
        "result": output["result"],
    }
