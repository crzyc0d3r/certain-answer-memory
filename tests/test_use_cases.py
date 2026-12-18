"""Comprehensive, mutation-resistant unit tests for practical use cases and benchmarks."""

from __future__ import annotations

import contextlib
import copy
import io
import json
import math
import os
import random
import subprocess
import sys
import tracemalloc
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import benchmarks.bench_use_cases as bench_mod
from benchmarks.bench_use_cases import NaiveLWWStore, main as bench_main, run_benchmarks
from certain_answer_memory import CertainResult, PathQuery, repairs as repairs_mod
from use_cases import (
    USE_CASE_MODULES,
    build_deployment_scenario,
    build_entitlement_scenario,
    build_incident_scenario,
    deployment_reconciliation,
    entitlement_audit,
    evaluate_incident_routing,
    incident_escalation,
    reconcile_deployments,
    run_all_use_cases,
    run_entitlement_audit,
)
from use_cases.__main__ import main as use_cases_cli_main

REPO_ROOT = Path(__file__).resolve().parent.parent

INVALID_ENTITY_IDS = (
    "the admin",
    "ops of eu",
    "alice's bot",
    "team->alice",
    "svc-{prod}",
    "svc-{0}",
    "svc->east",
    "bad.svc",
    "has space",
    'bad"quote',
)


class TestIncidentEscalationUseCase(unittest.TestCase):
    """Exact domain invariants, witness isolation, overrides, and edge cases for incident_escalation."""

    def test_end_to_end_decisions_witnesses_and_override_transitions(self) -> None:
        out = incident_escalation.run_use_case(seed=42, num_services=6, shuffle_trials=6)
        self.assertEqual(out["slug"], "incident_escalation")
        self.assertTrue(out["title"])
        self.assertTrue(out["summary"])

        metrics = out["metrics"]
        self.assertEqual(metrics["services_evaluated"], 6)
        self.assertEqual(metrics["safe_auto_pages"], 3)
        self.assertEqual(metrics["abstained_escalations"], 3)
        self.assertEqual(metrics["backup_fallbacks"], 0)
        self.assertEqual(
            metrics["safe_auto_pages"]
            + metrics["abstained_escalations"]
            + metrics["backup_fallbacks"],
            metrics["services_evaluated"],
        )
        self.assertEqual(metrics["convergent_sla_decisions"], 1)
        self.assertEqual(metrics["resolved_after_override"], 2)
        self.assertEqual(metrics["witness_count"], 6)
        self.assertIs(metrics["order_invariance_verified"], True)
        self.assertEqual(metrics["pre_override_preferred_repairs"], 8)
        self.assertEqual(metrics["post_override_preferred_repairs"], 2)

        pre = out["result"]["pre_override"]
        post = out["result"]["post_override"]

        # 1. payments-api: divergent ownership (dated vs undated at trust=2) yet convergent PCI SLA
        pay_pre = pre["payments-api"]
        self.assertEqual(pay_pre["action"], "HOLD_AND_ESCALATE_IC")
        self.assertEqual(pay_pre["pager"]["status"], "UNDETERMINED")
        self.assertIsNone(pay_pre["pager"]["value"])
        self.assertEqual(
            {w["candidate_value"] for w in pay_pre["pager"]["witnesses"]},
            {"+1-555-0101", "+1-555-0102"},
        )
        for wit in pay_pre["pager"]["witnesses"]:
            self.assertEqual(wit["divergence_key"], "payments-api.owner_team")
        self.assertEqual(pay_pre["compliance_sla"]["status"], "CERTAIN")
        self.assertEqual(pay_pre["compliance_sla"]["value"], "PCI-SEV1-15M")

        # Post-override resolves payments-api to checkout-sre -> priya -> +1-555-0101
        pay_post = post["payments-api"]
        self.assertEqual(pay_post["action"], "AUTO_PAGE")
        self.assertEqual(pay_post["pager"]["status"], "CERTAIN")
        self.assertEqual(pay_post["pager"]["value"], "+1-555-0101")
        self.assertEqual(pay_post["pager"]["witnesses"], [])

        # 2. auth-gateway: trust=0 newer rumor pruned; newer trust=2 CMDB wins
        self.assertEqual(pre["auth-gateway"]["action"], "AUTO_PAGE")
        self.assertEqual(pre["auth-gateway"]["pager"]["status"], "CERTAIN")
        self.assertEqual(pre["auth-gateway"]["pager"]["value"], "+1-555-0202")

        # 3. billing-worker: undated cleanup deletion vs dated pager -> minimal witness strips prefix
        bill_pre = pre["billing-worker"]
        self.assertEqual(bill_pre["action"], "HOLD_AND_ESCALATE_IC")
        self.assertEqual(bill_pre["pager"]["status"], "UNDETERMINED")
        self.assertEqual(
            {w["candidate_value"] for w in bill_pre["pager"]["witnesses"]},
            {None, "+1-555-0301"},
        )
        witness_kinds = {w["facts"][0]["kind"] for w in bill_pre["pager"]["witnesses"]}
        self.assertEqual(witness_kinds, {"FACT", "DELETION"})
        for wit in bill_pre["pager"]["witnesses"]:
            self.assertEqual(wit["divergence_key"], "tomas.pager_channel")
            witness_keys = {f["key"] for f in wit["facts"]}
            self.assertNotIn("billing-worker.owner_team", witness_keys)
            self.assertNotIn("finops-sre.primary_oncall", witness_keys)

        # Post-override authoritative HR deletion resolves to CERTAIN None -> fallback rotation
        bill_post = post["billing-worker"]
        self.assertEqual(bill_post["action"], "FALLBACK_BACKUP_ROTATION")
        self.assertEqual(bill_post["pager"]["status"], "CERTAIN")
        self.assertIsNone(bill_post["pager"]["value"])

        # 4. search-indexer: fact -> deletion -> newer re-grant
        self.assertEqual(pre["search-indexer"]["action"], "AUTO_PAGE")
        self.assertEqual(pre["search-indexer"]["pager"]["value"], "+1-555-0402")

        # 5. webhook-dispatcher: remains UNDETERMINED post-override (no override targeted it)
        self.assertEqual(pre["webhook-dispatcher"]["pager"]["status"], "UNDETERMINED")
        self.assertEqual(pre["webhook-dispatcher"]["compliance_sla"]["status"], "UNDETERMINED")
        self.assertEqual(post["webhook-dispatcher"]["pager"]["status"], "UNDETERMINED")
        self.assertEqual(post["webhook-dispatcher"]["action"], "HOLD_AND_ESCALATE_IC")

        # 6. telemetry-ingest: authoritative trust=3 dominates lower-trust note
        self.assertEqual(pre["telemetry-ingest"]["action"], "AUTO_PAGE")
        self.assertEqual(pre["telemetry-ingest"]["pager"]["value"], "+1-555-0601")

    def test_order_invariance_and_scaling(self) -> None:
        scenario = build_incident_scenario(seed=7, num_services=9)
        canonical = evaluate_incident_routing(scenario, seed=7, shuffle_trials=4)
        self.assertEqual(canonical["metrics"]["services_evaluated"], 9)
        self.assertIs(canonical["metrics"]["order_invariance_verified"], True)

        reversed_scenario = copy.deepcopy(scenario)
        reversed_scenario["records"].reverse()
        reversed_scenario["rules"].reverse()
        reversed_out = evaluate_incident_routing(reversed_scenario, seed=7, shuffle_trials=4)
        self.assertEqual(reversed_out, canonical)

    def test_order_invariance_flag_detects_non_invariant_evaluation(self) -> None:
        scenario = build_incident_scenario(seed=42, num_services=2)
        orig_eval = incident_escalation._evaluate_store_routing
        calls = 0

        def flaky_eval(store: Any, services: Any) -> dict[str, dict[str, Any]]:
            nonlocal calls
            calls += 1
            res = orig_eval(store, services)
            if calls == 2:
                res[services[0]]["action"] = "MUTATED_ON_REVERSED"
            return res

        with mock.patch.object(incident_escalation, "_evaluate_store_routing", side_effect=flaky_eval):
            out = evaluate_incident_routing(scenario, seed=42, shuffle_trials=3)
        self.assertIs(out["metrics"]["order_invariance_verified"], False)

    def test_backup_fallback_metric_accounts_for_pre_override_deletions(self) -> None:
        scenario = {
            "services": ["ok-svc", "conflict-svc", "retired-svc"],
            "records": [
                {"kind": "fact", "key": "ok-svc.owner_team", "value": "team-a", "trust": 3, "valid_time": 100, "source": "cat"},
                {"kind": "fact", "key": "team-a.primary_oncall", "value": "alice", "trust": 3, "valid_time": 100, "source": "pd"},
                {"kind": "fact", "key": "alice.pager_channel", "value": "+1-555-1001", "trust": 3, "valid_time": 100, "source": "pd"},
                {"kind": "fact", "key": "conflict-svc.owner_team", "value": "team-a", "trust": 2, "valid_time": None, "source": "s1"},
                {"kind": "fact", "key": "conflict-svc.owner_team", "value": "team-b", "trust": 2, "valid_time": None, "source": "s2"},
                {"kind": "fact", "key": "team-b.primary_oncall", "value": "bob", "trust": 3, "valid_time": 100, "source": "pd"},
                {"kind": "fact", "key": "bob.pager_channel", "value": "+1-555-1002", "trust": 3, "valid_time": 100, "source": "pd"},
                {"kind": "fact", "key": "retired-svc.owner_team", "value": "team-c", "trust": 3, "valid_time": 100, "source": "cat"},
                {"kind": "fact", "key": "team-c.primary_oncall", "value": "cara", "trust": 3, "valid_time": 100, "source": "pd"},
                {"kind": "fact", "key": "cara.pager_channel", "value": "+1-555-1003", "trust": 2, "valid_time": 100, "source": "pd"},
                {"kind": "deletion", "key": "cara.pager_channel", "trust": 3, "valid_time": 200, "source": "hr", "reason": "retired"},
            ],
            "rules": [],
            "overrides": [],
        }
        out = evaluate_incident_routing(scenario, seed=42, shuffle_trials=3)
        m = out["metrics"]
        self.assertEqual(m["services_evaluated"], 3)
        self.assertEqual(m["safe_auto_pages"], 1)
        self.assertEqual(m["abstained_escalations"], 1)
        self.assertEqual(m["backup_fallbacks"], 1)
        self.assertEqual(
            m["safe_auto_pages"] + m["abstained_escalations"] + m["backup_fallbacks"],
            m["services_evaluated"],
        )
        self.assertEqual(out["result"]["pre_override"]["retired-svc"]["action"], "FALLBACK_BACKUP_ROTATION")

    def test_validation_strict_identifiers_source_and_defensive_copying(self) -> None:
        with self.assertRaises(ValueError):
            build_incident_scenario(num_services=0)
        with self.assertRaises(ValueError):
            build_incident_scenario(seed=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            evaluate_incident_routing({"services": [], "records": []}, shuffle_trials=1)
        with self.assertRaises(ValueError):
            evaluate_incident_routing(
                {
                    "services": ["a", "a"],
                    "records": [{"kind": "fact", "key": "a.owner_team", "value": "t1", "trust": 1}],
                }
            )
        with self.assertRaises(ValueError):
            evaluate_incident_routing(
                {
                    "services": ["a"],
                    "records": [{"kind": "bogus", "key": "a.owner_team", "value": "t1", "trust": 1}],
                }
            )
        with self.assertRaises(ValueError):
            evaluate_incident_routing(
                {
                    "services": ["a"],
                    "records": [
                        {"kind": "fact", "key": "a.owner_team", "value": "t1", "trust": 1, "valid_time": float("nan")}
                    ],
                }
            )
        with self.assertRaises(ValueError):
            evaluate_incident_routing(build_incident_scenario(num_services=2), shuffle_trials=0)

        for bad_id in INVALID_ENTITY_IDS:
            with self.subTest(bad_service_id=bad_id):
                with self.assertRaises(ValueError):
                    evaluate_incident_routing(
                        {
                            "services": [bad_id],
                            "records": [{"kind": "fact", "key": "a.owner_team", "value": "t1", "trust": 1}],
                        }
                    )

        for bad_source in (None, 123, ["slack"]):
            with self.subTest(bad_source=bad_source):
                with self.assertRaises(ValueError):
                    evaluate_incident_routing(
                        {
                            "services": ["a"],
                            "records": [
                                {
                                    "kind": "fact",
                                    "key": "a.owner_team",
                                    "value": "t1",
                                    "trust": 1,
                                    "source": bad_source,
                                }
                            ],
                        }
                    )

        # Defensive copy: mutating scenario after building or mutating output must not leak
        scenario = build_incident_scenario(seed=42, num_services=3)
        snapshot = copy.deepcopy(scenario)
        out1 = evaluate_incident_routing(scenario, seed=42, shuffle_trials=2)
        self.assertEqual(scenario, snapshot)
        out1["result"]["pre_override"]["payments-api"]["action"] = "CORRUPTED"
        out2 = evaluate_incident_routing(scenario, seed=42, shuffle_trials=2)
        self.assertEqual(out2["result"]["pre_override"]["payments-api"]["action"], "HOLD_AND_ESCALATE_IC")


class TestEntitlementAuditUseCase(unittest.TestCase):
    """Exact multi-source policy rules, two-axis diamond correlation, revocations, and DAG pruning."""

    def test_end_to_end_decisions_two_axis_diamond_and_revocations(self) -> None:
        out = entitlement_audit.run_use_case(seed=42, num_principals=6)
        self.assertEqual(out["slug"], "entitlement_audit")

        metrics = out["metrics"]
        self.assertEqual(metrics["principals_audited"], 6)
        self.assertEqual(metrics["certain_allows"], 1)
        self.assertEqual(metrics["certain_read_only"], 2)
        self.assertEqual(metrics["certain_denies"], 1)
        self.assertEqual(metrics["certain_other"], 0)
        self.assertEqual(metrics["quarantined_ambiguous"], 2)
        self.assertEqual(
            metrics["certain_allows"]
            + metrics["certain_read_only"]
            + metrics["certain_denies"]
            + metrics["certain_other"]
            + metrics["quarantined_ambiguous"],
            metrics["principals_audited"],
        )
        self.assertEqual(metrics["revocation_cascades_verified"], 1)
        self.assertEqual(metrics["diamond_convergent_decisions"], 1)
        self.assertEqual(metrics["dominated_records_pruned"], 4)
        self.assertEqual(metrics["independent_components"], 6)
        self.assertEqual(metrics["global_preferred_repairs"], 8)
        self.assertEqual(metrics["transcript_records_ingested"], 2)

        principals = out["result"]["principals"]

        # u_ava: authoritative ALLOW
        self.assertEqual(principals["u_ava"]["decision"], "ALLOW")
        self.assertEqual(principals["u_ava"]["prod_db_access"]["status"], "CERTAIN")
        self.assertEqual(principals["u_ava"]["prod_db_access"]["value"], "ALLOW")

        # u_ben: genuine two-axis diamond branch correlation!
        # Both role (dba vs developer) AND clearance (L2 vs L3) are UNDETERMINED,
        # yet correlated branch pairs (dba, L2) and (developer, L3) converge to READ_ONLY,
        # whereas uncorrelated cross-pairs (dba, L3)->ALLOW and (developer, L2)->DENY diverge.
        ben = principals["u_ben"]
        self.assertEqual(ben["role"]["status"], "UNDETERMINED")
        role_marginals = {w["candidate_value"] for w in ben["role"]["witnesses"]}
        self.assertEqual(role_marginals, {"dba", "developer"})
        for wit in ben["role"]["witnesses"]:
            self.assertEqual(wit["divergence_key"], "u_ben.iam_profile")

        self.assertEqual(ben["clearance"]["status"], "UNDETERMINED")
        clearance_marginals = {w["candidate_value"] for w in ben["clearance"]["witnesses"]}
        self.assertEqual(clearance_marginals, {"L2", "L3"})
        for wit in ben["clearance"]["witnesses"]:
            self.assertEqual(wit["divergence_key"], "u_ben.iam_profile")

        # Verify uncorrelated Cartesian product would indeed diverge (proving correlation matters)
        cartesian_outcomes = {
            entitlement_audit.ACCESS_POLICY_MATRIX[(r, c)]
            for r in role_marginals
            for c in clearance_marginals
        }
        self.assertEqual(cartesian_outcomes, {"ALLOW", "READ_ONLY", "DENY"})

        self.assertEqual(ben["prod_db_access"]["status"], "CERTAIN")
        self.assertEqual(ben["prod_db_access"]["value"], "READ_ONLY")
        self.assertEqual(ben["decision"], "READ_ONLY")

        # u_clara: authoritative HR offboarding revocation cascades to CERTAIN None -> DENY
        clara = principals["u_clara"]
        self.assertEqual(clara["role"]["status"], "CERTAIN")
        self.assertIsNone(clara["role"]["value"])
        self.assertEqual(clara["prod_db_access"]["status"], "CERTAIN")
        self.assertIsNone(clara["prod_db_access"]["value"])
        self.assertEqual(clara["decision"], "DENY")

        # u_diego: undated transcript revocation vs dated IdP grant -> QUARANTINE_REVIEW
        diego = principals["u_diego"]
        self.assertEqual(diego["decision"], "QUARANTINE_REVIEW")
        self.assertEqual(diego["prod_db_access"]["status"], "UNDETERMINED")
        self.assertEqual(
            {w["candidate_value"] for w in diego["prod_db_access"]["witnesses"]},
            {"ALLOW", None},
        )

        # u_farah: grant -> revocation -> later equal-trust re-grant -> READ_ONLY
        self.assertEqual(principals["u_farah"]["decision"], "READ_ONLY")
        self.assertEqual(principals["u_farah"]["prod_db_access"]["value"], "READ_ONLY")

        # u_gavin: transcript authoritative role + conflicting clearances -> QUARANTINE_REVIEW
        gavin = principals["u_gavin"]
        self.assertEqual(gavin["decision"], "QUARANTINE_REVIEW")
        self.assertEqual(gavin["role"]["value"], "sre")
        self.assertEqual(
            {w["candidate_value"] for w in gavin["prod_db_access"]["witnesses"]},
            {"ALLOW", "READ_ONLY"},
        )
        for wit in gavin["prod_db_access"]["witnesses"]:
            self.assertEqual(wit["divergence_key"], "u_gavin.clearance")
            witness_keys = {f["key"] for f in wit["facts"]}
            self.assertNotIn("u_gavin.role", witness_keys)

    def test_transcript_rules_and_custom_direct_access_metrics_accounting(self) -> None:
        scenario = {
            "principals": ["u_custom", "u_rule"],
            "records": [
                {"kind": "fact", "key": "u_custom.prod_db_access", "value": "BREAK_GLASS", "trust": 3, "source": "sec_ops"},
                {"kind": "fact", "key": "u_rule.badge", "value": "gold", "trust": 3, "source": "idp"},
                {"kind": "fact", "key": "u_rule.clearance", "value": "L3", "trust": 3, "source": "sec"},
            ],
            "transcript": "RULE u_rule.badge -> u_rule.role: gold => dba\n",
        }
        out = run_entitlement_audit(scenario)
        m = out["metrics"]
        self.assertEqual(m["transcript_records_ingested"], 1)
        self.assertEqual(m["certain_allows"], 1)
        self.assertEqual(m["certain_other"], 1)
        self.assertEqual(
            m["certain_allows"] + m["certain_read_only"] + m["certain_denies"] + m["certain_other"] + m["quarantined_ambiguous"],
            m["principals_audited"],
        )
        self.assertEqual(out["result"]["principals"]["u_custom"]["decision"], "BREAK_GLASS")
        self.assertEqual(out["result"]["principals"]["u_rule"]["decision"], "ALLOW")

    def test_direct_prod_db_access_pin_does_not_count_as_diamond_convergence(self) -> None:
        # Both an unprofiled direct pin with unrelated role/clearance conflicts AND a direct pin
        # overriding a conflicting iam_profile must NOT be counted as diamond_convergent_decisions.
        scenario = {
            "principals": ["u_pinned_no_profile", "u_pinned_with_profile"],
            "records": [
                {"kind": "fact", "key": "u_pinned_no_profile.role", "value": "dba", "trust": 2, "valid_time": None, "source": "a"},
                {"kind": "fact", "key": "u_pinned_no_profile.role", "value": "developer", "trust": 2, "valid_time": None, "source": "b"},
                {"kind": "fact", "key": "u_pinned_no_profile.clearance", "value": "L2", "trust": 2, "valid_time": None, "source": "a"},
                {"kind": "fact", "key": "u_pinned_no_profile.clearance", "value": "L3", "trust": 2, "valid_time": None, "source": "b"},
                {"kind": "fact", "key": "u_pinned_no_profile.prod_db_access", "value": "ALLOW", "trust": 3, "valid_time": 100, "source": "sec_pin"},
                {"kind": "fact", "key": "u_pinned_with_profile.iam_profile", "value": "oncall_dba_l2", "trust": 2, "valid_time": None, "source": "a"},
                {"kind": "fact", "key": "u_pinned_with_profile.iam_profile", "value": "senior_dev_l3", "trust": 2, "valid_time": None, "source": "b"},
                {"kind": "fact", "key": "u_pinned_with_profile.prod_db_access", "value": "ALLOW", "trust": 3, "valid_time": 100, "source": "sec_pin"},
            ],
        }
        out = run_entitlement_audit(scenario)
        for pid in ("u_pinned_no_profile", "u_pinned_with_profile"):
            entry = out["result"]["principals"][pid]
            self.assertEqual(entry["role"]["status"], "UNDETERMINED")
            self.assertEqual(entry["clearance"]["status"], "UNDETERMINED")
            self.assertEqual(entry["prod_db_access"]["status"], "CERTAIN")
            self.assertEqual(entry["prod_db_access"]["value"], "ALLOW")
            self.assertEqual(entry["decision"], "ALLOW")
        self.assertEqual(out["metrics"]["diamond_convergent_decisions"], 0)

    def test_transcript_rule_overriding_prod_db_access_does_not_count_as_diamond_convergence(self) -> None:
        # Case A: Higher-trust transcript rule overrides all branches of prod_db_access
        # despite conflicting iam_profile -> {role, clearance} whose policy outputs disagree (ALLOW vs DENY).
        scen_full_override = {
            "principals": ["u_fake"],
            "records": [
                {"kind": "fact", "key": "u_fake.iam_profile", "value": "oncall_dba_l3", "trust": 2, "valid_time": None, "source": "idp_a"},
                {"kind": "fact", "key": "u_fake.iam_profile", "value": "contractor_temp_l1", "trust": 2, "valid_time": None, "source": "idp_b"},
                {"kind": "fact", "key": "u_fake.badge", "value": "vip", "trust": 3, "valid_time": 100, "source": "sec_ops"},
            ],
            "transcript": "RULE u_fake.badge -> u_fake.prod_db_access: vip => ALLOW\n",
        }
        out_full = run_entitlement_audit(scen_full_override)
        fake_full = out_full["result"]["principals"]["u_fake"]
        self.assertEqual(fake_full["role"]["status"], "UNDETERMINED")
        self.assertEqual(fake_full["clearance"]["status"], "UNDETERMINED")
        self.assertEqual(fake_full["prod_db_access"]["status"], "CERTAIN")
        self.assertEqual(fake_full["prod_db_access"]["value"], "ALLOW")
        self.assertEqual(out_full["metrics"]["diamond_convergent_decisions"], 0)

        # Case B: Single-branch higher-trust transcript rule overrides only the disagreeing branch
        scen_partial_override = {
            "principals": ["u_partial"],
            "records": [
                {"kind": "fact", "key": "u_partial.iam_profile", "value": "oncall_dba_l3", "trust": 2, "valid_time": None, "source": "idp_a"},
                {"kind": "fact", "key": "u_partial.iam_profile", "value": "contractor_temp_l1", "trust": 2, "valid_time": None, "source": "idp_b"},
                {"kind": "fact", "key": "u_partial.override_tag", "value": "force_allow", "trust": 3, "valid_time": 100, "source": "sec_ops"},
            ],
            "transcript": "[verified] RULE u_partial.iam_profile -> u_partial.prod_db_access: contractor_temp_l1 => ALLOW\n",
        }
        # Note: even when a transcript rule forces only one branch to ALLOW at equal or higher trust,
        # the provenance check MUST exclude non-policy derivations from diamond_convergent_decisions.
        out_partial = run_entitlement_audit(scen_partial_override)
        self.assertEqual(out_partial["metrics"]["diamond_convergent_decisions"], 0)

    def test_revocation_cascades_counts_clearance_revocation_and_ignores_deletion_only(self) -> None:
        # (a) Clearance revocation superseding a prior clearance grant cascades to DENY and increments by 1
        scen_cl_rev = {
            "principals": ["u_cl_rev"],
            "records": [
                {"kind": "fact", "key": "u_cl_rev.role", "value": "dba", "trust": 2, "valid_time": 100, "source": "idp"},
                {"kind": "fact", "key": "u_cl_rev.clearance", "value": "L3", "trust": 2, "valid_time": 100, "source": "vault"},
                {"kind": "deletion", "key": "u_cl_rev.clearance", "trust": 3, "valid_time": 200, "source": "sec_revoke", "reason": "clearance_revoked"},
            ],
        }
        out_cl = run_entitlement_audit(scen_cl_rev)
        cl_entry = out_cl["result"]["principals"]["u_cl_rev"]
        self.assertEqual(cl_entry["clearance"]["status"], "CERTAIN")
        self.assertIsNone(cl_entry["clearance"]["value"])
        self.assertEqual(cl_entry["prod_db_access"]["status"], "CERTAIN")
        self.assertIsNone(cl_entry["prod_db_access"]["value"])
        self.assertEqual(cl_entry["decision"], "DENY")
        self.assertEqual(out_cl["metrics"]["revocation_cascades_verified"], 1)

        # (b) Deletion-only principals with no prior grant fact do NOT increment revocation_cascades_verified
        scen_del_only = {
            "principals": ["u_del_only_role", "u_del_only_cl"],
            "records": [
                {"kind": "deletion", "key": "u_del_only_role.role", "trust": 3, "valid_time": 200, "source": "hr", "reason": "cleanup"},
                {"kind": "fact", "key": "u_del_only_role.clearance", "value": "L3", "trust": 2, "valid_time": 100, "source": "vault"},
                {"kind": "fact", "key": "u_del_only_cl.role", "value": "dba", "trust": 2, "valid_time": 100, "source": "idp"},
                {"kind": "deletion", "key": "u_del_only_cl.clearance", "trust": 3, "valid_time": 200, "source": "sec", "reason": "cleanup"},
            ],
        }
        out_del_only = run_entitlement_audit(scen_del_only)
        self.assertEqual(out_del_only["result"]["principals"]["u_del_only_role"]["decision"], "DENY")
        self.assertEqual(out_del_only["result"]["principals"]["u_del_only_cl"]["decision"], "DENY")
        self.assertEqual(out_del_only["metrics"]["revocation_cascades_verified"], 0)

        # (c) Revoking both role and clearance on one principal counts once
        scen_both = {
            "principals": ["u_both_rev"],
            "records": [
                {"kind": "fact", "key": "u_both_rev.role", "value": "dba", "trust": 2, "valid_time": 100, "source": "idp"},
                {"kind": "deletion", "key": "u_both_rev.role", "trust": 3, "valid_time": 200, "source": "hr", "reason": "offboarded"},
                {"kind": "fact", "key": "u_both_rev.clearance", "value": "L3", "trust": 2, "valid_time": 100, "source": "vault"},
                {"kind": "deletion", "key": "u_both_rev.clearance", "trust": 3, "valid_time": 200, "source": "sec", "reason": "offboarded"},
            ],
        }
        out_both = run_entitlement_audit(scen_both)
        self.assertEqual(out_both["metrics"]["revocation_cascades_verified"], 1)

    def test_component_factorization_scaling_and_order_independence(self) -> None:
        scenario = build_entitlement_scenario(seed=11, num_principals=14)
        res_a = run_entitlement_audit(scenario)
        self.assertEqual(res_a["metrics"]["principals_audited"], 14)
        self.assertEqual(res_a["metrics"]["independent_components"], 14)
        self.assertGreaterEqual(res_a["metrics"]["global_preferred_repairs"], 16)

        shuffled = copy.deepcopy(scenario)
        random.Random(11).shuffle(shuffled["records"])
        res_b = run_entitlement_audit(shuffled)
        self.assertEqual(res_b, res_a)

    def test_validation_strict_identifiers_no_escalation_and_defensive_copying(self) -> None:
        with self.assertRaises(ValueError):
            build_entitlement_scenario(num_principals=0)
        with self.assertRaises(ValueError):
            run_entitlement_audit({"principals": [], "records": []})
        with self.assertRaises(ValueError):
            run_entitlement_audit(
                {
                    "principals": ["u1"],
                    "records": [{"kind": "fact", "key": "u1.role", "value": "dba", "trust": 2}],
                    "policy_matrix": {("dba", "L3"): "INVALID_ACTION"},
                }
            )
        with self.assertRaises(ValueError):
            run_entitlement_audit(
                {
                    "principals": ["u1"],
                    "records": [{"kind": "fact", "key": "u1.role", "value": "dba", "trust": 2}],
                    "policy_matrix": {("dba", "L3"): "ALLOW", (" dba ", "L3 "): "DENY"},
                }
            )
        with self.assertRaises(ValueError):
            run_entitlement_audit(
                {
                    "principals": ["u1"],
                    "records": [{"kind": "fact", "key": "u1.role", "value": "dba", "trust": 2}],
                    "transcript": 123,  # type: ignore[dict-item]
                }
            )

        # Reject every malformed principal ID (prevents cross-principal misbinding)
        for bad_id in INVALID_ENTITY_IDS:
            with self.subTest(bad_principal_id=bad_id):
                with self.assertRaises(ValueError):
                    run_entitlement_audit(
                        {
                            "principals": ["admin", bad_id],
                            "records": [
                                {"kind": "fact", "key": "admin.role", "value": "dba", "trust": 3},
                                {"kind": "fact", "key": "admin.clearance", "value": "L3", "trust": 3},
                            ],
                        }
                    )

        # Reject non-string / explicit None record.source
        for bad_source in (None, 42):
            with self.subTest(bad_source=bad_source):
                with self.assertRaises(ValueError):
                    run_entitlement_audit(
                        {
                            "principals": ["u1"],
                            "records": [
                                {"kind": "fact", "key": "u1.role", "value": "dba", "trust": 2, "source": bad_source}
                            ],
                        }
                    )

        # Guard against any translator mismatch binding wrong entity
        with mock.patch.object(
            entitlement_audit,
            "translate_question_deterministic",
            return_value=PathQuery(root="wrong_principal", path=("prod_db_access",)),
        ):
            with self.assertRaises(ValueError):
                run_entitlement_audit(
                    {
                        "principals": ["u_legit"],
                        "records": [{"kind": "fact", "key": "u_legit.role", "value": "dba", "trust": 3}],
                    }
                )

        scenario = build_entitlement_scenario(seed=42, num_principals=3)
        original = copy.deepcopy(scenario)
        out = run_entitlement_audit(scenario)
        self.assertEqual(scenario, original)
        out["result"]["principals"]["u_ava"]["decision"] = "TAMPERED"
        out2 = run_entitlement_audit(scenario)
        self.assertEqual(out2["result"]["principals"]["u_ava"]["decision"], "ALLOW")


class TestDeploymentReconciliationUseCase(unittest.TestCase):
    """Exact hotfix conflict resolution, TLS gating, diamond invariants, reverse cyclic failover, and pins."""

    def test_end_to_end_reconciliation_cycles_diamonds_and_pins(self) -> None:
        with mock.patch.object(
            repairs_mod,
            "_extend_with_cyclic_scc",
            wraps=repairs_mod._extend_with_cyclic_scc,
        ) as scc_spy:
            out = deployment_reconciliation.run_use_case(seed=42, num_apps=6, replay_permutations=8)
            self.assertGreater(scc_spy.call_count, 0)

        self.assertEqual(out["slug"], "deployment_reconciliation")

        metrics = out["metrics"]
        self.assertEqual(metrics["apps_reconciled"], 6)
        self.assertEqual(metrics["ready_to_deploy"], 3)
        self.assertEqual(metrics["blocked_by_conflict"], 3)
        self.assertEqual(metrics["diamond_invariants_certain"], 6)
        self.assertEqual(metrics["hotfix_conflicts_detected"], 1)
        self.assertEqual(metrics["convergent_tls_under_region_conflict"], 1)
        self.assertEqual(metrics["pinned_endpoints_overriding_conflict"], 1)
        self.assertEqual(metrics["reverse_failover_derivations"], 1)
        self.assertEqual(metrics["replay_permutations_tested"], 9)
        self.assertEqual(metrics["order_invariance_rate"], 1.0)
        self.assertEqual(metrics["global_preferred_repairs"], 8)

        apps = out["result"]["apps"]

        # 1. checkout-svc: dated CI manifest vs undated hotfix -> BLOCK_ROLLOUT, diamond True
        chk = apps["checkout-svc"]
        self.assertEqual(chk["gate"], "BLOCK_ROLLOUT")
        self.assertIs(chk["hotfix_incomparable_conflict"], True)
        self.assertEqual(chk["release_slot"]["status"], "UNDETERMINED")
        self.assertEqual({w["candidate_value"] for w in chk["release_slot"]["witnesses"]}, {"blue", "green"})
        self.assertEqual(chk["schema_compatible"]["status"], "CERTAIN")
        self.assertIs(chk["schema_compatible"]["value"], True)
        self.assertEqual(chk["failover_region"]["status"], "CERTAIN")
        self.assertEqual(chk["failover_region"]["value"], "us-west-2")
        self.assertEqual(chk["tls_profile"]["value"], "TLS1.3-FIPS")

        # 2. orders-svc: stale probe pruned + newer manifest wins -> READY_TO_DEPLOY
        ords = apps["orders-svc"]
        self.assertEqual(ords["gate"], "READY_TO_DEPLOY")
        self.assertEqual(ords["release_slot"]["value"], "green")
        self.assertEqual(ords["failover_region"]["value"], "eu-west-1")
        self.assertEqual(ords["tls_profile"]["value"], "TLS1.3-EU")

        # 3. ledger-svc: multi-branch cyclic failover SCC converges; TLS converges across both branches!
        led = apps["ledger-svc"]
        self.assertEqual(led["gate"], "BLOCK_ROLLOUT")
        self.assertEqual(led["active_region"]["status"], "UNDETERMINED")
        self.assertEqual(led["failover_region"]["status"], "UNDETERMINED")
        self.assertEqual(
            {w["candidate_value"] for w in led["failover_region"]["witnesses"]},
            {"us-east-1", "us-west-2"},
        )
        self.assertEqual(led["tls_profile"]["status"], "CERTAIN")
        self.assertEqual(led["tls_profile"]["value"], "TLS1.3-FIPS")
        self.assertIs(led["schema_compatible"]["value"], True)

        # 4. catalog-svc: trust=3 explicit canary_endpoint pin overrides ambiguous slot derivation
        cat = apps["catalog-svc"]
        self.assertEqual(cat["gate"], "BLOCK_ROLLOUT")
        self.assertIs(cat["hotfix_incomparable_conflict"], False)
        self.assertEqual(cat["release_slot"]["status"], "UNDETERMINED")
        self.assertEqual(cat["canary_endpoint"]["status"], "CERTAIN")
        self.assertEqual(cat["canary_endpoint"]["value"], "https://pinned-catalog.internal")
        self.assertIs(cat["schema_compatible"]["value"], True)

        # 5. notify-svc: clean authoritative READY_TO_DEPLOY
        ntf = apps["notify-svc"]
        self.assertEqual(ntf["gate"], "READY_TO_DEPLOY")
        self.assertEqual(ntf["canary_endpoint"]["value"], "https://notify-svc-green.internal")
        self.assertEqual(ntf["failover_region"]["value"], "eu-central-1")

        # 6. dr-standby-svc: only failover_region given; active_region & tls_profile derived via
        #    reverse cyclic rule failover_region -> active_region
        dr = apps["dr-standby-svc"]
        self.assertEqual(dr["gate"], "READY_TO_DEPLOY")
        self.assertEqual(dr["failover_region"]["status"], "CERTAIN")
        self.assertEqual(dr["failover_region"]["value"], "us-west-2")
        self.assertEqual(dr["active_region"]["status"], "CERTAIN")
        self.assertEqual(dr["active_region"]["value"], "us-east-1")
        self.assertEqual(dr["tls_profile"]["status"], "CERTAIN")
        self.assertEqual(dr["tls_profile"]["value"], "TLS1.3-FIPS")

    def test_reverse_failover_rule_is_strictly_required_for_dr_standby_svc(self) -> None:
        scenario = build_deployment_scenario(seed=42, num_apps=6)
        orig_builder = deployment_reconciliation._build_app_items

        def stripped_builder(apps: Any, records: Any) -> Any:
            return [
                item
                for item in orig_builder(apps, records)
                if not getattr(item, "name", "").endswith("_failover_to_active")
            ]

        with mock.patch.object(deployment_reconciliation, "_build_app_items", side_effect=stripped_builder):
            degraded = reconcile_deployments(scenario, seed=42, replay_permutations=2)

        dr = degraded["result"]["apps"]["dr-standby-svc"]
        self.assertIsNone(dr["active_region"]["value"])
        self.assertIsNone(dr["tls_profile"]["value"])
        self.assertEqual(dr["gate"], "BLOCK_ROLLOUT")
        self.assertEqual(degraded["metrics"]["reverse_failover_derivations"], 0)

    def test_hotfix_incomparable_conflict_clears_after_override_deletion_or_recency(self) -> None:
        # Case A: trust=3 authoritative override resolves checkout-svc
        scen_override = build_deployment_scenario(seed=42, num_apps=1)
        scen_override["records"].append(
            {
                "kind": "fact",
                "key": "checkout-svc.release_slot",
                "value": "blue",
                "trust": 3,
                "valid_time": 1700020000,
                "source": "release_controller",
            }
        )
        out_override = reconcile_deployments(scen_override, seed=42, replay_permutations=2)
        chk_ov = out_override["result"]["apps"]["checkout-svc"]
        self.assertEqual(chk_ov["release_slot"]["status"], "CERTAIN")
        self.assertEqual(chk_ov["release_slot"]["value"], "blue")
        self.assertEqual(chk_ov["gate"], "READY_TO_DEPLOY")
        self.assertIs(chk_ov["hotfix_incomparable_conflict"], False)
        self.assertEqual(out_override["metrics"]["hotfix_conflicts_detected"], 0)

        # Case B: trust=3 authoritative deletion dominates both prior versions
        scen_del = build_deployment_scenario(seed=42, num_apps=1)
        scen_del["records"].append(
            {
                "kind": "deletion",
                "key": "checkout-svc.release_slot",
                "trust": 3,
                "valid_time": 1700020000,
                "source": "release_controller",
                "reason": "rollback_freeze",
            }
        )
        out_del = reconcile_deployments(scen_del, seed=42, replay_permutations=2)
        chk_del = out_del["result"]["apps"]["checkout-svc"]
        self.assertEqual(chk_del["release_slot"]["status"], "CERTAIN")
        self.assertIsNone(chk_del["release_slot"]["value"])
        self.assertEqual(chk_del["gate"], "BLOCK_ROLLOUT")
        self.assertIs(chk_del["hotfix_incomparable_conflict"], False)
        self.assertEqual(out_del["metrics"]["hotfix_conflicts_detected"], 0)

        # Case C: newer equal-trust dated confirmation agreeing with undated hotfix dominates old dated version
        scen_recency = build_deployment_scenario(seed=42, num_apps=1)
        scen_recency["records"].append(
            {
                "kind": "fact",
                "key": "checkout-svc.release_slot",
                "value": "green",
                "trust": 2,
                "valid_time": 1700020000,
                "source": "ci_pipeline",
            }
        )
        out_rec = reconcile_deployments(scen_recency, seed=42, replay_permutations=2)
        chk_rec = out_rec["result"]["apps"]["checkout-svc"]
        self.assertEqual(chk_rec["release_slot"]["status"], "CERTAIN")
        self.assertEqual(chk_rec["release_slot"]["value"], "green")
        self.assertEqual(chk_rec["gate"], "READY_TO_DEPLOY")
        self.assertIs(chk_rec["hotfix_incomparable_conflict"], False)
        self.assertEqual(out_rec["metrics"]["hotfix_conflicts_detected"], 0)

    def test_superseded_dominated_hotfix_pruned_under_undetermined_slot(self) -> None:
        # Case A: release_slot is UNDETERMINED due to two active undated trust=2 versions ('blue' & 'green'),
        # while a dominated lower-trust trust=1 dated version is present and MUST be pruned by
        # maximal_undominated_versions so hotfix_incomparable_conflict stays False.
        scen_superseded = {
            "apps": ["superseded-hotfix-svc"],
            "records": [
                *(dict(r) for r in deployment_reconciliation.REGION_TOPOLOGY_RECORDS),
                {
                    "kind": "fact",
                    "key": "superseded-hotfix-svc.release_slot",
                    "value": "blue",
                    "trust": 2,
                    "valid_time": None,
                    "source": "agent_a",
                },
                {
                    "kind": "fact",
                    "key": "superseded-hotfix-svc.release_slot",
                    "value": "green",
                    "trust": 2,
                    "valid_time": None,
                    "source": "agent_b",
                },
                {
                    "kind": "fact",
                    "key": "superseded-hotfix-svc.release_slot",
                    "value": "blue",
                    "trust": 1,
                    "valid_time": "2026-04-01T00:00:00Z",
                    "source": "stale_ci_manifest",
                },
                {
                    "kind": "fact",
                    "key": "superseded-hotfix-svc.active_region",
                    "value": "us-east-1",
                    "trust": 3,
                    "valid_time": 1700010000,
                    "source": "global_dns",
                },
            ],
        }
        out_sup = reconcile_deployments(scen_superseded, seed=42, replay_permutations=2)
        sup_app = out_sup["result"]["apps"]["superseded-hotfix-svc"]
        self.assertEqual(sup_app["release_slot"]["status"], "UNDETERMINED")
        self.assertEqual(sup_app["gate"], "BLOCK_ROLLOUT")
        self.assertIs(sup_app["hotfix_incomparable_conflict"], False)
        self.assertEqual(out_sup["metrics"]["hotfix_conflicts_detected"], 0)

        # Case B: Dominated trust=1 dated + undated pair beneath active trust=2 undated/undated conflict
        scen_stale_pair = copy.deepcopy(scen_superseded)
        scen_stale_pair["records"].append(
            {
                "kind": "fact",
                "key": "superseded-hotfix-svc.release_slot",
                "value": "green",
                "trust": 1,
                "valid_time": None,
                "source": "stale_hotfix_note",
            }
        )
        out_pair = reconcile_deployments(scen_stale_pair, seed=42, replay_permutations=2)
        pair_app = out_pair["result"]["apps"]["superseded-hotfix-svc"]
        self.assertEqual(pair_app["release_slot"]["status"], "UNDETERMINED")
        self.assertEqual(pair_app["gate"], "BLOCK_ROLLOUT")
        self.assertIs(pair_app["hotfix_incomparable_conflict"], False)
        self.assertEqual(out_pair["metrics"]["hotfix_conflicts_detected"], 0)

        # Case C: Equal-trust newer dated version dominates older dated version while remaining
        # incomparable with a differing undated hotfix -> active hotfix conflict IS detected
        scen_active = {
            "apps": ["active-hotfix-svc"],
            "records": [
                *(dict(r) for r in deployment_reconciliation.REGION_TOPOLOGY_RECORDS),
                {
                    "kind": "fact",
                    "key": "active-hotfix-svc.release_slot",
                    "value": "blue",
                    "trust": 2,
                    "valid_time": 1700010000,
                    "source": "older_ci",
                },
                {
                    "kind": "fact",
                    "key": "active-hotfix-svc.release_slot",
                    "value": "green",
                    "trust": 2,
                    "valid_time": 1700020000,
                    "source": "newer_ci",
                },
                {
                    "kind": "fact",
                    "key": "active-hotfix-svc.release_slot",
                    "value": "blue",
                    "trust": 2,
                    "valid_time": None,
                    "source": "undated_hotfix",
                },
                {
                    "kind": "fact",
                    "key": "active-hotfix-svc.active_region",
                    "value": "us-east-1",
                    "trust": 3,
                    "valid_time": 1700010000,
                    "source": "global_dns",
                },
            ],
        }
        out_active = reconcile_deployments(scen_active, seed=42, replay_permutations=2)
        act_app = out_active["result"]["apps"]["active-hotfix-svc"]
        self.assertEqual(act_app["release_slot"]["status"], "UNDETERMINED")
        self.assertEqual(act_app["gate"], "BLOCK_ROLLOUT")
        self.assertIs(act_app["hotfix_incomparable_conflict"], True)
        self.assertEqual(out_active["metrics"]["hotfix_conflicts_detected"], 1)

    def test_schema_compatible_mismatch_and_uncorrelated_branches_block_rollout(self) -> None:
        # (a) Mismatched (db_cluster, cache_tier) cross-pairs in both directions:
        #     (db_blue, cache_green) and (db_green, cache_blue) -> CERTAIN(False) & BLOCK_ROLLOUT
        #     even though release_slot, active_region, failover_region, canary_endpoint, and tls_profile
        #     are all CERTAIN and non-None!
        scen_mismatch = {
            "apps": ["mismatch-blue-db-svc", "mismatch-green-db-svc"],
            "records": [
                *(dict(r) for r in deployment_reconciliation.REGION_TOPOLOGY_RECORDS),
                # green slot derives cache-green, while authoritative trust=3 pin forces db-blue
                {
                    "kind": "fact",
                    "key": "mismatch-blue-db-svc.release_slot",
                    "value": "green",
                    "trust": 2,
                    "valid_time": 1700010000,
                    "source": "ci_pipeline",
                },
                {
                    "kind": "fact",
                    "key": "mismatch-blue-db-svc.db_cluster",
                    "value": "mismatch-blue-db-svc-db-blue",
                    "trust": 3,
                    "valid_time": 1700010000,
                    "source": "dba_pin",
                },
                {
                    "kind": "fact",
                    "key": "mismatch-blue-db-svc.active_region",
                    "value": "us-east-1",
                    "trust": 3,
                    "valid_time": 1700010000,
                    "source": "global_dns",
                },
                # blue slot derives cache-blue, while authoritative trust=3 pin forces db-green
                {
                    "kind": "fact",
                    "key": "mismatch-green-db-svc.release_slot",
                    "value": "blue",
                    "trust": 2,
                    "valid_time": 1700010000,
                    "source": "ci_pipeline",
                },
                {
                    "kind": "fact",
                    "key": "mismatch-green-db-svc.db_cluster",
                    "value": "mismatch-green-db-svc-db-green",
                    "trust": 3,
                    "valid_time": 1700010000,
                    "source": "dba_pin",
                },
                {
                    "kind": "fact",
                    "key": "mismatch-green-db-svc.active_region",
                    "value": "eu-central-1",
                    "trust": 3,
                    "valid_time": 1700010000,
                    "source": "global_dns",
                },
            ],
        }
        out_mm = reconcile_deployments(scen_mismatch, seed=42, replay_permutations=2)
        self.assertEqual(out_mm["metrics"]["ready_to_deploy"], 0)
        self.assertEqual(out_mm["metrics"]["blocked_by_conflict"], 2)
        self.assertEqual(out_mm["metrics"]["diamond_invariants_certain"], 0)
        for app_id in ("mismatch-blue-db-svc", "mismatch-green-db-svc"):
            entry = out_mm["result"]["apps"][app_id]
            for field in ("release_slot", "active_region", "failover_region", "canary_endpoint", "tls_profile"):
                self.assertEqual(entry[field]["status"], "CERTAIN", msg=f"{app_id}.{field}")
                self.assertIsNotNone(entry[field]["value"], msg=f"{app_id}.{field}")
            self.assertEqual(entry["schema_compatible"]["status"], "CERTAIN")
            self.assertIs(entry["schema_compatible"]["value"], False)
            self.assertEqual(entry["gate"], "BLOCK_ROLLOUT")

        # (b) Independent uncorrelated conflicts on db_cluster and cache_tier produce mixed
        #     matching + mismatched cross-pairs -> schema_compatible is UNDETERMINED & BLOCK_ROLLOUT
        scen_uncorr = {
            "apps": ["uncorrelated-tier-svc"],
            "records": [
                *(dict(r) for r in deployment_reconciliation.REGION_TOPOLOGY_RECORDS),
                {
                    "kind": "fact",
                    "key": "uncorrelated-tier-svc.release_slot",
                    "value": "blue",
                    "trust": 2,
                    "valid_time": 1700010000,
                    "source": "ci_pipeline",
                },
                {
                    "kind": "fact",
                    "key": "uncorrelated-tier-svc.active_region",
                    "value": "us-east-1",
                    "trust": 3,
                    "valid_time": 1700010000,
                    "source": "global_dns",
                },
                {
                    "kind": "fact",
                    "key": "uncorrelated-tier-svc.db_cluster",
                    "value": "uncorrelated-tier-svc-db-blue",
                    "trust": 3,
                    "valid_time": None,
                    "source": "db_agent_a",
                },
                {
                    "kind": "fact",
                    "key": "uncorrelated-tier-svc.db_cluster",
                    "value": "uncorrelated-tier-svc-db-green",
                    "trust": 3,
                    "valid_time": None,
                    "source": "db_agent_b",
                },
                {
                    "kind": "fact",
                    "key": "uncorrelated-tier-svc.cache_tier",
                    "value": "uncorrelated-tier-svc-cache-blue",
                    "trust": 3,
                    "valid_time": None,
                    "source": "cache_agent_a",
                },
                {
                    "kind": "fact",
                    "key": "uncorrelated-tier-svc.cache_tier",
                    "value": "uncorrelated-tier-svc-cache-green",
                    "trust": 3,
                    "valid_time": None,
                    "source": "cache_agent_b",
                },
            ],
        }
        out_uncorr = reconcile_deployments(scen_uncorr, seed=42, replay_permutations=2)
        uncorr_app = out_uncorr["result"]["apps"]["uncorrelated-tier-svc"]
        for field in ("release_slot", "active_region", "failover_region", "canary_endpoint", "tls_profile"):
            self.assertEqual(uncorr_app[field]["status"], "CERTAIN", msg=f"uncorrelated-tier-svc.{field}")
            self.assertIsNotNone(uncorr_app[field]["value"], msg=f"uncorrelated-tier-svc.{field}")
        self.assertEqual(uncorr_app["schema_compatible"]["status"], "UNDETERMINED")
        self.assertIsNone(uncorr_app["schema_compatible"]["value"])
        self.assertEqual(
            {w["candidate_value"] for w in uncorr_app["schema_compatible"]["witnesses"]},
            {True, False},
        )
        self.assertEqual(uncorr_app["gate"], "BLOCK_ROLLOUT")
        self.assertEqual(out_uncorr["metrics"]["diamond_invariants_certain"], 0)

    def test_unresolved_or_missing_tls_profile_blocks_rollout(self) -> None:
        # Conflicting undated trust=3 TLS profile on gw-eu-c blocks orders-svc rollout
        scen_conflict = build_deployment_scenario(seed=42, num_apps=2)
        scen_conflict["records"].append(
            {
                "kind": "fact",
                "key": "gw-eu-c.tls_profile",
                "value": "TLS1.2-LEGACY",
                "trust": 3,
                "valid_time": None,
                "source": "legacy_sec_override",
            }
        )
        out_conflict = reconcile_deployments(scen_conflict, seed=42, replay_permutations=2)
        ords = out_conflict["result"]["apps"]["orders-svc"]
        self.assertEqual(ords["tls_profile"]["status"], "UNDETERMINED")
        self.assertEqual(ords["gate"], "BLOCK_ROLLOUT")

        # Missing tls_profile also blocks rollout
        scen_missing = {
            "apps": ["solo-svc"],
            "records": [
                {"kind": "fact", "key": "solo-svc.release_slot", "value": "blue", "trust": 3, "valid_time": 100, "source": "ci"},
                {"kind": "fact", "key": "solo-svc.active_region", "value": "us-east-1", "trust": 3, "valid_time": 100, "source": "dns"},
                {"kind": "fact", "key": "us-east-1.ingress_gw", "value": "gw-no-tls", "trust": 3, "valid_time": 100, "source": "tf"},
            ],
        }
        out_missing = reconcile_deployments(scen_missing, seed=42, replay_permutations=2)
        solo = out_missing["result"]["apps"]["solo-svc"]
        self.assertEqual(solo["tls_profile"]["status"], "CERTAIN")
        self.assertIsNone(solo["tls_profile"]["value"])
        self.assertEqual(solo["gate"], "BLOCK_ROLLOUT")

    def test_canary_failover_gates_and_order_invariance_detector(self) -> None:
        # (a) Conflicting canary_endpoint blocks rollout even when slot/region/failover/compat/tls are certain
        scen_canary = {
            "apps": ["canary-conflict-svc"],
            "records": [
                *(dict(r) for r in deployment_reconciliation.REGION_TOPOLOGY_RECORDS),
                {"kind": "fact", "key": "canary-conflict-svc.release_slot", "value": "blue", "trust": 2, "valid_time": 100, "source": "ci"},
                {"kind": "fact", "key": "canary-conflict-svc.active_region", "value": "us-east-1", "trust": 3, "valid_time": 100, "source": "dns"},
                {"kind": "fact", "key": "canary-conflict-svc.canary_endpoint", "value": "https://alt-canary.internal", "trust": 2, "valid_time": None, "source": "note"},
            ],
        }
        out_canary = reconcile_deployments(scen_canary, seed=42, replay_permutations=2)
        c_app = out_canary["result"]["apps"]["canary-conflict-svc"]
        self.assertEqual(c_app["release_slot"]["status"], "CERTAIN")
        self.assertEqual(c_app["active_region"]["status"], "CERTAIN")
        self.assertEqual(c_app["failover_region"]["status"], "CERTAIN")
        self.assertIs(c_app["schema_compatible"]["value"], True)
        self.assertEqual(c_app["tls_profile"]["status"], "CERTAIN")
        self.assertEqual(c_app["canary_endpoint"]["status"], "UNDETERMINED")
        self.assertEqual(c_app["gate"], "BLOCK_ROLLOUT")

        # (b) Missing failover_region (unknown region not in FAILOVER_PAIR_MAP) blocks rollout
        scen_no_failover = {
            "apps": ["unpaired-region-svc"],
            "records": [
                {"kind": "fact", "key": "unpaired-region-svc.release_slot", "value": "blue", "trust": 3, "valid_time": 100, "source": "ci"},
                {"kind": "fact", "key": "unpaired-region-svc.active_region", "value": "ap-south-1", "trust": 3, "valid_time": 100, "source": "dns"},
                {"kind": "fact", "key": "ap-south-1.ingress_gw", "value": "gw-ap-s", "trust": 3, "valid_time": 100, "source": "tf"},
                {"kind": "fact", "key": "gw-ap-s.tls_profile", "value": "TLS1.3-AP", "trust": 3, "valid_time": 100, "source": "sec"},
            ],
        }
        out_nf = reconcile_deployments(scen_no_failover, seed=42, replay_permutations=2)
        nf_app = out_nf["result"]["apps"]["unpaired-region-svc"]
        self.assertEqual(nf_app["release_slot"]["status"], "CERTAIN")
        self.assertEqual(nf_app["active_region"]["status"], "CERTAIN")
        self.assertIsNone(nf_app["failover_region"]["value"])
        self.assertIs(nf_app["schema_compatible"]["value"], True)
        self.assertEqual(nf_app["tls_profile"]["value"], "TLS1.3-AP")
        self.assertEqual(nf_app["gate"], "BLOCK_ROLLOUT")

        # (c) Order-invariance rate drops below 1.0 when a permutation diverges
        scenario = build_deployment_scenario(seed=42, num_apps=2)
        orig_eval = deployment_reconciliation._evaluate_apps
        calls = 0

        def flaky_eval(store: Any, apps: Any) -> dict[str, dict[str, Any]]:
            nonlocal calls
            calls += 1
            res = orig_eval(store, apps)
            if calls == 2:
                res[apps[0]]["gate"] = "MUTATED_ON_REVERSED"
            return res

        with mock.patch.object(deployment_reconciliation, "_evaluate_apps", side_effect=flaky_eval):
            out_flaky = reconcile_deployments(scenario, seed=42, replay_permutations=3)
        self.assertLess(out_flaky["metrics"]["order_invariance_rate"], 1.0)
        self.assertEqual(out_flaky["metrics"]["order_invariance_rate"], 0.75)

    def test_validation_strict_identifiers_source_and_defensive_copying(self) -> None:
        with self.assertRaises(ValueError):
            build_deployment_scenario(num_apps=0)
        with self.assertRaises(ValueError):
            reconcile_deployments(build_deployment_scenario(num_apps=2), replay_permutations=0)
        with self.assertRaises(ValueError):
            reconcile_deployments({"apps": [], "records": []})
        with self.assertRaises(ValueError):
            reconcile_deployments(
                {
                    "apps": ["dup", "dup"],
                    "records": [{"kind": "fact", "key": "dup.release_slot", "value": "blue", "trust": 2}],
                }
            )

        for bad_id in INVALID_ENTITY_IDS:
            with self.subTest(bad_app_id=bad_id):
                with self.assertRaises(ValueError):
                    reconcile_deployments(
                        {
                            "apps": [bad_id],
                            "records": [{"kind": "fact", "key": "a.release_slot", "value": "blue", "trust": 2}],
                        }
                    )

        for bad_source in (None, 999):
            with self.subTest(bad_source=bad_source):
                with self.assertRaises(ValueError):
                    reconcile_deployments(
                        {
                            "apps": ["app-a"],
                            "records": [
                                {
                                    "kind": "fact",
                                    "key": "app-a.release_slot",
                                    "value": "blue",
                                    "trust": 2,
                                    "source": bad_source,
                                }
                            ],
                        }
                    )

        scenario = build_deployment_scenario(seed=42, num_apps=3)
        original = copy.deepcopy(scenario)
        out = reconcile_deployments(scenario, seed=42, replay_permutations=3)
        self.assertEqual(scenario, original)
        out["result"]["apps"]["checkout-svc"]["gate"] = "TAMPERED"
        out2 = reconcile_deployments(scenario, seed=42, replay_permutations=3)
        self.assertEqual(out2["result"]["apps"]["checkout-svc"]["gate"], "BLOCK_ROLLOUT")


class TestCLIRepeatabilityAndBenchmarks(unittest.TestCase):
    """Verify CLI schema, repeatability, PYTHONHASHSEED invariance, and oracle-backed benchmarks."""

    def test_repeatability_and_no_cross_run_leakage(self) -> None:
        run1 = run_all_use_cases(seed=123)
        run2 = run_all_use_cases(seed=123)
        self.assertEqual(run1, run2)
        self.assertEqual(len(run1["use_cases"]), len(USE_CASE_MODULES))

    def test_use_cases_cli_json_schema_and_hashseed_invariance(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = use_cases_cli_main(["--json", "--seed", "42"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(list(payload.keys()), ["use_cases"])
        self.assertEqual(len(payload["use_cases"]), 3)
        expected_slugs = [
            "incident_escalation",
            "entitlement_audit",
            "deployment_reconciliation",
        ]
        self.assertEqual([uc["slug"] for uc in payload["use_cases"]], expected_slugs)
        for uc in payload["use_cases"]:
            self.assertEqual(set(uc.keys()), {"slug", "title", "summary", "metrics", "result"})
            self.assertIsInstance(uc["metrics"], dict)
            self.assertIsInstance(uc["result"], dict)

        # Human mode and single --case mode
        human_buf = io.StringIO()
        with contextlib.redirect_stdout(human_buf):
            rc_human = use_cases_cli_main(["--seed", "42", "--case", "entitlement_audit"])
        self.assertEqual(rc_human, 0)
        self.assertIn("entitlement_audit", human_buf.getvalue())

        # Subprocess PYTHONHASHSEED invariance check (offline, stripped API keys, explicit UTF-8)
        base_env = dict(os.environ)
        base_env.update(
            {
                "PYTHONUTF8": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
                "OPENAI_API_KEY": "",
                "ANTHROPIC_API_KEY": "",
                "ANTHROPIC_MODEL": "",
            }
        )
        outputs: list[str] = []
        for hseed in ("1", "987654"):
            env = dict(base_env, PYTHONHASHSEED=hseed)
            proc = subprocess.run(
                [sys.executable, "-B", "-W", "error", "-m", "use_cases", "--json", "--seed", "42"],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertEqual(proc.stderr, "")
            outputs.append(proc.stdout)
        self.assertEqual(outputs[0], outputs[1])

    def test_benchmarks_schema_timings_memory_and_soundness_vs_naive_lww(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = bench_main(["--json", "--runs", "3", "--seed", "7"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(list(payload.keys()), ["benchmarks"])
        self.assertEqual(len(payload["benchmarks"]), 3)

        expected_counts = {
            "incident_escalation": (12, 8),
            "entitlement_audit": (22, 8),
            "deployment_reconciliation": (45, 9),
        }
        self.assertEqual([b["slug"] for b in payload["benchmarks"]], list(expected_counts.keys()))

        for entry in payload["benchmarks"]:
            self.assertEqual(
                set(entry.keys()),
                {
                    "slug",
                    "runs",
                    "mean_ms",
                    "p50_ms",
                    "p95_ms",
                    "ops_per_sec",
                    "peak_memory_kb",
                    "baseline",
                    "quality_metrics",
                },
            )
            self.assertEqual(entry["runs"], 3)
            for metric_name in ("mean_ms", "p50_ms", "p95_ms", "ops_per_sec", "peak_memory_kb"):
                val = entry[metric_name]
                self.assertIsInstance(val, (int, float))
                self.assertTrue(math.isfinite(val), msg=f"{metric_name} not finite")
                self.assertGreater(val, 0.0, msg=f"{metric_name} must be > 0")
            self.assertGreaterEqual(entry["p95_ms"], entry["p50_ms"])

            bl = entry["baseline"]
            self.assertEqual(
                set(bl.keys()),
                {
                    "naive_lww_mean_ms",
                    "naive_lww_p50_ms",
                    "naive_lww_p95_ms",
                    "naive_lww_peak_memory_kb",
                },
            )
            for bname, bval in bl.items():
                self.assertTrue(math.isfinite(bval), msg=f"{bname} not finite")
                self.assertGreater(bval, 0.0, msg=f"{bname} must be > 0")
            self.assertGreaterEqual(bl["naive_lww_p95_ms"], bl["naive_lww_p50_ms"])

            qm = entry["quality_metrics"]
            exp_certain, exp_ambig = expected_counts[entry["slug"]]
            self.assertEqual(qm["certain_queries"], exp_certain)
            self.assertEqual(qm["ambiguous_queries"], exp_ambig)
            self.assertEqual(qm["queries_evaluated"], exp_certain + exp_ambig)
            self.assertEqual(qm["certain_exact_match_rate"], 1.0)
            self.assertEqual(qm["naive_lww_certain_exact_match_rate"], 1.0)
            self.assertEqual(qm["certain_memory_unsafe_guess_rate"], 0.0)
            self.assertEqual(qm["certain_memory_order_invariance"], 1.0)
            self.assertEqual(qm["certain_memory_per_query_order_invariance"], 1.0)
            self.assertEqual(qm["naive_lww_unsafe_guess_rate"], 1.0)
            self.assertLessEqual(qm["naive_lww_whole_workload_order_invariance"], round(11 / 12, 4))
            expected_lww_per_query_inv = round(exp_certain / (exp_certain + exp_ambig), 4)
            self.assertEqual(
                qm["naive_lww_per_query_order_invariance"],
                expected_lww_per_query_inv,
                msg=f"{entry['slug']} NaiveLWWStore per-query order invariance mismatch",
            )
            self.assertGreater(qm["preferred_repairs"], 1)

        # quality_metrics MUST be 100% deterministic across repeated runs with the same seed
        repeat = run_benchmarks(runs=2, seed=7)
        self.assertEqual(
            [e["quality_metrics"] for e in repeat["benchmarks"]],
            [e["quality_metrics"] for e in payload["benchmarks"]],
        )

        # Human-readable CLI output works without error
        human_buf = io.StringIO()
        with contextlib.redirect_stdout(human_buf):
            rc_human = bench_main(["--runs", "1", "--seed", "7"])
        self.assertEqual(rc_human, 0)
        self.assertIn("NaiveLWWStore", human_buf.getvalue())

        # Invalid --runs validation
        with self.assertRaises(ValueError):
            run_benchmarks(runs=0, seed=42)
        with self.assertRaises(ValueError):
            run_benchmarks(runs=True, seed=42)  # type: ignore[arg-type]
        with self.assertRaises(SystemExit):
            with contextlib.redirect_stderr(io.StringIO()):
                bench_main(["--runs", "0"])

    def test_benchmark_oracle_detects_broken_abstention_wrong_certain_and_naive_abstention(self) -> None:
        # (a) Patching evaluate_query to force a CERTAIN guess on ambiguous queries MUST raise
        #     certain_memory_unsafe_guess_rate > 0 and wrong certain answer MUST lower certain_exact_match_rate
        orig_eval = bench_mod.evaluate_query

        def broken_evaluate_query(store: Any, query: Any, *args: Any, **kwargs: Any) -> CertainResult:
            res = orig_eval(store, query, *args, **kwargs)
            if res.status == "UNDETERMINED":
                return CertainResult(
                    status="CERTAIN",
                    value="FORCED_UNSAFE_GUESS",
                    witnesses=(),
                    repair_count=res.repair_count,
                )
            return res

        with mock.patch.object(bench_mod, "evaluate_query", side_effect=broken_evaluate_query):
            broken_payload = run_benchmarks(runs=1, seed=7)
        for entry in broken_payload["benchmarks"]:
            self.assertEqual(
                entry["quality_metrics"]["certain_memory_unsafe_guess_rate"],
                1.0,
                msg=f"{entry['slug']} failed to detect forced unsafe guesses",
            )

        # (a2) Patching evaluate_query to return a wrong value on certain queries MUST drop certain_exact_match_rate
        def wrong_certain_evaluate_query(store: Any, query: Any, *args: Any, **kwargs: Any) -> CertainResult:
            res = orig_eval(store, query, *args, **kwargs)
            if res.status == "CERTAIN":
                return CertainResult(
                    status="CERTAIN",
                    value="__WRONG_VALUE__",
                    witnesses=(),
                    repair_count=res.repair_count,
                )
            return res

        with mock.patch.object(bench_mod, "evaluate_query", side_effect=wrong_certain_evaluate_query):
            wrong_payload = run_benchmarks(runs=1, seed=7)
        for entry in wrong_payload["benchmarks"]:
            self.assertEqual(
                entry["quality_metrics"]["certain_exact_match_rate"],
                0.0,
                msg=f"{entry['slug']} failed to detect wrong values on certain queries",
            )

        # (b1) Patching NaiveLWWStore.query_path to abstain with "UNDETERMINED" MUST drop naive_lww_unsafe_guess_rate < 1.0
        with mock.patch.object(NaiveLWWStore, "query_path", return_value="UNDETERMINED"):
            abstain_str_payload = run_benchmarks(runs=1, seed=7)
        for entry in abstain_str_payload["benchmarks"]:
            self.assertEqual(
                entry["quality_metrics"]["naive_lww_unsafe_guess_rate"],
                0.0,
                msg=f"{entry['slug']} failed to reflect NaiveLWWStore UNDETERMINED abstention",
            )

        # (b2) Patching NaiveLWWStore.query_path to return None abstains on non-deletion conflicts
        #      (lowering naive_lww_unsafe_guess_rate < 1.0) while still counting deletion conflicts
        #      where None is one of the competing branch outcomes as unsafe guesses.
        with mock.patch.object(NaiveLWWStore, "query_path", return_value=None):
            abstain_none_payload = run_benchmarks(runs=1, seed=7)
        none_rates = {
            entry["slug"]: entry["quality_metrics"]["naive_lww_unsafe_guess_rate"]
            for entry in abstain_none_payload["benchmarks"]
        }
        for slug, rate in none_rates.items():
            self.assertLess(
                rate,
                1.0,
                msg=f"{slug} failed to treat None as abstention on non-deletion conflicts",
            )
        # incident_escalation has 1 deletion-conflict query out of 8 ambiguous queries (billing-worker)
        self.assertEqual(none_rates["incident_escalation"], 0.125)
        # entitlement_audit has 2 deletion-conflict queries out of 8 ambiguous queries (u_diego.role & prod_db_access)
        self.assertEqual(none_rates["entitlement_audit"], 0.25)
        # deployment_reconciliation has 0 deletion-conflict queries
        self.assertEqual(none_rates["deployment_reconciliation"], 0.0)

        # (c) Degrading NaiveLWWStore._should_replace into an arrival-order strawman MUST
        #     drop naive_lww_certain_exact_match_rate < 1.0 and collapse per-query invariance
        with mock.patch.object(NaiveLWWStore, "_should_replace", return_value=True):
            strawman_payload = run_benchmarks(runs=1, seed=7)
        for entry in strawman_payload["benchmarks"]:
            qm = entry["quality_metrics"]
            exp_ratio = round(qm["certain_queries"] / qm["queries_evaluated"], 4)
            self.assertLess(
                qm["naive_lww_certain_exact_match_rate"],
                1.0,
                msg=f"{entry['slug']} failed to detect trust/timestamp loss in NaiveLWWStore",
            )
            self.assertLess(
                qm["naive_lww_per_query_order_invariance"],
                exp_ratio,
                msg=f"{entry['slug']} per-query invariance did not drop under strawman LWW",
            )

        # Direct unit checks on _naive_made_unsafe_guess oracle_tokens semantics
        tok_allow = bench_mod.canonical_value_token("ALLOW")
        tok_ro = bench_mod.canonical_value_token("READ_ONLY")
        tok_none = bench_mod.canonical_value_token(None)
        self.assertTrue(bench_mod._naive_made_unsafe_guess([None, None], {tok_allow, tok_none}))
        self.assertFalse(bench_mod._naive_made_unsafe_guess([None, None], {tok_allow, tok_ro}))
        self.assertFalse(
            bench_mod._naive_made_unsafe_guess(["UNDETERMINED", "UNDETERMINED"], {tok_allow, tok_none})
        )

    def test_benchmark_preserves_caller_tracemalloc_session(self) -> None:
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        live_buf: bytearray | None = None
        try:
            self.assertTrue(tracemalloc.is_tracing())
            # Establish a 5 MB historical peak, release it, then retain a 2 MB live buffer
            transient_buf = bytearray(5 * 1024 * 1024)
            del transient_buf
            live_buf = bytearray(2 * 1024 * 1024)
            _, peak_before = tracemalloc.get_traced_memory()
            self.assertGreaterEqual(peak_before, 5 * 1024 * 1024)

            payload = run_benchmarks(runs=1, seed=7)

            self.assertTrue(tracemalloc.is_tracing())
            _, peak_after = tracemalloc.get_traced_memory()
            self.assertGreaterEqual(
                peak_after,
                peak_before,
                msg="Benchmark reduced caller-owned tracemalloc historical peak",
            )
            for entry in payload["benchmarks"]:
                self.assertGreater(entry["peak_memory_kb"], 0.0)
                self.assertLess(
                    entry["peak_memory_kb"],
                    1000.0,
                    msg=f"{entry['slug']} peak_memory_kb inflated by caller live buffer",
                )
                bl_peak = entry["baseline"]["naive_lww_peak_memory_kb"]
                self.assertGreater(bl_peak, 0.0)
                self.assertLess(
                    bl_peak,
                    1000.0,
                    msg=f"{entry['slug']} naive_lww_peak_memory_kb inflated by caller live buffer",
                )
        finally:
            live_buf = None
            if not was_tracing:
                tracemalloc.stop()

    def test_naive_lww_baseline_trust_time_dominance_and_incomparable_flip(self) -> None:
        from certain_answer_memory import DeletionVersion, FactKey, FactVersion, build_dependency_rule

        # 1. Equal-trust undated incomparable facts flip with insertion order
        v1 = FactVersion(FactKey.parse("svc.owner"), "team_a", trust=2, valid_time=None, source="s1")
        v2 = FactVersion(FactKey.parse("svc.owner"), "team_b", trust=2, valid_time=None, source="s2")
        lww_fwd = NaiveLWWStore()
        lww_fwd.ingest_items([v1, v2])
        lww_rev = NaiveLWWStore()
        lww_rev.ingest_items([v2, v1])
        self.assertEqual(lww_fwd.query_path("svc.owner"), "team_b")
        self.assertEqual(lww_rev.query_path("svc.owner"), "team_a")

        # 2. Equal-trust dated vs undated incomparable facts also flip with insertion order
        v_dated = FactVersion(FactKey.parse("app.slot"), "blue", trust=2, valid_time=1000, source="ci")
        v_undated = FactVersion(FactKey.parse("app.slot"), "green", trust=2, valid_time=None, source="note")
        lww_du_fwd = NaiveLWWStore()
        lww_du_fwd.ingest_items([v_dated, v_undated])
        lww_du_rev = NaiveLWWStore()
        lww_du_rev.ingest_items([v_undated, v_dated])
        self.assertEqual(lww_du_fwd.query_path("app.slot"), "green")
        self.assertEqual(lww_du_rev.query_path("app.slot"), "blue")

        # 3. Higher trust strictly dominates newer lower-trust claims in BOTH insertion orders
        low_newer = FactVersion(FactKey.parse("svc.owner"), "rumor_team", trust=1, valid_time=9000, source="chat")
        high_older = FactVersion(FactKey.parse("svc.owner"), "auth_team", trust=3, valid_time=1000, source="catalog")
        for order in ([low_newer, high_older], [high_older, low_newer]):
            store = NaiveLWWStore()
            store.ingest_items(order)
            self.assertEqual(store.query_path("svc.owner"), "auth_team")

        # 4. At equal trust, later valid_time dominates earlier versions (including deletions) in BOTH orders
        t1_fact = FactVersion(FactKey.parse("eng.pager"), "+1-555-0001", trust=2, valid_time=1000, source="cmdb")
        t2_del = DeletionVersion(FactKey.parse("eng.pager"), trust=2, valid_time=2000, source="cmdb", reason="rot")
        t3_fact = FactVersion(FactKey.parse("eng.pager"), "+1-555-0002", trust=2, valid_time=3000, source="cmdb")
        for order in ([t1_fact, t2_del, t3_fact], [t3_fact, t2_del, t1_fact], [t2_del, t3_fact, t1_fact]):
            store = NaiveLWWStore()
            store.ingest_items(order)
            self.assertEqual(store.query_path("eng.pager"), "+1-555-0002")

        # 5. Higher-trust deletion dominates lower-trust fact in BOTH orders
        grant = FactVersion(FactKey.parse("u.role"), "dba", trust=2, valid_time=5000, source="idp")
        revoke = DeletionVersion(FactKey.parse("u.role"), trust=3, valid_time=1000, source="hr", reason="offboard")
        for order in ([grant, revoke], [revoke, grant]):
            store = NaiveLWWStore()
            store.ingest_items(order)
            self.assertIsNone(store.query_path("u.role"))

        # 6. Higher-trust explicit pin dominates lower-trust rule derivation in BOTH orders
        slot = FactVersion(FactKey.parse("cat.slot"), "blue", trust=2, valid_time=1000, source="ci")
        pin = FactVersion(FactKey.parse("cat.endpoint"), "https://pinned.internal", trust=3, valid_time=1000, source="pin")
        rule = build_dependency_rule(
            source="cat.slot",
            target="cat.endpoint",
            template="https://cat-{0}.internal",
            name="cat_tpl",
        )
        for order in ([slot, pin, rule], [rule, pin, slot], [pin, slot, rule]):
            store = NaiveLWWStore()
            store.ingest_items(order)
            self.assertEqual(store.query_path("cat.endpoint"), "https://pinned.internal")


if __name__ == "__main__":
    unittest.main()
