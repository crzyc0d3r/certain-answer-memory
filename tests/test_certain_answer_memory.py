"""Comprehensive unit tests for Consistent Query Answering Memory."""

from __future__ import annotations

import contextlib
import copy
import io
import itertools
import json
import os
import random
from types import MappingProxyType
from typing import Any
import unittest
from unittest import mock
import urllib.error

from certain_answer_memory import (
    CertainResult,
    CyclicDependencyError,
    DeletionVersion,
    FactKey,
    FactVersion,
    MemoryStore,
    PathQuery,
    TranscriptAdapter,
    build_dependency_rule,
    build_priority_dag,
    compare_priority,
    count_preferred_repairs,
    evaluate_query,
    extract_deterministic,
    generate_preferred_repairs,
    strictly_dominates,
    translate_question_deterministic,
)
from certain_answer_memory.cli import main as cli_main


class TestOrderIndependence(unittest.TestCase):
    """Verify store state, preferred repairs, certain answers, and witnesses are order-invariant."""

    def test_exhaustive_720_permutations_identical_results_and_witnesses(self) -> None:
        items = [
            FactVersion(FactKey.parse("node.region"), "eu-west", trust=2, valid_time=None, source="s1"),
            FactVersion(FactKey.parse("node.region"), "us-east", trust=2, valid_time=None, source="s2"),
            FactVersion(FactKey.parse("node.region"), "ap-south", trust=1, valid_time=99, source="s3"),
            DeletionVersion(FactKey.parse("node.legacy_tag"), trust=2, valid_time=20, source="s4"),
            FactVersion(FactKey.parse("node.legacy_tag"), "v1", trust=2, valid_time=10, source="s5"),
            build_dependency_rule(
                source="node.region",
                target="node.compliance",
                mapping={"eu-west": "gdpr", "us-east": "soc2"},
                name="region_compliance",
            ),
        ]

        baseline_store = MemoryStore().clone_from_items(items)
        baseline_repairs = [
            (r.repair_id, r.as_dict()) for r in generate_preferred_repairs(baseline_store)
        ]
        baseline_region = evaluate_query(baseline_store, "node.region").to_dict()
        baseline_compliance = evaluate_query(baseline_store, "node.compliance").to_dict()
        baseline_tag = evaluate_query(baseline_store, "node.legacy_tag").to_dict()

        all_perms = list(itertools.permutations(items))
        self.assertEqual(len(all_perms), 720)

        for perm in all_perms:
            permuted_store = MemoryStore().clone_from_items(perm)
            self.assertEqual(
                [(r.repair_id, r.as_dict()) for r in generate_preferred_repairs(permuted_store)],
                baseline_repairs,
            )
            self.assertEqual(
                evaluate_query(permuted_store, "node.region").to_dict(),
                baseline_region,
            )
            self.assertEqual(
                evaluate_query(permuted_store, "node.compliance").to_dict(),
                baseline_compliance,
            )
            self.assertEqual(
                evaluate_query(permuted_store, "node.legacy_tag").to_dict(),
                baseline_tag,
            )

    def test_reversed_and_random_permutations_on_multihop_graph(self) -> None:
        items = [
            FactVersion(FactKey.parse("alice.team"), "platform", trust=2, valid_time=None, source="n1"),
            FactVersion(FactKey.parse("alice.team"), "infra", trust=2, valid_time=None, source="n2"),
            FactVersion(FactKey.parse("alice.team"), "interns", trust=1, valid_time=500, source="n3"),
            FactVersion(FactKey.parse("platform.lead"), "dana", trust=3, valid_time=10, source="hr"),
            FactVersion(FactKey.parse("infra.lead"), "eli", trust=3, valid_time=10, source="hr"),
            FactVersion(FactKey.parse("dana.office"), "zurich", trust=2, valid_time=5, source="dir"),
            FactVersion(FactKey.parse("eli.office"), "berlin", trust=2, valid_time=5, source="dir"),
            DeletionVersion(FactKey.parse("eli.pager"), trust=2, valid_time=None, source="note"),
            FactVersion(FactKey.parse("eli.pager"), "555-0199", trust=2, valid_time=15, source="dir"),
            build_dependency_rule(
                source="dana.office",
                target="dana.country",
                mapping={"zurich": "CH", "berlin": "DE"},
                name="dana_country",
            ),
            build_dependency_rule(
                source="eli.office",
                target="eli.country",
                mapping={"zurich": "CH", "berlin": "DE"},
                name="eli_country",
            ),
        ]

        forward = MemoryStore().clone_from_items(items)
        backward = MemoryStore().clone_from_items(reversed(items))

        queries = ["alice.team.lead.office", "alice.team.lead.country", "eli.pager"]
        expected = {q: evaluate_query(forward, q).to_dict() for q in queries}

        for q in queries:
            self.assertEqual(evaluate_query(backward, q).to_dict(), expected[q])

        rng = random.Random(20261216)
        for _ in range(30):
            shuffled = list(items)
            rng.shuffle(shuffled)
            candidate = MemoryStore().clone_from_items(shuffled)
            for q in queries:
                self.assertEqual(evaluate_query(candidate, q).to_dict(), expected[q])

    def test_idempotent_duplicate_insertions(self) -> None:
        store = MemoryStore()
        store.add_fact("K", "alpha", trust=2)
        store.add_fact("K", "alpha", trust=2)
        store.add_fact("K", "beta", trust=2)
        store.add_fact("K", "beta", trust=2)

        self.assertEqual(len(store.versions_for("K")), 2)
        res = evaluate_query(store, "K")
        self.assertEqual(res.status, "UNDETERMINED")
        self.assertEqual(res.repair_count, 2)
        self.assertEqual(len(res.witnesses), 2)


class TestPartialOrderAndAbstention(unittest.TestCase):
    """Verify partial priority ordering, abstention, trust dominance, and recency overrides."""

    def test_equal_trust_undated_conflict_abstains_then_resolves_by_higher_trust(self) -> None:
        store = MemoryStore()
        store.add_fact("K", "v_one", trust=1, source="note_1")
        store.add_fact("K", "v_two", trust=1, source="note_2")

        undetermined = evaluate_query(store, "K")
        self.assertEqual(undetermined.status, "UNDETERMINED")
        self.assertIsNone(undetermined.value)
        self.assertEqual(undetermined.repair_count, 2)
        self.assertEqual(
            [w.candidate_value for w in undetermined.witnesses],
            ["v_one", "v_two"],
        )
        for wit in undetermined.witnesses:
            self.assertEqual(wit.divergence_key, FactKey.parse("K"))

        # Higher-trust version resolves conflict even without a timestamp
        store.add_fact("K", "v_authoritative", trust=2, valid_time=None, source="audit")
        resolved = evaluate_query(store, "K")
        self.assertEqual(resolved.status, "CERTAIN")
        self.assertEqual(resolved.value, "v_authoritative")
        self.assertEqual(resolved.witnesses, ())
        self.assertEqual(resolved.repair_count, 1)

    def test_equal_trust_dated_conflict_resolves_by_later_valid_time(self) -> None:
        store = MemoryStore()
        store.add_fact("server.leader", "node-1", trust=2, valid_time="2026-01-10T00:00:00Z")
        store.add_fact("server.leader", "node-2", trust=2, valid_time="2026-02-15T00:00:00Z")

        res = evaluate_query(store, "server.leader")
        self.assertEqual(res.status, "CERTAIN")
        self.assertEqual(res.value, "node-2")
        self.assertEqual(res.repair_count, 1)

    def test_dated_vs_undated_at_equal_trust_remains_incomparable(self) -> None:
        store = MemoryStore()
        v_dated = store.add_fact("cfg.mode", "strict", trust=2, valid_time=100)
        v_undated = store.add_fact("cfg.mode", "permissive", trust=2, valid_time=None)

        self.assertEqual(compare_priority(v_dated, v_undated), "INCOMPARABLE")
        self.assertFalse(strictly_dominates(v_dated, v_undated))
        self.assertFalse(strictly_dominates(v_undated, v_dated))

        res = evaluate_query(store, "cfg.mode")
        self.assertEqual(res.status, "UNDETERMINED")
        self.assertEqual(res.repair_count, 2)
        self.assertEqual(
            {w.candidate_value for w in res.witnesses},
            {"strict", "permissive"},
        )

    def test_priority_dag_and_boolean_vs_int_distinction(self) -> None:
        store = MemoryStore()
        v_low = store.add_fact("flag.enabled", 0, trust=1, valid_time=50)
        v_bool = store.add_fact("flag.enabled", True, trust=2, valid_time=10)
        v_int = store.add_fact("flag.enabled", 1, trust=2, valid_time=10)

        dag = build_priority_dag(store.versions_for("flag.enabled"))
        self.assertEqual(dag[v_bool.version_id], (v_low.version_id,))
        self.assertEqual(dag[v_int.version_id], (v_low.version_id,))
        self.assertEqual(dag[v_low.version_id], ())

        # True (bool) and 1 (int) at identical (trust=2, valid_time=10) must NOT conflate
        res = evaluate_query(store, "flag.enabled")
        self.assertEqual(res.status, "UNDETERMINED")
        self.assertEqual(res.repair_count, 2)
        self.assertEqual(len(res.witnesses), 2)


class TestDependencyCascadeAndConvergence(unittest.TestCase):
    """Verify dependency propagation, multi-hop chains, convergent derivation, and cycles."""

    def test_multihop_divergent_and_convergent_dependency_cascade(self) -> None:
        store = MemoryStore()
        # A has two incomparable preferred repairs
        store.add_fact("A", "eu-frankfurt", trust=2)
        store.add_fact("A", "eu-dublin", trust=2)

        # B depends on A (divergent across the two branches)
        store.add_rule(
            "A",
            "B",
            mapping={"eu-frankfurt": "az-de-1", "eu-dublin": "az-ie-1", "us-va": "az-us-1"},
            name="a_to_b",
        )
        # C depends on B (convergent across the two EU branches!)
        store.add_rule(
            "B",
            "C",
            mapping={"az-de-1": "EU-RESIDENCY", "az-ie-1": "EU-RESIDENCY", "az-us-1": "US-RESIDENCY"},
            name="b_to_c",
        )
        # D depends on B (divergent across the two EU branches)
        store.add_rule(
            "B",
            "D",
            derive_fn=lambda b: f"router.{b}.internal",
            name="b_to_d",
        )

        res_b = evaluate_query(store, "B")
        self.assertEqual(res_b.status, "UNDETERMINED")
        self.assertEqual(res_b.repair_count, 2)
        self.assertEqual({w.candidate_value for w in res_b.witnesses}, {"az-de-1", "az-ie-1"})
        for wit in res_b.witnesses:
            self.assertEqual(wit.divergence_key, FactKey.parse("A"))

        res_c = evaluate_query(store, "C")
        self.assertEqual(res_c.status, "CERTAIN")
        self.assertEqual(res_c.value, "EU-RESIDENCY")
        self.assertEqual(res_c.witnesses, ())
        self.assertEqual(res_c.repair_count, 2)

        res_d = evaluate_query(store, "D")
        self.assertEqual(res_d.status, "UNDETERMINED")
        self.assertEqual(
            {w.candidate_value for w in res_d.witnesses},
            {"router.az-de-1.internal", "router.az-ie-1.internal"},
        )
        for wit in res_d.witnesses:
            self.assertEqual(wit.divergence_key, FactKey.parse("A"))

    def test_diamond_dependency_preserves_branch_correlation(self) -> None:
        store = MemoryStore()
        store.add_fact("env", "blue", trust=2)
        store.add_fact("env", "green", trust=2)

        store.add_rule("env", "app_slot", mapping={"blue": "slot-b", "green": "slot-g"})
        store.add_rule("env", "db_Replica", mapping={"blue": "db-b", "green": "db-g"})
        store.add_rule(
            sources=["app_slot", "db_Replica"],
            target="pairing_valid",
            derive_fn=lambda slot, db: (slot, db) in (("slot-b", "db-b"), ("slot-g", "db-g")),
            name="check_pairing",
        )

        res = evaluate_query(store, "pairing_valid")
        self.assertEqual(res.status, "CERTAIN")
        self.assertIs(res.value, True)
        self.assertEqual(res.repair_count, 2)

    def test_explicit_high_trust_fact_overrides_lower_trust_derived_fact(self) -> None:
        store = MemoryStore()
        store.add_fact("user.country", "CH", trust=1, valid_time=10)
        store.add_rule(
            "user.country",
            "user.language",
            mapping={"CH": "de-CH"},
            name="default_lang",
        )
        store.add_fact("user.language", "fr-CH", trust=3, valid_time=5, source="explicit_profile")

        res = evaluate_query(store, "user.language")
        self.assertEqual(res.status, "CERTAIN")
        self.assertEqual(res.value, "fr-CH")

    def test_reinforcing_cycle_converges_and_diverging_cycle_raises(self) -> None:
        convergent = MemoryStore()
        convergent.add_fact("X", "stable", trust=2)
        convergent.add_rule("X", "Y", derive_fn=lambda x: x, name="x_to_y")
        convergent.add_rule("Y", "X", derive_fn=lambda y: y, name="y_to_x")

        res = evaluate_query(convergent, "Y")
        self.assertEqual(res.status, "CERTAIN")
        self.assertEqual(res.value, "stable")

        divergent = MemoryStore()
        divergent.add_fact("N", 1, trust=1, valid_time=1)
        divergent.add_rule("N", "M", derive_fn=lambda n: n + 1, name="inc_nm")
        divergent.add_rule("M", "N", derive_fn=lambda m: m + 1, name="inc_mn")

        with self.assertRaises(CyclicDependencyError):
            evaluate_query(divergent, "N", max_fixpoint_steps=8)

        # When a higher-trust base fact dominates the lower-trust cyclic rule, it converges cleanly
        bounded = MemoryStore()
        bounded.add_fact("N", 1, trust=3, valid_time=1)
        bounded.add_rule("N", "M", derive_fn=lambda n: n + 1, trust=1, name="inc_nm_low")
        bounded.add_rule("M", "N", derive_fn=lambda m: m + 1, trust=1, name="inc_mn_low")
        self.assertEqual(evaluate_query(bounded, "N").value, 1)
        self.assertEqual(evaluate_query(bounded, "M").value, 2)

        # Multi-branch symmetric reinforcing cycle converges to exact 2 repairs
        multi_branch = MemoryStore()
        multi_branch.add_fact("A", "x", trust=2)
        multi_branch.add_fact("A", "y", trust=2)
        multi_branch.add_rule("A", "B", mapping={"x": "b1", "y": "b2"}, name="ab_sym")
        multi_branch.add_rule("B", "A", mapping={"b1": "x", "b2": "y"}, name="ba_sym")
        mb_repairs = generate_preferred_repairs(multi_branch)
        self.assertEqual(len(mb_repairs), 2)
        mb_res = evaluate_query(multi_branch, "B")
        self.assertEqual(mb_res.status, "UNDETERMINED")
        self.assertEqual({w.candidate_value for w in mb_res.witnesses}, {"b1", "b2"})

        with self.assertRaises(ValueError):
            evaluate_query(multi_branch, "B", max_fixpoint_steps=0)

        with self.assertRaises(TypeError):
            multi_branch.add_rule_object("not_a_rule")  # type: ignore[arg-type]

        # Verify component-repair cache invalidates across mutations and repairs are read-only
        cache_store = MemoryStore()
        cache_store.add_fact("svc.owner", "team_a", trust=1)
        self.assertEqual(evaluate_query(cache_store, "svc.owner").value, "team_a")
        cache_store.add_fact("svc.owner", "team_b", trust=2)
        self.assertEqual(evaluate_query(cache_store, "svc.owner").value, "team_b")
        cache_store.add_rule("svc.owner", "svc.tier", mapping={"team_b": "gold"})
        self.assertEqual(evaluate_query(cache_store, "svc.tier").value, "gold")
        cache_store.add_deletion("svc.owner", trust=3)
        self.assertIsNone(evaluate_query(cache_store, "svc.owner").value)
        self.assertIsNone(evaluate_query(cache_store, "svc.tier").value)
        rep = generate_preferred_repairs(cache_store)[0]
        with self.assertRaises(TypeError):
            rep.branches[FactKey.parse("svc.owner")] = rep.get_branch("svc.owner")  # type: ignore[index]

    def test_derived_vs_base_conflict_reports_conflicting_key_as_divergence_key(self) -> None:
        store = MemoryStore()
        store.add_fact("u.role", "dba", trust=2, valid_time=None, source="hr")
        store.add_fact("u.clearance", "L3", trust=2, valid_time=None, source="sec")
        store.add_rule(
            sources=["u.role", "u.clearance"],
            target="u.prod_db_access",
            mapping={("dba", "L3"): "ALLOW"},
            name="policy_allow",
        )
        # Equal-trust incomparable base fact directly conflicting with derived ALLOW
        store.add_fact("u.prod_db_access", "DENY", trust=2, valid_time=None, source="override_note")

        res = evaluate_query(store, "u.prod_db_access")
        self.assertEqual(res.status, "UNDETERMINED")
        self.assertEqual(res.repair_count, 2)
        self.assertEqual({w.candidate_value for w in res.witnesses}, {"ALLOW", "DENY"})
        for wit in res.witnesses:
            self.assertEqual(wit.divergence_key, FactKey.parse("u.prod_db_access"))

    def test_preferred_repair_deepcopy_preserves_mapping_proxy(self) -> None:
        store = MemoryStore()
        store.add_fact("svc.region", "us-east-1", trust=3)
        store.add_rule("svc.region", "svc.tier", mapping={"us-east-1": "primary"})
        repair = generate_preferred_repairs(store)[0]

        cloned = copy.deepcopy(repair)
        self.assertEqual(cloned, repair)
        self.assertIsNot(cloned, repair)
        self.assertIsInstance(cloned.branches, MappingProxyType)
        self.assertEqual(cloned.as_dict(), repair.as_dict())
        with self.assertRaises(TypeError):
            cloned.branches[FactKey.parse("svc.region")] = cloned.get_branch("svc.region")  # type: ignore[index]


class TestRootedPathQueriesAndDeletions(unittest.TestCase):
    """Verify multi-hop rooted path queries, minimal witness isolation, and versioned deletions."""

    def test_rooted_path_query_converges_across_ambiguous_intermediate_hop(self) -> None:
        store = MemoryStore()
        store.add_fact("alice.org", "core", trust=3)
        store.add_fact("core.active_team", "sre_eu", trust=2)
        store.add_fact("core.active_team", "sec_eu", trust=2)
        store.add_fact("sre_eu.timezone", "CET", trust=3)
        store.add_fact("sec_eu.timezone", "CET", trust=3)
        store.add_fact("sre_eu.channel", "#sre", trust=3)
        store.add_fact("sec_eu.channel", "#sec", trust=3)

        # Unrelated conflicting key must not pollute witnesses
        store.add_fact("unrelated.noise", "n1", trust=1)
        store.add_fact("unrelated.noise", "n2", trust=1)

        tz_res = evaluate_query(store, "alice.org.active_team.timezone")
        self.assertEqual(tz_res.status, "CERTAIN")
        self.assertEqual(tz_res.value, "CET")
        self.assertEqual(tz_res.repair_count, 4)

        ch_res = evaluate_query(store, "alice.org.active_team.channel")
        self.assertEqual(ch_res.status, "UNDETERMINED")
        self.assertEqual(ch_res.repair_count, 4)
        self.assertEqual({w.candidate_value for w in ch_res.witnesses}, {"#sre", "#sec"})
        for wit in ch_res.witnesses:
            # Shared prefix `alice.org` and unrelated `unrelated.noise` are excluded
            witness_keys = {f.key.label for f in wit.facts}
            self.assertNotIn("alice.org", witness_keys)
            self.assertNotIn("unrelated.noise", witness_keys)
            self.assertEqual(wit.divergence_key, FactKey.parse("core.active_team"))

    def test_component_factorization_scales_to_millions_of_global_repairs(self) -> None:
        store = MemoryStore()
        for idx in range(25):
            store.add_fact(f"indep_{idx}", "left", trust=1)
            store.add_fact(f"indep_{idx}", "right", trust=1)
        store.add_fact("target.answer", 42, trust=3)

        self.assertEqual(count_preferred_repairs(store), 2**25)
        res = evaluate_query(store, "target.answer")
        self.assertEqual(res.status, "CERTAIN")
        self.assertEqual(res.value, 42)
        self.assertEqual(res.repair_count, 2**25)

    def test_deletion_dominance_cascade_and_reinsertion(self) -> None:
        store = MemoryStore()
        store.add_fact("session.token", "tok_v1", trust=2, valid_time=10)
        store.add_rule(
            "session.token",
            "session.authenticated",
            derive_fn=lambda tok: bool(tok),
            name="auth_from_token",
        )
        self.assertEqual(evaluate_query(store, "session.authenticated").value, True)

        # Later equal-trust deletion retracts session.token and stops rule derivation
        store.add_deletion("session.token", trust=2, valid_time=20)
        del_res = evaluate_query(store, "session.token")
        self.assertEqual(del_res.status, "CERTAIN")
        self.assertIsNone(del_res.value)

        auth_res = evaluate_query(store, "session.authenticated")
        self.assertEqual(auth_res.status, "CERTAIN")
        self.assertIsNone(auth_res.value)

        # Re-insertion at t=30 supersedes deletion at t=20
        store.add_fact("session.token", "tok_v2", trust=2, valid_time=30)
        re_res = evaluate_query(store, "session.token")
        self.assertEqual(re_res.status, "CERTAIN")
        self.assertEqual(re_res.value, "tok_v2")
        self.assertEqual(evaluate_query(store, "session.authenticated").value, True)

    def test_incomparable_deletion_produces_fact_vs_deletion_witnesses(self) -> None:
        store = MemoryStore()
        store.add_fact("host.alias", "web-01", trust=2, valid_time=50)
        store.add_deletion("host.alias", trust=2, valid_time=None)

        res = evaluate_query(store, "host.alias")
        self.assertEqual(res.status, "UNDETERMINED")
        self.assertEqual(res.repair_count, 2)
        self.assertEqual({w.candidate_value for w in res.witnesses}, {None, "web-01"})
        kinds = {w.facts[0].kind for w in res.witnesses}
        self.assertEqual(kinds, {"FACT", "DELETION"})


class TestLLMAdapterAndCLI(unittest.TestCase):
    """Verify deterministic transcript fallback, mocked HTTP adapters, and CLI execution."""

    def test_deterministic_fallback_extraction_and_question_translation(self) -> None:
        transcript = """
        # Session notes with partial timestamps and mixed trust
        [note] alice's team is platform
        [note] alice's team is infra
        [verified, 2026-04-10] alice.team = platform
        [official, 2026-04-01] The lead of platform is dana.
        [verified] dana.office: zurich
        [official, t=10] dana.temp_badge = B-900
        [verified, t=5] DELETE dana.temp_badge
        Whenever dana.office is zurich, dana.currency is CHF
        RULE dana.currency -> dana.iban_prefix: CHF => CH, EUR => DE
        """
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "", "ANTHROPIC_API_KEY": "", "ANTHROPIC_MODEL": ""}, clear=False):
            adapter = TranscriptAdapter()
            self.assertEqual(adapter.active_backend, "deterministic")

            store = MemoryStore()
            bundle = adapter.ingest_transcript(store, transcript)
            self.assertEqual(bundle.backend, "deterministic")
            self.assertEqual(len(bundle.facts), 6)
            self.assertEqual(len(bundle.deletions), 1)
            self.assertEqual(len(bundle.rules), 2)

            q1 = adapter.translate_question("Where is alice's team's lead's office?", store=store)
            self.assertEqual(q1, PathQuery(root="alice", path=("team", "lead", "office")))
            r1 = evaluate_query(store, q1)
            self.assertEqual(r1.status, "CERTAIN")
            self.assertEqual(r1.value, "zurich")

            q2 = adapter.translate_question(
                "What is the iban_prefix of the lead of the team of Alice?",
                store=store,
            )
            self.assertEqual(q2, PathQuery(root="alice", path=("team", "lead", "iban_prefix")))
            r2 = evaluate_query(store, q2)
            self.assertEqual(r2.status, "CERTAIN")
            self.assertEqual(r2.value, "CH")

            q3 = translate_question_deterministic("What is dana.temp_badge?")
            r3: CertainResult = evaluate_query(store, q3)
            self.assertEqual(r3.status, "CERTAIN")
            self.assertIsNone(r3.value)

            # Bracketed date-prefixed note metadata does not crash extraction
            note_bundle = extract_deterministic("[2026-04-15 standup] app.owner = sre")
            self.assertEqual(len(note_bundle.facts), 1)
            self.assertEqual(note_bundle.facts[0].value, "sre")

    def test_mocked_openai_and_anthropic_http_adapters_and_error_fallback(self) -> None:
        openai_body = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "facts": [
                                    {
                                        "key": "svc.tier",
                                        "value": "gold",
                                        "trust": 3,
                                        "valid_time": 100,
                                        "source": "api",
                                    }
                                ],
                                "deletions": [],
                                "rules": [
                                    {
                                        "source_key": "svc.tier",
                                        "target_key": "svc.sla",
                                        "mapping": [["gold", 99.99]],
                                    }
                                ],
                            }
                        )
                    }
                }
            ]
        }

        def fake_openai_opener(req: Any, timeout: float = 0) -> Any:
            self.assertIn("Bearer test-oa-key", req.get_header("Authorization"))
            buf = io.BytesIO(json.dumps(openai_body).encode("utf-8"))
            return contextlib.nullcontext(buf)

        oa_adapter = TranscriptAdapter(
            openai_api_key="test-oa-key",
            openai_model="gpt-4o-mini",
            opener=fake_openai_opener,
        )
        self.assertEqual(oa_adapter.active_backend, "openai")
        store = MemoryStore()
        bundle = oa_adapter.ingest_transcript(store, "svc is gold tier")
        self.assertEqual(bundle.backend, "openai")
        self.assertEqual(evaluate_query(store, "svc.sla").value, 99.99)

        anthropic_query_body = {
            "content": [
                {
                    "type": "text",
                    "text": '```json\n{"root": "svc", "path": ["sla"]}\n```',
                }
            ]
        }

        def fake_anthropic_opener(req: Any, timeout: float = 0) -> Any:
            self.assertEqual(req.get_header("X-api-key"), "test-an-key")
            buf = io.BytesIO(json.dumps(anthropic_query_body).encode("utf-8"))
            return contextlib.nullcontext(buf)

        an_adapter = TranscriptAdapter(
            openai_api_key="",
            anthropic_api_key="test-an-key",
            anthropic_model="provider-messages-model-v1",
            opener=fake_anthropic_opener,
        )
        self.assertEqual(an_adapter.active_backend, "anthropic")
        pq = an_adapter.translate_question("What SLA applies to svc?", store=store)
        self.assertEqual(pq, PathQuery(root="svc", path=("sla",)))

        # Network failure falls back automatically to deterministic parser
        def failing_opener(req: Any, timeout: float = 0) -> Any:
            raise urllib.error.URLError("simulated offline environment")

        offline_adapter = TranscriptAdapter(
            openai_api_key="test-oa-key",
            opener=failing_opener,
            fallback_on_error=True,
        )
        fb_bundle = offline_adapter.extract_transcript("[verified] host.zone = eu-central-1")
        self.assertEqual(fb_bundle.backend, "deterministic")
        self.assertEqual(fb_bundle.facts[0].value, "eu-central-1")

    def test_cli_demo_and_transcript_modes(self) -> None:
        demo_buf = io.StringIO()
        with contextlib.redirect_stdout(demo_buf):
            rc = cli_main(["--demo", "--json"])
        self.assertEqual(rc, 0)
        demo_payload = json.loads(demo_buf.getvalue())
        self.assertEqual(demo_payload["mode"], "demo")
        self.assertEqual(len(demo_payload["scenarios"]), 4)

        inline_transcript = (
            "[note] app.region = us-east\n"
            "[note] app.region = us-west\n"
            "RULE app.region -> app.country: us-east => US, us-west => US\n"
        )
        run_buf = io.StringIO()
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "", "ANTHROPIC_API_KEY": ""}, clear=False):
            with contextlib.redirect_stdout(run_buf):
                rc2 = cli_main(
                    [
                        "--transcript",
                        inline_transcript,
                        "--query",
                        "app.region",
                        "--query",
                        "What is app's country?",
                        "--show-repairs",
                        "--json",
                    ]
                )
        self.assertEqual(rc2, 0)
        run_payload = json.loads(run_buf.getvalue())
        self.assertEqual(len(run_payload["repairs"]), 2)
        self.assertEqual(run_payload["queries"][0]["result"]["status"], "UNDETERMINED")
        self.assertEqual(run_payload["queries"][1]["result"]["status"], "CERTAIN")
        self.assertEqual(run_payload["queries"][1]["result"]["value"], "US")


if __name__ == "__main__":
    unittest.main()
