"""Command-line interface for Consistent Query Answering Memory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Sequence

from .llm_adapter import TranscriptAdapter
from .query import CertainResult, PathQuery, evaluate_query
from .repairs import generate_preferred_repairs
from .store import MemoryStore


def _run_demo_scenarios() -> dict[str, Any]:
    """Execute four canonical scenarios demonstrating partial-order certain-answer memory."""
    scenarios: list[dict[str, Any]] = []

    # Scenario 1: Conflicting undated claims at equal trust -> UNDETERMINED abstention
    s1 = MemoryStore()
    s1.add_fact("service.primary_region", "us-east-1", trust=1, source="runbook_note_a")
    s1.add_fact("service.primary_region", "eu-west-1", trust=1, source="runbook_note_b")
    res1 = evaluate_query(s1, "service.primary_region")
    scenarios.append(
        {
            "id": "undated_conflict_abstention",
            "title": "Equal-Trust Undated Conflict (Principled Abstention)",
            "query": "service.primary_region",
            "result": res1.to_dict(),
        }
    )

    # Scenario 2: Trust dominance + recency at equal trust + multi-hop rooted path query
    s2 = MemoryStore()
    s2.add_fact("alice.team", "legacy", trust=0, source="rumor_chat")
    s2.add_fact("alice.team", "infra", trust=2, valid_time="2026-02-01", source="hr_sync")
    s2.add_fact("alice.team", "platform", trust=2, valid_time="2026-04-15", source="hr_sync")
    s2.add_fact("platform.lead", "dana", trust=2, valid_time="2026-03-01", source="org_chart")
    s2.add_fact("dana.office", "zurich", trust=3, source="badge_registry")
    res2 = evaluate_query(s2, "alice.team.lead.office")
    scenarios.append(
        {
            "id": "trust_and_multihop_resolution",
            "title": "Trust Dominance, Recency Tie-Break, and 3-Hop Rooted Path Query",
            "query": "alice.team.lead.office",
            "result": res2.to_dict(),
        }
    )

    # Scenario 3: Versioned deletions (incomparable undated deletion vs dominant high-trust deletion)
    s3 = MemoryStore()
    s3.add_fact("alice.pager", "+41-555-0100", trust=2, valid_time=10, source="oncall_sheet")
    s3.add_deletion("alice.pager", trust=2, valid_time=None, source="undated_cleanup_note")
    res3_incomp = evaluate_query(s3, "alice.pager")

    s3.add_deletion("alice.pager", trust=3, valid_time=12, source="security_audit")
    res3_dom = evaluate_query(s3, "alice.pager")
    scenarios.append(
        {
            "id": "versioned_deletions",
            "title": "Versioned Deletions Under Partial Priority Order",
            "before_override": {
                "query": "alice.pager",
                "result": res3_incomp.to_dict(),
            },
            "after_high_trust_deletion": {
                "query": "alice.pager",
                "result": res3_dom.to_dict(),
            },
        }
    )

    # Scenario 4: Chained dependencies (divergent intermediate hop, convergent downstream hop)
    s4 = MemoryStore()
    s4.add_fact("cluster.node", "node-eu-a", trust=2, source="probe_1")
    s4.add_fact("cluster.node", "node-eu-b", trust=2, source="probe_2")
    s4.add_rule(
        "cluster.node",
        "cluster.rack",
        mapping={"node-eu-a": "rack-1", "node-eu-b": "rack-2"},
        name="node_to_rack",
    )
    s4.add_rule(
        "cluster.rack",
        "cluster.jurisdiction",
        mapping={"rack-1": "EU-GDPR", "rack-2": "EU-GDPR", "rack-9": "US-CLOUD"},
        name="rack_to_jurisdiction",
    )
    res4_rack = evaluate_query(s4, "cluster.rack")
    res4_jur = evaluate_query(s4, "cluster.jurisdiction")
    scenarios.append(
        {
            "id": "chained_dependency_propagation",
            "title": "Chained Dependencies: Divergent Rack vs Convergent Jurisdiction",
            "divergent_hop": {
                "query": "cluster.rack",
                "result": res4_rack.to_dict(),
            },
            "convergent_hop": {
                "query": "cluster.jurisdiction",
                "result": res4_jur.to_dict(),
            },
        }
    )

    return {"mode": "demo", "scenarios": scenarios}


def _format_result_lines(query_label: str, result_dict: dict[str, Any], indent: str = "  ") -> list[str]:
    lines = [
        f"{indent}Query   : {query_label}",
        f"{indent}Status  : {result_dict['status']}",
        f"{indent}Value   : {result_dict['value']!r}",
        f"{indent}Repairs : {result_dict['repair_count']}",
    ]
    witnesses = result_dict.get("witnesses", [])
    if witnesses:
        lines.append(f"{indent}Minimal Conflict Witnesses ({len(witnesses)}):")
        for idx, wit in enumerate(witnesses, start=1):
            lines.append(
                f"{indent}  [{idx}] candidate={wit['candidate_value']!r} "
                f"divergence_key={wit['divergence_key']} ({wit['repair_id']})"
            )
            for fact in wit["facts"]:
                lines.append(
                    f"{indent}      - {fact['kind']} {fact['key']}={fact['value']!r} "
                    f"(trust={fact['trust']}, valid_time={fact['valid_time']}, id={fact['version_id']})"
                )
    return lines


def _print_demo_human(report: dict[str, Any]) -> None:
    print("Consistent Query Answering Memory Under Partial Evidence Orders")
    print("=" * 66)
    for idx, sc in enumerate(report["scenarios"], start=1):
        print(f"\n[{idx}] {sc['title']}")
        if "result" in sc:
            for line in _format_result_lines(sc["query"], sc["result"]):
                print(line)
        elif "before_override" in sc:
            print("  -- Undated equal-trust deletion vs dated fact --")
            for line in _format_result_lines(
                sc["before_override"]["query"],
                sc["before_override"]["result"],
                indent="    ",
            ):
                print(line)
            print("  -- After higher-trust deletion override --")
            for line in _format_result_lines(
                sc["after_high_trust_deletion"]["query"],
                sc["after_high_trust_deletion"]["result"],
                indent="    ",
            ):
                print(line)
        elif "divergent_hop" in sc:
            print("  -- Intermediate hop (divergent across preferred repairs) --")
            for line in _format_result_lines(
                sc["divergent_hop"]["query"],
                sc["divergent_hop"]["result"],
                indent="    ",
            ):
                print(line)
            print("  -- Downstream hop (convergent across all preferred repairs) --")
            for line in _format_result_lines(
                sc["convergent_hop"]["query"],
                sc["convergent_hop"]["result"],
                indent="    ",
            ):
                print(line)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="certain_answer_memory",
        description=(
            "Versioned key-constraint memory store with partial priority ordering, "
            "dependency derivation rules, and preferred-repair certain-answer evaluation."
        ),
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run built-in demonstration scenarios (default when no --transcript is supplied).",
    )
    parser.add_argument(
        "--transcript",
        type=str,
        default=None,
        help="Path to a transcript text file (or inline transcript text) to ingest.",
    )
    parser.add_argument(
        "--query",
        "-q",
        action="append",
        default=[],
        help="Rooted path query or natural-language question to evaluate (repeatable).",
    )
    parser.add_argument(
        "--show-repairs",
        action="store_true",
        help="Include materialized maximal preferred repairs in the output.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON output.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.demo or args.transcript is None:
        report = _run_demo_scenarios()
        if args.as_json:
            print(json.dumps(report, indent=2, sort_keys=True))
        else:
            _print_demo_human(report)
        return 0

    transcript_arg = args.transcript
    is_existing_file = False
    if "\n" not in transcript_arg and "\r" not in transcript_arg:
        try:
            is_existing_file = Path(transcript_arg).is_file()
        except OSError:
            is_existing_file = False
    if is_existing_file:
        transcript_text = Path(transcript_arg).read_text(encoding="utf-8")
    else:
        transcript_text = transcript_arg

    store = MemoryStore()
    adapter = TranscriptAdapter()
    bundle = adapter.ingest_transcript(store, transcript_text)

    queries_out: list[dict[str, Any]] = []
    for raw_q in args.query:
        pq: PathQuery = adapter.translate_question(raw_q, store=store)
        res: CertainResult = evaluate_query(store, pq)
        queries_out.append(
            {
                "input": raw_q,
                "path_query": pq.label,
                "result": res.to_dict(),
            }
        )

    payload: dict[str, Any] = {
        "backend": bundle.backend,
        "ingested": {
            "facts": len(bundle.facts),
            "deletions": len(bundle.deletions),
            "rules": len(bundle.rules),
        },
        "queries": queries_out,
    }

    if args.show_repairs:
        repairs = generate_preferred_repairs(store)
        payload["repairs"] = [
            {"repair_id": r.repair_id, "state": r.as_dict()}
            for r in repairs
        ]

    if args.as_json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(
            f"Ingested transcript via '{bundle.backend}' backend: "
            f"{len(bundle.facts)} facts, {len(bundle.deletions)} deletions, {len(bundle.rules)} rules."
        )
        if args.show_repairs:
            for idx, r_info in enumerate(payload["repairs"], start=1):
                print(f"  Repair [{idx}] ({r_info['repair_id']}): {r_info['state']}")
        for q_entry in queries_out:
            print()
            for line in _format_result_lines(
                f"{q_entry['input']} -> {q_entry['path_query']}",
                q_entry["result"],
            ):
                print(line)

    return 0


if __name__ == "__main__":
    sys.exit(main())
