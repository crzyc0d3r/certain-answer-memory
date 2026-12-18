"""CLI entry point for `python -m use_cases`."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Sequence

from . import USE_CASE_MODULES, run_all_use_cases


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="use_cases",
        description="Run practical operational use cases powered by certain_answer_memory.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON output.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic PRNG seed (default: 42).",
    )
    parser.add_argument(
        "--case",
        type=str,
        default=None,
        choices=[mod.SLUG for mod in USE_CASE_MODULES],
        help="Optional single use-case slug to run (default: run all).",
    )
    return parser


def _print_human(payload: dict[str, list[dict[str, Any]]]) -> None:
    print("certain-answer-memory :: Practical Operational Use Cases")
    print("=" * 64)
    for idx, entry in enumerate(payload["use_cases"], start=1):
        print(f"\n[{idx}] {entry['title']} ({entry['slug']})")
        print(f"    {entry['summary']}")
        print("    Metrics:")
        for key, value in entry["metrics"].items():
            print(f"      - {key}: {value}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.case is not None:
        matched = [m for m in USE_CASE_MODULES if m.SLUG == args.case]
        payload: dict[str, list[dict[str, Any]]] = {
            "use_cases": [matched[0].run_use_case(seed=args.seed)]
        }
    else:
        payload = run_all_use_cases(seed=args.seed)

    if args.as_json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        _print_human(payload)
    return 0


if __name__ == "__main__":
    sys.exit(main())
