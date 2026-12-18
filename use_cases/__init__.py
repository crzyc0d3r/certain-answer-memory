"""Practical operational use cases demonstrating certain_answer_memory."""

from __future__ import annotations

from typing import Any

from . import deployment_reconciliation, entitlement_audit, incident_escalation
from .deployment_reconciliation import (
    build_deployment_scenario,
    reconcile_deployments,
)
from .entitlement_audit import (
    build_entitlement_scenario,
    run_entitlement_audit,
)
from .incident_escalation import (
    build_incident_scenario,
    evaluate_incident_routing,
)

USE_CASE_MODULES = (
    incident_escalation,
    entitlement_audit,
    deployment_reconciliation,
)


def run_all_use_cases(*, seed: int = 42) -> dict[str, list[dict[str, Any]]]:
    """Execute all practical use cases deterministically under `seed`."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer.")
    return {
        "use_cases": [module.run_use_case(seed=seed) for module in USE_CASE_MODULES]
    }


__all__ = [
    "USE_CASE_MODULES",
    "build_deployment_scenario",
    "build_entitlement_scenario",
    "build_incident_scenario",
    "deployment_reconciliation",
    "entitlement_audit",
    "evaluate_incident_routing",
    "incident_escalation",
    "reconcile_deployments",
    "run_all_use_cases",
    "run_entitlement_audit",
]
