"""Decoupled verification routing, deterministic checks, evidence gating, and rollup."""

from tracejudge.verifiers.aggregator import VerdictAggregator
from tracejudge.verifiers.checks import (
    CheckOutcome,
    DeterministicCheckFn,
    DeterministicCheckRegistry,
    default_check_registry,
)
from tracejudge.verifiers.policy import EvidencePolicy, PolicyHookFn
from tracejudge.verifiers.router import RoutingRuleFn, VerificationPlan, VerificationRouter

__all__ = [
    "CheckOutcome",
    "DeterministicCheckFn",
    "DeterministicCheckRegistry",
    "EvidencePolicy",
    "PolicyHookFn",
    "RoutingRuleFn",
    "VerdictAggregator",
    "VerificationPlan",
    "VerificationRouter",
    "default_check_registry",
]
