"""Agentic Synchronisation kernel for Blitz-Swarm v0.6.1.

Provides:
  - `SyncBlackboard`, CRDT `ClaimGraph`, Airlock quarantine & Public/Private spaces (`sync.state`)
  - Bounded async concurrency admission control (`sync.concurrency`)
  - 2026 MAS diagnostics: Effective Diversity (N_eff) & Evidence Alignment (`sync.metrics`)
  - Live "No Waves" reactive swarm engine (`sync.engine.run_sync_swarm`)
  - Reactive DAG + contract sharing for Mythos (`sync.mythos_sync`)
"""

from sync.concurrency import DEFAULT_CONCURRENCY_CAP, bounded_gather, resolve_max_concurrency
from sync.engine import SyncRunSummary, run_sync_swarm
from sync.metrics import (
    AlignmentReport,
    DiversityReport,
    compute_effective_diversity,
    compute_evidence_alignment,
)
from sync.mythos_sync import (
    extract_interface_signatures,
    run_executors_synchronized,
    sanitize_dependencies,
)
from sync.state import (
    AgentState,
    Challenge,
    ClaimGraph,
    ClaimNode,
    ClaimStatus,
    EventKind,
    InterfaceContract,
    SyncBlackboard,
    SyncEvent,
    challenge_id_for,
    claim_id_for,
)

__all__ = [
    "AgentState",
    "AlignmentReport",
    "Challenge",
    "ClaimGraph",
    "ClaimNode",
    "ClaimStatus",
    "DEFAULT_CONCURRENCY_CAP",
    "DiversityReport",
    "EventKind",
    "InterfaceContract",
    "SyncBlackboard",
    "SyncEvent",
    "SyncRunSummary",
    "bounded_gather",
    "challenge_id_for",
    "claim_id_for",
    "compute_effective_diversity",
    "compute_evidence_alignment",
    "extract_interface_signatures",
    "resolve_max_concurrency",
    "run_executors_synchronized",
    "run_sync_swarm",
    "sanitize_dependencies",
]
