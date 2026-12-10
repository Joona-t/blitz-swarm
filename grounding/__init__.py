"""Read-only research grounding, Evidence Store, and post-synthesis audit (v0.5).

Zero external dependencies — standard library only. Works identically across
every Blitz-Swarm backend (CLI harnesses, ACP, Ollama, vLLM/OpenAI-HTTP)
because the harness executes read-only queries and injects fenced verified
excerpts rather than granting shell or unrestricted tool access to agents.
"""

from grounding.evidence import ClaimEvidence, EvidenceStore, SourceRecord
from grounding.pipeline import (
    SEARCH_PLAN_SCHEMA,
    heuristic_search_queries,
    plan_and_retrieve,
    verify_agent_output_grounding,
)
from grounding.post_audit import PostAuditReport, audit_synthesis, format_post_audit_appendix
from grounding.providers import (
    BUILTIN_PROVIDERS,
    GroundingEngine,
    GroundingStats,
    html_to_text,
    is_safe_public_url,
    safe_http_fetch,
)

__all__ = [
    "BUILTIN_PROVIDERS",
    "ClaimEvidence",
    "EvidenceStore",
    "GroundingEngine",
    "GroundingStats",
    "PostAuditReport",
    "SEARCH_PLAN_SCHEMA",
    "SourceRecord",
    "audit_synthesis",
    "format_post_audit_appendix",
    "heuristic_search_queries",
    "html_to_text",
    "is_safe_public_url",
    "plan_and_retrieve",
    "safe_http_fetch",
    "verify_agent_output_grounding",
]
