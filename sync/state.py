"""CRDT Shared Belief Graph & Reactive Event Bus for Blitz-Swarm v0.6.

Brings the original "No waves / All agents live / Shared live blackboard"
vision to life with deterministic, conflict-free distributed-systems semantics:

  1. Monotonic logical revision clock (`revision`) + typed append-only event log.
  2. Zero-polling reactive wakeups via `asyncio.Condition` (`wait_for_events`).
  3. CRDT-safe `ClaimGraph`: concurrent writes from parallel agents merge
     commutatively, associatively, and idempotently (no lost updates).
  4. Shared `InterfaceContract` registry for mid-flight Mythos executor sync.
  5. Optional Redis stream/hash mirroring when a Redis Blackboard is attached.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Literal

from context import fence_agent_output

EventKind = Literal[
    "claim_proposed",
    "claim_endorsed",
    "claim_challenged",
    "claim_verified",
    "claim_retracted",
    "evidence_bound",
    "interface_published",
    "vote_cast",
    "crux_opened",
    "crux_resolved",
    "agent_state",
    "convergence_signal",
    "shutdown",
]

ClaimStatus = Literal["proposed", "verified", "disputed", "retracted"]
AgentState = Literal["idle", "working", "waiting", "done", "errored"]

_NORM_RE = re.compile(r"[^a-z0-9]+")


def claim_id_for(text: str) -> str:
    """Deterministic content-addressed claim ID so parallel agents finding
    the same fact converge onto one ClaimNode instead of duplicating."""
    norm = _NORM_RE.sub(" ", (text or "").lower()).strip()
    digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:12]
    return f"cl_{digest}"


def challenge_id_for(claim_id: str, challenger_id: str, reason: str) -> str:
    norm = _NORM_RE.sub(" ", (reason or "").lower()).strip()
    raw = f"{claim_id}|{challenger_id}|{norm}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:10]
    return f"ch_{digest}"


@dataclass(frozen=True, slots=True)
class SyncEvent:
    """One immutable state transition on the synchronized blackboard."""

    rev: int
    ts: float
    kind: EventKind
    agent_id: str
    payload: dict[str, Any] = field(default_factory=dict)
    target_agent: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "rev": self.rev,
            "ts": round(self.ts, 4),
            "kind": self.kind,
            "agent_id": self.agent_id,
            "target_agent": self.target_agent,
            "payload": self.payload,
        }


@dataclass(slots=True)
class Challenge:
    """Monotonic challenge record attached to a ClaimNode (CRDT element)."""

    challenge_id: str
    claim_id: str
    challenger_id: str
    reason: str
    opened_at_rev: int
    suggested_query: str = ""
    resolved_at_rev: int | None = None
    resolved_by: str = ""
    resolution: str = ""

    @property
    def is_open(self) -> bool:
        return self.resolved_at_rev is None

    def merge(self, other: "Challenge") -> "Challenge":
        """Commutative, associative, idempotent merge: resolution dominates open."""
        if self.challenge_id != other.challenge_id:
            raise ValueError(f"Cannot merge distinct challenges {self.challenge_id} vs {other.challenge_id}")
        opened = min(self.opened_at_rev, other.opened_at_rev)
        # Earliest resolution wins deterministically so merge(a, b) == merge(b, a).
        candidates = [c for c in (self, other) if c.resolved_at_rev is not None]
        if candidates:
            winner = min(candidates, key=lambda c: (c.resolved_at_rev, c.resolved_by, c.resolution))
            res_rev = winner.resolved_at_rev
            res_by = winner.resolved_by
            res_txt = winner.resolution
        else:
            res_rev = None
            res_by = ""
            res_txt = ""
        query = self.suggested_query if len(self.suggested_query) >= len(other.suggested_query) else other.suggested_query
        reason = self.reason if len(self.reason) >= len(other.reason) else other.reason
        return Challenge(
            challenge_id=self.challenge_id,
            claim_id=self.claim_id,
            challenger_id=min(self.challenger_id, other.challenger_id),
            reason=reason,
            opened_at_rev=opened,
            suggested_query=query,
            resolved_at_rev=res_rev,
            resolved_by=res_by,
            resolution=res_txt,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "challenge_id": self.challenge_id,
            "claim_id": self.claim_id,
            "challenger_id": self.challenger_id,
            "reason": self.reason,
            "suggested_query": self.suggested_query,
            "opened_at_rev": self.opened_at_rev,
            "resolved_at_rev": self.resolved_at_rev,
            "resolved_by": self.resolved_by,
            "resolution": self.resolution,
            "open": self.is_open,
        }


@dataclass(slots=True)
class ClaimNode:
    """CRDT shared belief unit.

    All fields are join-semilattices so concurrent agent writes never clobber:
      - supporters: map[agent_id -> max confidence]
      - evidence_ids: G-Set of verified [S#] handles
      - parent_claim_ids: G-Set of causal ancestor claim IDs
      - challenges: map[challenge_id -> Challenge] merged monotonically
      - retracted_by: G-Set of agents that retracted this claim
    """

    claim_id: str
    text: str
    author_id: str
    first_rev: int
    last_rev: int
    supporters: dict[str, float] = field(default_factory=dict)
    evidence_ids: set[str] = field(default_factory=set)
    parent_claim_ids: set[str] = field(default_factory=set)
    challenges: dict[str, Challenge] = field(default_factory=dict)
    retracted_by: set[str] = field(default_factory=set)
    verified_by: set[str] = field(default_factory=set)

    @property
    def open_challenges(self) -> list[Challenge]:
        return [c for c in self.challenges.values() if c.is_open]

    @property
    def status(self) -> ClaimStatus:
        """Derived deterministically from CRDT state (illegal states unrepresentable)."""
        independent_verified = any(
            aid != self.author_id and aid not in self.retracted_by
            for aid in self.supporters
        ) and bool(self.evidence_ids)
        if self.author_id in self.retracted_by and not independent_verified:
            return "retracted"
        if self.open_challenges:
            return "disputed"
        if self.evidence_ids or self.verified_by or len(self.supporters) >= 2:
            return "verified"
        return "proposed"

    @property
    def confidence(self) -> float:
        active = [
            conf for aid, conf in self.supporters.items()
            if aid not in self.retracted_by
        ]
        if not active:
            return 0.0
        base = sum(active) / len(active)
        if self.evidence_ids:
            base = min(1.0, base + 0.1)
        if self.open_challenges:
            base = max(0.0, base - 0.25)
        return round(base, 4)

    def merge(self, other: "ClaimNode") -> "ClaimNode":
        """Commutative, associative, idempotent CRDT join."""
        if self.claim_id != other.claim_id:
            raise ValueError(f"Cannot merge distinct claims {self.claim_id} vs {other.claim_id}")
        # Earliest author/text wins deterministically (tie-break lexicographically).
        first_node = min((self, other), key=lambda n: (n.first_rev, n.author_id, n.text))
        supporters: dict[str, float] = dict(self.supporters)
        for aid, conf in other.supporters.items():
            supporters[aid] = max(supporters.get(aid, 0.0), float(conf))
        challenges: dict[str, Challenge] = dict(self.challenges)
        for cid, ch in other.challenges.items():
            if cid in challenges:
                challenges[cid] = challenges[cid].merge(ch)
            else:
                challenges[cid] = ch
        return ClaimNode(
            claim_id=self.claim_id,
            text=first_node.text,
            author_id=first_node.author_id,
            first_rev=min(self.first_rev, other.first_rev),
            last_rev=max(self.last_rev, other.last_rev),
            supporters=supporters,
            evidence_ids=set(self.evidence_ids) | set(other.evidence_ids),
            parent_claim_ids=set(self.parent_claim_ids) | set(other.parent_claim_ids),
            challenges=challenges,
            retracted_by=set(self.retracted_by) | set(other.retracted_by),
            verified_by=set(self.verified_by) | set(other.verified_by),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim_id": self.claim_id,
            "text": self.text,
            "author_id": self.author_id,
            "status": self.status,
            "confidence": self.confidence,
            "first_rev": self.first_rev,
            "last_rev": self.last_rev,
            "supporters": dict(sorted(self.supporters.items())),
            "evidence_ids": sorted(self.evidence_ids),
            "parent_claim_ids": sorted(self.parent_claim_ids),
            "verified_by": sorted(self.verified_by),
            "retracted_by": sorted(self.retracted_by),
            "challenges": [c.to_dict() for c in sorted(self.challenges.values(), key=lambda x: x.opened_at_rev)],
        }


@dataclass(slots=True)
class InterfaceContract:
    """Published artifact interface/signature shared between Mythos executors."""

    spec_id: str
    agent_id: str
    name: str
    signature: str
    summary: str
    rev: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "spec_id": self.spec_id,
            "agent_id": self.agent_id,
            "name": self.name,
            "signature": self.signature,
            "summary": self.summary,
            "rev": self.rev,
        }


class ClaimGraph:
    """CRDT collection of ClaimNodes supporting conflict-free merge."""

    def __init__(self, claims: dict[str, ClaimNode] | None = None) -> None:
        self.claims: dict[str, ClaimNode] = dict(claims or {})

    def upsert(self, node: ClaimNode) -> ClaimNode:
        if node.claim_id in self.claims:
            merged = self.claims[node.claim_id].merge(node)
        else:
            merged = node
        self.claims[node.claim_id] = merged
        return merged

    def merge(self, other: "ClaimGraph") -> "ClaimGraph":
        out = ClaimGraph()
        for cid in sorted(set(self.claims) | set(other.claims)):
            a = self.claims.get(cid)
            b = other.claims.get(cid)
            if a is not None and b is not None:
                out.claims[cid] = a.merge(b)
            elif a is not None:
                out.claims[cid] = a
            elif b is not None:
                out.claims[cid] = b
        return out

    def open_challenges(self) -> list[Challenge]:
        out: list[Challenge] = []
        for c in self.claims.values():
            if c.status != "retracted":
                out.extend(c.open_challenges)
        out.sort(key=lambda ch: (ch.opened_at_rev, ch.challenge_id))
        return out

    def by_status(self, status: ClaimStatus) -> list[ClaimNode]:
        return [
            c for c in sorted(self.claims.values(), key=lambda n: (n.first_rev, n.claim_id))
            if c.status == status
        ]

    def summary_counts(self) -> dict[str, int]:
        counts = {"proposed": 0, "verified": 0, "disputed": 0, "retracted": 0}
        for c in self.claims.values():
            counts[c.status] += 1
        counts["total"] = len(self.claims)
        counts["open_challenges"] = len(self.open_challenges())
        return counts

    def to_dict(self) -> dict[str, Any]:
        return {
            "counts": self.summary_counts(),
            "claims": [
                c.to_dict() for c in sorted(self.claims.values(), key=lambda n: (n.first_rev, n.claim_id))
            ],
        }


class SyncBlackboard:
    """Live reactive synchronized blackboard with CRDT belief state.

    All mutations increment a monotonic logical clock (`revision`), append a
    typed `SyncEvent`, and notify waiting async subscribers immediately with
    zero polling overhead.
    """

    def __init__(self, topic: str, *, redis_blackboard=None) -> None:
        self.topic = topic
        self.started_at = time.time()
        self.revision: int = 0
        self.events: list[SyncEvent] = []
        self.graph = ClaimGraph()
        self.interfaces: dict[str, list[InterfaceContract]] = {}
        self.votes: dict[str, dict[str, Any]] = {}
        self.agent_states: dict[str, AgentState] = {}
        self.agent_outputs: dict[str, list[dict[str, Any]]] = {}
        self.last_claim_rev: int = 0
        self.shutdown_reason: str | None = None
        self._redis = redis_blackboard
        self._cond: asyncio.Condition | None = None
        self._cond_loop: asyncio.AbstractEventLoop | None = None

    def _condition(self) -> asyncio.Condition:
        loop = asyncio.get_running_loop()
        if self._cond is None or self._cond_loop is not loop:
            self._cond = asyncio.Condition()
            self._cond_loop = loop
        return self._cond

    async def _emit(
        self,
        kind: EventKind,
        agent_id: str,
        payload: dict[str, Any],
        *,
        target_agent: str | None = None,
    ) -> SyncEvent:
        cond = self._condition()
        async with cond:
            self.revision += 1
            ev = SyncEvent(
                rev=self.revision,
                ts=time.time(),
                kind=kind,
                agent_id=agent_id,
                payload=dict(payload),
                target_agent=target_agent,
            )
            self.events.append(ev)
            self._mirror_redis(ev)
            cond.notify_all()
            return ev

    def _mirror_redis(self, ev: SyncEvent) -> None:
        """Best-effort mirror to Redis stream when a live Redis Blackboard is attached."""
        if self._redis is None or not hasattr(self._redis, "redis"):
            return
        try:
            stream_key = self._redis._k("sync_events")
            self._redis.redis.xadd(stream_key, {
                "rev": str(ev.rev),
                "kind": ev.kind,
                "agent_id": ev.agent_id,
                "target_agent": ev.target_agent or "",
                "payload": json.dumps(ev.payload, default=str)[:2000],
            })
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Belief & coordination mutations
    # ------------------------------------------------------------------

    async def set_agent_state(self, agent_id: str, state: AgentState) -> SyncEvent:
        self.agent_states[agent_id] = state
        if self._redis is not None and hasattr(self._redis, "set_agent_status"):
            try:
                self._redis.set_agent_status(agent_id, state)
            except Exception:
                pass
        return await self._emit("agent_state", agent_id, {"state": state})

    async def record_agent_output(self, agent_id: str, output: dict[str, Any]) -> None:
        self.agent_outputs.setdefault(agent_id, []).append(json.loads(json.dumps(output, default=str)))

    async def propose_claim(
        self,
        agent_id: str,
        text: str,
        *,
        confidence: float = 0.7,
        evidence_ids: list[str] | set[str] | tuple[str, ...] = (),
        parent_claim_ids: list[str] | set[str] | tuple[str, ...] = (),
        claim_id: str | None = None,
    ) -> tuple[ClaimNode, SyncEvent]:
        clean = " ".join((text or "").split()).strip()
        cid = claim_id or claim_id_for(clean)
        next_rev = self.revision + 1
        node = ClaimNode(
            claim_id=cid,
            text=clean,
            author_id=agent_id,
            first_rev=next_rev,
            last_rev=next_rev,
            supporters={agent_id: max(0.0, min(1.0, float(confidence)))},
            evidence_ids=set(evidence_ids),
            parent_claim_ids=set(parent_claim_ids),
        )
        existed = cid in self.graph.claims
        merged = self.graph.upsert(node)
        self.last_claim_rev = next_rev
        kind: EventKind = "claim_endorsed" if existed else "claim_proposed"
        ev = await self._emit(
            kind,
            agent_id,
            {
                "claim_id": merged.claim_id,
                "text": merged.text[:300],
                "status": merged.status,
                "evidence_ids": sorted(merged.evidence_ids),
                "confidence": merged.confidence,
            },
        )
        return merged, ev

    async def verify_claim(
        self,
        verifier_id: str,
        claim_id: str,
        *,
        evidence_ids: list[str] | set[str] | tuple[str, ...] = (),
        note: str = "",
    ) -> tuple[ClaimNode | None, SyncEvent]:
        existing = self.graph.claims.get(claim_id)
        if existing is None:
            ev = await self._emit(
                "claim_verified",
                verifier_id,
                {"claim_id": claim_id, "missing": True, "note": note},
            )
            return None, ev
        next_rev = self.revision + 1
        patch = ClaimNode(
            claim_id=existing.claim_id,
            text=existing.text,
            author_id=existing.author_id,
            first_rev=existing.first_rev,
            last_rev=next_rev,
            evidence_ids=set(evidence_ids),
            verified_by={verifier_id},
        )
        merged = self.graph.upsert(patch)
        ev = await self._emit(
            "claim_verified",
            verifier_id,
            {
                "claim_id": merged.claim_id,
                "status": merged.status,
                "evidence_ids": sorted(merged.evidence_ids),
                "note": note[:300],
            },
        )
        return merged, ev

    async def challenge_claim(
        self,
        challenger_id: str,
        claim_id: str,
        reason: str,
        *,
        suggested_query: str = "",
    ) -> tuple[Challenge | None, SyncEvent]:
        existing = self.graph.claims.get(claim_id)
        if existing is None:
            ev = await self._emit(
                "claim_challenged",
                challenger_id,
                {"claim_id": claim_id, "reason": reason[:300], "missing": True},
            )
            return None, ev
        next_rev = self.revision + 1
        chid = challenge_id_for(claim_id, challenger_id, reason)
        ch = Challenge(
            challenge_id=chid,
            claim_id=claim_id,
            challenger_id=challenger_id,
            reason=reason.strip()[:400],
            opened_at_rev=next_rev,
            suggested_query=suggested_query.strip()[:200],
        )
        patch = ClaimNode(
            claim_id=existing.claim_id,
            text=existing.text,
            author_id=existing.author_id,
            first_rev=existing.first_rev,
            last_rev=next_rev,
            challenges={chid: ch},
        )
        merged = self.graph.upsert(patch)
        ev = await self._emit(
            "claim_challenged",
            challenger_id,
            {
                "claim_id": claim_id,
                "challenge_id": chid,
                "reason": ch.reason,
                "suggested_query": ch.suggested_query,
                "status": merged.status,
            },
            target_agent=existing.author_id,
        )
        return merged.challenges[chid], ev

    async def resolve_challenge(
        self,
        agent_id: str,
        claim_id: str,
        challenge_id: str,
        resolution: str,
        *,
        evidence_ids: list[str] | set[str] | tuple[str, ...] = (),
        updated_text: str | None = None,
    ) -> tuple[ClaimNode | None, SyncEvent]:
        existing = self.graph.claims.get(claim_id)
        if existing is None or challenge_id not in existing.challenges:
            ev = await self._emit(
                "crux_resolved",
                agent_id,
                {"claim_id": claim_id, "challenge_id": challenge_id, "missing": True},
            )
            return None, ev
        next_rev = self.revision + 1
        ch = existing.challenges[challenge_id]
        resolved_ch = Challenge(
            challenge_id=ch.challenge_id,
            claim_id=ch.claim_id,
            challenger_id=ch.challenger_id,
            reason=ch.reason,
            opened_at_rev=ch.opened_at_rev,
            suggested_query=ch.suggested_query,
            resolved_at_rev=next_rev,
            resolved_by=agent_id,
            resolution=resolution.strip()[:400],
        )
        patch = ClaimNode(
            claim_id=existing.claim_id,
            text=existing.text,
            author_id=existing.author_id,
            first_rev=existing.first_rev,
            last_rev=next_rev,
            evidence_ids=set(evidence_ids),
            challenges={challenge_id: resolved_ch},
        )
        merged = self.graph.upsert(patch)
        if updated_text and updated_text.strip():
            merged.text = " ".join(updated_text.split()).strip()
        self.last_claim_rev = next_rev
        ev = await self._emit(
            "crux_resolved",
            agent_id,
            {
                "claim_id": claim_id,
                "challenge_id": challenge_id,
                "resolution": resolved_ch.resolution,
                "evidence_ids": sorted(merged.evidence_ids),
                "status": merged.status,
            },
            target_agent=ch.challenger_id,
        )
        return merged, ev

    async def retract_claim(
        self,
        agent_id: str,
        claim_id: str,
        reason: str = "",
    ) -> tuple[ClaimNode | None, SyncEvent]:
        existing = self.graph.claims.get(claim_id)
        if existing is None:
            ev = await self._emit("claim_retracted", agent_id, {"claim_id": claim_id, "missing": True})
            return None, ev
        next_rev = self.revision + 1
        resolved_challenges = {
            cid: Challenge(
                challenge_id=c.challenge_id,
                claim_id=c.claim_id,
                challenger_id=c.challenger_id,
                reason=c.reason,
                opened_at_rev=c.opened_at_rev,
                suggested_query=c.suggested_query,
                resolved_at_rev=c.resolved_at_rev or next_rev,
                resolved_by=c.resolved_by or agent_id,
                resolution=c.resolution or f"Retracted: {reason[:200]}",
            )
            for cid, c in existing.challenges.items()
        }
        patch = ClaimNode(
            claim_id=existing.claim_id,
            text=existing.text,
            author_id=existing.author_id,
            first_rev=existing.first_rev,
            last_rev=next_rev,
            challenges=resolved_challenges,
            retracted_by={agent_id},
        )
        merged = self.graph.upsert(patch)
        self.last_claim_rev = next_rev
        ev = await self._emit(
            "claim_retracted",
            agent_id,
            {"claim_id": claim_id, "reason": reason[:300], "status": merged.status},
        )
        return merged, ev

    async def publish_interface(
        self,
        agent_id: str,
        spec_id: str,
        name: str,
        signature: str,
        summary: str = "",
    ) -> tuple[InterfaceContract, SyncEvent]:
        next_rev = self.revision + 1
        contract = InterfaceContract(
            spec_id=spec_id,
            agent_id=agent_id,
            name=name.strip(),
            signature=signature.strip(),
            summary=summary.strip()[:400],
            rev=next_rev,
        )
        self.interfaces.setdefault(spec_id, []).append(contract)
        ev = await self._emit("interface_published", agent_id, contract.to_dict())
        return contract, ev

    async def cast_vote(
        self,
        agent_id: str,
        role: str,
        vote: str,
        *,
        confidence: float = 0.0,
        notes: str = "",
        dissent: str = "",
        evaluated_rev: int | None = None,
    ) -> SyncEvent:
        rec = {
            "agent_id": agent_id,
            "role": role,
            "quality_vote": vote,
            "confidence": max(0.0, min(1.0, float(confidence))),
            "quality_notes": notes,
            "dissent": dissent,
            "evaluated_rev": evaluated_rev if evaluated_rev is not None else self.revision,
        }
        self.votes[agent_id] = rec
        return await self._emit("vote_cast", agent_id, rec)

    async def signal_shutdown(self, reason: str = "converged") -> SyncEvent:
        self.shutdown_reason = reason
        return await self._emit("shutdown", "coordinator", {"reason": reason})

    # ------------------------------------------------------------------
    # Reactive subscriptions & incremental context rendering
    # ------------------------------------------------------------------

    def delta_since(
        self,
        since_rev: int,
        *,
        kinds: set[EventKind] | None = None,
        target_agent: str | None = None,
    ) -> list[SyncEvent]:
        out: list[SyncEvent] = []
        for ev in self.events:
            if ev.rev <= since_rev:
                continue
            if kinds is not None and ev.kind not in kinds:
                continue
            if target_agent is not None and ev.target_agent is not None and ev.target_agent != target_agent:
                continue
            if target_agent is not None and ev.target_agent is None:
                continue
            out.append(ev)
        return out

    async def wait_for_events(
        self,
        since_rev: int,
        *,
        kinds: set[EventKind] | None = None,
        target_agent: str | None = None,
        timeout: float | None = None,
    ) -> tuple[int, list[SyncEvent]]:
        """Reactive zero-polling wait for matching events after `since_rev`.

        Returns `(latest_rev, matching_events)`. Always wakes immediately on
        `shutdown_reason` so coroutines exit cleanly without hanging.
        """
        cond = self._condition()
        deadline = (time.monotonic() + timeout) if timeout is not None else None
        async with cond:
            while True:
                matched = self.delta_since(since_rev, kinds=kinds, target_agent=target_agent)
                if matched or self.shutdown_reason is not None:
                    return self.revision, matched
                remaining: float | None = None
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return self.revision, []
                try:
                    await asyncio.wait_for(cond.wait(), timeout=remaining)
                except asyncio.TimeoutError:
                    matched = self.delta_since(since_rev, kinds=kinds, target_agent=target_agent)
                    return self.revision, matched

    def render_sync_context(
        self,
        *,
        for_role: str,
        agent_id: str,
        since_rev: int = 0,
        max_chars: int = 24000,
        blind_evaluators: bool = True,
    ) -> str:
        """Render fenced live belief-graph state + recent delta for an agent."""
        parts: list[str] = [
            f"## Live Synchronized Blackboard (rev={self.revision}, counts={self.graph.summary_counts()})",
            "",
        ]
        # 1. Open challenges first (highest priority for resolution & audit)
        disputed = self.graph.by_status("disputed")
        if disputed:
            parts.append("### Disputed Claims & Open Challenges")
            for c in disputed:
                ch_lines = "; ".join(
                    f"[{ch.challenge_id} by {ch.challenger_id}] {ch.reason}"
                    for ch in c.open_challenges
                )
                ev_str = " ".join(sorted(c.evidence_ids))
                body = f"[{c.claim_id} | author={c.author_id} | {ev_str}] {c.text}\nOpen challenges: {ch_lines}"
                parts.append(fence_agent_output(c.author_id, body))
            parts.append("")

        # 2. Verified claims
        verified = self.graph.by_status("verified")
        if verified:
            parts.append("### Verified Claims")
            for c in verified:
                ev_str = " ".join(sorted(c.evidence_ids))
                sup = ",".join(sorted(c.supporters))
                body = f"[{c.claim_id} | conf={c.confidence:.2f} | sup={sup} | {ev_str}] {c.text}"
                parts.append(fence_agent_output(c.author_id, body))
            parts.append("")

        # 3. Proposed claims awaiting verification
        proposed = self.graph.by_status("proposed")
        if proposed:
            parts.append("### Proposed Claims (Awaiting Verification)")
            for c in proposed:
                body = f"[{c.claim_id} | author={c.author_id} | conf={c.confidence:.2f}] {c.text}"
                parts.append(fence_agent_output(c.author_id, body))
            parts.append("")

        # 4. Published interfaces (for Mythos / multi-module sync)
        if self.interfaces:
            parts.append("### Published Module Interfaces")
            for spec_id, contracts in sorted(self.interfaces.items()):
                for ct in contracts:
                    body = f"[{spec_id}] {ct.name}: {ct.signature} — {ct.summary}"
                    parts.append(fence_agent_output(ct.agent_id, body))
            parts.append("")

        # 5. Peer evaluator votes (hidden from evaluators when blind_evaluators=True)
        is_eval = for_role in ("critic", "fact_checker", "quality_judge")
        if self.votes and not (blind_evaluators and is_eval):
            parts.append("### Current Evaluator Votes")
            for aid, v in sorted(self.votes.items()):
                if aid == agent_id:
                    continue
                note = (v.get("quality_notes") or "")[:300]
                parts.append(
                    fence_agent_output(aid, f"role={v.get('role')} vote={v.get('quality_vote')} conf={v.get('confidence'):.2f} | {note}")
                )
            parts.append("")

        # 6. Incremental delta summary
        delta = [e for e in self.events if e.rev > since_rev and e.kind != "agent_state"]
        if delta:
            parts.append(f"### Delta Events Since rev={since_rev} ({len(delta)} events)")
            for ev in delta[-12:]:
                if blind_evaluators and is_eval and ev.kind == "vote_cast" and ev.agent_id != agent_id:
                    continue
                parts.append(f"- rev {ev.rev}: `{ev.kind}` by `{ev.agent_id}` ({str(ev.payload)[:160]})")

        text = "\n".join(parts)
        if len(text) > max_chars:
            text = text[: max_chars - 40] + "\n...[sync context truncated to budget]"
        return text

    def snapshot(self) -> dict[str, Any]:
        return {
            "topic": self.topic,
            "revision": self.revision,
            "shutdown_reason": self.shutdown_reason,
            "agent_states": dict(self.agent_states),
            "votes": dict(self.votes),
            "graph": self.graph.to_dict(),
            "interfaces": {
                k: [c.to_dict() for c in v] for k, v in sorted(self.interfaces.items())
            },
            "events": [e.to_dict() for e in self.events],
        }
