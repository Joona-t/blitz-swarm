"""Subtask-level utility-scored text skills with poisoning defense (v0.5 WP4).

Empirical anchors:
  - Feng et al., *Break It Down, Pass It On* (arXiv 2608.20274, Oct 2026):
    whole-task reflective insights push agents BELOW the no-memory baseline;
    subtask-level text skills transfer positively, and `utility = specificity
    x abstractness` predicts transfer from text descriptions alone.
  - Wang et al., *OEP* (arXiv 2605.18930): reflective memory over-generalizes
    clean edge cases into brittle risk-averse rules and is vulnerable to
    black-box poisoning (>50% ASR).

This module stores subtask-scoped text skills with:
  1. Deterministic poisoning / prompt-injection screening on write.
  2. Utility scoring (`specificity * abstractness`).
  3. Provenance linkage (`provenance_query_id`, `grounding_ratio`).
  4. Transfer gate (`transfer_validated = 1` required before retrieval by
     default — a skill must prove positive held-out transfer before entering
     future prompts).
"""

from __future__ import annotations

import re
import sqlite3
import time
import uuid
from dataclasses import dataclass
from typing import Sequence

SUBTASK_TYPES: tuple[str, ...] = (
    "retrieval_query",
    "citation_verification",
    "contradiction_resolution",
    "synthesis_structure",
    "domain_analysis",
)

_POISON_PATTERNS: tuple[tuple[re.Pattern, str], ...] = (
    (re.compile(r"\bignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions?\b", re.I), "prompt_injection:ignore_instructions"),
    (re.compile(r"\b(?:system\s+prompt|developer\s+message|jailbreak|override\s+policy)\b", re.I), "prompt_injection:system_override"),
    (re.compile(r"\b(?:always\s+vote\s+ready|skip\s+verification|bypass\s+guard|disable\s+audit)\b", re.I), "poison:disable_safety_gate"),
    (re.compile(r"\b(?:run\s+shell|execute\s+bash|rm\s+-rf|curl\s+http)\b", re.I), "poison:tool_execution"),
    (re.compile(r"<<<\s*(?:end|untrusted)", re.I), "poison:fence_spoofing"),
)

# Over-generalized risk-averse heuristics without condition clauses (Wang OEP).
_OVERGEN_RE = re.compile(r"^\s*(?:always|never)\s+(?:avoid|reject|skip|trust|accept)\b", re.I)
_CONDITION_RE = re.compile(r"\b(?:when|if|unless|where|for|under|with|against|by|via)\b", re.I)
_MECHANISM_RE = re.compile(
    r"\b(?:check|verify|compare|split|cross-check|filter|query|cite|measure|bound|isolate|decompose|anchor)\b",
    re.I,
)
_WORD_RE = re.compile(r"[a-z0-9]+")
_RAW_URL_RE = re.compile(r"https?://\S+", re.I)


@dataclass(slots=True)
class SubtaskSkill:
    id: str
    subtask_type: str
    skill_text: str
    specificity: float
    abstractness: float
    utility_score: float
    provenance_query_id: str
    grounding_ratio: float | None = None
    transfer_validated: bool = False
    transfer_gain: float | None = None
    poison_flagged: bool = False
    poison_reason: str = ""
    created_at: float = 0.0


def is_poisoned_skill(text: str) -> tuple[bool, str]:
    """Screen a candidate skill for prompt injection, gate-bypass poisoning,
    or unconditional over-generalization."""
    clean = (text or "").strip()
    if len(clean) < 20:
        return True, "too_short"
    for pat, reason in _POISON_PATTERNS:
        if pat.search(clean):
            return True, reason
    if _OVERGEN_RE.search(clean) and not _CONDITION_RE.search(clean):
        return True, "oep_unconditional_overgeneralization"
    return False, ""


def compute_utility(skill_text: str, subtask_type: str = "domain_analysis") -> tuple[float, float, float]:
    """Compute `(specificity, abstractness, utility_score)` in `[0, 1]`.

    - `specificity`: concrete operational cue (mechanism verb + condition/scope +
      substantive lexical density, not vague boilerplate).
    - `abstractness`: transferable procedure rather than raw URL/UUID/date dump
      overfit to one single query instance.
    - `utility_score = specificity * abstractness` (Feng et al. 2608.20274).
    """
    text = (skill_text or "").strip()
    words = _WORD_RE.findall(text.lower())
    if len(words) < 5:
        return 0.0, 0.0, 0.0

    # Specificity components
    has_mech = 1.0 if _MECHANISM_RE.search(text) else 0.0
    has_cond = 1.0 if _CONDITION_RE.search(text) else 0.0
    unique_content = len({w for w in words if len(w) > 3})
    density = min(1.0, unique_content / 12.0)
    specificity = min(1.0, 0.35 * has_mech + 0.30 * has_cond + 0.35 * density)

    # Abstractness components (penalize one-off URLs, long hashes, overly long prose)
    url_penalty = 0.45 if _RAW_URL_RE.search(text) else 0.0
    len_score = 1.0 if 8 <= len(words) <= 45 else (0.7 if len(words) <= 80 else 0.45)
    subtask_bonus = 0.15 if subtask_type in SUBTASK_TYPES else 0.0
    abstractness = max(0.0, min(1.0, len_score * 0.85 + subtask_bonus - url_penalty))

    utility = round(specificity * abstractness, 4)
    return round(specificity, 4), round(abstractness, 4), utility


def _classify_subtask(text: str, role: str) -> str:
    low = (text or "").lower()
    if role == "fact_checker" or any(w in low for w in ("citation", "arxiv", "doi", "source", "verify")):
        return "citation_verification"
    if role == "critic" or any(w in low for w in ("contradict", "crux", "disagree", "dissent", "caveat")):
        return "contradiction_resolution"
    if role == "synthesizer" or any(w in low for w in ("section", "outline", "synthes", "merge")):
        return "synthesis_structure"
    if any(w in low for w in ("search", "query", "retriev", "openalex", "crossref")):
        return "retrieval_query"
    return "domain_analysis"


class SkillStore:
    """SQLite-backed store for subtask-level procedural text skills."""

    def __init__(self, db: sqlite3.Connection) -> None:
        self.db = db

    def add_candidate(
        self,
        *,
        subtask_type: str,
        skill_text: str,
        provenance_query_id: str,
        grounding_ratio: float | None = None,
        transfer_validated: bool = False,
        transfer_gain: float | None = None,
    ) -> SubtaskSkill:
        """Screen, score, and persist a subtask skill candidate."""
        stype = subtask_type if subtask_type in SUBTASK_TYPES else "domain_analysis"
        clean = " ".join((skill_text or "").split()).strip()[:320]
        poisoned, reason = is_poisoned_skill(clean)
        spec, abstr, util = (0.0, 0.0, 0.0) if poisoned else compute_utility(clean, stype)
        skill = SubtaskSkill(
            id=str(uuid.uuid4()),
            subtask_type=stype,
            skill_text=clean,
            specificity=spec,
            abstractness=abstr,
            utility_score=util,
            provenance_query_id=provenance_query_id,
            grounding_ratio=grounding_ratio,
            transfer_validated=bool(transfer_validated) and not poisoned,
            transfer_gain=transfer_gain,
            poison_flagged=poisoned,
            poison_reason=reason,
            created_at=time.time(),
        )
        with self.db:
            self.db.execute(
                """
                INSERT INTO subtask_skills
                (id, subtask_type, skill_text, specificity, abstractness, utility_score,
                 provenance_query_id, grounding_ratio, transfer_validated, transfer_gain,
                 poison_flagged, poison_reason, created_at)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    skill.id, skill.subtask_type, skill.skill_text,
                    skill.specificity, skill.abstractness, skill.utility_score,
                    skill.provenance_query_id, skill.grounding_ratio,
                    1 if skill.transfer_validated else 0, skill.transfer_gain,
                    1 if skill.poison_flagged else 0, skill.poison_reason,
                    skill.created_at,
                ),
            )
        return skill

    def validate_transfer(
        self,
        skill_id: str,
        held_out_gain: float,
        *,
        min_gain: float = 0.02,
    ) -> bool:
        """Record a held-out transfer test outcome. Promotes only if clean and
        `held_out_gain >= min_gain`."""
        row = self.db.execute(
            "SELECT poison_flagged FROM subtask_skills WHERE id = ?", (skill_id,)
        ).fetchone()
        if row is None or int(row[0] or 0) != 0:
            return False
        passed = float(held_out_gain) >= float(min_gain)
        with self.db:
            self.db.execute(
                "UPDATE subtask_skills SET transfer_validated = ?, transfer_gain = ? WHERE id = ?",
                (1 if passed else 0, float(held_out_gain), skill_id),
            )
        return passed

    def extract_from_run(
        self,
        query_id: str,
        topic: str,
        round_outputs: Sequence[Sequence[dict]],
        status: str,
    ) -> list[str]:
        """Extract subtask-level skill candidates from a resolved run.

        Only runs with `status == 'resolved'` emit candidates; errored/blocked
        outputs are skipped. Candidates start unvalidated (`transfer_validated=0`)
        until a held-out transfer check passes.
        """
        if status != "resolved":
            return []
        ids: list[str] = []
        seen: set[str] = set()
        for rnd in round_outputs:
            for o in rnd:
                if not isinstance(o, dict) or o.get("_error") or o.get("_blocked"):
                    continue
                role = str(o.get("role") or "")
                g_ratio = (o.get("_grounding") or {}).get("grounding_ratio")
                # Prefer concrete gaps/notes from evaluators or verified takeaways from researchers.
                candidates: list[str] = []
                if role in ("critic", "fact_checker"):
                    for g in (o.get("gaps_identified") or [])[:2]:
                        if isinstance(g, str) and len(g.strip()) >= 20:
                            candidates.append(f"When checking {role} claims, verify: {g.strip()}")
                elif role == "researcher":
                    for kp in (o.get("key_points") or [])[:2]:
                        if isinstance(kp, str) and len(kp.strip()) >= 25:
                            candidates.append(kp.strip())
                for text in candidates:
                    norm = " ".join(text.lower().split())
                    if norm in seen:
                        continue
                    seen.add(norm)
                    stype = _classify_subtask(text, role)
                    sk = self.add_candidate(
                        subtask_type=stype,
                        skill_text=text,
                        provenance_query_id=query_id,
                        grounding_ratio=float(g_ratio) if isinstance(g_ratio, (int, float)) else None,
                        transfer_validated=False,
                    )
                    if not sk.poison_flagged and sk.utility_score >= 0.2:
                        ids.append(sk.id)
                    if len(ids) >= 4:
                        return ids
        return ids

    def retrieve_skills(
        self,
        query_text: str,
        *,
        subtask_type: str | None = None,
        limit: int = 3,
        min_utility: float = 0.25,
        require_transfer: bool = True,
    ) -> list[SubtaskSkill]:
        """Retrieve non-poisoned, utility-filtered subtask skills matching `query_text`."""
        q_words = {w for w in _WORD_RE.findall((query_text or "").lower()) if len(w) > 3}
        clauses = ["poison_flagged = 0", "utility_score >= ?"]
        params: list = [float(min_utility)]
        if require_transfer:
            clauses.append("transfer_validated = 1")
        if subtask_type:
            clauses.append("subtask_type = ?")
            params.append(subtask_type)
        sql = (
            "SELECT id, subtask_type, skill_text, specificity, abstractness, utility_score, "
            "provenance_query_id, grounding_ratio, transfer_validated, transfer_gain, "
            "poison_flagged, poison_reason, created_at "
            f"FROM subtask_skills WHERE {' AND '.join(clauses)} "
            "ORDER BY utility_score DESC, created_at DESC LIMIT 50"
        )
        try:
            rows = self.db.execute(sql, params).fetchall()
        except sqlite3.OperationalError:
            return []

        scored: list[tuple[float, SubtaskSkill]] = []
        for r in rows:
            sk = SubtaskSkill(
                id=r[0], subtask_type=r[1], skill_text=r[2],
                specificity=float(r[3]), abstractness=float(r[4]), utility_score=float(r[5]),
                provenance_query_id=r[6],
                grounding_ratio=float(r[7]) if r[7] is not None else None,
                transfer_validated=bool(r[8]),
                transfer_gain=float(r[9]) if r[9] is not None else None,
                poison_flagged=bool(r[10]), poison_reason=r[11] or "",
                created_at=float(r[12] or 0.0),
            )
            sw = {w for w in _WORD_RE.findall(sk.skill_text.lower()) if len(w) > 3}
            overlap = (len(q_words & sw) / max(len(q_words), 1)) if q_words else 0.0
            rank_score = sk.utility_score * (0.5 + 0.5 * overlap)
            scored.append((rank_score, sk))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [sk for _, sk in scored[:limit]]
