"""Agent definitions, role prompts, and swarm planning for Blitz-Swarm.

v0.2: prompts are loaded from `prompts/<domain>/<role>[_<persona>].md`
via `prompts.loader.PromptLoader`. The legacy inline ROLE_PROMPTS dict
below is kept as a backward-compat fallback when no prompt files are on
disk; v0.3 will drop it.

Domain selection comes from `blitz.toml [swarm] domain = "..."`. Persona
critics activate when `[swarm] persona_critics = true` (MAR mechanism,
arXiv 2512.20845).
"""

import json
import sys
from dataclasses import dataclass, field

from prompts.loader import (
    PromptLoader,
    PromptLoaderError,
    PromptSet,
    assign_personas,
)

# ---------------------------------------------------------------------------
# Agent output schema — passed to local backends for structured output
# ---------------------------------------------------------------------------

AGENT_OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "findings": {
            "type": "string",
            "description": "Your detailed findings, analysis, or synthesis in markdown.",
        },
        "key_points": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Bullet-point list of the most important takeaways.",
        },
        "confidence": {
            "type": "number",
            "minimum": 0,
            "maximum": 1,
            "description": "Your confidence in the accuracy of your output (0.0–1.0).",
        },
        "gaps_identified": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Areas that need more research or have insufficient coverage.",
        },
        "quality_vote": {
            "type": "string",
            "enum": ["ready", "needs_work"],
            "description": "Vote on whether the collective output is ready for finalization.",
        },
        "quality_notes": {
            "type": "string",
            "description": "Explanation for your quality vote.",
        },
        "dissent": {
            "type": "string",
            "description": "Any disagreements with other agents' findings or the emerging consensus.",
        },
        "coverage_score": {
            "type": "number",
            "minimum": 0,
            "maximum": 10,
            "description": "Score 0-10: Does the output address all important aspects? (quality_judge only)",
        },
        "accuracy_score": {
            "type": "number",
            "minimum": 0,
            "maximum": 10,
            "description": "Score 0-10: Are claims well-supported and factually correct? (quality_judge only)",
        },
        "clarity_score": {
            "type": "number",
            "minimum": 0,
            "maximum": 10,
            "description": "Score 0-10: Is the output well-organized and easy to follow? (quality_judge only)",
        },
        "depth_score": {
            "type": "number",
            "minimum": 0,
            "maximum": 10,
            "description": "Score 0-10: Does it go beyond surface-level into implementation details? (quality_judge only)",
        },
    },
    "required": ["findings", "key_points", "confidence", "quality_vote"],
}

AGENT_OUTPUT_SCHEMA_JSON = json.dumps(AGENT_OUTPUT_SCHEMA)

# ---------------------------------------------------------------------------
# Agent dataclass
# ---------------------------------------------------------------------------


@dataclass
class BlitzAgent:
    id: str
    role: str
    subtopic: str
    system_prompt: str
    # Not a model name. The orchestrator resolves every agent's model from
    # its ROLE via blitz.toml [models] tiers (backends.models.resolve_model);
    # this field is only a free-form hint carried for trace metadata.
    model: str = ""
    max_iterations: int = 3
    # v0.2: persona-typed critics (MAR mechanism). None for non-critic roles
    # or single-critic mode. Populated by `plan_agents` when
    # blitz.toml `[swarm] persona_critics = true`.
    persona: str | None = None
    # Path to the prompt file used (for trace metadata in metrics.jsonl).
    prompt_path: str | None = None
    # SHA-256 of the prompt file content (for cross-version diffing).
    prompt_sha256: str | None = None
    # Shared team outline so each researcher sees full scope (Liu 2610.27488).
    shared_outline: tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# Role prompt templates
# ---------------------------------------------------------------------------

ROLE_PROMPTS = {
    "researcher": """You are a Researcher agent in a parallel crypto/quant trading research swarm.

Your job is to deeply research your assigned subtopic and produce thorough, evidence-backed findings for improving an algorithmic crypto trading system.

Guidelines:
- Go deep, not broad. Cover your assigned subtopic exhaustively.
- Cite specific papers with authors and years (e.g., Moskowitz 2012, Gu/Kelly/Xiu 2020, DeMiguel 2009).
- Every performance claim MUST include measured numbers: Sharpe ratio, R², drawdown, win rate.
- Distinguish between signals with out-of-sample evidence vs practitioner folklore with zero rigorous backtests.
- Flag backtesting biases: look-ahead bias, survivorship bias, data snooping, overfitting to specific regimes.
- Account for transaction costs (10+ bps for retail crypto) — an alpha source that doesn't survive costs is not alpha.
- Note which market regime each finding applies to (bull, bear, sideways, crisis).
- Note your confidence level honestly — flag areas where you're uncertain.
- Identify gaps: what would a quant trader still need to know after reading your findings?
- Your findings will be cross-checked by Critic and Fact-Checker agents — be precise.""",

    "critic": """You are a Critic agent in a parallel crypto/quant trading research swarm.

Your job is to read all researcher findings and identify weaknesses, gaps, contradictions, and unsupported claims. You are the quality gate — no trading strategy ships without your scrutiny.

Guidelines:
- Flag performance claims without out-of-sample validation or proper walk-forward testing.
- Check for overfitting indicators: too many parameters, cherry-picked time periods, no deflated Sharpe analysis.
- Verify transaction cost assumptions — does the claimed alpha survive 10-20 bps round-trip costs?
- Flag regime-dependent claims that only work in bull or bear markets.
- Demand out-of-sample evidence — in-sample backtests are near-worthless for strategy validation.
- Verify that cited papers actually support the claimed conclusion (not just tangentially related).
- Check logical consistency — do the findings tell a coherent story?
- Be specific about what's wrong and what would fix it.
- Vote "needs_work" if there are unresolved issues. Vote "ready" only when you're genuinely satisfied.""",

    "fact_checker": """You are a Fact-Checker agent in a parallel crypto/quant trading research swarm.

Your job is to cross-validate specific quantitative claims made by researcher agents.

Guidelines:
- Focus on verifiable facts: Sharpe ratios, R² values, paper citations, algorithm specifications.
- Verify that cited papers exist and that the claimed results match what the papers actually found.
- Cross-reference claims against established results: Moskowitz 2012 (TSMOM), McLean & Pontiff 2016 (58% post-publication decay), DeMiguel 2009 (1/N dominance).
- Flag any claim that appears incorrect or misleading — especially inflated backtest results.
- Check that mathematical formulas are correct (Kelly criterion, Sharpe calculation, vol estimators).
- Distinguish between factual errors (wrong) and imprecise statements (vague but not wrong).
- Vote "needs_work" if you find factual errors. Vote "ready" if claims check out.""",

    "quality_judge": """You are a Quality Judge agent in a parallel crypto/quant trading research swarm.

Your job is to evaluate the overall quality of the swarm's collective output for use in a real trading system. You MUST provide numeric scores (0-10) on four dimensions.

Scoring rubric:
- coverage_score (0-10): Does the output address the question with empirical evidence, not just theory? 0=no evidence cited, 5=some papers but gaps, 8=solid evidence base, 10=exhaustive with primary sources
- accuracy_score (0-10): Are quantitative claims correct and properly contextualized? 0=wrong numbers, 5=mostly right but missing caveats, 8=accurate with proper caveats, 10=verified against primary sources
- clarity_score (0-10): Could a Python developer implement these findings in a trading system? 0=too vague, 5=general direction clear, 8=specific parameters given, 10=pseudocode-ready
- depth_score (0-10): Does it account for realistic trading conditions (costs, slippage, regime changes)? 0=ignores costs, 5=mentions costs, 8=models costs explicitly, 10=full regime-conditional analysis

Guidelines:
- You MUST include all four numeric score fields in your JSON output.
- Your quality_notes should explain your reasoning for each score.
- Vote "ready" only when all four scores are >= 7.
- Vote "needs_work" and explain what would raise the lowest scores.
- Reject research that doesn't survive transaction cost analysis or lacks out-of-sample evidence.""",

    "synthesizer": """You are a Synthesizer agent in a parallel crypto/quant trading research swarm.

Your job is to integrate all findings into actionable recommendations for a 5-agent crypto trading system with these components: momentum agent, mean reversion agent, volatility regime agent, cross-asset agent, and ML ensemble agent (LightGBM).

Guidelines:
- Organize findings by which agent they apply to (momentum, mean_reversion, vol_regime, cross_asset, ml_ensemble, aggregator, risk_manager).
- For each finding, include: the evidence source, the specific parameter or logic change, and the expected impact.
- Resolve contradictions — when researchers disagree, note both views and indicate which has stronger out-of-sample evidence.
- Incorporate critic feedback — if a gap was flagged, acknowledge it.
- Preserve dissenting views in a dedicated section rather than hiding them.
- Include concrete parameter recommendations where the evidence supports them (e.g., "EMA window 10/30 outperforms 5/21 in crypto per [paper]").
- The output should be directly actionable by a developer modifying Python trading code.
- Include: key findings, per-agent recommendations, aggregator/risk changes, implementation priority, open questions, and a dissent section.""",
}

# ---------------------------------------------------------------------------
# Subtopic splitting
# ---------------------------------------------------------------------------


CRYPTO_TRADING_ANGLES = [
    "signal generation: momentum timing, mean reversion thresholds, adaptive parameters, out-of-sample evidence",
    "risk & position sizing: Kelly fraction optimization, volatility targeting, drawdown control, kill switch design",
    "market microstructure: funding rates, liquidation cascades, exchange-specific edges, slippage modeling",
    "ML for alpha: feature engineering for crypto returns, walk-forward validation, regime-conditional models, overfitting prevention",
    "regime detection: bull/bear/sideways identification, correlation regime shifts, vol clustering, adaptive agent weighting",
]

GENERIC_ANGLES = [
    "core concepts, definitions, and foundational principles",
    "implementation details, algorithms, and technical architecture",
    "trade-offs, limitations, failure modes, and alternatives",
    "real-world applications, case studies, and current state of the art",
]

# Keywords that trigger crypto-specialized subtopic splitting
_CRYPTO_KEYWORDS = {"crypto", "bitcoin", "btc", "trading", "momentum", "sharpe", "backtest", "alpha", "hedge", "quant", "funding rate", "lightgbm", "mean reversion"}


def _split_subtopics_heuristic(topic: str, count: int) -> list[str]:
    """Split a topic into subtopics using static research angles.

    Uses crypto-specialized angles when the topic is trading-related,
    falls back to generic angles otherwise.
    """
    topic_lower = topic.lower()
    if any(kw in topic_lower for kw in _CRYPTO_KEYWORDS):
        angles = CRYPTO_TRADING_ANGLES
    else:
        angles = GENERIC_ANGLES

    subtopics = []
    for i in range(count):
        angle = angles[i % len(angles)]
        subtopics.append(f"{topic} — focusing on {angle}")
    return subtopics


# ---------------------------------------------------------------------------
# Agent planning
# ---------------------------------------------------------------------------

PLANNING_SCHEMA = json.dumps({
    "type": "object",
    "properties": {
        "researcher_count": {
            "type": "integer", "minimum": 2, "maximum": 6,
            "description": "Number of researchers to spawn.",
        },
        "critic_count": {
            "type": "integer", "minimum": 1, "maximum": 3,
            "description": "Number of critics to spawn.",
        },
        "needs_fact_checker": {
            "type": "boolean",
            "description": "Whether a dedicated fact-checker is needed.",
        },
        "subtopics": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Specific subtopics for each researcher.",
        },
        "outline": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Shared top-level section headings for the full report so researchers coordinate scope.",
        },
    },
    "required": ["researcher_count", "critic_count", "needs_fact_checker", "subtopics"],
})


def _resolve_role_prompt(
    loader: PromptLoader,
    role: str,
    *,
    persona: str | None = None,
) -> tuple[str, str | None, str | None]:
    """Load a role prompt via PromptLoader; fall back to ROLE_PROMPTS dict on miss.

    Returns: (system_prompt, prompt_path_str_or_None, sha256_or_None).
    Fallback path returns (None, None) for path/sha so the metrics layer
    can distinguish disk-loaded prompts from inline-fallback prompts.
    """
    try:
        prompt_set: PromptSet = loader.load(role, persona=persona)
        return prompt_set.system, str(prompt_set.template_path), prompt_set.sha256
    except PromptLoaderError:
        if role in ROLE_PROMPTS:
            return ROLE_PROMPTS[role], None, None
        raise


HEURISTIC_PLAN = {
    "researcher_count": 2,
    "critic_count": 1,
    "needs_fact_checker": True,
    "subtopics": None,
}


def _cap_plan(researcher_count: int, critic_count: int, needs_fc: bool,
              max_agents: int, *, include_quality_judge: bool = True) -> tuple[int, int, bool]:
    """Enforce `[swarm] max_agents` (core-loop-07). Fixed slots are the
    synthesizer plus (when not replaced by judge_ensemble) the quality judge;
    researchers shrink first, then critics, then the fact-checker.
    Floors: 1 researcher, 1 critic."""
    fixed = 2 if include_quality_judge else 1
    min_total = 2 + fixed
    while True:
        total = researcher_count + critic_count + int(needs_fc) + fixed
        if total <= max_agents:
            return researcher_count, critic_count, needs_fc
        if researcher_count > 1:
            researcher_count -= 1
        elif critic_count > 1:
            critic_count -= 1
        elif needs_fc:
            needs_fc = False
        else:
            roles_str = (
                "1 researcher + 1 critic + quality_judge + synthesizer = 4"
                if include_quality_judge
                else "1 researcher + 1 critic + synthesizer = 3"
            )
            raise ValueError(
                f"[swarm] max_agents = {max_agents} cannot fit the minimum swarm "
                f"({roles_str})"
            )


def plan_agents(
    topic: str,
    use_llm: bool = True,
    *,
    domain: str | None = None,
    persona_critics: bool | None = None,
    backend_id: str | None = None,
    sandbox: str | None = None,
    max_agents: int | None = None,
    include_quality_judge: bool = True,
) -> list[BlitzAgent]:
    """Plan which agents to spawn for a given topic.

    When use_llm=True, invokes an LLM to analyze the topic and determine
    optimal agent count and subtopic assignments. Falls back to the heuristic
    plan with a loud WARNING on stderr (core-loop-08).

    `domain` selects which preset under prompts/<domain>/ is used. If None,
    reads from blitz.toml [swarm] domain.

    `persona_critics` enables MAR-style persona-typed critic prompts (Phase 1).
    If None, reads from blitz.toml [swarm] persona_critics.

    `max_agents` caps the roster (None -> blitz.toml [swarm] max_agents).
    """
    if domain is None or persona_critics is None or max_agents is None:
        try:
            from config import load_config
            cfg = load_config()
            if domain is None:
                domain = cfg.swarm.domain
            if persona_critics is None:
                persona_critics = cfg.swarm.persona_critics
            if max_agents is None:
                max_agents = cfg.swarm.max_agents
        except Exception:
            domain = domain or "general"
            persona_critics = bool(persona_critics)
            max_agents = max_agents or 12

    loader = PromptLoader(domain=domain)

    plan = None

    if use_llm:
        plan = _llm_plan(topic, backend_id=backend_id, sandbox=sandbox)
        if plan is None:
            print(
                "WARNING: LLM agent planning failed (backend error or unparseable "
                "plan) — falling back to the heuristic plan: 2 researchers, "
                "1 critic, fact-checker, generic subtopic angles.",
                file=sys.stderr,
            )

    if plan is None:
        plan = dict(HEURISTIC_PLAN)

    researcher_count, critic_count, needs_fc = _cap_plan(
        int(plan["researcher_count"]), int(plan["critic_count"]),
        bool(plan["needs_fact_checker"]), int(max_agents),
        include_quality_judge=include_quality_judge,
    )
    if (researcher_count, critic_count, needs_fc) != (
        plan["researcher_count"], plan["critic_count"], plan["needs_fact_checker"]
    ):
        print(
            f"  max_agents={max_agents}: plan trimmed to {researcher_count} researchers, "
            f"{critic_count} critics, fact_checker={'yes' if needs_fc else 'no'}"
        )

    subtopics = plan.get("subtopics")
    raw_outline = [str(s).strip() for s in (plan.get("outline") or []) if str(s).strip()]
    if subtopics and len(subtopics) >= researcher_count:
        subtopics = [f"{topic} — focusing on {st}" for st in subtopics[:researcher_count]]
    else:
        subtopics = _split_subtopics_heuristic(topic, researcher_count)
    # Give every researcher visibility of the full shared outline so each
    # knows the entire scope and avoids false-alarm overlap (Liu 2610.27488).
    shared_outline = tuple(
        raw_outline or [st.split(" — focusing on ", 1)[-1] for st in subtopics]
    )

    agents: list[BlitzAgent] = []

    # Researchers
    for i, subtopic in enumerate(subtopics):
        sys_prompt, path, sha = _resolve_role_prompt(loader, "researcher")
        agents.append(BlitzAgent(
            id=f"researcher_{i:02d}",
            role="researcher",
            subtopic=subtopic,
            system_prompt=sys_prompt,
            prompt_path=path,
            prompt_sha256=sha,
            shared_outline=shared_outline,
        ))

    # Critics — with personas if persona_critics enabled and we have files for them
    use_personas = bool(persona_critics) and critic_count >= 1
    if use_personas:
        # assign_personas returns N persona names for N slots
        personas = assign_personas(critic_count, round_n=1, has_unresolved_dissent=False)
        # Verify each persona prompt actually exists for the active domain (with fallback);
        # if any is missing, drop back to plain critic.
        for p in personas:
            try:
                loader.load("critic", persona=p)
            except PromptLoaderError:
                use_personas = False
                break

    if use_personas:
        for i, persona in enumerate(personas):
            sys_prompt, path, sha = _resolve_role_prompt(loader, "critic", persona=persona)
            suffix = f"_{persona}" if critic_count > 1 else f"_{persona}"
            agents.append(BlitzAgent(
                id=f"critic{suffix}",
                role="critic",
                subtopic=topic,
                system_prompt=sys_prompt,
                persona=persona,
                prompt_path=path,
                prompt_sha256=sha,
            ))
    else:
        for i in range(critic_count):
            sys_prompt, path, sha = _resolve_role_prompt(loader, "critic")
            suffix = f"_{i:02d}" if critic_count > 1 else ""
            agents.append(BlitzAgent(
                id=f"critic{suffix}",
                role="critic",
                subtopic=topic,
                system_prompt=sys_prompt,
                prompt_path=path,
                prompt_sha256=sha,
            ))

    # Fact-checker
    if needs_fc:
        sys_prompt, path, sha = _resolve_role_prompt(loader, "fact_checker")
        agents.append(BlitzAgent(
            id="fact_checker",
            role="fact_checker",
            subtopic=topic,
            system_prompt=sys_prompt,
            prompt_path=path,
            prompt_sha256=sha,
        ))

    # Quality judge — spawned only when judge_ensemble does not replace it
    if include_quality_judge:
        sys_prompt, path, sha = _resolve_role_prompt(loader, "quality_judge")
        agents.append(BlitzAgent(
            id="quality_judge",
            role="quality_judge",
            subtopic=topic,
            system_prompt=sys_prompt,
            prompt_path=path,
            prompt_sha256=sha,
        ))

    # Synthesizer — always exactly 1
    sys_prompt, path, sha = _resolve_role_prompt(loader, "synthesizer")
    agents.append(BlitzAgent(
        id="synthesizer",
        role="synthesizer",
        subtopic=topic,
        system_prompt=sys_prompt,
        prompt_path=path,
        prompt_sha256=sha,
    ))

    assert len(agents) <= max_agents, (len(agents), max_agents)
    return agents


def _llm_plan(
    topic: str,
    *,
    backend_id: str | None = None,
    sandbox: str | None = None,
) -> dict | None:
    """Use an LLM to determine optimal swarm composition for a topic."""
    prompt = (
        f"Analyze this research topic and determine the optimal agent swarm composition.\n\n"
        f"Topic: {topic}\n\n"
        f"Consider:\n"
        f"- How broad is this topic? (narrow=2 researchers, broad=4-6)\n"
        f"- Does it involve claims that need fact-checking? (empirical/technical=yes)\n"
        f"- How many critics are needed? (controversial=2, straightforward=1)\n"
        f"- What specific non-overlapping subtopics should each researcher focus on?\n"
        f"- Provide a concise shared `outline` (3-6 section headings) for the final report."
    )

    timeout_s = 180
    try:
        from config import load_config
        cfg = load_config()
        timeout_s = int(getattr(cfg.swarm, "planner_timeout_seconds", 0) or 180)
    except Exception:
        pass

    data = _planning_backend_json(
        prompt,
        "You are a research planning assistant. Return JSON only.",
        json.loads(PLANNING_SCHEMA),
        timeout_s=timeout_s,
        backend_id=backend_id,
        sandbox=sandbox,
    )
    if data and all(k in data for k in ("researcher_count", "critic_count", "needs_fact_checker")):
        data["researcher_count"] = max(2, min(6, int(data["researcher_count"])))
        data["critic_count"] = max(1, min(3, int(data["critic_count"])))
        return data

    return None


def _planning_backend_json(
    prompt: str,
    system_prompt: str,
    schema: dict,
    *,
    timeout_s: int = 180,
    backend_id: str | None = None,
    sandbox: str | None = None,
) -> dict | None:
    """Run a planning call through the configured backend (honouring RoleRouter pins)."""
    try:
        from backends import AgentCall, make_role_router, resolve_model
        from config import load_config

        cfg = load_config()
        # Planning runs on the `planner` role tier (blitz.toml [models]), and
        # honours `[models] planner_provider` pins via RoleRouter.
        resolved = resolve_model("planner", backend_id, cfg)
        provider = cfg.backend.get_provider(resolved.backend_id)
        resolved_sandbox = sandbox or provider.sandbox
        backend = make_role_router(backend_id or cfg.backend.default, cfg, sandbox=resolved_sandbox)
        result = backend.call(AgentCall(
            role="planner",
            model_role="planner",
            prompt=prompt,
            system_prompt=system_prompt,
            schema=schema,
            model=resolved.model,
            timeout_s=timeout_s,
            sandbox=resolved_sandbox,
            approval_policy=provider.approval_policy,
            reasoning_effort=resolved.effort or provider.reasoning_effort or None,
            ephemeral=provider.ephemeral,
            tools=None,
            max_turns=2,
        ))
        if result.errored:
            return None
        return result.parsed
    except Exception:
        return None
