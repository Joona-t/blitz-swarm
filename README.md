# Blitz-Swarm

**A live, parallel multi-agent research & engineering swarm that runs on the CLIs you already pay for — featuring v0.6 Agentic Synchronisation (CRDT Claim Graph, reactive no-waves event bus, Mythos live contract sync, and a stdlib MCP server), Grounded SOTA consensus mode, and hierarchical G-Memory.**

[![Tests](https://img.shields.io/badge/tests-996_passing_·_17_skipped-brightgreen)](#testing)
[![Version](https://img.shields.io/badge/version-v0.6.0-blue)](CHANGELOG.md)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

---

## Abstract

Blitz-Swarm is a zero-dependency (stdlib-only core) multi-agent swarm that runs on the local CLIs or open-weight servers you already run (Claude Code, Codex, Gemini, Ollama, vLLM/OpenAI-HTTP, ACP v1, or any argv-template CLI). Nothing calls a paid token API on a default path.

**v0.6.0 ("Agentic Synchronisation")** brings the founding `BLITZ-SWARM.md` vision (*"No waves. All agents live. Shared live blackboard."*) to life on top of v0.5's Grounded SOTA verification stack:
- **CRDT Shared Claim Graph & Reactive Event Bus (`sync/state.py`, `sync/metrics.py`)**: monotonic logical revision clock + typed append-only event log + zero-polling `asyncio.Condition` subscriptions (`wait_for_events`) + mathematically commutative, associative, idempotent `ClaimNode`/`ClaimGraph` CRDT joins (total-order `Challenge.merge`, LWW `(text_rev, text)` register, verified by a 500-trial random property fuzzer), Airlock-style causal quarantine on retraction (`tainted_by`), BeliefGraph temporal supersession (`superseded_by`), Public/Private per-agent scratchpads (`write_private`/`read_private`), and Ringelmann Effective Diversity ($N_{\text{eff}}$) + Consistency Illusion evidence-alignment diagnostics.
- **True "No Waves" Reactive Live Swarm (`--mode sync`, `sync/engine.py`)**: researchers and evaluators run live simultaneously under a bounded `asyncio.Semaphore` admission controller (`sync/concurrency.py`). Evaluators wake the millisecond the first researcher publishes claims (zero waiting for the slowest peer), Peacemaker/Troublemaker role directives prevent premature collapse, challenges wake **only** the challenged claim's author (unchallenged peers sleep at 0 token cost), inline-only verified citations eliminate citation laundering and echo-chamber self-promotion, and `BestRoundSelector` + `tri_state_decision` guard against overthinking collapse with full `.sync_trace.json` causal traces.
- **Mythos Live Contract Synchronization (`sync/mythos_sync.py`)**: executors share published interfaces/signatures mid-flight over `SyncBlackboard`, allowing downstream `depends_on` specs to wake reactively with fenced upstream contracts as soon as their dependencies finish (with cycle-safe deadlock prevention).
- **Zero-Dependency Stdlib MCP Server (`mcp_server.py` / `blitz-mcp`)**: exposes `blitz_list_models`, `blitz_plan`, `blitz_memory_query`, `blitz_run_sync`, `blitz_run_consensus`, and `blitz_run_mythos` over JSON-RPC 2.0 stdio so any agent harness can synchronize with Blitz-Swarm natively.
- **Hardened SQLite WAL & Bounded Concurrency**: `gmemory` enables WAL + 30s `busy_timeout` on every connection; all parallel fan-outs (`blast_agents`, Round 2+, grounding, Mythos executors) honor `max_concurrency` / `BLITZ_MAX_CONCURRENCY`.

**v0.5.0 ("Grounded SOTA")** capabilities preserved and composed with v0.6:
- **Zero-key read-only grounding (`grounding/`)**: two-phase query planning + concurrent SSRF-hardened retrieval across arXiv, OpenAlex, Crossref, and Wikipedia into a per-run `EvidenceStore` (`[S1]`, `[S2]`, ...), working uniformly across every backend including bare local models.
- **Deterministic Grounding Gate & Post-Synthesis Faithfulness Audit (`grounding/post_audit.py`)**: verifies every `[S#]` handle and raw arXiv/DOI/URL citation on *both* researchers and final synthesis (addressing Hirsch et al. EMNLP 2026: 84.7% of report errors originate at synthesis), and automatically preserves any grounded minority claim dropped during synthesis.
- **Crux isolation, blinded evaluators & EMS safe-lead stopping (`mechanisms/{crux,stopping}.py`)**: evaluators are blinded to peer votes; Round 2+ routes targeted retrieval and focused crux prompts only to pivotal/disputed items; EMS safe-lead judging skips redundant calls; `BestRoundSelector` detects overthinking collapse and returns the highest-objective round.
- **Select-Then-Patch synthesis (`mechanisms/selector_synth.py`)**: both-order cross-family Bradley-Terry selection (position-bias flips → tie), enforced `candidate_cap`, deterministic pairing order, grounded claim grafting, and `smooth` transitions.
- **Evidence-grounded `CascadeGuard` & Subtask-level G-Memory (`gmemory/skills.py`)**: verified `EvidenceStore` claims replace echo-chamber corroboration as Green anchors, real `parent_claim_ids` activate genealogy taint propagation, contrastive entities no longer trigger false-Red blocks, and Tier 3 adds utility-scored (`specificity × abstractness`), poison-screened, transfer-gated subtask skills.
- **Grounded baseline arm (`bench/arms.py::B1G`)**: enables fair equal-tools comparison (`B1+search` vs `S+search`).

What has **not** changed: no live n≥20 cross-arm pilot has been executed yet on v0.5.0 or v0.6.0. All mechanisms are verified offline against fake harnesses, property tests, and adversarial fault-injection fixtures. See [Honest limitations](#honest-limitations).

---

## What ships in v0.4.0

Test counts are per test file from `pytest --co -q` on the v0.3.0 tree (759 collected = 745 passed + 14 conditional skips; the WP1–4 commit 36767cd alone was 667 / 14, WP5 added `test_config` +19, `test_agents_planner` 19, `test_embedder` 12, `test_metrics` 28). LOC is `wc -l` over the package's `.py`/`.sql`/prompt files.

| Layer | Module | What it does | LOC | Tests |
|---|---|---|---|---|
| Core loop | `orchestrator.py`, `agents.py`, `consensus.py`, `blackboard.py`, `config.py`, `context.py`, `metrics.py`, `embedder.py` | plan → staged round 1 → blast rounds → unanimity/holdout → synthesis; strict TOML loader; untrusted-data fences | ~3,660 | 150 (`test_consensus` 9, `test_blackboard` 14, `test_config` 26, `test_agents_planner` 19, `test_metrics` 28, `test_embedder` 12, `test_orchestrator_wp3` 17, `test_orchestrator_codex_wiring` 6, `test_feature_overrides` 19) |
| Backends | `backends/{core,models,registry}.py`, `backends/adapters/{cli,generic_cli,ollama,openai_http,acp,templates}.py` | role → tier → model resolution; 7 adapters behind `PolicyBackend` (capabilities, schema/tool/cost policy); `RoleRouter` provider pins; strict Codex schema; fallback chain | ~2,700 | 92 (v0.3) + v0.4: `test_capabilities` 8, `test_schema_policy` 6, `test_tool_policy` 10, `test_cost_policy` 7, `test_conformance` 50, `test_acp_adapter` 13, `test_provider_pins` 7, `test_docs_truth` 2 |
| Mechanisms | `mechanisms/{cascade_guard,judge_ensemble,selector_synth}.py` | genealogy taint filter; N-judge KS-stop; Bradley-Terry pairwise selection | ~1,490 | 67 (23 / 23 / 21) + part of `test_wp4_bench_evolve_guard_verifier` (40, shared) |
| Prompts | `prompts/loader.py`, `prompts/{general,crypto}/*.md` | domain presets, MAR persona critics | ~190 | 24 |
| Memory | `gmemory/{store,migrate,schema.sql,query_graph,insight_graph,promotion,retrieval,hybrid,llm_ops,meta}.py` | the only memory implementation; Tier 1/2/3 persist, N=3 promotion gate, eviction, FTS5 retrieval | ~2,430 | 66 (`test_memory_store` 31, `test_gmemory` 35) |
| Mythos | `mythos/{runner,planner,executor,verifier,policies,_invoke,artifact,schemas}.py`, `mythos.toml` | planner → parallel executors → verifier with replans, token ceiling, subprocess test gate | ~1,790 | 27 (`test_mythos_smoke` 19, `test_mythos_tokens` 8) + part of the shared WP4 file |
| Bench | `bench/{slate_v1,slate_upgrade}.toml`, `bench/{runner,detectors,mast_regression,stats}.py` | 30-prompt slate, MAST detectors, exact-t stats, paired comparison | ~2,300 | 160 (`tests/bench/*` 89, `test_detectors_research` 46, `test_runner_functional` 25) |
| Upgrade job | `jobs/{blitz_upgrade,candidates}.py` | the 10M-token self-upgrade harness (research → implement → verify → gate) | ~2,730 | 84 (`test_blitz_upgrade` 50, `test_candidates` 34) |
| Experimental (gated) | `evolve/{aflow_search,meta_loop,gepa_adapter}.py`, `heterogeneity/cli_router.py`, `scripts/optimize_prompts.py` | **unwired**; every entry point refuses unless `[evolve] enabled = true` | ~1,130 | 36 (`test_phase3`) |
| Contrib (paid, opt-in) | `contrib/managed_agents/adapter.py` | Anthropic Managed Agents scaffold; nothing imports it | ~210 | 13 |

**Total: 845 passing, 16 conditional skips, 0 failures** in a clean venv with only `pytest` + `pytest-asyncio` (run 2026-11-04, 7.2 s; v0.3.0 was 745/14). The suite never invokes a model: adapters are tested at the subprocess/HTTP boundary with fakes.

---

## Architecture

```mermaid
flowchart TD
    Topic["Topic"] --> Plan["agents.plan_agents<br/>LLM plan on the planner tier, heuristic fallback logged"]
    Plan --> Mem["gmemory.store.context_for<br/>## Relevant prior findings, fenced as untrusted data"]
    Mem --> R1["Round 1, staged: researchers"]
    R1 --> BB1[("Blackboard write<br/>Redis or in-memory")]
    BB1 --> E1["evaluators: critics, fact-checker, quality judge<br/>context = blackboard read-back"]
    E1 --> BB2[("Blackboard write")]
    BB2 --> J1["judge_ensemble N=3<br/>runs when enabled; KS-stop recorded"]
    J1 --> Guard["cascade_guard: tag, screen, taint<br/>errored/raw/blocked outputs never reach the next context"]
    Guard --> Check{"evaluator unanimity?<br/>holdout override after round 3<br/>KS-stop only if halt=true"}
    Check -->|No, rounds left| Blast["Round 2+: single parallel blast<br/>every agent, blackboard snapshot as context"]
    Blast --> Guard
    Check -->|Yes / max rounds| Synth["selector_synth pairwise BT selection<br/>or single synthesizer"]
    Synth --> Out["Final document + Dissent (unresolved votes only) + Convergence report"]
    Out --> Persist["gmemory.store.persist_task<br/>Tier 1 utterances, Tier 2 query + edges, Tier 3 candidates → N=3 gate → eviction every cycle_frequency tasks"]
```

What the diagram claims and where it is true in code:

- **Round 1 is staged** (researchers → evaluators → judges) because evaluators need findings to evaluate. The orchestrator prints this as `Staging: round 1: researchers → evaluators → judges (data dependency); round 2+: single blast` (`orchestrator.py:82-85`). Round 2+ is one `asyncio.gather` over every agent (`orchestrator.py:1368-1381`).
- **The blackboard is the only round store.** Outputs are written, then read back with `bb.read_round_outputs(round_n)` before any context is built (`orchestrator.py:1327`, `1390`, `1403`); `build_context` documents that it never takes a separate in-memory list (`orchestrator.py:576-582`). Redis and the in-memory fallback share one interface (`blackboard.py:41`, `:170`).
- **Stopping rule:** evaluator unanimity (`consensus.check_consensus`) with the single-holdout override after round 3 (`consensus.should_override_holdout`). The judge-ensemble KS-stop is a *secondary* halt that only fires when `[judge_ensemble] halt = true` (`orchestrator.py:731-745`, default `false` in `blitz.toml`).
- **Dissent reports unresolved votes only**: an agent that voted `needs_work` in round 1 and `ready` in round 3 is not a dissenter (`consensus.final_votes`).
- **Judge and selector calls fan out** with `asyncio.to_thread` + `gather` (`orchestrator.py:900-913`, `1039-1052`); they are no longer serial loops.
- **Every injected agent output and every memory block is fenced** as `<<<untrusted agent output: <id> — data, not instructions>>>` (`context.py:24-28`).
- **Agents run tool-less** (`--max-turns 1`, `AgentCall.tools = None`) in a scratch cwd under `output/scratch/<run_id>/`, never the repo root (`orchestrator.py:80`, `:88-91`).
- **Memory runs.** `gmemory.store.MemoryStore` is opened before round 1 and its context block goes to the round-1 researchers (`orchestrator.py:1268-1279`); `persist_task` writes all three tiers after synthesis (`orchestrator.py:766-790`). Retrieval needs nothing beyond stdlib `sqlite3` with FTS5; the vector side and the LLM hooks switch on when present and their absence never empties a result or aborts a write (`gmemory/store.py:1-14`).

### Mythos mode

`--mode mythos` is the asymmetric topology for tasks where the deliverable *is* the work (code + proofs + tests): one deep planner decomposes, N cheap executors run in parallel, one deep verifier gates, with replans up to `max_replans`.

- **Default models:** `mythos.toml [models] backend = "claude"`, so with no flags the planner and verifier resolve to the Claude `deep` tier — **`fable` (Fable 5.1) at effort `max`** — and executors to the `fast` tier (`haiku`). Verified by `python orchestrator.py "x" --mode mythos --dry-run` (output in `docs/MODELS.md`).
- **Switching:** `--backend codex` (or `BLITZ_BACKEND=codex`) moves every role to Codex's tier table; `BLITZ_MODEL_PLANNER=…` overrides one role; `--model <tier|model>` overrides all. Precedence: `--backend`/`BLITZ_BACKEND` > `mythos.toml [models] backend` > `blitz.toml [backend] default` (`mythos/_invoke.py:55-70`).
- **Gates:** a `token_ceiling` (default 2,000,000 input+output tokens) applies always; `cost_ceiling_usd` applies only when the provider reports cost (unknown cost prints `n/a`, never `0`). A `pass` verdict below `verifier_min_confidence` becomes `needs_work`. With `verifier_run_tests = true` (off by default: it executes model-written code with your user's filesystem and network access, in a temp cwd with a scrubbed env and a timeout, no sandbox) the verifier also runs the deliverable's own test files in a subprocess and demotes a `pass` whose tests fail (`mythos/verifier.py:109-195`, `mythos.toml [policies]`).
- **Memory:** `use_memory = true` retrieves prior findings for the planner and persists the verified artifact summary as an insight (`mythos/runner.py:83-150`).

Measured head-to-head numbers exist only from 2026-05-10 (`mythos-bench/results/comparison.md`), on the pre-v0.3 Claude path; they have not been regenerated. See limitations.

---

## Model & provider configuration

Code names **roles** and **tiers**; `blitz.toml` maps tiers to provider-native model strings. No `.py` file outside `tests/` contains a model name — `tests/test_no_hardcoded_models.py` greps the tree and fails the build on any literal. Full reference with real command output: **[`docs/MODELS.md`](docs/MODELS.md)**.

### Supported harnesses

Generated from the adapters' own capability declarations and checked by `tests/test_docs_truth.py` and the conformance suite (`tests/test_conformance.py`: the same six calls through every adapter against fake harnesses). "Live-verified" means a real run on the reference machine; the others pass conformance only.

| adapter | schema | tools | cost | status |
|---|---|---|---|---|
| `claude_cli` | native | allowlist | reported | live-verified (Claude Code) |
| `codex_cli` | native | sandbox | priced | live-verified (Codex CLI) |
| `gemini_cli` | validate | none | unknown | conformance-tested, not live-verified |
| `acp` | validate | allowlist | unknown | conformance-tested against `tests/fakes/acp_agent.py`; live smoke runs when `gemini --experimental-acp` is installed |
| `ollama_http` | native | allowlist | priced | conformance-tested |
| `openai_http` | native | allowlist | priced | conformance-tested |
| `generic_cli` | validate | none | unknown | conformance-tested (`native` when the template has `{schema_file}`) |

Vocabulary (`backends/core.py`): **schema** `native` = the harness enforces the JSON schema, `validate` = schema appended to the prompt, reply validated client-side, one retry, then an error; **tools** `allowlist` = per-tool allow/deny (or no tools at all), `sandbox` = coarse sandbox only, `none` = cannot be restricted, so a no-tools call is refused unless the provider sets `allow_degrade = ["no_tools"]`; **cost** `reported` = USD from the provider, `priced` = tokens × `[backend.providers.<id>.pricing]`, `unknown` = printed as unknown, never `$0`. Any agent on the [ACP registry](https://agentclientprotocol.com/get-started/agents) that runs locally is added by config alone: `[backend.providers.<id>] adapter = "acp"`, `command = ["<agent>", "...", "{model}"]`.

### Role → tier (from `blitz.toml [models]`)

| Role | Tier | On `claude` | On `codex` | Used by |
|---|---|---|---|---|
| `researcher`, `critic`, `fact_checker`, `quality_judge`, `judge` | `standard` | `sonnet` (effort high) | `gpt-5.5` | consensus roles, judge ensemble, selector pairwise judges |
| `synthesizer`, `planner`, `verifier` | `deep` | `fable` (effort **max**) | `gpt-5.5` | final synthesis; Mythos planner + verifier; LLM agent planning |
| `executor`, `memory_ops`, `guard` | `fast` | `haiku` | `gpt-5.5` | Mythos executors; gmemory LLM hooks; cascade-guard LLM hooks (`[guard] mode = "max"`) |
| `*` (any other role) | `default` = `standard` | `sonnet` | `gpt-5.5` | — |

Resolution order (`backends/models.py:9-21`): `--model` / `BLITZ_MODEL` → `BLITZ_MODEL_<ROLE>` → explicit tier request (mythos.toml) → `[models].<role>` tier → `[models].default` tier → provider legacy `model` key → `ModelResolutionError` naming role, backend and tier. Never a silent default.

```bash
python orchestrator.py --list-models --backend claude   # prints the resolved table, no model call
python orchestrator.py --list-models --backend codex
```

### Plug-in recipes (copied from `blitz.toml`; no code change for any of them)

**1. Any other CLI — argv template (`generic_cli`)**

```toml
[backend.providers.mycli]
adapter = "generic_cli"
command = ["mycli", "--model", "{model}", "--prompt-file", "{prompt_file}", "--schema", "{schema_file}"]
[backend.providers.mycli.tiers]
fast = "mycli-small"
standard = "mycli-default"
deep = "mycli-large"
```

Placeholders: `{model} {prompt} {prompt_file} {system_prompt} {schema_file} {output_file} {effort} {cwd}`. Without `{prompt}`/`{prompt_file}` the prompt is piped on stdin; an element whose placeholder has no value is dropped together with the flag before it (`backends/adapters/templates.py`).

**2. Any local OpenAI-compatible server — sparkd, LM Studio, llama.cpp server, vLLM, `ollama /v1` (`openai_http`)**

```toml
[backend.providers.local]
adapter = "openai_http"
base_url = "http://localhost:8080/v1"
# api_key_env = "LOCAL_LLM_TOKEN"     # optional: NAME of an env var holding a bearer token
[backend.providers.local.tiers]
fast = "local-model"
standard = "local-model"
deep = "local-model"
```

**3. Ollama native API (`ollama_http`)**

```toml
[backend.providers.ollama]
adapter = "ollama_http"
base_url = "http://localhost:11434"
[backend.providers.ollama.tiers]
fast = "qwen2.5:7b"
standard = "qwen2.5:7b"
deep = "qwen2.5:7b"
```

Then `python orchestrator.py "topic" --backend local` (or `ollama`, `mycli`). `[backend] fallback = ["claude", "ollama"]` retries once on the next provider when a call fails for an "unavailable"-class reason (CLI missing, server down, rate-limited); timeouts and schema failures never fall back (`backends/registry.py:128-180`).

Optional per-model pricing (`[backend.providers.<id>.pricing."<model>"] input_per_mtok / output_per_mtok`) feeds cost reporting; absent, cost is `unknown` (a run with any uncosted call prints `>= $x`). Pin a role to another provider with `[models] judge_provider = "<id>"` (a cross-family judge is the one provider-layer change the evidence says helps: `docs/audit/2026-11-04/FRONTIER-RESEARCH.md`).

---

## Quick start

```bash
git clone https://github.com/Joona-t/blitz-swarm.git
cd blitz-swarm
pip install -e '.[dev]'          # pytest + pytest-asyncio; the core needs nothing beyond the stdlib
pytest -q                        # 996 passed, 17 skipped, ~14 s, no model call
```

Optional extras (graceful degradation when absent): `redis` (Redis blackboard, otherwise in-memory), `lancedb` + `sentence-transformers` (vector retrieval, otherwise FTS5 only), `scipy` (bench uses it when present; exact Student-t otherwise), `gepa` (only for the gated `scripts/optimize_prompts.py`). `anthropic` is not an extra: install it by hand only for `contrib/managed_agents` (paid, opt-in). Declared extras: `redis`, `memory`, `bench`, `gepa`, `dev` in `pyproject.toml`.

```bash
# Live Agentic Synchronisation mode (v0.6): all agents live, zero wave barrier, CRDT ClaimGraph
python orchestrator.py "Explain SQLite WAL mode internals" --mode sync --no-redis --max-concurrency 4

# Consensus mode on the default provider (blitz.toml: claude). Agents are subprocesses of your own CLI.
python orchestrator.py "Explain SQLite WAL mode internals" --no-redis

# Expose Blitz-Swarm as a zero-dependency stdio MCP server for Claude Code / Antigravity / Sparky
python mcp_server.py                                  # or `blitz-mcp` after pip install

# Same on Claude CLI; synthesizer on Fable 5.1
python orchestrator.py "Explain SQLite WAL mode internals" --backend claude --no-redis

# Dry run: plan + resolved model per agent, no model call
python orchestrator.py "Compare arguments for and against UBI" --backend claude --dry-run --no-llm-plan

# Mythos mode: planner/verifier on Fable 5.1 (claude deep tier) by default
python orchestrator.py "Implement and verify a binary search with loop invariants" --mode mythos
python orchestrator.py "x" --mode mythos --dry-run          # resolved models + budget, no model call

# Bench smoke (5 prompts) — needs a live backend; see METHODOLOGY
python -m bench.runner --filter-id s001 --filter-id s003 --filter-id s016 --filter-id s022 --filter-id s026 --budget 3.0

# MAST regression scoreboard (no model call)
python -m bench.mast_regression --write

# Migrate an old memory.db to the gmemory schema (idempotent, backs up to *.pre-gmemory.bak)
python scripts/migrate_memory_db.py --check
```

CLI flags: `--mode consensus|sync|mythos`, `--backend <provider id>`, `--model <model|tier>`, `--list-models`, `--max-rounds`, `--max-concurrency`, `--no-redis`, `--no-llm-plan`, `--quality-profile`, `--sandbox`, `--no-selector`, `--no-judge-ensemble`, `--no-cascade-guard`, `--no-grounding`, `--no-crux-routing`, `--no-post-audit`, `--dry-run`, `--verbose`; Mythos only: `--max-replans`, `--cost-ceiling`.

---

## Configuration

`blitz.toml` is the only place model names live; every key in it is read by something (core-loop-07) and the loader is strict — an unknown key, a wrong type or an undefined provider raises `ConfigError` naming path and key, never a silent default swap (`config.py:8-23`, `:214-260`). The full annotated file is 191 lines; the sections:

| Section | Keys | Read by |
|---|---|---|
| `[swarm]` | `max_rounds`, `timeout_seconds`, `max_agents` (enforced, `agents.py:303-320`), `quality_profile`, `domain`, `persona_critics` | orchestrator, agents |
| `[models]` | role → tier | `backends/models.py` |
| `[backend]` | `default`, `fallback` | registry |
| `[backend.providers.<id>]` | `adapter`, `tiers`, `effort`, `pricing`, `command`, `base_url`, `api_key_env`, `reasoning_effort`, `sandbox`, `approval_policy`, `ephemeral` | registry, adapters, metrics |
| `[guard]` | `enabled`, `mode` (`off/speed/balanced/strict` = heuristic word-overlap screen, logged as such; `max` = LLM claim decomposition on the `guard` tier) | `mechanisms/cascade_guard.py` |
| `[judge_ensemble]` | `enabled`, `n_judges`, `ks_threshold`, `ks_consecutive`, `min_rounds`, `halt` | orchestrator, judge_ensemble |
| `[selector]` | `enabled`, `granularity`, `n_judges` | selector_synth |
| `[memory]`, `[eviction]`, `[storage]`, `[redis]` | retrieval/promotion/eviction knobs, `sqlite_path`, `output_dir` | `gmemory/store.py`, blackboard |
| `[evolve]` | `enabled = false` (experimental gate), GEPA/AFlow caps | `evolve/`, `heterogeneity/`, `scripts/optimize_prompts.py` |

`mythos.toml` overlays Mythos mode only: `[models] backend / planner_model / executor_model / verifier_model` (tiers, not model names) and `[policies]` (replans, executors, cost/token ceilings, timeouts, verifier gates, `use_memory`).

---

## Testing

```bash
pytest -q            # 996 passed, 17 skipped
pytest --co -q       # 1013 collected
```

The 17 skips are MAST scenarios in `tests/bench/test_mast_regression.py` that the current detector rules are not expected to catch (plus optional-backend smoke tests when external binaries/daemons are absent); core tests require zero external dependencies. `tests/test_no_hardcoded_models.py` is the grep guard. CI: `.github/workflows/tests.yml`.

---

## Experimental and contrib

- **`evolve/` (GEPA adapter, AFlow MCTS, meta-loop) and `heterogeneity/cli_router.py` are experimental and unwired.** Nothing on the run path imports them; every entry point calls `evolve.require_enabled()` and raises `EvolveDisabled` unless `blitz.toml` has `[evolve] enabled = true` (`evolve/__init__.py:1-47`, `heterogeneity/cli_router.py:174-176`). `scripts/optimize_prompts.py` is a real, import-guarded GEPA driver behind the same gate. The recursion ladder (L1 nightly prompt/graph evolution, L2 weekly meta-loop, L3 human audit) is a design in `docs/research/PHASE_3_RECURSION.md`; none of it has run.
- **`contrib/managed_agents/`** is the one rule-#10 exception: Anthropic's Managed Agents beta bills per token through `ANTHROPIC_API_KEY`. It is opt-in, nothing in the repo imports it, and the network call is **not implemented** (`run_task` raises `NotImplementedError` with a client attached; the former fake `completed` path is gone). See `contrib/managed_agents/README.md`.
- **`jobs/`** is the 10M-token self-upgrade harness. Its code is merged and tested (84 tests); its live run on 2026-06-10 stalled at phase 1/5 and was not completed (per the 2026-10-11 audit's read of the gitignored `jobs/state/live-20260610.json`; no artifact of that run is in the repo).

---

## Honest limitations

Numbered detail in [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md).

1. **No live bench run exists.** Every mechanism and adapter is tested against fakes; no n≥20 slate run has been executed on any backend. The numbers in `docs/research/PHASE_0_BENCH.md` are plans, not measurements.
2. **mythos-bench results are stale.** The four rows in `mythos-bench/results/` (2026-05-10) were produced on the pre-v0.3 Claude path. Regenerating them needs live LLM runs and was deferred; do not cite them for v0.3.0.
3. **Memory has run in tests, not in the field.** The FTS5 round-trip, promotion gate, eviction and migration are tested on temp databases; no multi-run "compounding" effect has been measured.
4. **The judge is self-reported.** Quality scores come from an LLM judge on the same backend; no human evaluation, no inter-rater data.
5. **Cascade guard is heuristic unless `[guard] mode = "max"`.** `balanced` (the default) is a word-overlap screen and is logged as such.
6. **Judge ensemble is N identical models.** With one provider, the "ensemble" is three calls to the same model; heterogeneity per role is real only across tiers.
7. **Codex cost telemetry is absent.** Cost is `n/a` unless `[backend.providers.<id>.pricing]` is set; the Mythos cost ceiling is inert on such providers (the token ceiling is not).
8. **The upgrade job never completed** (phase 1/5, 2026-06-10).
9. **Recursion bound at L3**, and L1/L2 have never run.
10. **Gemini adapter is unverified** on the reference machine (model ids in `blitz.toml` are placeholders to adjust).

---

## Repository structure

```
blitz-swarm/
├── orchestrator.py              # entrypoint, run_swarm(), --mode mythos dispatch
├── agents.py                    # plan_agents (planner tier, heuristic fallback), BlitzAgent
├── consensus.py                 # unanimity, holdout override, final_votes, dissent
├── blackboard.py                # Redis blackboard + in-memory fallback, one interface
├── context.py                   # untrusted-data fences
├── config.py                    # strict blitz.toml loader
├── metrics.py                   # per-run record → output/metrics.jsonl (gitignored)
├── embedder.py                  # optional MiniLM wrapper (hash stub without it)
├── backends/                    # core contract, models.py resolver, registry, adapters/
├── mechanisms/                  # cascade_guard, judge_ensemble, selector_synth
├── gmemory/                     # the memory implementation (store.py is the surface)
├── memory/                      # 32-line re-export shim for old imports
├── mythos/  mythos.toml         # planner → executors → verifier mode
├── mythos-bench/                # task-spec bench for Mythos vs consensus (results stale, 2026-05-10)
├── prompts/                     # loader + general/ + crypto/ presets
├── bench/                       # slate, runner, MAST detectors, stats
├── jobs/                        # 10M-token upgrade harness (run incomplete)
├── evolve/  heterogeneity/      # EXPERIMENTAL, gated by [evolve] enabled
├── contrib/managed_agents/      # paid API, opt-in, not implemented
├── scripts/                     # migrate_memory_db.py, nightly-gmemory-aggregate.sh, optimize_prompts.py
├── docs/                        # MODELS, LIMITATIONS, CLAIMS_AND_EVIDENCE, ROADMAP, research/, plans/, data/
├── sync/                        # v0.6 CRDT ClaimGraph, reactive event bus, --mode sync engine, Mythos contract sync, diversity/alignment metrics
├── mcp_server.py                # zero-dependency stdlib JSON-RPC 2.0 MCP server (blitz-mcp)
├── tests/                       # 1013 collected (996 passed, 17 skipped)
├── BUGS_AND_ITERATIONS.md       # patch trail (BUG-001..005, ITER-AUDIT-1/2)
├── CHANGELOG.md
├── BLITZ-SWARM.md  MYTHOS-SWARM*.md   # founding design docs (historical, banner at top)
└── research.md  plan.md         # v0.2 research backbone and phase plan (historical)
```

---

## Citation

```bibtex
@software{tyrninoksa2026blitzswarm_v03,
  author  = {Tyrninoksa, Joona},
  title   = {Blitz-Swarm v0.3.0: Config-driven parallel multi-agent research swarm on local CLIs},
  year    = {2026},
  url     = {https://github.com/Joona-t/blitz-swarm},
  version = {0.3.0},
  license = {MIT}
}
```

Independent research artifact by a solo developer; not affiliated with any institution. Paper anchors in `docs/BIBLIOGRAPHY.md` (titles verified against arXiv on 2026-10-11).

---

## License

MIT. Build on it. Break it. Make it better. The recursion bound at L3 stays — humans audit anything beyond.
