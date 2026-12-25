"""Comprehensive tests for the opt-in Blitz-Swarm <-> Primordial bridge.

Covers:
  1. `build_providers_config` mapping across openai_http (and ollama_http),
     codex, gemini, generic_cli, and stub + strict rejection of claude/anthropic.
  2. `build_swarm_capabilities` least-privilege scoping and non-widening
     `child_profiles` enforcement.
  3. `inspect_primordial_store` read-only SQLite inspection for both v1.1
     schema-2 stores and v1.2 `swarm-2` stores (`g_boards`/`g_board_entries`),
     including provenance DAG traversal, retry vs uncertain intent separation,
     and WAL-safe read-only opening.
  4. `PrimordialBridge` execution against a local mock native AOT executable
     AND a local mock `.prm` `primordial` CLI package (with auto-locking).
  5. CLI `blitz primordial` / `orchestrator.py primordial` execution and
     `--inspect-only --json`.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import stat
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import orchestrator
from config import BackendConfig, BackendProviderConfig, BlitzConfig, ModelsConfig, load_config
from primordial_bridge import (
    PROVIDERS_SCHEMA,
    CapabilityDelegationError,
    PrimordialBridge,
    PrimordialBridgeError,
    PrimordialExecutionError,
    PrimordialRunReport,
    ProviderMappingError,
    build_providers_config,
    build_swarm_capabilities,
    inspect_primordial_store,
    validate_providers_config,
)

REPO = Path(__file__).resolve().parents[1]
PY = sys.executable


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _sample_blitz_config() -> BlitzConfig:
    cfg = BlitzConfig()
    cfg.swarm.timeout_seconds = 120
    cfg.swarm.synthesizer_timeout_seconds = 240
    cfg.swarm.planner_timeout_seconds = 180
    cfg.models = ModelsConfig(
        default="standard",
        roles={
            "researcher": "standard",
            "critic": "standard",
            "local_fast": "fast",
            "synthesizer": "deep",
            "tool_cli": "standard",
            "ollama_worker": "fast",
        },
        providers={
            "critic": "gemini",
            "local_fast": "local",
            "tool_cli": "mycli",
            "ollama_worker": "ollama",
        },
    )
    cfg.backend = BackendConfig(
        default="codex",
        providers={
            "codex": BackendProviderConfig(
                adapter="codex_cli",
                tiers={"fast": "codex-fast", "standard": "codex-std", "deep": "codex-deep"},
            ),
            "gemini": BackendProviderConfig(
                adapter="gemini_cli",
                tiers={"fast": "gemini-fast", "standard": "gemini-std", "deep": "gemini-deep"},
            ),
            "local": BackendProviderConfig(
                adapter="openai_http",
                base_url="http://127.0.0.1:8080/v1",
                tiers={"fast": "local-fast", "standard": "local-std", "deep": "local-deep"},
            ),
            "ollama": BackendProviderConfig(
                adapter="ollama_http",
                base_url="http://127.0.0.1:11434",
                tiers={"fast": "local-tag:7b", "standard": "local-tag:7b"},
            ),
            "mycli": BackendProviderConfig(
                adapter="generic_cli",
                command=["/usr/local/bin/my-local-cli", "--model", "{model}", "--prompt-file", "{prompt_file}"],
                tiers={"standard": "cli-std"},
            ),
        },
    )
    return cfg


def _art_id(text: str, sources: list[str]) -> tuple[str, str]:
    body = json.dumps({"sources": sources, "text": text}, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
    return f"sha256:{digest}", body


def _create_schema2_store(
    db_path: Path,
    run_id: str,
    *,
    with_v12_boards: bool = False,
    board_layout: str = "arch62",
    wal_mode: bool = False,
) -> dict[str, str]:
    """Create a realistic Primordial schema-2 (v1.1 or v1.2 swarm-2) SQLite store."""
    conn = sqlite3.connect(db_path)
    try:
        if wal_mode:
            conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        for ddl in (
            "CREATE TABLE artifacts (id TEXT PRIMARY KEY, body TEXT NOT NULL)",
            "CREATE TABLE g_runs (id TEXT PRIMARY KEY, identity TEXT NOT NULL, result TEXT)",
            "CREATE TABLE g_events (run TEXT REFERENCES g_runs(id), address TEXT, op TEXT NOT NULL, input_hash TEXT NOT NULL, result TEXT NOT NULL, PRIMARY KEY(run, address))",
            "CREATE TABLE g_intents (run TEXT REFERENCES g_runs(id), address TEXT, identity TEXT NOT NULL, PRIMARY KEY(run, address))",
            "CREATE TABLE g_provider_receipts (run TEXT, address TEXT, body TEXT NOT NULL, PRIMARY KEY(run, address))",
            "CREATE TABLE g_reconciliations (receipt_id TEXT PRIMARY KEY, run TEXT, address TEXT, evidence TEXT NOT NULL, UNIQUE(run, address))",
            "CREATE TABLE g_outbox (run TEXT, address TEXT, artifact TEXT REFERENCES artifacts(id), text TEXT NOT NULL, PRIMARY KEY(run, address))",
            "CREATE TABLE g_state (key TEXT PRIMARY KEY, value TEXT NOT NULL, version INTEGER NOT NULL)",
            "CREATE TABLE g_children (run TEXT, id TEXT, source TEXT NOT NULL, state TEXT NOT NULL, PRIMARY KEY(run, id))",
            "CREATE TABLE g_mailboxes (name TEXT PRIMARY KEY, capacity INTEGER NOT NULL, version INTEGER NOT NULL, next_sequence INTEGER NOT NULL)",
            "CREATE TABLE g_messages (mailbox TEXT REFERENCES g_mailboxes(name), message_id TEXT, sequence INTEGER NOT NULL, artifact TEXT REFERENCES artifacts(id), fingerprint TEXT NOT NULL, consumed INTEGER NOT NULL, PRIMARY KEY(mailbox, message_id), UNIQUE(mailbox, sequence))",
        ):
            conn.execute(ddl)
        conn.execute("PRAGMA user_version=2")

        seed_id, seed_body = _art_id("seed prompt", [])
        derived_id, derived_body = _art_id("research finding", [seed_id])
        board_art_id, board_art_body = _art_id("board evidence", [derived_id])
        for aid, abody in ((seed_id, seed_body), (derived_id, derived_body), (board_art_id, board_art_body)):
            conn.execute("INSERT INTO artifacts VALUES (?, ?)", (aid, abody))

        run_identity = json.dumps(
            {
                "semantics": "primordial-general-1",
                "closure_hash": "a" * 64,
                "inputs": {"topic": "sqlite durability"},
                "entry": "main",
                "adapter": "provider-pool-v1:" + "b" * 64,
            },
            sort_keys=True,
        )
        run_result = json.dumps({"$opaque": "Artifact<Text>", "id": derived_id})
        conn.execute("INSERT INTO g_runs VALUES (?, ?, ?)", (run_id, run_identity, run_result))

        conn.execute(
            "INSERT INTO g_events VALUES (?, ?, ?, ?, ?)",
            (
                run_id,
                "sync_swarm:10:1",
                "remember",
                "h1",
                json.dumps({"$opaque": "Artifact<Text>", "id": seed_id}),
            ),
        )
        conn.execute(
            "INSERT INTO g_events VALUES (?, ?, ?, ?, ?)",
            (
                run_id,
                "sync_swarm:20:1",
                "derive_on",
                "h2",
                json.dumps({"$opaque": "Artifact<Text>", "id": derived_id}),
            ),
        )
        # Completed intent + its retry marker + one uncertain (unfinished) intent
        conn.execute(
            "INSERT INTO g_intents VALUES (?, ?, ?)",
            (run_id, "sync_swarm:20:1", json.dumps({"role": "researcher", "source": seed_id})),
        )
        conn.execute(
            "INSERT INTO g_intents VALUES (?, ?, ?)",
            (run_id, "sync_swarm:20:1/retry/2", json.dumps({"kind": "provider-fault", "attempt": 2})),
        )
        conn.execute(
            "INSERT INTO g_intents VALUES (?, ?, ?)",
            (run_id, "sync_swarm:30:1", json.dumps({"role": "critic", "source": derived_id})),
        )
        conn.execute(
            "INSERT INTO g_provider_receipts VALUES (?, ?, ?)",
            (
                run_id,
                "sync_swarm:20:1",
                json.dumps({"role": "researcher", "answer_artifact": derived_id, "usage": {"tokens": 42}}),
            ),
        )
        conn.execute(
            "INSERT INTO g_outbox VALUES (?, ?, ?, ?)",
            (run_id, "sync_swarm:40:1", derived_id, "research finding"),
        )
        conn.execute(
            "INSERT INTO g_children VALUES (?, ?, ?, ?)",
            (
                run_id,
                "child-1",
                json.dumps({"kind": "task", "callee": "sync_swarm::researcher_worker"}),
                "done",
            ),
        )

        if with_v12_boards:
            if board_layout == "v12_live":
                # Exact Primordial v1.2 `board.py` DDL (`board, seq, author, kind, payload, fingerprint`)
                conn.execute(
                    "CREATE TABLE g_boards (name TEXT PRIMARY KEY, capacity INTEGER NOT NULL, "
                    "type_hash TEXT NOT NULL, type_spec TEXT NOT NULL, next_seq INTEGER NOT NULL)"
                )
                conn.execute(
                    "CREATE TABLE g_board_entries (board TEXT REFERENCES g_boards(name), "
                    "seq INTEGER NOT NULL, author TEXT NOT NULL, kind TEXT NOT NULL, "
                    "payload TEXT NOT NULL, fingerprint TEXT NOT NULL, PRIMARY KEY(board, seq))"
                )
                conn.execute(
                    "INSERT INTO g_boards VALUES (?, ?, ?, ?, ?)",
                    ("claims", 10000, "c" * 64, json.dumps({"type": "SwarmEvent", "root": "Text", "defs": {}}), 3),
                )
                conn.execute(
                    "INSERT INTO g_board_entries VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        "claims",
                        1,
                        "child-1",
                        "ClaimProposed",
                        json.dumps({"claim_id": "c1", "evidence": {"$opaque": "Artifact<Text>", "id": board_art_id}}),
                        "fp1",
                    ),
                )
                conn.execute(
                    "INSERT INTO g_board_entries VALUES (?, ?, ?, ?, ?, ?)",
                    ("claims", 2, "child-2", "VoteCast", json.dumps({"ready": True}), "fp2"),
                )
            elif board_layout == "arch62":
                conn.execute(
                    "CREATE TABLE g_boards (name TEXT PRIMARY KEY, capacity INTEGER NOT NULL, "
                    "type_hash TEXT NOT NULL, type_spec TEXT NOT NULL, next_seq INTEGER NOT NULL)"
                )
                conn.execute(
                    "CREATE TABLE g_board_entries (board TEXT REFERENCES g_boards(name), "
                    "entry_id TEXT NOT NULL, seq INTEGER NOT NULL, author TEXT NOT NULL, "
                    "payload TEXT NOT NULL, fingerprint TEXT NOT NULL, "
                    "PRIMARY KEY(board, entry_id), UNIQUE(board, seq))"
                )
                conn.execute(
                    "INSERT INTO g_boards VALUES (?, ?, ?, ?, ?)",
                    ("claims", 256, "c" * 64, json.dumps({"type": "SwarmEvent", "root": "Text", "defs": {}}), 3),
                )
                conn.execute(
                    "INSERT INTO g_board_entries VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        "claims",
                        "prop:r0:c1",
                        1,
                        "child-1",
                        json.dumps({"claim_id": "c1", "evidence": {"$opaque": "Artifact<Text>", "id": board_art_id}}),
                        "fp1",
                    ),
                )
                conn.execute(
                    "INSERT INTO g_board_entries VALUES (?, ?, ?, ?, ?, ?)",
                    ("claims", "vote:critic0", 2, "child-2", json.dumps({"ready": True}), "fp2"),
                )
            else:
                # Alternative v1.2 schema layout with `run` and `kind` columns
                conn.execute(
                    "CREATE TABLE g_boards (name TEXT PRIMARY KEY, type_hash TEXT NOT NULL, "
                    "type_spec TEXT NOT NULL, next_seq INTEGER NOT NULL)"
                )
                conn.execute(
                    "CREATE TABLE g_board_entries (run TEXT, board TEXT, seq INTEGER NOT NULL, "
                    "author TEXT NOT NULL, kind TEXT NOT NULL, payload TEXT NOT NULL, "
                    "PRIMARY KEY(run, board, seq))"
                )
                conn.execute(
                    "INSERT INTO g_boards VALUES (?, ?, ?, ?)",
                    ("claims", "d" * 64, json.dumps({"type": "Claim", "root": "Text", "defs": {}}), 2),
                )
                conn.execute(
                    "INSERT INTO g_board_entries VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        run_id,
                        "claims",
                        1,
                        "researcher_0",
                        "ClaimProposed",
                        json.dumps({"claim_id": "c1", "artifact": {"$opaque": "Artifact<Text>", "id": board_art_id}}),
                    ),
                )
                # Another run's entry must be filtered out when `run` column exists
                conn.execute(
                    "INSERT INTO g_board_entries VALUES (?, ?, ?, ?, ?, ?)",
                    ("other-run", "claims", 1, "r_other", "ClaimProposed", json.dumps({"claim_id": "other"})),
                )

        conn.commit()
        if wal_mode:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        conn.close()

    return {"seed_id": seed_id, "derived_id": derived_id, "board_art_id": board_art_id}


def _write_executable(path: Path, script: str) -> Path:
    path.write_text(f"#!{PY}\n" + textwrap.dedent(script).lstrip(), encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


# ---------------------------------------------------------------------------
# 1. build_providers_config tests
# ---------------------------------------------------------------------------


def test_build_providers_config_maps_all_five_non_claude_kinds():
    cfg = _sample_blitz_config()
    role_map = {
        "researcher": {"provider": "codex", "max_calls": 24, "max_output_bytes": 262144},
        "critic": {"provider": "gemini", "max_calls": 18, "timeout": 90},
        "local_fast": {"provider": "local", "max_calls": 40},
        "ollama_worker": "ollama",
        "tool_cli": "mycli",
        "smoke": {"provider": "stub", "max_calls": 50},
    }
    out = build_providers_config(cfg, role_map=role_map)

    assert out["schema"] == PROVIDERS_SCHEMA == "primordial-providers-1"
    assert out["default"] == "researcher"
    roles = out["roles"]
    assert set(roles) == {"researcher", "critic", "local_fast", "ollama_worker", "tool_cli", "smoke"}

    assert roles["researcher"] == {
        "kind": "codex",
        "model": "codex-std",
        "timeout": 120,
        "max_calls": 24,
        "max_output_bytes": 262144,
    }
    assert roles["critic"] == {
        "kind": "gemini",
        "model": "gemini-std",
        "timeout": 90,
        "max_calls": 18,
    }
    assert roles["local_fast"] == {
        "kind": "openai_http",
        "url": "http://127.0.0.1:8080/v1/chat/completions",
        "model": "local-fast",
        "timeout": 120,
        "max_calls": 40,
    }
    assert "executable" not in roles["local_fast"]

    # Ollama maps cleanly to OpenAI-compatible /v1/chat/completions endpoint
    assert roles["ollama_worker"]["kind"] == "openai_http"
    assert roles["ollama_worker"]["url"] == "http://127.0.0.1:11434/v1/chat/completions"
    assert roles["ollama_worker"]["model"] == "local-tag:7b"

    # generic_cli emits executable and omits model & url per Primordial providers.py contract
    assert roles["tool_cli"]["kind"] == "generic_cli"
    assert roles["tool_cli"]["executable"] == "/usr/local/bin/my-local-cli"
    assert "model" not in roles["tool_cli"]
    assert "url" not in roles["tool_cli"]

    # stub emits neither executable, url, nor model
    assert roles["smoke"]["kind"] == "stub"
    assert roles["smoke"]["max_calls"] == 50
    for forbidden in ("executable", "url", "model"):
        assert forbidden not in roles["smoke"]


def test_build_providers_config_derives_roles_from_shipped_blitz_toml():
    cfg = load_config(REPO / "blitz.toml")
    out = build_providers_config(cfg)
    assert out["schema"] == "primordial-providers-1"
    assert out["default"] == "researcher"
    assert "researcher" in out["roles"]
    assert "synthesizer" in out["roles"]
    assert out["roles"]["researcher"]["kind"] == "codex"
    assert out["roles"]["synthesizer"]["timeout"] == cfg.swarm.synthesizer_timeout_seconds


def test_build_providers_config_respects_role_pins_and_env_override():
    cfg = _sample_blitz_config()
    out = build_providers_config(cfg, env={"BLITZ_MODEL_RESEARCHER": "deep"})
    assert out["roles"]["researcher"]["kind"] == "codex"
    assert out["roles"]["researcher"]["model"] == "codex-deep"
    assert out["roles"]["critic"]["kind"] == "gemini"
    assert out["roles"]["critic"]["model"] == "gemini-std"
    assert out["roles"]["local_fast"]["kind"] == "openai_http"


@pytest.mark.parametrize(
    "bad_role_map",
    [
        {"researcher": "claude"},
        {"researcher": {"kind": "claude"}},
        {"researcher": {"kind": "claude_cli"}},
        {"researcher": {"kind": "anthropic"}},
        {"researcher": {"provider": "claude"}},
        {"researcher": {"kind": "generic_cli", "executable": "/usr/local/bin/claude"}},
        {"researcher": {"kind": "generic_cli", "executable": "/opt/bin/claude.sh"}},
        {"researcher": {"kind": "generic_cli", "executable": r"C:\tools\claude.exe"}},
        {"researcher": {"kind": "generic_cli", "executable": "claude.exe"}},
        {"claude": {"kind": "stub"}},
    ],
)
def test_build_providers_config_rejects_claude_everywhere(bad_role_map):
    cfg = _sample_blitz_config()
    with pytest.raises(ProviderMappingError, match="(?i)forbidden|claude"):
        build_providers_config(cfg, role_map=bad_role_map)


def test_build_providers_config_rejects_claude_in_blitz_config():
    cfg = _sample_blitz_config()
    cfg.backend.providers["claude"] = BackendProviderConfig(adapter="claude_cli", model="m")
    with pytest.raises(ProviderMappingError, match="(?i)forbidden|claude"):
        build_providers_config(cfg)

    cfg2 = _sample_blitz_config()
    cfg2.backend.default = "claude"
    with pytest.raises(ProviderMappingError, match="(?i)forbidden|claude"):
        build_providers_config(cfg2)


def test_validate_providers_config_rejects_bad_schema_and_claude():
    with pytest.raises(ProviderMappingError, match="schema"):
        validate_providers_config({"schema": "wrong-1", "default": "r", "roles": {"r": {"kind": "stub"}}})
    with pytest.raises(ProviderMappingError, match="(?i)forbidden|claude"):
        validate_providers_config(
            {"schema": "primordial-providers-1", "default": "r", "roles": {"r": {"kind": "claude"}}}
        )


def test_build_providers_config_rejects_invalid_urls_and_budgets():
    cfg = _sample_blitz_config()
    with pytest.raises(ProviderMappingError, match="URL"):
        build_providers_config(
            cfg, role_map={"bad": {"kind": "openai_http", "url": "http://user:secret@127.0.0.1:8080/v1"}}
        )
    with pytest.raises(ProviderMappingError, match="colons"):
        build_providers_config(cfg, role_map={"bad": {"kind": "codex", "model": "bad:tag"}})
    with pytest.raises(ProviderMappingError, match="nonnegative integer"):
        build_providers_config(cfg, role_map={"bad": {"kind": "stub", "max_calls": -1}})
    with pytest.raises(ProviderMappingError, match="nonnegative integer"):
        build_providers_config(cfg, role_map={"bad": {"kind": "stub", "max_calls": True}})
    with pytest.raises(ProviderMappingError, match="positive integer"):
        build_providers_config(cfg, role_map={"bad": {"kind": "stub", "max_output_bytes": 0}})
    ok = build_providers_config(
        cfg,
        role_map={"ok": {"kind": "stub", "max_output_bytes": 4096, "max_role_output_bytes": 16384}},
    )
    assert ok["roles"]["ok"]["max_output_bytes"] == 4096
    assert ok["roles"]["ok"]["max_role_output_bytes"] == 16384


# ---------------------------------------------------------------------------
# 2. build_swarm_capabilities & non-widening child profile tests
# ---------------------------------------------------------------------------


def test_build_swarm_capabilities_least_privilege_and_valid_attenuation():
    caps = build_swarm_capabilities(
        roles=["researcher", "critic", "synthesizer"],
        boards=["claims", "contracts"],
        child_profiles={
            "researcher_worker": {
                "grants": {
                    "model.call": ["researcher"],
                    "store.read": ["default"],
                    "store.write": ["default"],
                    "board.write": ["claims"],
                }
            },
            # Shorthand direct grant dict also accepted and normalized to {"grants": ...}
            "critic_worker": {
                "model.call": ["critic"],
                "store.read": ["default"],
                "board.read": ["claims"],
                "board.write": ["claims"],
            },
        },
        allow_outbox=False,
        board_capacities={"claims": 256},
    )

    grants = caps["grants"]
    assert grants["model.call"] == ["critic", "researcher", "synthesizer"]
    assert grants["board.read"] == ["claims", "contracts"]
    assert grants["board.write"] == ["claims", "contracts"]
    assert grants["store.read"] == ["default"]
    assert grants["store.write"] == ["default"]
    assert grants["task.spawn"] == ["default"]
    assert grants["task.join"] == ["default"]
    assert grants["task.cancel"] == ["default"]
    assert "outbox.write" not in grants
    assert caps["boards"] == {"claims": {"capacity": 256}}
    assert caps["child_profiles"]["researcher_worker"]["grants"]["model.call"] == ["researcher"]
    assert caps["child_profiles"]["critic_worker"]["grants"]["board.read"] == ["claims"]

    # Opt-in outbox
    caps_outbox = build_swarm_capabilities(roles=["synthesizer"], boards=[], allow_outbox=True)
    assert caps_outbox["grants"]["outbox.write"] == ["default"]
    assert "board.read" not in caps_outbox["grants"]
    assert "board.write" not in caps_outbox["grants"]


@pytest.mark.parametrize(
    "bad_profile, expected_msg",
    [
        # Ungranted effect (outbox.write withheld by default)
        ({"esc": {"grants": {"outbox.write": ["default"]}}}, "widens authority"),
        # Ungranted role
        ({"esc": {"grants": {"model.call": ["critic"]}}}, "widens authority"),
        # Ungranted board
        ({"esc": {"grants": {"board.write": ["secrets"]}}}, "widens authority"),
        # Wildcard minting from scoped parent
        ({"esc": {"grants": {"model.call": ["*"]}}}, "wildcard"),
        # Unknown effect
        ({"esc": {"grants": {"shell.exec": ["default"]}}}, "Unknown Primordial effect"),
        # Empty resource scope
        ({"esc": {"grants": {"model.call": []}}}, "non-empty"),
    ],
)
def test_build_swarm_capabilities_rejects_widening_child_profiles(bad_profile, expected_msg):
    with pytest.raises(CapabilityDelegationError, match=expected_msg):
        build_swarm_capabilities(
            roles=["researcher"],
            boards=["claims"],
            child_profiles=bad_profile,
            allow_outbox=False,
        )


def test_build_swarm_capabilities_rejects_wildcard_or_claude_role():
    with pytest.raises(CapabilityDelegationError):
        build_swarm_capabilities(roles=["*"], boards=["claims"])
    with pytest.raises(ProviderMappingError, match="(?i)forbidden|claude"):
        build_swarm_capabilities(roles=["claude"], boards=["claims"])


# ---------------------------------------------------------------------------
# 3. inspect_primordial_store tests (v1.1 schema-2 and v1.2 swarm-2)
# ---------------------------------------------------------------------------


def test_inspect_primordial_store_v11_schema2_and_read_only_safety(tmp_path):
    db = tmp_path / "v11.sqlite"
    ids = _create_schema2_store(db, "run-v11", with_v12_boards=False, wal_mode=True)
    # Remove any -wal/-shm sidecars and make read-only to prove immutable read-only open creates nothing.
    for sidecar in (Path(f"{db}-wal"), Path(f"{db}-shm")):
        if sidecar.exists():
            sidecar.unlink()
    db.chmod(0o444)
    try:
        info = inspect_primordial_store(db, "run-v11")
    finally:
        db.chmod(0o644)

    assert not Path(f"{db}-wal").exists()
    assert not Path(f"{db}-shm").exists()
    assert info["schema_version"] == 2
    assert info["schema_extensions"] == []
    assert info["run_id"] == "run-v11"
    assert info["events_count"] == 2
    assert len(info["intents"]) == 2
    assert len(info["retries"]) == 1
    assert info["uncertain_intents"] == ["sync_swarm:30:1"]
    assert len(info["provider_receipts"]) == 1
    assert info["provider_receipts"][0]["body"]["role"] == "researcher"
    assert info["artifacts_count"] == 3
    assert info["provenance_dag"][ids["derived_id"]] == [ids["seed_id"]]
    assert ids["seed_id"] in info["run_artifact_ids"]
    assert ids["derived_id"] in info["run_artifact_ids"]
    assert info["boards"] == []
    assert info["board_entries"] == []
    assert info["board_entries_count"] == 0


@pytest.mark.parametrize("layout", ["v12_live", "arch62", "brief70"])
def test_inspect_primordial_store_v12_swarm2_boards_and_provenance(tmp_path, layout):
    db = tmp_path / f"v12_{layout}.sqlite"
    ids = _create_schema2_store(db, "run-v12", with_v12_boards=True, board_layout=layout)

    info = inspect_primordial_store(db, "run-v12")
    assert info["schema_extensions"] == ["swarm-2"]
    assert len(info["boards"]) == 1
    assert info["boards"][0]["name"] == "claims"
    assert isinstance(info["boards"][0]["type_spec"], dict)

    if layout in ("v12_live", "arch62"):
        assert info["board_entries_count"] == 2
        assert [e["seq"] for e in info["board_entries"]] == [1, 2]
        assert info["board_entries"][0]["payload"]["claim_id"] == "c1"
        if layout == "v12_live":
            assert [e["kind"] for e in info["board_entries"]] == ["ClaimProposed", "VoteCast"]
    else:
        # Filtered by `run` column so `other-run` is excluded
        assert info["board_entries_count"] == 1
        assert info["board_entries"][0]["kind"] == "ClaimProposed"

    # Provenance closure walks through Artifact<Text> references inside board entry payloads
    assert ids["board_art_id"] in info["run_artifact_ids"]
    assert ids["derived_id"] in info["run_artifact_ids"]
    assert ids["seed_id"] in info["run_artifact_ids"]


def test_inspect_primordial_store_error_paths(tmp_path):
    with pytest.raises(PrimordialBridgeError, match="not found"):
        inspect_primordial_store(tmp_path / "missing.sqlite", "r1")

    legacy = tmp_path / "schema1.sqlite"
    conn = sqlite3.connect(legacy)
    conn.execute("PRAGMA user_version=1")
    conn.close()
    with pytest.raises(PrimordialBridgeError, match="schema version 1"):
        inspect_primordial_store(legacy, "r1")

    db = tmp_path / "v11.sqlite"
    _create_schema2_store(db, "run-1")
    with pytest.raises(PrimordialBridgeError, match="not found"):
        inspect_primordial_store(db, "nonexistent-run")


# ---------------------------------------------------------------------------
# 4. PrimordialBridge execution tests (mock native binary + mock .prm CLI)
# ---------------------------------------------------------------------------


@pytest.mark.spawns_subprocess
def test_primordial_bridge_executes_mock_native_binary_and_inspects_store(tmp_path):
    captured_path = tmp_path / "captured_args.json"
    mock_bin = _write_executable(
        tmp_path / "mock_swarm_bin",
        f"""
        import argparse, hashlib, json, sqlite3, sys
        from pathlib import Path

        p = argparse.ArgumentParser()
        p.add_argument("--store", required=True)
        p.add_argument("--run-id", required=True)
        p.add_argument("--providers-config", required=True)
        p.add_argument("--capabilities", required=True)
        p.add_argument("--inputs", required=True)
        p.add_argument("--detached-calls", action="store_true")
        p.add_argument("--max-concurrency", type=int, default=None)
        p.add_argument("--json", action="store_true")
        args = p.parse_args()

        providers = json.loads(Path(args.providers_config).read_text(encoding="utf-8"))
        caps = json.loads(Path(args.capabilities).read_text(encoding="utf-8"))
        Path({str(captured_path)!r}).write_text(json.dumps({{
            "providers": providers,
            "caps": caps,
            "inputs": json.loads(args.inputs),
            "detached_calls": args.detached_calls,
            "max_concurrency": args.max_concurrency,
        }}), encoding="utf-8")

        conn = sqlite3.connect(args.store)
        conn.execute("PRAGMA user_version=2")
        conn.execute("CREATE TABLE IF NOT EXISTS artifacts (id TEXT PRIMARY KEY, body TEXT NOT NULL)")
        conn.execute("CREATE TABLE IF NOT EXISTS g_runs (id TEXT PRIMARY KEY, identity TEXT NOT NULL, result TEXT)")
        conn.execute("CREATE TABLE IF NOT EXISTS g_events (run TEXT, address TEXT, op TEXT NOT NULL, input_hash TEXT NOT NULL, result TEXT NOT NULL, PRIMARY KEY(run, address))")
        conn.execute("CREATE TABLE IF NOT EXISTS g_intents (run TEXT, address TEXT, identity TEXT NOT NULL, PRIMARY KEY(run, address))")
        conn.execute("CREATE TABLE IF NOT EXISTS g_provider_receipts (run TEXT, address TEXT, body TEXT NOT NULL, PRIMARY KEY(run, address))")
        conn.execute("CREATE TABLE IF NOT EXISTS g_boards (name TEXT PRIMARY KEY, capacity INTEGER NOT NULL, type_hash TEXT NOT NULL, type_spec TEXT NOT NULL, next_seq INTEGER NOT NULL)")
        conn.execute("CREATE TABLE IF NOT EXISTS g_board_entries (board TEXT, entry_id TEXT NOT NULL, seq INTEGER NOT NULL, author TEXT NOT NULL, payload TEXT NOT NULL, fingerprint TEXT NOT NULL, PRIMARY KEY(board, entry_id))")

        body = json.dumps({{"sources": [], "text": "verified synthesis"}}, sort_keys=True, separators=(",", ":"))
        aid = "sha256:" + hashlib.sha256(body.encode()).hexdigest()
        conn.execute("INSERT OR REPLACE INTO artifacts VALUES (?, ?)", (aid, body))
        res_val = {{"summary": "consensus reached", "artifact": aid}}
        conn.execute("INSERT OR REPLACE INTO g_runs VALUES (?, ?, ?)", (args.run_id, json.dumps({{"entry": "main"}}), json.dumps(res_val)))
        conn.execute("INSERT OR REPLACE INTO g_events VALUES (?, ?, ?, ?, ?)", (args.run_id, "m:1:1", "derive_on", "h1", json.dumps(aid)))
        conn.execute("INSERT OR REPLACE INTO g_intents VALUES (?, ?, ?)", (args.run_id, "m:1:1", json.dumps({{"role": "researcher"}})))
        conn.execute("INSERT OR REPLACE INTO g_provider_receipts VALUES (?, ?, ?)", (args.run_id, "m:1:1", json.dumps({{"role": "researcher"}})))
        conn.execute("INSERT OR REPLACE INTO g_boards VALUES (?, ?, ?, ?, ?)", ("claims", 128, "e" * 64, json.dumps({{"type": "Text"}}), 2))
        conn.execute("INSERT OR REPLACE INTO g_board_entries VALUES (?, ?, ?, ?, ?, ?)", ("claims", "e1", 1, "r0", json.dumps({{"claim": "SQLite WAL"}}), "fp1"))
        conn.commit()
        conn.close()

        print(json.dumps({{"status": "complete", "run_id": args.run_id, "result": res_val}}))
        """,
    )

    bridge = PrimordialBridge(_sample_blitz_config())
    store_path = tmp_path / "run.sqlite"
    report = bridge.run(
        mock_bin,
        store_path=store_path,
        run_id="native-run-01",
        inputs={"topic": "SQLite WAL"},
        boards=["claims"],
        role_map={"researcher": "codex", "critic": "gemini"},
        child_profiles={"researcher_worker": {"model.call": ["researcher"], "board.write": ["claims"]}},
        detached_calls=True,
        max_concurrency=6,
    )

    assert isinstance(report, PrimordialRunReport)
    assert report.status == "complete"
    assert report.returncode == 0
    assert report.run_id == "native-run-01"
    assert report.store_path == str(store_path)
    assert report.result["summary"] == "consensus reached"
    assert report.events_count == 1
    assert report.artifacts_count == 1
    assert len(report.board_entries) == 1
    assert report.board_entries[0]["payload"] == {"claim": "SQLite WAL"}
    assert report.uncertain_intents == []
    assert "consensus reached" in report.raw_output

    captured = json.loads(captured_path.read_text(encoding="utf-8"))
    assert captured["providers"]["schema"] == "primordial-providers-1"
    assert set(captured["providers"]["roles"]) == {"researcher", "critic"}
    assert captured["caps"]["grants"]["model.call"] == ["critic", "researcher"]
    assert captured["caps"]["grants"]["board.write"] == ["claims"]
    assert "outbox.write" not in captured["caps"]["grants"]
    assert captured["detached_calls"] is True
    assert captured["max_concurrency"] == 6
    assert captured["inputs"] == {"topic": "SQLite WAL"}


@pytest.mark.spawns_subprocess
def test_primordial_bridge_executes_prm_source_with_auto_lock(tmp_path):
    # Create a mock `primordial` package under `<primordial_root>/language/primordial/__main__.py`
    pkg_dir = tmp_path / "mock_primordial" / "language" / "primordial"
    pkg_dir.mkdir(parents=True)
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    invocations_log = tmp_path / "invocations.jsonl"
    (pkg_dir / "__main__.py").write_text(
        textwrap.dedent(
            f"""
            import argparse, json, sqlite3, sys
            from pathlib import Path

            log = Path({str(invocations_log)!r})
            with log.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(sys.argv[1:]) + "\\n")

            cmd = sys.argv[1]
            if cmd == "lock":
                p = argparse.ArgumentParser()
                p.add_argument("cmd")
                p.add_argument("file")
                p.add_argument("--root")
                p.add_argument("--output", required=True)
                p.add_argument("--update", action="store_true")
                p.add_argument("--json", action="store_true")
                a = p.parse_args()
                Path(a.output).write_text(json.dumps({{"lock": "ok", "file": a.file}}), encoding="utf-8")
                print(json.dumps({{"status": "locked", "output": a.output}}))
                raise SystemExit(0)

            if cmd == "run":
                p = argparse.ArgumentParser()
                p.add_argument("cmd")
                p.add_argument("file")
                p.add_argument("--root")
                p.add_argument("--lock", required=True)
                p.add_argument("--store", required=True)
                p.add_argument("--run-id", required=True)
                p.add_argument("--providers-config", required=True)
                p.add_argument("--capabilities", required=True)
                p.add_argument("--inputs", required=True)
                p.add_argument("--json", action="store_true")
                a = p.parse_args()
                assert Path(a.lock).is_file(), "auto-generated lockfile missing"
                conn = sqlite3.connect(a.store)
                conn.execute("PRAGMA user_version=2")
                conn.execute("CREATE TABLE artifacts (id TEXT PRIMARY KEY, body TEXT NOT NULL)")
                conn.execute("CREATE TABLE g_runs (id TEXT PRIMARY KEY, identity TEXT NOT NULL, result TEXT)")
                conn.execute("CREATE TABLE g_events (run TEXT, address TEXT, op TEXT NOT NULL, input_hash TEXT NOT NULL, result TEXT NOT NULL, PRIMARY KEY(run, address))")
                conn.execute("CREATE TABLE g_intents (run TEXT, address TEXT, identity TEXT NOT NULL, PRIMARY KEY(run, address))")
                conn.execute("CREATE TABLE g_provider_receipts (run TEXT, address TEXT, body TEXT NOT NULL, PRIMARY KEY(run, address))")
                conn.execute("INSERT INTO g_runs VALUES (?, ?, ?)", (a.run_id, "{{}}", json.dumps({{"ok": True}})))
                conn.execute("INSERT INTO g_events VALUES (?, ?, ?, ?, ?)", (a.run_id, "demo:1:1", "remember", "h", json.dumps("v")))
                conn.commit()
                conn.close()
                print(json.dumps({{"status": "complete", "run_id": a.run_id, "result": {{"ok": True}}}}))
                raise SystemExit(0)

            raise SystemExit(2)
            """
        ).lstrip(),
        encoding="utf-8",
    )

    prm_file = tmp_path / "demo.prm"
    prm_file.write_text("module demo;\ntask main() -> I64 { return 1; }\n", encoding="utf-8")

    bridge = PrimordialBridge(_sample_blitz_config(), primordial_root=tmp_path / "mock_primordial")
    report = bridge.run(
        prm_file,
        store_path=tmp_path / "prm.sqlite",
        run_id="prm-run-01",
        role_map={"researcher": "stub"},
    )
    assert report.status == "complete"
    assert report.result == {"ok": True}
    assert report.events_count == 1

    calls = [json.loads(line) for line in invocations_log.read_text(encoding="utf-8").splitlines()]
    assert [c[0] for c in calls] == ["lock", "run"]
    assert "--lock" in calls[1]
    assert "--providers-config" in calls[1]
    assert "--capabilities" in calls[1]


def test_primordial_bridge_rejects_bad_arguments_before_spawn(tmp_path):
    bridge = PrimordialBridge(_sample_blitz_config())
    with pytest.raises(PrimordialExecutionError, match="not found"):
        bridge.run(tmp_path / "missing.prm", store_path=tmp_path / "s.sqlite", run_id="r1")

    non_exec = tmp_path / "not_exec_bin"
    non_exec.write_text("echo hi\n", encoding="utf-8")
    non_exec.chmod(0o644)
    with pytest.raises(PrimordialExecutionError, match="not executable"):
        bridge.run(non_exec, store_path=tmp_path / "s.sqlite", run_id="r1")

    prm = tmp_path / "ok.prm"
    prm.write_text("module ok;\n", encoding="utf-8")
    with pytest.raises(PrimordialExecutionError, match="run_id"):
        bridge.run(prm, store_path=tmp_path / "s.sqlite", run_id="../bad")
    with pytest.raises(PrimordialExecutionError, match="max_concurrency"):
        bridge.run(prm, store_path=tmp_path / "s.sqlite", run_id="r1", max_concurrency=999)


# ---------------------------------------------------------------------------
# 5. CLI integration tests (`blitz primordial` / `orchestrator.py primordial`)
# ---------------------------------------------------------------------------


@pytest.mark.spawns_subprocess
def test_cli_primordial_inspect_only_json_via_orchestrator_subprocess(tmp_path):
    db = tmp_path / "cli_v12.sqlite"
    _create_schema2_store(db, "cli-run-1", with_v12_boards=True, board_layout="arch62")

    proc = subprocess.run(
        [
            PY,
            str(REPO / "orchestrator.py"),
            "primordial",
            "--inspect-only",
            "--store",
            str(db),
            "--run-id",
            "cli-run-1",
            "--json",
        ],
        capture_output=True,
        text=True,
        timeout=30,
        cwd=str(tmp_path),
    )
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    payload = json.loads(proc.stdout)
    assert payload["run_id"] == "cli-run-1"
    assert payload["schema_version"] == 2
    assert payload["schema_extensions"] == ["swarm-2"]
    assert payload["events_count"] == 2
    assert payload["board_entries_count"] == 2
    assert payload["uncertain_intents"] == ["sync_swarm:30:1"]
    assert payload["artifacts_count"] == 3


def test_cli_primordial_inspect_only_in_process_and_error_handling(tmp_path, capsys):
    db = tmp_path / "inproc.sqlite"
    _create_schema2_store(db, "inproc-1", with_v12_boards=False)

    orchestrator.main(
        ["primordial", "--inspect-only", "--store", str(db), "--run-id", "inproc-1", "--json"]
    )
    data = json.loads(capsys.readouterr().out)
    assert data["run_id"] == "inproc-1"
    assert data["schema_extensions"] == []
    assert data["events_count"] == 2

    # Rejects forbidden claude in --role-map cleanly with JSON error and exit code 2
    dummy = tmp_path / "dummy.prm"
    dummy.write_text("module dummy;\n", encoding="utf-8")
    with pytest.raises(SystemExit) as excinfo:
        orchestrator.main(
            [
                "primordial",
                "--program",
                str(dummy),
                "--store",
                str(db),
                "--run-id",
                "inproc-2",
                "--role-map",
                '{"researcher": "claude"}',
                "--json",
            ]
        )
    assert excinfo.value.code == 2
    err_payload = json.loads(capsys.readouterr().out)
    assert err_payload["status"] == "error"
    assert "claude" in err_payload["error"].lower()


@pytest.mark.spawns_subprocess
def test_primordial_bridge_captures_diagnostic_and_timeout_cleanly(tmp_path):
    fail_bin = _write_executable(
        tmp_path / "fail_bin",
        """
        import json, sys
        print(json.dumps({"status": "error", "diagnostic": {"code": "E_PERMISSION", "message": "denied"}}))
        raise SystemExit(1)
        """,
    )
    bridge = PrimordialBridge(_sample_blitz_config())
    report = bridge.run(
        fail_bin,
        store_path=tmp_path / "fail.sqlite",
        run_id="fail-1",
        role_map={"researcher": "stub"},
    )
    assert report.status == "error"
    assert report.returncode == 1
    assert report.diagnostic == {"code": "E_PERMISSION", "message": "denied"}

    slow_bin = _write_executable(
        tmp_path / "slow_bin",
        """
        import time
        time.sleep(5)
        """,
    )
    t_report = bridge.run(
        slow_bin,
        store_path=tmp_path / "slow.sqlite",
        run_id="slow-1",
        role_map={"researcher": "stub"},
        timeout=0.1,
    )
    assert t_report.status == "timeout"
    assert t_report.returncode == 124
    assert t_report.diagnostic and t_report.diagnostic["code"] == "E_BRIDGE_TIMEOUT"


@pytest.mark.spawns_subprocess
def test_cli_primordial_runs_mock_executable_end_to_end_and_human_inspect(tmp_path):
    mock_bin = _write_executable(
        tmp_path / "cli_bin",
        """
        import argparse, json, sqlite3
        p = argparse.ArgumentParser()
        p.add_argument("--store", required=True)
        p.add_argument("--run-id", required=True)
        p.add_argument("--providers-config", required=True)
        p.add_argument("--capabilities", required=True)
        p.add_argument("--inputs", required=True)
        p.add_argument("--detached-calls", action="store_true")
        p.add_argument("--max-concurrency", type=int, default=None)
        p.add_argument("--json", action="store_true")
        a = p.parse_args()
        conn = sqlite3.connect(a.store)
        conn.execute("PRAGMA user_version=2")
        conn.execute("CREATE TABLE IF NOT EXISTS artifacts (id TEXT PRIMARY KEY, body TEXT NOT NULL)")
        conn.execute("CREATE TABLE IF NOT EXISTS g_runs (id TEXT PRIMARY KEY, identity TEXT NOT NULL, result TEXT)")
        conn.execute("CREATE TABLE IF NOT EXISTS g_events (run TEXT, address TEXT, op TEXT NOT NULL, input_hash TEXT NOT NULL, result TEXT NOT NULL, PRIMARY KEY(run, address))")
        conn.execute("CREATE TABLE IF NOT EXISTS g_intents (run TEXT, address TEXT, identity TEXT NOT NULL, PRIMARY KEY(run, address))")
        conn.execute("CREATE TABLE IF NOT EXISTS g_provider_receipts (run TEXT, address TEXT, body TEXT NOT NULL, PRIMARY KEY(run, address))")
        res = {"answer": json.loads(a.inputs).get("topic"), "detached": a.detached_calls, "conc": a.max_concurrency}
        conn.execute("INSERT OR REPLACE INTO g_runs VALUES (?, ?, ?)", (a.run_id, "{}", json.dumps(res)))
        conn.commit()
        conn.close()
        print(json.dumps({"status": "complete", "run_id": a.run_id, "result": res}))
        """,
    )
    db = tmp_path / "cli_exec.sqlite"
    proc = subprocess.run(
        [
            PY,
            str(REPO / "orchestrator.py"),
            "primordial",
            "--program",
            str(mock_bin),
            "--store",
            str(db),
            "--run-id",
            "cli-exec-1",
            "--inputs",
            '{"topic":"durability"}',
            "--role-map",
            '{"researcher":"stub"}',
            "--detached-calls",
            "--max-concurrency",
            "4",
            "--json",
        ],
        capture_output=True,
        text=True,
        timeout=30,
        cwd=str(tmp_path),
    )
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    rep = json.loads(proc.stdout)
    assert rep["status"] == "complete"
    assert rep["result"] == {"answer": "durability", "detached": True, "conc": 4}

    # Human-readable --inspect-only output (without --json)
    human = subprocess.run(
        [
            PY,
            str(REPO / "orchestrator.py"),
            "primordial",
            "--inspect-only",
            "--store",
            str(db),
            "--run-id",
            "cli-exec-1",
        ],
        capture_output=True,
        text=True,
        timeout=30,
        cwd=str(tmp_path),
    )
    assert human.returncode == 0, (human.stdout, human.stderr)
    assert "Primordial Store Inspection — run_id=cli-exec-1" in human.stdout

    # Missing --program without --inspect-only fails cleanly with argparse exit code 2
    bad = subprocess.run(
        [PY, str(REPO / "orchestrator.py"), "primordial", "--store", str(db), "--run-id", "x"],
        capture_output=True,
        text=True,
        timeout=30,
        cwd=str(tmp_path),
    )
    assert bad.returncode == 2
    assert "--program is required" in bad.stderr

