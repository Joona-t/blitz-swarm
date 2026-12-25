"""Opt-in Blitz-Swarm <-> Primordial durable execution kernel bridge.

Translates Blitz-Swarm's non-Claude provider configuration and least-privilege
role/board scopes into Primordial v1.2's ``primordial-providers-1`` and
``--capabilities`` contracts, invokes either ``python -m primordial run``
(with automatic lockfile generation for ``.prm`` sources) or a compiled native
Rust AOT Primordial binary, and inspects Primordial schema-2 / ``swarm-2``
SQLite stores read-only to surface full provenance DAGs and blackboard traces.

Pure Python stdlib + existing Blitz-Swarm modules only. Zero model literals
live here: every model tag resolves from ``blitz.toml`` via
``backends.models.resolve_model``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from backends.models import ModelResolutionError, provider_for_role, resolve_model
from config import BackendProviderConfig, BlitzConfig, ConfigError, load_config

PROVIDERS_SCHEMA = "primordial-providers-1"
EXPECTED_STORE_SCHEMA_VERSION = 2

ALL_PRIMORDIAL_EFFECTS: frozenset[str] = frozenset(
    {
        "store.read",
        "store.write",
        "outbox.write",
        "model.call",
        "file.read",
        "state.read",
        "state.write",
        "task.spawn",
        "task.join",
        "task.cancel",
        "mailbox.send",
        "mailbox.receive",
        "mailbox.read",
        "foreign.call",
        "board.read",
        "board.write",
    }
)

_FORBIDDEN_PROVIDER_TOKENS: frozenset[str] = frozenset(
    {"claude", "claude_cli", "claude-cli", "anthropic"}
)

_ADAPTER_TO_PRIMORDIAL_KIND: dict[str, str] = {
    "openai_http": "openai_http",
    "ollama_http": "openai_http",
    "ollama": "openai_http",
    "codex_cli": "codex",
    "codex": "codex",
    "gemini_cli": "gemini",
    "gemini": "gemini",
    "generic_cli": "generic_cli",
    "stub": "stub",
    "offline": "stub",
}

_VALID_ROLE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_VALID_BOARD_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_VALID_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_ARTIFACT_REF_RE = re.compile(r"sha256:[0-9a-f]{64}")
_RETRY_MARKER = "/retry/"


class PrimordialBridgeError(RuntimeError):
    """Base error for Blitz-Swarm <-> Primordial bridge failures."""


class ProviderMappingError(PrimordialBridgeError, ValueError):
    """Raised when a Blitz-Swarm provider config cannot map cleanly to Primordial."""


class CapabilityDelegationError(PrimordialBridgeError, ValueError):
    """Raised when capability scopes or child profiles widen parent authority."""


class PrimordialExecutionError(PrimordialBridgeError):
    """Raised when invoking or validating a Primordial target fails before run start."""


@dataclass
class PrimordialRunReport:
    """Structured result + SQLite telemetry from one Primordial execution."""

    status: str
    result: Any
    run_id: str
    store_path: str
    events_count: int = 0
    board_entries: list[dict[str, Any]] = field(default_factory=list)
    artifacts_count: int = 0
    uncertain_intents: list[str] = field(default_factory=list)
    raw_output: str = ""
    returncode: int = 0
    stderr: str = ""
    diagnostic: dict[str, Any] | None = None
    command: list[str] = field(default_factory=list)
    inspection: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def _reject_forbidden_token(value: str | None, *, context: str) -> None:
    if not value:
        return
    token = value.strip().lower()
    if token in _FORBIDDEN_PROVIDER_TOKENS or token.startswith(("claude_", "claude-", "anthropic_")):
        raise ProviderMappingError(
            f"Forbidden provider {value!r} in {context}: "
            "Blitz-Swarm (MITNC-1.0) and Primordial v1.2 do not allow claude/anthropic CLI providers"
        )
    # Also guard executable paths whose basename or stem is a forbidden binary (e.g. claude.exe, claude.sh).
    normalized_path = Path(token.replace("\\", "/"))
    for part in (normalized_path.name, normalized_path.stem):
        if part in _FORBIDDEN_PROVIDER_TOKENS or part.startswith(("claude-", "claude_", "anthropic_")):
            raise ProviderMappingError(
                f"Forbidden provider executable {value!r} in {context}: "
                "Blitz-Swarm (MITNC-1.0) and Primordial v1.2 do not allow claude/anthropic CLI providers"
            )


def _validate_identifier(name: str, pattern: re.Pattern[str], label: str) -> str:
    if not isinstance(name, str) or not pattern.fullmatch(name):
        raise ProviderMappingError(f"Invalid Primordial {label}: {name!r}")
    return name


def _validate_positive_number(value: Any, *, field_name: str) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ProviderMappingError(f"{field_name} must be a positive finite number, got {value!r}")
    return value


def _validate_nonneg_int(value: Any, *, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ProviderMappingError(f"{field_name} must be a nonnegative integer, got {value!r}")
    return value


def _validate_pos_int(value: Any, *, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ProviderMappingError(f"{field_name} must be a positive integer, got {value!r}")
    return value


def _normalize_openai_http_url(raw_url: str, *, adapter_hint: str = "openai_http") -> str:
    if not isinstance(raw_url, str) or not raw_url.strip():
        raise ProviderMappingError("openai_http provider requires a non-empty base_url / url")
    url = raw_url.strip()
    if len(url) > 2048 or any(ord(c) <= 0x20 or ord(c) == 0x7F for c in url):
        raise ProviderMappingError(f"Invalid openai_http URL: {raw_url!r}")
    parts = urlsplit(url)
    if (
        parts.scheme not in ("http", "https")
        or not parts.hostname
        or parts.username
        or parts.password
        or parts.fragment
    ):
        raise ProviderMappingError(f"Invalid openai_http URL: {raw_url!r}")
    try:
        port = parts.port
    except ValueError as exc:
        raise ProviderMappingError(f"Invalid openai_http URL port: {raw_url!r}") from exc
    if port is not None and not (1 <= port <= 65535):
        raise ProviderMappingError(f"Invalid openai_http URL port: {raw_url!r}")

    path = parts.path.rstrip("/")
    if path.endswith("/chat/completions"):
        final_path = path
    elif path.endswith("/v1"):
        final_path = f"{path}/chat/completions"
    elif not path:
        # Local servers like Ollama native base_url (http://localhost:11434) expose /v1/chat/completions.
        final_path = "/v1/chat/completions"
    else:
        final_path = f"{path}/chat/completions"
    return urlunsplit((parts.scheme, parts.netloc, final_path, parts.query, ""))


def _validate_model_tag(model: str, *, kind: str) -> str:
    if not isinstance(model, str) or not model.strip() or any(c.isspace() for c in model):
        raise ProviderMappingError(f"Invalid model identifier {model!r} for kind={kind!r}")
    if kind in ("codex", "gemini") and ":" in model:
        raise ProviderMappingError(
            f"Invalid model identifier {model!r} for kind={kind!r}: colons are not allowed"
        )
    return model


def _default_timeout_for_role(role: str, cfg: BlitzConfig) -> int | None:
    swarm = cfg.swarm
    if role == "synthesizer":
        if swarm.synthesizer_timeout_seconds > 0:
            return int(swarm.synthesizer_timeout_seconds)
        if swarm.timeout_seconds > 0:
            return int(swarm.timeout_seconds) * 2
    if role == "planner" and swarm.planner_timeout_seconds > 0:
        return int(swarm.planner_timeout_seconds)
    if role in ("judge", "quality_judge", "judge_ensemble") and swarm.judge_timeout_seconds > 0:
        return int(swarm.judge_timeout_seconds)
    if swarm.timeout_seconds > 0:
        return int(swarm.timeout_seconds)
    return None


def _resolve_role_model(
    role: str,
    provider_id: str,
    provider: BackendProviderConfig,
    cfg: BlitzConfig,
    *,
    override_model: str | None = None,
    env: Mapping[str, str] | None = None,
) -> str | None:
    if override_model is not None:
        return override_model
    try:
        return resolve_model(role, provider_id, cfg, env=env).model
    except ModelResolutionError:
        if provider.model:
            return provider.model
        return None


def _map_provider_to_role_entry(
    role: str,
    provider_id: str,
    provider: BackendProviderConfig,
    cfg: BlitzConfig,
    *,
    overrides: Mapping[str, Any] | None = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    overrides = overrides or {}
    _reject_forbidden_token(provider_id, context=f"role {role!r}")
    raw_adapter = str(overrides.get("kind") or overrides.get("adapter") or provider.adapter or provider_id).strip()
    _reject_forbidden_token(raw_adapter, context=f"provider {provider_id!r} (role {role!r})")
    if provider.command:
        _reject_forbidden_token(str(provider.command[0]), context=f"provider {provider_id!r} command")
    if isinstance(provider.metadata.get("executable"), str):
        _reject_forbidden_token(provider.metadata["executable"], context=f"provider {provider_id!r} executable")

    kind = _ADAPTER_TO_PRIMORDIAL_KIND.get(raw_adapter.lower())
    if kind is None:
        raise ProviderMappingError(
            f"Unsupported Blitz-Swarm adapter {raw_adapter!r} for provider {provider_id!r} (role {role!r}); "
            "Primordial v1.2 supports openai_http (and ollama_http), codex, gemini, generic_cli, and stub"
        )

    entry: dict[str, Any] = {"kind": kind}

    if kind == "openai_http":
        raw_url = overrides.get("url") or overrides.get("base_url") or provider.base_url
        if not raw_url and raw_adapter.lower() in ("ollama_http", "ollama"):
            raw_url = "http://127.0.0.1:11434"
        entry["url"] = _normalize_openai_http_url(str(raw_url or ""), adapter_hint=raw_adapter)
        model = _resolve_role_model(
            role, provider_id, provider, cfg, override_model=overrides.get("model"), env=env
        )
        if model:
            entry["model"] = _validate_model_tag(model, kind=kind)
    elif kind in ("codex", "gemini"):
        model = _resolve_role_model(
            role, provider_id, provider, cfg, override_model=overrides.get("model"), env=env
        )
        if model:
            entry["model"] = _validate_model_tag(model, kind=kind)
        exe = overrides.get("executable") or provider.metadata.get("executable")
        if exe is None and provider.command:
            exe = provider.command[0]
        if exe:
            _reject_forbidden_token(str(exe), context=f"role {role!r} executable")
            entry["executable"] = str(exe)
    elif kind == "generic_cli":
        # Primordial's generic_cli accepts executable + bounds only (no --provider-url / --provider-model).
        exe = overrides.get("executable") or provider.metadata.get("executable")
        if exe is None and provider.command:
            exe = provider.command[0]
        if not exe:
            raise ProviderMappingError(
                f"generic_cli provider {provider_id!r} (role {role!r}) requires an executable or command[0]"
            )
        _reject_forbidden_token(str(exe), context=f"role {role!r} executable")
        entry["executable"] = str(exe)
    elif kind == "stub":
        # Primordial's stub adapter forbids executable, url, and model fields.
        pass

    timeout = overrides.get("timeout")
    if timeout is None:
        timeout = _default_timeout_for_role(role, cfg)
    if timeout is not None:
        entry["timeout"] = _validate_positive_number(timeout, field_name=f"roles.{role}.timeout")

    if "max_calls" in overrides and overrides["max_calls"] is not None:
        entry["max_calls"] = _validate_nonneg_int(overrides["max_calls"], field_name=f"roles.{role}.max_calls")

    max_out = overrides.get("max_output_bytes")
    if max_out is not None:
        entry["max_output_bytes"] = _validate_pos_int(max_out, field_name=f"roles.{role}.max_output_bytes")

    max_role_out = overrides.get("max_role_output_bytes")
    if max_role_out is not None:
        entry["max_role_output_bytes"] = _validate_nonneg_int(
            max_role_out, field_name=f"roles.{role}.max_role_output_bytes"
        )

    return entry


def _direct_role_entry(role: str, spec: Mapping[str, Any], cfg: BlitzConfig) -> dict[str, Any]:
    """Build a Primordial role entry from a direct role_map dict specification."""
    raw_kind = str(spec.get("kind") or spec.get("adapter") or "").strip()
    _reject_forbidden_token(raw_kind, context=f"role_map[{role!r}]")
    kind = _ADAPTER_TO_PRIMORDIAL_KIND.get(raw_kind.lower())
    if kind is None:
        raise ProviderMappingError(
            f"Unsupported provider kind {raw_kind!r} in role_map[{role!r}]; "
            "expected one of openai_http, codex, gemini, generic_cli, stub"
        )
    provider = BackendProviderConfig(
        adapter=kind,
        model=str(spec.get("model") or ""),
        base_url=str(spec.get("url") or spec.get("base_url") or ""),
        command=[str(spec["executable"])] if spec.get("executable") else [],
    )
    return _map_provider_to_role_entry(role, role, provider, cfg, overrides=spec)


# ---------------------------------------------------------------------------
# 1. Provider Pool Configuration (`primordial-providers-1`)
# ---------------------------------------------------------------------------


def build_providers_config(
    blitz_config: BlitzConfig | None,
    role_map: Mapping[str, Any] | None = None,
    *,
    default_role: str | None = None,
    role_budgets: Mapping[str, Mapping[str, Any]] | None = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Translate a Blitz-Swarm ``BlitzConfig`` into Primordial v1.2's
    ``primordial-providers-1`` JSON schema.

    ``role_map`` optionally maps Primordial logical role names to either:
      * a Blitz-Swarm provider id (e.g. ``"codex"``, ``"gemini"``, ``"local"``,
        ``"ollama"``, ``"mycli"``) or ``"stub"``, or
      * a dict with ``provider`` (referencing ``blitz_config.backend.providers``)
        and/or direct ``kind`` / ``url`` / ``model`` / ``executable`` /
        ``timeout`` / ``max_calls`` / ``max_output_bytes`` fields.

    Explicitly rejects any ``claude`` / ``claude_cli`` / ``anthropic`` provider.
    """
    cfg = blitz_config if blitz_config is not None else load_config()
    if not isinstance(cfg, BlitzConfig):
        raise ProviderMappingError(f"Expected BlitzConfig, got {type(cfg).__name__}")

    # Guard the BlitzConfig itself against any forbidden provider entry.
    _reject_forbidden_token(cfg.backend.default, context="[backend].default")
    for pid, pcfg in cfg.backend.providers.items():
        _reject_forbidden_token(pid, context=f"[backend.providers.{pid}]")
        _reject_forbidden_token(pcfg.adapter, context=f"[backend.providers.{pid}].adapter")
        if pcfg.command:
            _reject_forbidden_token(str(pcfg.command[0]), context=f"[backend.providers.{pid}].command")

    budgets_by_role = dict(role_budgets or {})
    roles_out: dict[str, dict[str, Any]] = {}

    if role_map is not None:
        if not isinstance(role_map, Mapping) or not role_map:
            raise ProviderMappingError("role_map must be a non-empty mapping when provided")
        for role, target in role_map.items():
            _validate_identifier(role, _VALID_ROLE_RE, "role")
            _reject_forbidden_token(role, context="role_map key")
            extra_budget = dict(budgets_by_role.get(role) or {})
            if isinstance(target, str):
                _reject_forbidden_token(target, context=f"role_map[{role!r}]")
                if target.lower() in ("stub", "offline") and target not in cfg.backend.providers:
                    stub_spec: dict[str, Any] = {"kind": "stub", **extra_budget}
                    roles_out[role] = _direct_role_entry(role, stub_spec, cfg)
                else:
                    try:
                        pcfg = cfg.backend.get_provider(target)
                    except KeyError as exc:
                        raise ProviderMappingError(
                            f"role_map[{role!r}] references unknown Blitz-Swarm provider {target!r} "
                            f"(defined: {', '.join(sorted(cfg.backend.providers)) or 'none'})"
                        ) from exc
                    roles_out[role] = _map_provider_to_role_entry(
                        role, target, pcfg, cfg, overrides=extra_budget, env=env
                    )
            elif isinstance(target, Mapping):
                merged = {**extra_budget, **target}
                if "provider" in merged and merged["provider"]:
                    pid = str(merged["provider"])
                    _reject_forbidden_token(pid, context=f"role_map[{role!r}].provider")
                    if pid.lower() in ("stub", "offline") and pid not in cfg.backend.providers:
                        merged.setdefault("kind", "stub")
                        roles_out[role] = _direct_role_entry(role, merged, cfg)
                    else:
                        try:
                            pcfg = cfg.backend.get_provider(pid)
                        except KeyError as exc:
                            raise ProviderMappingError(
                                f"role_map[{role!r}].provider references unknown provider {pid!r}"
                            ) from exc
                        roles_out[role] = _map_provider_to_role_entry(
                            role, pid, pcfg, cfg, overrides=merged, env=env
                        )
                elif "kind" in merged or "adapter" in merged:
                    roles_out[role] = _direct_role_entry(role, merged, cfg)
                else:
                    raise ProviderMappingError(
                        f"role_map[{role!r}] dict must specify 'provider' or 'kind'"
                    )
            else:
                raise ProviderMappingError(
                    f"role_map[{role!r}] must be a provider id string or config dict, got {type(target).__name__}"
                )
    else:
        discovered = sorted(set(cfg.models.roles) | set(cfg.models.providers))
        if not discovered:
            if not cfg.backend.default and not cfg.backend.providers:
                raise ProviderMappingError(
                    "No providers or roles configured in BlitzConfig; supply role_map or configure blitz.toml"
                )
            discovered = ["default"]
        for role in discovered:
            _validate_identifier(role, _VALID_ROLE_RE, "role")
            try:
                pid = provider_for_role(role, cfg)
            except ValueError as exc:
                raise ProviderMappingError(str(exc)) from exc
            if not pid:
                raise ProviderMappingError(
                    f"Cannot determine provider for role {role!r}: set [backend].default or pass role_map"
                )
            _reject_forbidden_token(pid, context=f"role {role!r}")
            try:
                pcfg = cfg.backend.get_provider(pid)
            except KeyError as exc:
                raise ProviderMappingError(
                    f"Role {role!r} points to undefined provider {pid!r}"
                ) from exc
            extra_budget = dict(budgets_by_role.get(role) or {})
            roles_out[role] = _map_provider_to_role_entry(
                role, pid, pcfg, cfg, overrides=extra_budget, env=env
            )

    if not roles_out:
        raise ProviderMappingError("primordial-providers-1 requires at least one configured role")

    if default_role is not None:
        if default_role not in roles_out:
            raise ProviderMappingError(
                f"default_role {default_role!r} is not present in roles ({', '.join(sorted(roles_out))})"
            )
        chosen_default = default_role
    elif "default" in roles_out:
        chosen_default = "default"
    elif "researcher" in roles_out:
        chosen_default = "researcher"
    else:
        chosen_default = sorted(roles_out)[0]

    return {
        "schema": PROVIDERS_SCHEMA,
        "default": chosen_default,
        "roles": dict(sorted(roles_out.items())),
    }


def validate_providers_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Validate an already-built ``primordial-providers-1`` dict before execution."""
    if not isinstance(config, Mapping):
        raise ProviderMappingError("providers_config must be a JSON object")
    if config.get("schema") != PROVIDERS_SCHEMA:
        raise ProviderMappingError(
            f"providers_config schema must be {PROVIDERS_SCHEMA!r}, got {config.get('schema')!r}"
        )
    roles = config.get("roles")
    if not isinstance(roles, Mapping) or not roles:
        raise ProviderMappingError("providers_config.roles must be a non-empty JSON object")
    default = config.get("default")
    if not isinstance(default, str) or default not in roles:
        raise ProviderMappingError(f"providers_config.default ({default!r}) must name a key in roles")
    allowed_kinds = {"stub", "generic_cli", "codex", "gemini", "openai_http"}
    for role, spec in roles.items():
        _validate_identifier(str(role), _VALID_ROLE_RE, "role")
        if not isinstance(spec, Mapping):
            raise ProviderMappingError(f"providers_config.roles[{role!r}] must be a JSON object")
        kind = spec.get("kind")
        _reject_forbidden_token(str(kind or ""), context=f"providers_config.roles[{role!r}].kind")
        if kind not in allowed_kinds:
            raise ProviderMappingError(
                f"providers_config.roles[{role!r}].kind={kind!r} not in {sorted(allowed_kinds)}"
            )
        if spec.get("executable"):
            _reject_forbidden_token(str(spec["executable"]), context=f"roles[{role!r}].executable")
    return dict(config)


# ---------------------------------------------------------------------------
# 2. Least-Privilege Scoped Capabilities & Non-Widening Child Profiles
# ---------------------------------------------------------------------------


def _normalize_grant_map(raw_grants: Mapping[str, Any], *, context: str) -> dict[str, list[str]]:
    if not isinstance(raw_grants, Mapping):
        raise CapabilityDelegationError(f"{context} grants must be a mapping")
    normalized: dict[str, list[str]] = {}
    for effect, resources in raw_grants.items():
        if not isinstance(effect, str) or effect not in ALL_PRIMORDIAL_EFFECTS:
            raise CapabilityDelegationError(f"Unknown Primordial effect {effect!r} in {context}")
        if (
            isinstance(resources, (str, bytes))
            or not isinstance(resources, Sequence | set | frozenset)
            or len(resources) == 0
        ):
            raise CapabilityDelegationError(
                f"Grant scope for {effect!r} in {context} must be a non-empty list of resource names"
            )
        cleaned: list[str] = []
        for res in resources:
            if not isinstance(res, str) or not res.strip():
                raise CapabilityDelegationError(
                    f"Grant scope for {effect!r} in {context} contains an empty/non-string resource"
                )
            if effect == "model.call":
                _reject_forbidden_token(res, context=f"{context}.grants['model.call']")
            cleaned.append(res)
        normalized[effect] = sorted(set(cleaned))
    return dict(sorted(normalized.items()))


def _assert_non_widening(
    parent_grants: Mapping[str, Sequence[str]],
    child_grants: Mapping[str, Sequence[str]],
    *,
    profile_name: str,
) -> None:
    """Enforce Primordial's non-widening delegation invariant (Authority.lean)."""
    for effect, child_resources in child_grants.items():
        if effect not in parent_grants:
            raise CapabilityDelegationError(
                f"Child profile {profile_name!r} widens authority: "
                f"effect {effect!r} is not granted to parent"
            )
        parent_set = set(parent_grants[effect])
        child_set = set(child_resources)
        if "*" in parent_set:
            continue
        if "*" in child_set:
            raise CapabilityDelegationError(
                f"Child profile {profile_name!r} widens authority: "
                f"wildcard '*' on {effect!r} cannot be minted from scoped parent {sorted(parent_set)}"
            )
        extra = sorted(child_set - parent_set)
        if extra:
            raise CapabilityDelegationError(
                f"Child profile {profile_name!r} widens authority on {effect!r}: "
                f"ungranted resources {extra} (parent allows {sorted(parent_set)})"
            )


def build_swarm_capabilities(
    roles: Sequence[str],
    boards: Sequence[str] = (),
    *,
    child_profiles: Mapping[str, Any] | None = None,
    allow_outbox: bool = False,
    board_capacities: Mapping[str, int] | None = None,
    files: Mapping[str, str] | None = None,
    root: Path | str | None = None,
    mailboxes: Mapping[str, int] | None = None,
    extra_grants: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, Any]:
    """Build least-privilege, resource-scoped Primordial ``--capabilities`` JSON.

    Grants strictly:
      * ``store.read`` / ``store.write`` on ``["default"]``
      * ``task.spawn`` / ``task.join`` / ``task.cancel`` on ``["default"]``
      * ``model.call`` scoped ONLY to ``roles`` (when non-empty)
      * ``board.read`` / ``board.write`` scoped ONLY to ``boards`` (when non-empty)
      * ``outbox.write`` on ``["default"]`` ONLY when ``allow_outbox=True``
      * ``child_profiles`` verified to be strictly non-widening subsets of root grants
    """
    if isinstance(roles, (str, bytes)):
        raise CapabilityDelegationError("roles must be a sequence of role names, not a bare string")
    if isinstance(boards, (str, bytes)):
        raise CapabilityDelegationError("boards must be a sequence of board names, not a bare string")

    clean_roles: list[str] = []
    for role in roles:
        if not isinstance(role, str) or not _VALID_ROLE_RE.fullmatch(role):
            raise CapabilityDelegationError(f"Invalid role name in capabilities: {role!r}")
        _reject_forbidden_token(role, context="capabilities roles")
        clean_roles.append(role)
    clean_roles = sorted(set(clean_roles))

    clean_boards: list[str] = []
    for board in boards:
        if not isinstance(board, str) or not _VALID_BOARD_RE.fullmatch(board):
            raise CapabilityDelegationError(f"Invalid board name in capabilities: {board!r}")
        clean_boards.append(board)
    clean_boards = sorted(set(clean_boards))

    grants: dict[str, list[str]] = {
        "store.read": ["default"],
        "store.write": ["default"],
        "task.spawn": ["default"],
        "task.join": ["default"],
        "task.cancel": ["default"],
    }
    if clean_roles:
        grants["model.call"] = clean_roles
    if clean_boards:
        grants["board.read"] = clean_boards
        grants["board.write"] = clean_boards
    if allow_outbox:
        grants["outbox.write"] = ["default"]

    if extra_grants:
        normalized_extra = _normalize_grant_map(extra_grants, context="extra_grants")
        for effect, resources in normalized_extra.items():
            existing = set(grants.get(effect, ()))
            grants[effect] = sorted(existing | set(resources))

    grants = dict(sorted(grants.items()))
    caps: dict[str, Any] = {"grants": grants}

    if child_profiles is not None:
        if not isinstance(child_profiles, Mapping):
            raise CapabilityDelegationError("child_profiles must be a mapping")
        normalized_profiles: dict[str, dict[str, Any]] = {}
        for profile_name, raw_profile in child_profiles.items():
            if not isinstance(profile_name, str) or not _VALID_ROLE_RE.fullmatch(profile_name):
                raise CapabilityDelegationError(f"Invalid child profile name: {profile_name!r}")
            if not isinstance(raw_profile, Mapping):
                raise CapabilityDelegationError(
                    f"Child profile {profile_name!r} must be a mapping"
                )
            if "grants" in raw_profile:
                unknown = set(raw_profile.keys()) - {"grants"}
                if unknown:
                    raise CapabilityDelegationError(
                        f"Child profile {profile_name!r} has unknown fields: {sorted(unknown)}"
                    )
                raw_child_grants = raw_profile["grants"]
            else:
                raw_child_grants = raw_profile
            child_grants = _normalize_grant_map(
                raw_child_grants, context=f"child_profiles[{profile_name!r}]"
            )
            _assert_non_widening(grants, child_grants, profile_name=profile_name)
            normalized_profiles[profile_name] = {"grants": child_grants}
        if normalized_profiles:
            caps["child_profiles"] = dict(sorted(normalized_profiles.items()))

    if board_capacities is not None:
        if not isinstance(board_capacities, Mapping):
            raise CapabilityDelegationError("board_capacities must be a mapping")
        board_cfg: dict[str, dict[str, int]] = {}
        for bname, cap in board_capacities.items():
            if not isinstance(bname, str) or not _VALID_BOARD_RE.fullmatch(bname):
                raise CapabilityDelegationError(f"Invalid board name in board_capacities: {bname!r}")
            if bname not in clean_boards:
                raise CapabilityDelegationError(
                    f"board_capacities names {bname!r} which is not in granted boards {clean_boards}"
                )
            if isinstance(cap, bool) or not isinstance(cap, int) or cap < 1:
                raise CapabilityDelegationError(
                    f"Board capacity for {bname!r} must be a positive integer, got {cap!r}"
                )
            board_cfg[bname] = {"capacity": cap}
        if board_cfg:
            caps["boards"] = dict(sorted(board_cfg.items()))

    if files is not None:
        if not isinstance(files, Mapping):
            raise CapabilityDelegationError("files must be a mapping")
        caps["files"] = {str(k): str(v) for k, v in sorted(files.items())}

    if root is not None:
        caps["root"] = str(root)

    if mailboxes is not None:
        if not isinstance(mailboxes, Mapping):
            raise CapabilityDelegationError("mailboxes must be a mapping")
        cleaned_boxes: dict[str, int] = {}
        for mname, mcap in mailboxes.items():
            if not isinstance(mname, str) or not mname:
                raise CapabilityDelegationError(f"Invalid mailbox name: {mname!r}")
            if isinstance(mcap, bool) or not isinstance(mcap, int) or mcap < 1:
                raise CapabilityDelegationError(
                    f"Mailbox capacity for {mname!r} must be a positive integer, got {mcap!r}"
                )
            cleaned_boxes[mname] = mcap
        caps["mailboxes"] = dict(sorted(cleaned_boxes.items()))

    return caps


def validate_capabilities(caps: Mapping[str, Any]) -> dict[str, Any]:
    """Validate an explicit ``--capabilities`` dict (effects + non-widening child profiles)."""
    if not isinstance(caps, Mapping):
        raise CapabilityDelegationError("capabilities must be a JSON object")
    allowed_top = {"grants", "files", "root", "mailboxes", "child_profiles", "boards"}
    unknown = set(caps.keys()) - allowed_top
    if unknown:
        raise CapabilityDelegationError(f"Unknown capabilities fields: {sorted(unknown)}")
    grants = _normalize_grant_map(caps.get("grants", {}), context="capabilities")
    if "child_profiles" in caps:
        profiles = caps["child_profiles"]
        if not isinstance(profiles, Mapping):
            raise CapabilityDelegationError("capabilities.child_profiles must be a mapping")
        for pname, spec in profiles.items():
            if not isinstance(spec, Mapping):
                raise CapabilityDelegationError(f"child_profiles[{pname!r}] must be a mapping")
            raw_g = spec["grants"] if "grants" in spec else spec
            child_grants = _normalize_grant_map(raw_g, context=f"child_profiles[{pname!r}]")
            _assert_non_widening(grants, child_grants, profile_name=str(pname))
    return dict(caps)


# ---------------------------------------------------------------------------
# 3. Read-Only SQLite Store Inspector (Schema-2 + v1.2 `swarm-2`)
# ---------------------------------------------------------------------------


def _no_live_wal_index(path: Path) -> bool:
    """True if SQLite file header marks WAL mode but neither -shm nor non-empty -wal exists."""
    try:
        with path.open("rb") as fh:
            header = fh.read(20)
    except OSError:
        return False
    if len(header) < 20 or not header.startswith(b"SQLite format 3\x00"):
        return False
    if header[18] != 2 and header[19] != 2:
        return False
    shm = Path(f"{path}-shm")
    wal = Path(f"{path}-wal")
    if shm.exists():
        return False
    try:
        return (not wal.exists()) or wal.stat().st_size == 0
    except OSError:
        return False


def _read_only_sqlite_uri(path: Path) -> str:
    resolved = path.resolve()
    uri = resolved.as_uri() + "?mode=ro"
    return uri + "&immutable=1" if _no_live_wal_index(resolved) else uri


def _try_json_loads(raw: Any) -> Any:
    if not isinstance(raw, str):
        return raw
    try:
        return json.loads(raw)
    except (ValueError, TypeError):
        return raw


def _extract_artifact_refs(obj: Any, out: set[str]) -> None:
    if isinstance(obj, str):
        for match in _ARTIFACT_REF_RE.findall(obj):
            out.add(match)
    elif isinstance(obj, Mapping):
        if obj.get("$opaque") == "Artifact<Text>" and isinstance(obj.get("id"), str):
            if _ARTIFACT_REF_RE.fullmatch(obj["id"]):
                out.add(obj["id"])
        for value in obj.values():
            _extract_artifact_refs(value, out)
    elif isinstance(obj, list | tuple):
        for item in obj:
            _extract_artifact_refs(item, out)


def inspect_primordial_store(store_path: Path | str, run_id: str) -> dict[str, Any]:
    """Read-only SQLite inspector for Primordial schema-2 and v1.2 ``swarm-2`` stores.

    Reads ``g_runs``, ``g_events``, ``g_intents``, ``g_provider_receipts``,
    ``artifacts``, and (when present) ``g_reconciliations``, ``g_outbox``,
    ``g_children``, ``store_meta``, ``g_boards``, and ``g_board_entries``
    without mutating the store or creating WAL sidecar files.
    """
    path = Path(store_path)
    if not path.is_file():
        raise PrimordialBridgeError(f"Primordial SQLite store not found: {path}")

    uri = _read_only_sqlite_uri(path)
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=10.0)
    except sqlite3.Error as exc:
        raise PrimordialBridgeError(f"Cannot open Primordial store {path} read-only: {exc}") from exc

    conn.row_factory = sqlite3.Row
    try:
        conn.execute("BEGIN")
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        if version != EXPECTED_STORE_SCHEMA_VERSION:
            raise PrimordialBridgeError(
                f"Unsupported Primordial store schema version {version} at {path} "
                f"(expected schema {EXPECTED_STORE_SCHEMA_VERSION})"
            )

        tables = {
            row["name"]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        required_tables = {"g_runs", "g_events", "g_intents", "g_provider_receipts", "artifacts"}
        missing_tables = sorted(required_tables - tables)
        if missing_tables:
            raise PrimordialBridgeError(
                f"Primordial store {path} is missing required schema-2 tables: {', '.join(missing_tables)}"
            )

        store_meta: dict[str, str] = {}
        if "store_meta" in tables:
            for row in conn.execute("SELECT key, value FROM store_meta ORDER BY key ASC"):
                store_meta[str(row["key"])] = str(row["value"])

        run_row = conn.execute("SELECT id, identity, result FROM g_runs WHERE id = ?", (run_id,)).fetchone()
        if run_row is None:
            raise PrimordialBridgeError(f"Run {run_id!r} not found in Primordial store {path}")

        run_info = {
            "id": run_row["id"],
            "identity": _try_json_loads(run_row["identity"]),
            "result": _try_json_loads(run_row["result"]) if run_row["result"] is not None else None,
        }

        events: list[dict[str, Any]] = []
        for row in conn.execute(
            "SELECT address, op, input_hash, result FROM g_events WHERE run = ? ORDER BY rowid ASC",
            (run_id,),
        ):
            events.append(
                {
                    "address": row["address"],
                    "op": row["op"],
                    "input_hash": row["input_hash"],
                    "result": _try_json_loads(row["result"]),
                }
            )

        intents: list[dict[str, Any]] = []
        retries: list[dict[str, Any]] = []
        for row in conn.execute(
            "SELECT address, identity FROM g_intents WHERE run = ? ORDER BY rowid ASC",
            (run_id,),
        ):
            item = {"address": row["address"], "identity": _try_json_loads(row["identity"])}
            if _RETRY_MARKER in str(row["address"]):
                retries.append(item)
            else:
                intents.append(item)

        completed_addresses = {ev["address"] for ev in events}
        uncertain_intents = [item["address"] for item in intents if item["address"] not in completed_addresses]

        provider_receipts: list[dict[str, Any]] = []
        for row in conn.execute(
            "SELECT address, body FROM g_provider_receipts WHERE run = ? ORDER BY rowid ASC",
            (run_id,),
        ):
            provider_receipts.append({"address": row["address"], "body": _try_json_loads(row["body"])})

        reconciliations: list[dict[str, Any]] = []
        if "g_reconciliations" in tables:
            for row in conn.execute(
                "SELECT receipt_id, address, evidence FROM g_reconciliations WHERE run = ? ORDER BY rowid ASC",
                (run_id,),
            ):
                reconciliations.append(
                    {
                        "receipt_id": row["receipt_id"],
                        "address": row["address"],
                        "evidence": _try_json_loads(row["evidence"]),
                    }
                )

        outbox: list[dict[str, Any]] = []
        if "g_outbox" in tables:
            for row in conn.execute(
                "SELECT address, artifact, text FROM g_outbox WHERE run = ? ORDER BY rowid ASC",
                (run_id,),
            ):
                outbox.append(
                    {
                        "address": row["address"],
                        "artifact": row["artifact"],
                        "text": row["text"],
                    }
                )

        children: list[dict[str, Any]] = []
        if "g_children" in tables:
            for row in conn.execute(
                "SELECT id, source, state FROM g_children WHERE run = ? ORDER BY rowid ASC",
                (run_id,),
            ):
                children.append(
                    {
                        "id": row["id"],
                        "source": _try_json_loads(row["source"]),
                        "state": row["state"],
                    }
                )

        # Artifacts & provenance DAG
        artifacts: list[dict[str, Any]] = []
        provenance_dag: dict[str, list[str]] = {}
        for row in conn.execute("SELECT id, body FROM artifacts ORDER BY rowid ASC"):
            art_id = str(row["id"])
            body = _try_json_loads(row["body"])
            if isinstance(body, dict):
                text = body.get("text") if isinstance(body.get("text"), str) else ""
                sources = [str(s) for s in body.get("sources", []) if isinstance(s, str)]
            else:
                text = str(body) if body is not None else ""
                sources = []
            provenance_dag[art_id] = sources
            artifacts.append(
                {
                    "id": art_id,
                    "sources": sources,
                    "text_bytes": len(text.encode("utf-8")),
                    "text": text,
                }
            )

        # Optional v1.2 swarm-2 blackboard tables (schema-flexible across column layouts)
        has_boards = "g_boards" in tables
        has_board_entries = "g_board_entries" in tables
        schema_extensions = ["swarm-2"] if (has_boards or has_board_entries) else []

        boards: list[dict[str, Any]] = []
        if has_boards:
            b_cols = [r["name"] for r in conn.execute("PRAGMA table_info(g_boards)").fetchall()]
            order_clause = "ORDER BY name ASC" if "name" in b_cols else "ORDER BY rowid ASC"
            for row in conn.execute(f"SELECT * FROM g_boards {order_clause}"):
                item = dict(row)
                if "type_spec" in item:
                    item["type_spec"] = _try_json_loads(item["type_spec"])
                boards.append(item)

        board_entries: list[dict[str, Any]] = []
        if has_board_entries:
            e_cols = [r["name"] for r in conn.execute("PRAGMA table_info(g_board_entries)").fetchall()]
            where_clause = "WHERE run = ?" if "run" in e_cols else ""
            params: tuple[Any, ...] = (run_id,) if "run" in e_cols else ()
            if "board" in e_cols and "seq" in e_cols:
                order_clause = "ORDER BY board ASC, seq ASC"
            elif "seq" in e_cols:
                order_clause = "ORDER BY seq ASC"
            else:
                order_clause = "ORDER BY rowid ASC"
            for row in conn.execute(
                f"SELECT * FROM g_board_entries {where_clause} {order_clause}",
                params,
            ):
                item = dict(row)
                if "payload" in item:
                    item["payload"] = _try_json_loads(item["payload"])
                board_entries.append(item)

        # Compute transitive closure of artifacts referenced by this run.
        seed_refs: set[str] = set()
        _extract_artifact_refs(run_info["result"], seed_refs)
        for ev in events:
            _extract_artifact_refs(ev["result"], seed_refs)
        for rec in provider_receipts:
            _extract_artifact_refs(rec["body"], seed_refs)
        for ob in outbox:
            _extract_artifact_refs(ob["artifact"], seed_refs)
        for ch in children:
            _extract_artifact_refs(ch["source"], seed_refs)
        for be in board_entries:
            _extract_artifact_refs(be.get("payload"), seed_refs)

        reachable: set[str] = set()
        stack = [ref for ref in seed_refs if ref in provenance_dag]
        while stack:
            cur = stack.pop()
            if cur in reachable:
                continue
            reachable.add(cur)
            for parent in provenance_dag.get(cur, ()):
                if parent in provenance_dag and parent not in reachable:
                    stack.append(parent)

        return {
            "schema_version": version,
            "schema_extensions": schema_extensions,
            "store_path": str(path),
            "store_meta": store_meta,
            "run_id": run_id,
            "run": run_info,
            "events": events,
            "events_count": len(events),
            "intents": intents,
            "retries": retries,
            "uncertain_intents": uncertain_intents,
            "provider_receipts": provider_receipts,
            "reconciliations": reconciliations,
            "outbox": outbox,
            "children": children,
            "artifacts": artifacts,
            "artifacts_count": len(artifacts),
            "run_artifact_ids": sorted(reachable),
            "provenance_dag": provenance_dag,
            "boards": boards,
            "board_entries": board_entries,
            "board_entries_count": len(board_entries),
        }
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 4. PrimordialBridge Execution Kernel Driver
# ---------------------------------------------------------------------------


def _resolve_primordial_pythonpath(primordial_root: Path | None) -> str | None:
    if primordial_root is None:
        return None
    root = primordial_root.resolve()
    if (root / "language" / "primordial").is_dir():
        return str(root / "language")
    if (root / "primordial").is_dir():
        return str(root)
    return str(root)


def _parse_json_stdout(stdout: str) -> dict[str, Any] | None:
    text = (stdout or "").strip()
    if not text:
        return None
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except ValueError:
        pass
    for line in reversed(text.splitlines()):
        candidate = line.strip()
        if not candidate.startswith("{"):
            continue
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except ValueError:
            continue
    return None


class PrimordialBridge:
    """Executes Primordial ``.prm`` programs or native Rust AOT binaries from Blitz-Swarm."""

    def __init__(
        self,
        blitz_config: BlitzConfig | None = None,
        *,
        primordial_root: Path | str | None = None,
        python_executable: str | None = None,
        timeout_seconds: float | None = None,
    ) -> None:
        self.blitz_config = blitz_config if blitz_config is not None else load_config()
        self.primordial_root = Path(primordial_root).resolve() if primordial_root is not None else None
        self.python_executable = python_executable or sys.executable
        if timeout_seconds is not None:
            self.timeout_seconds = float(
                _validate_positive_number(timeout_seconds, field_name="timeout_seconds")
            )
        else:
            default_t = int(getattr(self.blitz_config.swarm, "timeout_seconds", 300) or 300)
            self.timeout_seconds = float(max(default_t, 60))

    def _subprocess_env(self) -> dict[str, str]:
        env = dict(os.environ)
        extra_py = _resolve_primordial_pythonpath(self.primordial_root)
        if extra_py:
            existing = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = f"{extra_py}{os.pathsep}{existing}" if existing else extra_py
        return env

    def inspect(self, store_path: Path | str, run_id: str) -> dict[str, Any]:
        """Inspect a Primordial SQLite store read-only."""
        return inspect_primordial_store(store_path, run_id)

    def run(
        self,
        program: Path | str,
        *,
        store_path: Path | str,
        run_id: str,
        inputs: Mapping[str, Any] | None = None,
        roles: Sequence[str] | None = None,
        boards: Sequence[str] | None = None,
        role_map: Mapping[str, Any] | None = None,
        providers_config: Mapping[str, Any] | None = None,
        capabilities: Mapping[str, Any] | None = None,
        child_profiles: Mapping[str, Any] | None = None,
        allow_outbox: bool = False,
        detached_calls: bool = False,
        max_concurrency: int | None = None,
        entry: str | None = None,
        lock_path: Path | str | None = None,
        auto_lock: bool = True,
        package_root: Path | str | None = None,
        max_calls: int | None = None,
        max_output_bytes: int | None = None,
        timeout: float | None = None,
        extra_args: Sequence[str] | None = None,
    ) -> PrimordialRunReport:
        """Execute a Primordial ``.prm`` source or compiled native AOT binary."""
        program_path = Path(program)
        if not program_path.is_file():
            raise PrimordialExecutionError(f"Primordial program not found: {program_path}")

        if not isinstance(run_id, str) or not _VALID_RUN_ID_RE.fullmatch(run_id):
            raise PrimordialExecutionError(f"Invalid Primordial run_id: {run_id!r}")

        if max_concurrency is not None:
            if isinstance(max_concurrency, bool) or not isinstance(max_concurrency, int) or not (1 <= max_concurrency <= 64):
                raise PrimordialExecutionError(
                    f"max_concurrency must be an integer in 1..64, got {max_concurrency!r}"
                )

        if inputs is not None and not isinstance(inputs, Mapping):
            raise PrimordialExecutionError("inputs must be a JSON object mapping")

        validated_max_calls = (
            _validate_nonneg_int(max_calls, field_name="max_calls") if max_calls is not None else None
        )
        validated_max_output = (
            _validate_nonneg_int(max_output_bytes, field_name="max_output_bytes")
            if max_output_bytes is not None
            else None
        )
        validated_timeout = (
            float(_validate_positive_number(timeout, field_name="timeout")) if timeout is not None else None
        )

        is_source = program_path.suffix.lower() == ".prm"
        if not is_source and not os.access(program_path, os.X_OK):
            raise PrimordialExecutionError(f"Compiled Primordial binary is not executable: {program_path}")

        if providers_config is not None:
            providers_cfg = validate_providers_config(providers_config)
        else:
            providers_cfg = build_providers_config(self.blitz_config, role_map=role_map)

        if capabilities is not None:
            caps_cfg = validate_capabilities(capabilities)
        else:
            effective_roles = list(roles) if roles is not None else sorted(providers_cfg["roles"].keys())
            effective_boards = list(boards) if boards is not None else []
            caps_cfg = build_swarm_capabilities(
                effective_roles,
                effective_boards,
                child_profiles=child_profiles,
                allow_outbox=allow_outbox,
            )

        store_file = Path(store_path)
        store_file.parent.mkdir(parents=True, exist_ok=True)
        inputs_json = json.dumps(dict(inputs or {}), sort_keys=True, ensure_ascii=True)
        env = self._subprocess_env()
        effective_timeout = validated_timeout if validated_timeout is not None else self.timeout_seconds

        with tempfile.TemporaryDirectory(prefix="blitz-primordial-") as td:
            tmp_dir = Path(td)
            providers_file = tmp_dir / "providers.json"
            caps_file = tmp_dir / "capabilities.json"
            providers_file.write_text(
                json.dumps(providers_cfg, sort_keys=True, indent=2, ensure_ascii=True),
                encoding="utf-8",
            )
            caps_file.write_text(
                json.dumps(caps_cfg, sort_keys=True, indent=2, ensure_ascii=True),
                encoding="utf-8",
            )

            resolved_lock: Path | None = Path(lock_path) if lock_path is not None else None
            if is_source:
                pkg_root = Path(package_root) if package_root is not None else program_path.resolve().parent
                if resolved_lock is None and auto_lock:
                    auto_lock_file = tmp_dir / "primordial.lock"
                    lock_cmd = [
                        self.python_executable,
                        "-m",
                        "primordial",
                        "lock",
                        str(program_path),
                        "--root",
                        str(pkg_root),
                        "--output",
                        str(auto_lock_file),
                        "--update",
                        "--json",
                    ]
                    lock_proc = subprocess.run(
                        lock_cmd,
                        capture_output=True,
                        text=True,
                        timeout=effective_timeout,
                        env=env,
                    )
                    if lock_proc.returncode != 0:
                        parsed_lock = _parse_json_stdout(lock_proc.stdout)
                        return PrimordialRunReport(
                            status="error",
                            result=None,
                            run_id=run_id,
                            store_path=str(store_file),
                            raw_output=lock_proc.stdout or lock_proc.stderr,
                            returncode=lock_proc.returncode,
                            stderr=lock_proc.stderr,
                            diagnostic=parsed_lock.get("diagnostic") if parsed_lock else None,
                            command=lock_cmd,
                        )
                    resolved_lock = auto_lock_file

                cmd = [
                    self.python_executable,
                    "-m",
                    "primordial",
                    "run",
                    str(program_path),
                    "--root",
                    str(pkg_root),
                ]
            else:
                if resolved_lock is None:
                    sibling_lock = program_path.with_suffix(program_path.suffix + ".lock")
                    if sibling_lock.is_file():
                        resolved_lock = sibling_lock
                cmd = [str(program_path)]

            if resolved_lock is not None:
                cmd.extend(["--lock", str(resolved_lock)])
            cmd.extend(
                [
                    "--store",
                    str(store_file),
                    "--run-id",
                    run_id,
                    "--providers-config",
                    str(providers_file),
                    "--capabilities",
                    str(caps_file),
                    "--inputs",
                    inputs_json,
                ]
            )
            if entry:
                cmd.extend(["--entry", str(entry)])
            if detached_calls:
                cmd.append("--detached-calls")
            if max_concurrency is not None:
                cmd.extend(["--max-concurrency", str(max_concurrency)])
            if validated_max_calls is not None:
                cmd.extend(["--max-calls", str(validated_max_calls)])
            if validated_max_output is not None:
                cmd.extend(["--max-output-bytes", str(validated_max_output)])
            if validated_timeout is not None:
                cmd.extend(["--timeout", str(validated_timeout)])
            if extra_args:
                cmd.extend(str(a) for a in extra_args)
            cmd.append("--json")

            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=effective_timeout,
                    env=env,
                )
            except subprocess.TimeoutExpired as exc:
                raw_out = exc.stdout if isinstance(exc.stdout, str) else ""
                raw_err = exc.stderr if isinstance(exc.stderr, str) else ""
                return self._build_report(
                    status="timeout",
                    result=None,
                    run_id=run_id,
                    store_file=store_file,
                    raw_output=raw_out,
                    stderr=raw_err or f"Primordial run timed out after {effective_timeout}s",
                    returncode=124,
                    diagnostic={"code": "E_BRIDGE_TIMEOUT", "message": f"Timed out after {effective_timeout}s"},
                    command=cmd,
                )

        parsed = _parse_json_stdout(proc.stdout)
        if parsed is not None:
            status = str(parsed.get("status") or ("complete" if proc.returncode == 0 else "error"))
            result = parsed["result"] if "result" in parsed else parsed.get("value")
            diagnostic = parsed.get("diagnostic") if isinstance(parsed.get("diagnostic"), dict) else None
        else:
            status = "complete" if proc.returncode == 0 else "error"
            result = None
            diagnostic = None

        return self._build_report(
            status=status,
            result=result,
            run_id=run_id,
            store_file=store_file,
            raw_output=proc.stdout,
            stderr=proc.stderr,
            returncode=proc.returncode,
            diagnostic=diagnostic,
            command=cmd,
        )

    def _build_report(
        self,
        *,
        status: str,
        result: Any,
        run_id: str,
        store_file: Path,
        raw_output: str,
        stderr: str,
        returncode: int,
        diagnostic: dict[str, Any] | None,
        command: list[str],
    ) -> PrimordialRunReport:
        inspection: dict[str, Any] | None = None
        events_count = 0
        board_entries: list[dict[str, Any]] = []
        artifacts_count = 0
        uncertain_intents: list[str] = []

        if store_file.is_file():
            try:
                inspection = inspect_primordial_store(store_file, run_id)
                events_count = int(inspection["events_count"])
                board_entries = list(inspection["board_entries"])
                artifacts_count = int(inspection["artifacts_count"])
                uncertain_intents = list(inspection["uncertain_intents"])
                if result is None and inspection["run"].get("result") is not None:
                    result = inspection["run"]["result"]
            except PrimordialBridgeError:
                inspection = None

        return PrimordialRunReport(
            status=status,
            result=result,
            run_id=run_id,
            store_path=str(store_file),
            events_count=events_count,
            board_entries=board_entries,
            artifacts_count=artifacts_count,
            uncertain_intents=uncertain_intents,
            raw_output=raw_output,
            returncode=returncode,
            stderr=stderr,
            diagnostic=diagnostic,
            command=command,
            inspection=inspection,
        )


# ---------------------------------------------------------------------------
# 5. CLI Entry Point (`blitz primordial` / `blitz-swarm primordial`)
# ---------------------------------------------------------------------------


def _parse_json_object_arg(raw: str, *, flag: str) -> dict[str, Any]:
    try:
        parsed = json.loads(raw)
    except ValueError as exc:
        raise PrimordialBridgeError(f"{flag} must be valid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise PrimordialBridgeError(f"{flag} must be a JSON object")
    return parsed


def _split_csv(raw: str | None) -> list[str] | None:
    if raw is None:
        return None
    return [item.strip() for item in raw.split(",") if item.strip()]


def build_primordial_arg_parser(prog: str = "blitz primordial") -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Run or inspect a Primordial durable execution kernel from Blitz-Swarm.",
    )
    parser.add_argument(
        "--program",
        type=Path,
        default=None,
        help="Path to a Primordial .prm source file or precompiled native Rust AOT executable",
    )
    parser.add_argument(
        "--primordial-root",
        type=Path,
        default=None,
        help="Path to Primordial checkout or language/ directory (added to PYTHONPATH for .prm runs)",
    )
    parser.add_argument(
        "--store",
        type=Path,
        required=True,
        help="SQLite store path for Primordial durable journal and blackboard state",
    )
    parser.add_argument(
        "--run-id",
        required=True,
        help="Durable Primordial run identity",
    )
    parser.add_argument(
        "--inputs",
        default="{}",
        help="JSON object of typed entry inputs (default: '{}')",
    )
    parser.add_argument(
        "--role-map",
        default=None,
        help="Optional JSON object mapping Primordial roles to Blitz-Swarm provider ids or specs",
    )
    parser.add_argument(
        "--roles",
        default=None,
        help="Optional comma-separated role names granted model.call capability",
    )
    parser.add_argument(
        "--boards",
        default=None,
        help="Optional comma-separated board names granted board.read/board.write capabilities",
    )
    parser.add_argument(
        "--allow-outbox",
        action="store_true",
        help="Grant outbox.write capability (default: withheld for least privilege)",
    )
    parser.add_argument(
        "--detached-calls",
        action="store_true",
        help="Pass --detached-calls so provider calls outlive the Primordial driver process",
    )
    parser.add_argument(
        "--max-concurrency",
        type=int,
        default=None,
        help="Maximum concurrent Primordial child tasks (1..64)",
    )
    parser.add_argument(
        "--entry",
        default=None,
        help="Optional Primordial entry task/function name",
    )
    parser.add_argument(
        "--lock",
        type=Path,
        default=None,
        help="Optional explicit primordial.lock path (overrides auto-lock)",
    )
    parser.add_argument(
        "--no-auto-lock",
        action="store_true",
        help="Disable automatic lockfile generation for .prm source execution",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional path to blitz.toml (defaults to standard Blitz-Swarm lookup)",
    )
    parser.add_argument(
        "--inspect-only",
        action="store_true",
        help="Read-only inspection of --store and --run-id without executing a program",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="emit_json",
        help="Emit machine-readable JSON output",
    )
    return parser


def _format_human_inspection(info: Mapping[str, Any]) -> str:
    ext = ", ".join(info.get("schema_extensions") or []) or "base"
    lines = [
        f"Primordial Store Inspection — run_id={info['run_id']}",
        f"  store:             {info['store_path']} (schema v{info['schema_version']}, extensions={ext})",
        f"  events:            {info['events_count']}",
        f"  intents:           {len(info['intents'])} (retries={len(info['retries'])}, uncertain={len(info['uncertain_intents'])})",
        f"  provider_receipts: {len(info['provider_receipts'])}",
        f"  artifacts:         {info['artifacts_count']} (run_reachable={len(info['run_artifact_ids'])})",
        f"  boards:            {len(info['boards'])} (entries={info['board_entries_count']})",
    ]
    if info["uncertain_intents"]:
        lines.append(f"  uncertain_addrs:   {', '.join(info['uncertain_intents'])}")
    return "\n".join(lines)


def _format_human_report(report: PrimordialRunReport) -> str:
    lines = [
        f"Primordial Run — status={report.status} run_id={report.run_id}",
        f"  store:             {report.store_path}",
        f"  events:            {report.events_count}",
        f"  artifacts:         {report.artifacts_count}",
        f"  board_entries:     {len(report.board_entries)}",
        f"  uncertain_intents: {len(report.uncertain_intents)}",
    ]
    if report.result is not None:
        lines.append(f"  result:            {json.dumps(report.result, ensure_ascii=True)}")
    if report.diagnostic:
        lines.append(f"  diagnostic:        {json.dumps(report.diagnostic, ensure_ascii=True)}")
    return "\n".join(lines)


def primordial_cli_main(argv: Sequence[str] | None = None) -> int:
    """CLI handler for ``blitz primordial`` / ``blitz-swarm primordial``."""
    parser = build_primordial_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        if args.inspect_only:
            info = inspect_primordial_store(args.store, args.run_id)
            if args.emit_json:
                print(json.dumps(info, sort_keys=True, ensure_ascii=True))
            else:
                print(_format_human_inspection(info))
            return 0

        if args.program is None:
            parser.error("--program is required unless --inspect-only is specified")

        inputs = _parse_json_object_arg(args.inputs, flag="--inputs")
        role_map = (
            _parse_json_object_arg(args.role_map, flag="--role-map")
            if args.role_map is not None
            else None
        )
        cfg = load_config(args.config)
        bridge = PrimordialBridge(cfg, primordial_root=args.primordial_root)
        report = bridge.run(
            args.program,
            store_path=args.store,
            run_id=args.run_id,
            inputs=inputs,
            roles=_split_csv(args.roles),
            boards=_split_csv(args.boards),
            role_map=role_map,
            allow_outbox=bool(args.allow_outbox),
            detached_calls=bool(args.detached_calls),
            max_concurrency=args.max_concurrency,
            entry=args.entry,
            lock_path=args.lock,
            auto_lock=not bool(args.no_auto_lock),
        )
        if args.emit_json:
            print(json.dumps(report.to_dict(), sort_keys=True, ensure_ascii=True))
        else:
            print(_format_human_report(report))
        return 0 if report.status in ("complete", "paused") and report.returncode == 0 else 1
    except (ConfigError, PrimordialBridgeError) as exc:
        if args.emit_json:
            print(json.dumps({"status": "error", "error": str(exc)}, sort_keys=True, ensure_ascii=True))
        else:
            print(f"blitz-swarm: primordial error: {exc}", file=sys.stderr)
        return 2


__all__ = [
    "ALL_PRIMORDIAL_EFFECTS",
    "CapabilityDelegationError",
    "PROVIDERS_SCHEMA",
    "PrimordialBridge",
    "PrimordialBridgeError",
    "PrimordialExecutionError",
    "PrimordialRunReport",
    "ProviderMappingError",
    "build_primordial_arg_parser",
    "build_providers_config",
    "build_swarm_capabilities",
    "inspect_primordial_store",
    "primordial_cli_main",
    "validate_capabilities",
    "validate_providers_config",
]


if __name__ == "__main__":
    raise SystemExit(primordial_cli_main())
