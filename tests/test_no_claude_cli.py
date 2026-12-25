"""MITNC-1.0 compliance guard (Poteto L2/L3).

Ensures the public blitz-swarm repository ships with:
  1. Zero built-in Claude CLI adapter or Anthropic contrib package.
  2. Zero [backend.providers.claude] provider in blitz.toml or backend="claude" in mythos.toml.
  3. MITNC-1.0 license in LICENSE and pyproject.toml.
  4. Zero AI Co-Authored-By instructions in AGENTS.md and zero Claude author headers in design docs.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import backends

REPO = Path(__file__).resolve().parents[1]


def test_no_claude_adapter_or_anthropic_contrib_in_repo():
    registered = set(backends.registered_backends())
    assert "claude_cli" not in registered
    assert "claude" not in registered
    assert not hasattr(backends, "ClaudeCLIBackend")
    assert not (REPO / "contrib" / "managed_agents").exists()


def test_shipped_configs_do_not_include_claude_provider():
    blitz = tomllib.loads((REPO / "blitz.toml").read_text(encoding="utf-8"))
    providers = set((blitz.get("backend") or {}).get("providers", {}).keys())
    assert "claude" not in providers
    assert (blitz.get("backend") or {}).get("default") != "claude"

    mythos = tomllib.loads((REPO / "mythos.toml").read_text(encoding="utf-8"))
    assert (mythos.get("models") or {}).get("backend") != "claude"


def test_license_is_mitnc_1_0():
    lic = (REPO / "LICENSE").read_text(encoding="utf-8")
    assert "MITNC-1.0" in lic
    pyproject = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["license"] == "LicenseRef-MITNC-1.0"


def test_no_claude_co_author_or_author_attribution():
    agents_md = (REPO / "AGENTS.md").read_text(encoding="utf-8")
    assert "Commits end with the" not in agents_md
    assert "Never add `Co-Authored-By`" in agents_md

    for doc_name in ("MYTHOS-SWARM-PLAN.md", "MYTHOS-SWARM-RESEARCH.md", "CITATION.cff"):
        text = (REPO / doc_name).read_text(encoding="utf-8")
        assert "Author: Claude" not in text, f"{doc_name} still credits Claude as author"
