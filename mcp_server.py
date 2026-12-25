#!/usr/bin/env python3
"""Zero-dependency stdlib MCP (Model Context Protocol) server for Blitz-Swarm.

Exposes Blitz-Swarm's live Agentic Synchronisation, Consensus, Mythos, and
G-Memory surfaces over JSON-RPC 2.0 stdio so any MCP-capable agent harness
can invoke and synchronize with the swarm natively.

Usage:
    python mcp_server.py
    blitz-mcp
"""

from __future__ import annotations

import asyncio
import json
import sys
from typing import Any

from agents import plan_agents
from backends.models import format_models_table
from config import load_config
from gmemory.store import MemoryStore
from sync.engine import run_sync_swarm

PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "blitz-swarm", "version": "0.6.0"}

TOOLS: list[dict[str, Any]] = [
    {
        "name": "blitz_list_models",
        "description": "List resolved role -> tier -> model mappings and provider capabilities (no model call).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "backend": {"type": "string", "description": "Optional provider id from blitz.toml."},
            },
        },
    },
    {
        "name": "blitz_plan",
        "description": "Preview the dynamic swarm composition for a topic without invoking any model.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "topic": {"type": "string", "description": "Research topic or task specification."},
                "backend": {"type": "string", "description": "Optional provider id."},
                "domain": {"type": "string", "description": "Prompt domain preset (default from blitz.toml)."},
            },
            "required": ["topic"],
        },
    },
    {
        "name": "blitz_memory_query",
        "description": "Query Blitz-Swarm's G-Memory (FTS5 + Tier 1-3 insights/queries/skills) for prior findings.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "topic": {"type": "string", "description": "Query string to retrieve prior swarm findings."},
                "db_path": {"type": "string", "description": "Optional SQLite memory path override."},
            },
            "required": ["topic"],
        },
    },
    {
        "name": "blitz_run_sync",
        "description": "Run a live reactive Agentic Synchronisation swarm (--mode sync) on a topic.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "topic": {"type": "string", "description": "Topic to research and synchronize on."},
                "backend": {"type": "string", "description": "Optional provider id."},
                "max_cycles": {"type": "integer", "minimum": 1, "maximum": 8, "default": 3},
                "max_concurrency": {"type": "integer", "minimum": 1, "maximum": 16},
                "no_redis": {"type": "boolean", "default": True},
                "no_grounding": {"type": "boolean", "default": False},
                "no_llm_plan": {"type": "boolean", "default": False},
            },
            "required": ["topic"],
        },
    },
    {
        "name": "blitz_run_consensus",
        "description": "Run a Grounded SOTA Consensus swarm (--mode consensus) on a topic.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "topic": {"type": "string", "description": "Topic to research."},
                "backend": {"type": "string"},
                "max_rounds": {"type": "integer", "minimum": 1, "maximum": 8, "default": 4},
                "no_redis": {"type": "boolean", "default": True},
                "no_grounding": {"type": "boolean", "default": False},
                "no_llm_plan": {"type": "boolean", "default": False},
            },
            "required": ["topic"],
        },
    },
    {
        "name": "blitz_run_mythos",
        "description": "Run a Mythos planner -> synchronized executors -> verifier swarm on an engineering task.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "task": {"type": "string", "description": "Engineering or proof task specification."},
                "backend": {"type": "string"},
                "max_replans": {"type": "integer", "minimum": 0, "maximum": 5},
                "cost_ceiling": {"type": "number", "minimum": 0.1},
            },
            "required": ["task"],
        },
    },
]


def _run_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    args = arguments or {}
    cfg = load_config()

    if name == "blitz_list_models":
        backend_id = args.get("backend") or None
        import orchestrator as orch  # noqa: PLC0415

        table = format_models_table(cfg, backend_id) + "\n" + orch._capabilities_table(cfg, backend_id)
        return {"ok": True, "text": table}

    if name == "blitz_plan":
        topic = str(args.get("topic") or "").strip()
        if not topic:
            raise ValueError("topic is required")
        backend_id = args.get("backend") or cfg.backend.default
        domain = args.get("domain") or cfg.swarm.domain
        planned = plan_agents(
            topic,
            use_llm=False,
            domain=domain,
            persona_critics=cfg.swarm.persona_critics,
            backend_id=backend_id,
            max_agents=cfg.swarm.max_agents,
        )
        return {
            "ok": True,
            "topic": topic,
            "backend": backend_id,
            "agent_count": len(planned),
            "agents": [
                {"id": a.id, "role": a.role, "subtopic": a.subtopic}
                for a in planned
            ],
        }

    if name == "blitz_memory_query":
        topic = str(args.get("topic") or "").strip()
        if not topic:
            raise ValueError("topic is required")
        db_path = args.get("db_path")
        store = MemoryStore.open(db_path, cfg=cfg, embedder=None, llm=None) if db_path else MemoryStore.open_default(cfg=cfg, embedder=None, llm=None)
        try:
            ctx, res = store.context_for(topic)
            return {
                "ok": True,
                "topic": topic,
                "insights": len(res.insights),
                "related_queries": len(res.related_queries),
                "context": ctx,
            }
        finally:
            store.close()

    if name == "blitz_run_sync":
        topic = str(args.get("topic") or "").strip()
        if not topic:
            raise ValueError("topic is required")
        summary = asyncio.run(
            run_sync_swarm(
                topic,
                max_cycles=int(args.get("max_cycles") or 3),
                use_redis=not bool(args.get("no_redis", True)),
                backend_id=args.get("backend") or None,
                use_grounding=False if args.get("no_grounding") else None,
                use_llm_plan=not bool(args.get("no_llm_plan", False)),
                max_concurrency=args.get("max_concurrency"),
            )
        )
        return {
            "ok": True,
            "output_path": str(summary.filepath),
            "trace_path": str(summary.trace_path),
            "convergence_reason": summary.convergence_reason,
            "consensus_reached": summary.consensus_reached,
            "revisions": summary.revisions,
            "claim_counts": summary.claim_counts,
            "wall_clock_s": summary.wall_clock_s,
        }

    if name == "blitz_run_consensus":
        topic = str(args.get("topic") or "").strip()
        if not topic:
            raise ValueError("topic is required")
        import orchestrator as orch  # noqa: PLC0415

        out_path = asyncio.run(
            orch.run_swarm(
                topic,
                max_rounds=int(args.get("max_rounds") or cfg.swarm.max_rounds),
                use_redis=not bool(args.get("no_redis", True)),
                backend_id=args.get("backend") or None,
                use_grounding=False if args.get("no_grounding") else None,
                use_llm_plan=not bool(args.get("no_llm_plan", False)),
            )
        )
        return {"ok": True, "output_path": str(out_path)}

    if name == "blitz_run_mythos":
        task = str(args.get("task") or "").strip()
        if not task:
            raise ValueError("task is required")
        from mythos import load_mythos_config, run_mythos  # noqa: PLC0415

        mcfg = load_mythos_config()
        if args.get("backend"):
            mcfg.backend = str(args["backend"])
        if args.get("max_replans") is not None:
            mcfg.max_replans = int(args["max_replans"])
        if args.get("cost_ceiling") is not None:
            mcfg.cost_ceiling_usd = float(args["cost_ceiling"])
        res = asyncio.run(run_mythos(task, mcfg))
        return {"ok": True, **res.summary_dict()}

    raise KeyError(f"Unknown tool: {name}")


def handle_rpc_request(req: dict[str, Any]) -> dict[str, Any] | None:
    """Process one JSON-RPC 2.0 MCP message; returns response dict or None for notifications."""
    method = req.get("method", "")
    req_id = req.get("id")
    params = req.get("params") or {}

    # Notifications have no id and expect no reply.
    if req_id is None and method.startswith("notifications/"):
        return None

    def _ok(result: dict[str, Any]) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    def _err(code: int, message: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}

    if method == "initialize":
        return _ok({
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {"tools": {}},
            "serverInfo": SERVER_INFO,
        })
    if method == "ping":
        return _ok({})
    if method == "tools/list":
        return _ok({"tools": TOOLS})
    if method == "tools/call":
        tool_name = params.get("name", "")
        tool_args = params.get("arguments") or {}
        try:
            payload = _run_tool(tool_name, tool_args)
            return _ok({
                "content": [{"type": "text", "text": json.dumps(payload, indent=2)}],
                "isError": False,
            })
        except KeyError as exc:
            return _err(-32601, str(exc))
        except Exception as exc:
            return _ok({
                "content": [{"type": "text", "text": json.dumps({"ok": False, "error": str(exc)})}],
                "isError": True,
            })

    return _err(-32601, f"Method not found: {method}")


def main() -> None:
    """Line-delimited JSON-RPC 2.0 stdio loop."""
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}}
        else:
            resp = handle_rpc_request(req)
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
