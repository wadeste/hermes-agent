"""Memexia Agent Memory — Hermes MemoryProvider plugin.

Routes Hermes built-in memory writes to Memexia's agent-memory subsystem
(`POST /api/v1/agent-memory/*`). Each Hermes profile is a distinct agent_id
with its own STM zone (`10-Agent-Memory/<agent>/`) and Hindsight LTM bank
(`agent-<id>`).

Architecture:
  - on_memory_write hook mirrors built-in `memory()` tool calls to Memexia
  - initialize() regenerates MEMORY.md/USER.md from Memexia at session start
    (the "derived view" pattern — Memexia is source of truth, file is the
    system-prompt cache)
  - get_tool_schemas exposes 10 LLM-facing tools (admin tools live on a
    separate memexia-admin MCP server)
  - prefetch() pulls relevant agent memory before each turn (500ms hard cap)

Built-in MEMORY.md/USER.md remains active per the Hermes contract — this
provider augments rather than replaces. The discrimination rule (agent
observed vs user asserted) is taught by the memexia-agent-memory skill.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from agent.memory_provider import MemoryProvider
from tools.registry import tool_error

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# HTTP client (lazy httpx import to avoid forcing the dep at module load)
# ---------------------------------------------------------------------------

_DEFAULT_API_URL = "http://localhost:3000"
_PREFETCH_TIMEOUT = 0.5  # seconds — hard cap per spec §11.6 #3
_DEFAULT_TIMEOUT = 8.0   # seconds — for save/render/etc.
_HEALTH_CHECK_PATH = "/health"


def _get_httpx():
    try:
        import httpx
        return httpx
    except ImportError:
        return None


class _MemexiaClient:
    """Thin HTTP client for the Memexia Router REST API.

    Uses httpx if available; surfaces a clear error otherwise. All calls
    set X-API-Key (router auth) and X-Agent-Id (per-agent isolation).
    """

    def __init__(self, base_url: str, api_key: str, agent_id: str):
        self._base = base_url.rstrip("/")
        self._api_key = api_key
        self._agent_id = agent_id
        self._httpx = _get_httpx()
        if self._httpx is None:
            raise ImportError("httpx is required for memexia-agent-memory: pip install httpx")
        self._client = self._httpx.Client(timeout=_DEFAULT_TIMEOUT)

    @property
    def agent_id(self) -> str:
        return self._agent_id

    def _headers(self, extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        h = {
            "Content-Type": "application/json",
            "X-API-Key": self._api_key,
            "X-Agent-Id": self._agent_id,
        }
        if extra:
            h.update(extra)
        return h

    def health(self) -> bool:
        try:
            resp = self._client.get(f"{self._base}{_HEALTH_CHECK_PATH}", timeout=2.0)
            return resp.status_code == 200
        except Exception:
            return False

    def post(self, path: str, payload: Dict[str, Any], timeout: Optional[float] = None) -> Optional[dict]:
        url = f"{self._base}{path}"
        try:
            resp = self._client.post(
                url,
                json={**payload, "agent_id": self._agent_id},
                headers=self._headers(),
                timeout=timeout if timeout is not None else _DEFAULT_TIMEOUT,
            )
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            logger.warning("memexia-agent-memory POST %s failed: %s", path, e)
            return None

    def get(self, path: str, params: Optional[Dict[str, Any]] = None, timeout: Optional[float] = None) -> Optional[dict]:
        url = f"{self._base}{path}"
        merged_params = {"agent_id": self._agent_id, **(params or {})}
        try:
            resp = self._client.get(
                url,
                params=merged_params,
                headers=self._headers(),
                timeout=timeout if timeout is not None else _DEFAULT_TIMEOUT,
            )
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            logger.warning("memexia-agent-memory GET %s failed: %s", path, e)
            return None

    def close(self) -> None:
        try:
            self._client.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Tool schemas — 10 LLM-facing tools (admin tools are on memexia-admin MCP)
# ---------------------------------------------------------------------------

_LLM_TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "name": "agent_memory_recall",
        "description": (
            "Search YOUR own memory across scratchpad, short-term, and your LTM bank. "
            "Returns entries you've previously saved or that the system has remembered for you. "
            "Use for: 'what did I learn about X', 'have I seen this before', recovering session state. "
            "Does NOT return user knowledge or other agents' memory."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query (optional — omit for recent-first listing)"},
                "layers": {"type": "array", "items": {"type": "string", "enum": ["scratchpad", "short-term", "ltm"]}, "description": "Layers to search (default: all three)"},
                "tags": {"type": "array", "items": {"type": "string"}, "description": "Tag filters"},
                "limit": {"type": "integer", "description": "Max results (default 20)"},
            },
        },
    },
    {
        "name": "agent_memory_save",
        "description": (
            "Save an entry to YOUR memory at a chosen layer. Use for explicit storage with a known "
            "layer choice. For automatic classification + dedup, use agent_memory_remember instead."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "layer": {"type": "string", "enum": ["scratchpad", "short-term", "ltm"]},
                "content": {"type": "string"},
                "type": {"type": "string", "enum": ["World", "Experience", "Opinion", "Observation"]},
                "confidence": {"type": "number", "description": "0.0–1.0"},
                "target": {"type": "string", "enum": ["memory", "user"], "description": "Routes to MEMORY.md or USER.md when rendered"},
                "tags": {"type": "array", "items": {"type": "string"}},
                "pinned": {"type": "boolean", "description": "Pin = near-guaranteed render in your MEMORY.md"},
            },
            "required": ["layer", "content"],
        },
    },
    {
        "name": "agent_memory_remember",
        "description": (
            "Smart-store an entry into YOUR memory: searches for duplicates, classifies type/confidence, "
            "auto-routes to scratchpad or short-term. Preferred over agent_memory_save when you don't "
            "know the layer or want dedup."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "content": {"type": "string"},
                "source": {"type": "string", "description": "Source identifier (e.g. 'session-observation')"},
                "context": {"type": "string", "description": "Project context, etc."},
                "urgency": {"type": "string", "enum": ["low", "normal", "high"], "description": "high → forces short-term"},
                "target": {"type": "string", "enum": ["memory", "user"]},
                "pinned": {"type": "boolean"},
                "force": {"type": "boolean", "description": "Skip dedup check"},
            },
            "required": ["content"],
        },
    },
    {
        "name": "agent_memory_query",
        "description": (
            "Natural-language synthesised answer over YOUR memory. Faster than reading 10 recall hits "
            "when you want a summary."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "layers": {"type": "array", "items": {"type": "string", "enum": ["scratchpad", "short-term", "ltm"]}},
                "limit": {"type": "integer"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "agent_memory_list",
        "description": "Enumerate YOUR entries at a given layer (no search). Use when recall isn't right.",
        "parameters": {
            "type": "object",
            "properties": {
                "layer": {"type": "string", "enum": ["scratchpad", "short-term", "ltm"]},
                "target": {"type": "string", "enum": ["memory", "user"]},
                "limit": {"type": "integer"},
            },
            "required": ["layer"],
        },
    },
    {
        "name": "agent_memory_move",
        "description": (
            "Promote/demote one of YOUR entries between layers. Allowed transitions: "
            "scratchpad→short-term, short-term→ltm, short-term→scratchpad. Skipping not allowed."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "entry_id": {"type": "string"},
                "to_layer": {"type": "string", "enum": ["scratchpad", "short-term", "ltm"]},
                "reason": {"type": "string"},
            },
            "required": ["entry_id", "to_layer"],
        },
    },
    {
        "name": "agent_memory_supersede",
        "description": (
            "Replace an existing entry of YOURS with new content. Old entry preserved as "
            "superseded (audit trail). Use this instead of remove+save when the new content "
            "improves on the old."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "old_entry_id": {"type": "string"},
                "new_content": {"type": "string"},
                "reason": {"type": "string"},
            },
            "required": ["old_entry_id", "new_content"],
        },
    },
    {
        "name": "agent_memory_pin",
        "description": (
            "Mark an entry of YOURS as pinned — gives it a +5.0 score boost so it's near-"
            "guaranteed to render in your next MEMORY.md regeneration."
        ),
        "parameters": {
            "type": "object",
            "properties": {"entry_id": {"type": "string"}},
            "required": ["entry_id"],
        },
    },
    {
        "name": "agent_memory_unpin",
        "description": "Clear the pinned flag on one of YOUR entries.",
        "parameters": {
            "type": "object",
            "properties": {"entry_id": {"type": "string"}},
            "required": ["entry_id"],
        },
    },
    {
        "name": "agent_memory_remove",
        "description": (
            "Soft-delete an entry of YOURS. The file is kept for audit but the entry is "
            "marked removed and excluded from recall + render."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "entry_id": {"type": "string"},
                "reason": {"type": "string"},
            },
            "required": ["entry_id"],
        },
    },
]


# ---------------------------------------------------------------------------
# MemoryProvider implementation
# ---------------------------------------------------------------------------

class MemexiaAgentMemoryProvider(MemoryProvider):
    """Routes Hermes agent memory through the Memexia agent-memory subsystem."""

    def __init__(self):
        self._client: Optional[_MemexiaClient] = None
        self._agent_id: str = ""
        self._hermes_home: str = ""
        self._session_id: str = ""
        self._initialised: bool = False
        # Bounded retry queue for writes that fail when the router is unreachable.
        self._retry_lock = threading.Lock()
        self._retry_queue: List[Dict[str, Any]] = []
        self._max_retry_queue = 100

    @property
    def name(self) -> str:
        return "memexia-agent-memory"

    # -- Lifecycle --------------------------------------------------------

    def is_available(self) -> bool:
        """Check we have the API URL configured. Per ABC contract: NO network calls."""
        return bool(os.environ.get("MEMEXIA_API_URL", _DEFAULT_API_URL)) and \
               bool(os.environ.get("MEMEXIA_API_KEY"))

    def get_config_schema(self) -> List[Dict[str, Any]]:
        return [
            {
                "key": "api_url",
                "description": "Memexia Router base URL",
                "default": _DEFAULT_API_URL,
                "env_var": "MEMEXIA_API_URL",
            },
            {
                "key": "api_key",
                "description": "Memexia API key",
                "secret": True,
                "required": True,
                "env_var": "MEMEXIA_API_KEY",
            },
        ]

    def initialize(self, session_id: str, **kwargs) -> None:
        """Set up client, regenerate MEMORY.md/USER.md from Memexia state.

        kwargs include hermes_home (path), agent_identity (profile name),
        platform, etc. We use agent_identity as the Memexia agent_id so
        each Hermes profile gets its own private memory.
        """
        self._session_id = session_id
        self._hermes_home = str(kwargs.get("hermes_home") or "")

        # Resolve agent_id: prefer agent_identity (profile name), fall back to
        # a sane default. Never silently use a shared bucket.
        agent_identity = kwargs.get("agent_identity")
        if not agent_identity:
            agent_identity = self._infer_agent_id_from_hermes_home(self._hermes_home)
        self._agent_id = str(agent_identity or "default")

        api_url = os.environ.get("MEMEXIA_API_URL", _DEFAULT_API_URL)
        api_key = os.environ.get("MEMEXIA_API_KEY", "")
        if not api_key:
            logger.error("memexia-agent-memory: MEMEXIA_API_KEY not set — provider inactive")
            self._client = None
            self._initialised = False
            return

        try:
            self._client = _MemexiaClient(api_url, api_key, self._agent_id)
        except ImportError as e:
            logger.error("memexia-agent-memory: %s — provider inactive", e)
            self._client = None
            self._initialised = False
            return

        # Regenerate MEMORY.md/USER.md from current Memexia state. This is the
        # derived-view pattern — Memexia is the source of truth, the file is
        # what gets injected into the system prompt.
        if self._client.health():
            self._regenerate_memory_files()
            self._initialised = True
            logger.info("memexia-agent-memory: initialised for agent %s (session %s)", self._agent_id, session_id)
        else:
            logger.warning(
                "memexia-agent-memory: router at %s not reachable at session start — "
                "MEMORY.md from previous session preserved, writes will queue for retry",
                api_url,
            )
            self._initialised = False

    def shutdown(self) -> None:
        # Flush any remaining retry-queue items best-effort.
        if self._client:
            self._flush_retry_queue()
            self._client.close()

    # -- System prompt + prefetch ----------------------------------------

    def system_prompt_block(self) -> str:
        if not self._client:
            return ""
        return (
            "Memexia Agent Memory active.\n"
            f"  Agent ID:     {self._agent_id}\n"
            f"  STM zone:     10-Agent-Memory/{self._agent_id}/\n"
            f"  LTM bank:     agent-{self._agent_id}\n"
            f"  Tools:        agent_memory_recall, _save, _remember, _query, _list, _move, _supersede, _pin, _unpin, _remove\n"
            f"  MEMORY.md:    derived view — regenerated from Memexia each session\n"
            f"  Discrimination rule: user-asserted → general Memexia (memexia_capture/teach); "
            f"agent-observed → this provider's tools."
        )

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        """Pull relevant agent memory for upcoming turn. Hard 500ms cap."""
        if not self._client or not query.strip():
            return ""
        try:
            result = self._client.post(
                "/api/v1/agent-memory/recall",
                {
                    "query": query,
                    "layers": ["short-term", "ltm"],  # scratchpad too noisy for prefetch
                    "limit": 3,
                    "include_superseded": False,
                    "include_removed": False,
                },
                timeout=_PREFETCH_TIMEOUT,
            )
            if not result or not result.get("success"):
                return ""
            entries = result.get("data", {}).get("entries", []) or []
            if not entries:
                return ""
            lines = ["[Memexia agent memory — relevant prior context]"]
            for e in entries:
                preview = e.get("title_preview") or (e.get("content") or "")[:200]
                lines.append(f"- ({e.get('layer', '?')}) {preview}")
            return "\n".join(lines)
        except Exception as e:
            logger.debug("memexia-agent-memory prefetch failed (non-fatal): %s", e)
            return ""

    # -- Tool schemas + dispatch -----------------------------------------

    def get_tool_schemas(self) -> List[Dict[str, Any]]:
        if not self._client:
            return []
        return _LLM_TOOL_SCHEMAS

    def handle_tool_call(self, tool_name: str, args: Dict[str, Any], **kwargs) -> str:
        if not self._client:
            return tool_error("memexia-agent-memory provider not initialised")

        verb_map = {
            "agent_memory_recall": ("/api/v1/agent-memory/recall", "POST"),
            "agent_memory_save": ("/api/v1/agent-memory/save", "POST"),
            "agent_memory_remember": ("/api/v1/agent-memory/remember", "POST"),
            "agent_memory_query": ("/api/v1/agent-memory/query", "POST"),
            "agent_memory_list": ("/api/v1/agent-memory/list", "GET"),
            "agent_memory_move": ("/api/v1/agent-memory/move", "POST"),
            "agent_memory_supersede": ("/api/v1/agent-memory/supersede", "POST"),
            "agent_memory_pin": ("/api/v1/agent-memory/pin", "POST"),
            "agent_memory_unpin": ("/api/v1/agent-memory/unpin", "POST"),
            "agent_memory_remove": ("/api/v1/agent-memory/remove", "POST"),
        }

        spec = verb_map.get(tool_name)
        if not spec:
            return tool_error(f"Unknown memexia-agent-memory tool: {tool_name}")

        path, method = spec
        try:
            if method == "POST":
                result = self._client.post(path, args)
            else:
                result = self._client.get(path, args)
            if not result:
                return tool_error(f"memexia-agent-memory {tool_name} call failed (router unreachable)")
            return json.dumps(result.get("data", result), indent=2)
        except Exception as e:
            logger.error("memexia-agent-memory tool %s failed: %s", tool_name, e)
            return tool_error(f"memexia-agent-memory {tool_name}: {e}")

    # -- on_memory_write hook (mirror built-in writes) -------------------

    def on_memory_write(
        self,
        action: str,
        target: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Mirror built-in memory() tool calls to Memexia STM.

        Built-in writes MEMORY.md/USER.md synchronously, then this hook fires.
        We mirror to Memexia in a background thread so we don't block the
        agent's response.

        ``metadata`` (added upstream after the original ABC) carries
        provenance: write_origin, execution_context, session_id,
        parent_session_id, platform, tool_name. We tag select fields onto
        the Memexia entry so the operator can reconstruct write sources later.
        """
        if not self._client:
            self._enqueue_retry({
                "action": action,
                "target": target,
                "content": content,
                "metadata": metadata or {},
            })
            return

        provenance_tags = self._provenance_tags(metadata)
        provenance_context = self._provenance_context(metadata)

        def _async_mirror():
            try:
                if action == "add":
                    self._client.post(  # type: ignore[union-attr]
                        "/api/v1/agent-memory/remember",
                        {
                            "content": content,
                            "target": target,
                            "source": "hermes-builtin-memory-mirror",
                            **({"context": provenance_context} if provenance_context else {}),
                            **({"tags": provenance_tags} if provenance_tags else {}),
                        },
                    )
                elif action == "replace":
                    # Built-in replace is substring-based; we don't have the entry_id
                    # to call our supersede endpoint cleanly. Best-effort: write the new
                    # content as a fresh entry. The next render will dedup if the old
                    # entry survives — otherwise no harm.
                    self._client.post(  # type: ignore[union-attr]
                        "/api/v1/agent-memory/remember",
                        {
                            "content": content,
                            "target": target,
                            "source": "hermes-builtin-memory-mirror",
                            "context": provenance_context or "superseded-via-builtin-replace",
                            **({"tags": provenance_tags} if provenance_tags else {}),
                        },
                    )
                elif action == "remove":
                    # Same constraint — built-in remove is substring-based.
                    # We log this so an operator can clean up Memexia later if the
                    # discrepancy matters; recall accuracy is unaffected because
                    # the file no longer carries the entry into the system prompt.
                    logger.info(
                        "memexia-agent-memory: built-in remove for target=%s (substring); "
                        "Memexia entry not auto-removed (no entry_id mapping). Use "
                        "agent_memory_remove(entry_id) if precise removal is needed.",
                        target,
                    )
            except Exception as e:
                logger.debug("memexia-agent-memory mirror failed: %s", e)
                self._enqueue_retry({
                    "action": action,
                    "target": target,
                    "content": content,
                    "metadata": metadata or {},
                })

        threading.Thread(target=_async_mirror, daemon=True, name="memexia-agent-memory-mirror").start()

    def _provenance_tags(self, metadata: Optional[Dict[str, Any]]) -> List[str]:
        """Convert select metadata fields into Memexia tag strings."""
        if not metadata:
            return []
        tags: List[str] = []
        for key in ("write_origin", "execution_context", "platform", "tool_name"):
            val = metadata.get(key)
            if isinstance(val, str) and val:
                tags.append(f"{key.replace('_', '-')}:{val}")
        return tags

    def _provenance_context(self, metadata: Optional[Dict[str, Any]]) -> str:
        """Format remaining metadata as a human-readable context string."""
        if not metadata:
            return ""
        parts = []
        for key in ("session_id", "parent_session_id"):
            val = metadata.get(key)
            if isinstance(val, str) and val:
                parts.append(f"{key}={val}")
        return "; ".join(parts) if parts else ""

    # -- internals --------------------------------------------------------

    def _regenerate_memory_files(self) -> None:
        """Call /render and write MEMORY.md/USER.md to the profile's memories dir."""
        if not self._client or not self._hermes_home:
            return
        result = self._client.post("/api/v1/agent-memory/render", {"dry_run": False})
        if not result or not result.get("success"):
            logger.warning("memexia-agent-memory: /render returned no data — skipping regen this session")
            return
        data = result.get("data", {}) or {}
        memory_md = data.get("memory_md", "") or ""
        user_md = data.get("user_md", "") or ""

        memories_dir = Path(self._hermes_home) / "memories"
        memories_dir.mkdir(parents=True, exist_ok=True)
        memory_path = memories_dir / "MEMORY.md"
        user_path = memories_dir / "USER.md"

        # Atomic-write via tmp + rename so a crash mid-write never leaves a partial file.
        for path, content in [(memory_path, memory_md), (user_path, user_md)]:
            tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}.{int(time.time())}")
            try:
                tmp.write_text(content, encoding="utf-8")
                tmp.replace(path)
            except Exception as e:
                logger.error("memexia-agent-memory: failed to regenerate %s: %s", path, e)

        logger.info(
            "memexia-agent-memory: regenerated MEMORY.md (%d chars, %d entries) and USER.md (%d chars, %d entries) for %s",
            data.get("memory_md_chars", 0),
            (data.get("rendered_count") or {}).get("memory", 0),
            data.get("user_md_chars", 0),
            (data.get("rendered_count") or {}).get("user", 0),
            self._agent_id,
        )

    def _infer_agent_id_from_hermes_home(self, hermes_home: str) -> str:
        """Fallback when agent_identity not in kwargs: derive from HERMES_HOME path.

        Examples:
          /root/.hermes               → 'hermes-main'
          /root/.hermes/profiles/jarvis → 'jarvis'
        """
        if not hermes_home:
            return "default"
        p = Path(hermes_home)
        if p.parent.name == "profiles":
            return p.name
        if p.name == ".hermes":
            return "hermes-main"
        return p.name or "default"

    def _enqueue_retry(self, item: Dict[str, Any]) -> None:
        """Queue a failed write for later retry. Bounded — drops oldest if full."""
        with self._retry_lock:
            if len(self._retry_queue) >= self._max_retry_queue:
                dropped = self._retry_queue.pop(0)
                logger.warning(
                    "memexia-agent-memory: retry queue full, dropping oldest item (action=%s)",
                    dropped.get("action"),
                )
            self._retry_queue.append(item)

    def _flush_retry_queue(self) -> None:
        if not self._client:
            return
        with self._retry_lock:
            queue = list(self._retry_queue)
            self._retry_queue.clear()
        for item in queue:
            try:
                self.on_memory_write(item["action"], item["target"], item["content"])
            except Exception as e:
                logger.debug("memexia-agent-memory: retry flush failed: %s", e)
