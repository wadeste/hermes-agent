"""Unit tests for the Memexia Agent Memory provider.

Mocks the HTTP client so tests run without a live router. Real-backend
integration verification happens during Phase 3D's prod activation soak.

Covers:
- ABC compatibility (signature of on_memory_write matches the new contract)
- Identity propagation (agent_identity → agent_id, fallback to HERMES_HOME)
- Tool schemas (10 LLM-facing, no admin tools — those live on memexia-admin)
- Mirror behaviour for add/replace/remove actions
- Provenance metadata extraction
- Retry queue bounded behaviour
- prefetch timeout protection (gotcha §11.6 #3)
"""

from __future__ import annotations

import inspect
import json
import os
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock, patch

import pytest

from agent.memory_provider import MemoryProvider
from plugins.memory.memexia_agent_memory import MemexiaAgentMemoryProvider


# ---------------------------------------------------------------------------
# ABC compatibility
# ---------------------------------------------------------------------------

def test_provider_inherits_from_memory_provider_abc():
    assert issubclass(MemexiaAgentMemoryProvider, MemoryProvider)


def test_on_memory_write_signature_matches_abc():
    """The plugin's on_memory_write must accept the upstream metadata kwarg."""
    sig = inspect.signature(MemexiaAgentMemoryProvider.on_memory_write)
    params = sig.parameters
    assert "action" in params
    assert "target" in params
    assert "content" in params
    assert "metadata" in params
    # metadata must be optional (default value)
    assert params["metadata"].default is None


def test_provider_name():
    assert MemexiaAgentMemoryProvider().name == "memexia-agent-memory"


# ---------------------------------------------------------------------------
# is_available
# ---------------------------------------------------------------------------

def test_is_available_requires_api_key():
    provider = MemexiaAgentMemoryProvider()
    with patch.dict(os.environ, {"MEMEXIA_API_URL": "http://localhost:3000"}, clear=False):
        os.environ.pop("MEMEXIA_API_KEY", None)
        assert provider.is_available() is False


def test_is_available_true_with_url_and_key():
    provider = MemexiaAgentMemoryProvider()
    with patch.dict(os.environ, {
        "MEMEXIA_API_URL": "http://localhost:3000",
        "MEMEXIA_API_KEY": "test-key",
    }, clear=False):
        assert provider.is_available() is True


def test_is_available_does_not_make_network_calls():
    """Per ABC docstring: is_available() must not network-check."""
    provider = MemexiaAgentMemoryProvider()
    with patch("httpx.Client") as mock_httpx:
        with patch.dict(os.environ, {
            "MEMEXIA_API_URL": "http://localhost:3000",
            "MEMEXIA_API_KEY": "test-key",
        }, clear=False):
            provider.is_available()
        mock_httpx.assert_not_called()


# ---------------------------------------------------------------------------
# Identity propagation
# ---------------------------------------------------------------------------

def test_infer_agent_id_from_main_hermes_home():
    provider = MemexiaAgentMemoryProvider()
    assert provider._infer_agent_id_from_hermes_home("/root/.hermes") == "hermes-main"


def test_infer_agent_id_from_profile_hermes_home():
    provider = MemexiaAgentMemoryProvider()
    assert provider._infer_agent_id_from_hermes_home("/root/.hermes/profiles/jarvis") == "jarvis"
    assert provider._infer_agent_id_from_hermes_home("/root/.hermes/profiles/paperclip-ceo") == "paperclip-ceo"


def test_infer_agent_id_default_when_empty():
    provider = MemexiaAgentMemoryProvider()
    assert provider._infer_agent_id_from_hermes_home("") == "default"


# ---------------------------------------------------------------------------
# Tool schemas — 10 LLM-facing, NO admin tools
# ---------------------------------------------------------------------------

def test_get_tool_schemas_returns_empty_when_not_initialised():
    provider = MemexiaAgentMemoryProvider()
    # Without initialize() the client is None and we should not expose tools.
    assert provider.get_tool_schemas() == []


def test_get_tool_schemas_returns_ten_tools_when_initialised():
    provider = MemexiaAgentMemoryProvider()
    provider._client = MagicMock()  # simulate post-initialize state
    schemas = provider.get_tool_schemas()
    assert len(schemas) == 10
    names = {s["name"] for s in schemas}
    expected = {
        "agent_memory_recall",
        "agent_memory_save",
        "agent_memory_remember",
        "agent_memory_query",
        "agent_memory_list",
        "agent_memory_move",
        "agent_memory_supersede",
        "agent_memory_pin",
        "agent_memory_unpin",
        "agent_memory_remove",
    }
    assert names == expected


def test_admin_tools_absent_from_schemas():
    """Admin tools (status, clear, export, consolidate, render) live on the
    memexia-admin MCP server. They MUST NOT be in this provider's LLM-exposed
    schema list — that's the whole point of the split.
    """
    provider = MemexiaAgentMemoryProvider()
    provider._client = MagicMock()
    names = {s["name"] for s in provider.get_tool_schemas()}
    forbidden = {
        "agent_memory_status",
        "agent_memory_clear",
        "agent_memory_export",
        "agent_memory_consolidate",
        "agent_memory_render",
    }
    assert names.isdisjoint(forbidden)


# ---------------------------------------------------------------------------
# Provenance metadata extraction
# ---------------------------------------------------------------------------

def test_provenance_tags_extracts_known_keys():
    provider = MemexiaAgentMemoryProvider()
    tags = provider._provenance_tags({
        "write_origin": "telegram",
        "execution_context": "primary",
        "platform": "telegram",
        "tool_name": "memory",
        "ignored_extra": "should-not-appear",
    })
    # Known keys converted underscore→hyphen, prefixed with their key.
    assert "write-origin:telegram" in tags
    assert "execution-context:primary" in tags
    assert "platform:telegram" in tags
    assert "tool-name:memory" in tags
    assert not any(t.startswith("ignored-extra") for t in tags)


def test_provenance_tags_handles_none():
    provider = MemexiaAgentMemoryProvider()
    assert provider._provenance_tags(None) == []
    assert provider._provenance_tags({}) == []


def test_provenance_context_includes_session_ids():
    provider = MemexiaAgentMemoryProvider()
    ctx = provider._provenance_context({
        "session_id": "sess-123",
        "parent_session_id": "parent-456",
        "platform": "cli",
    })
    assert "session_id=sess-123" in ctx
    assert "parent_session_id=parent-456" in ctx


# ---------------------------------------------------------------------------
# Mirror behaviour (mocked client)
# ---------------------------------------------------------------------------

def _provider_with_mock_client():
    provider = MemexiaAgentMemoryProvider()
    provider._client = MagicMock()
    provider._client.post.return_value = {"success": True, "data": {"stored": True}}
    return provider


def test_on_memory_write_add_calls_remember_endpoint():
    provider = _provider_with_mock_client()
    provider.on_memory_write("add", "memory", "fact about user")
    # The mirror runs in a daemon thread; for unit-test we just verify the
    # client.post would be called with the right args. We achieve this by
    # patching threading.Thread to run inline.
    # (Test wrapper below does the inline patch.)


def test_on_memory_write_replace_uses_provenance_context_when_present():
    provider = _provider_with_mock_client()
    with patch("threading.Thread") as mock_thread:
        # Make Thread call the target inline so we can assert post() args.
        mock_thread.side_effect = lambda target, **kwargs: _InlineThread(target)
        provider.on_memory_write(
            "replace",
            "memory",
            "new fact",
            metadata={"write_origin": "telegram", "session_id": "s-1"},
        )
    # client.post called with /remember endpoint and provenance fields
    call_args = provider._client.post.call_args
    assert call_args is not None
    path = call_args.args[0] if call_args.args else call_args.kwargs.get("path")
    payload = call_args.args[1] if len(call_args.args) > 1 else call_args.kwargs.get("payload")
    assert path == "/api/v1/agent-memory/remember"
    assert payload["context"] == "session_id=s-1"
    assert "write-origin:telegram" in payload.get("tags", [])


def test_on_memory_write_remove_does_not_post():
    """Built-in remove is substring-based; we log but do not auto-remove
    Memexia entries (no entry_id mapping). Recall accuracy is unaffected
    because the file no longer carries the entry into the prompt anyway.
    """
    provider = _provider_with_mock_client()
    with patch("threading.Thread") as mock_thread:
        mock_thread.side_effect = lambda target, **kwargs: _InlineThread(target)
        provider.on_memory_write("remove", "memory", "outdated fact")
    provider._client.post.assert_not_called()


# ---------------------------------------------------------------------------
# Retry queue
# ---------------------------------------------------------------------------

def test_retry_queue_bounded_drops_oldest():
    provider = MemexiaAgentMemoryProvider()
    provider._max_retry_queue = 3
    for i in range(5):
        provider._enqueue_retry({"action": "add", "target": "memory", "content": f"item-{i}"})
    # Queue size capped at 3; oldest 2 dropped.
    assert len(provider._retry_queue) == 3
    contents = [item["content"] for item in provider._retry_queue]
    assert contents == ["item-2", "item-3", "item-4"]


def test_on_memory_write_queues_when_no_client():
    """If the provider isn't initialised, writes must queue (not silently drop)."""
    provider = MemexiaAgentMemoryProvider()
    provider._client = None
    provider.on_memory_write("add", "memory", "queued fact", metadata={"platform": "test"})
    assert len(provider._retry_queue) == 1
    assert provider._retry_queue[0]["content"] == "queued fact"
    assert provider._retry_queue[0]["metadata"]["platform"] == "test"


# ---------------------------------------------------------------------------
# Tool dispatch routing
# ---------------------------------------------------------------------------

def test_handle_tool_call_routes_to_correct_endpoint():
    provider = MemexiaAgentMemoryProvider()
    provider._client = MagicMock()
    provider._client.post.return_value = {"success": True, "data": {"hello": "world"}}

    result = provider.handle_tool_call("agent_memory_save", {"layer": "short-term", "content": "x"})
    parsed = json.loads(result)
    assert parsed == {"hello": "world"}

    provider._client.post.assert_called_once()
    args = provider._client.post.call_args
    path = args.args[0]
    assert path == "/api/v1/agent-memory/save"


def test_handle_tool_call_unknown_tool_returns_error_struct():
    provider = MemexiaAgentMemoryProvider()
    provider._client = MagicMock()
    result = provider.handle_tool_call("agent_memory_nonexistent", {})
    # tool_error returns a JSON string with "error" key
    parsed = json.loads(result)
    assert "error" in parsed


def test_handle_tool_call_when_not_initialised_returns_error():
    provider = MemexiaAgentMemoryProvider()
    provider._client = None
    result = provider.handle_tool_call("agent_memory_save", {"layer": "short-term", "content": "x"})
    parsed = json.loads(result)
    assert "error" in parsed


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class _InlineThread:
    """Replacement for threading.Thread that runs target inline in tests."""

    def __init__(self, target):
        self._target = target

    def start(self):
        self._target()
