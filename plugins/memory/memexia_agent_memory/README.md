# Memexia Agent Memory — Hermes Provider

Routes Hermes agent memory through the Memexia Router's `/api/v1/agent-memory/*`
endpoints. Each Hermes profile becomes a distinct `agent_id` with its own
private STM zone (`10-Agent-Memory/<agent>/`) and dedicated Hindsight LTM bank
(`agent-<id>`).

## What this provider does

- **Mirrors** every built-in `memory()` tool call to Memexia STM via
  `on_memory_write` hook. Built-in `MEMORY.md`/`USER.md` continues to function
  as the in-system-prompt cache (per Hermes contract — built-in is always-on).
- **Regenerates** `MEMORY.md`/`USER.md` from current Memexia state at session
  start via `initialize()` → `POST /api/v1/agent-memory/render`. This is the
  "derived view" pattern: Memexia is the source of truth, the file is what
  ends up in the system prompt.
- **Exposes** 10 high-value tools to the LLM (recall, save, remember, query,
  list, move, supersede, pin, unpin, remove). Admin operations (status, clear,
  export, consolidate, render) live on a separate `memexia-admin` MCP server
  so they don't clutter the agent's tool surface.
- **Prefetches** relevant agent memory before each LLM turn, formatted as a
  context block. Hard 500ms timeout — never blocks the turn.

## Configuration

Set via `hermes memory setup` or directly in profile env file:

```bash
MEMEXIA_API_URL=http://localhost:3000        # default
MEMEXIA_API_KEY=<your-api-key>               # required for prod
```

Then activate:

```bash
hermes memory setup
# Choose: memexia-agent-memory
```

## Identity

This provider uses Hermes's `agent_identity` (= profile name) as the Memexia
`agent_id`. So profiles `hermes-main`, `jarvis`, `memexia`, `paperclip-ceo`
each get their own private memory subdirectory and Hindsight bank — no
cross-contamination between agents.

Profile rename → manual operator step to rename the agent memory directory and
Hindsight bank. Not auto-handled.

## Discrimination rule (for the LLM)

This provider routes the agent's OWN observations. User-asserted content
(e.g. "user prefers dark mode") still goes to general Memexia (`memexia_capture`,
`memexia_teach`). The skill at `memexia/memexia-agent-memory/SKILL.md` teaches
the discrimination rule.

## Failure modes

- **Memexia router unreachable at session start** → `initialize()` skips
  regeneration; built-in `MEMORY.md` from previous session stays. Logged loud.
- **Memexia router down at write time** → `on_memory_write` queues for retry
  (bounded buffer); built-in `MEMORY.md` write still succeeds.
- **Embedding API rate-limited** → entries saved without vectors; recall falls
  back to lexical for those. Backfill cron retries later.

See `plans/2026-04-25-agent-memory-implementation-spec.md` §11.6 for the full
gotcha catalogue and mitigations.
