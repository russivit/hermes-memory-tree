# SOUL.md Integration Pattern — Auto-Context Enrichment

## Purpose

Wire Memory Tree's automatic context enrichment and conversation saving into
Hermes' response loop without modifying the core agent. Uses SOUL.md
(agent persona file, loaded fresh every message) to instruct the agent.

## Location

- Default profile: `~/AppData/Local/hermes/profiles/default/SOUL.md`
- Global fallback: `~/AppData/Local/hermes/SOUL.md`
- Per-profile: `~/AppData/Local/hermes/profiles/<name>/SOUL.md`

## CRITICAL Rule

**NEVER replace the entire SOUL.md file.** The file contains personality
instructions that define the agent's core behavior. Replacing the entire file
removes these definitions. Always append, never overwrite.

## The Pattern

SOUL.md should contain three sections:

### 1. BEFORE EVERY RESPONSE — Search context

```python
from scripts.hermes_integration import enrich_context
ctx = enrich_context("<query>")
```

### 2. AFTER EVERY RESPONSE — Save conversation

```python
from scripts.hermes_integration import save_message_pair
save_message_pair("<user_msg>", "<assistant_msg>")
```

### 3. Memory triggers — On-demand search

When user says "помнишь", "вспомни", "найди", "search memory":
```python
from scripts.hermes_integration import search
print(search("<query>"))
```

## Limitations

- **Not enforced by code** — SOUL.md is human-readable instructions, not
  executable hooks. The agent follows them voluntarily.
- **1-3 second delay per response** — the embedding API call adds latency.
- **No session_end hook** — Hermes core doesn't expose one. The auto-save
  buffer (`pending_msgs.json`) compensates by saving mid-conversation.

## Verification

After updating SOUL.md, start a new Hermes session and check:

1. Agent mentions Memory Tree context when answering questions about past topics
2. `~/.hermes/memory_tree/pending_msgs.json` grows as conversation progresses
3. After 10+ exchanges, `search("topic")` finds content from the current session
