# Memory Architecture

Updated 2026-12-31

## Goal

Memory must affect ordinary conversation automatically. The AI should not need
to know that a database exists or explicitly issue `lookup=memory` before
remembering an established fact.

The model is stateless. The runtime therefore assembles a bounded memory
context for every request.

## Where to make a change

- [Conversation memory](../aiplayer/memory/recall.py) selects recent exchanges, facts and summaries for the current context. Existing imports of `Memory` from `aiplayer.brain` or `aiplayer.brain.prompt` still work.
- [The memory editor](../aiplayer/memory/edit.py) checks the source, resolves the target and reports the result of a local edit. Only local console text outside a room can authorize these changes. Joining a room while the model is responding also blocks the write.
- [Reflection](../aiplayer/brain/reflection.py) checks proposed facts against the original words, updates open threads and saves a summary. [The runtime](../aiplayer/runtime.py) schedules this work during quiet periods.
- [Search](../aiplayer/memory/search.py) matches references and scores text for both the archive and [photo captions](../aiplayer/memory/photos.py). [Image matching](../aiplayer/perception/images.py) works on frames that have already been captured.
- [The memory store](../aiplayer/memory/store.py) handles database records. To check recall or summary behavior without starting VRChat, run `python -m pytest -q tests/test_memory.py`.

## Stored records

```text
turns          immutable raw conversation and ambient episodes
facts          current cognition, including locked/protected records
fact_versions  append-only audit history for cognition changes
summaries      consolidated ranges of experiences
self_versions  evolving first-person self understanding
open_threads   unresolved topics, promises, or continuing situations
photos         explicitly saved images, descriptions and optional Avatar IDs
```

Every raw turn has an immutable `episode_id`, timestamp, source timestamp, and
active state. User-authorized forgetting hides an episode without deleting its
identity or historical audit trail.

## Startup context

Local conversations use a compact startup pack with

- pinned, protected and other core facts from active records
- open threads

The current name comes from `[identity].name` for dialogue, summarization and
self-reflection. Local chat can also use the current self narrative and user-owned settings.
Confidence measures belief. A confidence of `1` alone neither pins a fact nor makes it public.

In game mode, the runtime clears the live transcript on startup and room changes.
Only active facts with a `room_note` can contribute text to cross-room recall. The
prompt includes available pinned and profile notes plus the two most recent other
notes, within its budget. Topic matching and explicit searches use only the text
of these notes. The source facts, old transcripts, open threads, private settings
and self narrative stay out of room recall. See the separate
[photo memory rules](visual-perception.md#照片记忆) for image access.

## Per-turn context

The main inputs to local dialogue are

```text
configured name, persona, self narrative and public settings
startup memory pack and action contract
current scene
optional explicit lookup result
recent turn window
current runtime state, including directly related facts when available
current user/environment input
```

Each dialogue turn reads one snapshot of active facts. The runtime selects
core facts first, then checks the remaining records for direct mentions in
the player's words. It ignores speaker labels and motion feedback. Up to
three complete facts fit in a shared budget of 1,200 characters or
`recall_chars`, whichever is smaller. This material stays out of the stable
prefix and is ready before the first generation. Selection does not count
as a tool call or as evidence for a memory edit.

When the AI wants to recall a specific past experience, it chooses keywords and
uses:

```text
lookup=memory query=关键词
```

The preferred transport is the native `search_memory` function call. The text
control line remains only as a compatibility fallback for providers that do not
support tools.

If the streamed prose says the AI is searching or has searched, but no native tool
call was emitted, the runtime treats that response as inconsistent, performs a
generic lookup using the current user text, and asks the AI to generate again from
the actual result. This guard prevents a narrative claim from replacing a real
database query.

In local chat, that lookup can return additional facts, summaries, matching older
turns and short excerpts from the corresponding original episodes.

Current facts are rendered with their `fact_id`. The AI can use `memory_id` for
precise corrections, downgrades, and soft forgetting when a key is ambiguous.
If a memory operation fails, the runtime interrupts the current generation and
reinjects the failure result before allowing the AI to answer again.

## Retrieval

The first production-safe retrieval layer is local and deterministic:

- lexical/bigram matching over episodes, facts, summaries, and threads;
- active and protected facts prioritized;
- startup facts and open threads injected without keyword retrieval;
- summary hits followed by a small excerpt from their original turn range;
- recent turns excluded from duplicate lookup;
- character budgets for startup facts and summary lookup.

Semantic embeddings can be added later after validating retrieval quality and
memory cost. They must not be introduced merely to compensate for missing
current facts or broken context assembly.

## Reflection and open threads

After enough experiences accumulate and the process becomes quiet, pending
turns are summarized in chunks. A new game session or room also schedules a
short unfinished visit through its last player input. This work waits for a quiet
interval and yields to conversation. Set `reflection_soft_turns` to `0` to keep
archiving without automatic reflection. Demo runs skip the long-term store.

The configured model service receives local and room batches in separate
summary requests. Reflection rejects a mixed batch before sending any text.
The model may propose a short `room_note` for an evidenced game fact.
The runtime stores the summary last because its end ID marks progress. An
interrupted write leaves the batch eligible for retry. The general format is

```json
{
  "summary": "...",
  "facts": [],
  "open_threads": [
    {"key": "...", "topic": "...", "summary": "..."}
  ],
  "resolved_threads": []
}
```

Open threads are persisted and injected into later local turns. Closed threads remain
stored for audit.

## Budgets

Budgets are configured in `[memory]`:

```text
startup_pack_chars
core_facts_chars
recall_chars
```

The budgets bound prompt growth. When content exceeds the budget, the runtime
prefers active/protected cognition.

## Current boundaries

- retrieval is lexical rather than embedding-based;
- photo memory depends on explicit saves and usable captions;
- summaries remain ranges of turns rather than one record per episode;
- exact speaker identity is not yet reliable for all VRChat audio;
- real-conversation quality metrics still need to be collected.
