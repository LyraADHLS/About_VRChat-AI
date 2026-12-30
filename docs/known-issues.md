# Known Issues

Updated: 2026-11-23

## KI-001: long-term memory rarely affects current dialogue

Status: reworked on 2026-11-17 into startup facts plus explicit keyword
summary lookup; requires real conversation validation.

Observed behavior:

- conversations feel as if the AI only remembers the recent 100-turn window;
- old SQLite memories are usually absent unless the AI explicitly requests a
  lookup;
- keyword lookup often returns unrelated or insufficient context;
- facts, summaries, and episodes do not automatically participate in most
  turns.

Causes:

- `recent_turns = 100` is the only memory block injected on every turn;
- long-term retrieval requires an explicit `lookup=memory` request;
- current facts are not always included in the normal turn context;
- retrieval is lexical, and summaries may not surface without the right
  keywords;
- the starting context is not rebuilt into a compact "welcome back" memory
  pack.

Impact:

- The AI appears to forget the relationship and earlier experiences;
- episode IDs exist but are not useful unless the related episode is recalled;
- the user cannot rely on the advertised long-term memory during ordinary
  conversation.

Planned correction:

1. inject a small compact block of active and protected facts every turn;
2. build a cached startup memory pack from self, facts, unresolved topics,
   summaries, and important episodes;
3. perform automatic relevant recall each turn instead of relying only on
   explicit lookup;
4. rank by recency, importance, unresolved state, and semantic relevance;
5. keep explicit lookup as a deeper search, not the primary path.

Implemented in the current tree:

- startup facts and open-thread injection;
- explicit `lookup=memory` keyword search over episode summaries;
- matching summary plus a small excerpt from the original turn range;
- open-thread persistence and extraction during reflection;
- configurable startup and summary-recall budgets.

The remaining validation is behavioral: verify that ordinary, differently
worded questions actually retrieve the intended long-term memories without
hallucination or irrelevant context.

## KI-002: screenshots do not provide world-space coordinates

Observed behavior:

- The AI only gains visual context when it requests a screenshot;
- a screenshot shows visible pixels, relative screen positions, and semantic
  content, but not 3D world coordinates;
- camera orientation, distance, depth, occlusion, and player world transforms
  are not reliably available;
- movement and "walk toward" actions therefore execute without verified
  spatial targets.

Impact:

- The AI cannot reliably know where a visible player or object is in 3D space;
- exact gaze targeting, approach, collision-aware walking, and piano key
  interaction are not possible from a screenshot alone;
- current movement remains a bounded input pulse and is disabled by default;
- action execution is blind whenever it depends on space rather than a known
  semantic target.

Planned correction:

- preserve camera/window metadata and capture time with each observation;
- maintain a short-lived visual track with relative bearing and confidence;
- combine visual tracks with audio direction, player state, and world events;
- add explicit spatial anchors or world-side APIs for precise targets;
- keep movement disabled until collision/navigation state or a target contract
  exists;
- never infer a precise world coordinate from a single screenshot alone.

## KI-003: reply repeated the previous sentence verbatim

Status: fixed on 2026-11-23 in `aiplayer/runtime.py`; regression test added in
`tests/test_runtime_tts.py`.

Observed behavior:

- The AI answered a new message with the exact sentence it had said one or two
  turns earlier, sometimes three turns in a row;
- the duplicate was stored in memory, so later turns read it back and kept
  repeating it;
- the `[tts] 模型缺少 speech/display 区段` diagnostic appeared in the same turns.

Cause:

- with `language.display = zh` and `language.speech = ja`, the normal path is one
  model call that emits `<<speech>>` and `<<display>>` sections;
- DeepSeek almost never followed that contract, so nearly every turn ran the
  fallback `_repair_reply_sections` call (151 of the last 200 turns);
- the old fallback appended the whole conversation, then
  `assistant: <fresh body>` and `user: 只修复上一条回复的协议格式...`, and accepted
  whatever came back as the new reply;
- in a long context the model read “上一条回复” as its previous turn and returned
  that older sentence reformatted, so `body = repaired` replaced the fresh answer
  with the stale one. Reproduced with the real API: the main call answered the
  `[tts]` question correctly and the repair call returned the previous reply.

Correction:

- the speech rewrite is now a separate, isolated request that carries only the
  current sentence plus the format request, never the dialogue history;
- the display text is always this turn's body; a rewrite is used only for the
  speech track and is dropped when its `<<display>>` copy does not match the
  body (whitespace and punctuation ignored);
- when the rewrite is dropped, the turn only shows text and stays silent, as
  before.

Remaining work: the sectioned comment format still is not followed natively, so
the model makes two calls per turn (action intent plus speech rewrite). Teaching
the reply format reliably would remove one round trip and roughly 1-2 s of
latency per turn.
