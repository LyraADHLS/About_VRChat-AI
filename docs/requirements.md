# Confirmed Project Requirements

Updated: 2026-11-17

This document records the product and engineering requirements confirmed during
project discussions. It takes precedence over impressive-looking but fragile
demo behavior.

## Core product

- The product is an embodied AI player living in VRChat, not a QQ chatbot or a
  generic desktop assistant.
- The AI owns decisions about speaking, silence, looking, remembering, and
  choosing actions inside a capability boundary.
- Runtime code may provide capabilities and safety limits, but must not use
  player keywords or environmental events to force social actions.
- One core runtime should eventually support different AI characters. Each AI
  needs its own persona, settings, memory state, and Avatar adapter.
- A later packaged EXE/installer is required; it must not force all models and
  services to be local for every user.

## Experience quality bar: make the machinery invisible

"Good enough" means the user should not notice the internal machinery during
ordinary interaction. It does not mean accepting wrong identity, fabricated
memory, or obviously mechanical action.

The target experience is:

```text
User speaks
→ AI already has the relevant current context
→ no visible manual memory lookup
→ no obvious retrieval delay
→ no wrong-person memory
→ a natural small action or response
→ a smooth return to presence
```

Concrete acceptance criteria:

- active and protected facts are present without asking;
- a normal memory question retrieves at least one relevant episode or summary;
- an ambiguous memory is reported as uncertain instead of being invented;
- no same-name or different-person event is silently merged;
- repeated questions do not produce contradictory versions;
- old memories do not overwhelm the current topic;
- action channels do not fight or reset each other;
- the avatar returns to a believable idle state;
- screenshot/vision failure does not produce a false claim of sight;
- movement is not presented as navigation when no spatial state exists;
- runtime failures are visible in logs but do not turn every turn into a
  technical explanation.

The common path should feel continuous. Advanced behavior is allowed to be
approximate, but it must fail closed and fail quietly.

## Perception and spatial awareness

- Hearing uses process-level VRChat audio, not whole-device mixing.
- Vision can use on-demand screenshots/pixels, but a screenshot is not a
  reliable 3D sensor.
- A screenshot may provide visible people, relative screen position, clothing,
  actions, UI text, and scene semantics.
- A screenshot alone must not be treated as a source of exact world
  coordinates, depth, collision, or camera-independent player position.
- Multi-person support requires temporal person tracks, confidence, audio
  direction/diarization, player/world events, and explicit identity ambiguity.
- The AI must be able to say that it does not know who spoke rather than force
  an identity match.
- Autonomous walking/navigation remains disabled until there is trustworthy
  spatial state and collision handling.
- Visual long-term storage is deferred. Do not implement an image memory store
  in the current milestone.

## Action system

- Actions are split into macro, meso, and micro layers:

```text
Macro: VRChat /input movement, running, turning
Meso: head, gaze, torso, posture, emotion, gesture
Micro: optional Avatar-authored hand/arm gestures only
```

- The AI decides semantic intent such as look right, lean in, wave, or approach.
- A local motion controller handles timing, smoothing, priorities, cancellation,
  return-to-idle, and safety.
- VRChat OSC does not directly control bone transforms. Avatar Animator and IK
  convert mapped parameters into skeletal motion.
- Every AI/Avatar must have an editable Avatar profile containing:
  - Unity bone/transform names for future tooling and retargeting;
  - exact Animator/OSC parameter names;
  - parameter types and preset values;
  - supported body capabilities;
  - optional default poses.
- Switching Avatar must normally require changing only the profile, not runtime
  code.
- Missing parameters or capabilities must fail visibly or be omitted safely; do
  not claim a body part moved when the Avatar cannot express it.
- Synced variables should stay few and semantic. Do not create one synchronized
  parameter per bone or per finger.
- The stable product route uses official movement/look inputs and action assets
  already provided by the Avatar. Independent fingers, IK target streams,
  procedurally generated full-body motion, and piano performance are not part
  of the stable action scope.

## Memory system

- Raw experiences must be stored separately from current beliefs.
- Current cognition may be changed by the AI; protected facts may not.
- Every raw turn needs a stable `episode_id`, timestamp, source, and active
  state. Historical versions must remain auditable.
- Memory must persist across process restarts.
- The remembered past must actually influence ordinary conversation. Storing
  SQLite rows that only appear after an explicit lookup is insufficient.
- Recent context, current cognition, relevant episodes, summaries, unresolved
  topics, and self-understanding are separate layers.
- Do not dump the entire SQL database into every prompt or repeatedly resend it.
- Explicit `lookup=memory` remains available for deeper search, but must not be
  the only way old memory reaches the model.
- Startup should load a compact memory resume pack built from existing records.
- Each turn should receive a small block of active/protected facts.
- Startup facts and unresolved threads must be available without lookup.
- The AI chooses episode-summary keywords through `lookup=memory`; a lookup should
  return the matched summary and a small excerpt from its original episodes.
- Retrieval must eventually combine lexical, entity, time, recency, importance,
  unresolved-state, and semantic relevance signals.
- The AI must distinguish "I remember the description" from "I still have the
  original image/pixels."
- Time awareness is a turn-start snapshot: current local time plus elapsed time
  since the previous turn. It is not continuous clock perception.

## Explicitly rejected or deferred

- Do not restore the custom AI Cable driver.
- Do not replace the runtime with a screenshot-driven keyboard bot.
- Do not make a specific public Avatar mandatory for basic operation.
- Do not use single-frame screenshot position as a 3D coordinate.
- Do not treat clone/permission-limited Avatars as editable source assets.
- Do not add a global all-memory prompt dump.
- Do not add image memory, independent finger control, IK target streams,
  runtime motion generation, or piano interaction to the stable route.
- Do not build an event-triggered social action system that overrides the AI's
  choices.
