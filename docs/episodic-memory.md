# Episodic memory IDs

Each raw turn now has an immutable `episode_id`, separate from its numeric
`turn.id`. The timestamp remains in `created_at`.

```text
episode_id = ep_<uuid>
turn.id    = SQLite sequence
created_at = event time
```

This prevents two occurrences of the same topic from being confused when they
need to be referenced or forgotten separately.

## What forget means

`forget_episode(episode_id)` hides one raw episode from normal recent-context
and lexical recall. It does not delete the row, and `restore_episode()` can make
it visible again.

It does not automatically change:

- current beliefs in `facts`;
- historical `fact_versions`;
- summaries that were already generated from a range of turns.

That separation is intentional. An experience and the AI's current interpretation
of it are different records. Later work can add explicit provenance links and
summary handling without rewriting this episode identity.

## Admin commands

```powershell
python tools/memory_admin.py episodes --limit 20
python tools/memory_admin.py episodes --all --limit 50
python tools/memory_admin.py forget-episode ep_xxxxxxxx
python tools/memory_admin.py restore-episode ep_xxxxxxxx
```

`search` now prints the episode ID, and memory snapshots include it when raw
context is exported.

## Migration

Opening an older database automatically adds the missing columns and backfills
legacy turns as:

```text
turn-<numeric id>
```

No existing raw conversation is deleted.
