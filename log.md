# Experiment log — mnist-autoresearch

Append-only research trail. **One line per `uv run train.py`**, kept or reverted.
This is the agent's memory across iterations — read it before each experiment so you
don't repeat what already failed. Newest at the bottom.

Format: `| datetime | hypothesis / change | val_err | kept? | note |`

| datetime | hypothesis / change | val_err | kept? | note |
|----------|---------------------|---------|-------|------|
| 2026-06-25 | **baseline** — 2-conv CNN, Adam lr=1e-3, bs=128, no aug | 0.0780 | — | verified on GB10, 5428 steps/30s. The number to beat. |

| 2026-06-25T19:32:43+00:00 | increased CNN width (16→32,32→64) | 0.0692 | ✅ | kept |