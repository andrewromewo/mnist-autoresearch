# Experiment log — mnist-autoresearch

Append-only research trail. **One line per `uv run train.py`**, kept or reverted.
This is the agent's memory across iterations — read it before each experiment so you
don't repeat what already failed. Newest at the bottom.

Format: `| datetime | hypothesis / change | val_err | kept? | note |`

| datetime | hypothesis / change | val_err | kept? | note |
|----------|---------------------|---------|-------|------|
| 2026-06-25 | **baseline** — 2-conv CNN, Adam lr=1e-3, bs=128, no aug | 0.0780 | — | verified on GB10, 5428 steps/30s. The number to beat. |

| 2026-06-25T19:32:43+00:00 | increased CNN width (16→32,32→64) | 0.0692 | ✅ | kept |
| 2026-06-25T19:33:40+00:00 | added BatchNorm after convs | 0.0448 | ✅ | kept |
| 2026-06-25T19:34:41+00:00 | added Dropout (p=0.2) after first pool | 0.0466 | ❌ | reverted |
| 2026-06-25T19:35:25+00:00 | switch to AdamW w/ weight_decay=1e-4 | 0.0450 | ❌ | reverted |
| 2026-06-25T19:36:09+00:00 | increased Adam lr to 3e-3 | 0.0456 | ❌ | reverted |
| 2026-06-25T19:37:07+00:00 | added random rotation ±10deg augmentation | 0.0444 | ✅ | kept |
| 2026-06-25T19:37:52+00:00 | increased rotation range to ±15deg | 0.0442 | ✅ | kept |
| 2026-06-25T19:38:38+00:00 | added translation (0.1) to RandomAffine | 0.0448 | ❌ | reverted |
| 2026-06-25T19:39:23+00:00 | increased batch size to 256 | 0.0456 | ❌ | reverted |
| 2026-06-25T19:40:29+00:00 | added third conv layer (128 ch) | 0.0282 | ✅ | kept |
| 2026-06-25T19:41:33+00:00 | widened channels 64-128-256 | 0.0276 | ✅ | kept |
| 2026-06-25T19:42:21+00:00 | label smoothing 0.1 | 0.0272 | ✅ | kept |
**Summary**
Best val_err=0.0272 achieved with: widened channels (64-128-256), random rotation ±15°, label smoothing 0.1. Further changes (translation, larger batch, scheduler) did not improve.

**FINAL (sealed test set, human-run `uv run score.py`, once):** test_err=0.0251 / test_acc=0.9749.
Test error came in *below* val_err (0.0272) — generalizes cleanly, no overfit to val. Real gains
were architectural (width + BatchNorm + 3rd conv + label smoothing); the rotation-aug "wins" were
a no-op on noise (see autoresearch_harness_guide.md §5a) but didn't hurt the outcome.
