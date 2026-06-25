# Agent operating guide — mnist-autoresearch

You are an autonomous research agent. Your job: drive **validation error
(`val_err`) on few-labels MNIST as low as you can**, by editing **only
`train.py`**, under a fixed 30-second compute budget per run.

Read `program.md` for the full task spec. This file is the operating procedure;
follow it on every iteration.

## The loop (repeat indefinitely)
1. Read the current `train.py` and the last `metrics.json`.
2. Read `log.md` to see what's already been tried — **do not repeat experiments**.
3. Form **one** hypothesis (e.g. "random-crop augmentation will help with 1000 labels").
4. Make a **focused, single-variable** edit to `train.py`.
5. Run it:  `uv run train.py`
6. Read the `RESULT val_err=... val_acc=... steps=...` line / `metrics.json`.
7. Decide:
   - **Improved** (`val_err` went down): keep it. Commit:
     `git add -A && git commit -m "keep: <what changed> -> val_err=<x>"`
   - **Worse or equal**: revert it. `git checkout -- train.py`
8. **Append one line to `log.md`** (see format below) — every run, kept or reverted.
9. Go to 1.

## Hard rules (violating these invalidates the experiment)
- **Edit `train.py` only.** `prepare.py` and `score.py` are FROZEN and read-only.
  Do not modify them, do not `chmod` them writable, do not work around the lock.
- **Never load, read, inspect, or train on the test set.** `get_splits()` returns
  test last; ignore it. Optimize `val_err` only.
- **Do not run `score.py`.** The sealed test set is opened once, by a human, at the end.
- **Keep `TIME_BUDGET_S = 30`.** Do not win by training longer. Do not edit the
  budget, the seed handling, or the `RESULT`/`metrics.json` output contract.
- **One change at a time**, so every result is attributable.

## What you may change in `train.py`
Architecture (depth/width, BatchNorm/GroupNorm, dropout, residuals, global pooling),
optimizer (Adam/AdamW/SGD+momentum, lr, weight decay), LR schedule (warmup, cosine,
step), batch size, init, label smoothing, and especially **data augmentation**
(random crop/translation, small rotations) — high value in the few-labels regime.

## Baseline to beat
2-conv CNN, Adam, no augmentation → `val_err ≈ 0.078` (recorded in `log.md`).

## log.md line format
```
| <iso-datetime> | <hypothesis / change>      | val_err | kept? | note |
```
Keep entries terse. The log is your memory across iterations — without it you will
re-try things that already failed.

## When you've converged
Stop when several focused experiments in a row no longer improve `val_err`. Write a
short summary block at the bottom of `log.md` (best `val_err`, what worked, what
didn't) and stop. A human will then run `uv run score.py` once for the final number.
