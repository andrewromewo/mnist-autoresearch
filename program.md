# Program: few-labels MNIST

## Goal
Minimize **validation error (`val_err`)** on MNIST, training on only ~1000
labeled examples under a fixed 30-second compute budget, by editing **only
`train.py`**.

## The loop (one experiment)
1. Read the current `train.py` and the last `metrics.json`.
2. Form one hypothesis (e.g. "BatchNorm will help generalize from few labels").
3. Make a focused edit to `train.py` implementing it.
4. Run it: `uv run train.py`
5. Read the `RESULT ...` line / `metrics.json`.
6. **Keep** the change if `val_err` improved; otherwise **revert** it.
7. Log what you tried and the result, then repeat.

## Rules
- Do **not** edit `prepare.py` or `score.py`. The metric, the splits, and the
  test set are frozen.
- **Never** load, inspect, or train on the test set. Optimize `val_err` only.
  (`get_splits()` returns test last; ignore it in `train.py`.)
- Keep `TIME_BUDGET_S = 30` so every run is comparable. Do not "win" by
  training longer.
- Change one thing at a time so you can attribute improvements.

## What you may change in `train.py`
- Architecture: depth/width, conv vs pooling, BatchNorm/GroupNorm, dropout,
  residual connections, global pooling vs flatten.
- Optimizer: Adam/AdamW/SGD+momentum, learning rate, weight decay.
- LR schedule: warmup, cosine/step decay.
- Batch size, init, label smoothing.
- **Data augmentation** (high value in the few-labels regime): random
  crop/translation, small rotations, etc.

## Baseline
The starting `train.py` (2-conv CNN, Adam, no augmentation) gets roughly
3–6% `val_err` from 1000 labels. Beat it.

## Finishing up
When you've converged, a human runs the sealed final eval **once**:

    uv run score.py     # prints FINAL test_err / test_acc

Report the final test number alongside the best val number and a short summary
of what worked.
