# mnist-autoresearch

A tiny [autoresearch](https://github.com/karpathy/autoresearch)-style harness for
**few-labels MNIST**, set up to be driven by a **local LLM** on the DGX Spark.

The pattern: a frozen scorer + a single agent-editable training file + a fixed
compute budget + one scalar metric. The agent rewrites `train.py` to drive down
validation error; it cannot touch the ruler.

## Files
| File | Role | Agent may edit? |
|------|------|-----------------|
| `prepare.py` | data splits + `evaluate()` metric (few-labels regime) | ❌ frozen |
| `train.py`   | CNN + optimizer + time-boxed loop; writes `metrics.json` | ✅ **edit this** |
| `score.py`   | one-shot final eval on the sealed test set | ❌ frozen |
| `program.md` | instructions handed to the agent | (human-written) |

## Setup
```bash
cd ~/Documents/mnist-autoresearch
uv sync

# Verify the GPU is real (not a silent CPU fallback — see pyproject.toml note):
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_capability())"
#   want: 2.9.1 True (12, 1)

uv run prepare.py      # downloads MNIST, prints split sizes
uv run train.py        # baseline run -> RESULT val_err=... + metrics.json
```

## Driving it with a local LLM
Run a coding agent (e.g. `opencode`) **on the Spark** so it has local file/shell
access to this repo, with its model pointed at a local OpenAI-compatible endpoint
(gpt-oss-120b on the Spark, or a model on the Mac Studio over Tailscale). Then:

> "Have a look at program.md and let's kick off an experiment."

The agent loops: edit `train.py` → `uv run train.py` → read `metrics.json` →
keep/revert → repeat.

## Finishing
```bash
uv run score.py        # FINAL test_err on the sealed test set — run once, by a human
```

## Regime knobs (in `prepare.py`, frozen by design)
- `N_LABELED` — labeled training examples (default 1000). Lower = harder.
- Swap `MNIST` → `FashionMNIST` / `KMNIST` for more headroom.
- `TIME_BUDGET_S` in `train.py` — compute budget per run.
