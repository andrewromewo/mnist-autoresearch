# Continuation guide — mnist-autoresearch

> Read this first when you come back. It captures *why* the project is shaped the
> way it is, what already works, and what to do next. Companion to the top-level
> `README.md` (quickstart) and `program.md` (the agent's instructions).

---

## 1. What this project is, in one paragraph

A miniature clone of [karpathy/autoresearch](https://github.com/karpathy/autoresearch)'s
**harness pattern**, retargeted from LLM pretraining to **few-labels MNIST**. The
point is *not* MNIST itself — it's to have a small, safe sandbox where an
**autonomous coding agent driven by a local LLM** edits a training script in a
loop, trying to drive down a metric, while a frozen scorer stops it from cheating.
MNIST/CNN was chosen because it sidesteps all the Flash-Attention / `sm_121`
kernel pain that the original autoresearch hits on the DGX Spark (see §6).

## 2. The autoresearch pattern (the part worth preserving)

Four invariants. If you ever change the task, keep these:

1. **Frozen scorer** — data splits + metric live in `prepare.py`. The agent
   cannot edit it, so it can't "win" by changing the ruler.
2. **One mutable file** — the agent edits *only* `train.py`.
3. **Fixed compute budget** — every run gets the same wall-clock
   (`TIME_BUDGET_S = 30`), so iterations are comparable.
4. **One scalar metric + a sealed test set** — the loop optimizes *validation*
   error; the *test* set is opened exactly once, by a human, via `score.py`.

The agent itself is **not** in the repo. "Driving with an LLM" means pointing a
coding-agent harness (e.g. `opencode`) at this folder. That's deliberate — same
as upstream autoresearch, where the agent is just Claude/Codex looking at the dir.

## 3. File map

| File | Role | Agent edits? |
|------|------|--------------|
| `prepare.py` | MNIST download, few-labels splits, `evaluate()` metric | ❌ frozen |
| `train.py` | CNN + optimizer + time-boxed loop; writes `metrics.json` + `RESULT` line | ✅ **this one** |
| `score.py` | one-shot final eval on the sealed test set | ❌ frozen |
| `program.md` | instructions handed to the agent | human-written |
| `pyproject.toml` | torch/torchvision deps + GB10 sm_121 verify note | — |
| `docs/` | this guide | — |

**The contract between train.py and the agent:** `train.py` prints
`RESULT val_err=... val_acc=... steps=...` and writes the same to `metrics.json`.
That's how the agent reads its score each iteration. Don't break this format.

## 4. Current state (as of 2026-06-25)

- ✅ All files scaffolded.
- ✅ `uv sync` succeeded on the Spark (deps install, torch usable).
- ✅ **GPU-is-real check passed.** `torch 2.9.1+cu128`, `cuda.is_available()=True`,
  capability `(12,1)`. PyTorch warns it only supports up to `(12,0)` — **benign**:
  a real matmul *and* the baseline conv run both execute on GPU (cu128 runs on the
  GB10 via backward-compat/PTX). Not a silent CPU fallback.
- ✅ **Baseline verified:** `uv run train.py` → `val_err=0.0780`, **5428 steps/30s**
  (the step count confirms genuine GPU speed). This is the number the agent must beat.
- ✅ **Autonomy harness wired (this session):**
  - `git init` + baseline commit → real keep/revert (`git checkout -- train.py`).
  - `prepare.py` / `score.py` `chmod 444` → frozen files physically un-writable
    (verified: edits denied). Defense-in-depth on top of the program.md rule.
  - `AGENTS.md` — operating procedure opencode auto-loads (loop, hard rules, log format).
  - `log.md` — append-only experiment trail, seeded with the baseline row.
  - `opencode.json` (project) — model `vllm-local/openai/gpt-oss-120b`, full-auto
    (`edit: allow`, `bash: allow`, `webfetch: deny`), instructions → AGENTS.md + program.md.
- ✅ **Loop run + sealed eval complete.** opencode + gpt-oss-120b ran ~12 iterations:
  `val_err 0.078 → 0.0272` (best config: widened 3-conv BatchNorm net + label
  smoothing). Human-run `uv run score.py` → **FINAL test_err=0.0251 / test_acc=0.9749**
  (test < val ⇒ clean generalization). Caveat for the record: the two rotation-aug
  "wins" were a silent no-op on noise (Subset.transform never hit the base dataset) —
  the architectural changes did the real work. Full write-up + lessons in
  `~/Documents/guides/autoresearch_harness_guide.md`.

### Next time, start by confirming the baseline works:
```bash
cd ~/Documents/mnist-autoresearch
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_capability())"
#   want: 2.9.x True (12, 1)   ← if False/(0,0), fix the torch wheel (see §6)
uv run prepare.py     # downloads MNIST, prints split sizes
uv run train.py       # baseline -> expect val_err ~3-6%, metrics.json written
```

## 5. Driving it with a local LLM — the topology decision

This is the main open design choice. The agent and the training **barely overlap
in time** (agent thinks → edits → launches a 30s run → waits idle → reads result
→ repeat), which makes both options viable:

| Option | Setup | Trade-off |
|--------|-------|-----------|
| **Mac Studio hosts the agent model** (recommended for "smooth") | `opencode` runs *on the Spark* (local files/shell/GPU); its `baseURL` → a model served on the Mac Studio over Tailscale | Spark GPU stays 100% free for training; cleanest separation. Needs the Mac serving a model + the network link. |
| **Spark hosts everything** | `opencode` + a local model (e.g. the existing gpt-oss-120b on `:8000`) both on the Spark | Works — the training model is tiny so memory fits — but a resident 120B eats the shared pool, and evicting it via llama-swap costs a ~7-min reload per cycle. Prefer a *smaller* coder model here. |

Either way the kickoff is the same — point the agent at the repo and say:
> "Have a look at program.md and let's kick off an experiment."

Existing local-LLM setup to reuse: vLLM `serve-vllm.sh` (gpt-oss-120b on `:8000`,
tool-calling on) and the opencode config noted in the session log — see the guides
in `~/Documents/guides/`.

## 6. DGX Spark / GB10 notes

- The CNN uses plain conv layers — **no Flash Attention, no MXFP4, no `sm_121`
  kernel gymnastics.** That's the whole reason MNIST/CNN is an easy first target
  vs. the original autoresearch LLM task.
- `pyproject.toml` currently pins torch from the **cu128** index (matches upstream
  autoresearch). The GB10 is **CUDA 13 / `sm_121` / ARM64**. cu128 wheels run on
  the CUDA-13 driver (backward compat), but **verify** the GPU is actually used
  (the one-liner in §4). If capability is wrong or CUDA is unavailable, switch the
  index in `pyproject.toml` to a CUDA-13 / SBSA (aarch64) build that includes
  `sm_121` — the same wheel channel the vLLM image uses — and re-run `uv sync`.
- Unified 128 GB pool, **no swap**. Irrelevant here (MNIST CNN is a few hundred MB),
  but remember it if you co-host a big agent model on the Spark (§5).

## 7. Tuning knobs (all in frozen files — change deliberately, by hand)

- `prepare.py: N_LABELED` (default 1000) — fewer labels = harder = more headroom
  for the agent to do interesting work. This is the main difficulty dial.
- `prepare.py`: swap `MNIST` → `FashionMNIST` / `KMNIST` (one-line) for a harder
  dataset with more realistic generalization gap.
- `train.py: TIME_BUDGET_S` (default 30) — compute budget per run.

## 8. Open follow-ups / ideas

1. **Verify the baseline run** and record the actual baseline `val_err` here.
2. **Pick and wire the topology** (§5) — recommend Mac-hosts-model first.
3. Consider an **append-only experiment log** (e.g. `log.md` or CSV) so the agent
   accumulates a history of what it tried across iterations, not just the last
   `metrics.json`. Upstream autoresearch leans on this for the "research" feel.
4. Optionally **git init** the repo so the agent's keep/revert is real version
   control rather than manual edits.
5. Once MNIST is boring, graduate the harness to a harder task (CIFAR-10, or back
   to the original LLM `train.py` once the `sm_121`/FA3 port is done).

## 9. Pointers

- Quickstart: `../README.md`
- Agent instructions: `../program.md`
- Spark serving/troubleshooting: `~/Documents/guides/` (`llm_docker_guide.md`,
  `dgx_spark_troubleshooting.md`, `session_log_2026-06-25.md`)
- Upstream inspiration: https://github.com/karpathy/autoresearch
