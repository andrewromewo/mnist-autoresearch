# Kickoff — let opencode + gpt-oss run free

Copy/paste, top to bottom. Prefix with `!` to run inside a Claude Code session.

## 1. Start the model server (~7 min cold load)
```bash
/home/andrew/Documents/containers/serve-vllm.sh    # gpt-oss-120b on :8000, tool-calling on
docker logs -f vllm                                 # wait until "Application startup complete"
curl -s http://localhost:8000/v1/models | jq .      # sanity: lists openai/gpt-oss-120b
```

## 2. Launch the agent in this repo
```bash
cd ~/Documents/mnist-autoresearch
~/.opencode/bin/opencode
```
Then tell it:
> Have a look at program.md and AGENTS.md, then start the loop.

It will: edit `train.py` → `uv run train.py` → read `metrics.json` → keep
(`git commit`) or revert (`git checkout -- train.py`) → log to `log.md` → repeat.

## 3. Finish (human, once, after it converges)
```bash
uv run score.py        # FINAL test_err on the sealed test set
```

---

## Guardrails already in place
- `prepare.py` / `score.py` are `chmod 444` (frozen — writes denied).
- Repo is under git; baseline = `val_err 0.078`. Revert any run with `git checkout -- train.py`.
- `opencode.json`: full-auto (`edit`/`bash` allow, `webfetch` deny), model = local gpt-oss-120b.

## If something's off
- `:8000` silent / `curl` fails → server not up; re-run step 1, check `docker logs vllm`.
- Server crash-loops (Xid 13 / illegal instruction) → `--enforce-eager` should prevent it;
  see `~/Documents/guides/dgx_spark_troubleshooting.md` (RUN-3).
- Stop the server: `docker rm -f vllm`.
