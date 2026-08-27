# Agent Orchestra

A minimal multi-agent orchestrator that has **ChatGPT (OpenAI)**, **Claude (Anthropic)**, and
**Devin** work together on a single task:

1. **Plan** — a controller model splits the task into independent subtasks and assigns each to
   the best-suited agent.
2. **Work** — subtasks run in parallel across agents.
3. **Cross-review** — each result is reviewed by a different agent.
4. **Merge** — the controller combines everything into one final answer.

Devin subtasks spin up real Devin sessions (each with its own VM) via the Devin API, so it can
actually write/run/test code, while ChatGPT and Claude handle reasoning, writing, and review.

## Setup

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env   # fill in the keys you have
```

Any subset of keys works — agents without keys are simply not loaded.

## Usage

CLI:

```bash
.venv/bin/python -m orchestra.cli "Research X, draft a summary, and write a script that does Y"
```

Web UI:

```bash
.venv/bin/uvicorn server:app --port 8000
# open http://localhost:8000
```

Options: `--controller chatgpt|claude|devin` picks the planner/merger (default: claude if
available), `--no-review` skips the cross-review step. Override models with `OPENAI_MODEL` /
`ANTHROPIC_MODEL` env vars.
