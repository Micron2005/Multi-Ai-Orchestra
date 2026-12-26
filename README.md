# Agent Orchestra

**Several AI models working as one team. One plans, all of them work in parallel, and they review each other before you get an answer.**

Agent Orchestra coordinates ChatGPT, Claude and Devin on a single task. You talk to one assistant, and it decides whether to answer directly or split the work up.

## How it works

```mermaid
flowchart LR
    T([Your task]) --> P[Controller plans subtasks]
    P --> A[ChatGPT]
    P --> B[Claude]
    P --> C[Devin]
    A & B & C --> R[Cross-review by a different agent]
    R --> M[Controller merges results]
    M --> F([One answer])
```

1. **Plan.** A controller model splits the task and assigns each part to the best-suited agent.
2. **Work.** Subtasks run at the same time. Devin gets its own virtual machine, so it can write, run and test code.
3. **Cross-review.** A different agent checks each result.
4. **Merge.** The controller combines everything and resolves conflicts.

## Features

- **Web chat** with a live view of what each agent is doing, streamed with server-sent events
- **Long-term memory** of useful facts about you, stored in SQLite, which you can view and delete
- **Attachments:** images, files and GitHub repositories (paste a repo URL)
- **Failure handling:** if one agent fails, the others still finish
- **Any mix of providers:** agents without an API key are left out, and new ones only need to implement [one small class](orchestra/agents.py)

## Tech

Python · asyncio · FastAPI · server-sent events · SQLite · OpenAI, Anthropic and Devin APIs

## Run it

```bash
git clone https://github.com/Micron2005/Multi-Ai-Orchestra.git
cd Multi-Ai-Orchestra
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env      # add at least one API key
```

**Web app**

```bash
.venv/bin/uvicorn server:app --port 8000      # http://localhost:8000
```

**Command line**

```bash
.venv/bin/python -m orchestra.cli "Compare three sorting algorithms and benchmark them"
```

| Option | What it does |
| --- | --- |
| `--controller chatgpt\|claude\|devin` | Chooses the planner (Claude by default, if available) |
| `--no-review` | Skips cross-review, which is faster and cheaper |

Set `OPENAI_MODEL` or `ANTHROPIC_MODEL` to change models. The server has no login, so keep it on your own machine.

## Where to look

- [`orchestrator.py`](orchestra/orchestrator.py): the plan, work, review and merge loop
- [`chat.py`](orchestra/chat.py): conversation, routing and memory
- [`agents.py`](orchestra/agents.py): one shared interface over three providers
