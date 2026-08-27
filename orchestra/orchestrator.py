"""Orchestration loop: plan -> parallel work -> cross-review -> merge."""
from __future__ import annotations

import asyncio
import json
import re
from typing import Awaitable, Callable

from .agents import AgentResult, BaseAgent

EventCallback = Callable[[dict], Awaitable[None]]

PLAN_SYSTEM = """You are the controller of a multi-agent system. Split the user's task into
1-{max_subtasks} independent subtasks and assign each to the best-suited agent.

Available agents:
{agent_descriptions}

Respond with ONLY a JSON array, no prose:
[{{"id": 1, "agent": "<agent name>", "task": "<clear, self-contained subtask instruction>"}}]
Only use the agent names listed above. Make subtasks independent of each other."""

REVIEW_SYSTEM = """You are reviewing another AI agent's work. Point out errors, gaps, or
improvements concisely. If the work is good, say so briefly. Then provide an improved
final version of the deliverable if changes are needed."""

MERGE_SYSTEM = """You are the controller of a multi-agent system. Combine the subtask results
below (each already peer-reviewed) into one coherent, polished final answer to the user's
original task. Resolve any conflicts between agents. Output only the final answer."""


def _extract_json(text: str) -> list[dict]:
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if not match:
        raise ValueError(f"controller did not return JSON plan: {text[:200]}")
    return json.loads(match.group(0))


class Orchestrator:
    def __init__(self, agents: dict[str, BaseAgent], controller: str | None = None,
                 max_subtasks: int = 4):
        if not agents:
            raise ValueError("No agents available — set at least one API key.")
        self.agents = agents
        controller = controller or ("claude" if "claude" in agents else next(iter(agents)))
        self.controller = agents[controller]
        self.max_subtasks = max_subtasks

    async def _emit(self, cb: EventCallback | None, event: dict):
        if cb:
            await cb(event)

    async def plan(self, task: str, cb: EventCallback | None = None) -> list[dict]:
        descriptions = "\n".join(f"- {a.name}: {a.description}" for a in self.agents.values())
        system = PLAN_SYSTEM.format(max_subtasks=self.max_subtasks,
                                    agent_descriptions=descriptions)
        result = await self.controller.run(task, system=system)
        plan = _extract_json(result.output)
        plan = [s for s in plan if s.get("agent") in self.agents]
        await self._emit(cb, {"type": "plan", "controller": self.controller.name, "plan": plan})
        return plan

    async def _work(self, subtask: dict, cb: EventCallback | None) -> AgentResult:
        agent = self.agents[subtask["agent"]]
        await self._emit(cb, {"type": "subtask_start", "subtask": subtask})
        try:
            result = await agent.run(subtask["task"])
        except Exception as e:  # noqa: BLE001
            result = AgentResult(agent=agent.name,
                                 output=f"(agent '{agent.name}' failed: {e})",
                                 meta={"error": True})
        await self._emit(cb, {"type": "subtask_done", "subtask": subtask,
                              "output": result.output, "meta": result.meta})
        return result

    async def _review(self, subtask: dict, result: AgentResult,
                      cb: EventCallback | None) -> AgentResult:
        reviewers = [a for n, a in self.agents.items() if n != result.agent]
        if not reviewers or (result.meta or {}).get("error"):
            return result
        reviewer = reviewers[0]
        prompt = (f"Original subtask: {subtask['task']}\n\n"
                  f"Work produced by agent '{result.agent}':\n{result.output}")
        try:
            review = await reviewer.run(prompt, system=REVIEW_SYSTEM)
        except Exception:  # noqa: BLE001
            return result
        await self._emit(cb, {"type": "review_done", "subtask": subtask,
                              "reviewer": reviewer.name, "review": review.output})
        return AgentResult(agent=result.agent,
                           output=f"{result.output}\n\n[Peer review by {reviewer.name}]\n{review.output}",
                           meta=result.meta)

    async def run(self, task: str, cb: EventCallback | None = None,
                  review: bool = True) -> str:
        plan = await self.plan(task, cb)
        results = await asyncio.gather(*(self._work(s, cb) for s in plan))
        if review:
            results = list(await asyncio.gather(
                *(self._review(s, r, cb) for s, r in zip(plan, results))))
        sections = "\n\n".join(
            f"### Subtask {s['id']} (agent: {r.agent}): {s['task']}\n{r.output}"
            for s, r in zip(plan, results))
        merged = await self.controller.run(
            f"Original task: {task}\n\nSubtask results:\n\n{sections}",
            system=MERGE_SYSTEM)
        await self._emit(cb, {"type": "final", "output": merged.output})
        return merged.output
