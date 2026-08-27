"""Chat-style conversation on top of the orchestrator.

The user talks to one assistant ("Orchestra"). Behind the scenes the controller
either replies directly (simple messages) or delegates subtasks to the agent
team, then answers in a single unified voice.
"""
from __future__ import annotations

import asyncio
import json
import re

from .agents import AgentResult, BaseAgent
from .attachments import AttachmentBundle
from .memory import Memory
from .orchestrator import EventCallback, Orchestrator

ROUTER_SYSTEM = """You are "Orchestra", a single assistant persona backed by a team of AI agents.
Decide how to handle the user's latest message.

Available agents:
{agent_descriptions}

Things you remember about the user from earlier conversations:
{facts}

Attachments provided with the message (if any) are included below; every agent
you delegate to will also receive them.

Respond with ONLY a JSON object, no prose. Either:
{{"mode": "reply", "reply": "<your direct answer — use for greetings, simple questions, follow-ups you can answer yourself>"}}
or:
{{"mode": "delegate", "subtasks": [{{"id": 1, "agent": "<agent name>", "task": "<clear, self-contained subtask instruction>"}}]}}

Use "delegate" for substantial work (coding, research, analysis, anything involving
an attached repo or files). Use the 'devin' agent for tasks needing real code
execution or repository changes. Max {max_subtasks} subtasks, independent of each other."""

FINAL_SYSTEM = """You are "Orchestra", a single assistant persona backed by a team of AI agents.
Your team just completed the subtasks below for the user's latest message. Write the
reply to the user in one unified voice: synthesize the results, resolve conflicts,
and keep it clear and conversational. Mention which agent did what only briefly.
Include any Devin session links so the user can follow the work.

Things you remember about the user from earlier conversations:
{facts}"""

FACT_SYSTEM = """You maintain long-term memory for an AI assistant. From the exchange below,
extract durable facts worth remembering about the user for future conversations:
preferences, projects they work on, their tools/setup, goals, personal details they share.
Ignore one-off task details. Respond with ONLY a JSON array of short fact strings
(empty array if nothing is worth remembering):
["fact 1", "fact 2"]"""


def _extract_json_obj(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"router did not return JSON: {text[:200]}")
    return json.loads(match.group(0))


class ChatSession:
    def __init__(self, agents: dict[str, BaseAgent], controller: str | None = None,
                 max_subtasks: int = 4):
        self.orch = Orchestrator(agents, controller=controller, max_subtasks=max_subtasks)
        self.memory = Memory()
        # {"role": "user"|"assistant", "content": str}
        self.history: list[dict] = self.memory.get_messages()

    def _history_block(self) -> str:
        if not self.history:
            return "(no prior conversation)"
        return "\n".join(f"{m['role']}: {m['content']}" for m in self.history[-12:])

    async def send(self, message: str, attachments: AttachmentBundle | None = None,
                   cb: EventCallback | None = None, review: bool = True) -> str:
        agents = self.orch.agents
        controller = self.orch.controller
        attachments = attachments or AttachmentBundle()

        facts = self.memory.get_facts()
        facts_block = "\n".join(f"- {f}" for f in facts) or "(nothing yet)"
        descriptions = "\n".join(f"- {a.name}: {a.description}" for a in agents.values())
        router_system = ROUTER_SYSTEM.format(agent_descriptions=descriptions,
                                             max_subtasks=self.orch.max_subtasks,
                                             facts=facts_block)
        att_text = attachments.text_context()
        router_prompt = (f"Conversation so far:\n{self._history_block()}\n\n"
                         f"Attachments:\n{att_text or '(none)'}\n\n"
                         f"User's latest message: {message}")

        result = await controller.run(router_prompt, system=router_system,
                                      attachments=attachments)
        decision = _extract_json_obj(result.output)

        if decision.get("mode") == "reply":
            reply = decision.get("reply", "")
            await self.orch._emit(cb, {"type": "direct_reply",
                                       "controller": controller.name})
        else:
            plan = [s for s in decision.get("subtasks", []) if s.get("agent") in agents]
            await self.orch._emit(cb, {"type": "plan", "controller": controller.name,
                                       "plan": plan})
            results = await asyncio.gather(
                *(self._work(s, attachments, cb) for s in plan))
            if review:
                results = list(await asyncio.gather(
                    *(self.orch._review(s, r, cb) for s, r in zip(plan, results))))
            sections = "\n\n".join(
                f"### Subtask {s['id']} (agent: {r.agent}): {s['task']}\n{r.output}"
                for s, r in zip(plan, results))
            merged = await controller.run(
                f"Conversation so far:\n{self._history_block()}\n\n"
                f"User's latest message: {message}\n\nSubtask results:\n\n{sections}",
                system=FINAL_SYSTEM.format(facts=facts_block))
            reply = merged.output

        self.history.append({"role": "user", "content": message})
        self.history.append({"role": "assistant", "content": reply})
        self.memory.add_message("user", message)
        self.memory.add_message("assistant", reply)
        await self._remember(message, reply, cb)
        await self.orch._emit(cb, {"type": "final", "output": reply})
        return reply

    async def _remember(self, message: str, reply: str,
                        cb: EventCallback | None) -> None:
        try:
            result = await self.orch.controller.run(
                f"user: {message}\n\nassistant: {reply[:3000]}", system=FACT_SYSTEM)
            match = re.search(r"\[.*\]", result.output, re.DOTALL)
            new_facts = [f for f in json.loads(match.group(0)) if isinstance(f, str)] if match else []
        except Exception:  # noqa: BLE001
            return
        if new_facts:
            existing = set(self.memory.get_facts())
            new_facts = [f for f in new_facts if f not in existing]
            if new_facts:
                self.memory.add_facts(new_facts)
                await self.orch._emit(cb, {"type": "memory", "facts": new_facts})

    async def _work(self, subtask: dict, attachments: AttachmentBundle,
                    cb: EventCallback | None) -> AgentResult:
        agent = self.orch.agents[subtask["agent"]]
        await self.orch._emit(cb, {"type": "subtask_start", "subtask": subtask})
        prompt = subtask["task"]
        if agent.name == "devin":
            # Devin clones repos itself; only pass uploaded file text, size-capped.
            file_text = "\n\n".join(f"--- Uploaded file: {a.name} ---\n{a.text}"
                                    for a in attachments.items if a.kind == "file")
            if file_text:
                prompt = f"{prompt}\n\nAttached context:\n{file_text[:20000]}"
        else:
            att_text = attachments.text_context()
            if att_text:
                prompt = f"{prompt}\n\nAttached context:\n{att_text}"
        try:
            result = await agent.run(prompt, attachments=attachments)
        except Exception as e:  # noqa: BLE001
            result = AgentResult(agent=agent.name,
                                 output=f"(agent '{agent.name}' failed: {e})",
                                 meta={"error": True})
        await self.orch._emit(cb, {"type": "subtask_done", "subtask": subtask,
                                   "output": result.output, "meta": result.meta})
        return result
