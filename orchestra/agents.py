"""Agent adapters: uniform async interface over OpenAI, Anthropic, and Devin."""
from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass

import httpx

from .attachments import AttachmentBundle


@dataclass
class AgentResult:
    agent: str
    output: str
    meta: dict | None = None


class BaseAgent:
    name: str = "base"
    description: str = ""

    async def run(self, prompt: str, system: str | None = None,
                  attachments: AttachmentBundle | None = None) -> AgentResult:
        raise NotImplementedError

    @property
    def available(self) -> bool:
        return True


class OpenAIAgent(BaseAgent):
    name = "chatgpt"
    description = "OpenAI GPT model — strong at planning, writing, and general reasoning."

    def __init__(self, model: str | None = None):
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4o")
        self._key = os.getenv("OPENAI_API_KEY")

    @property
    def available(self) -> bool:
        return bool(self._key)

    async def run(self, prompt: str, system: str | None = None,
                  attachments: AttachmentBundle | None = None) -> AgentResult:
        from openai import AsyncOpenAI

        client = AsyncOpenAI(api_key=self._key)
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        content: list | str = prompt
        if attachments and attachments.images:
            content = [{"type": "text", "text": prompt}] + [
                {"type": "image_url",
                 "image_url": {"url": f"data:{img.mime};base64,{img.data_b64}"}}
                for img in attachments.images]
        messages.append({"role": "user", "content": content})
        resp = await client.chat.completions.create(model=self.model, messages=messages)
        return AgentResult(agent=self.name, output=resp.choices[0].message.content or "")


class AnthropicAgent(BaseAgent):
    name = "claude"
    description = "Anthropic Claude model — strong at analysis, code review, and careful reasoning."

    def __init__(self, model: str | None = None):
        self.model = model or os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-5")
        self._key = os.getenv("ANTHROPIC_API_KEY")

    @property
    def available(self) -> bool:
        return bool(self._key)

    async def run(self, prompt: str, system: str | None = None,
                  attachments: AttachmentBundle | None = None) -> AgentResult:
        from anthropic import AsyncAnthropic

        client = AsyncAnthropic(api_key=self._key)
        content: list | str = prompt
        if attachments and attachments.images:
            content = [{"type": "text", "text": prompt}] + [
                {"type": "image",
                 "source": {"type": "base64", "media_type": img.mime,
                            "data": img.data_b64}}
                for img in attachments.images]
        kwargs: dict = dict(
            model=self.model,
            max_tokens=4096,
            messages=[{"role": "user", "content": content}],
        )
        if system:
            kwargs["system"] = system
        resp = await client.messages.create(**kwargs)
        text = "".join(b.text for b in resp.content if b.type == "text")
        return AgentResult(agent=self.name, output=text)


class DevinAgent(BaseAgent):
    name = "devin"
    description = "Devin — autonomous software engineer with its own VM; can write, run, and test code."

    POLL_INTERVAL = 15
    TIMEOUT = 60 * 30

    def __init__(self):
        self._key = os.getenv("DEVIN_API_KEY")
        self.base = os.getenv("DEVIN_API_BASE", "https://api.devin.ai/v1")

    @property
    def available(self) -> bool:
        return bool(self._key)

    async def run(self, prompt: str, system: str | None = None,
                  attachments: AttachmentBundle | None = None) -> AgentResult:
        headers = {"Authorization": f"Bearer {self._key}"}
        full_prompt = (f"{system}\n\n{prompt}" if system else prompt)
        if attachments and attachments.repos:
            urls = ", ".join(a.url for a in attachments.repos)
            full_prompt += f"\n\nWork in this repository: {urls}"
        async with httpx.AsyncClient(timeout=60) as client:
            r = await client.post(
                f"{self.base}/sessions",
                headers=headers,
                json={"prompt": full_prompt, "idempotent": False},
            )
            if r.status_code >= 400:
                raise RuntimeError(f"Devin API {r.status_code}: {r.text[:300]}")
            session = r.json()
            session_id = session["session_id"]
            url = session.get("url", "")

            waited = 0
            while waited < self.TIMEOUT:
                await asyncio.sleep(self.POLL_INTERVAL)
                waited += self.POLL_INTERVAL
                d = await client.get(f"{self.base}/session/{session_id}", headers=headers)
                d.raise_for_status()
                detail = d.json()
                status = detail.get("status_enum") or detail.get("status")
                if status in ("blocked", "stopped", "finished", "expired"):
                    messages = detail.get("messages", [])
                    devin_msgs = [m["message"] for m in messages if m.get("type") == "devin_message"]
                    output = devin_msgs[-1] if devin_msgs else str(detail.get("structured_output") or "")
                    return AgentResult(
                        agent=self.name,
                        output=output,
                        meta={"session_url": url, "status": status},
                    )
        return AgentResult(agent=self.name, output="(timed out waiting for Devin session)",
                           meta={"session_url": url, "status": "timeout"})


def load_agents() -> dict[str, BaseAgent]:
    agents: dict[str, BaseAgent] = {}
    for agent in (OpenAIAgent(), AnthropicAgent(), DevinAgent()):
        if agent.available:
            agents[agent.name] = agent
    return agents
