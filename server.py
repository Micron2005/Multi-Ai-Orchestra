"""FastAPI server: chat UI with agent-activity sidebar, uploads, and repo attach."""
from __future__ import annotations

import asyncio
import json

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from orchestra.agents import load_agents
from orchestra.attachments import AttachmentBundle, extract_repo_urls, from_repo_url, from_upload
from orchestra.chat import ChatSession
from orchestra.orchestrator import Orchestrator

load_dotenv()
app = FastAPI(title="Agent Orchestra")

_chat: ChatSession | None = None


def get_chat() -> ChatSession:
    global _chat
    if _chat is None:
        _chat = ChatSession(load_agents())
    return _chat


@app.get("/")
def index():
    return FileResponse("static/index.html")


@app.get("/api/agents")
def agents():
    return [{"name": a.name, "description": a.description} for a in load_agents().values()]


@app.post("/api/reset")
def reset():
    """Clear the conversation (long-term memory facts are kept)."""
    global _chat
    get_chat().memory.clear_messages()
    _chat = None
    return {"ok": True}


@app.get("/api/history")
def history():
    return get_chat().history


@app.get("/api/memories")
def memories():
    return get_chat().memory.get_facts()


class FactDelete(BaseModel):
    fact: str


@app.post("/api/memories/delete")
def delete_memory(req: FactDelete):
    get_chat().memory.delete_fact(req.fact)
    return {"ok": True}


@app.post("/api/chat")
async def chat(message: str = Form(""), files: list[UploadFile] = File(default=[])):
    bundle = AttachmentBundle()
    for f in files:
        content = await f.read()
        bundle.items.append(from_upload(f.filename or "file", content,
                                        f.content_type or ""))
    repo_urls = extract_repo_urls(message)

    queue: asyncio.Queue = asyncio.Queue()

    async def cb(event: dict):
        await queue.put(event)

    async def worker():
        try:
            for url in repo_urls:
                await queue.put({"type": "repo_fetch", "url": url})
                att = await asyncio.to_thread(from_repo_url, url)
                bundle.items.append(att)
            session = get_chat()
            await session.send(message, attachments=bundle, cb=cb)
        except Exception as e:  # noqa: BLE001
            await queue.put({"type": "error", "message": str(e)})
        finally:
            await queue.put(None)

    async def stream():
        task = asyncio.create_task(worker())
        while True:
            event = await queue.get()
            if event is None:
                break
            yield f"data: {json.dumps(event)}\n\n"
        await task

    return StreamingResponse(stream(), media_type="text/event-stream")


# --- Legacy one-shot orchestration endpoint (CLI-style) ---

class TaskRequest(BaseModel):
    task: str
    controller: str | None = None
    review: bool = True


@app.post("/api/run")
async def run(req: TaskRequest):
    queue: asyncio.Queue = asyncio.Queue()

    async def cb(event: dict):
        await queue.put(event)

    async def worker():
        try:
            orch = Orchestrator(load_agents(), controller=req.controller)
            await orch.run(req.task, cb=cb, review=req.review)
        except Exception as e:  # noqa: BLE001
            await queue.put({"type": "error", "message": str(e)})
        finally:
            await queue.put(None)

    async def stream():
        task = asyncio.create_task(worker())
        while True:
            event = await queue.get()
            if event is None:
                break
            yield f"data: {json.dumps(event)}\n\n"
        await task

    return StreamingResponse(stream(), media_type="text/event-stream")
