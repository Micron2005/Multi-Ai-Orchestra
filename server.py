"""FastAPI server with a minimal web UI and SSE progress stream."""
from __future__ import annotations

import asyncio
import json

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from orchestra.agents import load_agents
from orchestra.orchestrator import Orchestrator

load_dotenv()
app = FastAPI(title="Agent Orchestra")


class TaskRequest(BaseModel):
    task: str
    controller: str | None = None
    review: bool = True


@app.get("/")
def index():
    return FileResponse("static/index.html")


@app.get("/api/agents")
def agents():
    return [{"name": a.name, "description": a.description} for a in load_agents().values()]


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
