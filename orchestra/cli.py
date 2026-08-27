"""CLI: python -m orchestra.cli "your task here" """
from __future__ import annotations

import argparse
import asyncio
import json
import sys

from dotenv import load_dotenv

from .agents import load_agents
from .orchestrator import Orchestrator


async def _print_event(event: dict):
    kind = event["type"]
    if kind == "plan":
        print(f"\n=== Plan (controller: {event['controller']}) ===")
        for s in event["plan"]:
            print(f"  [{s['id']}] {s['agent']}: {s['task']}")
    elif kind == "subtask_start":
        s = event["subtask"]
        print(f"\n--> [{s['id']}] {s['agent']} working...")
    elif kind == "subtask_done":
        s = event["subtask"]
        print(f"<-- [{s['id']}] {s['agent']} done ({len(event['output'])} chars)")
        if event.get("meta"):
            print(f"    meta: {json.dumps(event['meta'])}")
    elif kind == "review_done":
        s = event["subtask"]
        print(f"    [{s['id']}] reviewed by {event['reviewer']}")
    elif kind == "final":
        print("\n=== Final answer ===\n")
        print(event["output"])


def main():
    load_dotenv()
    parser = argparse.ArgumentParser(description="Multi-agent orchestrator")
    parser.add_argument("task", help="The task to run across agents")
    parser.add_argument("--controller", default=None, help="Controller agent name")
    parser.add_argument("--no-review", action="store_true", help="Skip cross-review step")
    args = parser.parse_args()

    agents = load_agents()
    if not agents:
        sys.exit("No agents available. Set OPENAI_API_KEY, ANTHROPIC_API_KEY, and/or DEVIN_API_KEY.")
    print(f"Agents available: {', '.join(agents)}")
    orch = Orchestrator(agents, controller=args.controller)
    asyncio.run(orch.run(args.task, cb=_print_event, review=not args.no_review))


if __name__ == "__main__":
    main()
