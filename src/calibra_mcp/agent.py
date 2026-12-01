"""calibra-audit: an LLM agent that audits a classifier's calibration through the MCP server.

The agent launches `calibra-mcp` over stdio (a real MCP connection, like Claude Desktop would),
exposes its tools to Claude, and loops until Claude writes the final Markdown report.

Usage:
    export ANTHROPIC_API_KEY=...
    calibra-audit path/to/preds.npz [--out reports/audit.md] [--model claude-sonnet-5-5]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from mcp import Client
from mcp.client.stdio import StdioServerParameters

SYSTEM = """You are a senior ML engineer auditing the confidence calibration of a classifier.
Use the available tools; never invent numbers. Be concise and quantitative.
Final answer: a Markdown report with sections
## Summary, ## Metrics (table), ## Diagnosis, ## Fix applied,
## Deployment risks, ## Recommendation.
"""

DEFAULT_MODEL = os.environ.get("CALIBRA_MODEL", "claude-sonnet-5-5")
MAX_TURNS = 12


def _to_anthropic_content(result) -> list[dict]:
    """Convert an MCP CallToolResult into Anthropic tool_result content blocks."""
    blocks: list[dict] = []
    for c in result.content:
        if c.type == "text":
            blocks.append({"type": "text", "text": c.text})
        elif c.type == "image":
            blocks.append(
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": c.mime_type, "data": c.data},
                }
            )
    if not blocks and result.structured_content is not None:
        blocks.append({"type": "text", "text": json.dumps(result.structured_content)})
    return blocks


async def run_audit(path: str, model: str = DEFAULT_MODEL, verbose: bool = True) -> str:
    try:
        import anthropic
    except ImportError as e:
        raise SystemExit("install the agent extra: pip install 'calibra-mcp[agent]'") from e

    llm = anthropic.AsyncAnthropic()
    server = StdioServerParameters(command=sys.executable, args=["-m", "calibra_mcp.server"])

    async with Client(server) as mcp:
        listed = await mcp.list_tools()
        tools = [
            {"name": t.name, "description": t.description or "", "input_schema": t.input_schema}
            for t in listed.tools
        ]
        messages: list[dict] = [
            {"role": "user", "content": f"Audit the predictions file `{path}`."}
        ]

        for _ in range(MAX_TURNS):
            resp = await llm.messages.create(
                model=model, max_tokens=4096, system=SYSTEM, tools=tools, messages=messages
            )
            messages.append({"role": "assistant", "content": resp.content})
            if resp.stop_reason != "tool_use":
                return "".join(b.text for b in resp.content if b.type == "text")

            results = []
            for block in resp.content:
                if block.type != "tool_use":
                    continue
                if verbose:
                    print(f"→ {block.name}({json.dumps(block.input)})", file=sys.stderr)
                out = await mcp.call_tool(block.name, block.input)
                results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": _to_anthropic_content(out),
                        "is_error": bool(out.is_error),
                    }
                )
            messages.append({"role": "user", "content": results})

    raise RuntimeError(f"agent did not finish within {MAX_TURNS} turns")


def main() -> None:
    ap = argparse.ArgumentParser(prog="calibra-audit", description=__doc__.splitlines()[0])
    ap.add_argument("path", help="predictions file (.npz / .csv)")
    ap.add_argument("--out", help="write the Markdown report here")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    args = ap.parse_args()

    report = asyncio.run(run_audit(args.path, args.model))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(report)
        print(f"report written to {args.out}", file=sys.stderr)
    else:
        print(report)


if __name__ == "__main__":
    main()
