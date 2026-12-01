"""End-to-end tests through a real MCP client (in-process transport)."""

import pytest
from mcp import Client

from calibra_mcp.server import mcp

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


async def test_lists_tools():
    async with Client(mcp) as client:
        names = {t.name for t in (await client.list_tools()).tools}
    assert {
        "evaluate_calibration",
        "reliability_diagram",
        "fit_temperature",
        "compare_models",
        "generate_demo",
    } <= names


async def test_full_audit_flow(tmp_path):
    over = str(tmp_path / "over.npz")
    fixed = str(tmp_path / "fixed.npz")
    async with Client(mcp) as client:
        await client.call_tool("generate_demo", {"kind": "overconfident", "path": over})

        ev = await client.call_tool("evaluate_calibration", {"path": over})
        assert not ev.is_error
        assert ev.structured_content["ece"] > 0.05

        ts = await client.call_tool("fit_temperature", {"path": over, "save_to": fixed})
        assert ts.structured_content["after"]["ece"] < ts.structured_content["before"]["ece"]

        cmp = await client.call_tool("compare_models", {"paths": [over, fixed]})
        assert cmp.structured_content["best"] == fixed

        img = await client.call_tool("reliability_diagram", {"paths": [over, fixed]})
        assert img.content[0].type == "image"


async def test_missing_file_is_tool_error():
    async with Client(mcp) as client:
        res = await client.call_tool("evaluate_calibration", {"path": "/nope.npz"})
    assert res.is_error
