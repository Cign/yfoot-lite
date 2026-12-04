"""Tests for FastMCP 3.x tool registration and Live v2 demo agent execution."""

import asyncio

from fastmcp import Client

from agents.demo_agent import analyze_fixture
from mcp_server import server as yfoot_srv


def test_mcp_server_registers_five_tools() -> None:
    async def _list() -> list[str]:
        async with Client(yfoot_srv.mcp) as client:
            return [t.name for t in await client.list_tools()]

    names = asyncio.run(_list())
    for expected in [
        "yfoot_list_teams",
        "yfoot_team_history",
        "yfoot_predict_match",
        "yfoot_log_prediction",
        "yfoot_eval_summary",
    ]:
        assert expected in names


def test_demo_agent_end_to_end() -> None:
    result = asyncio.run(analyze_fixture("Arsenal", "Liverpool", context_note="Key clash"))
    probs = result["prediction"]["probabilities"]
    assert abs(sum(probs.values()) - 1.0) < 1e-3
    assert result["analyst_brief"]
