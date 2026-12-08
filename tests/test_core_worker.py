from unittest.mock import AsyncMock, MagicMock

import pytest

from src.core.worker import WORKER_PROFILES, DebugWorkerAgent
from src.tools.base import ToolDefinition


def test_worker_roles_and_validation():
    """DebugWorkerAgent should accept all defined worker profiles and reject unknown ones."""
    mock_llm = MagicMock()
    for role in WORKER_PROFILES:
        worker = DebugWorkerAgent(llm_client=mock_llm, tools_clients=[], role=role)
        assert worker.role == role

    with pytest.raises(ValueError, match="Unknown worker role"):
        DebugWorkerAgent(llm_client=mock_llm, tools_clients=[], role="nonexistent")


@pytest.mark.asyncio
async def test_worker_autonomous_loop_runs_tools_and_returns_report():
    """DebugWorkerAgent should run tool calls, recover from tool errors, and return final report."""
    mock_sandbox = MagicMock()
    mock_sandbox.get_available_tools.return_value = [
        ToolDefinition(
            name="read_sandbox_file",
            description="Read file",
            parameters={"type": "object", "properties": {"path": {"type": "string"}}},
        )
    ]
    mock_sandbox.call_tool = AsyncMock(side_effect=[PermissionError("Outside sandbox"), "print('ok')"])

    tc1 = MagicMock()
    tc1.id = "tc1"
    tc1.function.name = "read_sandbox_file"
    tc1.function.arguments = '{"path": "../secret"}'

    tc2 = MagicMock()
    tc2.id = "tc2"
    tc2.function.name = "read_sandbox_file"
    tc2.function.arguments = '{"path": "main.py"}'

    resp_tools = MagicMock(content="", tool_calls=[tc1, tc2])
    resp_final = MagicMock(content="Root Cause: verified ok", tool_calls=None)

    mock_llm = MagicMock()
    mock_llm.generate_response = AsyncMock(side_effect=[resp_tools, resp_final])

    worker = DebugWorkerAgent(llm_client=mock_llm, tools_clients=[mock_sandbox], role="security_auditor")
    report = await worker.run_autonomous_loop("Check main.py", ["main.py"])

    assert report == "Root Cause: verified ok"
    assert mock_sandbox.call_tool.await_count == 2
    sent_system_prompt = mock_llm.generate_response.call_args_list[0][0][0][0]["content"]
    assert "Security Auditor" in sent_system_prompt


@pytest.mark.asyncio
async def test_worker_handles_invalid_json_and_max_iterations():
    """Invalid JSON args should return tool error and hitting 8 iterations returns fallback error."""
    mock_sandbox = MagicMock()
    mock_sandbox.get_available_tools.return_value = []

    bad_tc = MagicMock()
    bad_tc.id = "bad"
    bad_tc.function.name = "read_sandbox_file"
    bad_tc.function.arguments = "not-json"

    loop_resp = MagicMock(content="", tool_calls=[bad_tc])
    mock_llm = MagicMock()
    mock_llm.generate_response = AsyncMock(return_value=loop_resp)

    worker = DebugWorkerAgent(llm_client=mock_llm, tools_clients=[mock_sandbox])
    report = await worker.run_autonomous_loop("Loop forever", [])

    assert "exceeded maximum autonomous iterations" in report
    assert mock_llm.generate_response.await_count == 8
