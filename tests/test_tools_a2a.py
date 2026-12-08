"""Unit tests for the A2A (Agent-to-Agent) Debug Tool Client."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.a2a.client import RemoteA2AClient
from src.a2a.protocol import A2AMessage, DataPart, TextPart
from src.a2a.server import A2AServer
from src.tools.a2a import A2ADebugToolClient
from tests.test_a2a_protocol import A2AInProcessTransport


@pytest.mark.asyncio
async def test_a2a_client_get_tools():
    """Verify that get_available_tools returns all specialized and remote A2A tools."""
    client = A2ADebugToolClient()
    tools = client.get_available_tools()
    tool_names = [t.name for t in tools]
    assert tool_names == [
        "invoke_debug_agent",
        "invoke_security_agent",
        "invoke_test_agent",
        "call_remote_a2a_agent",
    ]
    assert "owner" in tools[0].parameters["required"]
    assert "repo" in tools[0].parameters["required"]
    assert "task_description" in tools[0].parameters["required"]


@pytest.mark.asyncio
async def test_a2a_client_unknown_tool():
    """Verify that calling an unknown tool raises ValueError."""
    client = A2ADebugToolClient()
    with pytest.raises(ValueError, match="Unknown tool"):
        await client.call_tool("unknown", {})


@pytest.mark.asyncio
async def test_a2a_client_rejects_invalid_owner_or_repo():
    """Invalid owner/repo identifiers must be rejected before running git clone."""
    client = A2ADebugToolClient()
    res = await client.call_tool(
        "invoke_debug_agent",
        {"owner": "../evil", "repo": "repo", "task_description": "test"},
    )
    assert "Invalid GitHub owner" in res


@pytest.mark.asyncio
async def test_a2a_client_call_tool_success(monkeypatch):
    """Verify that call_tool successfully executes and handles git cloning/worker loops."""
    monkeypatch.setenv("GITHUB_PERSONAL_ACCESS_TOKEN", "ghp_secret_123")
    client = A2ADebugToolClient()

    mock_proc = AsyncMock()
    mock_proc.returncode = 0
    mock_proc.communicate.return_value = (b"", b"")

    mock_response = MagicMock()
    mock_response.tool_calls = []
    mock_response.content = "Solved the bug in main.py"

    with (
        patch("asyncio.create_subprocess_exec", return_value=mock_proc) as mock_clone,
        patch("src.tools.a2a.LLMClient") as mock_llm_class,
        patch("os.makedirs"),
        patch("shutil.rmtree"),
        patch("os.path.exists", return_value=True),
    ):
        mock_llm_instance = MagicMock()
        mock_llm_instance.generate_response = AsyncMock(return_value=mock_response)
        mock_llm_class.return_value = mock_llm_instance

        result = await client.call_tool(
            "invoke_debug_agent",
            {"owner": "octocat", "repo": "hello-world", "task_description": "Fix memory leak"},
        )

        assert "DEBUG AGENT REPORT" in result
        assert "Solved the bug in main.py" in result

        mock_clone.assert_called_once()
        args, kwargs = mock_clone.call_args
        assert args[0] == "git"
        assert args[1] == "clone"
        assert args[4] == "https://github.com/octocat/hello-world.git"
        assert "ghp_secret_123" not in args[4]
        assert kwargs["env"]["GIT_TERMINAL_PROMPT"] == "0"
        assert kwargs["env"]["GIT_CONFIG_KEY_0"] == "http.https://github.com/.extraheader"


@pytest.mark.asyncio
async def test_a2a_specialized_security_and_test_workers():
    """invoke_security_agent and invoke_test_agent should dispatch to matching worker roles."""
    client = A2ADebugToolClient()

    with patch.object(
        client, "_run_sandboxed_worker", new=AsyncMock(side_effect=["SEC OK", "TEST OK"])
    ) as mock_worker:
        sec_res = await client.call_tool(
            "invoke_security_agent",
            {"owner": "octocat", "repo": "hello-world", "task_description": "Scan auth"},
        )
        test_res = await client.call_tool(
            "invoke_test_agent",
            {"owner": "octocat", "repo": "hello-world", "task_description": "Run pytest"},
        )

    assert sec_res == "SEC OK"
    assert test_res == "TEST OK"
    assert mock_worker.call_args_list[0].kwargs["role"] == "security_auditor"
    assert mock_worker.call_args_list[1].kwargs["role"] == "test_runner"


@pytest.mark.asyncio
async def test_a2a_handle_message_and_remote_agent_roundtrip():
    """call_remote_a2a_agent should discover and call an A2AServer backed by handle_a2a_message."""
    server_client = A2ADebugToolClient()
    server = A2AServer(task_handler=server_client.handle_a2a_message, host="127.0.0.1", port=8080)
    caller_client = A2ADebugToolClient(
        remote_client=RemoteA2AClient(transport=A2AInProcessTransport(server))
    )

    with patch.object(
        server_client,
        "_run_sandboxed_worker",
        new=AsyncMock(return_value="SECURITY AUDIT REPORT:\nNo issues"),
    ):
        try:
            res = await caller_client.call_tool(
                "call_remote_a2a_agent",
                {
                    "agent_url": server.base_url,
                    "task_description": "Audit repo",
                    "owner": "octocat",
                    "repo": "hello-world",
                    "role": "security_auditor",
                },
            )
            assert "REMOTE A2A AGENT (DEBUG AI AGENT)" in res
            assert "state=completed" in res
            assert "No issues" in res
        finally:
            await server.stop()


@pytest.mark.asyncio
async def test_a2a_handle_message_requires_owner_and_repo():
    """Inbound A2A messages missing owner/repo in DataPart should return a clear error."""
    client = A2ADebugToolClient()
    msg = A2AMessage(role="user", parts=[TextPart(text="Audit"), DataPart(data={"role": "debugger"})])
    res = await client.handle_a2a_message(msg, "ctx-1")
    assert "require 'owner' and 'repo'" in res


@pytest.mark.asyncio
async def test_a2a_client_clone_timeout(monkeypatch):
    """Clone timeouts should kill the process and return a readable error."""
    monkeypatch.delenv("GITHUB_PERSONAL_ACCESS_TOKEN", raising=False)
    client = A2ADebugToolClient()

    mock_proc = MagicMock()
    mock_proc.kill = MagicMock()
    mock_proc.wait = AsyncMock()
    mock_proc.communicate = AsyncMock(side_effect=asyncio.TimeoutError)

    with (
        patch("asyncio.create_subprocess_exec", return_value=mock_proc),
        patch("os.makedirs"),
    ):
        result = await client.call_tool(
            "invoke_debug_agent",
            {"owner": "octocat", "repo": "hello-world", "task_description": "Fix bug"},
        )

    assert "timed out" in result.lower()
    mock_proc.kill.assert_called_once()
