from unittest.mock import AsyncMock, MagicMock

import pytest

from src.core.agent import MAX_HISTORY_MESSAGES, MAX_TOOL_RESULT_WORDS, AIEngineerAgent
from src.tools.base import ToolDefinition


def test_ai_engineer_agent_init():
    mock_llm = MagicMock()
    mock_github = MagicMock()
    agent = AIEngineerAgent(llm_client=mock_llm, tools_clients=[mock_github])
    assert agent.llm is not None
    assert agent.tools_clients is not None
    assert len(agent.tools_clients) == 1
    assert len(agent.messages) == 1
    assert agent.messages[0]["role"] == "system"


def test_build_tools_list():
    """_build_tools_list should convert ToolDefinitions to OpenAI format."""
    mock_llm = MagicMock()
    mock_github = MagicMock()
    agent = AIEngineerAgent(llm_client=mock_llm, tools_clients=[mock_github])

    mock_github.get_available_tools.return_value = [
        ToolDefinition(
            name="test_tool",
            description="A test tool",
            parameters={
                "type": "object",
                "properties": {"arg": {"type": "string"}},
                "required": ["arg"],
            },
        )
    ]

    tools = agent._build_tools_list()
    assert len(tools) == 1
    assert tools[0]["type"] == "function"
    assert tools[0]["function"]["name"] == "test_tool"
    assert tools[0]["function"]["description"] == "A test tool"
    assert tools[0]["function"]["parameters"]["type"] == "object"
    assert "arg" in tools[0]["function"]["parameters"]["properties"]
    assert "arg" in tools[0]["function"]["parameters"]["required"]


def test_build_tools_list_empty():
    """Empty tool list should return empty list."""
    mock_llm = MagicMock()
    mock_github = MagicMock()
    agent = AIEngineerAgent(llm_client=mock_llm, tools_clients=[mock_github])
    mock_github.get_available_tools.return_value = []
    assert agent._build_tools_list() == []


def test_truncate_result_short():
    """Short results should not be truncated."""
    mock_llm = MagicMock()
    mock_github = MagicMock()
    agent = AIEngineerAgent(llm_client=mock_llm, tools_clients=[mock_github])
    text = "short text"
    assert agent._truncate_result(text) == text


def test_truncate_result_long():
    """Long results should be truncated with a message."""
    mock_llm = MagicMock()
    mock_github = MagicMock()
    agent = AIEngineerAgent(llm_client=mock_llm, tools_clients=[mock_github])
    text = "word " * (MAX_TOOL_RESULT_WORDS + 100)
    result = agent._truncate_result(text)
    assert len(result.split()) < len(text.split())
    assert "TRUNCATED" in result
    assert "100 words" in result


def test_response_to_dict_no_tool_calls():
    """Response without tool calls should only have role and content."""
    mock_llm = MagicMock()
    mock_github = MagicMock()
    agent = AIEngineerAgent(llm_client=mock_llm, tools_clients=[mock_github])
    response = MagicMock()
    response.content = "Hello world"
    response.tool_calls = None

    result = agent._response_to_dict(response)
    assert result == {"role": "assistant", "content": "Hello world"}
    assert "tool_calls" not in result


def test_response_to_dict_with_tool_calls():
    """Response with tool calls should be properly serialized."""
    mock_llm = MagicMock()
    mock_github = MagicMock()
    agent = AIEngineerAgent(llm_client=mock_llm, tools_clients=[mock_github])

    mock_tc = MagicMock()
    mock_tc.id = "call_123"
    mock_tc.function.name = "search"
    mock_tc.function.arguments = '{"query": "test"}'

    response = MagicMock()
    response.content = None
    response.tool_calls = [mock_tc]

    result = agent._response_to_dict(response)
    assert result["role"] == "assistant"
    assert result["content"] == ""
    assert len(result["tool_calls"]) == 1
    assert result["tool_calls"][0]["id"] == "call_123"
    assert result["tool_calls"][0]["type"] == "function"
    assert result["tool_calls"][0]["function"]["name"] == "search"
    assert result["tool_calls"][0]["function"]["arguments"] == '{"query": "test"}'


@pytest.mark.asyncio
async def test_process_user_query_retains_history_and_resets():
    """Multi-turn queries should retain prior messages until reset_history is called."""
    mock_llm = MagicMock()
    resp1 = MagicMock(content="First answer", tool_calls=None)
    resp2 = MagicMock(content="Second answer", tool_calls=None)
    mock_llm.generate_response = AsyncMock(side_effect=[resp1, resp2])

    agent = AIEngineerAgent(llm_client=mock_llm, tools_clients=[])

    await agent.process_user_query("First question")
    await agent.process_user_query("Follow-up question")

    # Second call should have received system + user1 + assistant1 + user2
    second_call_messages = mock_llm.generate_response.call_args_list[1][0][0]
    roles = [m["role"] for m in second_call_messages]
    assert roles == ["system", "user", "assistant", "user"]
    assert second_call_messages[1]["content"] == "First question"
    assert second_call_messages[2]["content"] == "First answer"
    assert second_call_messages[3]["content"] == "Follow-up question"
    assert [m["role"] for m in agent.messages] == ["system", "user", "assistant", "user", "assistant"]

    agent.reset_history()
    assert len(agent.messages) == 1
    assert agent.messages[0]["role"] == "system"


@pytest.mark.asyncio
async def test_process_user_query_executes_tools_and_handles_bad_json():
    """Tool calls should execute and malformed JSON arguments should return an error tool message."""
    mock_client = MagicMock()
    mock_client.get_available_tools.return_value = [
        ToolDefinition(name="ping", description="Ping", parameters={"type": "object", "properties": {}})
    ]
    mock_client.call_tool = AsyncMock(return_value="pong")

    bad_tc = MagicMock()
    bad_tc.id = "tc_bad"
    bad_tc.function.name = "ping"
    bad_tc.function.arguments = "{invalid"

    good_tc = MagicMock()
    good_tc.id = "tc_good"
    good_tc.function.name = "ping"
    good_tc.function.arguments = "{}"

    tool_resp = MagicMock(content="", tool_calls=[bad_tc, good_tc])
    final_resp = MagicMock(content="All done", tool_calls=None)

    mock_llm = MagicMock()
    mock_llm.generate_response = AsyncMock(side_effect=[tool_resp, final_resp])

    agent = AIEngineerAgent(llm_client=mock_llm, tools_clients=[mock_client])
    await agent.process_user_query("Run ping")

    mock_client.call_tool.assert_awaited_once_with("ping", {})
    assert any(m.get("role") == "tool" and "Invalid JSON" in m.get("content", "") for m in agent.messages)
    assert any(m.get("role") == "tool" and m.get("content") == "pong" for m in agent.messages)


def test_trim_history_preserves_system_and_turn_boundaries():
    """History trimming should drop oldest complete user turns without orphaning messages."""
    agent = AIEngineerAgent(llm_client=MagicMock(), tools_clients=[])
    messages = [{"role": "system", "content": "sys"}]
    for i in range(MAX_HISTORY_MESSAGES):
        messages.append({"role": "user", "content": f"u{i}"})
        messages.append({"role": "assistant", "content": f"a{i}"})

    trimmed = agent._trim_history(messages)
    assert len(trimmed) <= MAX_HISTORY_MESSAGES
    assert trimmed[0]["role"] == "system"
    assert trimmed[1]["role"] == "user"
