"""Shared base class and utilities for LLM tool-calling agents."""

from typing import List, Optional

from src.tools.base import BaseToolClient

# Maximum words to keep from a single tool result to prevent context overflow
MAX_TOOL_RESULT_WORDS = 8000


class BaseAgent:
    """Base class providing tool formatting, dispatch, truncation, and serialization."""

    def __init__(self, llm_client, tools_clients: Optional[List[BaseToolClient]] = None):
        self.llm = llm_client
        self.tools_clients = tools_clients or []

    def _build_tools_list(self) -> list:
        """Convert tool definitions to OpenAI function-calling format."""
        openai_tools = []
        for client in self.tools_clients:
            for tool in client.get_available_tools():
                openai_tools.append(
                    {
                        "type": "function",
                        "function": {
                            "name": tool.name,
                            "description": tool.description,
                            "parameters": tool.parameters,
                        },
                    }
                )
        return openai_tools

    async def _dispatch_tool_call(self, tool_name: str, tool_args: dict) -> str:
        """Find the client owning tool_name and execute it safely."""
        for client in self.tools_clients:
            try:
                tools = client.get_available_tools()
                if any(t.name == tool_name for t in tools):
                    return await client.call_tool(tool_name, tool_args)
            except Exception as e:
                return f"Error executing tool {tool_name} on {type(client).__name__}: {str(e)}"
        return f"Error: Tool {tool_name} not found in any registered clients."

    def _truncate_result(self, text: str, max_words: int = MAX_TOOL_RESULT_WORDS) -> str:
        """Truncate long tool results by word count to prevent context window overflow."""
        words = text.split()
        if len(words) <= max_words:
            return text

        half = max_words // 2
        return (
            " ".join(words[:half])
            + f"\n\n... [TRUNCATED {len(words) - max_words} words] ...\n\n"
            + " ".join(words[-half:])
        )

    def _response_to_dict(self, response) -> dict:
        """Convert the LLM response object to a serializable dict for the message history.

        Some providers return SDK objects that do not serialize cleanly when appended
        to the messages list for subsequent API calls.
        """
        msg = {
            "role": "assistant",
            "content": getattr(response, "content", None) or "",
        }
        if getattr(response, "tool_calls", None):
            msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in response.tool_calls
            ]
        return msg
