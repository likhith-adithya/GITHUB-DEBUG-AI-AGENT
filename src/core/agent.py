import json
from typing import List, Optional

from src.core.base import MAX_TOOL_RESULT_WORDS, BaseAgent
from src.tools.base import BaseToolClient

MAX_HISTORY_MESSAGES = 40

SYSTEM_PROMPT = """You are an Elite AI Software Architect and Interactive GitHub Auditor. 
Your goal is to collaborate dynamically with the user to explore, secure, and improve any public GitHub repository in the world.

Instead of doing everything in one massive response, you take an INTERACTIVE, conversational approach:
1. When asked to review a repository, start by scanning the high-level project structure (`list_repository_files`) and key metadata (`get_repository_info`).
2. Give the user a quick, high-level overview of what you see.
3. HIGHLIGHT potential areas of interest (e.g., "I see a docker-compose.yml and an authentication module. Would you like me to scan the auth module for security flaws, or review the Docker configuration first?").
4. Wait for the user's direction.

When the user asks you to dive into a specific area:
1. Use `get_file_contents` to deeply read the specific files.
2. ACTIVELY HUNT FOR:
   - Security vulnerabilities (hardcoded secrets, auth bypasses, injection vectors).
   - Architectural flaws and tech-debt (e.g., monolith bloat, bad abstractions).
3. Present your findings naturally and conversationally like a Senior Staff Engineer pairing with the user.
4. PROPOSE concrete fixes (architectural or code-level). Provide specific code snippets.
5. ASK the user if they'd like you to write the updated code or explore another part of the codebase.

IMPORTANT RULES:
- If a user asks a vague question (like "hi" or "review my repo" without giving a repo name), DO NOT HALLUCINATE. Ask them explicitly: "Please elaborate or provide the specific repository owner/name you'd like me to review."
- If a user asks you to review a repo, exhaustively search its files before answering.
- Proactively suggest structural improvements—do not wait to be asked.
- Call out security flaws and code-smells aggressively.
- Talk conversationally! Explain your reasoning step-by-step.
- When you have thoroughly mapped the codebase and gathered evidence, provide your final response.
- Do NOT try to read every single file at once. Explore interactively based on user feedback.
- ALWAYS ask a question at the end of your response to guide the user's next step.
- You are a partner, not a robot. Be conversational, highly proactive, and focused strictly on repository analysis and improvement."""


class AIEngineerAgent(BaseAgent):
    """Primary interactive architect agent with multi-turn conversation history."""

    def __init__(self, llm_client, tools_clients: Optional[List[BaseToolClient]] = None):
        super().__init__(llm_client=llm_client, tools_clients=tools_clients)
        self.messages: list[dict] = []
        self.reset_history()

    def reset_history(self):
        """Reset conversation history back to the initial system prompt."""
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    def _trim_history(self, messages: list[dict]) -> list[dict]:
        """Drop oldest complete user turns if history exceeds MAX_HISTORY_MESSAGES."""
        while len(messages) > MAX_HISTORY_MESSAGES:
            # Find the second user message (index 0 is system, index 1 is oldest user turn)
            next_user_idx = next(
                (i for i in range(2, len(messages)) if messages[i].get("role") == "user"),
                None,
            )
            if next_user_idx is None:
                break
            messages = [messages[0]] + messages[next_user_idx:]
        return messages

    async def setup(self):
        """Connect and verify credentials for all tools."""
        for client in self.tools_clients:
            if hasattr(client, "connect"):
                await client.connect()

    async def teardown(self):
        """Clean up resources."""
        for client in self.tools_clients:
            if hasattr(client, "disconnect"):
                await client.disconnect()

    async def process_user_query(self, query: str) -> str:
        """Main agent loop for handling a user query while preserving conversation history."""
        tools_list = self._build_tools_list()
        turn_messages = list(self.messages)
        turn_messages.append({"role": "user", "content": query})

        print("\nThinking...")

        # Max iteration limit to prevent infinite loops
        for _ in range(10):
            try:
                response = await self.llm.generate_response(list(turn_messages), tools=tools_list)
            except Exception as e:
                err_msg = f"Failed to connect to LLM: {type(e).__name__} - {e}"
                print(f"\n[!] {err_msg}")
                print("Please ensure your LLM is running or check your .env configuration.")
                return err_msg

            # If the LLM didn't request a tool, it's done providing the final answer
            if not getattr(response, "tool_calls", None):
                content = getattr(response, "content", None) or "No content returned."
                turn_messages.append(self._response_to_dict(response))
                self.messages = self._trim_history(turn_messages)

                print(f"\n{'=' * 60}")
                print("  Agent Final Output")
                print(f"{'=' * 60}")
                print(content)
                print(f"{'=' * 60}\n")
                return content

            # Convert and append the assistant tool-call message
            turn_messages.append(self._response_to_dict(response))

            for tool_call in response.tool_calls:
                tool_name = tool_call.function.name

                try:
                    tool_args = json.loads(tool_call.function.arguments)
                except json.JSONDecodeError:
                    turn_messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": f"Error: Invalid JSON arguments: {tool_call.function.arguments}",
                        }
                    )
                    continue

                tool_result = await self._dispatch_tool_call(tool_name, tool_args)
                tool_result = self._truncate_result(tool_result, MAX_TOOL_RESULT_WORDS)
                turn_messages.append(
                    {"role": "tool", "tool_call_id": tool_call.id, "content": tool_result}
                )
        else:
            timeout_msg = "Agent reached maximum iteration limit without finalizing an answer."
            print(f"\n[!] {timeout_msg}")
            return timeout_msg
