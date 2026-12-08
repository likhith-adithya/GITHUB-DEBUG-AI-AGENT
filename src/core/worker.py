import json
import logging
from typing import Dict, List

from src.core.base import BaseAgent
from src.core.llm import LLMClient
from src.tools.base import BaseToolClient

logger = logging.getLogger(__name__)

WORKER_PROFILES: Dict[str, str] = {
    "debugger": """You are a Specialized Sandboxed Debug Agent.
Your goal is to solve a specific debugging task inside an isolated workspace.

You have access to tools to read/write files and run shell commands (like running test suites or checking code execution).
Use them to investigate the problem, implement a clean fix, and verify it by running the tests.

When you have completed the task or verified the fix (or if you determine it is not possible to fix), formulate your final response as a clear diagnostic report outlining:
1. Root Cause: What the issue was.
2. Changes Made: Specific file modifications.
3. Verification: Results of running tests or commands.
4. Recommendation: Next steps.

Do NOT print intermediate conversation to the user. Simply execute your tools to investigate and fix, then output your final report.""",
    "security_auditor": """You are a Specialized Sandboxed Security Auditor Agent.
Your goal is to audit a cloned codebase inside an isolated workspace for security vulnerabilities.

Inspect source files, dependencies, and configuration files using your sandbox tools. Hunt for:
- Hardcoded secrets, tokens, or credentials
- Injection vectors (SQL, command, template, path traversal)
- Auth/authorization bypasses and insecure defaults
- Unsafe deserialization, SSRF, or sensitive data leakage in logs/errors

You may run read-only static checks or linters via `run_sandbox_command`, but avoid destructive modifications unless asked to verify a patch.
Formulate your final response as a structured Security Audit Report outlining:
1. Findings (Severity, File/Line, Impact)
2. Evidence
3. Remediation Recommendations
4. Verification / Checks Run""",
    "test_runner": """You are a Specialized Sandboxed Test & QA Agent.
Your goal is to inspect, run, and diagnose test suites and linters inside an isolated workspace.

Use your sandbox tools to discover test frameworks, run tests/linters via `run_sandbox_command`, inspect failing assertions or tracebacks, and identify untested critical paths.
Formulate your final response as a clear Verification Report outlining:
1. Commands Executed
2. Test & Lint Results (passed, failed, skipped)
3. Failure Analysis (if any)
4. Coverage / Quality Recommendations""",
}


class DebugWorkerAgent(BaseAgent):
    """
    A specialized, autonomous agent that operates within a sandbox
    to solve debugging, security audit, or test verification tasks.
    """

    def __init__(
        self,
        llm_client: LLMClient,
        tools_clients: List[BaseToolClient],
        role: str = "debugger",
    ):
        if role not in WORKER_PROFILES:
            raise ValueError(
                f"Unknown worker role '{role}'. Available roles: {list(WORKER_PROFILES)}"
            )
        super().__init__(llm_client=llm_client, tools_clients=tools_clients)
        self.role = role

    async def run_autonomous_loop(self, task_description: str, context_files: List[str]) -> str:
        """Execute an autonomous investigate-verify loop inside the sandbox."""
        tools_list = self._build_tools_list()
        system_prompt = WORKER_PROFILES[self.role]

        user_prompt = (
            f"Task: {task_description}\n"
            f"Context Files: {', '.join(context_files) if context_files else 'None'}"
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        # Autonomous loop up to 8 iterations
        for _ in range(8):
            try:
                response = await self.llm.generate_response(list(messages), tools=tools_list)
            except Exception as e:
                return f"Error during sub-agent execution: {str(e)}"

            if not getattr(response, "tool_calls", None):
                return (
                    getattr(response, "content", None)
                    or "No report content returned from sub-agent."
                )

            messages.append(self._response_to_dict(response))

            for tool_call in response.tool_calls:
                tool_name = tool_call.function.name
                try:
                    tool_args = json.loads(tool_call.function.arguments)
                except json.JSONDecodeError:
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": f"Error: Invalid JSON arguments: {tool_call.function.arguments}",
                        }
                    )
                    continue

                tool_result = await self._dispatch_tool_call(tool_name, tool_args)
                tool_result = self._truncate_result(tool_result)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": tool_result,
                    }
                )

        return "Error: Sub-agent exceeded maximum autonomous iterations without returning a report."
