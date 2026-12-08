import asyncio
import base64
import contextlib
import os
import re
import shutil
import stat
import uuid
from typing import Any, Dict, List, Optional

from src.a2a.client import RemoteA2AClient
from src.a2a.protocol import A2AMessage, DataPart, TextPart
from src.config import settings
from src.core.llm import LLMClient
from src.core.worker import WORKER_PROFILES, DebugWorkerAgent
from src.tools.sandbox import SandboxToolClient

from .base import BaseToolClient, ToolDefinition

GITHUB_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
CLONE_TIMEOUT_SECONDS = 60.0


def _validate_github_identifier(value: str, label: str) -> str:
    """Validate a GitHub owner or repository name to prevent path/URL injection."""
    if not value or value in (".", "..") or not GITHUB_IDENTIFIER_RE.match(value):
        raise ValueError(f"Invalid GitHub {label}: '{value}'")
    return value


def _repo_tool_schema(name: str, description: str, task_desc: str) -> ToolDefinition:
    """Build a standard repository delegation ToolDefinition."""
    return ToolDefinition(
        name=name,
        description=description,
        parameters={
            "type": "object",
            "properties": {
                "owner": {
                    "type": "string",
                    "description": "The owner of the GitHub repository (e.g., 'octocat').",
                },
                "repo": {
                    "type": "string",
                    "description": "The name of the GitHub repository (e.g., 'hello-world').",
                },
                "task_description": {
                    "type": "string",
                    "description": task_desc,
                },
                "context_files": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of file paths that the sub-agent should focus on.",
                },
            },
            "required": ["owner", "repo", "task_description"],
        },
    )


TOOL_TO_WORKER_ROLE: Dict[str, str] = {
    "invoke_debug_agent": "debugger",
    "invoke_security_agent": "security_auditor",
    "invoke_test_agent": "test_runner",
}


class A2ADebugToolClient(BaseToolClient):
    """
    Agent-to-Agent (A2A) Tool Client.

    Supports both:
    - Local sandboxed delegation to specialized worker profiles
      (debugger, security_auditor, test_runner)
    - Remote delegation to external A2A-compliant JSON-RPC 2.0 agents
    """

    def __init__(self, remote_client: Optional[RemoteA2AClient] = None):
        self.remote_client = remote_client or RemoteA2AClient()

    def get_available_tools(self) -> List[ToolDefinition]:
        return [
            _repo_tool_schema(
                name="invoke_debug_agent",
                description=(
                    "Delegates a specific, complex debugging task to a specialized sub-agent. "
                    "This clones the target repository, profiles/runs code, and returns a detailed report."
                ),
                task_desc=(
                    "A detailed description of the debugging task, including relevant file paths "
                    "and the specific issue to investigate."
                ),
            ),
            _repo_tool_schema(
                name="invoke_security_agent",
                description=(
                    "Delegates a deep security audit of a repository to a specialized Security Auditor "
                    "sub-agent inside an isolated sandbox."
                ),
                task_desc="Security audit scope, target modules, or threat vectors to investigate.",
            ),
            _repo_tool_schema(
                name="invoke_test_agent",
                description=(
                    "Delegates running and diagnosing a repository's test suite and linters to a "
                    "specialized Test Runner sub-agent inside an isolated sandbox."
                ),
                task_desc="Test suite or verification checks to run and diagnose.",
            ),
            ToolDefinition(
                name="call_remote_a2a_agent",
                description=(
                    "Discovers a remote Agent2Agent (A2A) server via /.well-known/agent.json and "
                    "delegates a task over the standard A2A JSON-RPC 2.0 protocol."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "agent_url": {
                            "type": "string",
                            "description": "Base URL of the remote A2A agent (e.g., 'http://127.0.0.1:8080').",
                        },
                        "task_description": {
                            "type": "string",
                            "description": "Instruction or question to send to the remote A2A agent.",
                        },
                        "owner": {
                            "type": "string",
                            "description": "Optional GitHub repository owner context.",
                        },
                        "repo": {
                            "type": "string",
                            "description": "Optional GitHub repository name context.",
                        },
                        "role": {
                            "type": "string",
                            "description": "Optional worker role ('debugger', 'security_auditor', 'test_runner').",
                            "enum": list(WORKER_PROFILES.keys()),
                        },
                    },
                    "required": ["agent_url", "task_description"],
                },
            ),
        ]

    async def call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> str:
        if tool_name in TOOL_TO_WORKER_ROLE:
            return await self._run_sandboxed_worker(
                owner=arguments["owner"],
                repo=arguments["repo"],
                task_description=arguments["task_description"],
                context_files=arguments.get("context_files", []),
                role=TOOL_TO_WORKER_ROLE[tool_name],
            )
        if tool_name == "call_remote_a2a_agent":
            return await self._call_remote_a2a_agent(
                agent_url=arguments["agent_url"],
                task_description=arguments["task_description"],
                owner=arguments.get("owner"),
                repo=arguments.get("repo"),
                role=arguments.get("role"),
            )
        raise ValueError(f"Unknown tool: {tool_name}")

    async def handle_a2a_message(self, message: A2AMessage, context_id: str) -> str:
        """Handle an inbound standard A2A JSON-RPC message by dispatching to the requested worker."""
        text_parts = [p.text for p in message.parts if isinstance(p, TextPart)]
        data_payload: Dict[str, Any] = {}
        for part in message.parts:
            if isinstance(part, DataPart):
                data_payload.update(part.data)

        task_text = "\n".join(text_parts).strip() or "Analyze repository"
        owner = data_payload.get("owner")
        repo = data_payload.get("repo")
        role = data_payload.get("role", "debugger")
        context_files = data_payload.get("context_files", [])

        if not owner or not repo:
            return (
                "Error: A2A worker requests require 'owner' and 'repo' fields in a DataPart "
                "(e.g. {'kind': 'data', 'data': {'owner': 'octocat', 'repo': 'hello-world'}})."
            )
        if role not in WORKER_PROFILES:
            return f"Error: Unsupported worker role '{role}'. Must be one of {list(WORKER_PROFILES)}."

        return await self._run_sandboxed_worker(
            owner=owner,
            repo=repo,
            task_description=task_text,
            context_files=context_files,
            role=role,
        )

    async def _call_remote_a2a_agent(
        self,
        agent_url: str,
        task_description: str,
        owner: Optional[str] = None,
        repo: Optional[str] = None,
        role: Optional[str] = None,
    ) -> str:
        """Discover a remote A2A agent card and send a message/send JSON-RPC request."""
        try:
            card = await self.remote_client.fetch_agent_card(agent_url)
            rpc_url = (
                card.supportedInterfaces[0].url
                if card.supportedInterfaces
                else f"{agent_url.rstrip('/')}/a2a/jsonrpc"
            )
            data: Dict[str, Any] = {}
            if owner:
                data["owner"] = owner
            if repo:
                data["repo"] = repo
            if role:
                data["role"] = role

            task = await self.remote_client.send_message(
                rpc_url=rpc_url,
                text=task_description,
                data=data or None,
            )
            artifact_texts = [
                part.text
                for artifact in task.artifacts
                for part in artifact.parts
                if isinstance(part, TextPart)
            ]
            body = "\n\n".join(artifact_texts) if artifact_texts else (task.status.message or "")
            return (
                f"REMOTE A2A AGENT ({card.name}) [state={task.status.state.value}]:\n"
                f"{body}"
            )
        except Exception as e:
            return f"Error calling remote A2A agent at {agent_url}: {str(e)}"

    async def _run_sandboxed_worker(
        self,
        owner: str,
        repo: str,
        task_description: str,
        context_files: List[str],
        role: str = "debugger",
    ) -> str:
        """Clone repo into a local sandbox, run a specialized DebugWorkerAgent, and clean up."""
        try:
            owner = _validate_github_identifier(owner, "owner")
            repo = _validate_github_identifier(repo, "repo")
        except ValueError as e:
            return f"Error: {e}"

        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
        sandboxes_dir = os.path.join(project_root, ".sandboxes")
        os.makedirs(sandboxes_dir, exist_ok=True)

        sandbox_id = str(uuid.uuid4())[:8]
        sandbox_path = os.path.join(sandboxes_dir, f"{owner}_{repo}_{sandbox_id}")

        print(f"\n[A2A] Preparing to delegate task to '{role}' agent...")
        print(f"[A2A] Repository: {owner}/{repo}")
        print(f"[A2A] Task: {task_description}")

        clone_url = f"https://github.com/{owner}/{repo}.git"
        token = settings.GITHUB_TOKEN

        clone_env = os.environ.copy()
        clone_env["GIT_TERMINAL_PROMPT"] = "0"
        basic_auth = None
        if token:
            basic_auth = base64.b64encode(f"x-access-token:{token}".encode("utf-8")).decode("ascii")
            clone_env["GIT_CONFIG_COUNT"] = "1"
            clone_env["GIT_CONFIG_KEY_0"] = "http.https://github.com/.extraheader"
            clone_env["GIT_CONFIG_VALUE_0"] = f"AUTHORIZATION: basic {basic_auth}"

        print(f"[A2A] Cloning repository to {sandbox_path}...")
        try:
            proc = await asyncio.create_subprocess_exec(
                "git",
                "clone",
                "--depth",
                "1",
                clone_url,
                sandbox_path,
                env=clone_env,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                _, stderr = await asyncio.wait_for(
                    proc.communicate(), timeout=CLONE_TIMEOUT_SECONDS
                )
            except asyncio.TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
                await proc.wait()
                self._cleanup_sandbox(sandbox_path, sandboxes_dir)
                return f"Error cloning repository: timed out after {CLONE_TIMEOUT_SECONDS:.0f}s."

            if proc.returncode != 0:
                err_msg = stderr.decode("utf-8", errors="replace")
                if token:
                    err_msg = err_msg.replace(token, "******")
                if basic_auth:
                    err_msg = err_msg.replace(basic_auth, "******")
                self._cleanup_sandbox(sandbox_path, sandboxes_dir)
                return f"Error cloning repository: {err_msg}"
        except Exception as e:
            self._cleanup_sandbox(sandbox_path, sandboxes_dir)
            return f"Error starting clone process: {str(e)}"

        try:
            llm_client = LLMClient()
            sandbox_client = SandboxToolClient(sandbox_dir=sandbox_path)
            worker_agent = DebugWorkerAgent(
                llm_client=llm_client, tools_clients=[sandbox_client], role=role
            )

            print(f"[A2A] Running autonomous '{role}' worker loop...")
            report = await worker_agent.run_autonomous_loop(
                task_description=task_description, context_files=context_files
            )
            header = {
                "debugger": "DEBUG AGENT REPORT",
                "security_auditor": "SECURITY AUDIT REPORT",
                "test_runner": "TEST VERIFICATION REPORT",
            }.get(role, "A2A AGENT REPORT")
            return f"{header}:\n{report}"
        finally:
            self._cleanup_sandbox(sandbox_path, sandboxes_dir)

    def _cleanup_sandbox(self, sandbox_path: str, sandboxes_dir: str) -> None:
        """Clean up the sandbox directory to avoid disk bloat."""
        print(f"[A2A] Cleaning up sandbox at {sandbox_path}...")
        try:
            real_root = os.path.abspath(sandboxes_dir)
            real_sandbox = os.path.abspath(sandbox_path)
            if (
                os.path.exists(real_sandbox)
                and os.path.commonpath([real_root, real_sandbox]) == real_root
                and real_sandbox != real_root
            ):

                def handle_remove_readonly(func, path, exc):
                    if func in (os.rmdir, os.remove, os.unlink) and getattr(exc, "errno", None) == 13:
                        os.chmod(path, stat.S_IRWXU | stat.S_IRWXG | stat.S_IRWXO)
                        func(path)
                    else:
                        raise exc

                shutil.rmtree(real_sandbox, onexc=handle_remove_readonly)
        except Exception as e:
            print(f"[A2A] Warning: Failed to clean up sandbox: {e}")
