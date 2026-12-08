"""Lightweight asyncio HTTP/1.1 + JSON-RPC 2.0 server implementing the A2A protocol."""

import asyncio
import json
from typing import Awaitable, Callable, Dict, Optional
from uuid import uuid4

from pydantic import ValidationError

from .protocol import (
    A2AMessage,
    A2ATask,
    AgentCapabilities,
    AgentCard,
    AgentInterface,
    AgentSkill,
    Artifact,
    JsonRpcError,
    JsonRpcRequest,
    JsonRpcResponse,
    TaskState,
    TaskStatus,
    TextPart,
    utc_now_iso,
)

# Standard JSON-RPC 2.0 error codes
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603

TaskHandler = Callable[[A2AMessage, str], Awaitable[str]]


def build_default_agent_card(base_url: str) -> AgentCard:
    """Build the default A2A AgentCard describing DEBUG AI AGENT skills."""
    rpc_url = f"{base_url.rstrip('/')}/a2a/jsonrpc"
    return AgentCard(
        name="DEBUG AI AGENT",
        description=(
            "Interactive GitHub repository auditor and sandboxed multi-agent debugger "
            "supporting root-cause debugging, security audits, and test verification."
        ),
        version="0.1.0",
        supportedInterfaces=[AgentInterface(url=rpc_url, protocolBinding="JSONRPC", protocolVersion="1.0")],
        capabilities=AgentCapabilities(streaming=False, pushNotifications=False, stateTransitionHistory=True),
        skills=[
            AgentSkill(
                id="debug_repository",
                name="Debug Repository",
                description="Clone a GitHub repository into an isolated sandbox, trace bugs, and verify fixes.",
                tags=["debugging", "github", "sandbox"],
                examples=["Debug failing tests in octocat/hello-world"],
            ),
            AgentSkill(
                id="security_audit",
                name="Security Audit",
                description="Inspect a repository for hardcoded secrets, injection vectors, and misconfigurations.",
                tags=["security", "audit", "static-analysis"],
                examples=["Audit auth module in octocat/hello-world for vulnerabilities"],
            ),
            AgentSkill(
                id="run_tests",
                name="Test Verification",
                description="Execute repository test suites and linters inside a sandbox and diagnose failures.",
                tags=["testing", "pytest", "verification"],
                examples=["Run pytest and diagnose failures in octocat/hello-world"],
            ),
        ],
    )


class A2AServer:
    """Asyncio A2A server exposing /.well-known/agent.json and JSON-RPC 2.0 endpoints."""

    def __init__(
        self,
        task_handler: TaskHandler,
        host: str = "127.0.0.1",
        port: int = 8080,
        agent_card: Optional[AgentCard] = None,
    ):
        self.task_handler = task_handler
        self.host = host
        self.port = port
        self._agent_card = agent_card
        self._server: Optional[asyncio.AbstractServer] = None
        self._tasks: Dict[str, A2ATask] = {}
        self._bg_jobs: Dict[str, asyncio.Task] = {}

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def agent_card(self) -> AgentCard:
        if self._agent_card is None:
            self._agent_card = build_default_agent_card(self.base_url)
        return self._agent_card

    async def start(self) -> None:
        """Start listening for incoming HTTP/JSON-RPC connections."""
        self._server = await asyncio.start_server(self._handle_connection, self.host, self.port)
        sockets = self._server.sockets or []
        if sockets:
            sock_addr = sockets[0].getsockname()
            self.host = sock_addr[0]
            self.port = sock_addr[1]
            if self._agent_card is None:
                self._agent_card = build_default_agent_card(self.base_url)

    async def stop(self) -> None:
        """Stop the server and cancel any in-flight background task jobs."""
        for job in list(self._bg_jobs.values()):
            if not job.done():
                job.cancel()
        if self._bg_jobs:
            await asyncio.gather(*self._bg_jobs.values(), return_exceptions=True)
        self._bg_jobs.clear()

        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

    async def serve_forever(self) -> None:
        """Start (if needed) and serve until cancelled."""
        if self._server is None:
            await self.start()
        assert self._server is not None
        async with self._server:
            await self._server.serve_forever()

    async def _handle_connection(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            raw_head = await reader.readuntil(b"\r\n\r\n")
        except (asyncio.IncompleteReadError, asyncio.LimitOverrunError, ConnectionError):
            writer.close()
            return

        head_text = raw_head.decode("utf-8", errors="replace")
        lines = head_text.split("\r\n")
        request_line = lines[0].split()
        if len(request_line) < 2:
            await self._send_http(writer, 400, {"error": "Malformed HTTP request line"})
            return

        method, raw_path = request_line[0].upper(), request_line[1]
        path = raw_path.split("?", 1)[0]

        headers: Dict[str, str] = {}
        for line in lines[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                headers[k.strip().lower()] = v.strip()

        content_length = int(headers.get("content-length", "0") or "0")
        body = b""
        if content_length > 0:
            body = await reader.readexactly(content_length)

        status_code, payload = await self.handle_http_request(method, path, body)
        await self._send_http(writer, status_code, payload)

    async def handle_http_request(
        self, method: str, path: str, body: bytes = b""
    ) -> tuple[int, Dict]:
        """Route an HTTP method/path/body to the AgentCard or JSON-RPC handler."""
        method = method.upper()
        clean_path = path.split("?", 1)[0]

        if method == "GET" and clean_path in (
            "/.well-known/agent.json",
            "/.well-known/agent-card.json",
        ):
            return 200, self.agent_card.model_dump()

        if method == "POST" and clean_path in ("/a2a/jsonrpc", "/"):
            rpc_response = await self._handle_jsonrpc(body)
            return 200, rpc_response.model_dump(exclude_none=True)

        return 404, {"error": f"Not found: {method} {clean_path}"}

    async def _send_http(
        self, writer: asyncio.StreamWriter, status_code: int, payload: Dict
    ) -> None:
        reason = {200: "OK", 400: "Bad Request", 404: "Not Found"}.get(status_code, "Error")
        encoded = json.dumps(payload).encode("utf-8")
        response_head = (
            f"HTTP/1.1 {status_code} {reason}\r\n"
            "Content-Type: application/json\r\n"
            f"Content-Length: {len(encoded)}\r\n"
            "Connection: close\r\n\r\n"
        ).encode("utf-8")
        writer.write(response_head + encoded)
        await writer.drain()
        writer.close()
        await writer.wait_closed()

    async def _handle_jsonrpc(self, raw_body: bytes) -> JsonRpcResponse:
        try:
            data = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            return JsonRpcResponse(error=JsonRpcError(code=PARSE_ERROR, message=f"Parse error: {e}"))

        try:
            req = JsonRpcRequest.model_validate(data)
        except ValidationError as e:
            req_id = data.get("id") if isinstance(data, dict) else None
            return JsonRpcResponse(
                id=req_id,
                error=JsonRpcError(code=INVALID_REQUEST, message="Invalid JSON-RPC request", data=e.errors()),
            )

        handlers = {
            "message/send": self._rpc_message_send,
            "tasks/get": self._rpc_tasks_get,
            "tasks/list": self._rpc_tasks_list,
            "tasks/cancel": self._rpc_tasks_cancel,
        }
        handler = handlers.get(req.method)
        if handler is None:
            return JsonRpcResponse(
                id=req.id,
                error=JsonRpcError(code=METHOD_NOT_FOUND, message=f"Method not found: {req.method}"),
            )

        try:
            result = await handler(req.params)
            return JsonRpcResponse(id=req.id, result=result)
        except ValueError as e:
            return JsonRpcResponse(id=req.id, error=JsonRpcError(code=INVALID_PARAMS, message=str(e)))
        except Exception as e:
            return JsonRpcResponse(id=req.id, error=JsonRpcError(code=INTERNAL_ERROR, message=str(e)))

    async def _rpc_message_send(self, params: Dict) -> Dict:
        raw_message = params.get("message")
        if not isinstance(raw_message, dict):
            raise ValueError("Missing or invalid 'message' object in params.")

        try:
            message = A2AMessage.model_validate(raw_message)
        except ValidationError as e:
            raise ValueError(f"Invalid A2A message: {e}") from e

        context_id = params.get("contextId") or f"ctx-{uuid4().hex[:12]}"
        blocking = bool(params.get("blocking", True))

        task = A2ATask(
            contextId=context_id,
            status=TaskStatus(state=TaskState.WORKING, message="Processing A2A task."),
            history=[message],
        )
        self._tasks[task.taskId] = task

        if blocking:
            await self._execute_task(task, message)
        else:
            job = asyncio.create_task(self._execute_task(task, message))
            self._bg_jobs[task.taskId] = job

        return task.model_dump()

    async def _execute_task(self, task: A2ATask, message: A2AMessage) -> None:
        try:
            output_text = await self.task_handler(message, task.contextId)
            if task.status.state == TaskState.CANCELED:
                return
            reply_msg = A2AMessage(role="agent", parts=[TextPart(text=output_text)])
            task.history.append(reply_msg)
            task.artifacts.append(Artifact(name="agent-report", parts=[TextPart(text=output_text)]))
            task.status = TaskStatus(state=TaskState.COMPLETED, timestamp=utc_now_iso())
        except asyncio.CancelledError:
            task.status = TaskStatus(
                state=TaskState.CANCELED, message="Task cancelled.", timestamp=utc_now_iso()
            )
        except Exception as e:
            task.status = TaskStatus(
                state=TaskState.FAILED, message=str(e), timestamp=utc_now_iso()
            )
        finally:
            self._bg_jobs.pop(task.taskId, None)

    async def _rpc_tasks_get(self, params: Dict) -> Dict:
        task_id = params.get("taskId")
        if not task_id or task_id not in self._tasks:
            raise ValueError(f"Task not found: {task_id}")
        return self._tasks[task_id].model_dump()

    async def _rpc_tasks_list(self, params: Dict) -> Dict:
        context_id = params.get("contextId")
        tasks = [
            t.model_dump()
            for t in self._tasks.values()
            if context_id is None or t.contextId == context_id
        ]
        return {"tasks": tasks}

    async def _rpc_tasks_cancel(self, params: Dict) -> Dict:
        task_id = params.get("taskId")
        if not task_id or task_id not in self._tasks:
            raise ValueError(f"Task not found: {task_id}")
        task = self._tasks[task_id]
        job = self._bg_jobs.get(task_id)
        if job and not job.done():
            job.cancel()
        task.status = TaskStatus(
            state=TaskState.CANCELED, message="Canceled by client.", timestamp=utc_now_iso()
        )
        return task.model_dump()
