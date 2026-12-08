# DEBUG AI AGENT

**Disclaimer:** This is not an officially supported Google product.

The **DEBUG AI AGENT** is an interactive, multi-agent system built in Python with OpenAI-compatible tool calling (`AsyncOpenAI`), `httpx`, and the **Agent2Agent (A2A) JSON-RPC 2.0 protocol**. It is designed to explore, audit, test, and debug GitHub repositories both interactively via CLI and over standard A2A HTTP endpoints.

Acting as an "Interactive GitHub Auditor," the primary agent (`AIEngineerAgent`) scans repositories over the GitHub REST API, highlights structural and security areas of interest, and delegates deep-dive work to specialized sandboxed workers (`debugger`, `security_auditor`, `test_runner`) or remote A2A agents.

## Key Features

*   **Interactive Multi-Turn Exploration**: Retains conversation history across turns (`clear` / `reset` to start fresh) and uses targeted GitHub API lookups rather than downloading entire codebases upfront.
*   **Standard A2A Protocol (Server & Client)**:
    *   Exposes `GET /.well-known/agent.json` (Agent Card discovery) and `POST /a2a/jsonrpc` (`message/send`, `tasks/get`, `tasks/list`, `tasks/cancel`) when started with `--a2a-server`.
    *   Includes `RemoteA2AClient` and the `call_remote_a2a_agent` tool so the primary agent can discover and delegate tasks to external A2A-compliant agents.
*   **Specialized Sandboxed A2A Workers**:
    *   `invoke_debug_agent`: Root-cause debugging and fix verification.
    *   `invoke_security_agent`: Security vulnerability and secret scanning.
    *   `invoke_test_agent`: Test suite and linter execution/diagnosis.
*   **Sandboxed Execution Guards**: `SandboxToolClient` enforces `realpath`/`commonpath` containment (blocking path traversal and symlink escapes), strips host API keys/tokens from subprocess environments, and enforces execution timeouts.
*   **Flexible AI Provider Configurations**: Supports OpenAI (and custom OpenAI-compatible endpoints), Google Gemini, OpenRouter, HuggingFace Inference, Ollama, and vLLM.
*   **Rapid Development**: Uses `uv` for environment resolution and dependency management.

## Getting Started

### Prerequisites

*   **Python 3.12+**
*   **uv**: The modern Python package installer and resolver.
    ```bash
    curl -LsSf https://astral.sh/uv/install.sh | sh
    ```
*   **git**: Required by `A2ADebugToolClient` when delegating sandboxed repository tasks.

### Installation

1. Clone and change directories into the project root.
2. Copy `.env.example` to `.env` and fill in `GITHUB_PERSONAL_ACCESS_TOKEN` plus credentials for your chosen `LLM_PROVIDER` (or run Ollama/vLLM locally):
    ```bash
    cp .env.example .env
    ```
3. Start the interactive CLI:
    ```bash
    ./run.sh
    ```
4. Or start the standard A2A HTTP/JSON-RPC server:
    ```bash
    ./run.sh --a2a-server --host 127.0.0.1 --port 8080
    ```

During an interactive CLI session, type `clear` or `reset` to clear conversation history, or `quit`/`exit` to leave.

## Project Structure

The codebase is organized in `src/`:

*   **`src/main.py`**: Entry point supporting interactive CLI mode and `--a2a-server` mode.
*   **`src/a2a/`**: Standard Agent2Agent (A2A) protocol package.
    *   `protocol.py`: Pydantic models for `AgentCard`, `A2AMessage`, `A2ATask`, `Artifact`, and JSON-RPC 2.0 envelopes.
    *   `server.py`: Asyncio HTTP/JSON-RPC 2.0 server serving `/.well-known/agent.json` and `/a2a/jsonrpc`.
    *   `client.py`: `RemoteA2AClient` for discovering remote Agent Cards and invoking `message/send` / `tasks/get` / `tasks/list` / `tasks/cancel`.
*   **`src/cli/menu.py`**: Interactive provider and model configuration menu.
*   **`src/config/settings.py`**: Environment-backed configuration settings via `python-dotenv`.
*   **`src/core/`**:
    *   `base.py`: Shared `BaseAgent` providing tool schema formatting, safe tool dispatch, output truncation, and message serialization.
    *   `agent.py`: `AIEngineerAgent`, the primary interactive auditor with bounded multi-turn history.
    *   `llm.py`: `LLMClient` wrapping `AsyncOpenAI` across supported cloud and local providers.
    *   `worker.py`: `DebugWorkerAgent` supporting `debugger`, `security_auditor`, and `test_runner` worker profiles inside a sandbox.
*   **`src/tools/`**:
    *   `base.py`: `BaseToolClient` and `ToolDefinition` abstractions.
    *   `github.py`: Pure-Python `GitHubClient` using `httpx` for repository search, file inspection, issues, and commits.
    *   `a2a.py`: `A2ADebugToolClient` exposing local specialized A2A workers (`invoke_debug_agent`, `invoke_security_agent`, `invoke_test_agent`) and remote A2A delegation (`call_remote_a2a_agent`).
    *   `sandbox.py`: `SandboxToolClient` providing path-restricted filesystem access and timeout/env-sanitized command execution.

## Testing & Linting

Run the test suite and linter with:

```bash
./test.sh -v
uv run ruff check src tests
```

## License

This project is licensed under the Apache 2.0 License (see `pyproject.toml`).
