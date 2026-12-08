import os

import pytest

from src.tools.sandbox import SandboxToolClient


@pytest.mark.asyncio
async def test_sandbox_write_read_list(tmp_path):
    """Basic file write, read, and directory listing should work inside the sandbox."""
    client = SandboxToolClient(sandbox_dir=str(tmp_path))

    write_res = await client.call_tool(
        "write_sandbox_file", {"path": "sub/hello.txt", "content": "hello sandbox"}
    )
    assert "Successfully wrote" in write_res

    read_res = await client.call_tool("read_sandbox_file", {"path": "sub/hello.txt"})
    assert read_res == "hello sandbox"

    list_res = await client.call_tool("list_sandbox_dir", {"path": "."})
    assert "sub/" in list_res


@pytest.mark.asyncio
async def test_sandbox_blocks_parent_and_sibling_traversal(tmp_path):
    """Path traversal via '..' or sibling directory prefix must raise PermissionError."""
    sandbox = tmp_path / "box"
    sandbox.mkdir()
    sibling = tmp_path / "box_secret"
    sibling.mkdir()
    (sibling / "secret.txt").write_text("top secret", encoding="utf-8")

    client = SandboxToolClient(sandbox_dir=str(sandbox))

    with pytest.raises(PermissionError):
        await client.call_tool("read_sandbox_file", {"path": "../box_secret/secret.txt"})

    with pytest.raises(PermissionError):
        await client.call_tool("write_sandbox_file", {"path": "/etc/passwd", "content": "x"})


@pytest.mark.asyncio
async def test_sandbox_blocks_symlink_escape(tmp_path):
    """Symlinks pointing outside the sandbox must be blocked."""
    sandbox = tmp_path / "box"
    sandbox.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("sensitive", encoding="utf-8")
    os.symlink(outside, sandbox / "escape_link")

    client = SandboxToolClient(sandbox_dir=str(sandbox))
    with pytest.raises(PermissionError):
        await client.call_tool("read_sandbox_file", {"path": "escape_link"})


@pytest.mark.asyncio
async def test_sandbox_command_scrubs_secrets_and_enforces_timeout(tmp_path, monkeypatch):
    """Subprocesses must not inherit API tokens and must time out cleanly."""
    monkeypatch.setenv("GITHUB_PERSONAL_ACCESS_TOKEN", "ghp_secret_value")
    monkeypatch.setenv("API_KEY", "sk_secret_value")

    client = SandboxToolClient(sandbox_dir=str(tmp_path), command_timeout=0.5)

    env_out = await client.call_tool(
        "run_sandbox_command",
        {
            "command": 'python3 -c "import os; print(os.getenv(\'GITHUB_PERSONAL_ACCESS_TOKEN\'), os.getenv(\'API_KEY\'))"'
        },
    )
    assert "ghp_secret_value" not in env_out
    assert "sk_secret_value" not in env_out
    assert "None None" in env_out

    timeout_out = await client.call_tool(
        "run_sandbox_command",
        {"command": 'python3 -c "import time; time.sleep(5)"'},
    )
    assert "timed out" in timeout_out.lower()
