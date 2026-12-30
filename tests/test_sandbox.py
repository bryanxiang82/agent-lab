"""The run_python sandbox (agent/sandbox.py), with Docker replaced by a fake runner."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.sandbox import RUNNER, build_command, docker_path, run_python, sandbox_tools


@pytest.fixture(autouse=True)
def plain_docker(monkeypatch):
    """Independent of the caller's shell (e.g. AGENT_LAB_SANDBOX_DOCKER="wsl docker")."""
    monkeypatch.setenv("AGENT_LAB_SANDBOX_DOCKER", "docker")


def run_runner(code: str) -> str:
    """The notebook-style runner, locally (it is plain Python)."""
    return subprocess.run([sys.executable, "-c", RUNNER], input=code, capture_output=True, text=True).stdout


def test_runner_prints_a_final_expression_like_a_notebook():
    assert run_runner("import statistics\nd = [1, 2, 3]\nstatistics.mean(d), max(d)") == "(2, 3)\n"
    assert run_runner("x = 5\nprint(x)") == "5\n"         # print(...) returns None: no extra line
    assert run_runner("for i in range(2):\n    print(i)") == "0\n1\n"


def test_silence_is_reported_instead_of_returned_empty(tmp_path):
    out = run_python("x = 1", runner=fake_runner(), output_root=tmp_path)
    assert "no output" in out


def test_command_has_every_isolation_flag():
    cmd = build_command(["docker"], "box", Path("out"), "agent-lab-sandbox", timeout=20)
    joined = " ".join(cmd)
    for flag in ("--rm", "--network none", "--read-only", "--tmpfs /tmp:size=64m", "--user 65534:65534",
                 "--cap-drop ALL", "--security-opt no-new-privileges", "--memory 256m",
                 "--memory-swap 256m", "--cpus 1", "--pids-limit 64"):
        assert flag in joined
    # A fixed runner; the model's code comes on stdin, never on the command line.
    assert cmd[-7:-1] == ["timeout", "-s", "KILL", "20", "python", "-c"]
    assert cmd[-1] == RUNNER


def test_paths_are_translated_for_docker_in_wsl():
    assert docker_path(Path(r"C:\Work\agent-lab\workspace"), via_wsl=True) == "/mnt/c/Work/agent-lab/workspace"
    cmd = build_command(["wsl", "docker"], "box", Path(r"C:\Work\out"), "img", timeout=5)
    assert "/mnt/c/Work/out:/output:rw" in cmd


def fake_runner(returncode=0, stdout="", stderr="", writes=None, calls=None):
    def run(cmd, **kwargs):
        if calls is not None:
            calls.append((cmd, kwargs))
        if writes and "run" in cmd:
            out = Path(cmd[cmd.index("-v") + 1].rsplit(":/output", 1)[0])
            (out / writes).write_text("png")
        return SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)
    return run


def test_result_shows_exit_code_output_and_files(tmp_path, monkeypatch):
    monkeypatch.setattr("agent.sandbox.ROOT", tmp_path)
    calls = []
    out = run_python("print(42)", runner=fake_runner(stdout="42\n", writes="chart.png", calls=calls),
                     output_root=tmp_path / "sandbox")
    assert out.startswith("exit code 0\nstdout:\n42")
    assert "files: sandbox/" in out and out.endswith("chart.png")
    assert calls[0][1]["input"] == "print(42)"


def test_empty_output_folders_are_removed(tmp_path):
    run_python("pass", runner=fake_runner(), output_root=tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_killed_runs_are_explained_and_long_output_truncated(tmp_path):
    killed = run_python("while True: pass", runner=fake_runner(returncode=137), output_root=tmp_path)
    assert "killed: time limit" in killed
    long = run_python("print('x' * 10000)", runner=fake_runner(stdout="x" * 10000), output_root=tmp_path)
    assert "more characters]" in long and len(long) < 4200


def test_host_side_timeout_kills_the_container(tmp_path):
    calls = []

    def run(cmd, **kwargs):
        calls.append(cmd)
        if "run" in cmd:
            raise subprocess.TimeoutExpired(cmd, 1)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    out = json.loads(run_python("x", runner=run, output_root=tmp_path))
    assert "was stopped" in out["error"]
    assert calls[-1][-2:] == ["kill", calls[0][calls[0].index("--name") + 1]]


def test_tool_only_registered_when_enabled(monkeypatch):
    monkeypatch.delenv("AGENT_LAB_SANDBOX", raising=False)
    assert sandbox_tools() == []
    monkeypatch.setenv("AGENT_LAB_SANDBOX", "docker")
    [tool] = sandbox_tools()
    assert tool.name == "run_python" and tool.untrusted_output and tool.guidance
    assert not tool.requires_approval
    monkeypatch.setenv("AGENT_LAB_SANDBOX_APPROVAL", "1")
    assert sandbox_tools()[0].requires_approval
