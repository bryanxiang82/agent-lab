"""run_python: execute model-written code in a locked-down container.

Enabled with AGENT_LAB_SANDBOX=docker. Every call starts a new container from
the sandbox image (sandbox/Dockerfile) and deletes it afterwards. Each layer
answers a threat:

    --network none                      no data leaves, no internal services reachable
    no host mounts (except /output)     can't read the user's files
    --read-only, --tmpfs /tmp           can't change the image; scratch space only
    --user 65534, --cap-drop ALL,       an unprivileged user with no kernel
      no-new-privileges                   capabilities and no way to gain them
    --memory, --cpus, --pids-limit      no memory, CPU or fork bombs
    timeout (inside), kill (outside)    no infinite loops

The code is passed on stdin, so it never appears in a command line, and runs
like a notebook cell (a final expression is printed). Files the code writes to
/output land in workspace/sandbox/<run id>/ on the host.

Containers share the host kernel; for hostile multi-tenant code, a stronger
boundary (gVisor, Kata or Firecracker micro-VMs, as hosted sandboxes use) is
the next step. This is enough for an agent that writes its own code.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import uuid
from pathlib import Path

from .tools import ToolDef, ToolParam

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_ROOT = ROOT / "workspace" / "sandbox"
MAX_OUTPUT_CHARS = 4000

# Runs the code from stdin like a notebook cell: if the last statement is an
# expression, its value is printed. Models often end with `mean, std` instead of
# print(...); in a plain script that prints nothing, and the model then invents
# the numbers.
RUNNER = (
    "import ast, sys\n"
    "src = sys.stdin.read()\n"
    "tree = ast.parse(src, '<code>', 'exec')\n"
    "last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None\n"
    "env = {'__name__': '__main__'}\n"
    "exec(compile(tree, '<code>', 'exec'), env)\n"
    "if last is not None:\n"
    "    value = eval(compile(ast.Expression(last.value), '<code>', 'eval'), env)\n"
    "    if value is not None:\n"
    "        print(repr(value))\n"
)

GUIDANCE = (
    "For anything beyond simple arithmetic, such as loops, sequences, statistics, dates or "
    "data processing, write Python and run it with run_python instead of working it out "
    "yourself, and print the result. Save charts with matplotlib to /output."
)


def sandbox_enabled() -> bool:
    return os.environ.get("AGENT_LAB_SANDBOX", "").lower() == "docker"


def docker_prefix() -> list[str]:
    """How to call Docker: "docker", or "wsl docker" when Docker runs in WSL."""
    return shlex.split(os.environ.get("AGENT_LAB_SANDBOX_DOCKER", "docker"))


def docker_path(path: Path, via_wsl: bool) -> str:
    """A host path as the Docker daemon sees it (C:\\x -> /mnt/c/x inside WSL)."""
    resolved = str(path.resolve())
    if via_wsl:
        match = re.match(r"^([A-Za-z]):[\\/](.*)$", resolved)
        if match:
            return f"/mnt/{match.group(1).lower()}/" + match.group(2).replace("\\", "/")
    return resolved


def build_command(prefix: list[str], name: str, output_dir: Path | None, image: str, timeout: int,
                  memory: str = "256m", cpus: str = "1", pids: int = 64) -> list[str]:
    cmd = prefix + [
        "run", "--rm", "-i", "--name", name,
        "--network", "none",
        "--read-only", "--tmpfs", "/tmp:size=64m",
        "--user", "65534:65534",
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "--memory", memory, "--memory-swap", memory, "--cpus", cpus, "--pids-limit", str(pids),
    ]
    if output_dir is not None:
        via_wsl = bool(prefix) and Path(prefix[0]).stem.lower() == "wsl"
        cmd += ["-v", f"{docker_path(output_dir, via_wsl)}:/output:rw"]
    # `timeout` inside the container stops runaway code even if the host side hangs.
    return cmd + [image, "timeout", "-s", "KILL", str(timeout), "python", "-c", RUNNER]


def _truncate(text: str) -> str:
    if len(text) <= MAX_OUTPUT_CHARS:
        return text
    return text[:MAX_OUTPUT_CHARS] + f"\n...[{len(text) - MAX_OUTPUT_CHARS} more characters]"


def run_python(code: str, timeout: int = 20, image: str | None = None,
               runner=subprocess.run, output_root: Path = OUTPUT_ROOT) -> str:
    """Run code in a new sandbox container; return exit code, output and files."""
    run_id = uuid.uuid4().hex[:10]
    name = f"agent-lab-sandbox-{run_id}"
    output_dir = output_root / run_id
    output_dir.mkdir(parents=True, exist_ok=True)
    output_dir.chmod(0o777)  # the container's unprivileged user writes here
    prefix = docker_prefix()
    cmd = build_command(prefix, name, output_dir, image or os.environ.get(
        "AGENT_LAB_SANDBOX_IMAGE", "agent-lab-sandbox"), timeout)
    try:
        # Backstop: container start-up time plus the code's own limit.
        proc = runner(cmd, input=code, capture_output=True, text=True, encoding="utf-8",
                      errors="replace", timeout=timeout + 30)
    except subprocess.TimeoutExpired:
        runner(prefix + ["kill", name], capture_output=True, text=True)
        return json.dumps({"error": f"The sandbox did not finish within {timeout + 30} s and was stopped."})
    except FileNotFoundError:
        return json.dumps({"error": "Docker is not available for the sandbox (AGENT_LAB_SANDBOX_DOCKER)."})

    files = sorted(str(p.relative_to(ROOT)).replace("\\", "/") for p in output_dir.iterdir()) \
        if output_dir.exists() else []
    if not files:
        output_dir.rmdir()
    status = {137: f"killed: time limit ({timeout} s) or memory limit reached"}.get(proc.returncode, "")
    parts = [f"exit code {proc.returncode}" + (f" ({status})" if status else "")]
    if proc.stdout.strip():
        parts.append("stdout:\n" + _truncate(proc.stdout.rstrip()))
    if proc.stderr.strip():
        parts.append("stderr:\n" + _truncate(proc.stderr.rstrip()))
    if files:
        parts.append("files: " + ", ".join(files))
    if len(parts) == 1 and proc.returncode == 0:
        # Say so explicitly: with an empty result, models report invented values.
        parts.append("(no output: the code printed nothing; print the values you need)")
    return "\n".join(parts)


def sandbox_tools() -> list[ToolDef]:
    """run_python, if AGENT_LAB_SANDBOX=docker."""
    if not sandbox_enabled():
        return []
    return [ToolDef(
        name="run_python",
        description=(
            "Run Python 3 code in an isolated sandbox: no network, no access to the user's files, "
            "20 seconds, 256 MB. numpy, pandas and matplotlib are installed. Print the results you "
            "need; files saved to /output are returned."
        ),
        params=[ToolParam(name="code", description="Complete Python code to run")],
        func=lambda code: run_python(code),
        # The output can repeat text the code was given, e.g. from a web page.
        untrusted_output=True,
        requires_approval=os.environ.get("AGENT_LAB_SANDBOX_APPROVAL") == "1",
        guidance=GUIDANCE,
    )]
