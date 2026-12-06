#!/usr/bin/env python3
"""PTY-safe remote command executor for RunPod Community/Secure Cloud pods via ssh.runpod.io.

Usage:
    python3 scripts/platforms/runpod/exec_pod.py <pod_id> [timeout_sec] <<'EOF'
    nvidia-smi
    EOF
"""

from __future__ import annotations

import base64
import json
import os
import pty
import re
import select
import sys
import time
import urllib.request
import uuid
from pathlib import Path

KEY_PATH = Path.home() / ".runpod" / "ssh" / "runpodctl-ssh-key"


def resolve_pod_ssh_host(pod_id: str) -> str:
    """Resolve `<podHostId>@ssh.runpod.io` from RunPod GraphQL API using ~/.runpod/config.toml."""
    if "@" in pod_id:
        return pod_id
    cfg_txt = (Path.home() / ".runpod" / "config.toml").read_text()
    m = re.search(r"apikey\s*=\s*['\"]([^'\"]+)['\"]", cfg_txt)
    if not m:
        raise RuntimeError("No apikey found in ~/.runpod/config.toml; run `runpodctl doctor` first.")
    api_key = m.group(1)
    q = f'{{ pod(input: {{podId: "{pod_id}"}}) {{ machine {{ podHostId }} }} }}'
    req = urllib.request.Request(
        "https://api.runpod.io/graphql",
        data=json.dumps({"query": q}).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}", "User-Agent": "rv-runpod/1.0"},
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        d = json.loads(resp.read().decode("utf-8"))
    host_id = ((d.get("data") or {}).get("pod") or {}).get("machine", {}).get("podHostId")
    if not host_id:
        raise RuntimeError(f"Could not resolve podHostId for pod {pod_id}: {d}")
    return f"{host_id}@ssh.runpod.io"


def run_remote(pod_id: str, script: str, timeout: int = 300) -> tuple[int, str]:
    host = resolve_pod_ssh_host(pod_id)
    token = uuid.uuid4().hex[:10]
    start_m = f"__RV_BEGIN_{token}__"
    end_m = f"__RV_END_{token}__"
    b64 = base64.b64encode(script.encode("utf-8")).decode("ascii")
    remote_cmd = (
        f"echo {start_m}; "
        f"echo '{b64}' | base64 -d > /tmp/rv_cmd_{token}.sh && "
        f"bash /tmp/rv_cmd_{token}.sh; RC=$?; rm -f /tmp/rv_cmd_{token}.sh; "
        f"echo {end_m}:$RC; exit\n"
    )

    cmd = [
        "ssh", "-tt",
        "-o", "StrictHostKeyChecking=no",
        "-o", "ConnectTimeout=20",
        "-o", "ServerAliveInterval=15",
        "-i", str(KEY_PATH),
        host,
    ]
    pid, fd = pty.fork()
    if pid == 0:
        os.execvp(cmd[0], cmd)

    raw_buf = ""
    sent = False
    t0 = time.time()
    rc = 1
    try:
        while time.time() - t0 < timeout:
            r, _, _ = select.select([fd], [], [], 0.5)
            if r:
                try:
                    chunk = os.read(fd, 8192)
                except OSError:
                    break
                if not chunk:
                    break
                raw_buf += chunk.decode("utf-8", errors="replace")
                if (not sent) and ("root@" in raw_buf or "# " in raw_buf):
                    os.write(fd, remote_cmd.encode("utf-8"))
                    sent = True
                if end_m in raw_buf:
                    m = re.search(rf"{end_m}:(\d+)", raw_buf)
                    if m:
                        rc = int(m.group(1))
                        break
            elif (not sent) and (time.time() - t0 > 5.0):
                os.write(fd, remote_cmd.encode("utf-8"))
                sent = True
    finally:
        try:
            os.close(fd)
        except OSError:
            pass
        try:
            os.waitpid(pid, 0)
        except ChildProcessError:
            pass

    idx_s = raw_buf.rfind(start_m)
    idx_e = raw_buf.find(end_m, idx_s if idx_s >= 0 else 0)
    if idx_s >= 0 and idx_e > idx_s:
        body = raw_buf[idx_s + len(start_m) : idx_e].replace("\r\n", "\n").lstrip("\n")
    else:
        body = raw_buf.replace("\r\n", "\n")
    return rc, body


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: exec_pod.py <pod_id|podHostId@ssh.runpod.io> [timeout_sec]", file=sys.stderr)
        sys.exit(2)
    pod_arg = sys.argv[1]
    timeout_arg = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    rc, out = run_remote(pod_arg, sys.stdin.read(), timeout=timeout_arg)
    print(out, end="")
    sys.exit(rc)
