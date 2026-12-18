"""ローカル起動: クライアントが異常終了しても子のサーバーが残らないこと。"""

from __future__ import annotations

import socket
import subprocess
import sys
import textwrap
import time

from client.launcher import PROJECT_ROOT
from tests.conftest import free_port


def port_listening(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.2)
        return s.connect_ex(("127.0.0.1", port)) == 0


def test_child_exits_when_parent_crashes():
    port = free_port()
    script = textwrap.dedent(f"""
        import os, socket, time
        from client.launcher import LocalServer
        srv = LocalServer("fake", extra_args=["--port", "{port}"])
        srv.start()
        for _ in range(200):
            with socket.socket() as s:
                if s.connect_ex(("127.0.0.1", {port})) == 0:
                    break
            time.sleep(0.05)
        print("up", flush=True)
        os._exit(1)  # stop() を呼ばずに異常終了
    """)
    out = subprocess.run([sys.executable, "-c", script], cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=60)
    assert "up" in out.stdout, out.stderr
    deadline = time.time() + 10
    while port_listening(port):
        assert time.time() < deadline, "親の異常終了後もサーバーが残っている"
        time.sleep(0.1)
