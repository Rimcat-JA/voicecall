"""ローカル起動: 推論サーバーを子プロセスとして起動し、一時トークンを環境変数で渡す。

終了時は自分が起動した子プロセスだけを止める。サーバーのログ (所要時間・文字数・エラーコードのみ)
は設定フォルダーの server.log に書く。
"""

from __future__ import annotations

import os
import secrets
import subprocess
import sys
from pathlib import Path

from shared.protocol import TOKEN_ENV

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class LocalServer:
    def __init__(self, engine: str, python: str = "", extra_args: list[str] | None = None, log_path: Path | None = None):
        self.engine = engine
        self.python = python or sys.executable
        self.extra_args = list(extra_args or [])
        self.log_path = log_path
        self.proc: subprocess.Popen | None = None

    def start(self) -> str:
        self.stop()
        token = secrets.token_urlsafe(32)
        env = os.environ.copy()
        env[TOKEN_ENV] = token
        env["PYTHONUNBUFFERED"] = "1"
        out = subprocess.DEVNULL
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            out = open(self.log_path, "ab")  # noqa: SIM115 - 子プロセスに渡して閉じる
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            self.proc = subprocess.Popen(
                [self.python, "-m", "server", "--engine", self.engine, "--parent-pid", str(os.getpid()), *self.extra_args],
                cwd=PROJECT_ROOT,
                env=env,
                stdin=subprocess.DEVNULL,  # 親が落ちたら子は --parent-pid の監視で自分から終了する
                stdout=out,
                stderr=subprocess.STDOUT,
                creationflags=flags,
            )
        finally:
            if out is not subprocess.DEVNULL:
                out.close()
        return token

    def exit_code(self) -> int | None:
        return None if self.proc is None else self.proc.poll()

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def stop(self) -> None:
        p, self.proc = self.proc, None
        if p is None or p.poll() is not None:
            return
        p.terminate()
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait(timeout=5)
