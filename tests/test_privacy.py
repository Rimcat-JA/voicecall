"""情報保護: 固有のテスト文・トークンが、ログ・保存設定・作業ディレクトリに残らないこと。

実際に `python -m server` を子プロセスとして起動する (ローカル起動の経路そのもの)。
"""

from __future__ import annotations

import os
import time
import uuid
from pathlib import Path

from client.audio import DeviceKey, MemoryBackend, Player
from client.config import AppConfig
from client.launcher import PROJECT_ROOT, LocalServer
from client.session import SessionController
from client.transports import ThreadedTransport
from tests.conftest import free_port, make_wav
from tests.test_launcher import port_listening

HP = DeviceKey("MME", "Headphones", 2)


def _scan(paths, needles, since):
    hits = []
    for root in paths:
        for p in Path(root).rglob("*"):
            if not p.is_file() or ".venv" in p.parts or "__pycache__" in p.parts or ".git" in p.parts:
                continue
            try:
                if p.stat().st_mtime < since:
                    continue
                data = p.read_bytes()
            except OSError:
                continue
            for n in needles:
                if n.encode("utf-8") in data:
                    hits.append((str(p), n[:6]))
    return hits


def test_no_text_or_token_left_behind(tmp_path, monkeypatch):
    since = time.time() - 1
    marker = f"固有テスト文{uuid.uuid4().hex[:8]}"
    transcript_marker = f"固有書き起こし{uuid.uuid4().hex[:8]}"
    monkeypatch.setenv("VOICECALL_CONFIG_DIR", str(tmp_path / "cfg"))
    port = free_port()
    log_path = tmp_path / "cfg" / "server.log"
    srv = LocalServer("fake", extra_args=["--port", str(port), "--log-level", "DEBUG"], log_path=log_path)
    token = srv.start()
    try:
        player = Player(MemoryBackend())
        player.set_devices(HP, None)
        deadline = time.time() + 30
        while not port_listening(port):  # 子プロセスの起動を待ってから 1 回だけ接続する
            assert time.time() < deadline, "server did not start: " + log_path.read_text("utf-8", "replace")[-500:]
            time.sleep(0.1)
        tr = ThreadedTransport(f"ws://127.0.0.1:{port}/v1/session", token)
        ctl = SessionController(tr, player)
        tr.handler = ctl
        ctl.connect()
        t0 = time.time()
        while not ctl.ready:
            tr.poll(0.01)
            assert time.time() - t0 < 10, ctl.last_error

        def run_until(cond):
            t0 = time.time()
            while not cond():
                tr.poll(0.002)
                if player._stream is not None:
                    player._stream.pump()
                ctl.tick()
                assert time.time() - t0 < 10

        # 通常時
        ctl.submit(marker)
        run_until(lambda: ctl.active is None and not ctl.queue and player.is_idle())
        # エラー時: 壊れた登録と、不正な発話
        ctl.register(make_wav(4.0), transcript_marker)
        run_until(lambda: not ctl.registering)
        tr.send_text('{"type":"speak","id":"bad","voice_id":"bad","text":"' + marker + '"}')
        tr.poll(0.3)
        tr.close()
        tr.poll(0.3)
        AppConfig().save()
    finally:
        srv.stop()

    assert log_path.exists() and "speak id=" in log_path.read_text(encoding="utf-8", errors="replace")
    hits = _scan([tmp_path, PROJECT_ROOT], [marker, transcript_marker, token], since)
    assert hits == [], f"機密が残っている: {hits}"
    assert os.environ.get("VOICECALL_TOKEN") != token
