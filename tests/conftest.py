from __future__ import annotations

import io
import os
import secrets
import socket
import threading
import time
import wave

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def make_wav(seconds=5.0, rate=24000, channels=1, width=2, amp=0.3, freq=220.0) -> bytes:
    n = int(seconds * rate)
    t = np.arange(n) / rate
    x = np.clip(amp * np.sin(2 * np.pi * freq * t), -1, 1)
    x = (x * 32767).astype("<i2")
    if channels > 1:
        x = np.repeat(x[:, None], channels, axis=1)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(width)
        w.setframerate(rate)
        w.writeframes(x.tobytes() if width == 2 else (x.astype(np.int32) * 65536).tobytes())
    return buf.getvalue()


@pytest.fixture
def token() -> str:
    return "tok-" + secrets.token_urlsafe(24)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class LiveServer:
    """uvicorn を別スレッドで動かす実サーバー (ループバックのみ)。"""

    def __init__(self, engine, token: str):
        import uvicorn

        from server.app import create_app

        self.engine = engine
        self.port = free_port()
        self.url = f"ws://127.0.0.1:{self.port}/v1/session"
        self.app = create_app(engine, token)
        cfg = uvicorn.Config(self.app, host="127.0.0.1", port=self.port, log_level="warning", access_log=False,
                             ws_max_size=7 * 1024 * 1024)
        self.server = uvicorn.Server(cfg)
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def __enter__(self):
        self.thread.start()
        t0 = time.time()
        while not self.server.started:
            if time.time() - t0 > 10:
                raise RuntimeError("server did not start")
            time.sleep(0.02)
        return self

    def __exit__(self, *exc):
        if getattr(self.engine, "gate", None) is not None:
            self.engine.gate.set()
        self.server.should_exit = True
        self.thread.join(timeout=10)


@pytest.fixture
def fake_engine():
    from server.engines.fake import FakeEngine

    return FakeEngine()


@pytest.fixture
def live_server(fake_engine, token):
    with LiveServer(fake_engine, token) as srv:
        yield srv
