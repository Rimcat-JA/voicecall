"""SessionController 用の通信路。

- QtTransport: GUI 用。QWebSocket のシグナルは GUI スレッドで届く。
- ThreadedTransport: テストとベンチマーク用。websockets の同期クライアントを受信スレッドで動かし、
  poll() を呼んだスレッドでハンドラーに配送する (コントローラーを単一スレッドに保つ)。

どちらもトークンは Authorization ヘッダーでのみ送り、URL やログには含めない。
"""

from __future__ import annotations

import queue
import threading
from typing import Any

from shared.protocol import MAX_REGISTER_FRAME


class ThreadedTransport:
    def __init__(self, url: str, token: str, handler: Any = None):
        self.url = url
        self._token = token
        self.handler = handler
        self._events: queue.Queue = queue.Queue()
        self._conn = None
        self._thread: threading.Thread | None = None
        self._closing = False

    def open(self) -> None:
        self._closing = False
        self._thread = threading.Thread(target=self._run, name="ws-recv", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        from websockets.exceptions import ConnectionClosed, InvalidStatus
        from websockets.sync.client import connect

        try:
            with connect(
                self.url,
                additional_headers={"Authorization": f"Bearer {self._token}"},
                max_size=MAX_REGISTER_FRAME + 4096,
                open_timeout=10,
                compression=None,
            ) as conn:
                self._conn = conn
                self._events.put(("open", None))
                try:
                    for msg in conn:
                        self._events.put(("binary" if isinstance(msg, bytes) else "text", msg))
                except (ConnectionClosed, OSError):
                    pass
        except InvalidStatus as e:
            self._events.put(("closed", f"接続を拒否されました (HTTP {e.response.status_code})"))
            return
        except (OSError, TimeoutError) as e:
            self._events.put(("closed", f"接続できません ({type(e).__name__})"))
            return
        self._events.put(("closed", "" if self._closing else "サーバーとの接続が切れました"))

    def send_text(self, text: str) -> None:
        conn = self._conn
        if conn is None:
            return
        try:
            conn.send(text)
        except Exception:  # noqa: BLE001 - 切断は受信側の closed イベントで扱う
            pass

    def close(self) -> None:
        self._closing = True
        conn, self._conn = self._conn, None
        if conn is not None:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass

    def poll(self, timeout: float = 0.0) -> int:
        """溜まったイベントをハンドラーへ配送し、配送件数を返す。"""
        n = 0
        block = timeout > 0
        while True:
            try:
                kind, data = self._events.get(block=block, timeout=timeout if block else None)
            except queue.Empty:
                return n
            block = False
            n += 1
            h = self.handler
            if h is None:
                continue
            if kind == "open":
                h.on_open()
            elif kind == "text":
                h.on_text(data)
            elif kind == "binary":
                h.on_binary(data)
            elif kind == "closed":
                h.on_closed(data)

    def inject(self, kind: str, data: Any) -> None:
        """テスト用: 受信イベントを差し込む (遅延フレームの模擬など)。"""
        self._events.put((kind, data))


class QtTransport:
    def __init__(self, url: str, token: str, handler: Any = None):
        from PySide6.QtCore import QObject  # noqa: F401
        from PySide6.QtWebSockets import QWebSocket

        self.url = url
        self._token = token
        self.handler = handler
        self.ws = QWebSocket()  # origin は空 = Origin ヘッダーを送らない
        self.ws.setMaxAllowedIncomingMessageSize(MAX_REGISTER_FRAME + 4096)
        self.ws.connected.connect(lambda: self.handler and self.handler.on_open())
        self.ws.textMessageReceived.connect(lambda s: self.handler and self.handler.on_text(s))
        self.ws.binaryMessageReceived.connect(lambda b: self.handler and self.handler.on_binary(bytes(b)))
        self.ws.disconnected.connect(self._on_disconnected)
        self.ws.errorOccurred.connect(lambda _err: self._on_disconnected())  # 接続失敗は disconnected が来ない場合がある
        self._closing = False
        self._notified = False

    def open(self) -> None:
        from PySide6.QtCore import QUrl
        from PySide6.QtNetwork import QNetworkRequest

        self._closing = False
        self._notified = False
        req = QNetworkRequest(QUrl(self.url))
        req.setRawHeader(b"Authorization", f"Bearer {self._token}".encode("utf-8"))
        self.ws.open(req)

    def send_text(self, text: str) -> None:
        self.ws.sendTextMessage(text)

    def close(self) -> None:
        self._closing = True
        self.ws.abort()

    def _on_disconnected(self) -> None:
        from PySide6.QtNetwork import QAbstractSocket

        if self._notified or self.ws.state() not in (QAbstractSocket.SocketState.UnconnectedState,):
            return
        self._notified = True
        if self.handler:
            reason = "" if self._closing else f"サーバーとの接続が切れました ({self.ws.errorString() or 'closed'})"
            self.handler.on_closed(reason)
