"""Qt 画面: 日本語 IME の確定と Enter、QWebSocket 通信路、メイン画面の結合 (offscreen)。"""

from __future__ import annotations

import time

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QCoreApplication, QEvent, Qt  # noqa: E402
from PySide6.QtGui import QInputMethodEvent, QKeyEvent  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from client.audio import DeviceKey, MemoryBackend, OutputMode, Player  # noqa: E402
from client.config import AppConfig  # noqa: E402
from client.ui import ComposeEdit, MainWindow  # noqa: E402

HP = DeviceKey("MME", "Headphones", 2)
CABLE = DeviceKey("MME", "CABLE Input (VB-Audio Virtual Cable)", 2)


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def key(w, k, mods=Qt.KeyboardModifier.NoModifier, auto=False, text=""):
    ev = QKeyEvent(QEvent.Type.KeyPress, k, mods, text, auto)
    QCoreApplication.sendEvent(w, ev)


def preedit(w, s):
    QCoreApplication.sendEvent(w, QInputMethodEvent(s, []))


def commit(w, s):
    ev = QInputMethodEvent("", [])
    ev.setCommitString(s)
    QCoreApplication.sendEvent(w, ev)


@pytest.fixture
def edit(qapp):
    clock = Clock()
    w = ComposeEdit(clock=clock)
    sent: list[str] = []
    w.submitted.connect(sent.append)
    return w, clock, sent


def test_ime_commit_enter_does_not_send(edit):
    w, clock, sent = edit
    preedit(w, "きょう")
    assert w.composing
    key(w, Qt.Key.Key_Return)  # 変換中の Enter (IME 側の確定)
    commit(w, "今日")  # 確定
    key(w, Qt.Key.Key_Return)  # 確定に使った同じ Enter が遅れて届く環境
    assert sent == [], "変換確定の Enter で送信された"
    assert w.toPlainText() == "今日"
    clock.t += 1.0
    key(w, Qt.Key.Key_Return)  # 次の Enter で 1 件
    assert sent == ["今日"]


def test_mouse_commit_then_enter(edit):
    w, clock, sent = edit
    preedit(w, "だいがく")
    commit(w, "大学")  # 候補をマウスで確定 (キー操作なし)
    clock.t += 0.5
    key(w, Qt.Key.Key_Return)
    assert sent == ["大学"]


def test_autorepeat_and_shift_enter_and_blank(edit):
    w, clock, sent = edit
    key(w, Qt.Key.Key_Return)  # 空文
    w.setPlainText("   \n ")
    key(w, Qt.Key.Key_Return)  # 空白のみ
    assert sent == []
    w.setPlainText("一行目")
    w.moveCursor(w.textCursor().MoveOperation.End)
    key(w, Qt.Key.Key_Return, Qt.KeyboardModifier.ShiftModifier)
    assert sent == [] and w.toPlainText() == "一行目\n"
    key(w, Qt.Key.Key_Return, auto=True)  # 長押しのリピート
    assert sent == []
    key(w, Qt.Key.Key_Return)
    assert sent == ["一行目\n"]


def test_escape_while_composing_is_not_shortcut(edit):
    w, _clock, _sent = edit
    preedit(w, "あ")
    ev = QKeyEvent(QEvent.Type.ShortcutOverride, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier)
    QCoreApplication.sendEvent(w, ev)
    assert ev.isAccepted()
    preedit(w, "")
    ev2 = QKeyEvent(QEvent.Type.ShortcutOverride, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier)
    ev2.ignore()
    QCoreApplication.sendEvent(w, ev2)
    assert not ev2.isAccepted()


def _wait(qapp, cond, timeout=8.0, be=None):
    t0 = time.time()
    while not cond():
        qapp.processEvents()
        if be is not None and be.current is not None:
            be.current.pump()
        if time.time() - t0 > timeout:
            raise AssertionError("timeout")
        time.sleep(0.005)


def make_window(qapp, live_server, token, tmp_path, monkeypatch, start_in_call=True, call=CABLE):
    monkeypatch.setenv("VOICECALL_CONFIG_DIR", str(tmp_path / "cfg"))
    cfg = AppConfig(url=live_server.url, connection="remote", start_in_call=start_in_call)
    cfg.preview_device = HP.to_dict()
    cfg.call_device = call.to_dict() if call else None
    be = MemoryBackend()
    win = MainWindow(cfg, Player(be), remote=True, remote_token=token)
    return win, be


def test_window_end_to_end(qapp, live_server, token, tmp_path, monkeypatch):
    win, be = make_window(qapp, live_server, token, tmp_path, monkeypatch)
    win.show()
    assert win.ctl.mode == OutputMode.PREVIEW and "試聴のみ" in win.banner.text()
    win.start_connection()
    _wait(qapp, lambda: win.ctl.ready)
    # 既定: 接続と同時に仮想マイク (CABLE Input) へ出力する
    assert win.ctl.mode == OutputMode.CALL and "仮想マイクに出力中" in win.banner.text()
    assert be.current is not None and be.current.dev.key == CABLE
    assert win.lbl_test.isVisible() and "テスト音" in win.lbl_conn.text() and "リモート" in win.lbl_conn.text()
    assert live_server.engine.calls == 0, "起動時に自動発話してはいけない"

    win.edit.setPlainText("明日は大学があるよ")
    key(win.edit, Qt.Key.Key_Return)
    assert win.edit.toPlainText() == ""
    _wait(qapp, lambda: win.ctl.active is None and win.ctl.metrics, be=be)
    cable_out = [s.output() for s in be.streams if s.dev.key == CABLE]
    assert any(o.any() for o in cable_out), "仮想マイクに音声が出ていない"
    assert not any(s.output().any() for s in be.streams if s.dev.key == HP)

    # 200/201 文字と下書き保護
    win.edit.setPlainText("あ" * 201)
    key(win.edit, Qt.Key.Key_Return)
    assert win.edit.toPlainText() == "あ" * 201 and "200" in win.lbl_error.text()

    win._toggle_mode()
    assert win.ctl.mode == OutputMode.PREVIEW and "試聴のみ" in win.banner.text()
    win.stop_all()
    win.close()  # 設定保存
    saved = (tmp_path / "cfg" / "config.json").read_text(encoding="utf-8")
    assert "明日は大学" not in saved and token not in saved
    _wait(qapp, lambda: live_server.app.state.voicecall.active_session is None)


def test_full_queue_keeps_draft(qapp, live_server, token, tmp_path, monkeypatch):
    import threading

    win, be = make_window(qapp, live_server, token, tmp_path, monkeypatch)
    win.start_connection()
    _wait(qapp, lambda: win.ctl.ready)
    live_server.engine.gate = threading.Event()
    for t in ["一", "二", "三", "四"]:
        win.edit.setPlainText(t)
        key(win.edit, Qt.Key.Key_Return)
    win.edit.setPlainText("下書き")
    key(win.edit, Qt.Key.Key_Return)
    assert win.edit.toPlainText() == "下書き" and "満杯" in win.lbl_error.text()
    win.stop_all()
    assert win.edit.toPlainText() == "下書き", "全停止で未送信の入力を消さない"
    live_server.engine.gate.set()
    live_server.engine.gate = None
    win.close()
    _wait(qapp, lambda: live_server.app.state.voicecall.active_session is None)


def test_start_in_preview_when_configured(qapp, live_server, token, tmp_path, monkeypatch):
    win, be = make_window(qapp, live_server, token, tmp_path, monkeypatch, start_in_call=False)
    win.start_connection()
    _wait(qapp, lambda: win.ctl.ready)
    assert win.ctl.mode == OutputMode.PREVIEW and "試聴のみ" in win.banner.text()
    win.close()
    _wait(qapp, lambda: live_server.app.state.voicecall.active_session is None)


def test_cable_auto_picked_when_unset(qapp, live_server, token, tmp_path, monkeypatch):
    win, be = make_window(qapp, live_server, token, tmp_path, monkeypatch, call=None)
    assert win.player.devices[OutputMode.CALL] == CABLE
    win.close()


def test_wsl_mode_is_local_processing(qapp, live_server, token, tmp_path, monkeypatch):
    monkeypatch.setenv("VOICECALL_CONFIG_DIR", str(tmp_path / "cfg"))
    cfg = AppConfig(url=live_server.url, connection="wsl", preview_device=HP.to_dict(), call_device=CABLE.to_dict())
    win = MainWindow(cfg, Player(MemoryBackend()), remote=False, remote_token=token, wsl=True)
    win.start_connection()
    _wait(qapp, lambda: win.ctl.ready)
    assert "ローカル (WSL2)" in win.lbl_conn.text() and not win.processing_remote
    assert win.launcher is None, "WSL2 では子プロセスを起動しない"
    win.close()
    _wait(qapp, lambda: live_server.app.state.voicecall.active_session is None)


def test_auto_voice_registers_on_connect(qapp, live_server, token, tmp_path, monkeypatch):
    from tests.conftest import make_wav

    monkeypatch.setenv("VOICECALL_CONFIG_DIR", str(tmp_path / "cfg"))
    # fake は試験用 voice を持つので自動登録しない。実エンジンに見せかけて確かめる
    live_server.engine.name = "qwen-sim"
    cfg = AppConfig(url=live_server.url, connection="wsl", preview_device=HP.to_dict(), call_device=CABLE.to_dict())
    win = MainWindow(cfg, Player(MemoryBackend()), remote=False, remote_token=token, wsl=True,
                     auto_voice=(make_wav(4.0), "今日はいい天気ですね。"))
    win.start_connection()
    _wait(qapp, lambda: win.ctl.voice is not None and not win.ctl.is_test_voice)
    win.close()
    _wait(qapp, lambda: live_server.app.state.voicecall.active_session is None)


def test_auto_voice_not_sent_for_remote(qapp, live_server, token, tmp_path, monkeypatch):
    from tests.conftest import make_wav

    monkeypatch.setenv("VOICECALL_CONFIG_DIR", str(tmp_path / "cfg"))
    cfg = AppConfig(url=live_server.url, connection="remote")
    win = MainWindow(cfg, Player(MemoryBackend()), remote=True, remote_token=token, auto_voice=(make_wav(4.0), "t"))
    assert win._auto_voice is None, "リモートでは画面での確認なしに参照音声を送らない"
    win.close()
