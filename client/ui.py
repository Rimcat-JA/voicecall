"""PySide6 の画面。Qt メインスレッドで描画・IME・状態表示を行う (仕様 §3)。

誤送信防止:
- IME の変換中 (preedit がある間) の Enter は送信しない。確定に使った同じ Enter も送信しない。
- キーリピートの Enter は無視する。空白だけの入力は無視する。
- 「仮想マイクに出力中」は文字と色の両方で常時表示する。起動時に自動発話しない。
- 既定では接続完了と同時に仮想マイク (CABLE Input) へ出力する。設定で「試聴のみ」から始めることもできる。
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Callable

from PySide6.QtCore import QEvent, Qt, QTimer, Signal
from PySide6.QtGui import QFont, QInputMethodEvent, QKeyEvent, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QRadioButton,
    QSlider,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from client.audio import AudioError, DeviceKey, MemoryBackend, OutputMode, Player, auto_pick_cable, resolve_device
from client.config import AppConfig, config_dir
from client.launcher import LocalServer
from client.session import AIZUCHI_SLOTS, SessionController
from client.transports import QtTransport
from shared.protocol import MAX_TEXT_CHARS, TOKEN_ENV
from shared.wavcheck import InvalidWav

COMMIT_GUARD_S = 0.15
ENTER_KEYS = (Qt.Key.Key_Return, Qt.Key.Key_Enter)
FKEYS = [Qt.Key.Key_F1, Qt.Key.Key_F2, Qt.Key.Key_F3, Qt.Key.Key_F4, Qt.Key.Key_F5]


class ComposeEdit(QPlainTextEdit):
    """日本語 IME を考慮した入力欄。Enter で送信、Shift+Enter で改行。"""

    submitted = Signal(str)

    def __init__(self, parent=None, clock: Callable[[], float] = time.monotonic, guard_s: float = COMMIT_GUARD_S):
        super().__init__(parent)
        self._clock = clock
        self._guard = guard_s
        self._composing = False
        self._last_commit = -1e9
        self.setAttribute(Qt.WidgetAttribute.WA_InputMethodEnabled, True)
        self.setTabChangesFocus(True)

    @property
    def composing(self) -> bool:
        return self._composing

    def inputMethodEvent(self, e: QInputMethodEvent) -> None:
        was = self._composing
        preedit = e.preeditString()
        commit = e.commitString()
        super().inputMethodEvent(e)
        self._composing = bool(preedit)
        if commit or (was and not self._composing):
            # 確定直後に同じ Enter のキーイベントが届く環境がある。一定時間は送信しない
            self._last_commit = self._clock()

    def event(self, e: QEvent) -> bool:
        # 変換中は Esc・Enter・F1〜F5 をショートカットに渡さず、IME/入力欄に処理させる
        if e.type() == QEvent.Type.ShortcutOverride and self._composing:
            if isinstance(e, QKeyEvent) and (e.key() in ENTER_KEYS or e.key() == Qt.Key.Key_Escape or e.key() in FKEYS):
                e.accept()
                return True
        return super().event(e)

    def keyPressEvent(self, e: QKeyEvent) -> None:
        if e.key() in ENTER_KEYS:
            if self._composing:
                e.accept()  # 変換中の Enter は IME の確定にだけ使う。送信も改行もしない
                return
            if e.isAutoRepeat():
                e.accept()  # 長押しは無視
                return
            if e.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                self.insertPlainText("\n")
                return
            if self._clock() - self._last_commit < self._guard:
                e.accept()  # 確定に使った同じキー操作
                return
            text = self.toPlainText()
            if not text.strip():
                e.accept()
                return
            self.submitted.emit(text)
            return
        super().keyPressEvent(e)


class ModeBanner(QLabel):
    def __init__(self):
        super().__init__()
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        f = QFont()
        f.setPointSize(13)
        f.setBold(True)
        self.setFont(f)
        self.setMinimumHeight(40)
        self.set_mode(OutputMode.PREVIEW)

    def set_mode(self, mode: OutputMode) -> None:
        if mode == OutputMode.CALL:
            self.setText("● 仮想マイクに出力中 — 相手に聞こえます")
            self.setStyleSheet("background:#c62828;color:white;border-radius:6px;padding:6px;")
        else:
            self.setText("試聴のみ — 相手には届きません")
            self.setStyleSheet("background:#e3e8ef;color:#1f2937;border-radius:6px;padding:6px;")


class MainWindow(QMainWindow):
    def __init__(self, cfg: AppConfig, player: Player, *, remote: bool, remote_token: str | None, audio_error: str = "",
                 wsl: bool = False, auto_voice: tuple[bytes, str] | None = None):
        super().__init__()
        self.cfg = cfg
        self.player = player
        # remote: 起動済みのサーバーに接続する (子プロセスを起動しない)。
        # wsl: その接続先が同じ PC の WSL2。処理は手元で行われるので「リモート」の警告は出さない。
        self.remote = remote or wsl
        self.wsl = wsl
        self._remote_token = remote_token
        self.launcher: LocalServer | None = None
        self._starting_until = 0.0
        self._audio_error = audio_error
        # 起動時に指定された参照音声 (メモリ上のみ)。接続するたびに登録する。
        # 貸出先で処理されるリモート接続では、画面での確認を経ずに送らない
        self._auto_voice = auto_voice if not (remote and not wsl) else None
        self.ctl = SessionController(_NullTransport(), player, remote=self.processing_remote)
        self.ctl.home_mode = OutputMode.CALL if cfg.start_in_call else OutputMode.PREVIEW
        for i, t in enumerate(cfg.aizuchi):
            self.ctl.set_aizuchi_text(i, t)
        self.ctl.listeners.append(self._on_ctl_event)
        self.player.volume = cfg.volume
        self.player.preroll_samples = 48000 * cfg.preroll_ms // 1000
        self._apply_saved_devices()
        self._build()
        self._timer = QTimer(self)
        self._timer.setInterval(10)
        self._timer.timeout.connect(self._tick)
        self._timer.start()
        self._refresh()

    @property
    def processing_remote(self) -> bool:
        """参照音声や発話文が手元の PC 以外 (貸出先など) で処理されるか。"""
        return self.remote and not self.wsl

    # --- 構築 ---------------------------------------------------------------
    def _build(self) -> None:
        self.setWindowTitle("VoiceCall")
        root = QWidget()
        v = QVBoxLayout(root)

        top = QHBoxLayout()
        self.lbl_conn = QLabel()
        self.btn_connect = QPushButton("接続")
        self.btn_connect.clicked.connect(self.start_connection)
        self.btn_settings = QPushButton("設定")
        self.btn_settings.clicked.connect(self.open_settings)
        top.addWidget(self.lbl_conn, 1)
        top.addWidget(self.btn_connect)
        top.addWidget(self.btn_settings)
        v.addLayout(top)

        self.lbl_test = QLabel("テスト音 (fake エンジン): 本人の声ではありません")
        self.lbl_test.setStyleSheet("color:#8a5a00;font-weight:bold;")
        v.addWidget(self.lbl_test)

        mode_row = QHBoxLayout()
        self.banner = ModeBanner()
        self.btn_mode = QPushButton()
        self.btn_mode.clicked.connect(self._toggle_mode)
        mode_row.addWidget(self.banner, 1)
        mode_row.addWidget(self.btn_mode)
        v.addLayout(mode_row)

        self.edit = ComposeEdit()
        self.edit.setPlaceholderText("返答を入力して Enter で送信 (Shift+Enter で改行、Esc で全停止)")
        self.edit.setMinimumHeight(90)
        self.edit.submitted.connect(self._submit)
        v.addWidget(self.edit)

        row = QHBoxLayout()
        self.btn_send = QPushButton("送信 (Enter)")
        self.btn_send.clicked.connect(lambda: self._submit(self.edit.toPlainText()))
        self.btn_stop = QPushButton("全停止 (Esc)")
        self.btn_stop.setStyleSheet("font-weight:bold;")
        self.btn_stop.clicked.connect(self.stop_all)
        self.lbl_queue = QLabel()
        row.addWidget(self.btn_send)
        row.addWidget(self.btn_stop)
        row.addWidget(self.lbl_queue, 1)
        v.addLayout(row)

        az = QHBoxLayout()
        self.btn_aizuchi: list[QPushButton] = []
        for i in range(AIZUCHI_SLOTS):
            b = QPushButton()
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            b.clicked.connect(lambda _=False, i=i: self._aizuchi(i))
            az.addWidget(b)
            self.btn_aizuchi.append(b)
        v.addLayout(az)

        self.restore_box = QWidget()
        rb = QVBoxLayout(self.restore_box)
        rb.setContentsMargins(0, 0, 0, 0)
        rb.addWidget(QLabel("送信できなかった文 (メモリ上のみ。自動再送しません)"))
        self.restore_view = QPlainTextEdit()
        self.restore_view.setReadOnly(True)
        self.restore_view.setMaximumHeight(70)
        rb.addWidget(self.restore_view)
        rrow = QHBoxLayout()
        self.btn_restore = QPushButton("入力欄へ戻す")
        self.btn_restore.clicked.connect(self._restore_to_edit)
        self.btn_restore_clear = QPushButton("破棄")
        self.btn_restore_clear.clicked.connect(lambda: (self.ctl.take_restore(), self._refresh()))
        rrow.addWidget(self.btn_restore)
        rrow.addWidget(self.btn_restore_clear)
        rrow.addStretch(1)
        rb.addLayout(rrow)
        v.addWidget(self.restore_box)

        self.lbl_metrics = QLabel()
        self.lbl_error = QLabel()
        self.lbl_error.setStyleSheet("color:#b71c1c;")
        self.lbl_error.setWordWrap(True)
        v.addWidget(self.lbl_metrics)
        v.addWidget(self.lbl_error)
        self.setCentralWidget(root)
        self.resize(640, 480)

        esc = QShortcut(QKeySequence(Qt.Key.Key_Escape), self)
        esc.setContext(Qt.ShortcutContext.WindowShortcut)  # アプリにフォーカスがある時だけ
        esc.activated.connect(self.stop_all)
        for i, k in enumerate(FKEYS):
            sc = QShortcut(QKeySequence(k), self)
            sc.setContext(Qt.ShortcutContext.WindowShortcut)
            sc.setAutoRepeat(False)
            sc.activated.connect(lambda i=i: self._aizuchi(i))
        self.edit.setFocus()

    # --- 機器 ---------------------------------------------------------------
    def _apply_saved_devices(self) -> None:
        devs = self.player.backend.list_devices()
        pv = DeviceKey.from_dict(self.cfg.preview_device)
        cl = DeviceKey.from_dict(self.cfg.call_device)
        pv = pv if resolve_device(pv, devs) else None
        cl = cl if resolve_device(cl, devs) else None
        if cl is None:
            cl = auto_pick_cable(self.player.backend)  # 未設定なら VB-CABLE を自動で選ぶ
            if cl is not None and cl != pv:
                self.cfg.call_device = cl.to_dict()
        if pv is not None and pv == cl:
            cl = None
        self.player.set_devices(pv, cl)

    # --- 接続 ---------------------------------------------------------------
    def start_connection(self) -> None:
        self.ctl.cancel_all()
        old = self.ctl.transport
        old.close()
        old.handler = None  # 古いソケットの遅れたシグナルを新しい接続に届けない
        self.ctl.on_closed("")
        if self.remote:
            token = self._remote_token or os.environ.get(TOKEN_ENV, "")
            if not token:
                self._show_error(f"接続用のトークンがありません。{TOKEN_ENV} か --token-file を指定してください")
                return
        else:
            if self.launcher is None:
                self.launcher = LocalServer(
                    self.cfg.local_engine, self.cfg.server_python, self.cfg.server_args, config_dir() / "server.log"
                )
            else:
                self.launcher.engine = self.cfg.local_engine
                self.launcher.python = self.cfg.server_python or self.launcher.python
                self.launcher.extra_args = list(self.cfg.server_args)
            try:
                token = self.launcher.start()
            except OSError as e:
                self._show_error(f"サーバーを起動できません ({type(e).__name__})")
                return
            self._starting_until = time.monotonic() + 600  # qwen の読み込みを待つ
        tr = QtTransport(self.cfg.url, token, handler=self.ctl)
        self.ctl.transport = tr
        self._token_for_retry = token
        self.ctl.connect()

    def _retry_connect(self) -> None:
        if self.ctl.conn_state != "disconnected" or self.launcher is None or not self.launcher.alive():
            return
        self.ctl.connect()

    # --- 操作 ---------------------------------------------------------------
    def _submit(self, text: str) -> None:
        r = self.ctl.submit(text)
        if r.ignored:
            return
        if not r.ok:
            self._show_error(r.reason)  # 下書きは保持
            return
        self.edit.clear()
        self.lbl_error.clear()

    def stop_all(self) -> None:
        self.ctl.cancel_all()  # 未送信の入力欄はそのまま

    def _aizuchi(self, i: int) -> None:
        if self.edit.composing:
            return
        r = self.ctl.trigger_aizuchi(i)
        if not r.ok and r.reason:
            self._show_error(r.reason)

    def _toggle_mode(self) -> None:
        if self.ctl.mode == OutputMode.PREVIEW:
            r = self.ctl.set_mode(OutputMode.CALL)
        else:
            r = self.ctl.set_mode(OutputMode.PREVIEW)
        if not r.ok:
            self._show_error(r.reason)
        self._refresh()

    def _restore_to_edit(self) -> None:
        if self.edit.toPlainText().strip():
            self._show_error("入力欄に下書きがあるため戻しません (下書きを上書きしない)")
            return
        texts = self.ctl.take_restore()
        if texts:
            self.edit.setPlainText(texts[0])
            self.ctl.restore = texts[1:]
        self._refresh()

    def open_settings(self) -> None:
        SettingsDialog(self).exec()
        self._refresh()

    # --- 更新 ---------------------------------------------------------------
    def _tick(self) -> None:
        self.ctl.tick()
        if (self._auto_voice and self.ctl.conn_state == "connected" and self.ctl.hello is not None
                and self.ctl.hello.engine != "fake" and (self.ctl.voice is None or self.ctl.is_test_voice)
                and not self.ctl.registering):
            try:
                self.ctl.register(*self._auto_voice)
            except (InvalidWav, RuntimeError) as e:
                self._auto_voice = None
                self._show_error(f"声の自動登録に失敗しました: {e}")
        if self._starting_until and self.launcher is not None and self.launcher.exit_code() is not None:
            self._starting_until = 0.0
            self._show_error(f"サーバーが終了しました (コード {self.launcher.exit_code()})。ポートの使用状況と "
                             f"{config_dir() / 'server.log'} を確認してください")
        if self.ctl.conn_state == "disconnected" and time.monotonic() < self._starting_until:
            if not hasattr(self, "_next_retry") or time.monotonic() >= self._next_retry:
                self._next_retry = time.monotonic() + 1.0
                self._retry_connect()
        if self.ctl.conn_state == "connected":
            self._starting_until = 0.0
        self._refresh_light()

    def _on_ctl_event(self, kind: str) -> None:
        if kind == "error":
            starting = time.monotonic() < self._starting_until and self.ctl.conn_state != "connected"
            if not starting:
                self._show_error(self.ctl.last_error)
        self._refresh()

    def _show_error(self, msg: str) -> None:
        self.lbl_error.setText(msg)

    def _refresh_light(self) -> None:
        q = f"待機 {self.ctl.waiting_count}/3"
        if self.ctl.active is not None:
            q += " · 発話中"
        if self.ctl.is_stopping:
            q += " · 停止処理中"
        if self.ctl.registering:
            q += " · 声を登録中"
        self.lbl_queue.setText(q)

    def _refresh(self) -> None:
        c = self.ctl
        where = "ローカル (WSL2)" if self.wsl else "リモート" if self.remote else "ローカル"
        if c.conn_state == "connected" and c.hello:
            s = f"接続中 ({where}) · {c.hello.engine} · {c.hello.model}"
        elif c.conn_state == "connecting" or time.monotonic() < self._starting_until:
            s = f"接続処理中 ({where}) · サーバー起動・モデル読み込み待ち"
        else:
            s = f"未接続 ({where})"
        if c.conn_state == "connected":
            s += " · 声: " + ("テスト音" if c.is_test_voice else "登録済み" if c.voice else "未登録")
        self.lbl_conn.setText(s)
        self.lbl_test.setVisible(c.is_test_voice)
        self.banner.set_mode(c.mode)
        self.btn_mode.setText("試聴のみに切り替え" if c.mode == OutputMode.CALL else "仮想マイクに出力")
        for i, b in enumerate(self.btn_aizuchi):
            slot = c.aizuchi[i]
            mark = " ✓" if slot.pcm is not None else ""
            b.setText(f"F{i + 1} {slot.text}{mark}")
        self.restore_box.setVisible(bool(c.restore))
        self.restore_view.setPlainText("\n".join(c.restore))
        m = next((x for x in reversed(c.metrics) if x.kind == "speak"), None)
        dac = "" if self.player.dac_time_available is not False else " (コールバック時刻で代用)"
        if m is not None:
            self.lbl_metrics.setText(
                f"直近: 先頭PCM {m.first_pcm_ms or 0:.0f} ms · 出力開始 {m.first_audible_ms or 0:.0f} ms{dac}"
                f" · 音切れ {self.player.underruns}"
            )
        if self._audio_error:
            self._show_error(self._audio_error)
            self._audio_error = ""
        self._refresh_light()

    def closeEvent(self, e) -> None:
        self.ctl.cancel_all()
        self.player.close()
        self.ctl.transport.close()
        if self.launcher is not None:
            self.launcher.stop()  # 自分が起動した子だけを止める
        self.cfg.volume = self.player.volume
        self.cfg.aizuchi = [s.text for s in self.ctl.aizuchi]
        try:
            self.cfg.save()
        except OSError:
            pass
        super().closeEvent(e)


class _NullTransport:
    handler = None

    def open(self):
        pass

    def send_text(self, text):
        pass

    def close(self):
        pass


class SettingsDialog(QDialog):
    def __init__(self, win: MainWindow):
        super().__init__(win)
        self.win = win
        self.ctl = win.ctl
        self._wav: bytes | None = None  # メモリ上のみ。パスは保持しない
        self.setWindowTitle("設定")
        self.resize(620, 460)
        tabs = QTabWidget()
        tabs.addTab(self._devices_tab(), "機器")
        tabs.addTab(self._voice_tab(), "声の登録")
        tabs.addTab(self._aizuchi_tab(), "相槌")
        tabs.addTab(self._conn_tab(), "接続")
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        bb.rejected.connect(self.reject)
        v = QVBoxLayout(self)
        v.addWidget(tabs)
        v.addWidget(bb)
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._update_aizuchi_state)
        self._timer.start(200)

    # 機器 ------------------------------------------------------------------
    def _devices_tab(self) -> QWidget:
        w = QWidget()
        f = QFormLayout(w)
        self.cb_preview = QComboBox()
        self.cb_call = QComboBox()
        self._fill_devices()
        btn_refresh = QPushButton("機器を再検出")
        btn_refresh.clicked.connect(self._fill_devices)
        btn_apply = QPushButton("機器を適用 (再生中の音声は止まります)")
        btn_apply.clicked.connect(self._apply_devices)
        self.sl_volume = QSlider(Qt.Orientation.Horizontal)
        self.sl_volume.setRange(0, 100)
        self.sl_volume.setValue(int(self.win.player.volume * 100))
        self.sl_volume.valueChanged.connect(lambda v: setattr(self.win.player, "volume", v / 100))
        self.sp_preroll = QSpinBox()
        self.sp_preroll.setRange(20, 1500)
        self.sp_preroll.setSingleStep(20)
        self.sp_preroll.setSuffix(" ms")
        self.sp_preroll.setValue(self.win.cfg.preroll_ms)
        self.sp_preroll.valueChanged.connect(self._set_preroll)
        btn_tone = QPushButton("低音量のテスト音を鳴らす (現在の出力モード)")
        btn_tone.clicked.connect(self._tone)
        f.addRow("試聴先 (ヘッドホン)", self.cb_preview)
        f.addRow("仮想マイク (CABLE Input)", self.cb_call)
        f.addRow(btn_refresh)
        f.addRow(btn_apply)
        f.addRow("音量", self.sl_volume)
        f.addRow("再生前にためる量 (短いほど早く鳴るが、音切れしやすい)", self.sp_preroll)
        f.addRow(btn_tone)
        self.chk_start_call = QCheckBox("起動直後から仮想マイクに出力する (オフなら「試聴のみ」で始まる)")
        self.chk_start_call.setChecked(self.win.cfg.start_in_call)
        self.chk_start_call.toggled.connect(self._set_start_call)
        f.addRow(self.chk_start_call)
        f.addRow(QLabel("通話アプリのマイク (入力デバイス) を「CABLE Output」にすると、入力した文がマイクの声として届きます。"))
        return w

    def _fill_devices(self) -> None:
        devs = self.win.player.backend.list_devices()
        cur = self.win.player.devices
        for cb, mode in ((self.cb_preview, OutputMode.PREVIEW), (self.cb_call, OutputMode.CALL)):
            cb.clear()
            cb.addItem("(未選択)", None)
            for d in devs:
                cb.addItem(d.key.label(), d.key)
            key = cur.get(mode)
            idx = next((i for i in range(cb.count()) if cb.itemData(i) == key), 0)
            cb.setCurrentIndex(idx)

    def _apply_devices(self) -> None:
        pv, cl = self.cb_preview.currentData(), self.cb_call.currentData()
        try:
            self.ctl.set_devices(pv, cl)
        except AudioError as e:
            QMessageBox.warning(self, "機器", str(e))
            return
        self.win.cfg.preview_device = pv.to_dict() if pv else None
        self.win.cfg.call_device = cl.to_dict() if cl else None
        self.win.cfg.save()

    def _set_preroll(self, ms: int) -> None:
        self.win.cfg.preroll_ms = ms
        self.win.player.preroll_samples = 48000 * ms // 1000
        self.win.cfg.save()

    def _set_start_call(self, on: bool) -> None:
        self.win.cfg.start_in_call = on
        self.ctl.home_mode = OutputMode.CALL if on else OutputMode.PREVIEW
        self.win.cfg.save()

    def _tone(self) -> None:
        r = self.ctl.play_test_tone()
        if not r.ok:
            QMessageBox.warning(self, "テスト音", r.reason)

    # 声の登録 --------------------------------------------------------------
    def _voice_tab(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.addWidget(QLabel("本人が用意した単独話者の WAV (PCM16 / モノラル / 16〜48 kHz / 3〜30 秒 / 4 MiB 以下) と\n"
                           "その正確な書き起こしを使います。雑音・BGM の少ない自然な日本語 10〜20 秒を推奨します。"))
        row = QHBoxLayout()
        btn = QPushButton("WAV を選ぶ…")
        btn.clicked.connect(self._pick_wav)
        self.lbl_wav = QLabel("未選択")
        row.addWidget(btn)
        row.addWidget(self.lbl_wav, 1)
        v.addLayout(row)
        v.addWidget(QLabel("書き起こし"))
        self.ed_transcript = QPlainTextEdit()
        self.ed_transcript.setMaximumHeight(80)
        v.addWidget(self.ed_transcript)
        self.chk_remote = QCheckBox("参照音声・書き起こし・発話文がリモートの貸出先で処理されることを理解しました")
        self.chk_remote.setVisible(self.win.processing_remote)
        if self.win.processing_remote:
            warn = QLabel("リモート接続です。SSH は通信を保護しますが、ホスト側で閲覧されるリスクは残ります。")
            warn.setStyleSheet("color:#b71c1c;font-weight:bold;")
            warn.setWordWrap(True)
            v.addWidget(warn)
        v.addWidget(self.chk_remote)
        row = QHBoxLayout()
        b_reg = QPushButton("登録する")
        b_reg.clicked.connect(self._register)
        b_test = QPushButton("テスト発話「聞こえますか？」(試聴先のみ)")
        b_test.clicked.connect(self._test_speak)
        b_rel = QPushButton("プロファイル解除")
        b_rel.clicked.connect(self._release)
        row.addWidget(b_reg)
        row.addWidget(b_test)
        row.addWidget(b_rel)
        v.addLayout(row)
        v.addStretch(1)
        return w

    def _pick_wav(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "参照音声", "", "WAV (*.wav)")
        if not path:
            return
        try:
            data = Path(path).read_bytes() if os.path.getsize(path) <= 4 * 1024 * 1024 else b"\0" * (4 * 1024 * 1024 + 1)
            from shared.wavcheck import check_wav_bytes

            info = check_wav_bytes(data)
        except (OSError, InvalidWav) as e:
            self._wav = None
            self.lbl_wav.setText(f"使用できません: {e}")
            return
        self._wav = data
        msg = f"OK: {info.seconds:.1f} 秒 / {info.sample_rate} Hz"
        if info.warnings:
            msg += " — 警告: " + " / ".join(info.warnings)
        self.lbl_wav.setText(msg)

    def _register(self) -> None:
        if self._wav is None:
            QMessageBox.warning(self, "登録", "WAV を選んでください")
            return
        if self.win.processing_remote and not self.chk_remote.isChecked():
            QMessageBox.warning(self, "登録", "リモートで処理されることの確認にチェックしてください")
            return
        try:
            self.ctl.register(self._wav, self.ed_transcript.toPlainText())
        except (InvalidWav, RuntimeError) as e:
            QMessageBox.warning(self, "登録", str(e))

    def _test_speak(self) -> None:
        if self.ctl.mode != OutputMode.PREVIEW:
            QMessageBox.warning(self, "テスト発話", "試聴モードで行ってください")
            return
        r = self.ctl.submit("聞こえますか？")
        if not r.ok:
            QMessageBox.warning(self, "テスト発話", r.reason)

    def _release(self) -> None:
        self._wav = None
        self.ed_transcript.clear()
        self.lbl_wav.setText("未選択")
        self.ctl.release_profile()

    # 相槌 ------------------------------------------------------------------
    def _aizuchi_tab(self) -> QWidget:
        w = QWidget()
        g = QGridLayout(w)
        g.addWidget(QLabel("相槌は試聴して確認した音声だけを登録します。声を登録し直すと無効になります。"), 0, 0, 1, 5)
        self.az_edits: list[QLineEdit] = []
        self.az_state: list[QLabel] = []
        for i in range(AIZUCHI_SLOTS):
            ed = QLineEdit(self.ctl.aizuchi[i].text)
            ed.setMaxLength(MAX_TEXT_CHARS)
            ed.editingFinished.connect(lambda i=i, ed=ed: self._set_az_text(i, ed.text()))
            b_prev = QPushButton("試聴")
            b_prev.clicked.connect(lambda _=False, i=i: self._preview_az(i))
            b_commit = QPushButton("登録")
            b_commit.clicked.connect(lambda _=False, i=i: self._commit_az(i))
            st = QLabel()
            g.addWidget(QLabel(f"F{i + 1}"), i + 1, 0)
            g.addWidget(ed, i + 1, 1)
            g.addWidget(b_prev, i + 1, 2)
            g.addWidget(b_commit, i + 1, 3)
            g.addWidget(st, i + 1, 4)
            self.az_edits.append(ed)
            self.az_state.append(st)
        self._update_aizuchi_state()
        return w

    def _set_az_text(self, i: int, text: str) -> None:
        text = text.strip() or self.ctl.aizuchi[i].text
        self.ctl.set_aizuchi_text(i, text)
        self.win.cfg.aizuchi = [s.text for s in self.ctl.aizuchi]
        self.win.cfg.save()

    def _preview_az(self, i: int) -> None:
        self._set_az_text(i, self.az_edits[i].text())
        r = self.ctl.preview_aizuchi(i)
        if not r.ok:
            QMessageBox.warning(self, "相槌", r.reason)

    def _commit_az(self, i: int) -> None:
        if not self.ctl.commit_aizuchi(i):
            QMessageBox.warning(self, "相槌", "先に試聴してください")

    def _update_aizuchi_state(self) -> None:
        for i, st in enumerate(getattr(self, "az_state", [])):
            s = self.ctl.aizuchi[i]
            st.setText("登録済み" if s.pcm is not None else "試聴済み (未登録)" if s.candidate is not None else "未登録")

    # 接続 ------------------------------------------------------------------
    def _conn_tab(self) -> QWidget:
        w = QWidget()
        f = QFormLayout(w)
        cfg = self.win.cfg
        self.rb_local = QRadioButton("ローカル (このアプリがサーバーを起動)")
        self.rb_wsl = QRadioButton("WSL2 (同じ PC の Linux で起動済みのサーバーに接続)")
        self.rb_remote = QRadioButton("リモート (SSH 転送済みのサーバーに接続)")
        grp = QButtonGroup(w)
        grp.addButton(self.rb_local)
        grp.addButton(self.rb_wsl)
        grp.addButton(self.rb_remote)
        {"remote": self.rb_remote, "wsl": self.rb_wsl}.get(cfg.connection, self.rb_local).setChecked(True)
        self.cb_engine = QComboBox()
        self.cb_engine.addItems(["fake", "qwen"])
        self.cb_engine.setCurrentText(cfg.local_engine)
        self.ed_python = QLineEdit(cfg.server_python)
        self.ed_python.setPlaceholderText("空欄ならクライアントと同じ Python (推論用 venv の python.exe を推奨)")
        self.ed_args = QLineEdit(" ".join(cfg.server_args))
        self.ed_args.setPlaceholderText("例: --revision <hash> --dtype float16")
        f.addRow(self.rb_local)
        f.addRow(self.rb_wsl)
        f.addRow(self.rb_remote)
        f.addRow("ローカルのエンジン", self.cb_engine)
        f.addRow("サーバーの Python", self.ed_python)
        f.addRow("追加引数", self.ed_args)
        f.addRow("接続先", QLabel(cfg.url))
        f.addRow(QLabel("WSL2・リモートのトークンは環境変数 VOICECALL_TOKEN か起動時の --token-file で渡します (保存しません)。\n"
                        "接続方式の切替は保存後にアプリを再起動すると反映されます。"))
        btn = QPushButton("保存して再接続")
        btn.clicked.connect(self._save_conn)
        f.addRow(btn)
        return w

    def _save_conn(self) -> None:
        cfg = self.win.cfg
        cfg.connection = "remote" if self.rb_remote.isChecked() else "wsl" if self.rb_wsl.isChecked() else "local"
        cfg.local_engine = self.cb_engine.currentText()
        cfg.server_python = self.ed_python.text().strip()
        cfg.server_args = self.ed_args.text().split()
        cfg.save()
        current = "wsl" if self.win.wsl else "remote" if self.win.remote else "local"
        if cfg.connection == current:
            self.win.start_connection()


def run(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(prog="python -m client")
    p.add_argument("--remote", action="store_true", help="リモート (SSH 転送) に接続する")
    p.add_argument("--wsl", action="store_true", help="同じ PC の WSL2 で起動済みのサーバーに接続する")
    p.add_argument("--local", action="store_true", help="ローカルでサーバーを起動する")
    p.add_argument("--engine", choices=["fake", "qwen"], help="ローカル起動するエンジン")
    p.add_argument("--token-file", help="リモート接続用トークンのファイル")
    p.add_argument("--voice", help="接続するたびに登録する参照音声の WAV (ローカル・WSL2 のみ)")
    p.add_argument("--transcript-file", help="--voice の書き起こし (UTF-8 テキスト)")
    args, qt_args = p.parse_known_args(argv)

    cfg = AppConfig.load()
    if args.remote:
        cfg.connection = "remote"
    if args.wsl:
        cfg.connection = "wsl"
    if args.local:
        cfg.connection = "local"
    if args.engine:
        cfg.local_engine = args.engine
    token = None
    if args.token_file:
        token = Path(args.token_file).read_text(encoding="utf-8").strip()

    app = QApplication(qt_args or [])
    audio_error = ""
    try:
        from client.audio import SoundDeviceBackend

        backend = SoundDeviceBackend()
    except OSError as e:
        backend = MemoryBackend(devices=[])
        audio_error = f"音声出力を初期化できません (PortAudio): {e}. README のトラブルシューティングを参照してください"
    player = Player(backend)
    auto_voice = None
    if args.voice:
        if not args.transcript_file:
            p.error("--voice には --transcript-file が必要です")
        auto_voice = (Path(args.voice).read_bytes(), Path(args.transcript_file).read_text(encoding="utf-8"))
    win = MainWindow(cfg, player, remote=cfg.connection == "remote", remote_token=token, audio_error=audio_error,
                     wsl=cfg.connection == "wsl", auto_voice=auto_voice)
    win.show()
    win.start_connection()  # 接続するだけ。自動発話はしない
    return app.exec()
