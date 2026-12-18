"""セッション制御: 要求 ID、待機列、タイムアウト、キャンセル (仕様 §3, §5)。

Qt に依存しない純粋な状態機械。通信路 (QWebSocket / websockets) は Transport として差し込み、
すべてのメソッドは同じスレッド (Qt なら GUI スレッド) から呼ぶ。時刻は単調時計を注入できる。

誤送信防止のための約束:
- 送信受付時に UUID と出力モードを固定する。再生時にモードが変わっていたら捨てる。
- Esc (cancel_all) では世代番号を進め、出力を abort し、待機列を捨ててから cancel を送る。
  停止した ID の音声は以後いっさい再生しない。
- 切断・タイムアウト・機器エラーでは全停止し、試聴モードに戻す。声の登録も無効にする。
"""

from __future__ import annotations

import base64
import collections
import logging
import time
from dataclasses import dataclass, field
from typing import Callable, Protocol

import numpy as np

from client.audio import AudioError, OutputMode, Player
from shared.protocol import (
    MAX_TEXT_CHARS,
    PROTOCOL_VERSION,
    SAMPLE_RATE,
    SERVER_TYPES,
    Cancel,
    Cancelled,
    End,
    Error,
    ErrorCode,
    FrameSequenceChecker,
    Hello,
    ProtocolError,
    Ready,
    Register,
    Speak,
    Start,
    decode_control,
    decode_frame,
    encode_control,
    new_id,
)
from shared.wavcheck import check_transcript, check_wav_bytes

log = logging.getLogger("voicecall.client")

MAX_WAITING = 3
REGISTER_TIMEOUT = 120.0
FIRST_PCM_TIMEOUT = 30.0
IDLE_TIMEOUT = 30.0
STOP_TIMEOUT = 30.0
CONNECT_TIMEOUT = 15.0
AIZUCHI_SLOTS = 5
DEFAULT_AIZUCHI = ["うん", "そうなんだ", "なるほど", "ちょっと待ってね", "ありがとう"]

ERROR_TEXT = {
    ErrorCode.GPU_OOM: "GPU メモリ不足で生成できませんでした",
    ErrorCode.INVALID_AUDIO: "参照音声が不正です",
    ErrorCode.NOT_READY: "声が登録されていません (再登録してください)",
    ErrorCode.BUSY: "サーバーが処理中です",
    ErrorCode.TIMEOUT: "時間内に応答がありませんでした",
    ErrorCode.INFERENCE_FAILED: "音声の生成に失敗しました",
    ErrorCode.BAD_REQUEST: "要求の形式が不正です",
}


class Transport(Protocol):
    def open(self) -> None: ...
    def send_text(self, text: str) -> None: ...
    def close(self) -> None: ...


@dataclass
class Utterance:
    id: str
    text: str
    mode: OutputMode
    generation: int
    t_accept: float
    capture_slot: int | None = None  # 相槌の試聴生成
    t_sent: float | None = None
    t_start: float | None = None
    t_first_pcm: float | None = None
    t_first_audible: float | None = None
    t_end_msg: float | None = None
    t_done: float | None = None
    last_activity: float = 0.0
    received_all: bool = False
    checker: FrameSequenceChecker | None = None
    capture: list[np.ndarray] | None = None
    samples: int = 0


@dataclass
class Metric:
    kind: str  # "speak" | "aizuchi"
    chars: int
    mode: str
    first_pcm_ms: float | None
    first_audible_ms: float | None
    done_ms: float | None
    gen_ms: float | None
    audio_s: float
    underruns: int


@dataclass
class AizuchiSlot:
    text: str
    pcm: np.ndarray | None = None  # 登録済み (int16, 48 kHz)
    candidate: np.ndarray | None = None  # 試聴済み・未登録
    voice_id: str | None = None


@dataclass
class SubmitResult:
    ok: bool
    reason: str = ""
    ignored: bool = False


@dataclass
class _Voice:
    voice_id: str
    test: bool


class SessionController:
    def __init__(self, transport: Transport, player: Player, clock: Callable[[], float] = time.monotonic, remote: bool = False):
        self.transport = transport
        self.player = player
        self.clock = clock
        self.remote = remote
        self.conn_state = "disconnected"  # disconnected / connecting / connected
        self.hello: Hello | None = None
        self.voice: _Voice | None = None
        self.mode = OutputMode.PREVIEW
        # 接続完了時・機器変更後に戻るモード。CALL なら起動直後から仮想マイク (CABLE Input) に出力する
        self.home_mode = OutputMode.PREVIEW
        self.queue: collections.deque[Utterance] = collections.deque()
        self.active: Utterance | None = None
        self.stopping: dict[str, float] = {}  # 停止待ちの ID -> 期限
        self.discarded: collections.deque[str] = collections.deque(maxlen=512)
        self.generation = 0
        self.restore: list[str] = []
        self.metrics: list[Metric] = []
        self.aizuchi = [AizuchiSlot(t) for t in DEFAULT_AIZUCHI]
        self._register: tuple[str, float] | None = None  # (id, 期限)
        self._register_gen = 0
        self._connect_deadline: float | None = None
        self._aizuchi_press: dict[str, tuple[float, int]] = {}
        self.last_error = ""
        self.listeners: list[Callable[[str], None]] = []
        player.on_audible = self._on_audible
        player.on_done = self._on_done
        player.on_error = self._on_device_error

    # --- 通知 ---------------------------------------------------------------
    def _emit(self, kind: str = "state") -> None:
        for fn in list(self.listeners):
            fn(kind)

    def _error(self, msg: str) -> None:
        self.last_error = msg
        self._emit("error")

    # --- 状態の参照 ---------------------------------------------------------
    @property
    def ready(self) -> bool:
        return self.conn_state == "connected" and self.voice is not None

    @property
    def is_test_voice(self) -> bool:
        return bool(self.voice and self.voice.test)

    @property
    def is_stopping(self) -> bool:
        return bool(self.stopping)

    @property
    def registering(self) -> bool:
        return self._register is not None

    @property
    def waiting_count(self) -> int:
        return len(self.queue)

    def is_discarded(self, uid: str) -> bool:
        return uid in self.discarded

    # --- 接続 ---------------------------------------------------------------
    def connect(self) -> None:
        if self.conn_state != "disconnected":
            return
        self.conn_state = "connecting"
        self._connect_deadline = self.clock() + CONNECT_TIMEOUT
        self._emit()
        self.transport.open()

    def disconnect(self, reason: str = "") -> None:
        self.transport.close()
        self.on_closed(reason or "切断しました")

    def on_open(self) -> None:
        pass  # hello を待つ

    def on_closed(self, reason: str = "") -> None:
        was = self.conn_state
        self._full_stop(restore_active=True)
        self.conn_state = "disconnected"
        self.hello = None
        self._connect_deadline = None
        if was != "disconnected" and reason:
            self._error(reason)
        self._emit()

    def _full_stop(self, restore_active: bool) -> None:
        """切断・タイムアウト時: 全停止、試聴モードへ戻す、声と相槌を無効化。"""
        if restore_active:
            self._restore_texts()
        self.generation += 1
        if self.active is not None:
            self.discarded.append(self.active.id)
        self.active = None
        self.queue.clear()
        self.stopping.clear()
        self.player.close()
        self.mode = OutputMode.PREVIEW
        self.voice = None
        self._register = None
        self._register_gen += 1
        self._invalidate_aizuchi()

    def _fatal(self, reason: str) -> None:
        log.warning("fatal: %s", reason)
        self.transport.close()
        self.on_closed(reason)

    # --- 受信 ---------------------------------------------------------------
    def on_text(self, raw: str) -> None:
        try:
            m = decode_control(raw, allowed=SERVER_TYPES)
        except ProtocolError as e:
            log.warning("bad control from server: %s", e)
            self._fatal("サーバーから不正なメッセージを受信しました")
            return
        now = self.clock()
        if isinstance(m, Hello):
            if m.version != PROTOCOL_VERSION:
                self._fatal("サーバーのプロトコル版が一致しません")
                return
            self.hello = m
            self.conn_state = "connected"
            self._connect_deadline = None
            self._enter_home_mode()
        elif isinstance(m, Ready):
            self._on_ready(m)
        elif isinstance(m, Start):
            u = self.active
            if u and m.id == u.id and u.t_start is None:
                u.t_start = now
                u.last_activity = now
        elif isinstance(m, End):
            self._on_end(m, now)
        elif isinstance(m, Cancelled):
            if self.stopping.pop(m.id, None) is not None:
                self._pump()
        elif isinstance(m, Error):
            self._on_server_error(m)
        self._emit()

    def _on_ready(self, m: Ready) -> None:
        if m.test:
            # テスト専用 voice は fake エンジンからのみ受け入れる (実モデルへの暗黙の切替を防ぐ)
            if self.hello is not None and self.hello.engine == "fake" and self.voice is None and self._register is None:
                self.voice = _Voice(m.voice_id, test=True)
            return
        if self._register is None or self._register[0] != m.id:
            return  # 取り消し済み・遅れて完了した登録は無効
        self._register = None
        self.voice = _Voice(m.voice_id, test=False)
        self._invalidate_aizuchi()
        self._emit("registered")
        self._pump()

    def _on_end(self, m: End, now: float) -> None:
        u = self.active
        if not u or m.id != u.id or u.received_all:
            return
        try:
            assert u.checker is not None
            u.checker.finish(m.frames)
        except ProtocolError:
            self._fail_active("音声フレーム数が一致しません", server_running=False)
            return
        u.received_all = True
        u.t_end_msg = now
        self.player.end_clip(u.id)

    def _on_server_error(self, m: Error) -> None:
        msg = ERROR_TEXT.get(m.code, "エラー")
        if m.id is not None and m.id in self.stopping:
            self.stopping.pop(m.id, None)
            self._pump()
            return
        if self.active is not None and m.id == self.active.id:
            self._fail_active(msg, server_running=False)
            return
        if self._register is not None and m.id == self._register[0]:
            self._register = None
            self._error(f"登録に失敗しました: {msg}")
            self._pump()
            return
        if m.id is None or not self.is_discarded(m.id):
            self._error(msg)

    def on_binary(self, data: bytes) -> None:
        try:
            uid, seq, payload = decode_frame(data)
        except ProtocolError:
            if self.active is not None:
                self._fail_active("不正な音声フレームを受信しました", server_running=True)
            return
        if self.is_discarded(uid):
            return  # 停止済みの発話: 絶対に再生しない
        u = self.active
        if u is None or uid != u.id or u.received_all:
            return
        try:
            assert u.checker is not None
            u.checker.accept(seq, payload)
        except ProtocolError:
            self._fail_active("音声フレームの欠番・重複・不正長を検出しました", server_running=True)
            return
        now = self.clock()
        if u.t_first_pcm is None:
            u.t_first_pcm = now
        u.last_activity = now
        pcm = np.frombuffer(payload, dtype="<i2")
        u.samples += len(pcm)
        if u.capture is not None:
            u.capture.append(pcm.copy())
        try:
            self.player.feed(u.id, pcm)
        except AudioError as e:
            self._fail_active(str(e), server_running=True)

    # --- 送信・待機列 -------------------------------------------------------
    def submit(self, text: str, *, capture_slot: int | None = None) -> SubmitResult:
        if not text.strip():
            return SubmitResult(False, ignored=True)
        if len(text) > MAX_TEXT_CHARS:
            return SubmitResult(False, f"{MAX_TEXT_CHARS} 文字を超えています ({len(text)} 文字)")
        if self.conn_state != "connected":
            return SubmitResult(False, "サーバーに接続していません")
        if self.voice is None:
            return SubmitResult(False, "声が登録されていません")
        if len(self.queue) >= MAX_WAITING:
            return SubmitResult(False, f"待機が満杯です ({MAX_WAITING} 件)。再生が進むまでお待ちください")
        u = Utterance(new_id(), text, self.mode, self.generation, self.clock(), capture_slot=capture_slot)
        if capture_slot is not None:
            u.capture = []
        self.queue.append(u)
        self._pump()
        self._emit()
        return SubmitResult(True)

    def _pump(self) -> None:
        while (
            self.active is None
            and self.queue
            and not self.stopping
            and self._register is None
            and self.conn_state == "connected"
            and self.voice is not None
        ):
            u = self.queue.popleft()
            if u.mode != self.mode or u.generation != self.generation:
                self.discarded.append(u.id)
                continue
            try:
                self.player.ensure_output(u.mode)
            except AudioError as e:
                self._restore_texts(extra=[u.text])
                self._error(str(e))
                return
            now = self.clock()
            u.t_sent = now
            u.last_activity = now
            u.checker = FrameSequenceChecker(u.id)
            self.active = u
            self.player.begin_clip(u.id)
            self.transport.send_text(encode_control(Speak(id=u.id, voice_id=self.voice.voice_id, text=u.text)))

    def _fail_active(self, msg: str, *, server_running: bool) -> None:
        u = self.active
        self.player.abort()
        if u is not None:
            self.discarded.append(u.id)
            if server_running:
                self.stopping[u.id] = self.clock() + STOP_TIMEOUT
                self.transport.send_text(encode_control(Cancel(id=u.id)))
        self._restore_texts()
        self.generation += 1
        self.active = None
        self.queue.clear()
        self._error(f"送信に失敗しました: {msg}。原文を復元欄に残しました (自動再送はしません)")
        self._pump()

    def _restore_texts(self, extra: list[str] | None = None) -> None:
        texts = []
        if self.active is not None and self.active.capture_slot is None:
            texts.append(self.active.text)
        texts += [u.text for u in self.queue if u.capture_slot is None]
        texts += extra or []
        if texts:
            self.restore.extend(texts)
            self._emit("restore")

    def take_restore(self) -> list[str]:
        out, self.restore = self.restore, []
        self._emit()
        return out

    def cancel_all(self) -> None:
        """Esc / 全停止: 再生中・生成中・待機中をすべて破棄する。未送信の入力欄は UI 側で残す。"""
        self.generation += 1
        self.player.abort()
        self.queue.clear()
        u, self.active = self.active, None
        if u is not None:
            self.discarded.append(u.id)
            if u.t_sent is not None and self.conn_state == "connected":
                self.stopping[u.id] = self.clock() + STOP_TIMEOUT
                self.transport.send_text(encode_control(Cancel(id=u.id)))
        self._emit()

    # --- プレーヤーからの通知 -----------------------------------------------
    def _on_audible(self, clip_id: str, t: float) -> None:
        u = self.active
        if u is not None and u.id == clip_id and u.t_first_audible is None:
            u.t_first_audible = t
        elif clip_id in self._aizuchi_press:
            t0, _und = self._aizuchi_press[clip_id]
            self.metrics.append(Metric("aizuchi", 0, self.mode.value, None, (t - t0) * 1000, None, None, 0.0, 0))

    def _on_done(self, clip_id: str, t: float) -> None:
        self._aizuchi_press.pop(clip_id, None)
        u = self.active
        if u is None or u.id != clip_id:
            self._pump()
            return
        u.t_done = t
        if u.received_all:
            self._record(u)
            if u.capture_slot is not None and u.capture is not None and self.voice is not None and u.generation == self.generation:
                slot = self.aizuchi[u.capture_slot]
                slot.candidate = np.concatenate(u.capture) if u.capture else None
                slot.voice_id = self.voice.voice_id if self.voice else None
                self._emit("aizuchi")
            self.active = None
            self._pump()
        self._emit()

    def _on_device_error(self, msg: str) -> None:
        # 機器抜去などでは全停止して試聴モードへ戻す (既定出力へは切り替えない)
        self._restore_texts()
        self.generation += 1
        u, self.active = self.active, None
        if u is not None:
            self.discarded.append(u.id)
            if u.t_sent is not None and self.conn_state == "connected":
                self.stopping[u.id] = self.clock() + STOP_TIMEOUT
                self.transport.send_text(encode_control(Cancel(id=u.id)))
        self.queue.clear()
        self.player.close()
        self.mode = OutputMode.PREVIEW
        self._error(msg)

    def _record(self, u: Utterance) -> None:
        def ms(t):
            return None if t is None else (t - u.t_accept) * 1000

        gen = None if u.t_end_msg is None or u.t_sent is None else (u.t_end_msg - u.t_sent) * 1000
        self.metrics.append(
            Metric("speak", len(u.text), u.mode.value, ms(u.t_first_pcm), ms(u.t_first_audible), ms(u.t_done), gen,
                   u.samples / SAMPLE_RATE, self.player.underruns)
        )
        del self.metrics[:-500]

    # --- 定期処理 -----------------------------------------------------------
    def tick(self) -> None:
        self.player.service()
        now = self.clock()
        if self._connect_deadline is not None and now > self._connect_deadline:
            self._fatal("接続がタイムアウトしました")
            return
        if self._register is not None and now > self._register[1]:
            self._fatal("声の登録がタイムアウトしました")
            return
        u = self.active
        if u is not None and not u.received_all:
            if u.t_first_pcm is None and u.t_sent is not None and now - u.t_sent > FIRST_PCM_TIMEOUT:
                self._fatal("音声の生成がタイムアウトしました (最初の音声が届きません)")
                return
            if u.t_first_pcm is not None and now - u.last_activity > IDLE_TIMEOUT:
                self._fatal("音声の受信がタイムアウトしました")
                return
        if any(now > d for d in self.stopping.values()):
            self._fatal("停止処理がタイムアウトしました")

    # --- 出力モード ---------------------------------------------------------
    def set_mode(self, mode: OutputMode) -> SubmitResult:
        if mode == self.mode:
            return SubmitResult(True)
        self.cancel_all()  # 出力先変更時は必ず先に停止
        self.player.close()
        self.mode = OutputMode.PREVIEW
        if mode == OutputMode.CALL:
            try:
                self.player.ensure_output(OutputMode.CALL)
            except AudioError as e:
                self.player.close()
                self._emit()
                return SubmitResult(False, str(e))
        self.mode = mode
        self._emit()
        return SubmitResult(True)

    def set_devices(self, preview, call) -> None:
        self.cancel_all()
        self.player.set_devices(preview, call)  # 同一機器なら AudioError
        self.mode = OutputMode.PREVIEW  # 出力先を変える前に必ず停止し、いったん試聴のみに戻す
        if self.conn_state == "connected":
            self._enter_home_mode()
        self._emit()

    def _enter_home_mode(self) -> None:
        if self.home_mode != OutputMode.CALL or self.mode == OutputMode.CALL:
            return
        r = self.set_mode(OutputMode.CALL)
        if not r.ok:
            self._error(f"仮想マイクに出力できません: {r.reason}")

    # --- 声の登録 -----------------------------------------------------------
    def check_reference(self, wav_bytes: bytes, transcript: str) -> list[str]:
        """送信前の検証。問題があれば InvalidWav、注意事項は警告として返す。"""
        info = check_wav_bytes(wav_bytes)
        check_transcript(transcript)
        return info.warnings

    def register(self, wav_bytes: bytes, transcript: str) -> None:
        if self.conn_state != "connected":
            raise RuntimeError("サーバーに接続していません")
        if self._register is not None:
            raise RuntimeError("登録処理中です")
        self.check_reference(wav_bytes, transcript)
        self.cancel_all()
        rid = new_id()
        msg = Register(id=rid, wav_b64=base64.b64encode(wav_bytes).decode("ascii"), transcript=transcript.strip())
        self._register = (rid, self.clock() + REGISTER_TIMEOUT)
        self._register_gen += 1
        self.transport.send_text(encode_control(msg))
        self._emit()

    def release_profile(self) -> None:
        """プロファイル解除: 手元の参照を捨て、接続を閉じてサーバー側の参照も破棄させる。"""
        self.voice = None
        self._register = None
        self._invalidate_aizuchi()
        self.disconnect("プロファイルを解除しました。再接続後に再登録してください")

    # --- 相槌 ---------------------------------------------------------------
    def _invalidate_aizuchi(self) -> None:
        for s in self.aizuchi:
            s.pcm = None
            s.candidate = None
            s.voice_id = None

    def set_aizuchi_text(self, i: int, text: str) -> None:
        s = self.aizuchi[i]
        if s.text != text:
            self.aizuchi[i] = AizuchiSlot(text)

    def trigger_aizuchi(self, i: int) -> SubmitResult:
        s = self.aizuchi[i]
        if s.pcm is not None and self.voice is not None and s.voice_id == self.voice.voice_id:
            if self.player.is_audible():
                return SubmitResult(False, "再生中のため相槌を重ねません (Esc で止められます)")
            try:
                self.player.ensure_output(self.mode)
            except AudioError as e:
                return SubmitResult(False, str(e))
            cid = new_id()
            self._aizuchi_press[cid] = (self.clock(), self.player.underruns)
            self.player.play_clip(cid, s.pcm, front=True)  # 生成待ちの通常文に先行する
            self._emit()
            return SubmitResult(True)
        return self.submit(s.text)  # 未登録なら通常の合成

    def preview_aizuchi(self, i: int) -> SubmitResult:
        if self.mode != OutputMode.PREVIEW:
            return SubmitResult(False, "相槌の試聴は「試聴のみ」モードで行ってください")
        return self.submit(self.aizuchi[i].text, capture_slot=i)

    def commit_aizuchi(self, i: int) -> bool:
        s = self.aizuchi[i]
        if s.candidate is None or self.voice is None or s.voice_id != self.voice.voice_id:
            return False
        s.pcm, s.candidate = s.candidate, None
        self._emit("aizuchi")
        return True

    # --- テスト音 -----------------------------------------------------------
    def play_test_tone(self, seconds: float = 0.6, amplitude: float = 0.05) -> SubmitResult:
        if self.active is not None or not self.player.is_idle():
            return SubmitResult(False, "再生中です")
        try:
            self.player.ensure_output(self.mode)
        except AudioError as e:
            return SubmitResult(False, str(e))
        t = np.arange(int(SAMPLE_RATE * seconds)) / SAMPLE_RATE
        tone = (amplitude * 32767 * np.sin(2 * np.pi * 440 * t)).astype(np.int16)
        self.player.play_clip(new_id(), tone)
        return SubmitResult(True)

