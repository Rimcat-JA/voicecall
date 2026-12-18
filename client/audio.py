"""出力機器の列挙・照合と、有限長バッファによる再生 (仕様 §2, §4)。

安全上の約束:
- 出力ストリームは常に 1 本だけ。試聴先と通話先を同時に鳴らさない。
- 機器はホスト API・名前・チャンネル数で照合し、候補なし・重複なら開かない。既定出力へ自動で切り替えない
  (sounddevice に device=None を渡すと既定出力になるため、必ず index を明示する)。
- 出力コールバックはメモリからのコピーとゼロ埋めだけを行う。音量・チャンネル複製は書き込み側で済ませる。
"""

from __future__ import annotations

import collections
import enum
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

import numpy as np

from shared.protocol import FRAME_SAMPLES, SAMPLE_RATE

RING_SECONDS = 2.0
# 仕様の初期値は 60 ms。逐次生成では生成速度が再生速度とほぼ同じ (RX 9070 XT で実時間係数 0.9〜1.3) のため、
# 60 ms だと音切れが多い。500 ms ためると出力開始は約 0.73 秒で音切れ 0 回だった (2026-12-19 実測)
DEFAULT_PREROLL_MS = 500
PREROLL_SAMPLES = SAMPLE_RATE * DEFAULT_PREROLL_MS // 1000
MAX_PENDING_SECONDS = 90.0  # 受信済み・未再生の上限 (200 文字の発話に十分)


class OutputMode(str, enum.Enum):
    PREVIEW = "preview"  # 試聴: ヘッドホン
    CALL = "call"  # 通話送信: CABLE Input


class AudioError(Exception):
    """利用者に見せる短い日本語。"""


@dataclass(frozen=True)
class DeviceKey:
    hostapi: str
    name: str
    channels: int

    def label(self) -> str:
        return f"{self.name} ({self.hostapi}, {self.channels}ch)"

    def to_dict(self) -> dict:
        return {"hostapi": self.hostapi, "name": self.name, "channels": self.channels}

    @classmethod
    def from_dict(cls, d: dict | None) -> "DeviceKey | None":
        if not d:
            return None
        try:
            return cls(str(d["hostapi"]), str(d["name"]), int(d["channels"]))
        except (KeyError, TypeError, ValueError):
            return None


@dataclass(frozen=True)
class DeviceInfo:
    index: int
    key: DeviceKey


def resolve_device(key: DeviceKey | None, devices: list[DeviceInfo]) -> DeviceInfo | None:
    """完全一致がちょうど 1 件の時だけ返す。0 件・重複は None (再選択を求める)。"""
    if key is None:
        return None
    hits = [d for d in devices if d.key == key]
    return hits[0] if len(hits) == 1 else None


def output_channels(key: DeviceKey) -> int:
    return 2 if key.channels >= 2 else 1


CABLE_PREFIX = "CABLE Input"
HOSTAPI_PREFERENCE = ["Windows WASAPI", "Windows DirectSound", "MME"]


def auto_pick_cable(backend: "Backend") -> DeviceKey | None:
    """仮想マイク用の再生デバイス (VB-CABLE の CABLE Input) を探す。

    1 つのホスト API に候補がちょうど 1 件あり、48 kHz で開けるものだけを返す。見つからなければ None。
    """
    devs = backend.list_devices()
    for api in HOSTAPI_PREFERENCE:
        cands = [d for d in devs if d.key.hostapi == api and d.key.name.startswith(CABLE_PREFIX)]
        if len(cands) != 1:
            continue
        try:
            backend.check(cands[0], output_channels(cands[0].key))
        except AudioError:
            continue
        return cands[0].key
    return None


# --- バックエンド -------------------------------------------------------------


class Stream(Protocol):
    active: bool

    def start(self) -> None: ...
    def abort(self) -> None: ...
    def close(self) -> None: ...


class Backend(Protocol):
    def list_devices(self) -> list[DeviceInfo]: ...
    def check(self, dev: DeviceInfo, channels: int) -> None: ...
    def open(self, dev: DeviceInfo, channels: int, callback: Callable, finished: Callable[[], None]) -> Stream: ...


class SoundDeviceBackend:
    def __init__(self):
        import sounddevice as sd  # PortAudio が無い環境では呼び出し側で AudioError に変換

        self.sd = sd

    def list_devices(self) -> list[DeviceInfo]:
        sd = self.sd
        apis = sd.query_hostapis()
        out = []
        for i, d in enumerate(sd.query_devices()):
            if d["max_output_channels"] > 0:
                out.append(DeviceInfo(i, DeviceKey(apis[d["hostapi"]]["name"], d["name"], int(d["max_output_channels"]))))
        return out

    def check(self, dev: DeviceInfo, channels: int) -> None:
        try:
            self.sd.check_output_settings(device=dev.index, channels=channels, dtype="float32", samplerate=SAMPLE_RATE)
        except Exception as e:  # noqa: BLE001
            raise AudioError(f"出力機器が 48 kHz / {channels}ch / float32 に対応していません") from e

    def open(self, dev, channels, callback, finished):
        stream = self.sd.OutputStream(
            device=dev.index,  # 既定出力 (None) は決して使わない
            samplerate=SAMPLE_RATE,
            channels=channels,
            dtype="float32",
            blocksize=FRAME_SAMPLES,
            latency="low",
            callback=callback,
            finished_callback=finished,
        )
        return stream


class MemoryStream:
    """テスト用: pump() でコールバックを同期的に駆動し、出力をメモリに貯める。"""

    def __init__(self, dev: DeviceInfo, channels: int, callback, finished):
        self.dev = dev
        self.channels = channels
        self.callback = callback
        self.finished = finished
        self.active = False
        self.closed = False
        self.chunks: list[np.ndarray] = []

    def start(self):
        self.active = True

    def abort(self):
        self.active = False

    def close(self):
        self.active = False
        self.closed = True

    def pump(self, frames: int = FRAME_SAMPLES, time_info: Any = None) -> np.ndarray:
        out = np.full((frames, self.channels), np.nan, dtype=np.float32)
        if not self.active:
            return np.zeros((0, self.channels), np.float32)
        self.callback(out, frames, time_info, None)
        self.chunks.append(out.copy())
        return out

    def output(self) -> np.ndarray:
        return np.concatenate(self.chunks) if self.chunks else np.zeros((0, self.channels), np.float32)

    def unplug(self):
        """機器抜去を模擬する。"""
        self.active = False
        self.finished()


class MemoryBackend:
    def __init__(self, devices: list[DeviceInfo] | None = None):
        self.devices = devices if devices is not None else [
            DeviceInfo(0, DeviceKey("MME", "Headphones", 2)),
            DeviceInfo(1, DeviceKey("MME", "CABLE Input (VB-Audio Virtual Cable)", 2)),
        ]
        self.streams: list[MemoryStream] = []
        self.unsupported: set[int] = set()

    def list_devices(self):
        return list(self.devices)

    def check(self, dev, channels):
        if dev.index in self.unsupported:
            raise AudioError("対応していない形式です")

    def open(self, dev, channels, callback, finished):
        s = MemoryStream(dev, channels, callback, finished)
        self.streams.append(s)
        return s

    @property
    def current(self) -> MemoryStream | None:
        live = [s for s in self.streams if not s.closed]
        return live[-1] if live else None


# --- リングバッファ -----------------------------------------------------------


class RingBuffer:
    def __init__(self, capacity: int, channels: int):
        self.buf = np.zeros((capacity, channels), dtype=np.float32)
        self.cap = capacity
        self.r = 0
        self.size = 0

    @property
    def free(self) -> int:
        return self.cap - self.size

    def write(self, x: np.ndarray) -> int:
        n = min(len(x), self.free)
        w = (self.r + self.size) % self.cap
        first = min(n, self.cap - w)
        self.buf[w : w + first] = x[:first]
        if n > first:
            self.buf[: n - first] = x[first:n]
        self.size += n
        return n

    def read_into(self, out: np.ndarray) -> int:
        n = min(len(out), self.size)
        first = min(n, self.cap - self.r)
        out[:first] = self.buf[self.r : self.r + first]
        if n > first:
            out[first:n] = self.buf[: n - first]
        self.r = (self.r + n) % self.cap
        self.size -= n
        return n

    def clear(self) -> None:
        self.r = 0
        self.size = 0


# --- プレーヤー -------------------------------------------------------------


@dataclass
class _Clip:
    id: str
    pending: collections.deque = field(default_factory=collections.deque)
    pending_samples: int = 0
    finished: bool = False  # 呼び出し側が終端を通知した
    end_written: bool = False  # 終端までリングに書き込んだ
    started_writing: bool = False
    audible_marked: bool = False
    fed_samples: int = 0


class Player:
    """1 本の出力ストリームと 2 秒のリングバッファで、クリップを先着順に再生する。

    UI スレッドから feed/service を呼び、オーディオスレッドのコールバックはコピーだけを行う。
    イベント (有音開始・再生完了・音切れ・機器エラー) は service() 内で UI スレッドに届ける。
    """

    def __init__(self, backend: Backend, clock: Callable[[], float] = time.monotonic):
        self.backend = backend
        self.clock = clock
        self.devices: dict[OutputMode, DeviceKey | None] = {OutputMode.PREVIEW: None, OutputMode.CALL: None}
        self.volume = 0.8
        # 再生開始前 (と音切れ後の再開前) にためる量。逐次生成で生成速度が再生速度に近いときは増やす
        self.preroll_samples = PREROLL_SAMPLES
        self.stream_mode: OutputMode | None = None
        self.channels = 1
        self._stream: Stream | None = None
        self._lock = threading.Lock()
        self._ring = RingBuffer(int(SAMPLE_RATE * RING_SECONDS), 2)
        self._clips: list[_Clip] = []  # 再生順
        self._written_total = 0
        self._read_total = 0
        self._markers: collections.deque = collections.deque()  # (abs_pos, kind, clip_id)
        self._ended_upto = 0
        self._prerolling = True
        self._events: collections.deque = collections.deque()
        self.underruns = 0
        self.dac_time_available: bool | None = None
        self._expect_active = False
        # コールバック (UI スレッドで呼ぶ)
        self.on_audible: Callable[[str, float], None] = lambda cid, t: None
        self.on_done: Callable[[str, float], None] = lambda cid, t: None
        self.on_error: Callable[[str], None] = lambda msg: None

    # 機器設定 ------------------------------------------------------------
    def set_devices(self, preview: DeviceKey | None, call: DeviceKey | None) -> None:
        if preview is not None and preview == call:
            raise AudioError("試聴先と仮想マイク (CABLE Input) に同じ機器は選べません")
        self.close()  # 出力先変更時は必ず先に停止
        self.devices = {OutputMode.PREVIEW: preview, OutputMode.CALL: call}

    def ensure_output(self, mode: OutputMode) -> None:
        if self.stream_mode == mode and self._stream is not None:
            if not self._stream.active:
                self._reset_buffers()
                self._expect_active = True
                self._stream.start()
            return
        self.close()
        key = self.devices.get(mode)
        if key is None:
            raise AudioError("出力機器が選ばれていません。設定で選択してください")
        other = self.devices[OutputMode.CALL if mode == OutputMode.PREVIEW else OutputMode.PREVIEW]
        if other is not None and other == key:
            raise AudioError("試聴先と仮想マイク (CABLE Input) に同じ機器は選べません")
        dev = resolve_device(key, self.backend.list_devices())
        if dev is None:
            raise AudioError("選択した出力機器が見つからないか重複しています。再選択してください")
        ch = output_channels(key)
        self.backend.check(dev, ch)
        self.channels = ch
        with self._lock:
            self._ring = RingBuffer(int(SAMPLE_RATE * RING_SECONDS), ch)
        self._reset_buffers()
        self._stream = self.backend.open(dev, ch, self._callback, self._finished)
        self.stream_mode = mode
        self._expect_active = True
        self._stream.start()

    def close(self) -> None:
        s, self._stream = self._stream, None
        self.stream_mode = None
        self._expect_active = False
        if s is not None:
            try:
                s.abort()
            finally:
                s.close()
        self._reset_buffers()

    # 再生 ----------------------------------------------------------------
    def begin_clip(self, clip_id: str, front: bool = False) -> None:
        clip = _Clip(clip_id)
        if front:
            # まだ 1 サンプルもリングに書いていないクリップより前に割り込む
            pos = next((i for i, c in enumerate(self._clips) if not c.started_writing), len(self._clips))
            self._clips.insert(pos, clip)
        else:
            self._clips.append(clip)

    def feed(self, clip_id: str, pcm16: np.ndarray) -> None:
        clip = self._find(clip_id)
        if clip is None or clip.finished:
            return
        if self._pending_total() + len(pcm16) > MAX_PENDING_SECONDS * SAMPLE_RATE:
            raise AudioError("受信した音声が多すぎます")
        x = pcm16.astype(np.float32) * (self.volume / 32768.0)
        if self.channels > 1:
            x = np.repeat(x[:, None], self.channels, axis=1)
        else:
            x = x[:, None]
        clip.pending.append(x)
        clip.pending_samples += len(x)
        self._transfer()

    def end_clip(self, clip_id: str) -> None:
        clip = self._find(clip_id)
        if clip is not None:
            clip.finished = True
            self._transfer()

    def play_clip(self, clip_id: str, pcm16: np.ndarray, front: bool = False) -> None:
        self.begin_clip(clip_id, front=front)
        self.feed(clip_id, pcm16)
        self.end_clip(clip_id)

    def abort(self) -> None:
        """即時停止: デバイスを abort し、バッファとクリップをすべて捨てる。"""
        if self._stream is not None:
            self._expect_active = False
            self._stream.abort()
        self._reset_buffers()

    def has_clip(self, clip_id: str) -> bool:
        return self._find(clip_id) is not None

    def is_audible(self) -> bool:
        """何かを再生中 (リングに書き込み始めたクリップがある)。"""
        return any(c.started_writing for c in self._clips)

    def is_idle(self) -> bool:
        return not self._clips

    def buffered_seconds(self) -> float:
        with self._lock:
            return self._ring.size / SAMPLE_RATE

    def service(self) -> None:
        """UI スレッドから定期的に呼ぶ: リングへの補充とイベント配送。"""
        if self._expect_active and self._stream is not None and not self._stream.active:
            self._expect_active = False
            self._events.append(("error", "出力機器が停止しました (抜去・切断の可能性)", 0.0))
        self._transfer()
        while self._events:
            kind, cid, t = self._events.popleft()
            if kind == "audible":
                self.on_audible(cid, t)
            elif kind == "done":
                self._clips = [c for c in self._clips if c.id != cid]
                self.on_done(cid, t)
                self._transfer()
            elif kind == "error":
                self.abort()
                self.close()
                self.on_error(cid)

    # 内部 ----------------------------------------------------------------
    def _find(self, cid: str) -> _Clip | None:
        return next((c for c in self._clips if c.id == cid), None)

    def _pending_total(self) -> int:
        return sum(c.pending_samples for c in self._clips)

    def _reset_buffers(self) -> None:
        with self._lock:
            self._ring.clear()
            self._markers.clear()
            self._written_total = 0
            self._read_total = 0
            self._ended_upto = 0
            self._prerolling = True
            self._events.clear()
        self._clips = []

    def _transfer(self) -> None:
        if self._stream is None:
            return
        for clip in self._clips:
            if clip.end_written:
                continue
            while clip.pending:
                chunk = clip.pending[0]
                with self._lock:
                    n = self._ring.write(chunk)
                    if n and not clip.audible_marked:
                        nz = np.flatnonzero(np.abs(chunk[:n, 0]) > 1e-4)
                        if len(nz):
                            self._markers.append((self._written_total + int(nz[0]), "audible", clip.id))
                            clip.audible_marked = True
                    self._written_total += n
                if n:
                    clip.started_writing = True
                    clip.pending_samples -= n
                    clip.fed_samples += n
                if n < len(chunk):
                    clip.pending[0] = chunk[n:]
                    return  # リングが満杯: 次の service() で続きを書く (背圧)
                clip.pending.popleft()
            if not clip.finished:
                return  # このクリップの続きを待つ。後続クリップは書かない
            with self._lock:
                if not clip.audible_marked:  # 有音サンプルのないクリップ
                    self._markers.append((self._written_total, "silent", clip.id))
                    clip.audible_marked = True
                self._markers.append((self._written_total, "done", clip.id))
                self._ended_upto = self._written_total
            clip.started_writing = True
            clip.end_written = True

    def _finished(self) -> None:
        # PortAudio のスレッドから呼ばれる。abort/close による正常停止は _expect_active で区別する
        if self._expect_active:
            self._events.append(("error", "出力機器が停止しました (抜去・切断の可能性)", 0.0))

    def _callback(self, outdata, frames, time_info, status) -> None:  # オーディオスレッド
        now = self.clock()
        offset_s = 0.0
        if time_info is not None:
            try:
                dac, cur = time_info.outputBufferDacTime, time_info.currentTime
                if dac > 0 and cur > 0:
                    offset_s = max(0.0, dac - cur)
                    self.dac_time_available = True
                else:
                    self.dac_time_available = False
            except AttributeError:
                self.dac_time_available = False
        with self._lock:
            ring = self._ring
            if self._prerolling and (ring.size >= self.preroll_samples or (ring.size and self._ended_upto > self._read_total)):
                self._prerolling = False
            if self._prerolling:
                n = 0
            else:
                n = ring.read_into(outdata)
            if n < frames:
                outdata[n:] = 0
            start = self._read_total
            self._read_total += n
            if n < frames and not self._prerolling:
                if self._ended_upto < self._written_total:  # 終端前に枯渇した = 音切れ
                    self.underruns += 1
                self._prerolling = True
            while self._markers:
                pos, kind, cid = self._markers[0]
                # audible: その位置のサンプルを出力し終えた / done・silent: 位置まで読み終えた
                if pos >= self._read_total if kind == "audible" else pos > self._read_total:
                    break
                self._markers.popleft()
                t = now + offset_s + max(0, pos - start) / SAMPLE_RATE
                self._events.append(("audible" if kind == "silent" else kind, cid, t))
