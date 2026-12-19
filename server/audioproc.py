"""合成波形を送信形式 (48 kHz / mono / PCM16LE) に変換する。"""

from __future__ import annotations

from math import gcd

import numpy as np
from scipy.signal import lfilter, resample_poly

from shared.protocol import SAMPLE_RATE


class NonFiniteAudio(ValueError):
    pass


def to_mono_float(wav: np.ndarray) -> np.ndarray:
    x = np.asarray(wav)
    if np.issubdtype(x.dtype, np.integer):
        info = np.iinfo(x.dtype)
        x = x.astype(np.float32) / float(max(abs(info.min), info.max))
    else:
        x = x.astype(np.float32, copy=False)
    if x.ndim == 2:
        # (samples, ch) と (ch, samples) の両方を受け付ける。短い軸をチャンネルとみなす
        ch_axis = 0 if x.shape[0] < x.shape[1] else 1
        x = x.mean(axis=ch_axis)
    elif x.ndim != 1:
        raise ValueError("unsupported waveform shape")
    return x


def to_pcm16_48k(wav: np.ndarray, sample_rate: int) -> bytes:
    if sample_rate <= 0:
        raise ValueError("invalid sample rate")
    x = to_mono_float(wav)
    if not np.all(np.isfinite(x)):
        raise NonFiniteAudio("non-finite samples")
    if x.size == 0:
        return b""
    sr = int(sample_rate)
    if sr != SAMPLE_RATE:
        g = gcd(SAMPLE_RATE, sr)
        x = resample_poly(x, SAMPLE_RATE // g, sr // g).astype(np.float32)
    np.clip(x, -1.0, 1.0, out=x)
    return (x * 32767.0).round().astype("<i2").tobytes()


class StreamingResampler:
    """少しずつ届く波形を、一度にまとめて変換した場合と同じ結果になるよう 48 kHz に変換する。

    resample_poly は窓の端をゼロとみなすため、末尾 margin サンプルは次の入力が来るまで出力を保留する。
    出力は窓の左端を down の倍数にそろえ、全体を一度に変換した場合の同じ位置のサンプルを返す。
    """

    def __init__(self, sr_in: int, sr_out: int = SAMPLE_RATE, margin: int = 64):
        g = gcd(int(sr_out), int(sr_in))
        self.up, self.down = int(sr_out) // g, int(sr_in) // g
        self.sr_in = int(sr_in)
        self.margin = margin
        self._buf = np.zeros(0, dtype=np.float32)
        self._base = 0  # _buf[0] の入力全体での位置
        self._total = 0  # これまでの入力サンプル数
        self._out = 0  # 次に出す出力サンプルの位置

    def process(self, wav: np.ndarray) -> np.ndarray:
        x = to_mono_float(wav)
        if not np.all(np.isfinite(x)):
            raise NonFiniteAudio("non-finite samples")
        self._buf = np.concatenate([self._buf, x])
        self._total += len(x)
        return self._emit(self._total - self.margin, final=False)

    def flush(self) -> np.ndarray:
        return self._emit(self._total, final=True)

    def _emit(self, limit_in: int, final: bool) -> np.ndarray:
        if self.up == self.down:
            end = max(self._out, limit_in)
            y = self._buf[self._out - self._base : end - self._base]
            self._out = end
            self._trim(self._out)
            return y.copy()
        # 出力位置 j は入力位置 j*down/up に当たる。全体変換の出力長は ceil(n*up/down)
        j_end = -(-limit_in * self.up // self.down) if limit_in > 0 else 0
        if final:
            j_end = -(-self._total * self.up // self.down)
        if j_end <= self._out:
            return np.zeros(0, dtype=np.float32)
        a = max(0, self._out * self.down // self.up - self.margin)
        a -= a % self.down
        a = max(a, self._base)
        seg = self._buf[a - self._base :]
        y = resample_poly(seg, self.up, self.down).astype(np.float32)
        off = a * self.up // self.down
        out = y[self._out - off : j_end - off]
        self._out = j_end
        self._trim(max(0, self._out * self.down // self.up - 2 * self.margin))
        return out

    def _trim(self, keep_from: int) -> None:
        keep_from -= keep_from % self.down
        if keep_from > self._base:
            self._buf = self._buf[keep_from - self._base :]
            self._base = keep_from


def float_to_pcm16(x: np.ndarray) -> bytes:
    y = np.clip(x, -1.0, 1.0)
    return (y * 32767.0).round().astype("<i2").tobytes()


TAIL_FADE_MS = 40  # 語尾のフェード。この長さだけ出力を保留するため、長くすると音切れの余裕が減る
TAIL_END_MS = 350  # 発話の最後に足す部屋の音
TAIL_GAP_MS = 120  # 発話の途中の文末に足す部屋の音
TAIL_NOISE_DB = -55.0  # 参照音声の無音部 (実測 約 -48 dBFS) より少し小さくする


class TailShaper:
    """語尾がぱっと切れて聞こえるのを和らげる (48 kHz の float 波形用)。

    モデルの出力は、音が消えきらないうちに終わるか、数十 ms で完全な無音に落ちる。
    末尾をフェードさせ、重ねて小さな雑音 (部屋の音) を入れ、それも徐々に消す。
    末尾がどこかは終わるまで分からないので、常に TAIL_FADE_MS 分だけ出力を保留する。
    """

    def __init__(self, sr: int = SAMPLE_RATE, rng: np.random.Generator | None = None):
        self.sr = sr
        self._n_hold = sr * TAIL_FADE_MS // 1000
        self._held = np.zeros(0, dtype=np.float32)
        self._rng = rng or np.random.default_rng()

    def process(self, x: np.ndarray) -> np.ndarray:
        data = np.concatenate([self._held, x])
        n = max(0, len(data) - self._n_hold)
        self._held = data[n:]
        return data[:n]

    def release(self) -> np.ndarray:
        """文の途中で区切った区間の終わり: 加工せずに残りを出す。"""
        out, self._held = self._held, np.zeros(0, dtype=np.float32)
        return out

    def finish(self, tail_ms: int) -> np.ndarray:
        """文の終わり: 残りをフェードさせ、tail_ms 分の部屋の音を続ける。"""
        voice = self.release()
        if not len(voice):
            return voice
        n_tail = self.sr * tail_ms // 1000
        up = 0.5 - 0.5 * np.cos(np.pi * np.arange(1, len(voice) + 1) / len(voice))
        down = 0.5 + 0.5 * np.cos(np.pi * np.arange(1, n_tail + 1) / n_tail)
        noise = self._room_tone(len(voice) + n_tail) * np.concatenate([up, down])
        noise[: len(voice)] += voice * (1.0 - up)
        return noise.astype(np.float32)

    def _room_tone(self, n: int) -> np.ndarray:
        # 白色雑音は「サー」と目立つので、約 600 Hz より上を弱めて部屋の音に近づける
        a = float(np.exp(-2 * np.pi * 600 / self.sr))
        warm = self.sr // 50
        y = lfilter([1 - a], [1, -a], self._rng.standard_normal(n + warm))[warm:]
        return y * (10 ** (TAIL_NOISE_DB / 20) / (float(np.sqrt(np.mean(y**2))) + 1e-12))


class FrameChunker:
    """PCM バイト列を 1920 バイトのフレームに詰め直す。短いフレームは発話の最後の 1 つだけ。"""

    def __init__(self, frame_bytes: int):
        self.frame_bytes = frame_bytes
        self._carry = b""

    def push(self, pcm: bytes) -> list[bytes]:
        data = self._carry + pcm
        n = len(data) // self.frame_bytes * self.frame_bytes
        self._carry = data[n:]
        return [data[i : i + self.frame_bytes] for i in range(0, n, self.frame_bytes)]

    def flush(self) -> list[bytes]:
        rest, self._carry = self._carry, b""
        return [rest] if rest else []
