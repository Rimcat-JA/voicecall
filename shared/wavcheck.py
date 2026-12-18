"""声の登録に使う WAV の検証 (仕様 §4「声の登録と合成」)。

PCM16 / モノラル / 16〜48 kHz / 3〜30 秒 / 最大 4 MiB に限定し、破損・無音を拒否する。
ピークの飽和は拒否せず警告として返す。クライアント (送信前) とサーバー (受信時) の両方で使う。
"""

from __future__ import annotations

import io
import wave
from dataclasses import dataclass, field

import numpy as np

MAX_WAV_BYTES = 4 * 1024 * 1024
MIN_RATE, MAX_RATE = 16000, 48000
MIN_SECONDS, MAX_SECONDS = 3.0, 30.0
SILENCE_RMS = 1e-3  # float 換算 (-60 dBFS)
CLIP_LEVEL = 32767 * 0.999
CLIP_RATIO_WARN = 1e-4


class InvalidWav(ValueError):
    """理由は利用者に見せる短い日本語。ファイル名やパスは含めない。"""


@dataclass
class WavInfo:
    samples: np.ndarray  # float32, -1..1, mono
    sample_rate: int
    seconds: float
    warnings: list[str] = field(default_factory=list)


def check_wav_bytes(data: bytes) -> WavInfo:
    if not data:
        raise InvalidWav("WAV が空です")
    if len(data) > MAX_WAV_BYTES:
        raise InvalidWav("WAV が 4 MiB を超えています")
    try:
        with wave.open(io.BytesIO(data), "rb") as w:
            channels = w.getnchannels()
            width = w.getsampwidth()
            rate = w.getframerate()
            nframes = w.getnframes()
            comp = w.getcomptype()
            raw = w.readframes(nframes)
    except (wave.Error, EOFError, ValueError) as e:
        raise InvalidWav("WAV を読み取れません (破損または非対応の形式)") from e
    if comp != "NONE" or width != 2:
        raise InvalidWav("PCM16 の WAV のみ対応しています")
    if channels != 1:
        raise InvalidWav("モノラルの WAV のみ対応しています")
    if not MIN_RATE <= rate <= MAX_RATE:
        raise InvalidWav("サンプリング周波数は 16〜48 kHz にしてください")
    if len(raw) != nframes * 2 or nframes == 0:
        raise InvalidWav("WAV のデータ長が不正です (破損の可能性)")
    seconds = nframes / rate
    if not MIN_SECONDS <= seconds <= MAX_SECONDS:
        raise InvalidWav("長さは 3〜30 秒にしてください")
    pcm = np.frombuffer(raw, dtype="<i2")
    samples = (pcm.astype(np.float32) / 32768.0).copy()
    rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
    if rms < SILENCE_RMS:
        raise InvalidWav("ほぼ無音です")
    warnings: list[str] = []
    clipped = int(np.count_nonzero(np.abs(pcm.astype(np.int32)) >= CLIP_LEVEL))
    if clipped / len(pcm) > CLIP_RATIO_WARN:
        warnings.append("ピークが飽和しています。録音レベルを下げると声質が改善する場合があります")
    return WavInfo(samples=samples, sample_rate=rate, seconds=seconds, warnings=warnings)


def check_transcript(text: str) -> str:
    t = text.strip()
    if not t:
        raise InvalidWav("書き起こしが空です")
    return t
