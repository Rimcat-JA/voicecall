"""合成波形を送信形式 (48 kHz / mono / PCM16LE) に変換する。"""

from __future__ import annotations

from math import gcd

import numpy as np
from scipy.signal import resample_poly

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
