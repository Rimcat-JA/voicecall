"""テスト用エンジン。既知の長さの低音量正弦波を返す。GPU・ネット・本人データ不要。

長さ = 文字数 × SECONDS_PER_CHAR 秒。出力は 24 kHz なので、サーバー側の 48 kHz 変換も同時に検証できる。
障害注入用の属性 (fail_with, gate, delay_s) はテストから直接操作する。
"""

from __future__ import annotations

import threading
import time
from typing import Any

import numpy as np

from server.engines.base import Engine, GpuOutOfMemory

FAKE_RATE = 24000
SECONDS_PER_CHAR = 0.05
AMPLITUDE = 0.1  # 約 -20 dBFS の低音量
FREQ_HZ = 440.0


def expected_output_samples(segments: list[str]) -> int:
    """48 kHz 変換後のサンプル数 (resample_poly で 24k→48k はちょうど 2 倍)。"""
    return sum(int(round(len(s) * SECONDS_PER_CHAR * FAKE_RATE)) * 2 for s in segments)


class _FakePrompt:
    __slots__ = ("label",)

    def __init__(self, label: str):
        self.label = label


class FakeEngine(Engine):
    name = "fake"
    provides_test_voice = True

    def __init__(self, delay_s: float = 0.0, model_id: str = "fake-sine"):
        self.model_id = model_id
        self.delay_s = float(delay_s)
        self.fail_with: str | None = None  # "oom" | "error" | "nan" を 1 回だけ発生
        self.gate: threading.Event | None = None  # セットされるまで合成を止める (停止競合試験用)
        self.calls = 0
        self.closed = False
        self.stream_delay_s = 0.0  # 逐次生成の区切りごとの擬似遅延

    def test_prompt(self) -> Any:
        return _FakePrompt("test")

    def prepare(self, samples: np.ndarray, sample_rate: int, transcript: str) -> Any:
        if self.delay_s:
            time.sleep(self.delay_s)
        self._maybe_fail()
        return _FakePrompt("registered")

    def synthesize(self, prompt: Any, text: str) -> tuple[np.ndarray, int]:
        self.calls += 1
        if self.gate is not None:
            self.gate.wait(timeout=30)
        if self.delay_s:
            time.sleep(self.delay_s)
        fault = self._maybe_fail()
        n = int(round(len(text) * SECONDS_PER_CHAR * FAKE_RATE))
        t = np.arange(n, dtype=np.float32) / FAKE_RATE
        wav = (AMPLITUDE * np.sin(2 * np.pi * FREQ_HZ * t)).astype(np.float32)
        if fault == "nan" and n:
            wav[n // 2] = np.nan
        return wav, FAKE_RATE

    def synthesize_stream(self, prompt, text, on_chunk, should_stop) -> None:
        """逐次生成を模擬する: 0.32 秒分ずつ (Qwen の 4 フレーム相当) 正弦波を渡す。

        stream_delay_s を設定すると区切りごとに待ち、生成中の停止を試験できる。
        出力をつなげると synthesize() と同じ波形になる。
        """
        wav, sr = self.synthesize(prompt, text)
        step = int(sr * 0.32)
        for off in range(0, len(wav), step):
            if should_stop():
                return
            if self.stream_delay_s:
                time.sleep(self.stream_delay_s)
            on_chunk(wav[off : off + step], sr)

    def _maybe_fail(self) -> str | None:
        fault, self.fail_with = self.fail_with, None
        if fault == "oom":
            raise GpuOutOfMemory("injected")
        if fault == "error":
            raise RuntimeError("injected")
        return fault

    def close(self) -> None:
        self.closed = True
