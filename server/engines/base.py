"""推論エンジンの共通インターフェース: prepare / synthesize / close。

すべてのメソッドはワーカースレッドから直列に呼ばれる。イベントループからは呼ばない。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable

import numpy as np


class GpuOutOfMemory(RuntimeError):
    """エンジン固有の OOM 例外をこの型に包んで送出してよい。"""


class Engine(ABC):
    name: str = "base"
    model_id: str = ""
    #: True のエンジンだけが hello 直後にテスト専用 voice を提供する (fake のみ)
    provides_test_voice: bool = False
    #: True なら語尾にフェードと部屋の音を付ける (音声モデル用。fake は波形をそのまま検証するため付けない)
    shape_tail: bool = False

    @abstractmethod
    def prepare(self, samples: np.ndarray, sample_rate: int, transcript: str) -> Any:
        """参照音声 (float32 mono) と書き起こしから再利用可能なプロンプトを作る。"""

    @abstractmethod
    def synthesize(self, prompt: Any, text: str) -> tuple[np.ndarray, int]:
        """1 区間を合成し (波形, サンプリング周波数) を返す。周波数は固定と仮定しない。"""

    def synthesize_stream(
        self,
        prompt: Any,
        text: str,
        on_chunk: Callable[[np.ndarray, int], None],
        should_stop: Callable[[], bool],
    ) -> None:
        """1 区間を合成し、できた部分から on_chunk(波形, 周波数) で渡す (ワーカースレッドで呼ばれる)。

        should_stop() が True になったら、できるだけ早く戻る。既定は全体を合成してから 1 回で渡す。
        """
        if should_stop():
            return
        wav, sr = self.synthesize(prompt, text)
        if not should_stop():
            on_chunk(wav, sr)

    def close(self) -> None:
        pass

    def test_prompt(self) -> Any:
        raise NotImplementedError

    def peak_vram_mb(self) -> float | None:
        return None

    def reset_peak_vram(self) -> None:
        pass


def is_oom(exc: BaseException) -> bool:
    if isinstance(exc, (GpuOutOfMemory, MemoryError)):
        return True
    name = type(exc).__name__
    if name == "OutOfMemoryError":  # torch.cuda.OutOfMemoryError / torch.OutOfMemoryError
        return True
    msg = str(exc).lower()
    return isinstance(exc, RuntimeError) and ("out of memory" in msg or "hip out of memory" in msg)


def create_engine(name: str, **opts: Any) -> Engine:
    if name == "fake":
        from server.engines.fake import FakeEngine

        return FakeEngine(**{k: v for k, v in opts.items() if k in ("delay_s", "model_id")})
    if name == "qwen":
        from server.engines.qwen import QwenEngine

        return QwenEngine(**{k: v for k, v in opts.items() if k != "delay_s"})
    raise ValueError(f"unknown engine: {name}")
