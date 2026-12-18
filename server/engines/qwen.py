"""Qwen3-TTS (Base) アダプター。

qwen-tts 0.1.1 の Qwen3TTSModel を使う (引数と戻り値は wheel のソースで確認済み)。
- from_pretrained(model_id, device_map=..., dtype=..., [attn_implementation], [revision])
- create_voice_clone_prompt(ref_audio=(np.ndarray, sr), ref_text=..., x_vector_only_mode=False)
  -> List[VoiceClonePromptItem]
- generate_voice_clone(text=..., language="Japanese", voice_clone_prompt=items)
  -> (List[np.ndarray], sr)

torch と qwen_tts は import を遅らせ、GPU のない端末でもモジュール読み込みだけは通るようにする。
"""

from __future__ import annotations

import logging
import os
from typing import Any

import numpy as np

from server.engines.base import Engine

log = logging.getLogger("voicecall.qwen")

DEFAULT_MODEL = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"


class NoGpuError(RuntimeError):
    pass


def prepare_rocm_env() -> None:
    """WSL2 の ROCm 7.2.x は HSA_ENABLE_DXG_DETECTION=1 がないと GPU (/dev/dxg) を見つけられない。

    torch が HIP を初期化する前に呼ぶ必要がある。ログインシェル以外 (サービスやスクリプト) から
    起動しても CPU に落ちないよう、サーバー自身で設定する。
    """
    try:
        with open("/proc/version", encoding="utf-8") as f:
            on_wsl = "microsoft" in f.read().lower()
    except OSError:
        return
    if on_wsl and os.path.exists("/dev/dxg"):
        os.environ.setdefault("HSA_ENABLE_DXG_DETECTION", "1")


def pick_device_and_dtype(device: str | None, dtype: str | None):
    prepare_rocm_env()
    import torch

    if device in (None, "auto"):
        # ROCm 版 PyTorch でも torch.cuda.* が HIP を指す
        if not torch.cuda.is_available():
            # CPU では 1 文に数秒かかり会話にならない。黙って CPU に落とさず、明示を求める
            raise NoGpuError("GPU が見つかりません。CPU で動かす場合は --device cpu を指定してください")
        device = "cuda:0"
    if dtype in (None, "auto"):
        if device.startswith("cuda"):
            bf16 = getattr(torch.cuda, "is_bf16_supported", lambda: False)()
            dtype = "bfloat16" if bf16 else "float16"
        else:
            dtype = "float32"
    torch_dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[dtype]
    return device, dtype, torch_dtype


class QwenEngine(Engine):
    name = "qwen"

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL,
        revision: str | None = None,
        device: str | None = None,
        dtype: str | None = None,
        attn_implementation: str | None = None,
        language: str = "Japanese",
        use_miopen: bool = False,
    ):
        import torch
        from qwen_tts import Qwen3TTSModel

        self._torch = torch
        if getattr(torch.version, "hip", None) and not use_miopen:
            # ROCm では音声デコーダーの畳み込みが MIOpen の遅い経路に入り、生成長が変わるたびに
            # カーネルの探索・コンパイルが走って 1 文 50 秒以上かかった (RX 9070 XT / ROCm 7.2.1 で実測)。
            # MIOpen を使わず PyTorch 標準の畳み込み (行列積) にすると 1〜3 秒になる。
            torch.backends.cudnn.enabled = False
            log.info("ROCm: MIOpen disabled for convolutions (use --miopen to enable)")
        self.model_id = model_id
        self.language = language
        self.device, self.dtype_name, torch_dtype = pick_device_and_dtype(device, dtype)
        kwargs: dict[str, Any] = {"device_map": self.device, "dtype": torch_dtype}
        if attn_implementation:  # FlashAttention は必須にしない。既定は transformers 任せ
            kwargs["attn_implementation"] = attn_implementation
        if revision:
            kwargs["revision"] = revision
        log.info("loading model=%s device=%s dtype=%s", model_id, self.device, self.dtype_name)
        self.model = Qwen3TTSModel.from_pretrained(model_id, **kwargs)

    def prepare(self, samples: np.ndarray, sample_rate: int, transcript: str) -> Any:
        with self._torch.inference_mode():
            return self.model.create_voice_clone_prompt(
                ref_audio=(samples.astype(np.float32), int(sample_rate)),
                ref_text=transcript,
                x_vector_only_mode=False,
            )

    def synthesize(self, prompt: Any, text: str) -> tuple[np.ndarray, int]:
        with self._torch.inference_mode():
            wavs, sr = self.model.generate_voice_clone(
                text=text, language=self.language, voice_clone_prompt=prompt
            )
        wav = wavs[0]
        if hasattr(wav, "detach"):
            wav = wav.detach().float().cpu().numpy()
        return np.asarray(wav), int(sr)

    def peak_vram_mb(self) -> float | None:
        if self.device.startswith("cuda"):
            return self._torch.cuda.max_memory_allocated() / (1024 * 1024)
        return None

    def reset_peak_vram(self) -> None:
        if self.device.startswith("cuda"):
            self._torch.cuda.reset_peak_memory_stats()

    def close(self) -> None:
        self.model = None
        if self.device.startswith("cuda"):
            self._torch.cuda.empty_cache()  # GPU メモリの完全消去は保証しない
