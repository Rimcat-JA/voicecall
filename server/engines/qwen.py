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
from typing import Any

import numpy as np

from server.engines.base import Engine

log = logging.getLogger("voicecall.qwen")

DEFAULT_MODEL = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"


def pick_device_and_dtype(device: str | None, dtype: str | None):
    import torch

    if device in (None, "auto"):
        # ROCm 版 PyTorch でも torch.cuda.* が HIP を指す
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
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
    ):
        import torch
        from qwen_tts import Qwen3TTSModel

        self._torch = torch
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
