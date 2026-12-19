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


class _StopGeneration(Exception):
    """生成ループ (HF generate) を途中で抜けるためにフックから送出する。"""


# 逐次生成の区切り (12.5 Hz のコーデックフレーム数)。RX 9070 XT で 1 フレーム約 55 ms、
# 4 フレームの変換が約 40 ms なので、4 フレーム (音声 320 ms) ごとに出すと再生より速く供給できる。
STREAM_FIRST_FRAMES = 4
STREAM_CHUNK_FRAMES = 4
# 区切って変換するときの左側の文脈。デコーダーは因果的 (スライディング窓 72) なので、
# 100 フレームあれば一度に変換した結果との差は SNR 約 32 dB、境目の段差も通常のサンプル差より小さい。
STREAM_CONTEXT_FRAMES = 100
CODEC_FPS = 12.5


def max_frames_for(text: str) -> int:
    """生成長の上限。サンプリングで終端が出ず話し続ける (短文で 13 秒など) のを防ぐ。

    日本語の発話はおおむね 1 秒 6〜8 文字。遅めに話しても収まるよう 1 文字 0.35 秒 + 1.5 秒とする。
    """
    seconds = 1.5 + 0.35 * len(text.strip())
    return max(12, int(seconds * CODEC_FPS))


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
    shape_tail = True

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL,
        revision: str | None = None,
        device: str | None = None,
        dtype: str | None = None,
        attn_implementation: str | None = None,
        language: str = "Japanese",
        use_miopen: bool = False,
        stream_first_frames: int = STREAM_FIRST_FRAMES,
        stream_chunk_frames: int = STREAM_CHUNK_FRAMES,
        stream_context_frames: int = STREAM_CONTEXT_FRAMES,
    ):
        import torch
        from qwen_tts import Qwen3TTSModel

        self._torch = torch
        self.stream_first_frames = max(1, int(stream_first_frames))
        self.stream_chunk_frames = max(1, int(stream_chunk_frames))
        self.stream_context_frames = max(0, int(stream_context_frames))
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
            prompt = self.model.create_voice_clone_prompt(
                ref_audio=(samples.astype(np.float32), int(sample_rate)),
                ref_text=transcript,
                x_vector_only_mode=False,
            )
        # 登録直後の 1 文目だけ GPU の初期化で遅くなる (最初のフレームまで約 0.9 秒 → 以降 0.07 秒)。
        # 捨てる合成を 1 回して、最初の発話から速く返せるようにする
        self.synthesize_stream(prompt, "はい。", lambda _w, _sr: None, lambda: False)
        return prompt

    def synthesize(self, prompt: Any, text: str) -> tuple[np.ndarray, int]:
        with self._torch.inference_mode():
            wavs, sr = self.model.generate_voice_clone(
                text=text, language=self.language, voice_clone_prompt=prompt, max_new_tokens=max_frames_for(text)
            )
        wav = wavs[0]
        if hasattr(wav, "detach"):
            wav = wav.detach().float().cpu().numpy()
        return np.asarray(wav), int(sr)

    def synthesize_stream(self, prompt: Any, text: str, on_chunk, should_stop) -> None:
        """生成ループの各ステップでコーデックフレームを受け取り、数フレームごとに波形へ変換して渡す。

        qwen-tts 0.1.1 には逐次出力の API がないため、talker の forward にフックを付けて
        各ステップの出力 hidden_states[-1] (16 コードブック分のコード) を取り出す。
        終端 (codec_eos) か停止指示でフックから例外を送り、generate の残り (全体の再変換) を省く。
        """
        torch = self._torch
        inner = self.model.model
        talker = inner.talker
        decoder = inner.speech_tokenizer.model.decoder
        up = int(decoder.total_upsample)
        tok = inner.speech_tokenizer.model
        sr = int(tok.get_output_sample_rate()) if hasattr(tok, "get_output_sample_rate") else 24000
        eos = int(inner.config.talker_config.codec_eos_token_id)
        ref = prompt[0].ref_code
        ref = ref.to(talker.device) if ref is not None else None
        ref_len = 0 if ref is None else int(ref.shape[0])
        codes: list = []
        state = {"emitted": 0, "done": False}
        limit = max_frames_for(text)

        def emit(final: bool) -> None:
            n_new = len(codes) - state["emitted"]
            if n_new <= 0:
                return
            gen = torch.stack(codes)
            full = gen if ref is None else torch.cat([ref, gen], dim=0)
            start = ref_len + state["emitted"]  # 今回出すフレームの位置 (full 内)
            c0 = max(0, start - self.stream_context_frames)
            wav = decoder(torch.clamp(full[c0:], min=0).T.unsqueeze(0))
            out = wav[0, 0, (start - c0) * up :].float().cpu().numpy()
            state["emitted"] = len(codes)
            on_chunk(out, sr)

        def hook(_mod, _args, out):
            hs = getattr(out, "hidden_states", None)
            if hs is None or hs[-1] is None or state["done"]:
                return
            if should_stop():
                raise _StopGeneration
            frame = hs[-1][0]
            if int(frame[0]) == eos:
                state["done"] = True
                emit(final=True)
                raise _StopGeneration  # 以降の全体変換は不要
            codes.append(frame.detach().clone())
            if len(codes) >= limit:
                state["done"] = True
                emit(final=True)
                log.warning("generation reached the length limit (%d frames); truncated", limit)
                raise _StopGeneration
            need = self.stream_first_frames if state["emitted"] == 0 else self.stream_chunk_frames
            if len(codes) - state["emitted"] >= need:
                emit(final=False)

        handle = talker.register_forward_hook(hook)
        try:
            with torch.inference_mode():
                self.model.generate_voice_clone(
                    text=text, language=self.language, voice_clone_prompt=prompt, max_new_tokens=limit + 2
                )
                if not state["done"] and not should_stop():
                    emit(final=True)  # 終端なしで最大長に達した場合
        except _StopGeneration:
            pass
        finally:
            handle.remove()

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
