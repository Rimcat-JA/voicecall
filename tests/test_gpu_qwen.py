"""任意の GPU 試験 (実モデル)。既定ではスキップする。

実行例 (推論用 venv で):
    $env:VOICECALL_GPU_TEST = "1"
    $env:VOICECALL_TEST_WAV = "C:\\path\\to\\ref.wav"        # 本人の録音。リポジトリには置かない
    $env:VOICECALL_TEST_TRANSCRIPT = "参照音声の正確な書き起こし"
    python -m pytest -q tests/test_gpu_qwen.py -s
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(os.environ.get("VOICECALL_GPU_TEST") != "1", reason="VOICECALL_GPU_TEST=1 のときだけ実行")


@pytest.fixture(scope="module")
def engine():
    from server.engines.qwen import prepare_rocm_env

    prepare_rocm_env()  # torch が HIP を初期化する前に (WSL2 の ROCm 用)
    torch = pytest.importorskip("torch")
    pytest.importorskip("qwen_tts")
    if os.environ.get("VOICECALL_ALLOW_CPU") != "1":
        assert torch.cuda.is_available(), "GPU が見つかりません (CPU で測るなら VOICECALL_ALLOW_CPU=1)"
    print(f"\ntorch={torch.__version__} cuda={torch.version.cuda} hip={getattr(torch.version, 'hip', None)} "
          f"available={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print("gpu:", torch.cuda.get_device_name(0))
        a = torch.randn(256, 256, device="cuda")
        assert torch.isfinite((a @ a).sum()).item()
    from server.engines.qwen import QwenEngine

    t0 = time.monotonic()
    eng = QwenEngine(model_id=os.environ.get("VOICECALL_MODEL", "Qwen/Qwen3-TTS-12Hz-0.6B-Base"),
                     device="cpu" if os.environ.get("VOICECALL_ALLOW_CPU") == "1" and not torch.cuda.is_available() else None,
                     revision=os.environ.get("VOICECALL_REVISION") or None)
    print(f"model load: {time.monotonic() - t0:.1f}s device={eng.device} dtype={eng.dtype_name}")
    yield eng
    eng.close()


@pytest.fixture(scope="module")
def prompt(engine):
    from shared.wavcheck import check_transcript, check_wav_bytes

    wav = os.environ.get("VOICECALL_TEST_WAV")
    tr = os.environ.get("VOICECALL_TEST_TRANSCRIPT")
    if not wav or not tr:
        pytest.skip("VOICECALL_TEST_WAV と VOICECALL_TEST_TRANSCRIPT が必要")
    info = check_wav_bytes(Path(wav).read_bytes())
    return engine.prepare(info.samples, info.sample_rate, check_transcript(tr))


def test_short_sentence(engine, prompt):
    from server.audioproc import to_pcm16_48k

    t0 = time.monotonic()
    wav, sr = engine.synthesize(prompt, "聞こえますか？")
    dt = time.monotonic() - t0
    assert sr > 0 and np.all(np.isfinite(np.asarray(wav, dtype=np.float32)))
    pcm = to_pcm16_48k(wav, sr)
    print(f"first synth {dt:.2f}s, audio {len(pcm) / 2 / 48000:.2f}s, sr={sr}, vram={engine.peak_vram_mb()}")


def test_twenty_in_a_row(engine, prompt):
    times = []
    for i in range(20):
        t0 = time.monotonic()
        wav, sr = engine.synthesize(prompt, "明日は大学があるよ。")
        times.append(time.monotonic() - t0)
        assert np.all(np.isfinite(np.asarray(wav, dtype=np.float32)))
    print(f"20 runs: median {np.median(times):.2f}s max {max(times):.2f}s vram_peak={engine.peak_vram_mb()}")
