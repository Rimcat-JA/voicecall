"""通信仕様・区間分割・WAV 検証・波形変換の単体試験 (CPU のみ)。"""

from __future__ import annotations

import json
import uuid

import numpy as np
import pytest

from server.audioproc import NonFiniteAudio, to_pcm16_48k
from shared import protocol as P
from shared.segment import split_text
from shared.wavcheck import InvalidWav, check_transcript, check_wav_bytes
from tests.conftest import make_wav

U = str(uuid.uuid4())
V = str(uuid.uuid4())


# --- protocol ---------------------------------------------------------------
def test_roundtrip_all_messages():
    msgs = [
        P.Hello(engine="qwen", model="Qwen/Qwen3-TTS-12Hz-0.6B-Base"),
        P.Register(id=U, wav_b64="AAAA", transcript="今日はいい天気ですね。"),
        P.Ready(id=U, voice_id=V),
        P.Speak(id=U, voice_id=V, text="明日は大学があるよ。"),
        P.Start(id=U),
        P.End(id=U, frames=52),
        P.Cancel(id=U),
        P.Cancelled(id=U),
        P.Error.of(P.ErrorCode.GPU_OOM, U),
    ]
    for m in msgs:
        assert P.decode_control(P.encode_control(m)) == m
    err = json.loads(P.encode_control(msgs[-1]))
    assert err == {"type": "error", "id": U, "code": "GPU_OOM", "retryable": True}


@pytest.mark.parametrize(
    "obj",
    [
        {"type": "speak", "id": "s1", "voice_id": V, "text": "x"},  # UUID でない
        {"type": "speak", "id": U, "voice_id": V, "text": "   "},  # 空白のみ
        {"type": "speak", "id": U, "voice_id": V, "text": "あ" * 201},
        {"type": "speak", "id": U, "voice_id": V, "text": "x", "extra": 1},
        {"type": "nope", "id": U},
        {"id": U},
    ],
)
def test_invalid_control_rejected(obj):
    with pytest.raises(P.ProtocolError):
        P.decode_control(json.dumps(obj))


def test_error_message_does_not_echo_input():
    secret = "ひみつの本文XYZ"
    with pytest.raises(P.ProtocolError) as ei:
        P.decode_control(json.dumps({"type": "speak", "id": U, "voice_id": "bad", "text": secret}))
    assert secret not in str(ei.value)


def test_size_limits():
    big = json.dumps({"type": "speak", "id": U, "voice_id": V, "text": "x", "pad": "a" * 9000})
    with pytest.raises(P.ProtocolError, match="too large"):
        P.decode_control(big)
    reg = json.dumps({"type": "register", "id": U, "wav_b64": "A" * (5 * 1024 * 1024), "transcript": "t"})
    assert isinstance(P.decode_control(reg), P.Register)
    with pytest.raises(P.ProtocolError, match="too large"):
        P.decode_control(json.dumps({"type": "register", "id": U, "wav_b64": "A" * (7 * 1024 * 1024), "transcript": "t"}))


def test_allowed_types():
    with pytest.raises(P.ProtocolError):
        P.decode_control(P.encode_control(P.Hello(engine="fake", model="m")), allowed=P.CLIENT_TYPES)


def test_binary_frames():
    pcm = np.arange(2000, dtype="<i2").tobytes()  # 4000 bytes -> 1920, 1920, 160
    frames = list(P.iter_frames(U, pcm))
    assert len(frames) == 3
    chk = P.FrameSequenceChecker(U)
    got = b""
    for f in frames:
        fid, seq, payload = P.decode_frame(f)
        assert fid == U
        chk.accept(seq, payload)
        got += payload
    chk.finish(3)
    assert got == pcm
    # 先頭 16 バイトが UUID、次の 4 バイトが BE 連番
    assert frames[1][:16] == uuid.UUID(U).bytes and frames[1][16:20] == b"\x00\x00\x00\x01"


def test_frame_checker_errors():
    full = b"\0" * 1920
    c = P.FrameSequenceChecker(U)
    c.accept(0, full)
    with pytest.raises(P.ProtocolError):
        c.accept(2, full)  # 欠番
    c = P.FrameSequenceChecker(U)
    c.accept(0, full)
    with pytest.raises(P.ProtocolError):
        c.accept(0, full)  # 重複
    c = P.FrameSequenceChecker(U)
    c.accept(0, b"\0" * 100)
    with pytest.raises(P.ProtocolError):
        c.accept(1, full)  # 末尾以外の短縮
    c = P.FrameSequenceChecker(U)
    c.accept(0, full)
    with pytest.raises(P.ProtocolError):
        c.finish(2)  # end.frames 不一致
    with pytest.raises(P.ProtocolError):
        P.decode_frame(uuid.UUID(U).bytes + b"\0\0\0\0" + b"\0" * 3)  # 奇数長
    with pytest.raises(P.ProtocolError):
        P.decode_frame(uuid.UUID(U).bytes + b"\0\0\0\0" + b"\0" * 1922)  # 長すぎ
    with pytest.raises(ValueError):
        P.encode_frame(U, 0, b"")


# --- segment ----------------------------------------------------------------
def test_short_text_is_one_segment():
    assert split_text("明日は大学があるよ。") == ["明日は大学があるよ。"]
    assert split_text("うん、聞こえてるよ。そうだね！") == ["うん、聞こえてるよ。そうだね！"]
    assert split_text("   ") == []


def test_long_text_splits_on_sentences_and_keeps_punctuation():
    s1 = "今日は朝から大学に行って、午前中はずっと講義を受けていました。"
    s2 = "午後は研究室でミーティングがあったので、少し遅くなりそうです！"
    s3 = "本当に大丈夫？"
    segs = split_text(s1 + s2 + s3)
    assert segs == [s1, s2, s3]
    assert "".join(segs) == s1 + s2 + s3


def test_newline_and_closing_bracket():
    assert split_text("「行くよ。」と言った\n" + "あ" * 70) [0] == "「行くよ。」"
    segs = split_text("一行目\n\n二行目" + "い" * 60)
    assert segs[0] == "一行目" and all(segs)


def test_over_60_splits_on_comma_then_char_boundary():
    long = "、".join(["あいうえおかきくけこ"] * 8) + "。"  # 87 chars, no 。 until end
    segs = split_text(long)
    assert all(len(s) <= 60 for s in segs)
    assert "".join(segs) == long
    nobreak = "あ" * 150
    segs = split_text(nobreak)
    assert [len(s) for s in segs] == [60, 60, 30]


def test_decimal_point_not_split():
    t = "円周率はだいたい3.14です。" + "う" * 60
    assert split_text(t)[0] == "円周率はだいたい3.14です。"


def test_no_empty_segments():
    for t in ["。。。", "！？\n\n。", "a. b. c." + " " * 70]:
        assert all(s.strip() for s in split_text(t))


# --- wavcheck ---------------------------------------------------------------
def test_valid_wav():
    info = check_wav_bytes(make_wav(5.0, 24000))
    assert info.sample_rate == 24000 and abs(info.seconds - 5.0) < 1e-6 and info.samples.dtype == np.float32
    assert info.warnings == []


@pytest.mark.parametrize(
    "data,reason",
    [
        (b"", "空"),
        (b"RIFF0000WAVEjunk", "読み取れません"),
        (make_wav(5.0, channels=2), "モノラル"),
        (make_wav(2.0), "3〜30"),
        (make_wav(31.0, rate=16000), "3〜30"),
        (make_wav(5.0, rate=8000), "16〜48"),
        (make_wav(5.0, amp=0.0), "無音"),
        (make_wav(5.0, width=4), "PCM16"),
    ],
)
def test_invalid_wav(data, reason):
    with pytest.raises(InvalidWav, match=reason):
        check_wav_bytes(data)


def test_truncated_wav_rejected():
    data = make_wav(5.0)
    with pytest.raises(InvalidWav):
        check_wav_bytes(data[: len(data) // 2])


def test_wav_size_limit():
    with pytest.raises(InvalidWav, match="4 MiB"):
        check_wav_bytes(b"\0" * (4 * 1024 * 1024 + 1))


def test_saturation_warns():
    info = check_wav_bytes(make_wav(5.0, amp=1.5))
    assert info.warnings and "飽和" in info.warnings[0]


def test_transcript():
    with pytest.raises(InvalidWav):
        check_transcript("  \n")
    assert check_transcript(" こんにちは ") == "こんにちは"


# --- audioproc --------------------------------------------------------------
def test_resample_and_pcm():
    x = np.full(24000, 0.5, dtype=np.float32)
    pcm = to_pcm16_48k(x, 24000)
    assert len(pcm) == 48000 * 2
    y = np.frombuffer(pcm, "<i2")
    assert abs(int(y[24000]) - 16384) < 50


def test_stereo_to_mono_and_clip():
    x = np.stack([np.full(4800, 2.0), np.full(4800, 2.0)], axis=1).astype(np.float32)
    y = np.frombuffer(to_pcm16_48k(x, 48000), "<i2")
    assert len(y) == 4800 and y.max() == 32767
    y2 = np.frombuffer(to_pcm16_48k(x.T, 48000), "<i2")
    assert len(y2) == 4800


def test_nonfinite_rejected():
    x = np.zeros(100, np.float32)
    x[3] = np.inf
    with pytest.raises(NonFiniteAudio):
        to_pcm16_48k(x, 24000)


def test_odd_rate():
    pcm = to_pcm16_48k(np.zeros(22050, np.float32), 22050)
    assert abs(len(pcm) // 2 - 48000) <= 1


def test_qwen_length_limit_is_generous_but_bounded():
    from server.engines.qwen import CODEC_FPS, max_frames_for

    for text, natural_s in [("うん", 0.4), ("聞こえますか？", 1.2), ("あ" * 60, 9.0), ("あ" * 200, 30.0)]:
        cap_s = max_frames_for(text) / CODEC_FPS
        assert cap_s >= natural_s * 1.5  # ゆっくり話しても切れない
    assert max_frames_for("聞こえますか？") / CODEC_FPS < 5  # 13 秒の暴走は止まる
