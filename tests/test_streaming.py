"""逐次生成: 区切って届く波形の変換、フレームの詰め直し、先に届くこと、生成中の停止。"""

from __future__ import annotations

import threading
import time
import uuid

import numpy as np
import pytest
from scipy.signal import resample_poly
from starlette.testclient import TestClient

from server.app import create_app
from server.audioproc import (
    TAIL_END_MS,
    TAIL_GAP_MS,
    FrameChunker,
    StreamingResampler,
    TailShaper,
    to_pcm16_48k,
)
from server.engines.fake import FakeEngine, expected_output_samples
from shared import protocol as P
from shared.segment import split_text
from tests.test_server import connect, handshake, recv_utterance


def nid():
    return str(uuid.uuid4())


@pytest.mark.parametrize("sr", [24000, 22050, 16000, 48000, 44100])
def test_streaming_resampler_matches_one_shot(sr):
    rng = np.random.default_rng(0)
    x = (rng.standard_normal(sr * 2) * 0.2).astype(np.float32)
    up, down = 48000 // np.gcd(48000, sr), sr // np.gcd(48000, sr)
    ref = resample_poly(x, up, down).astype(np.float32)
    rs = StreamingResampler(sr)
    out, pos = [], 0
    for n in rng.integers(1, 9000, size=200):
        if pos >= len(x):
            break
        out.append(rs.process(x[pos : pos + n]))
        pos += n
    out.append(rs.flush())
    y = np.concatenate(out)
    assert len(y) == len(ref)
    assert np.max(np.abs(y - ref)) < 1e-4


def test_frame_chunker_only_last_is_short():
    ch = FrameChunker(1920)
    frames = []
    for n in [100, 5000, 1, 3839, 7000]:
        frames += ch.push(b"\x01" * n)
    frames += ch.flush()
    assert all(len(f) == 1920 for f in frames[:-1]) and 0 < len(frames[-1]) <= 1920
    assert sum(map(len, frames)) == 100 + 5000 + 1 + 3839 + 7000


@pytest.fixture
def engine():
    return FakeEngine()


@pytest.fixture
def client(engine, token):
    with TestClient(create_app(engine, token)) as c:
        yield c


def test_multi_segment_odd_lengths_are_valid_frames(client, token):
    # 1 文目は 1920 バイトで割り切れない長さ。以前は文ごとに短いフレームを送り、クライアントが拒否していた
    text = "あいうえおかきくけこ。" + "さ" * 55 + "。"
    segs = split_text(text)
    assert len(segs) == 2 and (expected_output_samples(segs[:1]) * 2) % 1920 != 0
    with connect(client, token) as ws:
        vid = handshake(ws)
        uid = nid()
        ws.send_text(P.encode_control(P.Speak(id=uid, voice_id=vid, text=text)))
        pcm, _ = recv_utterance(ws, uid)  # FrameSequenceChecker が末尾以外の短縮を拒否する
    exp = b"".join(to_pcm16_48k(*FakeEngine().synthesize(None, s)) for s in segs)
    assert pcm == exp


def test_first_audio_arrives_before_generation_finishes(client, token, engine):
    engine.stream_delay_s = 0.15  # 0.32 秒分ごとに 0.15 秒かかる生成
    text = "これは逐次生成を確かめるための長めの文です"  # 21 文字 = 1.05 秒 = 4 区切り
    with connect(client, token) as ws:
        vid = handshake(ws)
        uid = nid()
        t0 = time.monotonic()
        ws.send_text(P.encode_control(P.Speak(id=uid, voice_id=vid, text=text)))
        assert isinstance(P.decode_control(ws.receive_text()), P.Start)
        first = ws.receive()
        t_first = time.monotonic() - t0
        assert first.get("bytes") is not None
        while True:
            msg = ws.receive()
            if msg.get("text"):
                assert isinstance(P.decode_control(msg["text"]), P.End)
                break
        t_end = time.monotonic() - t0
    assert t_first < 0.35, f"先頭の音声が遅い ({t_first:.2f}s)"
    assert t_end > 0.5 and t_first < t_end / 2


def test_cancel_during_streaming_generation(client, token, engine):
    engine.stream_delay_s = 0.3
    text = "止めるための長い文章です" * 3
    with connect(client, token) as ws:
        vid = handshake(ws)
        uid = nid()
        ws.send_text(P.encode_control(P.Speak(id=uid, voice_id=vid, text=text)))
        assert isinstance(P.decode_control(ws.receive_text()), P.Start)
        assert ws.receive().get("bytes") is not None  # 最初の区切りが届いた
        t0 = time.monotonic()
        ws.send_text(P.encode_control(P.Cancel(id=uid)))
        while True:
            msg = ws.receive()
            if msg.get("text"):
                break
        dt = time.monotonic() - t0
        assert P.decode_control(msg["text"]) == P.Cancelled(id=uid)
    assert dt < 0.6, f"生成中の停止が遅い ({dt:.2f}s)"
    assert engine.calls == 1


def _db(x):
    return 20 * np.log10(np.sqrt(np.mean(np.square(x))) + 1e-9)


def test_tail_shaper_fades_into_room_tone():
    x = (0.1 * np.sin(2 * np.pi * 200 * np.arange(48000) / 48000)).astype(np.float32)  # 途中で切れる声
    sh = TailShaper(rng=np.random.default_rng(0))
    y = np.concatenate([sh.process(c) for c in np.split(x, [100, 1500, 30000])] + [sh.finish(TAIL_END_MS)])
    assert len(y) == 48000 + 48 * TAIL_END_MS
    hold = 48 * 40
    assert np.array_equal(y[: 48000 - hold], x[:-hold])  # 語尾以外は変えない
    assert -62 < _db(y[48000 : 48000 + 2400]) < -50  # 声の直後は無音ではなく部屋の音
    assert abs(y[-1]) < 1e-4  # 最後は無音に落ち着く
    assert np.max(np.abs(np.diff(y))) <= np.max(np.abs(np.diff(x))) * 1.2  # 段差を作らない


def test_tail_shaper_release_and_short_input():
    sh = TailShaper()
    x = np.ones(10, dtype=np.float32)
    assert len(sh.process(x)) == 0 and np.array_equal(sh.release(), x)
    assert len(sh.finish(TAIL_END_MS)) == 0  # 音が無ければ何も足さない


@pytest.mark.parametrize("text,gap", [("あ" * 40 + "。" + "い" * 30 + "。", TAIL_GAP_MS), ("あ" * 70, 0)])
def test_tail_added_at_sentence_ends_only(client, token, engine, text, gap):
    engine.shape_tail = True
    segs = split_text(text)
    assert len(segs) == 2
    with connect(client, token) as ws:
        vid = handshake(ws)
        uid = nid()
        ws.send_text(P.encode_control(P.Speak(id=uid, voice_id=vid, text=text)))
        pcm, _ = recv_utterance(ws, uid)
    assert len(pcm) // 2 == expected_output_samples(segs) + 48 * (gap + TAIL_END_MS)
