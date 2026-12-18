"""サーバー単体: 認証、接続制限、fake の発話、登録、停止、障害注入 (starlette TestClient)。"""

from __future__ import annotations

import base64
import json
import logging
import threading
import uuid

import pytest
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from server.app import create_app
from server.engines.fake import FakeEngine, expected_output_samples
from shared import protocol as P
from shared.segment import split_text
from tests.conftest import make_wav


def nid():
    return str(uuid.uuid4())


@pytest.fixture
def engine():
    return FakeEngine()


@pytest.fixture
def client(engine, token):
    app = create_app(engine, token)
    with TestClient(app) as c:
        yield c


def connect(client, token, **headers):
    h = {"Authorization": f"Bearer {token}", **headers}
    return client.websocket_connect(P.SESSION_PATH, headers=h)


def handshake(ws):
    hello = P.decode_control(ws.receive_text())
    assert isinstance(hello, P.Hello) and hello.version == 1 and hello.engine == "fake"
    ready = P.decode_control(ws.receive_text())
    assert isinstance(ready, P.Ready) and ready.test
    return ready.voice_id


def recv_utterance(ws, uid):
    """start ... end を受け取り、(音声バイト列, フレーム数) を返す。"""
    m = P.decode_control(ws.receive_text())
    assert isinstance(m, P.Start) and m.id == uid
    chk = P.FrameSequenceChecker(uid)
    pcm = b""
    while True:
        msg = ws.receive()
        if msg.get("bytes") is not None:
            fid, seq, payload = P.decode_frame(msg["bytes"])
            assert fid == uid
            chk.accept(seq, payload)
            pcm += payload
            continue
        m = P.decode_control(msg["text"])
        assert isinstance(m, P.End), m
        chk.finish(m.frames)
        return pcm, m.frames


@pytest.mark.parametrize("hdr", [None, "Bearer wrong-token-xxxxxxxx", "Basic abc"])
def test_auth_rejected(client, hdr):
    headers = {"Authorization": hdr} if hdr else {}
    with pytest.raises(WebSocketDisconnect) as ei:
        with client.websocket_connect(P.SESSION_PATH, headers=headers) as ws:
            ws.receive_text()
    assert ei.value.code == 1008


def test_browser_origin_rejected(client, token):
    with pytest.raises(WebSocketDisconnect):
        with connect(client, token, Origin="https://evil.example") as ws:
            ws.receive_text()


def test_second_connection_rejected(client, token):
    with connect(client, token) as ws1:
        handshake(ws1)
        with pytest.raises(WebSocketDisconnect) as ei:
            with connect(client, token) as ws2:
                ws2.receive_text()
        assert ei.value.code == 1013
    # 1 本目を閉じれば再接続できる
    with connect(client, token) as ws3:
        handshake(ws3)


def test_speak_returns_known_length_sine(client, token):
    text = "明日は大学があるよ。"
    with connect(client, token) as ws:
        vid = handshake(ws)
        uid = nid()
        ws.send_text(P.encode_control(P.Speak(id=uid, voice_id=vid, text=text)))
        pcm, frames = recv_utterance(ws, uid)
    assert len(pcm) // 2 == expected_output_samples(split_text(text))
    assert frames == -(-len(pcm) // P.MAX_PAYLOAD_BYTES)


def test_long_text_multiple_segments(client, token, engine):
    text = ("今日はとても長い話をします、" * 6) + "終わり。" + "次の文です！"
    segs = split_text(text)
    assert len(segs) >= 3
    with connect(client, token) as ws:
        vid = handshake(ws)
        uid = nid()
        ws.send_text(P.encode_control(P.Speak(id=uid, voice_id=vid, text=text)))
        pcm, _ = recv_utterance(ws, uid)
    assert len(pcm) // 2 == expected_output_samples(segs)
    assert engine.calls == len(segs)


def test_register_and_old_voice_id(client, token):
    with connect(client, token) as ws:
        old = handshake(ws)
        rid = nid()
        wav = base64.b64encode(make_wav(4.0)).decode()
        ws.send_text(P.encode_control(P.Register(id=rid, wav_b64=wav, transcript="今日はいい天気ですね。")))
        ready = P.decode_control(ws.receive_text())
        assert isinstance(ready, P.Ready) and ready.id == rid and not ready.test
        # 旧 voice_id は無効
        sid = nid()
        ws.send_text(P.encode_control(P.Speak(id=sid, voice_id=old, text="こんにちは")))
        err = P.decode_control(ws.receive_text())
        assert isinstance(err, P.Error) and err.code == P.ErrorCode.NOT_READY and err.id == sid
        sid = nid()
        ws.send_text(P.encode_control(P.Speak(id=sid, voice_id=ready.voice_id, text="こんにちは")))
        recv_utterance(ws, sid)


@pytest.mark.parametrize(
    "wav_b64,transcript",
    [
        ("!!!not-base64", "t"),
        (base64.b64encode(b"RIFFbroken").decode(), "t"),
        (base64.b64encode(make_wav(4.0, amp=0.0)).decode(), "t"),
        (base64.b64encode(make_wav(4.0)).decode(), "   "),
    ],
)
def test_register_invalid(client, token, wav_b64, transcript):
    with connect(client, token) as ws:
        handshake(ws)
        rid = nid()
        ws.send_text(json.dumps({"type": "register", "id": rid, "wav_b64": wav_b64, "transcript": transcript}))
        err = P.decode_control(ws.receive_text())
        assert isinstance(err, P.Error) and err.code == P.ErrorCode.INVALID_AUDIO and err.id == rid


def test_gpu_oom_is_reported(client, token, engine):
    engine.fail_with = "oom"
    with connect(client, token) as ws:
        vid = handshake(ws)
        uid = nid()
        ws.send_text(P.encode_control(P.Speak(id=uid, voice_id=vid, text="あいうえお")))
        assert isinstance(P.decode_control(ws.receive_text()), P.Start)
        err = P.decode_control(ws.receive_text())
        assert isinstance(err, P.Error) and err.code == P.ErrorCode.GPU_OOM and err.retryable
        # 次の発話は普通に通る (自動再送はしない)
        uid2 = nid()
        ws.send_text(P.encode_control(P.Speak(id=uid2, voice_id=vid, text="あいうえお")))
        recv_utterance(ws, uid2)


def test_nonfinite_output_is_inference_failed(client, token, engine):
    engine.fail_with = "nan"
    with connect(client, token) as ws:
        vid = handshake(ws)
        uid = nid()
        ws.send_text(P.encode_control(P.Speak(id=uid, voice_id=vid, text="あいうえお")))
        assert isinstance(P.decode_control(ws.receive_text()), P.Start)
        msg = ws.receive()
        assert "text" in msg and msg.get("bytes") is None  # 音声は 1 フレームも出ない
        err = P.decode_control(msg["text"])
        assert err.code == P.ErrorCode.INFERENCE_FAILED and not err.retryable


def test_busy_and_cancel_while_generating(client, token, engine):
    engine.gate = threading.Event()
    with connect(client, token) as ws:
        vid = handshake(ws)
        uid = nid()
        ws.send_text(P.encode_control(P.Speak(id=uid, voice_id=vid, text="長めの文章です")))
        assert isinstance(P.decode_control(ws.receive_text()), P.Start)
        ws.send_text(P.encode_control(P.Speak(id=nid(), voice_id=vid, text="二件目")))
        busy = P.decode_control(ws.receive_text())
        assert busy.code == P.ErrorCode.BUSY
        ws.send_text(P.encode_control(P.Cancel(id=uid)))
        engine.gate.set()  # GPU が空く
        msg = ws.receive()
        assert msg.get("bytes") is None, "停止後の音声フレームが届いた"
        assert P.decode_control(msg["text"]) == P.Cancelled(id=uid)


def test_cancel_unknown_or_finished_is_idempotent(client, token):
    with connect(client, token) as ws:
        vid = handshake(ws)
        uid = nid()
        ws.send_text(P.encode_control(P.Speak(id=uid, voice_id=vid, text="短い")))
        recv_utterance(ws, uid)
        for _ in range(2):
            ws.send_text(P.encode_control(P.Cancel(id=uid)))
            assert P.decode_control(ws.receive_text()) == P.Cancelled(id=uid)


def test_bad_messages(client, token):
    with connect(client, token) as ws:
        handshake(ws)
        for raw in ["{", json.dumps({"type": "hello", "engine": "x", "model": "y"}), "x" * 9000]:
            ws.send_text(raw)
            assert P.decode_control(ws.receive_text()).code == P.ErrorCode.BAD_REQUEST
        ws.send_bytes(b"\0" * 40)
        assert P.decode_control(ws.receive_text()).code == P.ErrorCode.BAD_REQUEST


def test_logs_have_no_text_or_token(client, token, caplog):
    marker = "秘密の発話テキスト7f3a"
    caplog.set_level(logging.DEBUG)
    with connect(client, token) as ws:
        vid = handshake(ws)
        uid = nid()
        ws.send_text(P.encode_control(P.Speak(id=uid, voice_id=vid, text=marker)))
        recv_utterance(ws, uid)
        rid = nid()
        ws.send_text(P.encode_control(P.Register(id=rid, wav_b64="@@", transcript=marker)))
        ws.receive_text()
    joined = "\n".join(r.getMessage() for r in caplog.records)
    assert "speak id=" in joined and "chars=" in joined
    assert marker not in joined and token not in joined


def test_server_refuses_non_loopback():
    from server.__main__ import is_loopback, main

    assert is_loopback("127.0.0.1") and is_loopback("::1") and is_loopback("localhost")
    assert not is_loopback("0.0.0.0") and not is_loopback("192.168.1.2")
    with pytest.raises(SystemExit):
        main(["--host", "0.0.0.0"])


def test_server_requires_token(monkeypatch):
    from server.__main__ import main

    monkeypatch.delenv(P.TOKEN_ENV, raising=False)
    with pytest.raises(SystemExit):
        main(["--engine", "fake"])
