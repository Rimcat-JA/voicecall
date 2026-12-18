"""モック結合試験: 実サーバー (fake) + 実 WebSocket + SessionController + メモリ出力。

ネット接続・音声機器・本人データ・GPU は不要。
"""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from client.audio import DeviceKey, MemoryBackend, OutputMode, Player
from client.session import MAX_WAITING, SessionController
from client.transports import ThreadedTransport
from server.audioproc import to_pcm16_48k
from server.engines.fake import FakeEngine
from shared import protocol as P
from shared.segment import split_text
from tests.conftest import LiveServer, make_wav

HP = DeviceKey("MME", "Headphones", 2)
CABLE = DeviceKey("MME", "CABLE Input (VB-Audio Virtual Cable)", 2)


def expected_pcm(text: str) -> np.ndarray:
    eng = FakeEngine()
    parts = [np.frombuffer(to_pcm16_48k(*eng.synthesize(None, s)), "<i2") for s in split_text(text)]
    return np.concatenate(parts)


class Harness:
    def __init__(self, url: str, token: str):
        self.offset = 0.0
        self.be = MemoryBackend()
        self.player = Player(self.be)
        self.player.volume = 1.0
        self.player.set_devices(HP, CABLE)
        self.tr = ThreadedTransport(url, token)
        self.ctl = SessionController(self.tr, self.player, clock=lambda: time.monotonic() + self.offset)
        self.tr.handler = self.ctl
        self.sent: list[str] = []
        orig = self.tr.send_text
        self.tr.send_text = lambda s: (self.sent.append(s), orig(s))[1]

    def step(self, pump=True):
        self.tr.poll(0.002)
        if pump and self.be.current is not None and self.be.current.active:
            self.be.current.pump()
        self.ctl.tick()

    def run_until(self, cond, timeout=8.0, pump=True):
        t0 = time.time()
        while not cond():
            if time.time() - t0 > timeout:
                raise AssertionError("timeout waiting for condition")
            self.step(pump)

    def connect(self):
        self.ctl.connect()
        self.run_until(lambda: self.ctl.ready)

    def played(self, key: DeviceKey) -> np.ndarray:
        outs = [s.output()[:, 0] for s in self.be.streams if s.dev.key == key]
        x = np.concatenate(outs) if outs else np.zeros(0, np.float32)
        return np.round(x[x != 0] * 32768).astype(np.int32)

    def idle(self):
        return self.ctl.active is None and not self.ctl.queue and not self.ctl.stopping and self.player.is_idle()

    def sent_types(self):
        return [P.decode_control(s).type for s in self.sent]


@pytest.fixture
def h(live_server, token):
    hz = Harness(live_server.url, token)
    hz.connect()
    yield hz
    hz.tr.close()


def test_m0_roundtrip_preview_only(h):
    text = "明日は大学があるよ。"
    assert h.ctl.is_test_voice and h.ctl.mode == OutputMode.PREVIEW
    assert h.ctl.submit(text).ok
    h.run_until(h.idle)
    exp = expected_pcm(text)
    got = h.played(HP)
    assert np.array_equal(got, exp[exp != 0]), "サンプル数・順序が一致しない"
    assert len(h.played(CABLE)) == 0, "試聴が通話先に漏れた"
    m = h.ctl.metrics[-1]
    assert m.first_pcm_ms is not None and m.first_audible_ms >= m.first_pcm_ms and m.done_ms >= m.first_audible_ms


def test_call_mode_goes_only_to_cable(h):
    assert h.ctl.set_mode(OutputMode.CALL).ok
    assert h.ctl.submit("聞こえますか？").ok
    h.run_until(h.idle)
    assert len(h.played(CABLE)) > 0 and len(h.played(HP)) == 0


def test_queue_limits_and_order(h, live_server):
    live_server.engine.gate = threading.Event()
    texts = ["一件目。", "二件目です。", "三件目ですよ。", "四件目でございます。"]
    for t in texts:
        assert h.ctl.submit(t).ok
    assert h.ctl.waiting_count == MAX_WAITING
    r = h.ctl.submit("五件目")
    assert not r.ok and "満杯" in r.reason
    assert not h.ctl.submit("あ" * 201).ok
    assert h.ctl.submit("   \n ").ignored
    live_server.engine.gate.set()
    live_server.engine.gate = None
    h.run_until(h.idle)
    exp = np.concatenate([expected_pcm(t) for t in texts])
    assert np.array_equal(h.played(HP), exp[exp != 0])
    assert h.ctl.submit("あ" * 200).ok  # 200 文字はちょうど受け付ける


def test_cancel_before_receive_then_single_new_utterance(h, live_server):
    eng = live_server.engine
    eng.gate = threading.Event()
    h.ctl.submit("止められる文")
    h.run_until(lambda: h.ctl.active is not None)
    h.ctl.cancel_all()
    assert h.ctl.is_stopping
    eng.gate.set()
    eng.gate = None
    h.run_until(lambda: not h.ctl.is_stopping)
    assert len(h.played(HP)) == 0
    h.ctl.submit("新しい文。")
    h.run_until(h.idle)
    exp = expected_pcm("新しい文。")
    assert np.array_equal(h.played(HP), exp[exp != 0]), "新規発話がちょうど 1 回流れていない"


def test_cancel_during_playback_and_late_frames(h):
    long = "これは再生中に止めるための長めの文章です。" * 3
    h.ctl.submit(long)
    h.run_until(lambda: h.ctl.active is not None and h.ctl.active.t_first_audible is not None)
    old_id = h.ctl.active.id
    before = len(h.played(HP))
    h.ctl.cancel_all()
    # 停止後に旧 ID の遅延フレームを投入しても鳴らない
    for seq in range(200, 260):
        h.tr.inject("binary", P.encode_frame(old_id, seq, b"\x10\x10" * 960))
    h.run_until(lambda: not h.ctl.is_stopping and h.idle())
    for _ in range(20):
        h.step()
    assert len(h.played(HP)) == before, "停止後に旧音声が復帰した"
    assert "cancel" in h.sent_types()
    h.ctl.submit("次。")
    h.run_until(h.idle)
    exp = expected_pcm("次。")
    assert np.array_equal(h.played(HP)[before:], exp[exp != 0])


def test_cancel_right_after_end(h):
    text = "終わった直後に止める"
    h.ctl.submit(text)
    h.run_until(lambda: h.ctl.active is not None and h.ctl.active.received_all, pump=False)
    h.ctl.cancel_all()
    h.run_until(lambda: not h.ctl.is_stopping)
    assert len(h.played(HP)) == 0
    h.ctl.submit("一回だけ")
    h.run_until(h.idle)
    exp = expected_pcm("一回だけ")
    assert np.array_equal(h.played(HP), exp[exp != 0])


def test_gpu_oom_restores_text_without_retry(h, live_server):
    live_server.engine.fail_with = "oom"
    h.ctl.submit("失敗する文")
    h.ctl.submit("後ろの文")
    h.run_until(lambda: h.ctl.active is None and not h.ctl.queue)
    assert h.ctl.restore == ["失敗する文", "後ろの文"]
    assert "GPU" in h.ctl.last_error
    for _ in range(20):
        h.step()
    assert h.sent_types().count("speak") == 1, "自動再送してはいけない"
    assert len(h.played(HP)) == 0


def test_frame_gap_stops_playback(h, live_server):
    live_server.engine.delay_s = 0.5  # 2 区間目の生成中 (end 前) に不正フレームを入れる
    h.ctl.submit("あいうえおかきくけこ。" + "さしすせそ" * 12)
    h.run_until(lambda: h.ctl.active is not None and h.ctl.active.t_first_pcm is not None, pump=False)
    uid = h.ctl.active.id
    h.ctl.on_binary(P.encode_frame(uid, 9999, b"\0\0" * 960))
    assert h.ctl.active is None and "欠番" in h.ctl.last_error
    h.run_until(lambda: not h.ctl.is_stopping)
    assert len(h.played(HP)) == 0


def test_disconnect_returns_to_preview(live_server, token):
    hz = Harness(live_server.url, token)
    hz.connect()
    assert hz.ctl.set_mode(OutputMode.CALL).ok
    live_server.engine.gate = threading.Event()
    hz.ctl.submit("送信中に切れる")
    hz.run_until(lambda: hz.ctl.active is not None)
    live_server.__exit__()  # サーバー停止 = 切断
    hz.run_until(lambda: hz.ctl.conn_state == "disconnected", timeout=15)
    assert hz.ctl.mode == OutputMode.PREVIEW and hz.ctl.voice is None
    assert hz.ctl.restore == ["送信中に切れる"]
    assert len(hz.played(CABLE)) == 0


def test_timeout_full_stop(h, live_server):
    live_server.engine.gate = threading.Event()
    h.ctl.set_mode(OutputMode.CALL)
    h.ctl.submit("時間切れ")
    h.run_until(lambda: h.ctl.active is not None)
    h.offset += 31
    h.step()
    assert h.ctl.conn_state == "disconnected" and h.ctl.mode == OutputMode.PREVIEW
    assert "タイムアウト" in h.ctl.last_error


def test_device_unplug_during_call(h):
    h.ctl.set_mode(OutputMode.CALL)
    h.ctl.submit("抜かれる文章です。" * 4)
    h.run_until(lambda: h.ctl.active is not None and h.ctl.active.t_first_audible is not None)
    h.be.current.unplug()
    h.step()
    assert h.ctl.mode == OutputMode.PREVIEW and h.ctl.active is None
    assert "cancel" in h.sent_types()
    assert all(s.closed for s in h.be.streams), "既定出力などへ切り替わってはいけない"


def test_register_invalidates_old_voice_and_aizuchi(h):
    h.ctl.preview_aizuchi(0)
    h.run_until(h.idle)
    assert h.ctl.commit_aizuchi(0)
    old = h.ctl.voice.voice_id
    h.ctl.register(make_wav(4.0), "今日はいい天気ですね。")
    h.run_until(lambda: not h.ctl.registering)
    assert h.ctl.voice and h.ctl.voice.voice_id != old and not h.ctl.is_test_voice
    assert h.ctl.aizuchi[0].pcm is None, "プロファイル変更で相槌は無効化"


def test_aizuchi_from_memory(h, live_server):
    eng = live_server.engine
    assert h.ctl.preview_aizuchi(1).ok
    h.run_until(h.idle)
    assert h.ctl.aizuchi[1].candidate is not None
    assert h.ctl.commit_aizuchi(1)
    calls = eng.calls
    before = len(h.played(HP))
    assert h.ctl.trigger_aizuchi(1).ok
    h.run_until(h.idle)
    assert eng.calls == calls, "登録済み相槌はサーバーを使わない"
    exp = expected_pcm(h.ctl.aizuchi[1].text)
    assert np.array_equal(h.played(HP)[before:], exp[exp != 0])
    assert any(m.kind == "aizuchi" for m in h.ctl.metrics)
    # 再生中には重ねない
    h.ctl.submit("長い発話です。" * 3)
    h.run_until(lambda: h.player.is_audible())
    assert not h.ctl.trigger_aizuchi(1).ok


def test_aizuchi_precedes_waiting_normal(h, live_server):
    h.ctl.preview_aizuchi(0)
    h.run_until(h.idle)
    h.ctl.commit_aizuchi(0)
    live_server.engine.gate = threading.Event()
    h.ctl.submit("生成待ちの通常文")
    h.run_until(lambda: h.ctl.active is not None)
    before = len(h.played(HP))
    assert h.ctl.trigger_aizuchi(0).ok
    for _ in range(30):
        h.step()
    assert len(h.played(HP)) > before, "相槌が生成待ちの通常文に先行していない"
    live_server.engine.gate.set()
    live_server.engine.gate = None
    h.run_until(h.idle)


def test_unregistered_aizuchi_is_normal_synthesis(h):
    assert h.ctl.trigger_aizuchi(2).ok
    assert "speak" in h.sent_types()
    h.run_until(h.idle)


def test_mode_change_stops_everything(h, live_server):
    live_server.engine.gate = threading.Event()
    h.ctl.submit("一")
    h.ctl.submit("二")
    h.run_until(lambda: h.ctl.active is not None)
    h.ctl.set_mode(OutputMode.CALL)
    assert h.ctl.active is None and not h.ctl.queue and h.ctl.is_stopping
    live_server.engine.gate.set()
    live_server.engine.gate = None
    h.run_until(lambda: not h.ctl.is_stopping)
    for _ in range(10):
        h.step()
    assert len(h.played(CABLE)) == 0 and len(h.played(HP)) == 0


def test_bad_token_is_rejected(live_server):
    hz = Harness(live_server.url, "wrong-token-123456789")
    hz.ctl.connect()
    hz.run_until(lambda: hz.ctl.conn_state == "disconnected")
    assert "403" in hz.ctl.last_error and not hz.ctl.ready


def test_home_mode_virtual_mic_and_reconnect(live_server, token):
    hz = Harness(live_server.url, token)
    hz.ctl.home_mode = OutputMode.CALL
    hz.connect()
    assert hz.ctl.mode == OutputMode.CALL, "接続と同時に仮想マイクへ出力する"
    hz.ctl.submit("マイクから出る文")
    hz.run_until(hz.idle)
    assert len(hz.played(CABLE)) > 0 and len(hz.played(HP)) == 0
    hz.ctl.disconnect("test")
    assert hz.ctl.mode == OutputMode.PREVIEW  # 切断中は何も出さない
    hz.connect()
    assert hz.ctl.mode == OutputMode.CALL, "再接続後も仮想マイクに戻る"
    hz.ctl.set_devices(HP, CABLE)  # 機器変更後もいったん止めてから戻る
    assert hz.ctl.mode == OutputMode.CALL
    hz.tr.close()


def test_home_mode_without_cable_stays_preview(live_server, token):
    hz = Harness(live_server.url, token)
    hz.player.set_devices(HP, None)
    hz.ctl.home_mode = OutputMode.CALL
    hz.connect()
    assert hz.ctl.mode == OutputMode.PREVIEW and "仮想マイク" in hz.ctl.last_error
    hz.tr.close()
