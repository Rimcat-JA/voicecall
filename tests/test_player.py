"""プレーヤー: プリロール、順序、ゼロ埋め、音切れ、停止、機器照合 (メモリ出力)。"""

from __future__ import annotations

import numpy as np
import pytest

from client.audio import (
    PREROLL_SAMPLES,
    AudioError,
    DeviceInfo,
    DeviceKey,
    MemoryBackend,
    OutputMode,
    Player,
    auto_pick_cable,
    resolve_device,
)

HP = DeviceKey("MME", "Headphones", 2)
CABLE = DeviceKey("MME", "CABLE Input (VB-Audio Virtual Cable)", 2)


@pytest.fixture
def setup():
    be = MemoryBackend()
    p = Player(be)
    p.volume = 1.0
    p.set_devices(HP, CABLE)
    events = []
    p.on_audible = lambda c, t: events.append(("audible", c))
    p.on_done = lambda c, t: events.append(("done", c))
    p.on_error = lambda m: events.append(("error", m))
    return be, p, events


def ramp(n, start=1):
    return (np.arange(start, start + n) % 30000 + 1).astype(np.int16)


def drain(be, p, blocks):
    for _ in range(blocks):
        be.current.pump()
        p.service()


def test_order_count_and_stereo_dup(setup):
    be, p, ev = setup
    p.ensure_output(OutputMode.PREVIEW)
    x = ramp(5000)
    p.play_clip("a", x)
    drain(be, p, 10)
    out = be.current.output()
    assert out.shape[1] == 2 and np.array_equal(out[:, 0], out[:, 1])
    nz = out[:, 0][out[:, 0] != 0]
    assert len(nz) == 5000
    assert np.allclose(nz * 32768, x, atol=0.01)
    assert ev == [("audible", "a"), ("done", "a")]
    assert p.underruns == 0 and not np.isnan(out).any()


def test_preroll_60ms(setup):
    be, p, _ = setup
    p.ensure_output(OutputMode.PREVIEW)
    p.begin_clip("a")
    p.feed("a", ramp(PREROLL_SAMPLES - 960))
    out = be.current.pump()
    assert not out.any(), "60 ms 溜まる前に鳴った"
    p.feed("a", ramp(960))
    out = be.current.pump()
    assert out.any()


def test_short_final_clip_plays_immediately(setup):
    be, p, ev = setup
    p.ensure_output(OutputMode.PREVIEW)
    p.play_clip("a", ramp(300))  # 60 ms 未満でも終端があれば即再生
    out = be.current.pump()
    assert np.count_nonzero(out[:, 0]) == 300
    p.service()
    assert ("done", "a") in ev


def test_underrun_counted(setup):
    be, p, _ = setup
    p.ensure_output(OutputMode.PREVIEW)
    p.begin_clip("a")
    blocks = PREROLL_SAMPLES // 960 + 2
    p.feed("a", ramp(PREROLL_SAMPLES))
    drain(be, p, blocks)
    assert p.underruns == 1
    p.feed("a", ramp(PREROLL_SAMPLES))
    p.end_clip("a")
    drain(be, p, blocks)
    assert p.underruns == 1  # 正常な終端は音切れではない


def test_ring_limited_to_2s_and_backfills(setup):
    be, p, ev = setup
    p.ensure_output(OutputMode.PREVIEW)
    x = ramp(48000 * 3)
    p.play_clip("a", x)
    assert p.buffered_seconds() <= 2.0
    drain(be, p, 160)
    nz = be.current.output()[:, 0]
    assert np.count_nonzero(nz) == len(x)
    assert ("done", "a") in ev


def test_abort_discards_everything(setup):
    be, p, ev = setup
    p.ensure_output(OutputMode.PREVIEW)
    p.play_clip("a", ramp(20000))
    drain(be, p, 2)
    p.abort()
    assert p.is_idle() and p.buffered_seconds() == 0
    assert not be.current.active
    p.ensure_output(OutputMode.PREVIEW)
    out = be.current.pump()
    assert not out.any()
    p.service()
    assert ("done", "a") not in ev


def test_front_insert_before_unstarted_clip(setup):
    be, p, ev = setup
    p.ensure_output(OutputMode.PREVIEW)
    p.begin_clip("normal")  # 生成待ち (まだ音声なし)
    p.play_clip("aizuchi", ramp(1000), front=True)
    drain(be, p, 3)
    assert ev[:2] == [("audible", "aizuchi"), ("done", "aizuchi")]


def test_single_stream_and_mode_switch_closes_previous(setup):
    be, p, _ = setup
    p.ensure_output(OutputMode.PREVIEW)
    first = be.current
    p.ensure_output(OutputMode.CALL)
    assert first.closed and be.current.dev.key == CABLE
    assert sum(1 for s in be.streams if not s.closed) == 1


def test_same_device_forbidden():
    p = Player(MemoryBackend())
    with pytest.raises(AudioError):
        p.set_devices(HP, HP)


def test_no_default_fallback():
    be = MemoryBackend()
    p = Player(be)
    p.set_devices(HP, None)
    with pytest.raises(AudioError):
        p.ensure_output(OutputMode.CALL)
    assert be.streams == []


def test_device_resolution_none_or_duplicate():
    devs = [DeviceInfo(0, HP), DeviceInfo(1, CABLE), DeviceInfo(2, CABLE)]
    assert resolve_device(HP, devs).index == 0
    assert resolve_device(CABLE, devs) is None  # 重複
    assert resolve_device(DeviceKey("MME", "Gone", 2), devs) is None
    p = Player(MemoryBackend(devs))
    p.set_devices(HP, CABLE)
    with pytest.raises(AudioError, match="再選択"):
        p.ensure_output(OutputMode.CALL)


def test_unsupported_format_rejected():
    be = MemoryBackend()
    be.unsupported.add(1)
    p = Player(be)
    p.set_devices(HP, CABLE)
    with pytest.raises(AudioError):
        p.ensure_output(OutputMode.CALL)


def test_unplug_reports_error_and_closes(setup):
    be, p, ev = setup
    p.ensure_output(OutputMode.CALL)
    p.play_clip("a", ramp(20000))
    be.current.unplug()
    p.service()
    assert ev[-1][0] == "error"
    assert p.stream_mode is None and be.current is None


def test_volume_applied_on_write(setup):
    be, p, _ = setup
    p.volume = 0.5
    p.ensure_output(OutputMode.PREVIEW)
    p.play_clip("a", np.full(3000, 16384, np.int16))
    drain(be, p, 4)
    out = be.current.output()[:, 0]
    assert np.isclose(out[out != 0].max(), 0.25, atol=1e-3)


def test_auto_pick_cable_prefers_wasapi_and_checks_format():
    devs = [
        DeviceInfo(0, DeviceKey("MME", "CABLE Input (VB-Audio Virtual C", 2)),
        DeviceInfo(1, DeviceKey("Windows WASAPI", "CABLE Input (VB-Audio Virtual Cable)", 2)),
        DeviceInfo(2, DeviceKey("Windows WASAPI", "Speakers", 2)),
    ]
    be = MemoryBackend(devs)
    assert auto_pick_cable(be).hostapi == "Windows WASAPI"
    be.unsupported.add(1)  # 48 kHz で開けなければ次の候補へ
    assert auto_pick_cable(be).hostapi == "MME"
    assert auto_pick_cable(MemoryBackend([devs[2]])) is None


def test_preroll_is_configurable(setup):
    be, p, _ = setup
    p.preroll_samples = 2880  # 60 ms
    p.ensure_output(OutputMode.PREVIEW)
    p.begin_clip("a")
    p.feed("a", ramp(2880))
    assert be.current.pump().any()
