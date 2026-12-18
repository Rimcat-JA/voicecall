"""応答時間の測定 (仕様 §7)。起動中のサーバーに接続し、クライアントの単調時計で計測する。

    python -m benchmarks.latency --label local                     # fake / 既存の登録なしで試験音声
    python -m benchmarks.latency --wav ref.wav --transcript-file ref.txt --label vast
    python -m benchmarks.latency --device "Headphones"             # 実機 (試聴先) に出して測る

既定はメモリ出力を実時間で駆動する (音声機器不要)。--device を指定した場合も出力は試聴モードのみ。
計測値: 送信受付→先頭 PCM 受信、送信受付→初回有音サンプルの出力予定、再生終了、生成時間、実時間係数。
最大 VRAM はサーバーログの vram_peak_mb を参照する (サーバー側でしか取れないため)。
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

from client.audio import DeviceInfo, DeviceKey, MemoryBackend, Player
from client.session import SessionController
from client.transports import ThreadedTransport
from shared.protocol import DEFAULT_URL, FRAME_SAMPLES, SAMPLE_RATE, TOKEN_ENV

PHRASES = [
    "うん、聞こえてるよ",
    "明日は大学があるよ",
    "午後3時に川崎駅で会おう",
    "そのPRはあとで確認するね",
    "ちょっと待って、今調べてみるね",
]
LONG = "これは停止の速さを測るための少し長めの文章です。最後まで読まずに止めます。"


def pct(xs, q):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def fmt(x):
    return "-" if x is None else f"{x:.0f}"


class Runner:
    def __init__(self, args):
        token = Path(args.token_file).read_text(encoding="utf-8").strip() if args.token_file else os.environ.get(TOKEN_ENV, "")
        if not token:
            sys.exit(f"トークンが必要です ({TOKEN_ENV} か --token-file)")
        if args.device:
            from client.audio import SoundDeviceBackend

            self.backend = SoundDeviceBackend()
            matches = [d for d in self.backend.list_devices() if args.device in d.key.name]
            if len(matches) != 1:
                sys.exit(f"--device に一致する出力機器が {len(matches)} 件です。より具体的に指定してください")
            key = matches[0].key
            self.realtime_memory = False
        else:
            key = DeviceKey("memory", "realtime", 2)
            self.backend = MemoryBackend([DeviceInfo(0, key)])
            self.realtime_memory = True
        self.player = Player(self.backend)
        self.player.set_devices(key, None)  # 通話先は設定しない = 試聴のみ
        self.tr = ThreadedTransport(args.url, token)
        self.ctl = SessionController(self.tr, self.player)
        self.tr.handler = self.ctl
        self._t_audio = None
        self._blocks = 0

    def step(self):
        self.tr.poll(0.001)
        if self.realtime_memory and self.backend.current is not None and self.backend.current.active:
            # メモリ出力を実時間 (20 ms ごと) で駆動する
            now = time.monotonic()
            if self._t_audio is None:
                self._t_audio, self._blocks = now, 0
            due = int((now - self._t_audio) * SAMPLE_RATE / FRAME_SAMPLES)
            while self._blocks < due:
                self.backend.current.pump()
                self.backend.current.chunks.clear()
                self._blocks += 1
        self.ctl.tick()

    def until(self, cond, timeout=120):
        t0 = time.monotonic()
        while not cond():
            if time.monotonic() - t0 > timeout:
                raise TimeoutError
            self.step()
            time.sleep(0.001)

    def idle(self):
        c = self.ctl
        return c.active is None and not c.queue and not c.stopping and self.player.is_idle()

    def speak(self, text):
        n = len(self.ctl.metrics)
        r = self.ctl.submit(text)
        if not r.ok:
            raise RuntimeError(r.reason)
        self.until(lambda: self.idle() and len(self.ctl.metrics) > n)
        if self.ctl.last_error and self.ctl.restore:
            raise RuntimeError(self.ctl.last_error)
        return self.ctl.metrics[-1]


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m benchmarks.latency")
    p.add_argument("--url", default=DEFAULT_URL)
    p.add_argument("--token-file")
    p.add_argument("--wav", help="声の登録に使う WAV (fake なら省略可)")
    p.add_argument("--transcript-file", help="書き起こしのテキストファイル")
    p.add_argument("--runs", type=int, default=10)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--device", help="試聴先の出力機器名の一部 (省略時はメモリ出力)")
    p.add_argument("--label", default="local", help="接続方式の記録用 (local / ssh-vast など)")
    p.add_argument("--json", help="結果を書き出す JSON のパス")
    p.add_argument("--preroll-ms", type=int, default=None, help="再生開始前にためる量 (既定はクライアントの既定値)")
    args = p.parse_args(argv)

    r = Runner(args)
    if args.preroll_ms is not None:
        r.player.preroll_samples = SAMPLE_RATE * args.preroll_ms // 1000
    t0 = time.monotonic()
    r.ctl.connect()
    r.until(lambda: r.ctl.conn_state == "connected", timeout=30)
    hello = r.ctl.hello
    if args.wav:
        if not args.transcript_file:
            sys.exit("--wav には --transcript-file が必要です")
        r.ctl.register(Path(args.wav).read_bytes(), Path(args.transcript_file).read_text(encoding="utf-8"))
        r.until(lambda: not r.ctl.registering, timeout=150)
    r.until(lambda: r.ctl.ready, timeout=10)
    connect_ms = (time.monotonic() - t0) * 1000
    print(f"engine={hello.engine} model={hello.model} voice={'test' if r.ctl.is_test_voice else 'registered'} "
          f"connect+register={connect_ms:.0f}ms")

    first = r.speak(PHRASES[0])  # 初回発話は別集計
    for _ in range(args.warmup):
        r.speak(PHRASES[1])
    under0 = r.player.underruns
    rows = []
    for phrase in PHRASES:
        ms = [r.speak(phrase) for _ in range(args.runs)]
        rows.append((phrase, ms))

    # 登録済み相槌 (メモリから再生) と停止
    res = r.ctl.preview_aizuchi(0)
    if not res.ok:
        sys.exit(f"相槌の試聴に失敗: {res.reason}")
    r.until(r.idle)
    if not r.ctl.commit_aizuchi(0):
        sys.exit(f"相槌の登録に失敗: {r.ctl.last_error}")
    az = []
    for _ in range(args.runs):
        n = len(r.ctl.metrics)
        res = r.ctl.trigger_aizuchi(0)
        if not res.ok:
            sys.exit(f"相槌の再生に失敗: {res.reason}")
        r.until(lambda: r.idle() and any(m.kind == "aizuchi" for m in r.ctl.metrics[n:]))
        az.append(next(m.first_audible_ms for m in r.ctl.metrics[n:] if m.kind == "aizuchi"))
    print("相槌の各回 (ms):", [round(x) for x in az])
    stop_local, stop_ack = [], []
    for _ in range(args.runs):
        r.ctl.submit(LONG)
        r.until(lambda: r.ctl.active is not None and r.ctl.active.t_first_audible is not None)
        t = time.monotonic()
        r.ctl.cancel_all()
        stop_local.append((time.monotonic() - t) * 1000)
        r.until(lambda: not r.ctl.stopping)
        stop_ack.append((time.monotonic() - t) * 1000)
        r.until(r.idle)

    all_m = [m for _, ms in rows for m in ms]
    result = {
        "machine": {"platform": platform.platform(), "python": platform.python_version(), "processor": platform.processor()},
        "engine": hello.engine, "model": hello.model, "connection": args.label,
        "output": args.device or "memory(realtime)",
        "dac_time": r.player.dac_time_available,
        "preroll_ms": r.player.preroll_samples * 1000 // SAMPLE_RATE,
        "first_utterance_ms": {"first_pcm": first.first_pcm_ms, "first_audible": first.first_audible_ms},
        "per_phrase": [],
        "overall": {
            "first_pcm_median": pct([m.first_pcm_ms for m in all_m], 0.5),
            "first_pcm_p95": pct([m.first_pcm_ms for m in all_m], 0.95),
            "first_audible_median": pct([m.first_audible_ms for m in all_m], 0.5),
            "first_audible_p95": pct([m.first_audible_ms for m in all_m], 0.95),
            "rtf_median": pct([(m.gen_ms / 1000) / m.audio_s for m in all_m if m.gen_ms and m.audio_s], 0.5),
            "underruns": r.player.underruns - under0,
        },
        "aizuchi_audible_ms": {"median": pct(az, 0.5), "p95": pct(az, 0.95)},
        "stop_ms": {"local_abort_median": pct(stop_local, 0.5), "server_ack_median": pct(stop_ack, 0.5),
                    "server_ack_p95": pct(stop_ack, 0.95)},
        "targets": {"first_audible_median_ms": 1000, "first_audible_p95_ms": 2000, "aizuchi_ms": 100, "stop_ms": 100},
    }
    print(f"\n{'phrase':<24} {'PCM med':>8} {'PCM p95':>8} {'out med':>8} {'out p95':>8} {'done med':>9} {'RTF':>6}")
    for phrase, ms in rows:
        rtf = pct([(m.gen_ms / 1000) / m.audio_s for m in ms if m.gen_ms and m.audio_s], 0.5)
        d = {
            "phrase_chars": len(phrase),
            "first_pcm_median": pct([m.first_pcm_ms for m in ms], 0.5),
            "first_pcm_p95": pct([m.first_pcm_ms for m in ms], 0.95),
            "first_audible_median": pct([m.first_audible_ms for m in ms], 0.5),
            "first_audible_p95": pct([m.first_audible_ms for m in ms], 0.95),
            "done_median": pct([m.done_ms for m in ms], 0.5),
            "rtf_median": rtf,
        }
        result["per_phrase"].append(d)
        print(f"{phrase:<24} {fmt(d['first_pcm_median']):>8} {fmt(d['first_pcm_p95']):>8} {fmt(d['first_audible_median']):>8}"
              f" {fmt(d['first_audible_p95']):>8} {fmt(d['done_median']):>9} {rtf or 0:>6.2f}")
    o = result["overall"]
    print(f"\n全体: 出力開始 中央値 {fmt(o['first_audible_median'])} ms / p95 {fmt(o['first_audible_p95'])} ms (目標 1000 / 2000)")
    print(f"相槌 (登録済み): 中央値 {fmt(result['aizuchi_audible_ms']['median'])} ms (目標 100)")
    print(f"停止: ローカル abort 中央値 {result['stop_ms']['local_abort_median']:.1f} ms, "
          f"サーバー応答 中央値 {fmt(result['stop_ms']['server_ack_median'])} ms")
    print(f"音切れ {o['underruns']} 回, RTF 中央値 {o['rtf_median'] or 0:.2f}, 出力 {result['output']}, "
          f"デバイス時刻 {'あり' if r.player.dac_time_available else 'なし (コールバック時刻で代用)'}")
    print("最大 VRAM はサーバーログの vram_peak_mb を参照してください。")
    if args.json:
        Path(args.json).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    r.tr.close()


if __name__ == "__main__":
    main()
