"""FastAPI の WebSocket サーバー (仕様 §5)。

- 認証: Authorization: Bearer <token> を定数時間比較。不正・欠落は accept 前に拒否 (HTTP 403)。
- 許可していないブラウザー Origin と 2 接続目も拒否。
- 受信と送信は別タスク。送信は優先度付きキューで、受信ループは決して待たされない。
- ログには所要時間・文字数・エラーコードだけを書く。本文、書き起こし、音声、トークンは書かない。
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import hmac
import itertools
import logging
import time
from contextlib import asynccontextmanager
from typing import Any, Iterable

import numpy as np
from fastapi import FastAPI, WebSocket
from starlette.websockets import WebSocketDisconnect

from server.audioproc import (
    TAIL_END_MS,
    TAIL_GAP_MS,
    FrameChunker,
    NonFiniteAudio,
    StreamingResampler,
    TailShaper,
    float_to_pcm16,
)
from server.engines.base import Engine, is_oom
from server.worker import Worker
from shared.protocol import (
    CLIENT_TYPES,
    MAX_PAYLOAD_BYTES,
    PROTOCOL_VERSION,
    SESSION_PATH,
    Cancel,
    Cancelled,
    End,
    Error,
    ErrorCode,
    Hello,
    ProtocolError,
    Ready,
    Register,
    Speak,
    Start,
    decode_control,
    encode_control,
    encode_frame,
    new_id,
)
from shared.segment import ends_sentence, split_text
from shared.wavcheck import InvalidWav, check_transcript, check_wav_bytes

log = logging.getLogger("voicecall.server")

SEND_WINDOW_FRAMES = 100  # 送信待ちの音声フレーム上限 (2 秒分)。超えると生成側が待つ


def classify(exc: BaseException) -> ErrorCode:
    if isinstance(exc, InvalidWav):
        return ErrorCode.INVALID_AUDIO
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
        return ErrorCode.TIMEOUT
    if is_oom(exc):
        return ErrorCode.GPU_OOM
    return ErrorCode.INFERENCE_FAILED


class ServerState:
    def __init__(self, engine: Engine, token: str, allowed_origins: Iterable[str], register_timeout: float):
        if not token:
            raise ValueError("token is required")
        self.engine = engine
        self.worker = Worker(engine)
        self._token = token.encode("utf-8")
        self.allowed_origins = {o.rstrip("/") for o in allowed_origins}
        self.register_timeout = register_timeout
        self.active_session: "Session | None" = None

    def authorized(self, header: str | None) -> bool:
        if not header or not header.startswith("Bearer "):
            return False
        return hmac.compare_digest(header[len("Bearer ") :].encode("utf-8"), self._token)

    def origin_ok(self, origin: str | None) -> bool:
        # ブラウザーは必ず Origin を付ける。ネイティブクライアントは付けない
        if not origin:
            return True
        return origin.rstrip("/") in self.allowed_origins


class Session:
    def __init__(self, state: ServerState, ws: WebSocket):
        self.state = state
        self.ws = ws
        self.engine = state.engine
        self.worker = state.worker
        self.voices: dict[str, Any] = {}
        self.cancelled: set[str] = set()
        self.job: asyncio.Task | None = None
        self.job_id: str | None = None
        self.register_task: asyncio.Task | None = None
        self.closed = False
        # 優先度 0: 受信ループ発の制御 (即時)、1: 発話ジョブの start/音声/end (順序を保つ)
        self._q: asyncio.PriorityQueue = asyncio.PriorityQueue()
        self._order = itertools.count()
        self._bin_slots = asyncio.Semaphore(SEND_WINDOW_FRAMES)

    # --- 送信 ---------------------------------------------------------------
    def send_now(self, msg) -> None:
        self._q.put_nowait((0, next(self._order), "text", encode_control(msg), None))

    def send_ordered(self, msg, job_id: str) -> None:
        self._q.put_nowait((1, next(self._order), "text", encode_control(msg), job_id))

    async def send_frame(self, data: bytes, job_id: str) -> None:
        await self._bin_slots.acquire()  # 背圧: 送信が詰まれば生成側がここで待つ
        self._q.put_nowait((1, next(self._order), "bytes", data, job_id))

    async def _sender(self) -> None:
        while True:
            _prio, _n, kind, payload, job_id = await self._q.get()
            if kind == "bytes":
                self._bin_slots.release()
            if job_id is not None and job_id in self.cancelled:
                continue  # 停止済みの発話は送らない
            if kind == "bytes":
                await self.ws.send_bytes(payload)
            else:
                await self.ws.send_text(payload)

    # --- 本体 ---------------------------------------------------------------
    async def run(self) -> None:
        await self.ws.accept()
        sender = asyncio.create_task(self._sender())
        try:
            self.send_now(Hello(version=PROTOCOL_VERSION, engine=self.engine.name, model=self.engine.model_id))
            if self.engine.provides_test_voice:
                vid = new_id()
                self.voices[vid] = self.engine.test_prompt()
                self.send_now(Ready(id=new_id(), voice_id=vid, test=True))
            await self._receive_loop(sender)
        finally:
            self.closed = True
            for jid in [self.job_id] if self.job_id else []:
                self.cancelled.add(jid)
            for t in (self.job, self.register_task):
                if t and not t.done():
                    t.cancel()
            sender.cancel()
            self.voices.clear()  # 参照を破棄する (GPU メモリの完全消去は保証しない)

    async def _receive_loop(self, sender: asyncio.Task) -> None:
        while True:
            recv = asyncio.ensure_future(self.ws.receive())
            done, _ = await asyncio.wait({recv, sender}, return_when=asyncio.FIRST_COMPLETED)
            if sender in done:
                recv.cancel()
                exc = sender.exception()
                if exc and not isinstance(exc, (WebSocketDisconnect, RuntimeError, OSError)):
                    log.warning("sender stopped: %s", type(exc).__name__)
                return
            msg = recv.result()
            if msg["type"] == "websocket.disconnect":
                return
            if msg.get("bytes") is not None:
                self.send_now(Error.of(ErrorCode.BAD_REQUEST))
                continue
            try:
                m = decode_control(msg.get("text") or "", allowed=CLIENT_TYPES)
            except ProtocolError as e:
                log.info("rejected control message: %s", e)
                self.send_now(Error.of(ErrorCode.BAD_REQUEST))
                continue
            if isinstance(m, Register):
                self._on_register(m)
            elif isinstance(m, Speak):
                self._on_speak(m)
            elif isinstance(m, Cancel):
                self._on_cancel(m)

    # --- 登録 ---------------------------------------------------------------
    def _on_register(self, m: Register) -> None:
        if self.job is not None or (self.register_task and not self.register_task.done()):
            self.send_now(Error.of(ErrorCode.BUSY, m.id))
            return
        self.register_task = asyncio.create_task(self._run_register(m))

    async def _run_register(self, m: Register) -> None:
        t0 = time.monotonic()
        code: ErrorCode | None = None
        try:
            try:
                wav = base64.b64decode(m.wav_b64, validate=True)
            except (binascii.Error, ValueError) as e:
                raise InvalidWav("Base64 が不正です") from e
            info = check_wav_bytes(wav)
            del wav
            transcript = check_transcript(m.transcript)
            prompt = await asyncio.wait_for(
                self.worker.prepare(info.samples, info.sample_rate, transcript), self.state.register_timeout
            )
            if self.closed:
                return  # 切断後に完了した登録は捨てる
            vid = new_id()
            self.voices = {vid: prompt}  # 新しい登録で古い voice_id は無効になる
            self.send_now(Ready(id=m.id, voice_id=vid))
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 - 内部例外は外へ出さずコードに変換
            code = classify(e)
            if not self.closed:
                self.send_now(Error.of(code, m.id))
        finally:
            log.info("register id=%s ms=%d result=%s", m.id, (time.monotonic() - t0) * 1000, code.value if code else "ok")

    # --- 発話 ---------------------------------------------------------------
    def _on_speak(self, m: Speak) -> None:
        if self.job is not None or (self.register_task and not self.register_task.done()):
            self.send_now(Error.of(ErrorCode.BUSY, m.id))
            return
        prompt = self.voices.get(m.voice_id)
        if prompt is None:
            self.send_now(Error.of(ErrorCode.NOT_READY, m.id))
            return
        self.job_id = m.id
        self.job = asyncio.create_task(self._run_speak(m.id, prompt, m.text))

    async def _send_frames(self, jid: str, payloads: list[bytes], st: dict) -> None:
        for payload in payloads:
            if jid in self.cancelled:
                return
            await self.send_frame(encode_frame(jid, st["frames"], payload), jid)
            if st["first_ms"] is None:
                st["first_ms"] = (time.monotonic() - st["t0"]) * 1000
            st["frames"] += 1
            st["samples"] += len(payload) // 2

    async def _run_speak(self, jid: str, prompt: Any, text: str) -> None:
        """区間ごとに逐次合成し、できた部分から 48 kHz の PCM フレームにして送る。

        エンジンはワーカースレッドで synthesize_stream を実行し、on_chunk で波形の断片を渡す。
        断片はイベントループのキューに移し、ここで変換・送信する。停止は should_stop で
        エンジンに伝わり、フレーム生成の合間に中断される。
        """
        st = {"t0": time.monotonic(), "frames": 0, "samples": 0, "tail": 0, "first_ms": None}
        segments = split_text(text)
        n_chars = len(text)
        del text
        gen_s = 0.0
        code: ErrorCode | None = None
        loop = asyncio.get_running_loop()
        chunker = FrameChunker(MAX_PAYLOAD_BYTES)
        done = object()

        def should_stop() -> bool:
            return jid in self.cancelled or self.closed

        self.engine.reset_peak_vram()
        try:
            self.send_ordered(Start(id=jid), jid)
            for i, seg in enumerate(segments):
                if jid in self.cancelled:
                    break
                q: asyncio.Queue = asyncio.Queue()

                def on_chunk(wav, sr, q=q) -> None:  # ワーカースレッドから呼ばれる
                    loop.call_soon_threadsafe(q.put_nowait, (wav, int(sr)))

                g0 = time.monotonic()
                fut = asyncio.ensure_future(self.worker.run(self.engine.synthesize_stream, prompt, seg, on_chunk, should_stop))
                fut.add_done_callback(lambda _f, q=q: q.put_nowait(done))
                resampler: StreamingResampler | None = None
                shaper = TailShaper() if self.engine.shape_tail else None
                while True:
                    item = await q.get()
                    if item is done:
                        break
                    if jid in self.cancelled:
                        continue  # 停止後に届いた断片は捨てる
                    wav, sr = item
                    if resampler is None:
                        resampler = StreamingResampler(sr)
                    elif sr != resampler.sr_in:
                        raise ValueError("sample rate changed within a segment")
                    x = resampler.process(wav)
                    if shaper is not None:
                        x = shaper.process(x)
                    await self._send_frames(jid, chunker.push(float_to_pcm16(x)), st)
                await fut  # エンジンの例外はここで受け取る
                gen_s += time.monotonic() - g0
                if resampler is not None and jid not in self.cancelled:
                    x = resampler.flush()
                    if shaper is not None:
                        x = shaper.process(x)
                        last = i == len(segments) - 1
                        if last or ends_sentence(seg):
                            tail_ms = TAIL_END_MS if last else TAIL_GAP_MS
                            end = shaper.finish(tail_ms)
                            st["tail"] += 48 * tail_ms if len(end) else 0
                        else:
                            end = shaper.release()  # 長い文を途中で区切った所は加工しない
                        x = np.concatenate([x, end])
                    await self._send_frames(jid, chunker.push(float_to_pcm16(x)), st)
            if jid not in self.cancelled:
                await self._send_frames(jid, chunker.flush(), st)  # 短いフレームは発話の最後だけ
                self.send_ordered(End(id=jid, frames=st["frames"]), jid)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001
            code = ErrorCode.INFERENCE_FAILED if isinstance(e, NonFiniteAudio) else classify(e)
            if jid not in self.cancelled and not self.closed:
                self.send_ordered(Error.of(code, jid), jid)
        finally:
            was_cancelled = jid in self.cancelled
            self.job = None
            self.job_id = None
            if was_cancelled and not self.closed:
                self.send_now(Cancelled(id=jid))  # GPU が空いた時点で返す
            audio_s = max(0, st["samples"] - st["tail"]) / 48000  # 足した部屋の音は rtf に含めない
            vram = self.engine.peak_vram_mb()
            first_ms = st["first_ms"]
            log.info(
                "speak id=%s chars=%d segments=%d frames=%d first_frame_ms=%s gen_s=%.3f audio_s=%.3f rtf=%s "
                "vram_peak_mb=%s result=%s",
                jid, n_chars, len(segments), st["frames"],
                f"{first_ms:.0f}" if first_ms is not None else "-",
                gen_s, audio_s, f"{gen_s / audio_s:.3f}" if audio_s else "-",
                f"{vram:.0f}" if vram is not None else "-",
                "cancelled" if was_cancelled else (code.value if code else "ok"),
            )

    def _on_cancel(self, m: Cancel) -> None:
        if m.id == self.job_id:
            self.cancelled.add(m.id)  # ジョブ終了時に cancelled を返す
        else:
            self.send_now(Cancelled(id=m.id))  # 完了済み・未知の ID も冪等に応答


def create_app(
    engine: Engine,
    token: str,
    *,
    allowed_origins: Iterable[str] = (),
    register_timeout: float = 120.0,
) -> FastAPI:
    state = ServerState(engine, token, allowed_origins, register_timeout)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        state.worker.shutdown()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.voicecall = state

    @app.websocket(SESSION_PATH)
    async def session_endpoint(ws: WebSocket) -> None:
        if not state.authorized(ws.headers.get("authorization")):
            log.warning("rejected connection: auth")
            await ws.close(code=1008)
            return
        if not state.origin_ok(ws.headers.get("origin")):
            log.warning("rejected connection: origin")
            await ws.close(code=1008)
            return
        if state.active_session is not None:
            log.warning("rejected connection: already connected")
            await ws.close(code=1013)
            return
        sess = Session(state, ws)
        state.active_session = sess
        t0 = time.monotonic()
        log.info("session open")
        try:
            await sess.run()
        except WebSocketDisconnect:
            pass
        finally:
            state.active_session = None
            log.info("session closed after %.1fs", time.monotonic() - t0)

    return app
