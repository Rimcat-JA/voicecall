"""通信仕様 v1: 制御メッセージ (UTF-8 JSON) とバイナリ音声フレームの符号化・検証。

クライアントとサーバーの両方から import する。外部依存は pydantic のみ。
"""

from __future__ import annotations

import enum
import json
import struct
import uuid
from typing import Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, field_validator

PROTOCOL_VERSION = 1
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
SESSION_PATH = "/v1/session"
DEFAULT_URL = f"ws://{DEFAULT_HOST}:{DEFAULT_PORT}{SESSION_PATH}"
TOKEN_ENV = "VOICECALL_TOKEN"

# 制御フレームの上限: 登録 (Base64 WAV を含む) は 6 MiB、それ以外は 8 KiB
MAX_REGISTER_FRAME = 6 * 1024 * 1024
MAX_CONTROL_FRAME = 8 * 1024
MAX_TEXT_CHARS = 200
MAX_TRANSCRIPT_CHARS = 1000

# 音声: 48 kHz / mono / s16le。1 フレーム 20 ms = 960 サンプル = 1920 バイト
SAMPLE_RATE = 48000
CHANNELS = 1
SAMPLE_FORMAT = "s16le"
FRAME_SAMPLES = 960
MAX_PAYLOAD_BYTES = FRAME_SAMPLES * 2
BINARY_HEADER = struct.Struct(">16sI")  # UUID 16 バイト + 連番 uint32 BE


class ErrorCode(str, enum.Enum):
    GPU_OOM = "GPU_OOM"
    INVALID_AUDIO = "INVALID_AUDIO"
    NOT_READY = "NOT_READY"
    BUSY = "BUSY"
    TIMEOUT = "TIMEOUT"
    INFERENCE_FAILED = "INFERENCE_FAILED"
    # 仕様 §5 の列挙に加えた拡張: 形式不正なメッセージ (空文、長すぎる文、未知の type 等)
    BAD_REQUEST = "BAD_REQUEST"


RETRYABLE = {
    ErrorCode.GPU_OOM: True,
    ErrorCode.BUSY: True,
    ErrorCode.TIMEOUT: True,
    ErrorCode.INVALID_AUDIO: False,
    ErrorCode.NOT_READY: False,
    ErrorCode.INFERENCE_FAILED: False,
    ErrorCode.BAD_REQUEST: False,
}


class ProtocolError(Exception):
    """受信データが仕様に反している。メッセージには入力原文を含めないこと。"""


def _check_uuid(v: str) -> str:
    try:
        u = uuid.UUID(v)
    except (ValueError, AttributeError, TypeError) as e:
        raise ValueError("must be a UUID") from e
    return str(u)


class _Msg(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class _IdMsg(_Msg):
    id: str

    @field_validator("id")
    @classmethod
    def _v_id(cls, v: str) -> str:
        return _check_uuid(v)


class Hello(_Msg):
    type: Literal["hello"] = "hello"
    version: int = PROTOCOL_VERSION
    engine: str
    model: str


class Register(_IdMsg):
    type: Literal["register"] = "register"
    wav_b64: str
    transcript: str = Field(max_length=MAX_TRANSCRIPT_CHARS)


class Ready(_IdMsg):
    type: Literal["ready"] = "ready"
    voice_id: str
    # fake エンジンが hello 直後に返すテスト専用 voice であることを示す (仕様 §5)
    test: bool = False

    @field_validator("voice_id")
    @classmethod
    def _v_voice(cls, v: str) -> str:
        return _check_uuid(v)


class Speak(_IdMsg):
    type: Literal["speak"] = "speak"
    voice_id: str
    text: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)

    @field_validator("voice_id")
    @classmethod
    def _v_voice(cls, v: str) -> str:
        return _check_uuid(v)

    @field_validator("text")
    @classmethod
    def _v_text(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("blank text")
        return v


class Start(_IdMsg):
    type: Literal["start"] = "start"
    rate: Literal[48000] = SAMPLE_RATE
    channels: Literal[1] = CHANNELS
    format: Literal["s16le"] = SAMPLE_FORMAT


class End(_IdMsg):
    type: Literal["end"] = "end"
    frames: int = Field(ge=0)


class Cancel(_IdMsg):
    type: Literal["cancel"] = "cancel"


class Cancelled(_IdMsg):
    type: Literal["cancelled"] = "cancelled"


class Error(_Msg):
    type: Literal["error"] = "error"
    id: str | None = None
    code: ErrorCode
    retryable: bool

    @field_validator("id")
    @classmethod
    def _v_id(cls, v: str | None) -> str | None:
        return None if v is None else _check_uuid(v)

    @classmethod
    def of(cls, code: ErrorCode, id: str | None = None) -> "Error":
        return cls(id=id, code=code, retryable=RETRYABLE[code])


Message = Annotated[
    Union[Hello, Register, Ready, Speak, Start, End, Cancel, Cancelled, Error],
    Field(discriminator="type"),
]
_ADAPTER: TypeAdapter[Message] = TypeAdapter(Message)

CLIENT_TYPES = {"register", "speak", "cancel"}
SERVER_TYPES = {"hello", "ready", "start", "end", "cancelled", "error"}


def encode_control(msg: _Msg) -> str:
    return msg.model_dump_json(exclude_none=True)


def decode_control(raw: str | bytes, *, allowed: set[str] | None = None) -> Message:
    """制御メッセージを検証して返す。サイズ上限は type に応じて変わる。"""
    data = raw.encode("utf-8") if isinstance(raw, str) else raw
    if len(data) > MAX_REGISTER_FRAME:
        raise ProtocolError("control frame too large")
    try:
        obj = json.loads(data)
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ProtocolError("invalid json") from e
    if not isinstance(obj, dict) or not isinstance(obj.get("type"), str):
        raise ProtocolError("missing type")
    mtype = obj["type"]
    if mtype != "register" and len(data) > MAX_CONTROL_FRAME:
        raise ProtocolError("control frame too large")
    if allowed is not None and mtype not in allowed:
        raise ProtocolError("unexpected message type")
    try:
        return _ADAPTER.validate_python(obj)
    except ValidationError as e:
        # pydantic のエラー文には入力値が含まれるため、場所だけを残す
        locs = ",".join(".".join(str(p) for p in err["loc"]) for err in e.errors())
        raise ProtocolError(f"invalid fields: {locs}") from None


# --- バイナリ音声フレーム -------------------------------------------------------


def encode_frame(msg_id: str, seq: int, payload: bytes) -> bytes:
    if not 0 < len(payload) <= MAX_PAYLOAD_BYTES or len(payload) % 2:
        raise ValueError("invalid payload length")
    return BINARY_HEADER.pack(uuid.UUID(msg_id).bytes, seq) + payload


def decode_frame(data: bytes) -> tuple[str, int, bytes]:
    if len(data) <= BINARY_HEADER.size:
        raise ProtocolError("binary frame too short")
    raw_id, seq = BINARY_HEADER.unpack_from(data)
    payload = data[BINARY_HEADER.size :]
    if len(payload) > MAX_PAYLOAD_BYTES or len(payload) % 2:
        raise ProtocolError("invalid payload length")
    return str(uuid.UUID(bytes=raw_id)), seq, payload


def iter_frames(msg_id: str, pcm: bytes, start_seq: int = 0):
    """PCM16LE バイト列を 1920 バイトずつのフレームに分ける。末尾のみ短い。"""
    seq = start_seq
    for off in range(0, len(pcm), MAX_PAYLOAD_BYTES):
        yield encode_frame(msg_id, seq, pcm[off : off + MAX_PAYLOAD_BYTES])
        seq += 1


class FrameSequenceChecker:
    """1 発話分のフレーム列を検証する: 欠番、重複、不正長、末尾以外の短縮、end との不一致。"""

    def __init__(self, msg_id: str):
        self.msg_id = msg_id
        self.count = 0
        self._short_seen = False

    def accept(self, seq: int, payload: bytes) -> None:
        if seq != self.count:
            raise ProtocolError("frame sequence gap or duplicate")
        if self._short_seen:
            raise ProtocolError("short frame before end")
        if len(payload) < MAX_PAYLOAD_BYTES:
            self._short_seen = True
        self.count += 1

    def finish(self, frames: int) -> None:
        if frames != self.count:
            raise ProtocolError("frame count mismatch")


def new_id() -> str:
    return str(uuid.uuid4())
