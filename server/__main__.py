"""python -m server --engine fake|qwen

トークンは環境変数 VOICECALL_TOKEN か --token-file で渡す。URL・コマンドライン引数・ログには載せない。
待受はループバック限定。リモート利用時も SSH ポート転送で 127.0.0.1 に接続する。
"""

from __future__ import annotations

import argparse
import ipaddress
import logging
import os
import re
import secrets
import sys
from pathlib import Path

from shared.protocol import DEFAULT_PORT, MAX_REGISTER_FRAME, TOKEN_ENV

LOOPBACK_NAMES = {"localhost"}


def is_loopback(host: str) -> bool:
    if host in LOOPBACK_NAMES:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def read_token(token_file: str | None) -> str:
    if token_file:
        tok = Path(token_file).read_text(encoding="utf-8").strip()
    else:
        tok = os.environ.get(TOKEN_ENV, "").strip()
    if len(tok) < 16:
        raise SystemExit(
            f"トークンがありません (16 文字以上)。{TOKEN_ENV} を設定するか --token-file を指定してください。"
            " 新しいトークンは python -m server --gen-token で作れます。"
        )
    return tok


class RedactFilter(logging.Filter):
    """ログ出力の直前にトークンと Authorization ヘッダーの値を伏せる (DEBUG でのヘッダー出力対策)。"""

    _bearer = re.compile(r"(?i)(bearer\s+)[^\s'\"]+")

    def __init__(self, secret: str):
        super().__init__()
        self.secret = secret

    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        red = self._bearer.sub(r"\1***", msg.replace(self.secret, "***"))
        if red != msg:
            record.msg, record.args = red, None
        return True


def setup_logging(level: str, token: str) -> None:
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    flt = RedactFilter(token)
    for h in logging.getLogger().handlers:
        h.addFilter(flt)
    # websockets はハンドシェイクのヘッダーを DEBUG で出すため、常に INFO 以上にする
    for name in ("websockets", "websockets.server", "websockets.protocol", "uvicorn.protocols"):
        logging.getLogger(name).setLevel(max(logging.INFO, logging.getLogger().level))


def watch_parent(pid: int) -> None:
    """親 (クライアント) が異常終了してもサーバーを残さない: 親プロセスの終了を待って即終了する。

    標準入力パイプの EOF 監視は Windows で使えない (同期パイプの読み取り待ちが同じハンドルへの
    他の操作を止めてしまい、起動処理が固まる) ため、プロセスハンドルを待つ。
    """
    import threading
    import time

    def _gone() -> None:
        logging.getLogger("voicecall.server").info("parent gone; exiting")
        os._exit(0)

    def _watch_windows() -> None:
        import ctypes

        SYNCHRONIZE = 0x00100000
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        h = k32.OpenProcess(SYNCHRONIZE, False, pid)
        if not h:
            _gone()
        k32.WaitForSingleObject(h, 0xFFFFFFFF)
        _gone()

    def _watch_posix() -> None:
        while True:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                _gone()
            except PermissionError:
                pass
            time.sleep(1.0)

    target = _watch_windows if sys.platform == "win32" else _watch_posix
    threading.Thread(target=target, name="parent-watch", daemon=True).start()


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m server", description="VoiceCall 推論サーバー")
    p.add_argument("--engine", choices=["fake", "qwen"], default="fake")
    p.add_argument("--model", default=None, help="qwen のモデル ID (既定 Qwen/Qwen3-TTS-12Hz-0.6B-Base)")
    p.add_argument("--revision", default=None, help="モデルの revision (コミットハッシュ推奨)")
    p.add_argument("--device", default="auto", help="auto / cuda:0 / cpu")
    p.add_argument("--dtype", default="auto", choices=["auto", "bfloat16", "float16", "float32"])
    p.add_argument("--attn", default=None, help="attn_implementation (例: sdpa, eager, flash_attention_2)")
    p.add_argument("--miopen", action="store_true", help="ROCm で畳み込みに MIOpen を使う (既定は使わない。比較用)")
    p.add_argument("--stream-first", type=int, default=4, help="qwen: 最初に出すまでのフレーム数 (1 フレーム 80 ms)")
    p.add_argument("--stream-chunk", type=int, default=4, help="qwen: 以降に出すフレーム数ごとの区切り")
    p.add_argument("--stream-context", type=int, default=100, help="qwen: 区切って変換するときの左文脈フレーム数")
    p.add_argument("--no-tail", action="store_true", help="語尾のフェードと部屋の音を付けない (比較用)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--token-file", default=None)
    p.add_argument("--allow-origin", action="append", default=[], help="許可するブラウザー Origin (通常は不要)")
    p.add_argument("--fake-delay", type=float, default=0.0, help="fake の区間ごとの擬似遅延 (秒)")
    p.add_argument("--gen-token", action="store_true", help="ランダムなトークンを標準出力に出して終了")
    p.add_argument("--log-level", default="INFO")
    p.add_argument("--parent-pid", type=int, default=None,
                   help="このプロセスが終了したら自分も終了する (クライアントが子として起動する時に使う)")
    args = p.parse_args(argv)

    if args.gen_token:
        print(secrets.token_urlsafe(32))
        return
    if not is_loopback(args.host):
        raise SystemExit("--host はループバックアドレスのみ指定できます (外部公開は禁止)")
    token = read_token(args.token_file)

    setup_logging(args.log_level.upper(), token)
    if args.parent_pid:
        watch_parent(args.parent_pid)
    import uvicorn

    from server.app import create_app
    from server.engines.base import create_engine

    opts = {"delay_s": args.fake_delay}
    if args.engine == "qwen":
        opts.update(device=args.device, dtype=args.dtype, attn_implementation=args.attn, revision=args.revision,
                    use_miopen=args.miopen, stream_first_frames=args.stream_first,
                    stream_chunk_frames=args.stream_chunk, stream_context_frames=args.stream_context)
        if args.model:
            opts["model_id"] = args.model
    engine = create_engine(args.engine, **opts)
    if args.no_tail:
        engine.shape_tail = False
    app = create_app(engine, token, allowed_origins=args.allow_origin)
    logging.getLogger("voicecall.server").info("ready engine=%s model=%s", engine.name, engine.model_id)
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        access_log=False,
        log_level=args.log_level.lower(),
        log_config=None,  # uvicorn のログもルートのハンドラー (伏字フィルター付き) を通す
        ws_max_size=MAX_REGISTER_FRAME + 4096,
        ws_ping_interval=20,
        ws_ping_timeout=20,
    )


if __name__ == "__main__":
    main(sys.argv[1:])
