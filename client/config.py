"""設定の保存。保存するのは機器名・音量・相槌の定型文・接続方式だけ。

発話本文、参照音声、書き起こし、ファイルパス、トークンは保存しない。
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

from client.session import DEFAULT_AIZUCHI
from shared.protocol import DEFAULT_URL


def config_dir() -> Path:
    env = os.environ.get("VOICECALL_CONFIG_DIR")
    if env:
        return Path(env)
    if sys.platform == "win32" and os.environ.get("APPDATA"):
        return Path(os.environ["APPDATA"]) / "VoiceCall"
    return Path.home() / ".config" / "voicecall"


@dataclass
class AppConfig:
    preview_device: dict | None = None
    call_device: dict | None = None
    volume: float = 0.8
    start_in_call: bool = True  # 起動直後から仮想マイク (CABLE Input) に出力する
    preroll_ms: int = 500  # 再生開始前にためる量。短くすると早く鳴るが、音切れしやすい
    aizuchi: list[str] = field(default_factory=lambda: list(DEFAULT_AIZUCHI))
    connection: str = "local"  # local | wsl | remote
    local_engine: str = "fake"  # fake | qwen
    server_python: str = ""  # 空ならクライアントと同じ Python
    server_args: list[str] = field(default_factory=list)  # 例: ["--revision", "<hash>"]
    url: str = DEFAULT_URL

    @classmethod
    def load(cls, path: Path | None = None) -> "AppConfig":
        p = path or config_dir() / "config.json"
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return cls()
        cfg = cls()
        for k, v in data.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
        if not isinstance(cfg.aizuchi, list) or len(cfg.aizuchi) != len(DEFAULT_AIZUCHI):
            cfg.aizuchi = list(DEFAULT_AIZUCHI)
        cfg.volume = min(1.0, max(0.0, float(cfg.volume)))
        cfg.preroll_ms = min(1500, max(20, int(cfg.preroll_ms)))
        if cfg.connection not in ("local", "wsl", "remote"):
            cfg.connection = "local"
        return cfg

    def save(self, path: Path | None = None) -> Path:
        p = path or config_dir() / "config.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(p)
        return p
