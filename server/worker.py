"""モデルを常駐させる単一ワーカー。推論はイベントループ外の専用スレッド 1 本で直列実行する。

実行中の推論は途中で止められない。キャンセル時は結果を捨て、区間と区間の間で中断する
(判断は server/app.py の発話ジョブ側)。接続が切れてもスレッドは処理を終えるまで動き続け、
次の要求はその後ろに並ぶため、GPU 上で推論が重なることはない。
"""

from __future__ import annotations

import asyncio
import functools
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, TypeVar

from server.engines.base import Engine

T = TypeVar("T")


class Worker:
    def __init__(self, engine: Engine):
        self.engine = engine
        self._ex = ThreadPoolExecutor(max_workers=1, thread_name_prefix="voicecall-infer")
        self._pending = 0

    @property
    def busy(self) -> bool:
        """推論スレッドに未完了の仕事がある (切断済みセッションの残りを含む)。"""
        return self._pending > 0

    async def run(self, fn: Callable[..., T], *args: Any) -> T:
        loop = asyncio.get_running_loop()
        self._pending += 1
        fut = loop.run_in_executor(self._ex, functools.partial(fn, *args))
        fut.add_done_callback(lambda _f: self._dec())
        # 呼び出し側がキャンセルされてもスレッド上の推論は続く。shield で future 自体は残す
        return await asyncio.shield(fut)

    def _dec(self) -> None:
        self._pending -= 1

    def prepare(self, samples, sample_rate: int, transcript: str):
        return self.run(self.engine.prepare, samples, sample_rate, transcript)

    def synthesize(self, prompt: Any, text: str):
        return self.run(self.engine.synthesize, prompt, text)

    def shutdown(self) -> None:
        self._ex.shutdown(wait=True, cancel_futures=True)
        self.engine.close()
