"""终端输出：统一的分节横幅与步骤行。"""

from __future__ import annotations

import time


def banner(text: str, ch: str = "=", width: int = 100) -> None:
    print(ch * width)
    print(text)
    print(ch * width)


def step(msg: str) -> None:
    print(f"  → {msg}")


class Timer:
    """with Timer() as t: ...  →  t.seconds"""

    def __enter__(self):
        self._t0 = time.time()
        return self

    def __exit__(self, *exc):
        self.seconds = time.time() - self._t0
        return False
