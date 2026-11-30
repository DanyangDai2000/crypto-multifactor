"""校验入口：无前视 / 配置一致性 / 数据源。

用法：
    .venv/bin/python scripts/verify.py config
    .venv/bin/python scripts/verify.py lookahead
    .venv/bin/python scripts/verify.py data_source
    .venv/bin/python scripts/verify.py all
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from crypto_mf.utils.logging import banner  # noqa: E402

CHECKS = {
    "config": ("配置一致性（定型参数只有一处出处）", "crypto_mf.verify.config_consistency"),
    "lookahead": ("无前视（universe point-in-time 正确）", "crypto_mf.verify.lookahead"),
    "data_source": ("数据源（Binance 原始文件与本地一致）", "crypto_mf.verify.data_source"),
}


def run(name: str) -> int:
    note, mod_path = CHECKS[name]
    banner(f"校验 · {name}  —  {note}", "-")
    mod = __import__(mod_path, fromlist=["main"])
    code = mod.main()
    return 0 if code is None else int(code)


def main() -> int:
    ap = argparse.ArgumentParser(description="校验入口")
    ap.add_argument("check", nargs="?", help=" / ".join(CHECKS) + " / all")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    if args.list or not args.check:
        for k, (note, _) in CHECKS.items():
            print(f"{k:<12s}{note}")
        return 0

    names = list(CHECKS) if args.check == "all" else [args.check]
    bad = [n for n in names if n not in CHECKS]
    if bad:
        print(f"未知校验：{bad}；可选 {list(CHECKS)}")
        return 2
    code = 0
    for n in names:
        c = run(n)
        print(f"\n{'✓' if c == 0 else '✗'} {n} → {'PASS' if c == 0 else 'FAIL'}")
        code = code or c
    return code


if __name__ == "__main__":
    raise SystemExit(main())
