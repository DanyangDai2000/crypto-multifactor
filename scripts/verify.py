"""校验入口：无前视 / 配置一致性 / 数据源 / 期望值 / 数据冻结。

用法：
    .venv/bin/python scripts/verify.py config
    .venv/bin/python scripts/verify.py lookahead
    .venv/bin/python scripts/verify.py data_source
    .venv/bin/python scripts/verify.py expected [--with-audit]
    .venv/bin/python scripts/verify.py freeze [--write]
    .venv/bin/python scripts/verify.py all
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from crypto_mf.utils.logging import banner  # noqa: E402

# name -> (说明, 模块, 透传参数：{形参名: 触发开关})
CHECKS = {
    "config": ("配置一致性（定型参数只有一处出处）", "crypto_mf.verify.config_consistency", {}),
    "lookahead": ("无前视（universe point-in-time 正确）", "crypto_mf.verify.lookahead", {}),
    "data_source": ("数据源（data.binance.vision 字段与历史深度可用；需联网，非校验和闸门）", "crypto_mf.verify.data_source", {}),
    "expected": (
        "期望值（报告主链的每个数字可从产物独立重算）",
        "crypto_mf.verify.expected",
        {"with_audit": "--with-audit"},
    ),
    "freeze": (
        "数据冻结（输入文件的 sha256 与清单一致）",
        "crypto_mf.verify.freeze",
        {"write_mode": "--write"},
    ),
}


def run(name: str, argv: list) -> int:
    note, mod_path, kw = CHECKS[name]
    banner(f"校验 · {name}  —  {note}", "-")
    mod = __import__(mod_path, fromlist=["main"])
    kwargs = {param: (flag in argv) for param, flag in kw.items()}
    code = mod.main(**kwargs)
    return 0 if code is None else int(code)


def main() -> int:
    ap = argparse.ArgumentParser(description="校验入口")
    ap.add_argument("check", nargs="?", help=" / ".join(CHECKS) + " / all")
    ap.add_argument("--list", action="store_true")
    args, extra = ap.parse_known_args()

    if args.list or not args.check:
        for k, (note, _, _) in CHECKS.items():
            print(f"{k:<12s}{note}")
        return 0

    names = list(CHECKS) if args.check == "all" else [args.check]
    bad = [n for n in names if n not in CHECKS]
    if bad:
        print(f"未知校验：{bad}；可选 {list(CHECKS)}")
        return 2
    if args.check == "all" and extra:
        print(f"提示：all 模式不接受额外参数 {extra}；请单跑某一项")
        extra = []

    code = 0
    for n in names:
        c = run(n, extra)
        print(f"\n{'✓' if c == 0 else '✗'} {n} → {'PASS' if c == 0 else 'FAIL'}")
        code = code or c
    return code


if __name__ == "__main__":
    raise SystemExit(main())
