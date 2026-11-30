"""配置一致性闸门（阶段5 收口）。

回答一个问题：**定型参数是否真的只有一处出处？**

三组检查：
    1. config/strategy.yaml 与 src/config.py 的兜底默认值是否逐字段一致
    2. 任何脚本里是否还存在定型参数的赋值字面量（MAX_K = 10 这种）
    3. 回测起点 / 封存期起点 / 成本是否还有硬编码字符串或数字

存在违规即返回非零退出码，可直接用于 CI 或 pipeline 前置检查。

运行：.venv/bin/python scripts/verify.py config
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import List, Tuple

from crypto_mf import config as cfg
from crypto_mf.paths import ROOT as BASE

# 定型参数 → 取值来源
SPEC = {
    "backtest.start": cfg.START,
    "backtest.oos_start": cfg.OOS_START,
    "backtest.init_capital": cfg.INIT_CAPITAL,
    "cost.taker_fee": cfg.TAKER_FEE,
    "cost.slippage": cfg.SLIPPAGE,
    "alpha.winsor_k": cfg.WINSOR_K,
    "alpha.tail_window": cfg.TAIL_WINDOW,
    "alpha.tail_abs_ret_threshold": cfg.TAIL_ABS_RET,
    "portfolio.max_k": cfg.MAX_K,
    "portfolio.min_k": cfg.MIN_K,
    "portfolio.denom": cfg.DENOM,
    "portfolio.buffer": cfg.BUFFER,
    "portfolio.rebalance_freq": cfg.FREQ,
    "portfolio.funding_lambda": cfg.FUNDING_LAMBDA,
}

# 脚本里不允许再出现的赋值字面量（扫描网格里的列表不算：形如 GRID_X = [...]）
FORBIDDEN_ASSIGN = re.compile(
    r"^\s*(MAX_K|MIN_K|DENOM|BUFFER|LAMBDA|TAIL_WEIGHT|TAIL_W|INIT_CAPITAL|"
    r"TAKER_FEE|SLIPPAGE|COST_RATE|OOS_START)\s*=\s*[0-9\"']"
)
FORBIDDEN_DATE = re.compile(r"[\"'](2020-09-01|2025-01-01)[\"']")

SKIP_FILES = {"config.py", "config_consistency.py"}


def _iter_py() -> List[Path]:
    out = []
    out.extend(sorted((BASE / "src").rglob("*.py")))
    out.extend(sorted((BASE / "scripts").glob("*.py")))
    return [p for p in out if p.name not in SKIP_FILES]


def check_yaml_vs_defaults() -> Tuple[bool, List[str]]:
    """yaml 与代码默认值必须逐字段一致，否则「回落」会静默改变结果。"""
    import importlib
    mod = importlib.import_module("crypto_mf.config")
    defaults = mod._DEFAULTS
    problems = []
    for key, val in defaults.items():
        got = cfg.get(key, "<缺失>")
        if isinstance(val, dict):
            if dict(got) != dict(val):
                problems.append(f"{key}: yaml={got} vs 默认={val}")
        elif isinstance(val, float):
            if abs(float(got) - val) > 1e-12:
                problems.append(f"{key}: yaml={got} vs 默认={val}")
        else:
            if got != val:
                problems.append(f"{key}: yaml={got} vs 默认={val}")
    return (not problems), problems


def check_hardcoded() -> Tuple[bool, List[str]]:
    hits = []
    for p in _iter_py():
        rel = p.relative_to(BASE)
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if FORBIDDEN_ASSIGN.match(line):
                hits.append(f"{rel}:{i}  赋值字面量  {line.strip()}")
            m = FORBIDDEN_DATE.search(line)
            if m:
                hits.append(f"{rel}:{i}  日期硬编码  {line.strip()}")
    return (not hits), hits


def main() -> int:
    print("=" * 92)
    print("配置一致性闸门 · 定型参数是否只有一处出处")
    print("=" * 92)
    print(cfg.summary())
    print()

    ok1, p1 = check_yaml_vs_defaults()
    print(f"[1] yaml ↔ 代码默认值（{len(SPEC)} 项定型参数）")
    print(f"    {'✓ 逐字段一致' if ok1 else '✗ 不一致'}")
    for x in p1:
        print(f"      - {x}")

    ok2, p2 = check_hardcoded()
    print(f"\n[2] 脚本中的赋值字面量 / 日期硬编码（扫描 {len(_iter_py())} 个文件）")
    print(f"    {'✓ 未发现残留' if ok2 else f'✗ 发现 {len(p2)} 处'}")
    for x in p2:
        print(f"      - {x}")

    if cfg.warnings:
        print("\n[3] 配置回落 warnings")
        for w in cfg.warnings:
            print(f"    ⚠ {w}")

    ok = ok1 and ok2 and not cfg.warnings
    print("\n" + "-" * 92)
    print(f"结论：{'PASS · 定型参数单一出处成立' if ok else 'FAIL · 需要收敛后再收口'}")
    print(f"配置指纹：{cfg.digest()}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
