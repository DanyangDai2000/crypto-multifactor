"""阶段入口：一条命令跑完一个报告阶段。

用法：
    .venv/bin/python scripts/run_stage.py --list
    .venv/bin/python scripts/run_stage.py stage0_data          # 清洗 / funding / 池 / 质量
    .venv/bin/python scripts/run_stage.py stage0_data --with-download   # 含 Binance 下载（很慢）
    .venv/bin/python scripts/run_stage.py stage1_factor        # 37 因子 × 13 项检测（约 16 分钟）
    .venv/bin/python scripts/run_stage.py stage2_portfolio     # 组合构建全链
    .venv/bin/python scripts/run_stage.py stage2_portfolio --with-sensitivity  # 含 4.9/4.10 敏感性（约 20 分钟）
    .venv/bin/python scripts/run_stage.py beta_management      # 4.13 beta 管理实测
    .venv/bin/python scripts/run_stage.py stage3_risk          # 风控方案 + 八项审计
    .venv/bin/python scripts/run_stage.py stage4_robustness    # 稳健性 4-A~4-D
    .venv/bin/python scripts/run_stage.py audit                # 尽调审计 + 图表（约 40 分钟）
    .venv/bin/python scripts/run_stage.py all                  # 报告阶段2~4

阶段号 = 报告阶段号（0 数据 / 1 因子 / 2 组合 / 3 风控 / 4 稳健性）。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from crypto_mf.utils.logging import banner  # noqa: E402


def _call(fn):
    """调用阶段内某个 main()：临时清空 argv，避免它解析到 run_stage 的参数。"""
    old = sys.argv
    sys.argv = [sys.argv[0]]
    try:
        return fn()
    finally:
        sys.argv = old


# ------------------------------------------------------------------ 各阶段
def stage0_data(with_download: bool = False) -> None:
    from crypto_mf.data import clean, download, funding, metadata, quality, universe
    from crypto_mf.paths import PROCESSED

    if with_download:
        _call(metadata.main)     # 币种元数据（Binance exchangeInfo）
        _call(download.main)     # 原始 K 线 / funding 月度 ZIP

    # clean 的输入是逐币 csv，只由 download 产生；已合成单文件时跳过，避免空表
    per_symbol = [p for p in PROCESSED.glob("*.csv")
                  if p.name not in ("klines_daily.csv", "funding_daily.csv")]
    if per_symbol:
        _call(clean.main)        # raw → processed 面板 + interim/funding_raw
    else:
        print(f"  ⚠ {PROCESSED} 下没有逐币 csv，跳过 clean（沿用已有 klines_daily.csv）")
    _call(funding.main)          # funding_raw → 日频 funding_daily
    _call(universe.main)         # 月度 point-in-time 池
    _call(quality.main)          # 质量闸门 + 元数据回填


def stage1_factor() -> None:
    from crypto_mf.experiments import stage1_factor as m
    _call(m.main)


def stage2_portfolio(with_sensitivity: bool = False) -> None:
    from crypto_mf.experiments.stage2_portfolio import (
        baseline, funding_lambda, rebalance_buffer, weight_cap,
    )
    from crypto_mf.portfolio import ledger

    for m in (baseline, funding_lambda, rebalance_buffer, weight_cap, ledger):
        _call(m.main)
    if with_sensitivity:
        from crypto_mf.experiments.stage2_portfolio import sensitivity
        _call(sensitivity.main)


def beta_management() -> None:
    from crypto_mf.experiments import beta_management as m
    _call(m.main)


def stage3_risk() -> None:
    from crypto_mf.risk import audits, controls
    _call(controls.main)
    _call(audits.main)


def stage4_robustness() -> None:
    from crypto_mf.experiments import stage4_robustness as m
    _call(m.main)


def audit() -> None:
    """尽调审计链：报告第 2/3/6 章的支撑证据（不进默认 pipeline）。

    顺序有依赖：ledger 与 overfit 读 rigor.walkforward 落盘的网格/收益矩阵，
    故排在 rigor 之后；freedom 读 ledger 的合计与 summary/nav，紧跟 ledger；
    rigor2 的 DSR 读 rigor.trials 写出的 N_trials，故排在更后；
    tables 汇总的 neutralize / bootstrap 两项读 rigor 与 inference 的产物；
    figures 只读最终 nav，放最后。
    """
    from crypto_mf.audit import (figures, freedom, inference, ledger, overfit, rigor,
                                 rigor2, sign_audit, tables, walkforward)
    for m in (sign_audit, inference, walkforward, rigor, ledger, freedom, overfit, rigor2,
              tables, figures):
        _call(m.main)


STAGES = {
    "stage0_data":      (0, "数据底座：清洗 / funding 日频 / 月度池 / 质量闸门", stage0_data),
    "stage1_factor":    (1, "37 因子 × 13 项检测 → artifacts/stage1_factor", stage1_factor),
    "stage2_portfolio": (2, "基线 / λ / buffer / cap / 定型 + 成交明细", stage2_portfolio),
    "beta_management":  (2, "4.13 beta 管理实测（L1 / L2 / L3）", beta_management),
    "stage3_risk":      (3, "风控方案净值 + 八项审计", stage3_risk),
    "stage4_robustness": (4, "稳健性 4-A~4-D", stage4_robustness),
    "audit":            (5, "尽调审计：符号链 / 池审计 / 结算压力 / 推断 / 嵌套 WF / 图表", audit),
}
ALL = ["stage2_portfolio", "stage3_risk", "stage4_robustness"]


def run(name: str, with_download: bool = False, with_sensitivity: bool = False) -> None:
    stage, note, fn = STAGES[name]
    banner(f"报告阶段{stage} · {name}  —  {note}", "-")
    t0 = time.time()
    if name == "stage0_data":
        fn(with_download=with_download)
    elif name == "stage2_portfolio":
        fn(with_sensitivity=with_sensitivity)
    else:
        fn()
    print(f"\n✓ {name} 完成，用时 {time.time() - t0:.1f}s")


def main() -> int:
    ap = argparse.ArgumentParser(description="跑一个报告阶段（阶段号 = 报告阶段号）")
    ap.add_argument("stage", nargs="?", help=" / ".join(STAGES) + " / all")
    ap.add_argument("--list", action="store_true", help="只打印阶段表")
    ap.add_argument("--with-download", action="store_true", help="stage0 含 Binance 下载（很慢）")
    ap.add_argument("--with-sensitivity", action="store_true", help="stage2 含敏感性扫描（约 20 分钟）")
    args = ap.parse_args()

    if args.list or not args.stage:
        print(f"{'阶段':<20s}{'报告':<6s}说明")
        print("-" * 78)
        for k, (s, note, _) in STAGES.items():
            print(f"{k:<20s}阶段{s:<4d}{note}")
        return 0

    names = ALL if args.stage == "all" else [args.stage]
    unknown = [n for n in names if n not in STAGES]
    if unknown:
        print(f"未知阶段：{unknown}；可选 {list(STAGES)}")
        return 2
    for n in names:
        run(n, with_download=args.with_download, with_sensitivity=args.with_sensitivity)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
