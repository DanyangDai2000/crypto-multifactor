"""阶段3 第二步 · funding λ 惩罚（阶段3 baseline 的第一刀）。

背景（阶段3 baseline 结论）：
funding 合计 -57.63%，是裸 alpha 组合最大的收益拖累。低波因子选出的大多是
主流币，而主流币长期处于正 funding（多头拥挤），做多要持续付钱。

本步做的事：
在 alpha score 上减去 λ × z(funding_30d)，把「长期高 funding」的币往下压，
看 funding 拖累能否降下来、以及 alpha 会不会被惩罚一起杀掉。

口径：
- alpha 合成（同 baseline）：score_alpha = z_park + z_vol + 0.5 * z_tail（越大越好）
- funding 度量：funding_30d = 过去 30 天 funding_sum_1d 累计（多头持有 30 天的资金成本）
  → 每日横截面 MAD winsorize → 横截面 z-score（越大 = 成本越高）
- 最终 score = score_alpha - λ × z_funding，λ=0 时退化为 baseline（用于校验）
- λ 网格：0 / 0.25 / 0.5 / 1 / 2 / 3
- 其余规则完全不变：TopK = min(10, M_t/3)，等权，t 收盘信号 t+1 开盘成交，
  成本 = 双边换手 × 0.09%，funding 按持仓名义扣除

输出：
- 控制台表格：各 λ 的收益 / 回撤 / 换手 / 成本 / funding
- 诊断：持仓平均 funding 水平、与 baseline 的重合度（确认惩罚真的生效）
- 数据归档：artifacts/stage2_portfolio/funding/lambda.csv、lambda_nav.csv

运行：.venv/bin/python scripts/run_stage.py stage2_portfolio
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from crypto_mf.paths import ROOT as BASE, ARTIFACTS

from crypto_mf.data import loader as dl
from crypto_mf.factors import engine as fe
from crypto_mf.portfolio import construction as port
from crypto_mf.portfolio import backtest as bt
from crypto_mf.experiments.stage2_portfolio import baseline as s3

MAX_K = s3.MAX_K
MIN_K = s3.MIN_K
DENOM = s3.DENOM
TAIL_WEIGHT = s3.TAIL_WEIGHT

LAMBDAS = [0.0, 0.25, 0.5, 1.0, 2.0, 3.0]


def build_funding_cost() -> pd.DataFrame:
    """funding_30d：过去 30 天累计资金费率（越高 = 做多持有成本越高）。"""
    fund = dl.load_funding_daily()
    f1d = fund.pivot(index="date", columns="symbol", values="funding_sum_1d").sort_index()
    return f1d.rolling(30).sum()


def xs_zscore_mad(df: pd.DataFrame) -> pd.DataFrame:
    """每日横截面：MAD winsorize → z-score，缺失留 NaN（不当作 0 信号）。"""
    w = df.apply(s3._winsorize_mad, axis=1)
    mu = w.mean(axis=1)
    sd = w.std(axis=1, ddof=0).replace(0.0, np.nan)
    return w.sub(mu, axis=0).div(sd, axis=0)


def generate_targets(alpha: dict, fund_z: pd.DataFrame, uni_map: dict,
                     dates: pd.DatetimeIndex, lam: float) -> pd.DataFrame:
    """score = alpha 合成 - λ × z(funding)；TopK 等权。"""
    all_symbols = sorted({s for pool in uni_map.values() for s in pool})
    targets = pd.DataFrame(0.0, index=pd.DatetimeIndex(list(dates)), columns=all_symbols)

    for t in dates:
        pool = sorted(uni_map.get(str(t.to_period("M")), ()))
        if not pool:
            continue

        comp = None
        for name, panel in alpha.items():
            if t not in panel.index:
                continue
            row = panel.loc[t].reindex(pool).astype(float)
            wgt = TAIL_WEIGHT if name == "tail_count_30d" else 1.0
            comp = row * wgt if comp is None else comp + row * wgt
        if comp is None:
            continue

        if lam > 0 and t in fund_z.index:
            fz = fund_z.loc[t].reindex(pool).astype(float)
            comp = comp - lam * fz.fillna(0.0)

        comp = comp.replace([np.inf, -np.inf], np.nan).dropna()
        if comp.empty:
            continue

        K_t = min(MAX_K, len(comp) // DENOM)
        if K_t < MIN_K:
            continue

        targets.loc[t, comp.nlargest(K_t).index] = 1.0 / K_t

    return targets


def holding_funding(targets: pd.DataFrame, fund_30d: pd.DataFrame) -> float:
    """持仓期内加权平均 funding_30d（年化前的原始费率合计，用于对比方向）。"""
    f = fund_30d.reindex(index=targets.index, columns=targets.columns)
    held = targets > 0
    if held.sum().sum() == 0:
        return float("nan")
    vals = f.where(held)
    w = targets.where(held)
    return float((vals * w).sum().sum() / w.sum().sum())


def main():
    print("=" * 104)
    print("阶段3 · funding λ 惩罚扫描（score = alpha - λ·z(funding_30d)）")
    print("=" * 104)

    uni_map = dl.universe_by_month()
    dates = dl.trading_dates()
    print(f"[口径] 生效月池 {len(uni_map)} 个；交易日 {dates[0].date()} ~ {dates[-1].date()}（{len(dates)} 天）")

    alpha, close = s3._build_alpha_factors()
    fund_30d = build_funding_cost()
    fund_z = xs_zscore_mad(fund_30d)
    print(f"[因子] alpha = {list(alpha.keys())}；funding 度量 = 30 日累计 funding（横截面 z）")

    rows = []
    navs = {}
    base_hold = None

    for lam in LAMBDAS:
        targets = generate_targets(alpha, fund_z, uni_map, dates, lam)
        positions = port.build_positions(targets)
        res = bt.run_backtest(positions, dates)
        s = bt.summarize(res)

        hold_set = {t: frozenset(targets.columns[(targets.loc[t] > 0)]) for t in targets.index}
        if lam == 0.0:
            base_hold = hold_set

        overlap = np.nan
        if base_hold is not None and lam > 0:
            common = [t for t in hold_set if base_hold.get(t)]
            if common:
                overlap = float(np.mean([
                    len(hold_set[t] & base_hold[t]) / max(len(base_hold[t]), 1)
                    for t in common
                ]))

        rows.append({
            "lambda": lam,
            "total_gross": float((1.0 + res["gross_ret"]).prod() - 1.0),
            "total_ret": s["total_ret"],
            "ann_ret": s["ann_ret"],
            "sharpe": s["sharpe"],
            "max_dd": s["max_dd"],
            "avg_turnover_oneside": s["avg_turnover_oneside"],
            "total_cost": s["total_cost"],
            "total_funding_pnl": s["total_funding_pnl"],
            "nav_end": float(res["nav"].iloc[-1]),
            "avg_hold_funding_30d": holding_funding(targets, fund_30d),
            "overlap_vs_baseline": overlap,
        })
        navs[lam] = res["nav"]

        print(f"  λ={lam:<5} 完成：净值 {rows[-1]['nav_end']:.4f} / funding {s['total_funding_pnl']:+.2%}")

    df = pd.DataFrame(rows)

    print()
    print("=" * 104)
    print("funding λ 扫描结果（扣 taker 0.04% + 滑点 0.05% + funding）")
    print("=" * 104)
    hdr = (f"  {'λ':>5s}{'毛收益':>10s}{'净收益':>10s}{'年化':>9s}{'Sharpe':>8s}{'最大回撤':>10s}"
           f"{'换手/日':>9s}{'成本':>9s}{'funding':>10s}{'净值':>8s}{'持仓funding30d':>16s}{'重合度':>9s}")
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for r in rows:
        ov = "—" if pd.isna(r["overlap_vs_baseline"]) else f"{r['overlap_vs_baseline']:.1%}"
        print(f"  {r['lambda']:>5.2f}"
              f"{r['total_gross']:>10.2%}"
              f"{r['total_ret']:>10.2%}"
              f"{r['ann_ret']:>9.2%}"
              f"{r['sharpe']:>8.2f}"
              f"{r['max_dd']:>10.2%}"
              f"{r['avg_turnover_oneside']:>9.2%}"
              f"{r['total_cost']:>9.2%}"
              f"{r['total_funding_pnl']:>10.2%}"
              f"{r['nav_end']:>8.4f}"
              f"{r['avg_hold_funding_30d']:>16.4%}"
              f"{ov:>9s}")

    print()
    print(f"  BTC 买入持有：总收益 {bt.summarize(bt.run_backtest(port.build_positions(generate_targets(alpha, fund_z, uni_map, dates, 0.0)), dates))['btc_total_ret']:.2%}")

    best_sharpe = df.loc[df["sharpe"].idxmax()]
    best_fund = df.loc[df["total_funding_pnl"].idxmax()]
    print()
    print(f"  Sharpe 最高：λ={best_sharpe['lambda']}（Sharpe {best_sharpe['sharpe']:.2f}，净值 {best_sharpe['nav_end']:.2f}）")
    print(f"  funding 拖累最小：λ={best_fund['lambda']}（funding {best_fund['total_funding_pnl']:+.2%}，净值 {best_fund['nav_end']:.2f}）")

    out = ARTIFACTS / "stage2_portfolio" / "funding"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "lambda.csv", index=False)
    nav_df = pd.DataFrame({f"nav_lambda_{r['lambda']:g}": navs[r["lambda"]] for r in rows})
    nav_df.to_csv(out / "lambda_nav.csv")
    print(f"\n[归档] {out / 'lambda.csv'}")
    print(f"[归档] {out / 'lambda_nav.csv'}")


if __name__ == "__main__":
    main()
