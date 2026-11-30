"""阶段3 第四步 · 权重上限 / BTC·ETH cap（解决大币集中）。

基准（阶段3 第三步结论）：λ=1 + 调仓频率 3D + buffer 2.0
  → 净值 2.49 / Sharpe 0.57 / 换手 0.72%/日 / 成本 2.90% / funding -44.79% / 回撤 -82.98%

本步要回答：
低波 alpha 选出来的仓位是否过度集中在 BTC·ETH 这类主流币？
给它们设权重上限，是否能在不毁掉收益的前提下降低集中度？

手段：
1) BTC·ETH 合计权重上限：20% / 15% / 10%，超出部分按现有权重比例分给其他持仓
2) 单币权重上限：15%（K<7 时才可能触发）
3) 对照：直接把 BTC·ETH 从可选池剔除

口径不变：TopK=min(10, M_t/3)、等权、3D 调仓、buffer=2.0、λ=1、t 收盘信号 t+1 开盘成交、
成本双边换手×0.09%、funding 按持仓名义扣除。

运行：.venv/bin/python scripts/run_stage.py stage2_portfolio
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from crypto_mf.paths import ROOT as BASE, ARTIFACTS

from crypto_mf.data import loader as dl
from crypto_mf.portfolio import construction as port
from crypto_mf.portfolio import backtest as bt
from crypto_mf.experiments.stage2_portfolio import baseline as s3
from crypto_mf.experiments.stage2_portfolio import funding_lambda as fl
from crypto_mf.experiments.stage2_portfolio import rebalance_buffer as rb
from crypto_mf import config as cfg

LAMBDA = cfg.FUNDING_LAMBDA
FREQ = cfg.FREQ
BUFFER = cfg.BUFFER
GENS = ["BTCUSDT", "ETHUSDT"]

CAP_GRID = [
    (None, None, False),
    (0.20, None, False),
    (0.15, None, False),
    (0.10, None, False),
    (None, 0.15, False),
    (0.15, 0.15, False),
    (None, None, True),   # 剔除 BTC·ETH 对照
]


def apply_caps(w: pd.Series, cap_gen, cap_single) -> pd.Series:
    """把超限权重按现有权重比例分给其他持仓（无其他持仓时留现金）。"""
    w = w.copy()
    if w.sum() <= 0:
        return w

    def redistribute(excess, donors):
        others = [x for x in w.index if x not in donors and w[x] > 0]
        if others and w[others].sum() > 0:
            w[others] += excess * w[others] / w[others].sum()

    if cap_single:
        for sym in list(w.index):
            if w[sym] > cap_single + 1e-12:
                excess = w[sym] - cap_single
                w[sym] = cap_single
                redistribute(excess, [sym])

    if cap_gen:
        have = [g for g in GENS if g in w.index and w[g] > 0]
        tot = float(w[have].sum()) if have else 0.0
        if tot > cap_gen + 1e-12:
            w[have] = w[have] * (cap_gen / tot)
            redistribute(tot - cap_gen, have)

    return w


def main():
    print("=" * 118)
    print(f"阶段3 · 权重上限 / BTC·ETH cap（基准：λ={LAMBDA}, freq={FREQ}D, buffer={BUFFER}）")
    print("=" * 118)

    uni_map = dl.universe_by_month()
    dates = dl.trading_dates()
    alpha, _ = s3._build_alpha_factors()
    fund_z = fl.xs_zscore_mad(fl.build_funding_cost())
    print(f"[口径] 交易日 {dates[0].date()} ~ {dates[-1].date()}（{len(dates)} 天）")

    rows = []
    navs = {}
    for cap_gen, cap_single, exclude in CAP_GRID:
        um = uni_map
        if exclude:
            um = {m: [s for s in pool if s not in GENS] for m, pool in uni_map.items()}

        targets = rb.generate_targets(alpha, fund_z, um, dates, LAMBDA, FREQ, BUFFER)
        if cap_gen is not None or cap_single is not None:
            adj = targets.apply(lambda r: apply_caps(r, cap_gen, cap_single), axis=1)
            targets = adj

        positions = port.build_positions(targets)
        res = bt.run_backtest(positions, dates)
        s = bt.summarize(res)

        gen_w = targets[[c for c in GENS if c in targets.columns]].sum(axis=1)
        max_w = targets.max(axis=1)

        label = ("剔除 BTC·ETH" if exclude
                 else f"gen={cap_gen if cap_gen else '—'} single={cap_single if cap_single else '—'}")
        rows.append({
            "label": label,
            "cap_gen": cap_gen,
            "cap_single": cap_single,
            "exclude_gen": exclude,
            "nav_end": float(res["nav"].iloc[-1]),
            "total_ret": s["total_ret"],
            "ann_ret": s["ann_ret"],
            "sharpe": s["sharpe"],
            "max_dd": s["max_dd"],
            "turnover": s["avg_turnover_oneside"],
            "total_cost": s["total_cost"],
            "total_funding": s["total_funding_pnl"],
            "avg_gen_weight": float(gen_w.mean()),
            "avg_max_weight": float(max_w.mean()),
        })
        navs[label] = res["nav"]
        print(f"  {label:<34} 净值 {rows[-1]['nav_end']:.4f} / "
              f"BTC·ETH 权重 {rows[-1]['avg_gen_weight']:.2%} / Sharpe {s['sharpe']:.2f}")

    df = pd.DataFrame(rows)

    print()
    print("=" * 118)
    print("权重上限 / BTC·ETH cap 结果（扣除成本 + funding）")
    print("=" * 118)
    hdr = (f"  {'方案':<36s}{'净值':>9s}{'总收益':>10s}{'年化':>8s}{'Sharpe':>8s}"
           f"{'最大回撤':>10s}{'换手/日':>9s}{'成本':>9s}{'funding':>10s}{'BTC·ETH权重':>13s}{'最大单币':>9s}")
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for r in rows:
        print(f"  {r['label']:<36s}"
              f"{r['nav_end']:>9.4f}"
              f"{r['total_ret']:>10.2%}"
              f"{r['ann_ret']:>8.2%}"
              f"{r['sharpe']:>8.2f}"
              f"{r['max_dd']:>10.2%}"
              f"{r['turnover']:>9.2%}"
              f"{r['total_cost']:>9.2%}"
              f"{r['total_funding']:>10.2%}"
              f"{r['avg_gen_weight']:>13.2%}"
              f"{r['avg_max_weight']:>9.2%}")

    base = rows[0]
    print()
    print("  相对基准（无 cap）的变化：")
    for r in rows[1:]:
        print(f"   {r['label']:<34s} 净值 {r['nav_end'] - base['nav_end']:+.3f}"
              f" / Sharpe {r['sharpe'] - base['sharpe']:+.2f}"
              f" / BTC·ETH 权重 {r['avg_gen_weight'] - base['avg_gen_weight']:+.2%}")

    out = ARTIFACTS / "stage2_portfolio" / "cap"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "weight_cap.csv", index=False)
    pd.DataFrame(navs).to_csv(out / "weight_cap_nav.csv")
    print(f"\n[归档] {out / 'weight_cap.csv'}")
    print(f"[归档] {out / 'weight_cap_nav.csv'}")


if __name__ == "__main__":
    main()
