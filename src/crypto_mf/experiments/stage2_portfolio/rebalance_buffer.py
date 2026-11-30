"""阶段3 第三步 · 调仓频率 + buffer（降低换手与成本）。

背景（阶段3 已完成的实验）：
- baseline（λ=0）：净值 1.62 / 换手 3.79%/日 / 成本 15.26% / funding -57.63%
- funding λ=1：净值 1.69 / 换手 4.15%/日 / 成本 16.70% / funding -36.00%
funding 惩罚把成本反而推高了（排序变化更频繁）。本步用两个手段压换手：
  1) 调仓频率：每 N 个交易日才重新选币（N=1/3/7），非调仓日沿用上一期持仓
  2) buffer：已持有的币只要还排在前 K×buffer 名内就不换出，新币只在名额空缺时补入

口径：
- alpha 与 funding 惩罚固定 λ=1（上一轮结论的平衡点）
- score = z_park + z_vol + 0.5·z_tail − 1.0 × z(funding_30d)
- TopK = min(10, M_t/3)，K_t < 5 空仓；等权
- buffer_mult=1.0 时退化为纯 TopK（校准用）
- t 收盘信号 → t+1 开盘成交；成本双边换手 × 0.09%；funding 按持仓名义扣除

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
from crypto_mf import config as cfg

MAX_K = s3.MAX_K
MIN_K = s3.MIN_K
DENOM = s3.DENOM
TAIL_WEIGHT = s3.TAIL_WEIGHT

# 定型档来自 config；下面的 FREQS / BUFFERS 是扫描网格（实验设计，不进 config）
LAMBDA = cfg.FUNDING_LAMBDA
FREQS = [1, 3, 7]
BUFFERS = [1.0, 1.5, 2.0]
assert cfg.FREQ in FREQS and cfg.BUFFER in BUFFERS, "扫描网格必须覆盖定型档"


def generate_targets(alpha: dict, fund_z: pd.DataFrame, uni_map: dict,
                     dates: pd.DatetimeIndex, lam: float,
                     freq: int, buffer_mult: float) -> pd.DataFrame:
    """按调仓频率 + buffer 生成目标权重（非调仓日沿用上一交易日持仓）。"""
    all_symbols = sorted({s for pool in uni_map.values() for s in pool})
    targets = pd.DataFrame(0.0, index=pd.DatetimeIndex(list(dates)), columns=all_symbols)

    cur: list[str] = []
    prev_row = pd.Series(0.0, index=all_symbols)

    for i, t in enumerate(dates):
        if i % freq != 0:
            targets.loc[t] = prev_row
            continue

        pool = sorted(uni_map.get(str(t.to_period("M")), ()))
        if not pool:
            targets.loc[t] = prev_row
            continue

        comp = None
        for name, panel in alpha.items():
            if t not in panel.index:
                continue
            row = panel.loc[t].reindex(pool).astype(float)
            wgt = TAIL_WEIGHT if name == "tail_count_30d" else 1.0
            comp = row * wgt if comp is None else comp + row * wgt
        if comp is None:
            targets.loc[t] = prev_row
            continue

        if lam > 0 and t in fund_z.index:
            fz = fund_z.loc[t].reindex(pool).astype(float)
            comp = comp - lam * fz.fillna(0.0)

        comp = comp.replace([np.inf, -np.inf], np.nan).dropna()
        if comp.empty:
            targets.loc[t] = prev_row
            continue

        K_t = min(MAX_K, len(comp) // DENOM)
        if K_t < MIN_K:
            targets.loc[t] = prev_row
            continue

        ranked = comp.sort_values(ascending=False).index
        cur_set = set(cur)
        # buffer：只保留还在前 K×buffer 名内的旧持仓（按 rank 顺序）
        gate = int(np.ceil(K_t * buffer_mult))
        keep = [s for s in ranked[:gate] if s in cur_set][:K_t]
        keep_set = set(keep)
        fill = [s for s in ranked if s not in keep_set][: K_t - len(keep)]
        hold = keep + fill

        targets.loc[t] = 0.0
        targets.loc[t, hold] = 1.0 / len(hold)
        cur = hold
        prev_row = targets.loc[t]

    return targets


def main():
    print("=" * 110)
    print("阶段3 · 调仓频率 + buffer 扫描（固定 λ=1 的 funding 惩罚）")
    print("=" * 110)

    uni_map = dl.universe_by_month()
    dates = dl.trading_dates()
    print(f"[口径] 交易日 {dates[0].date()} ~ {dates[-1].date()}（{len(dates)} 天）；λ={LAMBDA}")

    alpha, close = s3._build_alpha_factors()
    fund_30d = fl.build_funding_cost()
    fund_z = fl.xs_zscore_mad(fund_30d)

    rows = []
    navs = {}
    for freq in FREQS:
        for bm in BUFFERS:
            targets = generate_targets(alpha, fund_z, uni_map, dates, LAMBDA, freq, bm)
            positions = port.build_positions(targets)
            res = bt.run_backtest(positions, dates)
            s = bt.summarize(res)
            hold_cnt = (targets > 0).sum(axis=1)
            rows.append({
                "freq": freq,
                "buffer_mult": bm,
                "nav_end": float(res["nav"].iloc[-1]),
                "total_ret": s["total_ret"],
                "ann_ret": s["ann_ret"],
                "sharpe": s["sharpe"],
                "max_dd": s["max_dd"],
                "turnover_oneside": s["avg_turnover_oneside"],
                "total_cost": s["total_cost"],
                "total_funding": s["total_funding_pnl"],
                "avg_hold": float(hold_cnt[hold_cnt > 0].mean()),
                "n_rebalance": int((hold_cnt.diff().fillna(1) != 0).sum()),
            })
            navs[(freq, bm)] = res["nav"]
            print(f"  freq={freq}D buffer={bm:<4} 净值 {rows[-1]['nav_end']:.4f} / "
                  f"换手 {s['avg_turnover_oneside']:.2%}/日 / 成本 {s['total_cost']:.2%}")

    df = pd.DataFrame(rows)

    print()
    print("=" * 110)
    print("调仓频率 + buffer 结果（λ=1，扣成本 + funding）")
    print("=" * 110)
    hdr = (f"  {'频率':>6s}{'buffer':>8s}{'净值':>9s}{'总收益':>10s}{'年化':>8s}{'Sharpe':>8s}"
           f"{'最大回撤':>10s}{'换手/日':>9s}{'成本':>9s}{'funding':>10s}{'平均持仓':>9s}")
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for r in rows:
        print(f"  {r['freq']:>5d}D{r['buffer_mult']:>8.1f}"
              f"{r['nav_end']:>9.4f}"
              f"{r['total_ret']:>10.2%}"
              f"{r['ann_ret']:>8.2%}"
              f"{r['sharpe']:>8.2f}"
              f"{r['max_dd']:>10.2%}"
              f"{r['turnover_oneside']:>9.2%}"
              f"{r['total_cost']:>9.2%}"
              f"{r['total_funding']:>10.2%}"
              f"{r['avg_hold']:>9.2f}")

    print()
    print("  参照：λ=1 且每日调仓无 buffer（freq=1, buffer=1.0）应在表首行")
    best_s = df.loc[df["sharpe"].idxmax()]
    low_turn = df.loc[df["turnover_oneside"].idxmin()]
    print(f"  Sharpe 最高：freq={int(best_s['freq'])}D buffer={best_s['buffer_mult']}"
          f"（Sharpe {best_s['sharpe']:.2f}，净值 {best_s['nav_end']:.2f}，换手 {best_s['turnover_oneside']:.2%}）")
    print(f"  换手最低：freq={int(low_turn['freq'])}D buffer={low_turn['buffer_mult']}"
          f"（换手 {low_turn['turnover_oneside']:.2%}，净值 {low_turn['nav_end']:.2f}，Sharpe {low_turn['sharpe']:.2f}）")

    out = ARTIFACTS / "stage2_portfolio" / "rebalance"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "buffer.csv", index=False)
    pd.DataFrame({f"nav_f{r['freq']}_b{r['buffer_mult']:g}": navs[(r["freq"], r["buffer_mult"])]
                  for r in rows}).to_csv(out / "buffer_nav.csv")
    print(f"\n[归档] {out / 'buffer.csv'}")
    print(f"[归档] {out / 'buffer_nav.csv'}")


if __name__ == "__main__":
    main()
