"""阶段3 第五步 · 交易明细与阶段3 收口。

阶段3 定型配置（前三步结论）：
- alpha = z_parkinson_30d + z_vol_30d + 0.5·z_tail_count_30d（方向已对齐，越大越好）
- funding 惩罚 λ=1：score -= 1.0 × z(funding_30d)
- 调仓频率 3 日一次，buffer 2.0（旧持仓在前 K×2 名内不换出）
- TopK = min(10, floor(M_t/3))，K_t < 5 空仓；等权；不加权重上限

计划书对阶段3 的交付要求：净值 + 交易明细。本脚本补齐交易明细：
1) trade_ledger：每一次买入/卖出/调仓（日期、币、方向、权重前后、变动、成交价、名义金额、成本）
2) holdings_daily：逐日持仓权重（长表）
3) 净值序列（含回撤、毛收益、成本、funding 拆解）
4) 分年度表现（供阶段5 稳健性验证复用）

成交口径（与 backtest 一致）：
- t−1 日收盘生成目标权重 → t 日开盘成交，成交价 = t 日 open
- 单边费率 0.04% 手续费 + 0.05% 滑点 = 0.09%；成本 = |权重变动| × 0.09%
- funding 按持仓名义从当日收益中扣除
- 名义金额按初始本金 100,000 USDT × 前一日净值折算（仅用于展示量级）

注意（已知简化）：回测按「目标权重矩阵」计算，非调仓日权重漂移产生的隐性再平衡未计成本，
因此成本估计略偏乐观，这一点在阶段5 参数扰动中需一并考虑。

运行：.venv/bin/python scripts/run_stage.py stage2_portfolio
"""

import sys
from pathlib import Path
from typing import Optional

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
INIT_CAPITAL = cfg.INIT_CAPITAL
EPS = 1e-12


def build_ledger(positions: pd.DataFrame, nav: pd.Series, dates: pd.DatetimeIndex,
                 open_px: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """逐笔成交明细 + 逐日持仓长表。"""
    prev_pos = positions.shift(1).fillna(0.0)
    delta = positions - prev_pos
    nav_prev = nav.shift(1).fillna(1.0)

    records = []
    for i, t in enumerate(dates):
        d = delta.loc[t]
        d = d[d.abs() > EPS]
        if d.empty:
            continue
        cap = INIT_CAPITAL * float(nav_prev.loc[t])
        signal_date = dates[i - 1] if i > 0 else pd.NaT
        is_rebal = bool(i > 0 and (i - 1) % FREQ == 0)
        for sym, dv in d.items():
            dv = float(dv)
            px = float(open_px.loc[t, sym]) if (t in open_px.index and sym in open_px.columns) else np.nan
            records.append({
                "date": t.date(),
                "signal_date": signal_date.date() if pd.notna(signal_date) else None,
                "is_rebalance": is_rebal,
                "symbol": sym,
                "side": "BUY" if dv > 0 else "SELL",
                "weight_before": float(prev_pos.loc[t, sym]),
                "weight_after": float(positions.loc[t, sym]),
                "delta_weight": dv,
                "price_open": px,
                "notional_usdt": abs(dv) * cap,
                "cost_usdt": abs(dv) * cap * bt.COST_RATE,
                "nav_before": float(nav_prev.loc[t]),
            })

    ledger = pd.DataFrame(records)

    hold = positions.stack().reset_index()
    hold.columns = ["date", "symbol", "weight"]
    hold = hold[hold["weight"] > EPS].copy()
    hold["date"] = hold["date"].dt.date
    return ledger, hold


def symbol_stats(ledger: pd.DataFrame, positions: pd.DataFrame) -> pd.DataFrame:
    """单币统计：成交次数、累计换手、持仓天数、持有段数与平均持有长度。"""
    g = ledger.groupby("symbol").agg(
        n_trades=("delta_weight", "size"),
        n_buy=("side", lambda x: int((x == "BUY").sum())),
        n_sell=("side", lambda x: int((x == "SELL").sum())),
        total_abs_weight=("delta_weight", lambda x: float(np.abs(x).sum())),
        avg_trade_size=("delta_weight", lambda x: float(np.abs(x).mean())),
    )
    g["hold_days"] = (positions > EPS).sum(axis=0).reindex(g.index).astype(int)
    g["hold_ratio"] = g["hold_days"] / len(positions)

    # 持有段数：出现 0 → >0 的次数
    spells = {}
    for sym in g.index:
        held = (positions[sym] > EPS).astype(int)
        spells[sym] = int(((held.diff() == 1) & (held == 1)).sum() + (1 if held.iloc[0] == 1 else 0))
    g["n_spells"] = pd.Series(spells)
    g["avg_spell_days"] = g["hold_days"] / g["n_spells"].replace(0, np.nan)
    return g.sort_values("total_abs_weight", ascending=False)


def _cum(ret: pd.Series) -> float:
    """区间复利累计（与净值同口径）。"""
    return float((1.0 + ret).prod() - 1.0)


def _split(gross: pd.Series, cost: pd.Series, fund: pd.Series) -> dict:
    """把区间收益拆成「毛收益 + 成本拖累 + funding 拖累」。

    口径：毛收益与两步拖累都按净值口径（顺序复利扣减），三项严格可加、且与
    净值对得上；算术累加值另存 cost_sum / funding_sum，只用于线性分解参考。
    """
    g = _cum(gross)
    after_cost = _cum(gross - cost)
    net = _cum(gross - cost + fund)
    return {
        "gross_ret": g,
        "cost": after_cost - g,
        "funding": net - after_cost,
        "cost_sum": float(cost.sum()),
        "funding_sum": float(fund.sum()),
    }


def yearly_stats(res: dict, ledger: pd.DataFrame) -> pd.DataFrame:
    nav, net, gross = res["nav"], res["net_ret"], res["gross_ret"]
    cost, fund, turn = res["cost"], res["funding_pnl"], res["turnover"]
    rows = []
    for y, idx in nav.groupby(nav.index.year).groups.items():
        seg = nav.loc[idx]
        yr_ret = seg.iloc[-1] / (nav.shift(1).loc[idx[0]] if idx[0] != nav.index[0] else 1.0) - 1.0
        dd = (seg / seg.cummax() - 1.0).min()
        sd = net.loc[idx].std()
        row = {
            "year": int(y),
            "ret": float(yr_ret),
            "max_dd": float(dd),
            "sharpe": float(net.loc[idx].mean() / sd * np.sqrt(365)) if sd and sd > 0 else np.nan,
        }
        row.update(_split(gross.loc[idx], cost.loc[idx], fund.loc[idx]))
        row.update({
            "turnover_oneside": float(turn.loc[idx].mean() / 2.0),
            "n_trades": int((ledger["date"].astype(str).str[:4] == str(y)).sum()) if not ledger.empty else 0,
        })
        rows.append(row)
    return pd.DataFrame(rows)


def oos_stats(res: dict, ledger: pd.DataFrame, start: Optional[str] = None) -> dict:
    """封存期（样本外）表现：起点取 config.OOS_START，此处只读取、不调参。"""
    start = start or cfg.OOS_START
    nav, net = res["nav"], res["net_ret"]
    seg = nav[nav.index >= pd.Timestamp(start)]
    base = float(nav[nav.index < pd.Timestamp(start)].iloc[-1])
    ret = float(seg.iloc[-1] / base - 1.0)
    dd = float((seg / seg.cummax() - 1.0).min())
    n = net[net.index >= pd.Timestamp(start)]
    sd = n.std()
    mask = res["gross_ret"].index >= pd.Timestamp(start)
    out = {
        "start": start,
        "end": str(seg.index[-1].date()),
        "nav_end": float(seg.iloc[-1]),
        "ret": ret,
        "max_dd": dd,
        "sharpe": float(n.mean() / sd * np.sqrt(365)) if sd and sd > 0 else np.nan,
    }
    out.update(_split(res["gross_ret"][mask], res["cost"][mask], res["funding_pnl"][mask]))
    out["n_trades"] = int((ledger["date"].astype(str) >= start).sum())
    return out


def main():
    print("=" * 112)
    print("阶段3 第五步 · 交易明细与收口（λ=1 / 3D 调仓 / buffer 2.0 / 无权重上限）")
    print("=" * 112)

    uni_map = dl.universe_by_month()
    dates = dl.trading_dates()
    print(f"[口径] 交易日 {dates[0].date()} ~ {dates[-1].date()}（{len(dates)} 天）")

    alpha, _ = s3._build_alpha_factors()
    fund_z = fl.xs_zscore_mad(fl.build_funding_cost())

    targets = rb.generate_targets(alpha, fund_z, uni_map, dates, LAMBDA, FREQ, BUFFER)
    positions = port.build_positions(targets)
    res = bt.run_backtest(positions, dates)
    s = bt.summarize(res)

    kl = dl.load_klines()
    open_px = kl.pivot(index="date", columns="symbol", values="open").sort_index().reindex(dates)

    ledger, hold = build_ledger(positions, res["nav"], dates, open_px)
    sym = symbol_stats(ledger, positions)
    yr = yearly_stats(res, ledger)
    oos = oos_stats(res, ledger)

    # ---------- 汇总 ----------
    n_rebal = int(ledger["date"].nunique())
    n_decide = int((np.arange(len(dates)) % FREQ == 0).sum())
    print()
    print("=" * 112)
    print("阶段3 定型配置 · 业绩与交易概况")
    print("=" * 112)
    print(f"  净值 {s['total_ret'] + 1:.4f} / 总收益 {s['total_ret']:.2%} / 年化 {s['ann_ret']:.2%} / "
          f"Sharpe {s['sharpe']:.2f} / 最大回撤 {s['max_dd']:.2%}")
    print(f"  单边换手 {s['avg_turnover_oneside']:.2%}/日 / 累计成本 {s['total_cost']:.2%} / "
          f"funding {s['total_funding_pnl']:.2%}")
    print()
    print(f"  调仓决策 {n_decide} 次（每 3 日一次），其中真正动仓 {n_rebal} 次"
          f"（{n_rebal / n_decide:.1%}，其余被 buffer 保留原持仓）")
    print(f"  成交笔数 {len(ledger):,} 笔（买入 {int((ledger['side'] == 'BUY').sum()):,} / "
          f"卖出 {int((ledger['side'] == 'SELL').sum()):,}）")
    print(f"  平均每次动仓 {len(ledger) / max(n_rebal, 1):.2f} 笔；单笔平均权重变动 "
          f"{ledger['delta_weight'].abs().mean():.2%}")
    print(f"  平均持仓 {float((positions > EPS).sum(axis=1).mean()):.2f} 个；"
          f"单边换手合计 {float(ledger['delta_weight'].abs().sum()) / 2:.2f} 倍本金")
    print(f"  成本校验：明细合计 {ledger['cost_usdt'].sum():,.0f} USDT（按 10 万本金折算）")

    print()
    print("=" * 112)
    print("成交最活跃的 10 个币")
    print("=" * 112)
    print(f"  {'币':<12s}{'成交笔数':>9s}{'买入':>7s}{'卖出':>7s}{'累计换手':>11s}{'持仓天数':>9s}"
          f"{'持有占比':>9s}{'持有段数':>9s}{'平均持有':>9s}")
    print("  " + "-" * 100)
    for sym_name, r in sym.head(10).iterrows():
        print(f"  {sym_name:<12s}{int(r['n_trades']):>9d}{int(r['n_buy']):>7d}{int(r['n_sell']):>7d}"
              f"{r['total_abs_weight']:>11.2f}{int(r['hold_days']):>9d}{r['hold_ratio']:>9.1%}"
              f"{int(r['n_spells']):>9d}{r['avg_spell_days']:>9.1f}")
    print(f"\n  共交易 {len(sym)} 个不同币种；持仓覆盖 {int((sym['hold_days'] > 0).sum())} 个")

    print()
    print("=" * 112)
    print("分年度表现")
    print("=" * 112)
    print(f"  {'年份':>6s}{'收益':>10s}{'最大回撤':>10s}{'Sharpe':>8s}{'毛收益':>10s}"
          f"{'成本':>9s}{'funding':>10s}{'换手/日':>9s}{'成交笔数':>9s}")
    print("  " + "-" * 92)
    for _, r in yr.iterrows():
        print(f"  {int(r['year']):>6d}{r['ret']:>10.2%}{r['max_dd']:>10.2%}{r['sharpe']:>8.2f}"
              f"{r['gross_ret']:>10.2%}{r['cost']:>9.2%}{r['funding']:>10.2%}"
              f"{r['turnover_oneside']:>9.2%}{int(r['n_trades']):>9d}")

    print()
    print("=" * 112)
    print(f"封存期（{oos['start']} 起）表现 —— 阶段2 设定的样本外区间，只读取不调参")
    print("=" * 112)
    print(f"  区间 {oos['start']} ~ {oos['end']}；收益 {oos['ret']:.2%} / Sharpe {oos['sharpe']:.2f} / "
          f"最大回撤 {oos['max_dd']:.2%}")
    print(f"  拆解（净值口径）：毛收益 {oos['gross_ret']:.2%} / 成本拖累 {oos['cost']:.2%} / "
          f"funding 拖累 {oos['funding']:.2%} / 合计 {oos['ret']:.2%} / 成交 {oos['n_trades']} 笔")

    # ---------- 归档 ----------
    out = ARTIFACTS / "stage2_portfolio" / "final"
    out_tr = ARTIFACTS / "stage2_portfolio" / "trades"
    out_pd = ARTIFACTS / "stage2_portfolio" / "periods"
    for d in (out, out_tr, out_pd):
        d.mkdir(parents=True, exist_ok=True)

    nav_df = pd.DataFrame({
        "nav": res["nav"],
        "nav_btc": res["btc_nav"],
        "drawdown": res["nav"] / res["nav"].cummax() - 1.0,
        "gross_ret": res["gross_ret"],
        "net_ret": res["net_ret"],
        "cost": res["cost"],
        "funding_pnl": res["funding_pnl"],
        "turnover_2side": res["turnover"],
    })
    nav_df.index.name = "date"
    nav_df.to_csv(out / "nav.csv")

    summary = pd.DataFrame([{
        "config": f"lambda={LAMBDA}, freq={FREQ}D, buffer={BUFFER}, no_cap",
        "start": s["start"], "end": s["end"], "n_days": s["n_days"],
        "nav_end": float(res["nav"].iloc[-1]),
        "total_ret": s["total_ret"], "ann_ret": s["ann_ret"], "sharpe": s["sharpe"],
        "max_dd": s["max_dd"], "turnover_oneside": s["avg_turnover_oneside"],
        "total_cost": s["total_cost"], "total_funding": s["total_funding_pnl"],
        "btc_total_ret": s["btc_total_ret"],
        "n_trades": len(ledger), "n_trade_days": n_rebal,
        "avg_trades_per_rebalance": len(ledger) / max(n_rebal, 1),
        "n_symbols_traded": len(sym),
        "avg_holdings": float((positions > EPS).sum(axis=1).mean()),
    }])
    summary.to_csv(out / "summary.csv", index=False)

    ledger.to_csv(out_tr / "ledger.csv", index=False)
    hold.to_csv(out_tr / "holdings_daily.csv", index=False)
    sym.to_csv(out_tr / "symbol_stats.csv")
    yr.to_csv(out_pd / "yearly.csv", index=False)
    pd.DataFrame([oos]).to_csv(out_pd / "oos.csv", index=False)

    print()
    for f in [out / "nav.csv", out / "summary.csv", out_tr / "ledger.csv",
              out_tr / "holdings_daily.csv", out_tr / "symbol_stats.csv",
              out_pd / "yearly.csv", out_pd / "oos.csv"]:
        print(f"[归档] {f}")


if __name__ == "__main__":
    main()
