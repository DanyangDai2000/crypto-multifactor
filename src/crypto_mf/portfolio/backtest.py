"""1-E 回测：扣 taker 手续费 + 滑点 + funding，输出净值，对比 BTC baseline。

成本口径（README v1.3）：
- taker 手续费 0.04% + 滑点单边 0.05% → 单边合计 0.09%。
- 换手（双边）= sum(|positions[t] - positions[t-1]|)；成本 = 双边换手 × 单边费率。
- funding（Long-only）：funding_pnl[t] = -funding_sum_1d[t] × notional（正 funding = 多付空，做多要付钱）。

每日时序（t 日）：
- 开盘调仓 positions[t-1] → positions[t]，产生换手与成本。
- 收益按 full 口径拆成两段：
  · 隔夜跳空 close[t-1] → open[t]，由「换仓前」的 positions[t-1] 承担；
  · 日内 open[t] → close[t]，由「换仓后」的 positions[t] 承担。
  gross_ret[t] = Σ positions[t-1] × gap[t] + Σ positions[t] × intraday[t]
  这正是真实 P&L（不是只计日内、漏掉隔夜）。
- funding 按 positions[t] 持仓名义计入当日已结算 funding。

口径说明：早期版本只计 open→close（漏隔夜 gap），与 close→close 的基准不可比；
现统一为 full（= close→close 的等价分解），BTC / 同池等权基准同口径。
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd


from crypto_mf.data import loader as dl
from crypto_mf import config as cfg

# 成本口径来自 config/strategy.yaml（单一出处），此处只做命名别名
TAKER_FEE = cfg.TAKER_FEE
SLIPPAGE = cfg.SLIPPAGE
COST_RATE = cfg.COST_RATE  # 单边合计 0.09%


def run_backtest(positions: pd.DataFrame, dates: pd.DatetimeIndex) -> dict:
    """跑回测，返回结果 dict（含净值序列、各项指标、每日成本/换手/funding）。"""
    kl = dl.load_klines()
    fund = dl.load_funding_daily()

    open_px = kl.pivot(index="date", columns="symbol", values="open").sort_index()
    close_px = kl.pivot(index="date", columns="symbol", values="close").sort_index()
    funding_sum = fund.pivot(index="date", columns="symbol", values="funding_sum_1d").sort_index()

    # 对齐到交易日期范围
    idx = pd.DatetimeIndex(list(dates))
    pos = positions.reindex(index=idx)
    open_px = open_px.reindex(index=idx)
    close_px = close_px.reindex(index=idx)
    # funding 缺失处理规则：按 0 计入（不剔除、不插值）。
    # 实测 917 个合约中 901 个有 funding；16 个 settled 合约无 funding，
    # 其中只有 3 个（BNX/MINA/TLM）有可用日 K；进入过每月 Top30 池的 246 个币
    # 全部同时有 K 线与 funding，因此本规则在回测中实际从未触发。
    funding_sum = funding_sum.reindex(index=idx).fillna(0.0)

    # 列对齐（positions 的列 ⊆ prices 的列）
    common = [c for c in pos.columns if c in open_px.columns and c in close_px.columns]
    pos = pos[common]
    open_px = open_px[common]
    close_px = close_px[common]
    funding_sum = funding_sum.reindex(columns=common).fillna(0.0)

    # 每日组合收益（full 口径：t 日开盘 gap 由 t-1 持仓承担，日内由 t 持仓承担）
    intra = close_px / open_px - 1.0
    gap = open_px / close_px.shift(1) - 1.0
    intra = intra.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    gap = gap.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    pos_prev = pos.shift(1).fillna(0.0)
    gross_ret = (pos * intra).sum(axis=1) + (pos_prev * gap).sum(axis=1)

    # 换手与成本
    delta = pos.diff().fillna(pos)  # 首日 delta = 首日建仓
    turnover = delta.abs().sum(axis=1)  # 双边换手
    cost = turnover * COST_RATE

    # funding（Long-only）
    funding_pnl = -(pos * funding_sum).sum(axis=1)

    # 净收益与净值
    net_ret = gross_ret - cost + funding_pnl
    nav = (1.0 + net_ret).cumprod()

    # BTC baseline（buy-and-hold，close→close，与策略 full 口径等价、可直接比较）
    if "BTCUSDT" in close_px.columns:
        btc_ret = close_px["BTCUSDT"].pct_change(fill_method=None).fillna(0.0)
    else:
        btc_ret = pd.Series(0.0, index=idx)
    btc_nav = (1.0 + btc_ret).cumprod()

    return {
        "nav": nav,
        "btc_nav": btc_nav,
        "net_ret": net_ret,
        "gross_ret": gross_ret,
        "cost": cost,
        "turnover": turnover,
        "funding_pnl": funding_pnl,
    }


def summarize(res: dict, periods_per_year: int = 365) -> dict:
    """汇总关键指标。"""
    nav = res["nav"]
    btc_nav = res["btc_nav"]
    net_ret = res["net_ret"]
    n = len(nav)

    total_ret = nav.iloc[-1] - 1.0
    years = n / periods_per_year
    ann_ret = (nav.iloc[-1] ** (1.0 / years) - 1.0) if years > 0 else np.nan
    sharpe = net_ret.mean() / net_ret.std() * np.sqrt(periods_per_year) if net_ret.std() > 0 else np.nan

    dd = nav / nav.cummax() - 1.0
    max_dd = dd.min()

    # 换手率（单边 = 双边/2）与成本占比
    avg_turnover = res["turnover"].mean() / 2.0
    total_cost = res["cost"].sum()
    total_funding = res["funding_pnl"].sum()

    btc_total = btc_nav.iloc[-1] - 1.0

    return {
        "start": nav.index[0].date(),
        "end": nav.index[-1].date(),
        "n_days": n,
        "total_ret": total_ret,
        "ann_ret": ann_ret,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "avg_turnover_oneside": avg_turnover,
        "total_cost": total_cost,
        "total_funding_pnl": total_funding,
        "btc_total_ret": btc_total,
        "excess_vs_btc": total_ret - btc_total,
    }
