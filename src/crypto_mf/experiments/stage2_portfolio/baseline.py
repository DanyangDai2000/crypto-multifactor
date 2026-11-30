"""阶段3 第一步 · 裸 alpha 组合回测（阶段3 baseline）。

把阶段2 定型的候选 alpha 直接组合成可交易组合，跑完整画像，
作为后续组合层优化（调仓频率 / buffer / 权重上限 / funding λ / 回撤控制）的对照基准。

核心 alpha（阶段2 评级结论）：
- parkinson_30d  低波（A 级，方向：越小越好）
- vol_30d        低波（A 级，方向：越小越好）
- tail_count_30d 极端波动少（B 级辅助，方向：越小越好）

组合口径（本步 = 纯 alpha，无过滤 / 无 buffer / 无 cap / 无 funding 惩罚 / 无回撤控制）：
- 预处理：每日横截面 MAD 3σ winsorize → 横截面 z-score
- score = -(z_parkinson + z_vol + 0.5 * z_tail)，越大越好
- TopK：K_t = min(10, floor(M_t/3))，K_t < 5 空仓；等权 1/K_t
- 成交：t 日收盘生成信号，t+1 日 open 成交（复用 portfolio/backtest，无前视）
- 成本：taker 0.04% + 滑点 0.05%（单边 0.09%）+ funding 做多扣除

对比：BTC 买入持有 / Universe 等权 / 流动性 TopK 等权（同口径扣成本）。

运行：.venv/bin/python scripts/run_stage.py stage2_portfolio
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd


from crypto_mf.data import loader as dl
from crypto_mf.factors import engine as fe
from crypto_mf.portfolio import baselines as bl
from crypto_mf.portfolio import construction as port
from crypto_mf.portfolio import backtest as bt
from crypto_mf import config as cfg

from crypto_mf.paths import ROOT as BASE, ARTIFACTS

# 以下全部来自 config/strategy.yaml（单一出处）
START = cfg.START
MAX_K = cfg.MAX_K
MIN_K = cfg.MIN_K
DENOM = cfg.DENOM                 # K_t = floor(M_t / DENOM)
TAIL_WEIGHT = cfg.TAIL_WEIGHT     # 辅助因子 tail_count_30d 的相对权重
WINSOR_K = cfg.WINSOR_K
TAIL_WINDOW = cfg.TAIL_WINDOW
TAIL_ABS_RET = cfg.TAIL_ABS_RET


def _winsorize_mad(s: pd.Series, k: float = WINSOR_K) -> pd.Series:
    """每日横截面 MAD kσ 截断（对齐阶段2 口径；k 来自 config）。"""
    med = s.median()
    mad = (s - med).abs().median()
    if not np.isfinite(mad) or mad == 0:
        return s
    lo = med - k * 1.4826 * mad
    hi = med + k * 1.4826 * mad
    return s.clip(lo, hi)


def _xs_zscore(df: pd.DataFrame) -> pd.DataFrame:
    """横截面 z-score（逐日），std=0 或 NaN 记为 0。"""
    mu = df.mean(axis=1)
    sd = df.std(axis=1, ddof=0)
    sd = sd.replace(0.0, np.nan)
    out = df.sub(mu, axis=0).div(sd, axis=0)
    return out.fillna(0.0)


def _build_alpha_factors():
    """构造阶段3 核心 alpha 因子（date×symbol 宽表），已 winsorize + 方向对齐（越大越好）。"""
    base, close = fe.build_factor_library()
    ret_1d = close.pct_change(fill_method=None)

    # tail_count_30d：过去 TAIL_WINDOW 天 |日收益| > TAIL_ABS_RET 的天数（阶段2 口径）
    tail = (ret_1d.abs() > TAIL_ABS_RET).astype(float).rolling(TAIL_WINDOW).sum()

    raw = {
        "parkinson_30d": base["parkinson_30d"],
        "vol_30d": base["vol_30d"],
        "tail_count_30d": tail,
    }
    # 每日横截面 winsorize → z-score → 方向对齐（低波/少极端 越小越好 → 取负号 越大越好）
    aligned = {}
    for name, f in raw.items():
        w = f.apply(_winsorize_mad, axis=1)
        aligned[name] = -_xs_zscore(w)   # 方向 -1：越小越好
    return aligned, close


def generate_alpha_targets(alpha: dict, uni_map: dict, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """逐日生成目标权重：score = z_park + z_vol + 0.5*z_tail（越大越好）→ TopK 等权。"""
    all_symbols = sorted({s for pool in uni_map.values() for s in pool})
    targets = pd.DataFrame(0.0, index=pd.DatetimeIndex(list(dates)), columns=all_symbols)

    for t in dates:
        month = str(t.to_period("M"))
        pool = sorted(uni_map.get(month, ()))
        if not pool:
            continue

        comp = None
        for name, panel in alpha.items():
            if t not in panel.index:
                continue
            row = panel.loc[t].reindex(pool).astype(float)
            w = cfg.FACTOR_WEIGHTS.get(name, 1.0)
            comp = row * w if comp is None else comp + row * w

        if comp is None:
            continue
        comp = comp.replace([np.inf, -np.inf], np.nan).dropna()
        if comp.empty:
            continue

        M_t = len(comp)
        K_t = min(MAX_K, M_t // DENOM)
        if K_t < MIN_K:
            continue

        top = comp.nlargest(K_t).index
        targets.loc[t, top] = 1.0 / K_t

    return targets


def main():
    print("=" * 96)
    print("阶段3 baseline · 裸 alpha 组合回测（低波核心 parkinson+vol + 辅助 tail）")
    print("=" * 96)

    uni_map = dl.universe_by_month()
    dates = dl.trading_dates(start=START)
    print(f"[口径] 生效月池 {len(uni_map)} 个；交易日 {dates[0].date()} ~ {dates[-1].date()}（{len(dates)} 天）")

    alpha, close = _build_alpha_factors()
    print(f"[因子] 核心 alpha：{list(alpha.keys())}（已 MAD winsorize + z-score + 方向对齐，越大越好）")

    targets = alpha_targets = generate_alpha_targets(alpha, uni_map, dates)
    n_signal = int((targets.sum(axis=1) > 0).sum())
    avg_hold = (targets > 0).sum(axis=1).mean()
    print(f"[组合] 有信号日 {n_signal}；平均持仓个数 {avg_hold:.2f}")

    positions = port.build_positions(targets)
    res = bt.run_backtest(positions, dates)
    s = bt.summarize(res)

    # 基准（同口径扣成本）
    t_eq = bl.generate_universe_equal_targets(uni_map, dates, close)
    t_liq = bl.generate_liquidity_topk_targets(uni_map, dates, close, fe.build_quote_volume_30d())
    res_eq = bt.run_backtest(port.build_positions(t_eq), dates)
    res_liq = bt.run_backtest(port.build_positions(t_liq), dates)
    s_eq = bt.summarize(res_eq)
    s_liq = bt.summarize(res_liq)

    print()
    print("=" * 96)
    print("阶段3 baseline 结果（扣 taker 0.04% + 滑点 0.05% + funding）")
    print("=" * 96)
    rows = [
        ("阶段3 裸 alpha（低波+tail）", s),
        ("Baseline1  Universe 等权", s_eq),
        ("Baseline2  流动性 TopK 等权", s_liq),
    ]
    hdr = f"  {'':30s}{'总收益':>10s}{'年化':>9s}{'Sharpe':>9s}{'最大回撤':>9s}{'单边换手/日':>12s}{'成本合计':>10s}{'funding合计':>12s}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for label, r in rows:
        print(f"  {label:30s}"
              f"{r['total_ret']:>10.2%}"
              f"{r['ann_ret']:>9.2%}"
              f"{r['sharpe']:>9.2f}"
              f"{r['max_dd']:>9.2%}"
              f"{r['avg_turnover_oneside']:>12.2%}"
              f"{r['total_cost']:>10.2%}"
              f"{r['total_funding_pnl']:>12.2%}")

    print()
    print(f"  BTC 买入持有：总收益 {s['btc_total_ret']:.2%}（净值末值 {res['btc_nav'].iloc[-1]:.4f}）")
    print(f"  阶段3 裸 alpha 净值末值 : {res['nav'].iloc[-1]:.4f}")
    print(f"  Universe 等权净值末值   : {res_eq['nav'].iloc[-1]:.4f}")
    print(f"  流动性 TopK 净值末值    : {res_liq['nav'].iloc[-1]:.4f}")
    print()
    print(f"  （阶段1 v0 参照：净值 2.40 / 总收益 +139.6% / Sharpe 0.58 / MaxDD -86%）")

    # 保存净值归档（数据，非报告）
    out = ARTIFACTS / "stage2_portfolio" / "baseline"
    out.mkdir(parents=True, exist_ok=True)
    nav_df = pd.DataFrame({
        "nav_strategy": res["nav"],
        "nav_btc": res["btc_nav"],
        "nav_universe_equal": res_eq["nav"],
        "nav_liquidity_topk": res_liq["nav"],
    })
    nav_df.to_csv(out / "nav.csv")
    print(f"[归档] 净值序列已存 {out / 'nav.csv'}")


if __name__ == "__main__":
    main()
