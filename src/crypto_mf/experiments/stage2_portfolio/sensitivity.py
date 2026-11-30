"""敏感性扫描（报告阶段2 第4章）+ 风控方案稳定性（报告阶段3 第5章）。

文件名里的 stage5 是历史遗留编号，与报告阶段号无关：本脚本同时服务两个报告阶段，
产出分别落到 artifacts/stage2_portfolio/sensitivity/ 与 artifacts/stage3_risk/。

阶段2 定型配置（基准）：
- alpha = z_parkinson_30d + z_vol_30d + 0.5·z_tail_count_30d
- funding 惩罚 λ=1；freq=3D；buffer=2.0；TopK=min(10, M_t/3)，K_t<5 空仓；等权
- 结果：净值 2.49 / 年化 16.05% / Sharpe 0.57 / 回撤 -82.98% / 换手 0.72%/日 / 成本 2.90%

五个验证维度（计划书 7.2）：
1) 分年份：逐年收益 / 回撤 / Sharpe，看收益是否靠某一年
2) 分行情：BTC 60 日累计收益 > +20% 为牛、< -20% 为熊、其余为震荡
3) 参数扰动：buffer / freq / λ / TopK 上限 / TopK 分母 / 成本假设（×0.5~×2.0）单维各扰动一遍
4) 池依赖：全池 / 剔 BTC·ETH / 池内流动性前 50% / 后 50%
5) 起点扰动：从 2020-09 / 2021-01 / 2021-07 / 2022-01 / 2023-01 起分别回测
6) 持仓宽度：K 固定 5/8/10/15/20/25，看 alpha 是否只存在于极端低波分位

说明：生效池是「每月流动性 Top30」（README 选池规则 M_t≥30 取 Top30），
所以 M/3 = 10 是 K 的硬上限，MAX_K>10 不会触发——该档在现池下无法扰动，需在报告中说明。
buffer 的临界点也有结构含义：gate = ceil(K×buffer)，K=10 时 buffer=3.0 → gate=30=整个池，
等于「建仓后只要不出池就永不换出」，组合退化为静态持仓，不是参数调优问题。

额外一组（回答阶段4 遗留问题）：
6) 趋势均线参数稳定性：MA50/100/150/200/250 × 跌破后仓位 0.7/0.5/0.3/0.0
   阶段4 里 MA100 半仓净值 6.77、MA200 半仓 3.56，差 1.9 倍（Sharpe 0.83 vs 0.65）。
   若这条曲线对窗口高度敏感，则说明是参数运气，不能作为可交付的风控方案。

注意：成本敏感性用「重算」而不是重跑——cost 序列 = turnover × 0.09%，
把 cost 乘以 k 等价于把费率乘以 k，结果精确且不用重跑。

运行：.venv/bin/python scripts/run_stage.py stage2_portfolio --with-sensitivity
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
from crypto_mf.experiments.stage2_portfolio import funding_lambda as fl
from crypto_mf.risk import controls as s4
from crypto_mf import config as cfg

# ---------- 定型配置（来自 config/strategy.yaml） ----------
LAM = cfg.FUNDING_LAMBDA
FREQ = cfg.FREQ
BUFFER = cfg.BUFFER
MAX_K = cfg.MAX_K
DENOM = cfg.DENOM
MIN_K = cfg.MIN_K
TAIL_W = cfg.TAIL_WEIGHT
OOS_START = cfg.OOS_START

# 扰动网格（单维，其余固定）
GRID_BUFFER = [1.5, 2.0, 2.5, 3.0]
GRID_BUFFER_FINE = [1.75, 2.25, 2.5, 2.75, 3.0, 3.25]   # 定位 buffer 断崖位置
GRID_FREQ = [1, 3, 5, 7]
GRID_LAM = [0.5, 1.0, 1.5, 2.0]
GRID_MAXK = [8, 10, 15, 20]
GRID_DENOM = [2, 3, 4]
GRID_WIDTH = [5, 8, 10, 15, 20, 25]     # 持仓个数固定（denom=1），测试横截面宽度
GRID_COST = [0.5, 1.0, 1.5, 2.0]

STARTS = [cfg.START, "2021-01-01", "2021-07-01", "2022-01-01", "2023-01-01"]

MA_WINDOWS = [50, 100, 150, 200, 250]
MA_LOWS = [0.7, 0.5, 0.3, 0.0]


# ---------------------------------------------------------------- 组合构建
def make_targets(alpha, fund_z, uni_map, dates, lam=LAM, freq=FREQ, buffer_mult=BUFFER,
                 max_k=MAX_K, denom=DENOM, min_k=MIN_K, pool_filter=None, tail_w=TAIL_W):
    """参数化的调仓频率 + buffer 组合构建（口径与阶段3 定型完全一致，只把参数提出来）。"""
    all_symbols = sorted({s for pool in uni_map.values() for s in pool})
    targets = pd.DataFrame(0.0, index=pd.DatetimeIndex(list(dates)), columns=all_symbols)

    cur: list[str] = []
    prev_row = pd.Series(0.0, index=all_symbols)

    for i, t in enumerate(dates):
        if i % freq != 0:
            targets.loc[t] = prev_row
            continue

        pool = sorted(uni_map.get(str(t.to_period("M")), ()))
        if pool_filter is not None:
            pool = pool_filter(t, pool)
        if not pool:
            targets.loc[t] = prev_row
            continue

        comp = None
        for name, panel in alpha.items():
            if t not in panel.index:
                continue
            row = panel.loc[t].reindex(pool).astype(float)
            w = tail_w if name == "tail_count_30d" else 1.0
            comp = row * w if comp is None else comp + row * w
        if comp is None:
            targets.loc[t] = prev_row
            continue

        if lam > 0 and t in fund_z.index:
            comp = comp - lam * fund_z.loc[t].reindex(pool).astype(float).fillna(0.0)

        comp = comp.replace([np.inf, -np.inf], np.nan).dropna()
        if comp.empty:
            targets.loc[t] = prev_row
            continue

        K_t = min(max_k, len(comp) // denom)
        if K_t < min_k:
            targets.loc[t] = prev_row
            continue

        ranked = comp.sort_values(ascending=False).index
        cur_set = set(cur)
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


def stats(res: dict, cost_mult: float = 1.0) -> dict:
    """从回测结果重算指标；cost_mult 把成本序列整体缩放（等价于费率缩放）。"""
    nav = res["nav"]
    net = res["gross_ret"] - res["cost"] * cost_mult + res["funding_pnl"]
    n = len(nav)
    years = n / 365.0
    sd = net.std()
    nav_end = float((1.0 + net).prod())
    dd = (1.0 + net).cumprod()
    dd = dd / dd.cummax() - 1.0
    return {
        "nav_end": nav_end,
        "total_ret": nav_end - 1.0,
        "ann_ret": nav_end ** (1 / years) - 1.0 if years > 0 else np.nan,
        "sharpe": float(net.mean() / sd * np.sqrt(365)) if sd > 0 else np.nan,
        "max_dd": float(dd.min()),
        "turnover_oneside": float(res["turnover"].mean() / 2.0),
        "total_cost": float(res["cost"].sum() * cost_mult),
        "total_funding": float(res["funding_pnl"].sum()),
        "net_ret": net,
    }


def run_once(targets, dates, cost_mult=1.0):
    positions = port.build_positions(targets)
    res = bt.run_backtest(positions, dates)
    return stats(res, cost_mult)


# ---------------------------------------------------------------- 分年份 / 分行情
def yearly_table(net: pd.Series, nav: pd.Series) -> pd.DataFrame:
    rows = []
    for y, idx in nav.groupby(nav.index.year).groups.items():
        seg_nav = nav.loc[idx]
        prev = float(nav.loc[:idx[0]].iloc[-2]) if len(nav.loc[:idx[0]]) > 1 else 1.0
        seg = net.loc[idx]
        sd = seg.std()
        dd = (seg_nav / seg_nav.cummax() - 1.0).min()
        rows.append({
            "year": int(y), "days": len(idx),
            "ret": float(seg_nav.iloc[-1] / prev - 1.0),
            "max_dd": float(dd),
            "sharpe": float(seg.mean() / sd * np.sqrt(365)) if sd > 0 else np.nan,
        })
    return pd.DataFrame(rows)


def regime_labels(btc_close: pd.Series, dates) -> pd.Series:
    """用 BTC 60 日累计收益划分行情：>+20% 牛、<-20% 熊、其余震荡（无重叠、无前视）。"""
    r60 = btc_close.pct_change(60)
    lab = pd.Series("震荡", index=pd.DatetimeIndex(list(dates)))
    lab[r60.reindex(lab.index) > 0.20] = "牛市"
    lab[r60.reindex(lab.index) < -0.20] = "熊市"
    return lab


def regime_table(net: pd.Series, lab: pd.Series, btc_close: pd.Series) -> pd.DataFrame:
    rows = []
    btc_ret = btc_close.pct_change()
    for name in ["牛市", "熊市", "震荡"]:
        m = lab == name
        seg = net[m]
        if seg.empty:
            continue
        cum = float((1.0 + seg).prod() - 1.0)
        sd = seg.std()
        btc_seg = btc_ret.reindex(seg.index).fillna(0.0)
        rows.append({
            "regime": name, "days": int(m.sum()), "share": float(m.mean()),
            "cum_ret": cum,
            "ann_ret": float((1 + cum) ** (365 / len(seg)) - 1.0),
            "sharpe": float(seg.mean() / sd * np.sqrt(365)) if sd > 0 else np.nan,
            "btc_cum_ret": float((1.0 + btc_seg).prod() - 1.0),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 池过滤器
def make_ex_btc_filter():
    def f(t, pool):
        return [s for s in pool if s not in ("BTCUSDT", "ETHUSDT")]
    return f


def make_liq_filter(qv_log: pd.DataFrame, top: bool):
    def f(t, pool):
        if t not in qv_log.index:
            return pool
        v = qv_log.loc[t].reindex(pool).dropna()
        if len(v) < 10:
            return pool
        med = float(v.median())
        sel = set(v[v >= med].index if top else v[v <= med].index)
        return [s for s in pool if s in sel]
    return f


# ---------------------------------------------------------------- 主流程
def main():
    print("=" * 128)
    print("阶段5 稳健性验证 · 阶段3 定型配置（λ=1 / 3D / buffer 2.0 / TopK=min(10, M/3)）")
    print("=" * 128)

    uni_map = dl.universe_by_month()
    dates = dl.trading_dates()
    print(f"[口径] 交易日 {dates[0].date()} ~ {dates[-1].date()}（{len(dates)} 天）")
    pool_sizes = pd.Series([len(v) for v in uni_map.values()])
    print(f"[池] 每月生效池 min {pool_sizes.min()} / 中位 {pool_sizes.median():.0f} / max {pool_sizes.max()}"
          f"（规则：M_t≥30 取流动性 Top30）→ M/3 = 10 是 K 的硬上限，MAX_K>10 不会触发")

    alpha, close = s3._build_alpha_factors()
    fund_z = fl.xs_zscore_mad(fl.build_funding_cost())
    qv_log = np.log1p(fe.build_quote_volume_30d())
    btc_close = close["BTCUSDT"]

    # ---------- 基准 ----------
    base_targets = make_targets(alpha, fund_z, uni_map, dates)
    base = run_once(base_targets, dates)
    print(f"[基准] 净值 {base['nav_end']:.4f} / 年化 {base['ann_ret']:.2%} / Sharpe {base['sharpe']:.2f} / "
          f"回撤 {base['max_dd']:.2%} / 换手 {base['turnover_oneside']:.2%}/日 / 成本 {base['total_cost']:.2%}")

    rows = []

    def record(dim, level, st, extra=None):
        r = {"dim": dim, "level": level, "nav_end": st["nav_end"], "total_ret": st["total_ret"],
             "ann_ret": st["ann_ret"], "sharpe": st["sharpe"], "max_dd": st["max_dd"],
             "turnover_oneside": st["turnover_oneside"], "total_cost": st["total_cost"],
             "total_funding": st["total_funding"],
             "d_nav": st["nav_end"] - base["nav_end"],
             "d_sharpe": st["sharpe"] - base["sharpe"]}
        if extra:
            r.update(extra)
        rows.append(r)

    record("基准", "定型配置", base)

    # ---------- 3) 参数扰动 ----------
    print("\n[1/4] 参数扰动（单维，其余固定为定型配置）")
    for bm in GRID_BUFFER:
        if bm == BUFFER:
            continue
        st = run_once(make_targets(alpha, fund_z, uni_map, dates, buffer_mult=bm), dates)
        record("buffer", f"{bm:g}", st)
        print(f"  buffer={bm:<4g} 净值 {st['nav_end']:.3f} / Sharpe {st['sharpe']:.2f} / 回撤 {st['max_dd']:.2%}")

    for fq in GRID_FREQ:
        if fq == FREQ:
            continue
        st = run_once(make_targets(alpha, fund_z, uni_map, dates, freq=fq), dates)
        record("freq", f"{fq}D", st)
        print(f"  freq={fq}D    净值 {st['nav_end']:.3f} / Sharpe {st['sharpe']:.2f} / 回撤 {st['max_dd']:.2%}")

    # buffer 细分：定位断崖位置（gate = ceil(K×buffer)，K=10 时 gate=30 即整个池）
    print("\n  buffer 细分扫描（K=10，池=30 → gate = 10×buffer）")
    print(f"    {'buffer':>8s}{'gate':>6s}{'净值':>9s}{'Sharpe':>8s}{'最大回撤':>10s}{'换手/日':>9s}")
    fine_rows = []
    for bm in GRID_BUFFER_FINE:
        st = run_once(make_targets(alpha, fund_z, uni_map, dates, buffer_mult=bm), dates)
        gate = int(np.ceil(MAX_K * bm))
        fine_rows.append({"buffer_mult": bm, "gate": gate, "nav_end": st["nav_end"],
                          "sharpe": st["sharpe"], "max_dd": st["max_dd"],
                          "turnover_oneside": st["turnover_oneside"]})
        print(f"    {bm:>8.2f}{gate:>6d}{st['nav_end']:>9.3f}{st['sharpe']:>8.2f}"
              f"{st['max_dd']:>10.2%}{st['turnover_oneside']:>9.2%}")
    print("    → gate ≥ 30（=池大小）时老持仓只要不出池就永不换出，组合退化为静态持仓，alpha 消失")

    for lam in GRID_LAM:
        if lam == LAM:
            continue
        st = run_once(make_targets(alpha, fund_z, uni_map, dates, lam=lam), dates)
        record("lambda", f"{lam:g}", st)
        print(f"  λ={lam:<5g}   净值 {st['nav_end']:.3f} / Sharpe {st['sharpe']:.2f} / 回撤 {st['max_dd']:.2%}")

    for mk in GRID_MAXK:
        if mk == MAX_K:
            continue
        st = run_once(make_targets(alpha, fund_z, uni_map, dates, max_k=mk), dates)
        record("TopK上限", f"{mk}", st)
        print(f"  MAX_K={mk:<3d} 净值 {st['nav_end']:.3f} / Sharpe {st['sharpe']:.2f} / 回撤 {st['max_dd']:.2%}")

    for dn in GRID_DENOM:
        if dn == DENOM:
            continue
        st = run_once(make_targets(alpha, fund_z, uni_map, dates, denom=dn), dates)
        record("TopK分母", f"M/{dn}", st)
        print(f"  DENOM=M/{dn}  净值 {st['nav_end']:.3f} / Sharpe {st['sharpe']:.2f} / 回撤 {st['max_dd']:.2%}")

    for k in GRID_COST:
        st = run_once(base_targets, dates, cost_mult=k)
        record("成本假设", f"×{k:g}", st)
        print(f"  成本×{k:<4g} 净值 {st['nav_end']:.3f} / Sharpe {st['sharpe']:.2f} / 回撤 {st['max_dd']:.2%}")

    # 持仓宽度：K 固定（denom=1），看 alpha 是否集中在极端分位
    print("\n  持仓宽度（K 固定，denom=1；阶段2 五分组每组≈6 币，对应 K≈5~6）")
    print(f"    {'K':>4s}{'净值':>9s}{'年化':>9s}{'Sharpe':>8s}{'最大回撤':>10s}{'换手/日':>9s}{'封存期':>9s}")
    width_rows = []
    for kk in GRID_WIDTH:
        T = make_targets(alpha, fund_z, uni_map, dates, max_k=kk, denom=1, min_k=min(MIN_K, kk))
        st = run_once(T, dates)
        oos = float((1 + st["net_ret"][st["net_ret"].index >= pd.Timestamp(OOS_START)]).prod() - 1)
        width_rows.append({"K": kk, "nav_end": st["nav_end"], "ann_ret": st["ann_ret"],
                           "sharpe": st["sharpe"], "max_dd": st["max_dd"],
                           "turnover_oneside": st["turnover_oneside"], "oos_ret": oos})
        record("持仓宽度", f"K={kk}", st)
        print(f"    {kk:>4d}{st['nav_end']:>9.3f}{st['ann_ret']:>9.2%}{st['sharpe']:>8.2f}"
              f"{st['max_dd']:>10.2%}{st['turnover_oneside']:>9.2%}{oos:>9.2%}")
    print("    → 单调递减说明 alpha 只存在于极端低波分位；阶段3 用 K=10 相当于把 Q1+Q2 混在一起")
    width_df = pd.DataFrame(width_rows)

    # ---------- 4) 池依赖 ----------
    print("\n[2/4] 池依赖")
    pool_variants = [
        ("全池", None),
        ("剔 BTC·ETH", make_ex_btc_filter()),
        ("流动性前 50%", make_liq_filter(qv_log, True)),
        ("流动性后 50%", make_liq_filter(qv_log, False)),
    ]
    pool_rows = []
    for label, pf in pool_variants:
        if pf is None:
            st = base
        else:
            st = run_once(make_targets(alpha, fund_z, uni_map, dates, pool_filter=pf), dates)
        rec = {"pool": label, "nav_end": st["nav_end"], "ann_ret": st["ann_ret"],
               "sharpe": st["sharpe"], "max_dd": st["max_dd"],
               "turnover_oneside": st["turnover_oneside"], "total_cost": st["total_cost"],
               "total_funding": st["total_funding"]}
        pool_rows.append(rec)
        record("池依赖", label, st)
        print(f"  {label:<14s} 净值 {st['nav_end']:.3f} / Sharpe {st['sharpe']:.2f} / 回撤 {st['max_dd']:.2%}")

    # ---------- 5) 起点扰动 ----------
    print("\n[3/4] 起点扰动")
    positions_base = port.build_positions(base_targets)
    start_rows = []
    for s0 in STARTS:
        mask = dates >= pd.Timestamp(s0)
        d_sub = dates[mask]
        res = bt.run_backtest(positions_base.reindex(index=d_sub), d_sub)
        st = stats(res)
        start_rows.append({"start": s0, "end": str(d_sub[-1].date()), "days": len(d_sub),
                           "nav_end": st["nav_end"], "ann_ret": st["ann_ret"],
                           "sharpe": st["sharpe"], "max_dd": st["max_dd"],
                           "total_cost": st["total_cost"], "total_funding": st["total_funding"]})
        record("起点", s0, st)
        print(f"  {s0} 起 净值 {st['nav_end']:.3f} / 年化 {st['ann_ret']:.2%} / "
              f"Sharpe {st['sharpe']:.2f} / 回撤 {st['max_dd']:.2%}")

    # ---------- 1) 分年份 2) 分行情 ----------
    print("\n[4/4] 分年份 / 分行情")
    yr = yearly_table(base["net_ret"], (1.0 + base["net_ret"]).cumprod())
    print("\n  分年份（定型配置）")
    print(f"    {'年份':>6s}{'交易日':>8s}{'收益':>10s}{'最大回撤':>10s}{'Sharpe':>8s}")
    for _, r in yr.iterrows():
        print(f"    {int(r['year']):>6d}{int(r['days']):>8d}{r['ret']:>10.2%}"
              f"{r['max_dd']:>10.2%}{r['sharpe']:>8.2f}")

    lab = regime_labels(btc_close, dates)
    rg = regime_table(base["net_ret"], lab, btc_close)
    print("\n  分行情（BTC 60 日累计收益：>+20% 牛 / <-20% 熊 / 其余震荡）")
    print(f"    {'行情':<6s}{'交易日':>8s}{'占比':>8s}{'策略累计':>10s}{'策略年化':>10s}{'Sharpe':>8s}{'同期BTC':>10s}")
    for _, r in rg.iterrows():
        print(f"    {r['regime']:<6s}{int(r['days']):>8d}{r['share']:>8.2%}{r['cum_ret']:>10.2%}"
              f"{r['ann_ret']:>10.2%}{r['sharpe']:>8.2f}{r['btc_cum_ret']:>10.2%}")

    # K=5（≈阶段2 Q1 口径）与 K=10（阶段3 定型）的分年份 / 分行情对照
    print("\n  K=5（≈阶段2 Q1 口径）vs K=10（阶段3 定型）")
    width_detail = []
    for kk in (5, 10):
        T = make_targets(alpha, fund_z, uni_map, dates, max_k=kk, denom=1, min_k=MIN_K)
        st = run_once(T, dates)
        y_k = yearly_table(st["net_ret"], (1.0 + st["net_ret"]).cumprod())
        rg_k = regime_table(st["net_ret"], lab, btc_close)
        oos = float((1 + st["net_ret"][st["net_ret"].index >= pd.Timestamp(OOS_START)]).prod() - 1)
        print(f"    K={kk:<3d} 净值 {st['nav_end']:.3f} / Sharpe {st['sharpe']:.2f} / 封存期 {oos:+.2%}")
        print("      年份 " + " | ".join(f"{int(r['year'])} {r['ret']:+.1%}" for _, r in y_k.iterrows()))
        print("      行情 " + " | ".join(f"{r['regime']} {r['cum_ret']:+.1%}" for _, r in rg_k.iterrows()))
        for _, r in y_k.iterrows():
            width_detail.append({"K": kk, "view": f"year {int(r['year'])}", "ret": r["ret"],
                                 "max_dd": r["max_dd"], "sharpe": r["sharpe"]})
        for _, r in rg_k.iterrows():
            width_detail.append({"K": kk, "view": f"regime {r['regime']}", "ret": r["cum_ret"],
                                 "max_dd": np.nan, "sharpe": r["sharpe"]})
        width_detail.append({"K": kk, "view": "oos", "ret": oos, "max_dd": np.nan, "sharpe": np.nan})

    # ---------- 6) 趋势均线参数稳定性 ----------
    print("\n" + "=" * 128)
    print("趋势均线参数稳定性（回答阶段4 遗留：MA100 净值 6.77 vs MA200 3.56，差 1.9 倍是参数运气还是结构？）")
    print("=" * 128)
    pos_m, intra_m, gap_m, fund_m, btc_close2 = s4.prep_matrices(positions_base, dates)
    ma_rows = []
    ma_navs = {}
    for win in MA_WINDOWS:
        for low in MA_LOWS:
            sig = s4.btc_trend_flags(btc_close2, win, 0)
            cfg = {"trend": win, "trend_high": 1.0, "trend_low": low}
            res = s4.run_overlay(pos_m, intra_m, gap_m, fund_m, dates, sig, cfg)
            m = s4.metrics(res, f"MA{win}-{low:g}", cfg)
            ma_rows.append({"ma_window": win, "low_exposure": low, "nav_end": m["nav_end"],
                            "ann_ret": m["ann_ret"], "sharpe": m["sharpe"], "max_dd": m["max_dd"],
                            "avg_exposure": m["avg_exposure"], "turnover_oneside": m["turnover_oneside"],
                            "total_cost": m["total_cost"], "oos_ret": m["oos_ret"]})
            ma_navs[f"MA{win}_{low:g}"] = res["nav"]
    ma_df = pd.DataFrame(ma_rows)

    print(f"\n  {'均线':>6s} vs {'跌破后仓位':>10s}{'净值':>9s}{'年化':>9s}{'Sharpe':>8s}"
          f"{'最大回撤':>10s}{'平均仓位':>9s}{'封存期':>9s}")
    print("  " + "-" * 82)
    for _, r in ma_df.iterrows():
        print(f"  {'MA'+str(int(r['ma_window'])):>6s} vs {r['low_exposure']:>10.1%}"
              f"{r['nav_end']:>9.3f}{r['ann_ret']:>9.2%}{r['sharpe']:>8.2f}"
              f"{r['max_dd']:>10.2%}{r['avg_exposure']:>9.1%}{r['oos_ret']:>9.2%}")

    print("\n  同一仓位档下，均线窗口之间的离散度：")
    print(f"    {'仓位档':>8s}{'净值min':>10s}{'净值max':>10s}{'倍数':>8s}{'Sharpe min':>12s}{'Sharpe max':>12s}{'跨度':>8s}")
    for low in MA_LOWS:
        sub = ma_df[ma_df["low_exposure"] == low]
        ratio = sub["nav_end"].max() / sub["nav_end"].min()
        print(f"    {low:>8.1%}{sub['nav_end'].min():>10.3f}{sub['nav_end'].max():>10.3f}"
              f"{ratio:>8.2f}x{sub['sharpe'].min():>12.2f}{sub['sharpe'].max():>12.2f}"
              f"{sub['sharpe'].max()-sub['sharpe'].min():>8.2f}")

    # ---------- 风控方案的分行情对照（趋势过滤是否只在特定行情有效）----------
    print("\n" + "=" * 128)
    print("风控方案分行情：趋势 MA200 半仓 是否只在牛/熊某一种行情里有效？")
    print("=" * 128)
    risk_rows = []
    risk_specs = [
        ("满仓（阶段3 定型）", {}, np.ones(len(dates), dtype=bool)),
        ("固定仓位 50%", {"fixed": 0.5}, np.ones(len(dates), dtype=bool)),
        ("趋势 MA200 半仓", {"trend": 200, "trend_high": 1.0, "trend_low": 0.5},
         s4.btc_trend_flags(btc_close2, 200, 0)),
        ("趋势 MA100 半仓", {"trend": 100, "trend_high": 1.0, "trend_low": 0.5},
         s4.btc_trend_flags(btc_close2, 100, 0)),
    ]
    for label, cfg, sig in risk_specs:
        res = s4.run_overlay(pos_m, intra_m, gap_m, fund_m, dates, sig, cfg)
        net = res["net_ret"]
        sub = regime_table(net, lab, btc_close)
        sub.insert(0, "scheme", label)
        risk_rows.append(sub)
        line = "  ".join(f"{r['regime']} {r['cum_ret']:>+9.1%}" for _, r in sub.iterrows())
        print(f"  {label:<20s} {line}")
    risk_df = pd.concat(risk_rows, ignore_index=True)
    print("\n  判读：若某个方案在某种行情里显著优于同仓位固定仓位，说明该手段只在那种行情有效；")
    print("        若三种行情的相对优势方向不一致，则该手段不是稳定结构，而是行情依赖。")

    # ---------- 稳健性汇总 ----------
    print("\n" + "=" * 128)
    print("稳健性汇总：每个维度的离散程度（基准 Sharpe %.2f / 净值 %.3f）" % (base["sharpe"], base["nav_end"]))
    print("=" * 128)
    df = pd.DataFrame(rows)
    print(f"  {'维度':<10s}{'档位数':>7s}{'净值min':>10s}{'净值max':>10s}{'倍数':>8s}"
          f"{'Sharpe min':>12s}{'Sharpe max':>12s}{'跨度':>8s}{'最差档':>16s}")
    print("  " + "-" * 94)
    summary_rows = []
    for dim, sub in df.groupby("dim", sort=False):
        lo = sub.loc[sub["sharpe"].idxmin()]
        ratio = sub["nav_end"].max() / max(sub["nav_end"].min(), 1e-9)
        print(f"  {dim:<10s}{len(sub):>7d}{sub['nav_end'].min():>10.3f}{sub['nav_end'].max():>10.3f}"
              f"{ratio:>8.2f}x{sub['sharpe'].min():>12.2f}{sub['sharpe'].max():>12.2f}"
              f"{sub['sharpe'].max()-sub['sharpe'].min():>8.2f}{str(lo['level']):>16s}")
        summary_rows.append({"dim": dim, "n_levels": len(sub),
                             "nav_min": sub["nav_end"].min(), "nav_max": sub["nav_end"].max(),
                             "nav_ratio": ratio, "sharpe_min": sub["sharpe"].min(),
                             "sharpe_max": sub["sharpe"].max(),
                             "sharpe_span": sub["sharpe"].max() - sub["sharpe"].min(),
                             "worst_level": lo["level"]})

    # ---------- 归档：按报告阶段分目录 ----------
    # 本脚本跨两个报告阶段，产出分别落到阶段2（敏感性）与阶段3（风控稳定性）。
    # 分年份（stage2_yearly.csv）与分行情（robust_4b_regime.csv）已由
    # run_stage3_trade_ledger.py / run_stage4_robustness.py 落盘，这里不再重复写。
    out2 = ARTIFACTS / "stage2_portfolio" / "sensitivity"
    out3 = ARTIFACTS / "stage3_risk"
    out2.mkdir(parents=True, exist_ok=True)
    (out3 / "ma").mkdir(parents=True, exist_ok=True)
    df.to_csv(out2 / "grid.csv", index=False)
    pd.DataFrame(pool_rows).to_csv(out2 / "pool.csv", index=False)
    pd.DataFrame(start_rows).to_csv(out2 / "start.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(out2 / "summary.csv", index=False)
    pd.DataFrame(fine_rows).to_csv(out2 / "buffer_detail.csv", index=False)
    width_df.to_csv(out2 / "width.csv", index=False)
    pd.DataFrame(width_detail).to_csv(out2 / "width_detail.csv", index=False)
    ma_df.to_csv(out3 / "ma" / "stability.csv", index=False)
    risk_df.to_csv(out3 / "regime_risk.csv", index=False)
    pd.DataFrame(ma_navs).to_csv(out3 / "ma" / "nav.csv")

    print()
    for f in [out2 / "grid.csv", out2 / "pool.csv", out2 / "start.csv", out2 / "summary.csv",
              out2 / "buffer_detail.csv", out2 / "width.csv", out2 / "width_detail.csv",
              out3 / "ma" / "stability.csv", out3 / "regime_risk.csv", out3 / "ma" / "nav.csv"]:
        print(f"[归档] {f}")


if __name__ == "__main__":
    main()
