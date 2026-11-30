"""阶段4 稳健性与失效诊断（按四块清单执行）。

清单口径：
4-A 参数扰动：λ / buffer / 调仓频率 / TopK / tail 权重 / 成本，单维各扫一遍
4-B 分市场状态：BTC vs MA200 / BTC 月收益 / 市场波动高低 / funding 高低 / 牛熊震荡
4-C 封存期失效拆解：全市场 vs 选币 vs 低波失效 vs funding vs 单币 vs 调仓
4-D 因子再检验：2025 起 IC 是否还成立（4 因子 + 五分组 + 多空 + 滚动 IC）

路径说明：本脚本输出到 artifacts/stage4_robustness/{4a,4b,4c,4d}/；
风控相关的审计与净值属于「风控方案审计」（报告阶段3），落在 artifacts/stage3_risk/。

判定用的核心逻辑：
- λ / buffer / freq / TopK / tail 这类参数，看「邻域是否连续」：定型档两侧邻域若
  断崖式下跌，说明定型档是参数尖峰，不是稳健区间。
- 4-C 的每一项都是「把封存期亏损拆给谁」的归因表，不是新策略。

运行：.venv/bin/python scripts/run_stage.py stage4_robustness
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
from crypto_mf.experiments.stage2_portfolio import sensitivity as s5
from crypto_mf import config as cfg

OUT = ARTIFACTS / "stage4_robustness"

# ---------- 定型配置（全部来自 config/strategy.yaml，经阶段5 脚本转出） ----------
LAM, FREQ, BUFFER = s5.LAM, s5.FREQ, s5.BUFFER
MAX_K, DENOM, MIN_K, TAIL_W = s5.MAX_K, s5.DENOM, s5.MIN_K, s5.TAIL_W
OOS_START = cfg.OOS_START

GRID_LAM = [0.0, 0.5, 1.0, 1.5, 2.0]
GRID_BUFFER = [1.0, 1.5, 2.0, 2.5]
GRID_FREQ = [1, 3, 5, 7]
GRID_TOPK = ["5", "10", "15", "20", "min(10,M/3)"]
GRID_TAIL = [0.0, 0.25, 0.5, 1.0]
GRID_COST = [0.5, 1.0, 2.0]

FACTORS_4D = ["parkinson_30d", "vol_30d", "tail_count_30d", "amihud_60d"]


# ---------------------------------------------------------------- 基础工具
def seg_stats(net: pd.Series, mask=None) -> dict:
    """给一段日收益算累计 / 年化 / Sharpe / 波动 / 最大回撤。"""
    s = net if mask is None else net[mask]
    s = s.dropna()
    if s.empty:
        return {}
    nav = (1.0 + s).cumprod()
    n = len(s)
    cum = float(nav.iloc[-1] - 1.0)
    sd = s.std()
    dd = (nav / nav.cummax() - 1.0).min()
    return {
        "days": n,
        "cum_ret": cum,
        "ann_ret": float((1.0 + cum) ** (365.0 / n) - 1.0) if n > 0 else np.nan,
        "sharpe": float(s.mean() / sd * np.sqrt(365)) if sd > 0 else np.nan,
        "vol": float(sd * np.sqrt(365)) if sd > 0 else np.nan,
        "max_dd": float(dd),
    }


def run_once(targets, dates, cost_mult=1.0):
    positions = port.build_positions(targets)
    res = bt.run_backtest(positions, dates)
    return s5.stats(res, cost_mult), res


def make_ew_targets(uni_map, dates) -> pd.DataFrame:
    """每月池内全币等权（每日重置权重），用作「市场平均」的毛收益基准。"""
    all_symbols = sorted({s for pool in uni_map.values() for s in pool})
    T = pd.DataFrame(0.0, index=pd.DatetimeIndex(list(dates)), columns=all_symbols)
    for t in dates:
        pool = sorted(uni_map.get(str(t.to_period("M")), ()))   # sorted：set 遍历顺序随 hash seed 变化，必须固定
        if pool:
            T.loc[t, pool] = 1.0 / len(pool)
    return T


def expanding_label(series: pd.Series, dates, name_hi="高", name_lo="低") -> pd.Series:
    """用「截至前一日的扩展窗口中位数」把日序列切成高 / 低两态（无前视）。"""
    s = series.reindex(pd.DatetimeIndex(list(dates)))
    thr = s.shift(1).expanding(min_periods=90).median()
    lab = pd.Series(np.where(s > thr, name_hi, name_lo), index=s.index)
    lab[s.isna() | thr.isna()] = np.nan
    return lab


def main():
    print("=" * 130)
    print("阶段4 稳健性与失效诊断 · 定型配置 λ=1 / 3D / buffer 2.0 / TopK=min(10,M/3) / tail 0.5")
    print("=" * 130)

    uni_map = dl.universe_by_month()
    dates = dl.trading_dates()
    alpha, close = s3._build_alpha_factors()
    fund_z = fl.xs_zscore_mad(fl.build_funding_cost())
    fund_raw = fl.build_funding_cost()
    btc_close = close["BTCUSDT"]
    print(f"[口径] 交易日 {dates[0].date()} ~ {dates[-1].date()}（{len(dates)} 天）")

    base_t = s5.make_targets(alpha, fund_z, uni_map, dates)
    base, base_res = run_once(base_t, dates)
    oos_mask = base_res["net_ret"].index >= pd.Timestamp(OOS_START)
    base_oos = seg_stats(base_res["net_ret"], oos_mask)
    print(f"[基准] 净值 {base['nav_end']:.4f} / Sharpe {base['sharpe']:.3f} / 回撤 {base['max_dd']:.2%} / "
          f"封存期 {base_oos['cum_ret']:+.2%}")

    # ============================================================ 4-A 参数扰动
    print("\n" + "=" * 130)
    print("4-A 参数扰动（单维，其余固定为定型配置）")
    print("=" * 130)

    rows_a = []

    def rec_a(dim, level, st, res, is_base=False, run_cfg=None, oos=None):
        if oos is None:
            oos = seg_stats(res["net_ret"], oos_mask)
        rows_a.append({
            "dim": dim, "level": level, "is_base": is_base,
            "nav_end": st["nav_end"], "ann_ret": st["ann_ret"], "sharpe": st["sharpe"],
            "max_dd": st["max_dd"], "turnover_oneside": st["turnover_oneside"],
            "total_cost": st["total_cost"], "total_funding": st["total_funding"],
            "oos_ret": oos["cum_ret"], "oos_sharpe": oos["sharpe"],
            "d_sharpe": st["sharpe"] - base["sharpe"], "d_nav": st["nav_end"] - base["nav_end"],
            "cfg": run_cfg or "",
        })

    rec_a("基准", "定型配置", base, base_res, True)

    def sweep(dim, levels, kw_fn, label_fn=None):
        print(f"\n  [{dim}]")
        print(f"    {'档位':<16s}{'净值':>9s}{'年化':>9s}{'Sharpe':>8s}{'ΔSharpe':>9s}"
              f"{'最大回撤':>10s}{'换手/日':>9s}{'封存期':>9s}")
        print("    " + "-" * 82)
        for lv in levels:
            kw = kw_fn(lv)
            is_base = (label_fn(lv) if label_fn else str(lv)) == "定型"
            if is_base:
                rec_a(dim, "定型", base, base_res, True)
                print(f"    {'定型':<16s}{base['nav_end']:>9.3f}{base['ann_ret']:>9.2%}"
                      f"{base['sharpe']:>8.3f}{0.0:>+9.3f}{base['max_dd']:>10.2%}"
                      f"{base['turnover_oneside']:>9.2%}{base_oos['cum_ret']:>9.2%}")
                continue
            T = s5.make_targets(alpha, fund_z, uni_map, dates, **kw)
            st, res = run_once(T, dates)
            lab = label_fn(lv) if label_fn else f"{lv:g}"
            rec_a(dim, lab, st, res, False, str(kw))
            print(f"    {lab:<16s}{st['nav_end']:>9.3f}{st['ann_ret']:>9.2%}"
                  f"{st['sharpe']:>8.3f}{st['sharpe']-base['sharpe']:>+9.3f}"
                  f"{st['max_dd']:>10.2%}{st['turnover_oneside']:>9.2%}"
                  f"{seg_stats(res['net_ret'], oos_mask)['cum_ret']:>9.2%}")

    sweep("λ", GRID_LAM, lambda v: {"lam": v},
          lambda v: "定型" if v == LAM else (f"{v:g}"))
    sweep("buffer", GRID_BUFFER, lambda v: {"buffer_mult": v},
          lambda v: "定型" if v == BUFFER else (f"{v:g}"))
    sweep("调仓频率", GRID_FREQ, lambda v: {"freq": v},
          lambda v: "定型" if v == FREQ else (f"{v}D"))
    sweep("tail权重", GRID_TAIL, lambda v: {"tail_w": v},
          lambda v: "定型" if v == TAIL_W else (f"{v:g}"))

    # TopK 两种口径：固定 K（denom=1）与 min(10, M/3)
    print("\n  [TopK]")
    print(f"    {'档位':<16s}{'净值':>9s}{'年化':>9s}{'Sharpe':>8s}{'ΔSharpe':>9s}"
          f"{'最大回撤':>10s}{'换手/日':>9s}{'封存期':>9s}")
    print("    " + "-" * 82)
    for lv in GRID_TOPK:
        if lv == "min(10,M/3)":
            st, res = base, base_res
            lab = "min(10,M/3)"
        else:
            k = int(lv)
            T = s5.make_targets(alpha, fund_z, uni_map, dates, max_k=k, denom=1,
                                min_k=min(MIN_K, k))
            st, res = run_once(T, dates)
            lab = f"K={k}"
        rec_a("TopK", lab, st, res, lv == "min(10,M/3)")
        print(f"    {lab:<16s}{st['nav_end']:>9.3f}{st['ann_ret']:>9.2%}"
              f"{st['sharpe']:>8.3f}{st['sharpe']-base['sharpe']:>+9.3f}"
              f"{st['max_dd']:>10.2%}{st['turnover_oneside']:>9.2%}"
              f"{seg_stats(res['net_ret'], oos_mask)['cum_ret']:>9.2%}")

    print("\n  [成本倍数]")
    print(f"    {'档位':<16s}{'净值':>9s}{'年化':>9s}{'Sharpe':>8s}{'ΔSharpe':>9s}{'累计成本':>10s}")
    print("    " + "-" * 66)
    for k in GRID_COST:
        st, res = run_once(base_t, dates, cost_mult=k)
        lab = f"×{k:g}"
        net_k = res["gross_ret"] - res["cost"] * k + res["funding_pnl"]
        rec_a("成本", lab, st, res, k == 1.0, oos=seg_stats(net_k, oos_mask))
        print(f"    {lab:<16s}{st['nav_end']:>9.3f}{st['ann_ret']:>9.2%}"
              f"{st['sharpe']:>8.3f}{st['sharpe']-base['sharpe']:>+9.3f}{st['total_cost']:>10.2%}")

    df_a = pd.DataFrame(rows_a)

    # 邻域连续性判定：定型档与左右邻档的 ΔSharpe 之差
    print("\n  邻域连续性（定型档 vs 两侧邻档的 Sharpe 差）")
    print(f"    {'维度':<10s}{'左邻':>16s}{'定型':>10s}{'右邻':>16s}{'左差':>9s}{'右差':>9s}{'判定':<10s}")
    print("    " + "-" * 84)
    neigh_rows = []
    for dim in ["λ", "buffer", "调仓频率", "tail权重"]:
        sub = df_a[(df_a["dim"] == dim)].copy()
        sub = sub[sub["level"] != "定型"]
        idx = sub.index.tolist()
        b = df_a[(df_a["dim"] == dim) & (df_a["is_base"])].iloc[0]
        # 按档位排序后取相邻
        subs = sub.reset_index(drop=True)
        pos = None
        vals = []
        for i, r in subs.iterrows():
            vals.append((r["level"], r["sharpe"]))
        # 定型档在网格中的位置：找与 base 最接近的两档
        order = [lv for lv in (GRID_LAM if dim == "λ" else
                               GRID_BUFFER if dim == "buffer" else
                               GRID_FREQ if dim == "调仓频率" else GRID_TAIL)]
        labs = ["定型" if ((dim == "λ" and v == LAM) or (dim == "buffer" and v == BUFFER)
                           or (dim == "调仓频率" and v == FREQ) or (dim == "tail权重" and v == TAIL_W))
                else (f"{v:g}" if dim != "调仓频率" else f"{v}D") for v in order]
        bpos = labs.index("定型")
        left = labs[bpos - 1] if bpos > 0 else "—"
        right = labs[bpos + 1] if bpos < len(labs) - 1 else "—"
        lsh = float(subs[subs["level"] == left]["sharpe"].iloc[0]) if left != "—" else np.nan
        rsh = float(subs[subs["level"] == right]["sharpe"].iloc[0]) if right != "—" else np.nan
        dl_ = float(b["sharpe"]) - lsh if np.isfinite(lsh) else np.nan
        dr_ = float(b["sharpe"]) - rsh if np.isfinite(rsh) else np.nan
        vals = [v for v in (dl_, dr_) if np.isfinite(v)]
        worst = min(vals) if vals else np.nan
        verdict = "尖峰" if (np.isfinite(worst) and worst > 0.15) else "连续"
        neigh_rows.append({"dim": dim, "left": left, "base": "定型", "right": right,
                           "d_left": dl_, "d_right": dr_, "worst_gap": worst, "verdict": verdict})
        print(f"    {dim:<10s}{left:>16s}{'定型':>10s}{right:>16s}"
              f"{dl_:>+9.3f}{dr_:>+9.3f}{verdict:<10s}")
    print("\n  判读：定型档若比两侧邻档高出 0.15 Sharpe 以上，说明它落在参数尖峰上；")
    print("        两侧都在同水平，说明定型档处在一个连续区间内。")

    df_neigh = pd.DataFrame(neigh_rows)

    # buffer 细分：gate = ceil(K×buffer) 是整数，曲线必然呈锯齿，必须按 0.25 步长展开
    print("\n  [buffer 细分] gate = ceil(K×buffer)，K=10 → 每一档对应一次离散换手跳变")
    print(f"    {'buffer':>8s}{'gate':>6s}{'净值':>9s}{'Sharpe':>8s}{'最大回撤':>10s}{'换手/日':>9s}{'封存期':>9s}")
    print("    " + "-" * 62)
    buf_rows = []
    for bm in np.arange(1.0, 3.01, 0.25):
        if abs(bm - BUFFER) < 1e-9:
            st, res = base, base_res
        else:
            T = s5.make_targets(alpha, fund_z, uni_map, dates, buffer_mult=float(bm))
            st, res = run_once(T, dates)
        gate = int(np.ceil(MAX_K * float(bm)))
        oos = seg_stats(res["net_ret"], oos_mask)
        buf_rows.append({"buffer_mult": round(float(bm), 2), "gate": gate,
                         "nav_end": st["nav_end"], "sharpe": st["sharpe"],
                         "max_dd": st["max_dd"], "turnover_oneside": st["turnover_oneside"],
                         "oos_ret": oos["cum_ret"], "d_sharpe": st["sharpe"] - base["sharpe"]})
        print(f"    {bm:>8.2f}{gate:>6d}{st['nav_end']:>9.3f}{st['sharpe']:>8.3f}"
              f"{st['max_dd']:>10.2%}{st['turnover_oneside']:>9.2%}{oos['cum_ret']:>9.2%}")
    df_buf = pd.DataFrame(buf_rows)
    span = float(df_buf["nav_end"].max() / df_buf["nav_end"].min())
    print(f"    → 净值区间 {df_buf['nav_end'].min():.3f}~{df_buf['nav_end'].max():.3f}（{span:.2f} 倍），"
          f"Sharpe 跨度 {df_buf['sharpe'].max()-df_buf['sharpe'].min():.3f}")
    print(f"    → 相邻档最大跌幅 "
          f"{float((df_buf['nav_end'].diff() / df_buf['nav_end'].shift(1)).min()):+.2%}："
          f"buffer 不是高原，是一串由 gate 整数位置决定的台阶")

    # ============================================================ 4-B 分市场状态
    print("\n" + "=" * 130)
    print("4-B 分市场状态（每日状态只用 t-1 及之前信息；策略 / 池等权 / BTC 同期对比）")
    print("=" * 130)

    ew_t = make_ew_targets(uni_map, dates)
    _, ew_res = run_once(ew_t, dates)
    ew_gross = ew_res["gross_ret"]          # 池等权：毛收益、零成本，口径为「市场平均」
    strat_net = base_res["net_ret"]
    strat_gross = base_res["gross_ret"]
    btc_ret = btc_close.reindex(dates).pct_change().fillna(0.0)

    idx = pd.DatetimeIndex(list(dates))

    # 状态 1：BTC vs MA200
    ma200 = btc_close.rolling(200).mean()
    lab_ma = pd.Series(np.where(btc_close.shift(1).reindex(idx) > ma200.shift(1).reindex(idx),
                                "MA200上方", "MA200下方"), index=idx)
    lab_ma[ma200.shift(1).reindex(idx).isna()] = np.nan

    # 状态 2：BTC 月收益正 / 负（用上一个自然月的收益）
    m_last = btc_close.resample("ME").last()
    m_ret = m_last.pct_change()
    prev_m = pd.Series(m_ret.values, index=m_ret.index.to_period("M"))
    lab_mret = pd.Series([np.nan] * len(idx), index=idx)
    for t in idx:
        p = t.to_period("M") - 1
        if p in prev_m.index and np.isfinite(prev_m.loc[p]):
            lab_mret.loc[t] = "月收益正" if prev_m.loc[p] > 0 else "月收益负"

    # 状态 3：市场波动高 / 低（池内 vol_30d 横截面中位数，对扩展中位数分档）
    vol_panel = fe.build_factor_library()[0]["vol_30d"]
    mkt_vol = []
    for t in idx:
        pool = sorted(uni_map.get(str(t.to_period("M")), ()))   # sorted：set 遍历顺序随 hash seed 变化，必须固定
        v = vol_panel.loc[t].reindex(pool).dropna() if t in vol_panel.index else pd.Series(dtype=float)
        mkt_vol.append(float(v.median()) if len(v) >= 5 else np.nan)
    mkt_vol = pd.Series(mkt_vol, index=idx)
    lab_vol = expanding_label(mkt_vol, dates, "波动高", "波动低")

    # 状态 4：funding 高 / 低（全池 funding_30d 横截面中位数）
    mkt_fund = []
    for t in idx:
        pool = sorted(uni_map.get(str(t.to_period("M")), ()))   # sorted：set 遍历顺序随 hash seed 变化，必须固定
        v = fund_raw.loc[t].reindex(pool).dropna() if t in fund_raw.index else pd.Series(dtype=float)
        mkt_fund.append(float(v.median()) if len(v) >= 5 else np.nan)
    mkt_fund = pd.Series(mkt_fund, index=idx)
    lab_fund = expanding_label(mkt_fund, dates, "funding高", "funding低")

    # 状态 5：牛 / 熊 / 震荡（BTC 60 日累计 ±20%）
    lab_trend = s5.regime_labels(btc_close, dates)

    rows_b = []

    def block(title, lab: pd.Series, order):
        print(f"\n  [{title}]")
        print(f"    {'状态':<12s}{'天数':>6s}{'占比':>7s}{'策略累计':>10s}{'策略年化':>10s}"
              f"{'Sharpe':>8s}{'池等权':>10s}{'BTC':>10s}{'超额(策略-池)':>13s}")
        print("    " + "-" * 100)
        for name in order:
            m = (lab == name).reindex(idx).fillna(False).astype(bool)
            if m.sum() < 10:
                continue
            sp = seg_stats(strat_net, m)
            sg = seg_stats(strat_gross, m)
            ew = seg_stats(ew_gross, m)
            bc = seg_stats(btc_ret, m)
            rows_b.append({"cut": title, "state": name, "days": sp["days"],
                           "share": float(m.mean()), "strat_cum": sp["cum_ret"],
                           "strat_gross_cum": sg["cum_ret"],
                           "strat_ann": sp["ann_ret"], "strat_sharpe": sp["sharpe"],
                           "strat_max_dd": sp["max_dd"],
                           "pool_ew_cum": ew["cum_ret"], "btc_cum": bc["cum_ret"],
                           "excess_vs_pool": sp["cum_ret"] - ew["cum_ret"],
                           "excess_gross_vs_pool": sg["cum_ret"] - ew["cum_ret"],
                           "excess_vs_btc": sp["cum_ret"] - bc["cum_ret"]})
            print(f"    {name:<12s}{sp['days']:>6d}{m.mean():>7.1%}{sp['cum_ret']:>10.2%}"
                  f"{sp['ann_ret']:>10.2%}{sp['sharpe']:>8.2f}{ew['cum_ret']:>10.2%}"
                  f"{bc['cum_ret']:>10.2%}{sp['cum_ret']-ew['cum_ret']:>+13.2%}")

    block("BTC vs MA200", lab_ma, ["MA200上方", "MA200下方"])
    block("BTC 月收益", lab_mret, ["月收益正", "月收益负"])
    block("市场波动", lab_vol, ["波动高", "波动低"])
    block("funding", lab_fund, ["funding高", "funding低"])
    block("牛熊震荡", lab_trend, ["牛市", "熊市", "震荡"])
    df_b = pd.DataFrame(rows_b)
    print("\n  判读：「超额(策略-池)」是策略与同一批币等权持有的差，剔除了市场涨跌；")
    print("        若该列在大多数状态下为负，说明策略连「同池平均」都跑不赢，不是选池问题。")
    print("        表内累计均为「段内」复利，各状态之间不连续、不可相加；年化由段内天数折算，短段会被放大。")

    # ============================================================ 4-C 封存期拆解
    print("\n" + "=" * 130)
    print("4-C 封存期失效拆解（2025-01-01 起）")
    print("=" * 130)

    pos = port.build_positions(base_t)
    pos_oos = pos.loc[pos.index >= pd.Timestamp(OOS_START)]

    kl = dl.load_klines()
    open_px = kl.pivot(index="date", columns="symbol", values="open").sort_index()
    close_px = kl.pivot(index="date", columns="symbol", values="close").sort_index()

    sp_oos = seg_stats(strat_net, oos_mask)
    print(f"\n  [0] 策略封存期：累计 {sp_oos['cum_ret']:+.2%} / 年化 {sp_oos['ann_ret']:+.2%} / "
          f"Sharpe {sp_oos['sharpe']:.2f} / 回撤 {sp_oos['max_dd']:.2%} / {sp_oos['days']} 天")

    rows_c = []

    def add_c(item, value, note=""):
        rows_c.append({"item": item, "value": value, "note": note})

    # (1) 全市场跌了吗：BTC / 池等权（毛）/ 持仓等权（毛、零成本）
    bc_oos = seg_stats(btc_ret, oos_mask)
    ew_oos = seg_stats(ew_gross, oos_mask)
    gross_oos = seg_stats(base_res["gross_ret"], oos_mask)
    print(f"\n  [1] 全市场对比（同期，{sp_oos['days']} 天）")
    print(f"    {'标的':<20s}{'累计':>10s}{'年化':>10s}{'Sharpe':>9s}{'最大回撤':>10s}")
    print("    " + "-" * 60)
    for nm, st in [("策略（净）", sp_oos), ("策略（毛，零成本）", gross_oos),
                   ("池等权（毛）", ew_oos), ("BTC 买入持有", bc_oos)]:
        print(f"    {nm:<20s}{st['cum_ret']:>10.2%}{st['ann_ret']:>10.2%}"
              f"{st['sharpe']:>9.2f}{st['max_dd']:>10.2%}")
        add_c(f"4C-1 {nm}", st["cum_ret"], f"年化 {st['ann_ret']:.2%}, Sharpe {st['sharpe']:.2f}")
    print(f"    → 毛收益 {gross_oos['cum_ret']:+.2%} vs 池等权 {ew_oos['cum_ret']:+.2%}："
          f"选币本身{'跑赢' if gross_oos['cum_ret'] > ew_oos['cum_ret'] else '跑输'}池等权 "
          f"{gross_oos['cum_ret'] - ew_oos['cum_ret']:+.2%}")

    # (2) 选币错了吗：持仓币 vs 未持仓币（close→close）
    cc_ret = close_px.pct_change(fill_method=None)
    held_rows = []
    for t in pos_oos.index[1:]:
        pool = sorted(uni_map.get(str(t.to_period("M")), ()))   # sorted：set 遍历顺序随 hash seed 变化，必须固定
        if not pool or t not in cc_ret.index:
            continue
        w = pos.loc[t].reindex(pool).fillna(0.0)
        held = [s for s in pool if w.get(s, 0) > 0]
        unheld = [s for s in pool if s not in held]
        r = cc_ret.loc[t].reindex(pool)
        hv = float(r.reindex(held).mean()) if held else np.nan
        uv = float(r.reindex(unheld).mean()) if unheld else np.nan
        held_rows.append({"date": t, "n_held": len(held), "n_unheld": len(unheld),
                          "held_ret": hv, "unheld_ret": uv, "diff": hv - uv})
    dh = pd.DataFrame(held_rows).set_index("date")
    held_cum = float((1 + dh["held_ret"].fillna(0)).prod() - 1)
    unheld_cum = float((1 + dh["unheld_ret"].fillna(0)).prod() - 1)
    print(f"\n  [2] 选币：持仓币 vs 池内未持仓币（日收益等权，close→close）")
    print(f"    持仓币累计 {held_cum:+.2%} / 未持仓币累计 {unheld_cum:+.2%} / 差 {held_cum-unheld_cum:+.2%}")
    print(f"    日均差 {dh['diff'].mean():+.4%}，t = {dh['diff'].mean()/dh['diff'].std()*np.sqrt(len(dh)):+.2f}")
    add_c("4C-2 持仓币累计", held_cum, "池内未持仓币 %+.2f%%" % (unheld_cum * 100))
    add_c("4C-2 日均差 t", float(dh['diff'].mean()/dh['diff'].std()*np.sqrt(len(dh))), "持仓-未持仓")

    # (3) 低波因子失效了吗：封存期 IC + 五分组
    flib, _ = fe.build_factor_library()
    ret_1d = close_px.pct_change(fill_method=None)
    tail = (ret_1d.abs() > 0.20).astype(float).rolling(30).sum()
    raw_f = {k: flib[k] for k in ["parkinson_30d", "vol_30d", "amihud_60d"]}
    raw_f["tail_count_30d"] = tail
    fwd = close_px.shift(-1) / close_px - 1.0

    ic_rows = []
    print(f"\n  [3] 低波因子在封存期是否还成立（fwd = close[t+1]/close[t]-1，方向已对齐：越大越好）")
    print(f"    {'因子':<18s}{'全样本IC':>10s}{'封存IC':>9s}{'封存ICIR':>10s}{'封存t':>8s}{'封存n':>7s}")
    print("    " + "-" * 66)
    ic_series = {}
    for name in FACTORS_4D:
        panel = -raw_f[name]          # 方向 -1 → 取负，越大越好
        ics = []
        for t in idx:
            pool = sorted(uni_map.get(str(t.to_period("M")), ()))   # sorted：set 遍历顺序随 hash seed 变化，必须固定
            if not pool or t not in panel.index or t not in fwd.index:
                continue
            a = panel.loc[t].reindex(pool).astype(float)
            b = fwd.loc[t].reindex(pool).astype(float)
            m = pd.concat([a, b], axis=1).dropna()
            if len(m) < 10:
                continue
            ic = m.iloc[:, 0].rank().corr(m.iloc[:, 1].rank())
            if np.isfinite(ic):
                ics.append((t, ic))
        s = pd.Series([v for _, v in ics], index=pd.DatetimeIndex([t for t, _ in ics]))
        ic_series[name] = s
        s_oos = s[s.index >= pd.Timestamp(OOS_START)]
        icir = s_oos.mean() / s_oos.std() if s_oos.std() > 0 else np.nan
        tv = icir * np.sqrt(len(s_oos))
        print(f"    {name:<18s}{s.mean():>+10.4f}{s_oos.mean():>+9.4f}{icir:>10.3f}{tv:>+8.2f}{len(s_oos):>7d}")
        ic_rows.append({"factor": name, "ic_all": s.mean(), "ic_oos": s_oos.mean(),
                        "icir_oos": icir, "t_oos": tv, "n_oos": len(s_oos),
                        "ic_2020_2022": s[s.index < "2023-01-01"].mean(),
                        "ic_2023_2024": s[(s.index >= "2023-01-01") & (s.index < OOS_START)].mean()})
        add_c(f"4C-3 {name} 封存IC", float(s_oos.mean()), f"ICIR {icir:.3f}, t {tv:+.2f}")
    df_ic = pd.DataFrame(ic_rows)

    q_rows = []
    print(f"\n    封存期五分组（方向对齐后按信号升序，Q5=最强；单位 bp/日）")
    print(f"    {'因子':<18s}{'Q1':>8s}{'Q2':>8s}{'Q3':>8s}{'Q4':>8s}{'Q5':>8s}{'Q5-Q1':>9s}{'t':>7s}")
    print("    " + "-" * 74)
    for name in FACTORS_4D:
        panel = -raw_f[name]
        buckets = {i: [] for i in range(1, 6)}
        for t in idx:
            if t < pd.Timestamp(OOS_START):
                continue
            pool = sorted(uni_map.get(str(t.to_period("M")), ()))   # sorted：set 遍历顺序随 hash seed 变化，必须固定
            if not pool or t not in panel.index or t not in fwd.index:
                continue
            a = panel.loc[t].reindex(pool).astype(float)
            b = fwd.loc[t].reindex(pool).astype(float)
            m = pd.concat([a, b], axis=1).dropna()
            if len(m) < 10:
                continue
            m["q"] = pd.qcut(m.iloc[:, 0].rank(method="first"), 5, labels=False) + 1
            for q, g in m.groupby("q"):
                buckets[int(q)].append(g.iloc[:, 1].mean())
        means = {q: np.nanmean(v) * 1e4 for q, v in buckets.items()}
        spread = [buckets[5][i] - buckets[1][i] for i in range(min(len(buckets[5]), len(buckets[1])))]
        tv = float(np.mean(spread) / np.std(spread) * np.sqrt(len(spread))) if len(spread) > 2 else np.nan
        print(f"    {name:<18s}{means[1]:>8.2f}{means[2]:>8.2f}{means[3]:>8.2f}"
              f"{means[4]:>8.2f}{means[5]:>8.2f}{np.mean(spread)*1e4:>9.2f}{tv:>+7.2f}")
        q_rows.append({"factor": name, **{f"Q{q}": means[q] for q in range(1, 6)},
                       "Q5_Q1": float(np.mean(spread) * 1e4), "t": tv})
    df_q = pd.DataFrame(q_rows)

    # (4) funding 拖累：三项几何递进分解（算术和会与净值对不上，因为日波动大）
    f_oos = base_res["funding_pnl"][oos_mask]
    c_oos = base_res["cost"][oos_mask]
    g_oos = base_res["gross_ret"][oos_mask]
    nav1 = float((1.0 + g_oos).prod())
    nav2 = float((1.0 + g_oos - c_oos).prod())
    nav3 = float((1.0 + g_oos - c_oos + f_oos).prod())
    print(f"\n  [4] 封存期收益三项几何分解（逐层扣减，净值口径）")
    print(f"    毛收益 {nav1-1:+.2%} → 扣交易成本 {nav2-1:+.2%}（成本拖累 {nav2-nav1:+.2%} 净值）"
          f" → 扣 funding {nav3-1:+.2%}（funding 拖累 {nav3-nav2:+.2%} 净值）")
    print(f"    定性：成本与 funding 合计只吃掉 {abs(nav2-nav1)+abs(nav3-nav2):.2%} 净值，"
          f"亏损主体在毛收益（选币 + beta）")
    add_c("4C-4 毛收益(封存,几何)", nav1 - 1.0, "")
    add_c("4C-4 扣成本后(封存)", nav2 - 1.0, f"成本拖累 {nav2-nav1:+.2%}")
    add_c("4C-4 扣funding后(封存)", nav3 - 1.0, f"funding 拖累 {nav3-nav2:+.2%}")

    # (5) 单币贡献（full 口径：日内由当日持仓吃 + 隔夜跳空由前一交易日持仓吃）
    px_o = open_px.reindex(pos.index)
    px_c = close_px.reindex(pos.index)
    day_intra = (px_c / px_o - 1.0).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    day_gap = (px_o / px_c.shift(1) - 1.0).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    contrib = (pos_oos * day_intra.reindex(pos_oos.index)).sum(axis=0) \
        + (pos.shift(1).fillna(0.0).reindex(pos_oos.index) * day_gap.reindex(pos_oos.index)).sum(axis=0)
    fund_contrib = -(pos_oos * (dl.load_funding_daily()
                                .pivot(index="date", columns="symbol", values="funding_sum_1d")
                                .reindex(pos_oos.index).fillna(0.0)
                                .reindex(columns=pos_oos.columns).fillna(0.0))).sum(axis=0)
    sym_tab = pd.DataFrame({"gross": contrib, "funding": fund_contrib})
    sym_tab["total"] = sym_tab["gross"] + sym_tab["funding"]
    sym_tab["days_held"] = (pos_oos > 0).sum(axis=0)
    sym_tab = sym_tab[sym_tab["days_held"] > 0].sort_values("total")
    print(f"\n  [5] 单币贡献（封存期，毛收益按持仓权重累计；只列持仓过的币）")
    print(f"    共 {len(sym_tab)} 个币；贡献为负 {int((sym_tab['total'] < 0).sum())} 个，"
          f"正 {int((sym_tab['total'] > 0).sum())} 个")
    print(f"    {'最差 5 个':<16s}{'毛贡献':>10s}{'funding':>10s}{'合计':>10s}{'持有天数':>9s}")
    for sym, r in sym_tab.head(5).iterrows():
        print(f"    {sym:<16s}{r['gross']:>10.2%}{r['funding']:>10.2%}{r['total']:>10.2%}"
              f"{int(r['days_held']):>9d}")
    print(f"    {'最好 5 个':<16s}")
    for sym, r in sym_tab.tail(5)[::-1].iterrows():
        print(f"    {sym:<16s}{r['gross']:>10.2%}{r['funding']:>10.2%}{r['total']:>10.2%}"
              f"{int(r['days_held']):>9d}")
    top5_neg = float(sym_tab.head(5)["total"].sum())
    print(f"    最差 5 个币合计 {top5_neg:+.2%}；若不持有它们，封存期净值将从 "
          f"{sp_oos['cum_ret']:+.2%} 变为 {sp_oos['cum_ret'] - top5_neg:+.2%}（事后口径，仅作归因）")
    add_c("4C-5 最差5币合计贡献", top5_neg, "事后剔除口径，仅归因")

    # (6) 调仓：换入后 1/3/7/14 日收益
    print(f"\n  [6] 调仓质量：新换入的币，买入后 1/3/7/14 日收益 vs 同期池等权")
    print(f"    {'持有期':>7s}{'样本数':>8s}{'换入均值':>10s}{'池等权均值':>12s}{'差':>9s}{'胜率':>8s}")
    print("    " + "-" * 56)
    entry_rows = []
    pos_all = pos
    for h in (1, 3, 7, 14):
        pick, pool_avg = [], []
        for t in pos_oos.index:
            if t not in open_px.index:
                continue
            loc = pos_all.index.get_loc(t)
            if loc < 1:
                continue
            prev = pos_all.iloc[loc - 1]
            cur = pos_all.iloc[loc]
            new = [s for s in cur.index if cur[s] > 0 and prev.get(s, 0) == 0]
            if not new:
                continue
            j = min(loc + h, len(pos_all) - 1)
            t_end = pos_all.index[j]
            # 统一为 open→open 可投资口径：t 日开盘买入，持有 h 个交易日后开盘卖出
            r = open_px.loc[t].reindex(new).astype(float)
            e = open_px.loc[t_end].reindex(new).astype(float) if j > loc else \
                close_px.loc[t_end].reindex(new).astype(float)
            rr = (e / r - 1.0).replace([np.inf, -np.inf], np.nan).dropna()
            if len(rr) == 0:
                continue
            pick.append(float(rr.mean()))
            pool = sorted(uni_map.get(str(t.to_period("M")), ()))   # sorted：set 遍历顺序随 hash seed 变化，必须固定
            pr = (open_px.loc[t_end].reindex(pool).astype(float)
                  / open_px.loc[t].reindex(pool).astype(float) - 1.0)
            pr = pr.replace([np.inf, -np.inf], np.nan).dropna()
            if len(pr) > 0:
                pool_avg.append(float(pr.mean()))
        if not pick:
            continue
        pick = np.array(pick)
        pool_avg = np.array(pool_avg[:len(pick)])
        win = float((pick > pool_avg).mean()) if len(pool_avg) == len(pick) else np.nan
        print(f"    {h:>7d}{len(pick):>8d}{pick.mean():>10.2%}{pool_avg.mean():>12.2%}"
              f"{pick.mean()-pool_avg.mean():>+9.2%}{win:>8.1%}")
        entry_rows.append({"horizon": h, "n": len(pick), "entry_mean": float(pick.mean()),
                           "pool_mean": float(pool_avg.mean()),
                           "diff": float(pick.mean() - pool_avg.mean()), "win_rate": win})
    df_entry = pd.DataFrame(entry_rows)
    print("    → 若各持有期均值都接近池等权，说明换入动作本身没有额外信息，选币 edge 在买入前已耗尽。")

    df_c = pd.DataFrame(rows_c)

    # ============================================================ 4-D 因子再检验
    print("\n" + "=" * 130)
    print("4-D 因子再检验：2025 起 IC 是否还成立")
    print("=" * 130)

    segs = [("全样本", cfg.START, None), ("2020-2022", cfg.START, "2022-12-31"),
            ("2023-2024", "2023-01-01", "2024-12-31"), ("2025-2026", OOS_START, None)]
    print(f"  {'因子':<18s}" + "".join(f"{nm:>14s}" for nm, _, _ in segs))
    print("  " + "-" * 78)
    rows_d = []
    for name in FACTORS_4D:
        s = ic_series[name]
        line = f"  {name:<18s}"
        rec = {"factor": name}
        for nm, a, b in segs:
            sub = s[s.index >= pd.Timestamp(a)]
            if b:
                sub = sub[sub.index <= pd.Timestamp(b)]
            v = float(sub.mean()) if len(sub) else np.nan
            rec[f"ic_{nm}"] = v
            rec[f"n_{nm}"] = int(len(sub))
            line += f"{v:>+14.4f}"
        print(line)
        rows_d.append(rec)
    df_d = pd.DataFrame(rows_d)

    print("\n  IC 六十日滚动均值（封存期起点的变化）")
    print(f"    {'因子':<18s}{'2024Q4均值':>12s}{'2025 均值':>11s}{'2026 均值':>11s}{'最近60日':>11s}")
    print("  " + "-" * 64)
    roll = pd.DataFrame({k: v.rolling(60).mean() for k, v in ic_series.items()})
    for name in FACTORS_4D:
        r = roll[name]
        print(f"    {name:<18s}{r[(r.index >= '2024-10-01') & (r.index < pd.Timestamp(cfg.OOS_START))].mean():>+12.4f}"
              f"{r[r.index.year == 2025].mean():>+11.4f}{r[r.index.year == 2026].mean():>+11.4f}"
              f"{r.iloc[-1]:>+11.4f}")

    # ============================================================ 汇总与归档
    print("\n" + "=" * 130)
    print("阶段4 判定要点")
    print("=" * 130)
    print(f"  4-A 邻域连续性：{int((df_neigh['verdict'] == '连续').sum())}/{len(df_neigh)} 个维度定型档处于连续区间")
    print(f"  4-B 策略 vs 池等权：{int((df_b['excess_vs_pool'] > 0).sum())}/{len(df_b)} 个状态里跑赢同池等权")
    print(f"  4-C 封存期：策略 {sp_oos['cum_ret']:+.2%} / 毛 {gross_oos['cum_ret']:+.2%} / "
          f"池等权 {ew_oos['cum_ret']:+.2%} / BTC {bc_oos['cum_ret']:+.2%}")
    parts = [str(r["factor"]) + " " + format(r["ic_2025-2026"], "+.4f")
             for _, r in df_d.iterrows()]
    print("  4-D 封存 IC：" + ", ".join(parts))

    for sub in ("4a", "4b", "4c", "4d"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    df_a.to_csv(OUT / "4a" / "perturbation.csv", index=False)
    df_neigh.to_csv(OUT / "4a" / "neighborhood.csv", index=False)
    df_buf.to_csv(OUT / "4a" / "buffer_fine.csv", index=False)
    df_b.to_csv(OUT / "4b" / "regime.csv", index=False)
    df_c.to_csv(OUT / "4c" / "decomp.csv", index=False)
    df_ic.to_csv(OUT / "4c" / "factor_ic.csv", index=False)
    df_q.to_csv(OUT / "4c" / "quantile.csv", index=False)
    dh.to_csv(OUT / "4c" / "held_vs_unheld.csv")
    sym_tab.to_csv(OUT / "4c" / "symbol_contrib.csv")
    df_entry.to_csv(OUT / "4c" / "entry_returns.csv", index=False)
    df_d.to_csv(OUT / "4d" / "factor_ic.csv", index=False)
    roll.to_csv(OUT / "4d" / "rolling_ic.csv")
    print()
    for f in sorted(OUT.rglob("*.csv")):
        print(f"[归档] {f}")


if __name__ == "__main__":
    main()
