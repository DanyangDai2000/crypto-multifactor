"""阶段4 风控验证 · 在阶段3 定型配置之上叠加总仓位控制。

阶段3 定型配置（固定不动）：
- alpha = z_parkinson_30d + z_vol_30d + 0.5·z_tail_count_30d（方向已对齐，越大越好）
- funding 惩罚 λ=1；3 日调仓 + buffer 2.0
- TopK = min(10, floor(M_t/3))，K_t < 5 空仓；等权；无权重上限
- 结果：净值 2.49 / Sharpe 0.57 / 最大回撤 -82.98% / 换手 0.72%/日 / 成本 2.90%

本阶段只加一层「总仓位系数」s[t] ∈ [0,1]：
- 实际持仓 = 目标权重 × s[t]，剩余 (1-s[t]) 为现金（零收益、零 funding、不计成本）
- s[t] 在 t-1 日收盘确定，t 日开盘生效（与选币信号同一时点，无前视）
- 仓位调整本身计入换手与成本（进出现金同样要交易）

★ 关键对照：固定仓位（永远 70% / 50% / 30%）
  任何风控手段都降低平均仓位，而降低仓位本身就能降回撤。
  必须与「同平均仓位的固定仓位」对比，才能区分「择时能力」与「单纯降杠杆」。

测试的手段：
1) 波动率目标：s = clip(σ_target / 策略近 30 日已实现年化波动, 下限, 1)，不加杠杆
2) 趋势过滤：BTC 收盘 vs 200D/100D 均线，跌破则减仓（可配确认天数）
   均线预热期（数据不足）视为「趋势向上」，不强制减仓
3) 回撤停机：策略自身回撤触发阈值后减仓，恢复到复位线后加回
4) 组合叠加：多手段取 min（最保守）

关于「权重上限 / BTC·ETH cap」：阶段3 第四步已实测，无集中问题，加 cap 只降收益，不重复。
关于「极端波动过滤」：与低波 alpha 同向，本脚本只做触发率诊断，不单独回测。

运行：.venv/bin/python scripts/run_stage.py stage3_risk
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

# 定型配置来自 config/strategy.yaml
LAMBDA = cfg.FUNDING_LAMBDA
FREQ = cfg.FREQ
BUFFER = cfg.BUFFER
OOS_START = cfg.OOS_START

VOL_TARGETS = [0.30, 0.40, 0.50, 0.60]
VOL_FLOOR = 0.20          # 波动率目标下的最低仓位，避免完全空仓
FIXED_LEVELS = [0.70, 0.50, 0.30]

TREND_SPECS = [
    # (label, 均线窗口, 均线上方仓位, 跌破后仓位, 翻转确认天数)
    ("趋势 MA200 半仓", 200, 1.0, 0.5, 0),
    ("趋势 MA200 空仓", 200, 1.0, 0.0, 0),
    ("趋势 MA100 半仓", 100, 1.0, 0.5, 0),
    ("趋势 MA200 半仓+5日确认", 200, 1.0, 0.5, 5),
]
DD_SPECS = [
    ("回撤停机 -20%→50%", -0.20, 0.50, -0.10),
    ("回撤停机 -30%→30%", -0.30, 0.30, -0.15),
]


def prep_matrices(positions: pd.DataFrame, dates: pd.DatetimeIndex):
    """把持仓、日内收益、隔夜跳空、funding 对齐成 numpy 矩阵（列顺序一致）。

    与 portfolio.backtest 同口径（full）：
    - intra[t] = close[t]/open[t] - 1，由调仓后的持仓吃；
    - gap[t]   = open[t]/close[t-1] - 1，由调仓前的持仓吃；
    - 两者相加 + funding 才是真实 P&L。
    """
    kl = dl.load_klines()
    open_px = kl.pivot(index="date", columns="symbol", values="open").sort_index()
    close_px = kl.pivot(index="date", columns="symbol", values="close").sort_index()
    fund = dl.load_funding_daily()
    fund_sum = fund.pivot(index="date", columns="symbol", values="funding_sum_1d").sort_index()

    cols = list(positions.columns)
    idx = pd.DatetimeIndex(list(dates))

    pos = positions.reindex(index=idx)[cols]
    op = open_px.reindex(index=idx, columns=cols)
    cl = close_px.reindex(index=idx, columns=cols)
    fs = fund_sum.reindex(index=idx, columns=cols).fillna(0.0)

    intra = (cl / op - 1.0).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    gap = (op / cl.shift(1) - 1.0).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    btc_close = close_px["BTCUSDT"].reindex(idx)
    return (pos.values.astype(float), intra.values.astype(float),
            gap.values.astype(float), fs.values.astype(float), btc_close)


def btc_trend_flags(btc_close: pd.Series, window: int, confirm: int) -> np.ndarray:
    """长度 n 的布尔数组：t 日是否「可按满仓持有」（用 t-1 收盘判断）。

    均线预热期（ma 为 NaN）视为趋势向上，不强制减仓。
    """
    ma = btc_close.rolling(window).mean()
    raw = (btc_close > ma) | ma.isna()
    sig = raw.shift(1).fillna(True)
    if confirm > 0:
        state, cnt, out = True, 0, []
        for v in sig.values:
            v = bool(v)
            if v == state:
                cnt = 0
            else:
                cnt += 1
                if cnt >= confirm:
                    state = v
                    cnt = 0
            out.append(state)
        return np.array(out, dtype=bool)
    return sig.values.astype(bool)


def run_overlay(pos_m, intra_m, gap_m, fund_m, dates, btc_sig, cfg, cost_rate=bt.COST_RATE):
    """逐日推进：先定 s[t]（只用 t-1 及之前信息），再成交、计成本与 funding。

    收益按 full 口径：gap[t] 由换仓前的 prev_w 吃，intra[t] 由换仓后的 w 吃。
    """
    n, m = pos_m.shape
    nav = 1.0
    nav_s = np.empty(n)
    gross_s = np.zeros(n)
    cost_s = np.zeros(n)
    fund_s = np.zeros(n)
    turn_s = np.zeros(n)
    expo_s = np.ones(n)
    cut_s = np.zeros(n, dtype=bool)

    prev_w = np.zeros(m)
    peak = 1.0
    net_prev = 1.0
    ret_buf: list[float] = []
    dd_active = False

    for t in range(n):
        s = 1.0

        if cfg.get("fixed") is not None:
            s = cfg["fixed"]
        else:
            # 1) 波动率目标：用策略自身近 30 日已实现年化波动
            if cfg.get("vol_target"):
                if len(ret_buf) >= 30:
                    sd = float(np.std(ret_buf[-30:], ddof=1)) * np.sqrt(365)
                    s_vol = cfg["vol_target"] / sd if sd > 1e-12 else 1.0
                    s_vol = float(np.clip(s_vol, cfg.get("vol_floor", 0.0), 1.0))
                else:
                    s_vol = 1.0
                s = min(s, s_vol)

            # 2) 趋势过滤（外生信号，已前移一天）
            if cfg.get("trend") is not None:
                s = min(s, cfg["trend_high"] if btc_sig[t] else cfg["trend_low"])

            # 3) 回撤停机（用 t-1 收盘时的净值回撤）
            if cfg.get("dd_trigger") is not None:
                dd = nav / peak - 1.0
                if dd <= cfg["dd_trigger"]:
                    dd_active = True
                elif dd >= cfg["dd_reset"]:
                    dd_active = False
                s = min(s, cfg["dd_cut"] if dd_active else 1.0)
                cut_s[t] = dd_active

        expo_s[t] = s

        w = pos_m[t] * s
        turn = float(np.abs(w - prev_w).sum())
        c = turn * cost_rate
        g = float((prev_w * gap_m[t]).sum() + (w * intra_m[t]).sum())
        f = float(-(w * fund_m[t]).sum())

        net = g - c + f
        nav_new = nav * (1.0 + net)

        nav_s[t] = nav_new
        gross_s[t] = g
        cost_s[t] = c
        fund_s[t] = f
        turn_s[t] = turn

        prev_w = w
        net_prev = nav
        nav = nav_new
        if nav > peak:
            peak = nav
        ret_buf.append(net)

    idx = pd.DatetimeIndex(list(dates))
    prev_arr = np.concatenate([[1.0], nav_s[:-1]])
    return {
        "nav": pd.Series(nav_s, index=idx),
        "net_ret": pd.Series(nav_s / prev_arr - 1.0, index=idx),
        "gross_ret": pd.Series(gross_s, index=idx),
        "cost": pd.Series(cost_s, index=idx),
        "funding_pnl": pd.Series(fund_s, index=idx),
        "turnover": pd.Series(turn_s, index=idx),
        "exposure": pd.Series(expo_s, index=idx),
        "cut_flag": pd.Series(cut_s, index=idx),
    }


def max_consecutive(flags: pd.Series) -> int:
    best = cur = 0
    for v in flags.values:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def metrics(res: dict, label: str, cfg: dict) -> dict:
    nav = res["nav"]
    net = res["net_ret"]
    n = len(nav)
    years = n / 365.0
    dd = nav / nav.cummax() - 1.0
    sd = net.std()
    expo = res["exposure"]

    oos_mask = nav.index >= pd.Timestamp(OOS_START)
    oos = nav[oos_mask]
    base = float(nav[~oos_mask].iloc[-1])
    oos_net = net[oos_mask]

    cut = res["cut_flag"].astype(bool)
    n_cut = int(((~cut.shift(1).fillna(False)) & cut).sum())

    return {
        "label": label,
        "nav_end": float(nav.iloc[-1]),
        "total_ret": float(nav.iloc[-1] - 1.0),
        "ann_ret": float(nav.iloc[-1] ** (1 / years) - 1.0) if years > 0 else np.nan,
        "ann_vol": float(sd * np.sqrt(365)) if sd > 0 else np.nan,
        "sharpe": float(net.mean() / sd * np.sqrt(365)) if sd > 0 else np.nan,
        "max_dd": float(dd.min()),
        "turnover_oneside": float(res["turnover"].mean() / 2.0),
        "total_cost": float(res["cost"].sum()),
        "total_funding": float(res["funding_pnl"].sum()),
        "avg_exposure": float(expo.mean()),
        "days_below_full": float((expo < 0.999).mean()),
        "max_consec_cut": max_consecutive(cut) if cfg.get("dd_trigger") is not None else 0,
        "n_cut_events": n_cut,
        "oos_ret": float(oos.iloc[-1] / base - 1.0),
        "oos_dd": float((oos / oos.cummax() - 1.0).min()),
        "oos_sharpe": float(oos_net.mean() / oos_net.std() * np.sqrt(365)) if oos_net.std() > 0 else np.nan,
    }


def yearly(res: dict) -> pd.DataFrame:
    nav, net = res["nav"], res["net_ret"]
    rows = []
    for y, idx in nav.groupby(nav.index.year).groups.items():
        seg = nav.loc[idx]
        prev = float(nav.shift(1).loc[idx[0]]) if idx[0] != nav.index[0] else 1.0
        dd = (seg / seg.cummax() - 1.0).min()
        sd = net.loc[idx].std()
        rows.append({
            "year": int(y),
            "ret": float(seg.iloc[-1] / prev - 1.0),
            "max_dd": float(dd),
            "sharpe": float(net.loc[idx].mean() / sd * np.sqrt(365)) if sd and sd > 0 else np.nan,
            "avg_exposure": float(res["exposure"].loc[idx].mean()),
        })
    return pd.DataFrame(rows)


def diagnose_extreme_vol_holdings(targets: pd.DataFrame, dates, uni_map) -> pd.DataFrame:
    """诊断：定型组合持仓中落在池内 vol_30d 最高 10% 的权重占比（极端波动过滤的触发率）。"""
    from crypto_mf.factors import engine as fe
    base, _ = fe.build_factor_library()
    vol = base["vol_30d"]

    rows = []
    for t in dates:
        w = targets.loc[t]
        w = w[w > 0]
        if w.empty or t not in vol.index:
            continue
        pool = sorted(uni_map.get(str(t.to_period("M")), ()))
        if not pool:
            continue
        v = vol.loc[t].reindex(pool).dropna()
        if len(v) < 20:
            continue
        thr = v.quantile(0.90)
        hot = list(v[v >= thr].index)
        rows.append({"date": t, "weight_in_top10pct_vol": float(w.reindex(hot).fillna(0.0).sum())})
    return pd.DataFrame(rows)


def main():
    print("=" * 124)
    print("阶段4 风控验证 · 阶段3 定型配置（λ=1 / 3D / buffer 2.0）之上叠加总仓位控制")
    print("=" * 124)

    uni_map = dl.universe_by_month()
    dates = dl.trading_dates()
    print(f"[口径] 交易日 {dates[0].date()} ~ {dates[-1].date()}（{len(dates)} 天）")

    alpha, _ = s3._build_alpha_factors()
    fund_z = fl.xs_zscore_mad(fl.build_funding_cost())
    targets = rb.generate_targets(alpha, fund_z, uni_map, dates, LAMBDA, FREQ, BUFFER)
    positions = port.build_positions(targets)

    pos_m, intra_m, gap_m, fund_m, btc_close = prep_matrices(positions, dates)

    # ---------- 校验：s=1 应与阶段3 定型配置完全一致 ----------
    ref = bt.run_backtest(positions, dates)
    ref_s = bt.summarize(ref)
    chk = metrics(run_overlay(pos_m, intra_m, gap_m, fund_m, dates, np.ones(len(dates), dtype=bool), {}),
                  "校验", {})
    print(f"[校验] 阶段3 原回测  净值 {ref['nav'].iloc[-1]:.4f} / 回撤 {ref_s['max_dd']:.2%} / "
          f"成本 {ref_s['total_cost']:.2%} / funding {ref_s['total_funding_pnl']:.2%}")
    print(f"[校验] 本脚本 s=1    净值 {chk['nav_end']:.4f} / 回撤 {chk['max_dd']:.2%} / "
          f"成本 {chk['total_cost']:.2%} / funding {chk['total_funding']:.2%}")
    ok = abs(chk["nav_end"] - float(ref["nav"].iloc[-1])) < 1e-6
    print(f"[校验] 一致性 {'通过' if ok else '不一致，需排查'}")

    specs: dict[str, tuple[dict, np.ndarray]] = {}
    rows = []
    navs = {}

    def add(label, cfg, btc_sig=None):
        if btc_sig is None:
            btc_sig = np.ones(len(dates), dtype=bool)
        res = run_overlay(pos_m, intra_m, gap_m, fund_m, dates, btc_sig, cfg)
        specs[label] = (cfg, btc_sig)
        rows.append(metrics(res, label, cfg))
        navs[label] = res["nav"]

    # 基准 + 固定仓位对照
    add("无风控（满仓）", {})
    for lv in FIXED_LEVELS:
        add(f"固定仓位 {lv:.0%}", {"fixed": lv})

    # 手段一：波动率目标
    for vt in VOL_TARGETS:
        add(f"波动率目标 {vt:.0%}", {"vol_target": vt, "vol_floor": VOL_FLOOR})

    # 手段二：趋势过滤
    for label, win, high, low, confirm in TREND_SPECS:
        sig = btc_trend_flags(btc_close, win, confirm)
        add(label, {"trend": win, "trend_high": high, "trend_low": low}, btc_sig=sig)

    # 手段三：回撤停机
    for label, trig, cut, reset in DD_SPECS:
        add(label, {"dd_trigger": trig, "dd_cut": cut, "dd_reset": reset})

    # 手段四：组合叠加（趋势统一取 MA200 半仓：MA100 与 MA200 差 3 倍，属参数运气，不取单点最优）
    trend_sig = btc_trend_flags(btc_close, 200, 0)
    combos = [
        ("叠加 波动40%+趋势MA200半仓",
         {"vol_target": 0.40, "vol_floor": VOL_FLOOR, "trend": 200, "trend_high": 1.0, "trend_low": 0.5}),
        ("叠加 波动50%+趋势MA200半仓",
         {"vol_target": 0.50, "vol_floor": VOL_FLOOR, "trend": 200, "trend_high": 1.0, "trend_low": 0.5}),
        ("叠加 波动50%+趋势MA200半仓+回撤停机-30%",
         {"vol_target": 0.50, "vol_floor": VOL_FLOOR, "trend": 200, "trend_high": 1.0,
          "trend_low": 0.5, "dd_trigger": -0.30, "dd_cut": 0.30, "dd_reset": -0.15}),
    ]
    for label, cfg in combos:
        add(label, cfg, btc_sig=trend_sig)

    df = pd.DataFrame(rows)

    # ---------- 主表 ----------
    print()
    print("=" * 124)
    print("风控效果对照（全部扣成本 + funding；未投入部分为现金，零收益零 funding）")
    print("=" * 124)
    hdr = (f"  {'方案':<36s}{'净值':>8s}{'总收益':>10s}{'年化':>8s}{'年化波动':>9s}{'Sharpe':>8s}"
           f"{'最大回撤':>10s}{'换手/日':>8s}{'成本':>8s}{'平均仓位':>9s}{'最长减仓':>9s}")
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for r in rows:
        print(f"  {r['label']:<36s}"
              f"{r['nav_end']:>8.3f}"
              f"{r['total_ret']:>10.2%}"
              f"{r['ann_ret']:>8.2%}"
              f"{r['ann_vol']:>9.2%}"
              f"{r['sharpe']:>8.2f}"
              f"{r['max_dd']:>10.2%}"
              f"{r['turnover_oneside']:>8.2%}"
              f"{r['total_cost']:>8.2%}"
              f"{r['avg_exposure']:>9.1%}"
              f"{r['max_consec_cut']:>9d}")

    # ---------- 关键对照：择时 vs 单纯降杠杆 ----------
    print()
    print("=" * 124)
    print("关键对照：择时手段是否优于「同水平固定仓位」")
    print("  判据说明：总仓位系数 s 若为常数，每期收益与波动同比例缩放，Sharpe 数学上不变。")
    print("            因此 Sharpe 有提升 = 存在择时增量；Sharpe 不变 = 只是降杠杆，不是风控能力。")
    print("=" * 124)
    pairs = [
        ("趋势 MA200 半仓", "固定仓位 70%"),
        ("趋势 MA200 空仓", "固定仓位 50%"),
        ("趋势 MA100 半仓", "固定仓位 70%"),
        ("波动率目标 50%", "固定仓位 70%"),
        ("回撤停机 -20%→50%", "固定仓位 50%"),
        ("回撤停机 -30%→30%", "固定仓位 30%"),
        ("叠加 波动50%+趋势MA200半仓", "固定仓位 70%"),
        ("叠加 波动50%+趋势MA200半仓+回撤停机-30%", "固定仓位 30%"),
    ]
    dmap = {r["label"]: r for r in rows}
    base_sharpe = dmap["无风控（满仓）"]["sharpe"]
    print(f"  {'择时方案':<32s}{'Sharpe':>8s}{'ΔSharpe':>9s}{'回撤':>10s}{'仓位':>8s}   |  "
          f"{'固定仓位对照':<14s}{'Sharpe':>8s}{'回撤':>10s}   判定")
    print("  " + "-" * 116)
    for a, b in pairs:
        ra, rb_ = dmap[a], dmap[b]
        dsh = ra["sharpe"] - rb_["sharpe"]
        verdict = "有择时增量" if dsh > 0.02 else "无增量（等价降杠杆）"
        print(f"  {a:<32s}{ra['sharpe']:>8.2f}{dsh:>+9.2f}{ra['max_dd']:>10.2%}{ra['avg_exposure']:>8.1%}   |  "
              f"{b:<14s}{rb_['sharpe']:>8.2f}{rb_['max_dd']:>10.2%}   {verdict}")
    print()
    print(f"  注：固定仓位对照组的 Sharpe 全部为 {base_sharpe:.2f}，与满仓完全相同——"
          f"这是降杠杆不改变风险收益比的直接证据。")

    # ---------- 封存期 ----------
    print()
    print("=" * 124)
    print(f"封存期（{OOS_START} 起，样本外）对照")
    print("=" * 124)
    print(f"  {'方案':<36s}{'封存期收益':>11s}{'封存期回撤':>11s}{'封存期Sharpe':>13s}")
    print("  " + "-" * 76)
    for r in rows:
        print(f"  {r['label']:<36s}{r['oos_ret']:>11.2%}{r['oos_dd']:>11.2%}{r['oos_sharpe']:>13.2f}")

    # ---------- 关键方案分年度 ----------
    key_labels = ["无风控（满仓）", "固定仓位 50%", "波动率目标 50%", "趋势 MA200 半仓",
                  "回撤停机 -30%→30%", "叠加 波动50%+趋势MA200半仓"]
    print()
    print("=" * 124)
    print("关键方案分年度（收益 / 最大回撤 / 平均仓位）")
    print("=" * 124)
    for label in key_labels:
        if label not in specs:
            continue
        cfg, sig = specs[label]
        y = yearly(run_overlay(pos_m, intra_m, gap_m, fund_m, dates, sig, cfg))
        print(f"\n  【{label}】")
        print(f"    {'年份':>6s}{'收益':>10s}{'最大回撤':>10s}{'Sharpe':>8s}{'平均仓位':>9s}")
        for _, rr in y.iterrows():
            print(f"    {int(rr['year']):>6d}{rr['ret']:>10.2%}{rr['max_dd']:>10.2%}"
                  f"{rr['sharpe']:>8.2f}{rr['avg_exposure']:>9.1%}")

    # ---------- 极端波动过滤诊断 ----------
    print()
    print("=" * 124)
    print("极端波动过滤：定型组合持仓中落在池内 vol_30d 前 10% 的权重占比")
    print("=" * 124)
    diag = diagnose_extreme_vol_holdings(targets, dates, uni_map)
    if not diag.empty:
        w = diag["weight_in_top10pct_vol"]
        print(f"  均值 {w.mean():.2%} / 中位数 {w.median():.2%} / 90 分位 {w.quantile(0.90):.2%} / "
              f"最大值 {w.max():.2%}")
        print(f"  → 低波 alpha 本身已避开极端波动币，该过滤几乎不触发，不单独回测")

    # ---------- 归档 ----------
    out = ARTIFACTS / "stage3_risk"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "summary.csv", index=False)
    pd.DataFrame(navs).to_csv(out / "nav.csv")
    if not diag.empty:
        diag.to_csv(out / "extreme_vol_diag.csv", index=False)

    print()
    for f in ["summary.csv", "nav.csv", "extreme_vol_diag.csv"]:
        print(f"[归档] {out / f}")


if __name__ == "__main__":
    main()
