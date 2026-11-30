"""阶段3 重做 · 风控验证的 8 项强制检查。

与原脚本（run_stage4_risk_control.py）的区别：
原脚本只做「方案对比 + 粗粒度固定仓位对照」；本脚本补上评审提出的 8 项检查，
每一项都给出判定，最后汇总成一个自动判决，防止「降仓当风控」「全样本挑参数」。

8 项检查（对应评审清单）：
1. 同平均仓位对照   —— 每个择时方案的 s_bar，用固定仓位 s_bar 再跑一遍，比 ΔSharpe
2. walk-forward 选参 —— 逐年用「当时已知」的历史选参数，再拼成一条样本外净值
3. 参数邻域稳定性   —— MA50~MA200 逐档、MA200 减仓档、回撤阈值逐档
4. 封存期单独评估   —— 2025-01 起单独看，且必须与同仓位固定对照比
5. 触发次数统计     —— 减仓事件次数 / 减仓天数占比 / 平均持续
6. 复位统计         —— 每次减仓后是否回到满仓、未复位比例、最长未复位
7. 成本扰动         —— 费率 ×0.5/1/1.5/2，看择时增量是否被成本吃掉
8. 月度/年度命中率  —— 风控相对满仓的超额命中率 + 减仓方向命中率（对 BTC 20 日）

判定阈值写在 THRESH 里，先定标准再看结果。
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
from crypto_mf.risk import controls as s4
from crypto_mf import config as cfg

# 定型配置来自 config/strategy.yaml
LAMBDA = cfg.FUNDING_LAMBDA
FREQ = cfg.FREQ
BUFFER = cfg.BUFFER
OOS_START = cfg.OOS_START
VOL_FLOOR = 0.20

# 判定阈值（先定后看）
THRESH = {
    "dsharpe_same_expo": 0.05,     # 同仓位对照 ΔSharpe 门槛
    "dsharpe_wf": 0.05,            # walk-forward 相对满仓的 Sharpe 增量门槛
    "wf_param_consistency": 0.60,  # 同参数被选中的折数占比
    "neighbor_range": 0.10,        # 邻域 ΔSharpe 极差上限（越小越稳）
    "min_triggers": 3,             # 最少独立触发次数
    "max_unreset_share": 0.30,     # 未复位事件占比上限
    "max_unreset_days": 365,       # 最长未复位天数上限
    "hit_rate": 0.55,              # 月度超额命中率门槛
}

MA_WINDOWS = [50, 75, 100, 125, 150, 175, 200]
CUT_LEVELS = [0.7, 0.5, 0.3, 0.0]
DD_TRIGGERS = [-0.15, -0.20, -0.25, -0.30, -0.35]   # 固定减至 30%，扫阈值
DD_CUTS = [0.7, 0.5, 0.3, 0.1]                      # 固定 -30% 触发，扫减仓档
DD_BASE_CUT = 0.3
VOL_TARGETS = [0.30, 0.40, 0.50, 0.60]
COST_MULTS = [0.5, 1.0, 1.5, 2.0]


# ---------------------------------------------------------------- 基础统计
def stat(res: dict) -> dict:
    nav, net = res["nav"], res["net_ret"]
    years = len(nav) / 365.0
    dd = nav / nav.cummax() - 1.0
    sd = net.std()
    m = nav.index >= pd.Timestamp(OOS_START)
    base = float(nav[~m].iloc[-1])
    oos_nav, oos_net = nav[m], net[m]
    oos_dd = oos_nav / oos_nav.cummax() - 1.0
    return {
        "nav_end": float(nav.iloc[-1]),
        "ann_ret": float(nav.iloc[-1] ** (1 / years) - 1.0) if years > 0 else np.nan,
        "ann_vol": float(sd * np.sqrt(365)),
        "sharpe": float(net.mean() / sd * np.sqrt(365)) if sd > 0 else np.nan,
        "max_dd": float(dd.min()),
        "turnover": float(res["turnover"].mean() / 2.0),
        "total_cost": float(res["cost"].sum()),
        "avg_expo": float(res["exposure"].mean()),
        "expo_lt1_share": float((res["exposure"] < 0.999).mean()),
        "oos_ret": float(oos_nav.iloc[-1] / base - 1.0),
        "oos_dd": float(oos_dd.min()),
        "oos_sharpe": float(oos_net.mean() / oos_net.std() * np.sqrt(365))
        if oos_net.std() > 0 else np.nan,
        "oos_avg_expo": float(res["exposure"][m].mean()),
    }


def episodes(expo: pd.Series, thresh: float = 0.999):
    """把「仓位低于满仓」切成连续区间，返回 [(start, end, days, recovered)]。"""
    below = (expo < thresh).to_numpy()
    out, start = [], None
    for i, b in enumerate(below):
        if b and start is None:
            start = i
        elif not b and start is not None:
            out.append((start, i - 1, i - start, True))
            start = None
    if start is not None:
        out.append((start, len(below) - 1, len(below) - start, False))
    return out


def fmt_dates(idx, i):
    return pd.Timestamp(idx[i]).strftime("%Y-%m-%d")


# ---------------------------------------------------------------- 主流程
def main():
    print("=" * 120)
    print("阶段3 重做 · 风控验证 8 项强制检查")
    print("=" * 120)

    uni_map = dl.universe_by_month()
    dates = dl.trading_dates()
    idx = pd.DatetimeIndex(list(dates))
    print(f"[口径] {dates[0].date()} ~ {dates[-1].date()}（{len(dates)} 天）；"
          f"封存期 {OOS_START} 起；定型配置 λ={LAMBDA:g} / {FREQ}D / buffer={BUFFER:g}")

    alpha, _ = s3._build_alpha_factors()
    fund_z = fl.xs_zscore_mad(fl.build_funding_cost())
    targets = rb.generate_targets(alpha, fund_z, uni_map, dates, LAMBDA, FREQ, BUFFER)
    positions = port.build_positions(targets)
    pos_m, intra_m, gap_m, fund_m, btc_close = s4.prep_matrices(positions, dates)

    full_sig = np.ones(len(dates), dtype=bool)
    sig_cache = {w: s4.btc_trend_flags(btc_close, w, 0) for w in MA_WINDOWS}

    def run(cfg, sig=None, cost_rate=bt.COST_RATE):
        return s4.run_overlay(pos_m, intra_m, gap_m, fund_m, dates,
                              full_sig if sig is None else sig, cfg, cost_rate=cost_rate)

    # 方案库：(label, cfg, sig)
    schemes = []
    schemes.append(("无风控（满仓）", {}, None))
    for vt in VOL_TARGETS:
        schemes.append((f"波动率目标 {vt:.0%}",
                        {"vol_target": vt, "vol_floor": VOL_FLOOR}, None))
    for w in MA_WINDOWS:
        schemes.append((f"趋势 MA{w} 半仓", {"trend": w, "trend_high": 1.0, "trend_low": 0.5}, sig_cache[w]))
    for lv in CUT_LEVELS:
        schemes.append((f"趋势 MA200 减至 {lv:.0%}", {"trend": 200, "trend_high": 1.0, "trend_low": lv},
                        sig_cache[200]))
    for trig in DD_TRIGGERS:
        schemes.append((f"回撤停机 {trig:.0%}→{DD_BASE_CUT:.0%}",
                        {"dd_trigger": trig, "dd_cut": DD_BASE_CUT, "dd_reset": round(trig / 2, 3)}, None))
    for cut in DD_CUTS:
        schemes.append((f"回撤停机 -30%→{cut:.0%}",
                        {"dd_trigger": -0.30, "dd_cut": cut, "dd_reset": -0.15}, None))

    results, stats = {}, {}
    for label, cfg, sig in schemes:
        res = run(cfg, sig)
        results[label] = res
        stats[label] = stat(res)

    base = stats["无风控（满仓）"]
    print(f"\n[基准] 满仓 净值 {base['nav_end']:.3f} / Sharpe {base['sharpe']:.3f} / "
          f"回撤 {base['max_dd']:.2%} / 封存期 {base['oos_ret']:.2%}")

    # ============================================================ 1 同平均仓位对照
    print("\n" + "=" * 120)
    print("【1】同平均仓位对照 —— 用各方案的 s_bar 跑一条固定仓位，比 ΔSharpe")
    print(f"     判据：ΔSharpe > {THRESH['dsharpe_same_expo']:+.2f} 才算有择时增量，否则等价于单纯降杠杆")
    print("=" * 120)
    rows1 = []
    fixed_cache = {}
    for label, cfg, sig in schemes:
        if label == "无风控（满仓）":
            continue
        s_bar = stats[label]["avg_expo"]
        key = round(s_bar, 4)
        if key not in fixed_cache:
            fixed_cache[key] = stat(run({"fixed": s_bar}))
        f = fixed_cache[key]
        d_sh = stats[label]["sharpe"] - f["sharpe"]
        d_dd = stats[label]["max_dd"] - f["max_dd"]
        d_ret = stats[label]["ann_ret"] - f["ann_ret"]
        d_oos = stats[label]["oos_sharpe"] - f["oos_sharpe"]
        rows1.append({
            "scheme": label, "s_bar": s_bar,
            "sharpe": stats[label]["sharpe"], "fixed_sharpe": f["sharpe"], "d_sharpe": d_sh,
            "mdd": stats[label]["max_dd"], "fixed_mdd": f["max_dd"], "d_mdd": d_dd,
            "ann_ret": stats[label]["ann_ret"], "fixed_ann_ret": f["ann_ret"], "d_ann_ret": d_ret,
            "oos_sharpe": stats[label]["oos_sharpe"], "fixed_oos_sharpe": f["oos_sharpe"], "d_oos_sharpe": d_oos,
            "pass": bool(d_sh > THRESH["dsharpe_same_expo"]),
        })
    df1 = pd.DataFrame(rows1)
    print(f"  {'方案':<24s}{'s_bar':>7s}{'Sharpe':>8s}{'固定同仓':>9s}{'ΔSharpe':>9s}"
          f"{'回撤':>9s}{'固定回撤':>9s}{'Δ回撤':>8s}{'封存ΔSharpe':>12s}  判定")
    print("  " + "-" * 106)
    for r in rows1:
        print(f"  {r['scheme']:<24s}{r['s_bar']:>7.1%}{r['sharpe']:>8.2f}{r['fixed_sharpe']:>9.2f}"
              f"{r['d_sharpe']:>+9.2f}{r['mdd']:>9.2%}{r['fixed_mdd']:>9.2%}{r['d_mdd']:>+8.2%}"
              f"{r['d_oos_sharpe']:>+12.2f}  {'通过' if r['pass'] else '未通过'}")
    n_pass1 = int(df1["pass"].sum())
    print(f"\n  通过 {n_pass1}/{len(df1)} 个方案；最大 ΔSharpe = {df1['d_sharpe'].max():+.2f}"
          f"（{df1.loc[df1['d_sharpe'].idxmax(), 'scheme']}）")

    # ============================================================ 2 walk-forward
    print("\n" + "=" * 120)
    print("【2】walk-forward 选参数 —— 每年用当时已知历史选最优参数，再拼样本外净值")
    print("     候选集：无风控 / 波动率目标 4 档 / MA50~MA200 × 半仓与空仓（不含回撤停机，它有路径状态）")
    print("=" * 120)
    cand = {"无风控": {}}
    for vt in VOL_TARGETS:
        cand[f"vol{int(vt * 100)}"] = {"vol_target": vt, "vol_floor": VOL_FLOOR}
    for w in MA_WINDOWS:
        cand[f"MA{w}_half"] = {"trend": w, "trend_high": 1.0, "trend_low": 0.5}
        cand[f"MA{w}_flat"] = {"trend": w, "trend_high": 1.0, "trend_low": 0.0}
    cand_net, cand_sig = {}, {"无风控": None}
    for name, cfg in cand.items():
        sig = None
        if "trend" in cfg:
            sig = sig_cache[cfg["trend"]]
        cand_sig[name] = sig
        cand_net[name] = run(cfg, sig)["net_ret"]

    wf_parts, wf_picks = [], []
    for y in sorted({d.year for d in idx}):
        tr = idx < pd.Timestamp(f"{y}-01-01")
        if tr.sum() < 400:
            continue
        scored = []
        for name, net in cand_net.items():
            seg = net[tr]
            if len(seg) < 200 or seg.std() <= 0:
                continue
            scored.append((seg.mean() / seg.std() * np.sqrt(365), name))
        if not scored:
            continue
        scored.sort(reverse=True)
        best_sh, best = scored[0]
        te = idx.year == y
        wf_parts.append(cand_net[best][te])
        wf_picks.append({"test_year": y, "picked": best, "train_sharpe": best_sh,
                         "train_days": int(tr.sum()),
                         "runner_up": scored[1][1] if len(scored) > 1 else "",
                         "runner_up_sharpe": scored[1][0] if len(scored) > 1 else np.nan})
    df2 = pd.DataFrame(wf_picks)
    wf_net = pd.concat(wf_parts).sort_index()
    wf_nav = (1.0 + wf_net).cumprod()
    wf_dd = wf_nav / wf_nav.cummax() - 1.0
    wf_sharpe = wf_net.mean() / wf_net.std() * np.sqrt(365)
    wf_m = wf_nav.index >= pd.Timestamp(OOS_START)
    wf_oos = float(wf_nav[wf_m].iloc[-1] / wf_nav[~wf_m].iloc[-1] - 1.0)
    wf_oos_sh = float(wf_net[wf_m].mean() / wf_net[wf_m].std() * np.sqrt(365))

    # ★ 必须同区间比较：WF 只覆盖 2022 起，不能用全样本满仓当基准
    wf_idx = wf_net.index
    base_wf_net = results["无风控（满仓）"]["net_ret"].reindex(wf_idx)
    base_wf_nav = (1.0 + base_wf_net).cumprod()
    base_wf_sh = float(base_wf_net.mean() / base_wf_net.std() * np.sqrt(365))
    base_wf_dd = float((base_wf_nav / base_wf_nav.cummax() - 1.0).min())
    mode_pick = df2["picked"].value_counts().index[0] if len(df2) else "无风控"
    mode_net = cand_net[mode_pick].reindex(wf_idx)
    mode_nav = (1.0 + mode_net).cumprod()
    mode_sh = float(mode_net.mean() / mode_net.std() * np.sqrt(365))
    mode_dd = float((mode_nav / mode_nav.cummax() - 1.0).min())

    df2 = pd.DataFrame(wf_picks)
    print(f"  {'测试年':>7s}{'选中参数':>14s}{'训练Sharpe':>11s}{'次优':>14s}{'次优Sharpe':>11s}{'训练天数':>9s}")
    print("  " + "-" * 68)
    for r in wf_picks:
        print(f"  {r['test_year']:>7d}{r['picked']:>14s}{r['train_sharpe']:>11.2f}"
              f"{r['runner_up']:>14s}{r['runner_up_sharpe']:>11.2f}{r['train_days']:>9d}")
    top = df2["picked"].value_counts()
    consistency = float(top.iloc[0] / len(df2))
    same_as_full = int((df2["picked"] == "无风控").sum())
    dsh_wf = wf_sharpe - base_wf_sh
    print(f"\n  walk-forward（{wf_idx[0].year}~{wf_idx[-1].year}）净值 {wf_nav.iloc[-1]:.3f} / "
          f"Sharpe {wf_sharpe:.3f} / 回撤 {wf_dd.min():.2%} / 封存期 {wf_oos:.2%}（Sharpe {wf_oos_sh:.2f}）")
    print(f"  同区间对照：满仓 净值 {base_wf_nav.iloc[-1]:.3f} / Sharpe {base_wf_sh:.3f} / 回撤 {base_wf_dd:.2%}"
          f"  →  ΔSharpe {dsh_wf:+.3f}")
    print(f"  同区间对照：单一最优参数 {mode_pick} 净值 {mode_nav.iloc[-1]:.3f} / Sharpe {mode_sh:.3f} / "
          f"回撤 {mode_dd:.2%}")
    print(f"  参数一致性 {consistency:.0%}（最常见 {top.index[0]}）；{same_as_full}/{len(df2)} 年直接选了「无风控」")
    wf_pass = bool(dsh_wf > THRESH["dsharpe_wf"] and consistency >= THRESH["wf_param_consistency"])

    # ============================================================ 3 参数邻域
    print("\n" + "=" * 120)
    print("【3】参数邻域稳定性 —— 相邻参数的结果是否连续（尖峰＝过拟合）")
    print("=" * 120)
    rows3 = []
    for w in MA_WINDOWS:
        lab = f"趋势 MA{w} 半仓"
        st = stats[lab]
        f = fixed_cache[round(st["avg_expo"], 4)] if round(st["avg_expo"], 4) in fixed_cache \
            else stat(run({"fixed": st["avg_expo"]}))
        rows3.append({"dim": "MA窗口(半仓)", "level": f"MA{w}", "nav_end": st["nav_end"],
                      "sharpe": st["sharpe"], "d_sharpe_vs_fixed": st["sharpe"] - f["sharpe"],
                      "max_dd": st["max_dd"], "avg_expo": st["avg_expo"], "oos_ret": st["oos_ret"]})
    for lv in CUT_LEVELS:
        lab = f"趋势 MA200 减至 {lv:.0%}"
        st = stats[lab]
        f = fixed_cache[round(st["avg_expo"], 4)] if round(st["avg_expo"], 4) in fixed_cache \
            else stat(run({"fixed": st["avg_expo"]}))
        rows3.append({"dim": "MA200减仓档", "level": f"{lv:.0%}", "nav_end": st["nav_end"],
                      "sharpe": st["sharpe"], "d_sharpe_vs_fixed": st["sharpe"] - f["sharpe"],
                      "max_dd": st["max_dd"], "avg_expo": st["avg_expo"], "oos_ret": st["oos_ret"]})
    for trig in DD_TRIGGERS:
        lab = f"回撤停机 {trig:.0%}→{DD_BASE_CUT:.0%}"
        st = stats[lab]
        f = fixed_cache[round(st["avg_expo"], 4)] if round(st["avg_expo"], 4) in fixed_cache \
            else stat(run({"fixed": st["avg_expo"]}))
        rows3.append({"dim": "回撤阈值(减至30%)", "level": f"{trig:.0%}", "nav_end": st["nav_end"],
                      "sharpe": st["sharpe"], "d_sharpe_vs_fixed": st["sharpe"] - f["sharpe"],
                      "max_dd": st["max_dd"], "avg_expo": st["avg_expo"], "oos_ret": st["oos_ret"]})
    for cut in DD_CUTS:
        lab = f"回撤停机 -30%→{cut:.0%}"
        st = stats[lab]
        f = fixed_cache[round(st["avg_expo"], 4)] if round(st["avg_expo"], 4) in fixed_cache \
            else stat(run({"fixed": st["avg_expo"]}))
        rows3.append({"dim": "回撤减仓档(阈值-30%)", "level": f"{cut:.0%}", "nav_end": st["nav_end"],
                      "sharpe": st["sharpe"], "d_sharpe_vs_fixed": st["sharpe"] - f["sharpe"],
                      "max_dd": st["max_dd"], "avg_expo": st["avg_expo"], "oos_ret": st["oos_ret"]})
    for vt in VOL_TARGETS:
        lab = f"波动率目标 {vt:.0%}"
        st = stats[lab]
        f = fixed_cache[round(st["avg_expo"], 4)] if round(st["avg_expo"], 4) in fixed_cache \
            else stat(run({"fixed": st["avg_expo"]}))
        rows3.append({"dim": "波动目标", "level": f"{vt:.0%}", "nav_end": st["nav_end"],
                      "sharpe": st["sharpe"], "d_sharpe_vs_fixed": st["sharpe"] - f["sharpe"],
                      "max_dd": st["max_dd"], "avg_expo": st["avg_expo"], "oos_ret": st["oos_ret"]})
    df3 = pd.DataFrame(rows3)
    for dim, g in df3.groupby("dim", sort=False):
        navs = g["nav_end"]
        dsh = g["d_sharpe_vs_fixed"]
        print(f"  【{dim}】净值 {navs.min():.2f}~{navs.max():.2f}（极差 {navs.max() / max(navs.min(), 1e-9):.2f}x）"
              f" / ΔSharpe {dsh.min():+.2f}~{dsh.max():+.2f}（极差 {dsh.max() - dsh.min():.2f}）")
        print("    " + "  ".join(f"{r['level']}:{r['nav_end']:.2f}/{r['d_sharpe_vs_fixed']:+.2f}"
                                 for _, r in g.iterrows()))
    ma_g = df3[df3["dim"] == "MA窗口(半仓)"]
    ma_range = float(ma_g["d_sharpe_vs_fixed"].max() - ma_g["d_sharpe_vs_fixed"].min())
    ma_all_positive = bool((ma_g["d_sharpe_vs_fixed"] > 0).all())
    all_positive = bool((df3["d_sharpe_vs_fixed"] > 0).all())
    print(f"\n  MA 窗口邻域 ΔSharpe 极差 {ma_range:.3f}（门槛 <{THRESH['neighbor_range']:.2f}）；"
          f"MA 全档为正：{'是' if ma_all_positive else '否'}；"
          f"所有方案全档为正：{'是' if all_positive else '否'}")
    neighbor_pass = bool(ma_range < THRESH["neighbor_range"] and ma_all_positive)

    # ============================================================ 4 封存期单独评估
    print("\n" + "=" * 120)
    print(f"【4】封存期单独评估（{OOS_START} 起）—— 必须与「同仓位固定」在同区间比较")
    print("=" * 120)
    rows4 = []
    for label in stats:
        if label == "无风控（满仓）":
            continue
        st = stats[label]
        s_bar_oos = st["oos_avg_expo"]
        f_oos = stat(run({"fixed": s_bar_oos}))
        rows4.append({"scheme": label, "oos_s_bar": s_bar_oos,
                      "oos_ret": st["oos_ret"], "fixed_oos_ret": f_oos["oos_ret"],
                      "d_oos_ret": st["oos_ret"] - f_oos["oos_ret"],
                      "oos_sharpe": st["oos_sharpe"], "fixed_oos_sharpe": f_oos["oos_sharpe"],
                      "d_oos_sharpe": st["oos_sharpe"] - f_oos["oos_sharpe"],
                      "oos_dd": st["oos_dd"], "fixed_oos_dd": f_oos["oos_dd"],
                      "pass": bool(st["oos_sharpe"] - f_oos["oos_sharpe"] > 0.05)})
    df4 = pd.DataFrame(rows4)
    df4 = df4.sort_values("d_oos_sharpe", ascending=False)
    print(f"  {'方案':<24s}{'封存s_bar':>9s}{'封存收益':>10s}{'固定同仓':>10s}{'Δ收益':>9s}"
          f"{'封存Sharpe':>11s}{'固定':>7s}{'ΔSharpe':>9s}  判定")
    print("  " + "-" * 104)
    for _, r in df4.iterrows():
        print(f"  {r['scheme']:<24s}{r['oos_s_bar']:>9.1%}{r['oos_ret']:>10.2%}{r['fixed_oos_ret']:>10.2%}"
              f"{r['d_oos_ret']:>+9.2%}{r['oos_sharpe']:>11.2f}{r['fixed_oos_sharpe']:>7.2f}"
              f"{r['d_oos_sharpe']:>+9.2f}  {'通过' if r['pass'] else '未通过'}")
    n_pass4 = int(df4["pass"].sum())
    print(f"\n  封存期超额为正的方案 {n_pass4}/{len(df4)}；最大 ΔSharpe {df4['d_oos_sharpe'].max():+.2f}")
    oos_pass = bool(n_pass4 >= 3)

    # ============================================================ 5 触发次数 / 6 复位
    print("\n" + "=" * 120)
    print("【5】触发次数统计  /  【6】复位统计（减仓后是否回到满仓）")
    print("=" * 120)
    rows5 = []
    for label, cfg, sig in schemes:
        if label == "无风控（满仓）":
            continue
        expo = results[label]["exposure"]
        eps = episodes(expo)
        recovered = [e for e in eps if e[3]]
        unreset = [e for e in eps if not e[3]]
        avg_dur = float(np.mean([e[2] for e in eps])) if eps else 0.0
        max_dur = int(max([e[2] for e in eps], default=0))
        max_unreset = int(max([e[2] for e in unreset], default=0))
        rows5.append({
            "scheme": label, "n_triggers": len(eps),
            "reduced_day_share": float((expo < 0.999).mean()),
            "avg_duration": avg_dur, "max_duration": max_dur,
            "n_recovered": len(recovered), "n_unreset": len(unreset),
            "unreset_share": len(unreset) / len(eps) if eps else np.nan,
            "max_unreset_days": max_unreset,
            "pass_triggers": bool(len(eps) >= THRESH["min_triggers"]),
            "pass_reset": bool((len(unreset) / len(eps) if eps else 1.0) <= THRESH["max_unreset_share"]
                               and max_unreset <= THRESH["max_unreset_days"]),
        })
    df5 = pd.DataFrame(rows5)
    print(f"  {'方案':<24s}{'触发次数':>9s}{'减仓天数占比':>13s}{'平均持续':>9s}{'最长':>7s}"
          f"{'未复位':>7s}{'未复位占比':>11s}{'最长未复位':>11s}  触发/复位")
    print("  " + "-" * 108)
    for r in rows5:
        print(f"  {r['scheme']:<24s}{r['n_triggers']:>9d}{r['reduced_day_share']:>13.1%}"
              f"{r['avg_duration']:>9.0f}{r['max_duration']:>7d}{r['n_unreset']:>7d}"
              f"{r['unreset_share']:>11.0%}{r['max_unreset_days']:>11d}  "
              f"{'通过' if r['pass_triggers'] else '不足'}/{'通过' if r['pass_reset'] else '未通过'}")
    # 触发次数：以「可用方案数」计，至少要有 5 个方案触发 ≥3 次
    n_trig_ok = int(df5["pass_triggers"].sum())
    trigger_pass = bool(n_trig_ok >= 5)
    reset_pass = bool((df5["pass_reset"]).mean() >= 0.5)
    print(f"\n  触发≥{THRESH['min_triggers']}次的方案 {n_trig_ok}/{len(df5)}；"
          f"复位检查通过 {int(df5['pass_reset'].sum())}/{len(df5)}")

    # ============================================================ 7 成本扰动
    print("\n" + "=" * 120)
    print("【7】成本扰动 —— 仓位切换要多付成本，看择时增量能否活过 2 倍费率")
    print("=" * 120)
    key_schemes = ["波动率目标 50%", "趋势 MA200 半仓", "趋势 MA100 半仓",
                   f"回撤停机 -30%→{DD_BASE_CUT:.0%}", f"回撤停机 -20%→{DD_BASE_CUT:.0%}"]
    scheme_d = {s[0]: (s[1], s[2]) for s in schemes}
    rows7 = []
    for label in key_schemes:
        cfg, sig = scheme_d[label]
        for mult in COST_MULTS:
            r = run(cfg, sig, cost_rate=bt.COST_RATE * mult)
            st = stat(r)
            rb_ = stat(run({}, None, cost_rate=bt.COST_RATE * mult))
            rows7.append({"scheme": label, "cost_mult": mult,
                          "nav_end": st["nav_end"], "sharpe": st["sharpe"],
                          "total_cost": st["total_cost"],
                          "extra_cost_vs_full": st["total_cost"] - rb_["total_cost"],
                          "d_sharpe_vs_full": st["sharpe"] - rb_["sharpe"],
                          "oos_ret": st["oos_ret"]})
    df7 = pd.DataFrame(rows7)
    for label, g in df7.groupby("scheme", sort=False):
        s = "  ".join(f"×{r['cost_mult']:g}:{r['d_sharpe_vs_full']:+.2f}" for _, r in g.iterrows())
        extra = g["extra_cost_vs_full"].iloc[1]
        print(f"  {label:<22s} ΔSharpe(对满仓) {s}   仓位切换额外成本 {extra:+.2%}")
    d2 = df7[df7["cost_mult"] == 2.0]["d_sharpe_vs_full"]
    cost_pass = bool((d2 > THRESH["dsharpe_same_expo"]).any())
    print(f"\n  成本×2 时仍有方案 ΔSharpe > {THRESH['dsharpe_same_expo']:.2f}："
          f"{'是' if cost_pass else '否'}（最大 {d2.max():+.2f}）")

    # ============================================================ 8 命中率
    print("\n" + "=" * 120)
    print("【8】月度/年度命中率 —— 风控相对满仓的超额是否只在少数月份出现")
    print("=" * 120)
    full_net = results["无风控（满仓）"]["net_ret"]
    btc_fwd20 = btc_close.shift(-20) / btc_close - 1.0
    base_down = float((btc_fwd20.dropna() < 0).mean())
    rows8 = []
    for label in key_schemes:
        net = results[label]["net_ret"]
        expo = results[label]["exposure"]
        m_s = (1 + net).resample("ME").prod() - 1
        m_f = (1 + full_net).resample("ME").prod() - 1
        diff = (m_s - m_f).dropna()
        y_s = (1 + net).resample("YE").prod() - 1
        y_f = (1 + full_net).resample("YE").prod() - 1
        ydiff = (y_s - y_f).dropna()
        reduced = expo < 0.999
        fwd = btc_fwd20.reindex(expo.index)[reduced].dropna()
        rows8.append({
            "scheme": label,
            "month_hit": float((diff > 0).mean()), "n_month": int(len(diff)),
            "year_hit": float((ydiff > 0).mean()), "n_year": int(len(ydiff)),
            "year_detail": " ".join(f"{ts.year}:{v:+.0%}" for ts, v in ydiff.items()),
            "reduced_btc_down_rate": float((fwd < 0).mean()) if len(fwd) else np.nan,
            "n_reduced_days": int(reduced.sum()),
            "base_btc_down_rate": base_down,
            "pass": bool(float((diff > 0).mean()) >= THRESH["hit_rate"]),
        })
    df8 = pd.DataFrame(rows8)
    print(f"  {'方案':<22s}{'月度超额命中':>12s}{'年度命中':>9s}{'减仓日BTC后20日下跌率':>22s}{'无条件基准':>11s}  判定")
    print("  " + "-" * 100)
    for r in rows8:
        print(f"  {r['scheme']:<22s}{r['month_hit']:>12.1%}{r['year_hit']:>9.0%}"
              f"{r['reduced_btc_down_rate']:>22.1%}{r['base_btc_down_rate']:>11.1%}  "
              f"{'通过' if r['pass'] else '未通过'}")
    for r in rows8:
        print(f"    {r['scheme']} 年度超额：{r['year_detail']}")
    hit_pass = bool(int(df8["pass"].sum()) >= 3)
    print(f"\n  月度超额命中率 ≥{THRESH['hit_rate']:.0%} 的方案 {int(df8['pass'].sum())}/{len(df8)}；"
          f"减仓日 BTC 后 20 日下跌率对比无条件 {base_down:.1%}")

    # ============================================================ 汇总判决
    print("\n" + "=" * 120)
    print("8 项检查汇总")
    print("=" * 120)
    judge = [
        ("1 同平均仓位对照", n_pass1 > 0, f"{n_pass1}/{len(df1)} 通过，最大 ΔSharpe {df1['d_sharpe'].max():+.2f}"),
        ("2 walk-forward 选参", wf_pass, f"WF Sharpe {wf_sharpe:.2f}（同区间满仓 {base_wf_sh:.2f}），"
                                        f"参数一致性 {consistency:.0%}"),
        ("3 参数邻域稳定", neighbor_pass, f"MA 邻域 ΔSharpe 极差 {ma_range:.2f}，全档为正 {all_positive}"),
        ("4 封存期单独评估", oos_pass, f"{n_pass4}/{len(df4)} 方案封存期 ΔSharpe > 0.05"),
        ("5 触发次数", trigger_pass, f"{n_trig_ok}/{len(df5)} 方案触发 ≥3 次"),
        ("6 复位统计", reset_pass, f"{int(df5['pass_reset'].sum())}/{len(df5)} 方案复位合格"),
        ("7 成本扰动", cost_pass, f"成本×2 最大 ΔSharpe {d2.max():+.2f}"),
        ("8 命中率", hit_pass, f"{int(df8['pass'].sum())}/{len(df8)} 方案月度命中 ≥55%"),
    ]
    for name, ok, detail in judge:
        print(f"  {'[通过]' if ok else '[不通过]':<9s}{name:<22s}{detail}")
    n_ok = sum(1 for _, ok, _ in judge if ok)
    verdict = "通过：存在可复现的择时增量" if n_ok >= 7 else \
        ("有条件通过：部分检查通过，风控仅作降仓工具" if n_ok >= 4 else
         "不通过：风控等价于降杠杆，没有稳定择时能力")
    print(f"\n  通过 {n_ok}/8 项 → 判定：{verdict}")

    # ============================================================ 归档
    out = ARTIFACTS / "stage3_risk" / "audits"
    out.mkdir(parents=True, exist_ok=True)
    df1.to_csv(out / "audit_1_same_exposure.csv", index=False)
    df2.to_csv(out / "audit_2_walkforward.csv", index=False)
    df3.to_csv(out / "audit_3_neighbor.csv", index=False)
    df4.to_csv(out / "audit_4_oos.csv", index=False)
    df5.to_csv(out / "audit_5_trigger_reset.csv", index=False)
    df7.to_csv(out / "audit_7_cost.csv", index=False)
    df8.to_csv(out / "audit_8_hitrate.csv", index=False)
    pd.DataFrame(judge, columns=["check", "pass", "detail"]).to_csv(
        out / "audit_0_verdict.csv", index=False)
    pd.DataFrame({"date": wf_nav.index, "wf_nav": wf_nav.values}).to_csv(
        out / "audit_2_walkforward_nav.csv", index=False)
    print()
    for f in sorted(out.glob("audit_*.csv")):
        print(f"[归档] {f}")


if __name__ == "__main__":
    main()
