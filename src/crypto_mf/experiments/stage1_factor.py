"""报告阶段1（因子预测力）唯一入口：37 因子 × 13 项检测 → artifacts/stage1_factor/ 10 个 CSV。

对应报告第3章：
  3.2 因子池        → factor_pool.csv
  3.4 单因子结果     → factor_summary.csv / factor_ic_timeseries.csv / factor_robustness.csv
  3.5 复合因子       → factor_composite.csv
  3.6 因子评级       → factor_rating.csv
  3.8.2 基础因子明细 → factor_summary.csv（group=base）
  3.8.3 扩展因子明细 → factor_summary.csv（group=extension）★ 原版只打印终端，本版进 data
  3.8.4 五分组       → factor_quantile_returns.csv
  中性化 / 分 universe → factor_neutralized_ic.csv / factor_universe_ic.csv

13 项检测与本文件的关系：
  1 Rank IC           factor_summary.ic_mean
  2 ICIR              factor_summary.icir
  3 NW t              factor_summary.nw_t
  4 IC 胜率            factor_summary.ic_win
  5 滚动 252D IC       factor_summary.roll252_*
  6 封存期 IC          factor_summary.oos_ic
  7 分年份 / 牛熊      factor_robustness.csv
  8 五分组收益         factor_quantile_returns.csv
  9 多空收益           factor_quantile_returns.spread_*
 10 分 universe IC    factor_universe_ic.csv
 11 换手 / rank 自相关 factor_summary.rank_autocorr / turnover_proxy
 12 中性化 IC         factor_neutralized_ic.csv
 13 FDR 校正          factor_summary.q_value

运行：
  .venv/bin/python scripts/run_stage.py stage1_factor
  # 只刷主表（跳过 分 universe / 中性化 / 评级），直接调模块：
  # PYTHONPATH=src .venv/bin/python -m crypto_mf.experiments.stage1_factor --skip-heavys
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from crypto_mf.paths import ROOT as BASE, ARTIFACTS

from crypto_mf import config as cfg
from crypto_mf.data import loader as dl
from crypto_mf.factors import research as fr

OUT = ARTIFACTS / "stage1_factor"
CORE = ["parkinson_30d", "vol_30d", "amihud_60d", "tail_count_30d", "down_up_30d", "age_days"]


def _step(msg: str) -> None:
    print(f"\n[{time.strftime('%H:%M:%S')}] {msg}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-heavys", action="store_true", help="跳过 7/8/9，只刷主表")
    ap.add_argument("--only", default="", help="只跑指定小节，逗号分隔，如 7,8,9（其余读已有 CSV）")
    args = ap.parse_args()
    only = {x.strip() for x in args.only.split(",") if x.strip()}

    def want(n: int) -> bool:
        return not only or str(n) in only

    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print("=" * 100)
    print("报告阶段1 · 因子预测力研究（37 因子 × 13 项检测）")
    print("=" * 100)

    uni = dl.universe_by_month()
    dates = dl.trading_dates(start=cfg.START)
    pool, close = fr.build_pool()
    fwd = fr.forward_returns(close)
    fwd1 = fwd[1]
    print(f"因子 {len(pool)} 个（基础 {len(fr.BASE_ORDER)} + 扩展 {len(fr.EXT_ORDER)}）；"
          f"交易日 {len(dates)}；池月 {len(uni)}")

    # ---------------------------------------------------------------- 1 因子池
    _step("1/9 因子定义表")
    fr.pool_table().to_csv(OUT / "factor_pool.csv", index=False)
    print(f"  → factor_pool.csv（{len(pool)} 行）")

    # ---------------------------------------------------------------- 2 打分 + 主 IC
    _step("2/9 方向对齐 + 逐日 IC（37 因子）")
    scores, signs, ic_raw = fr.build_scores(pool, fwd1, uni, dates)
    ic1 = {n: fr.daily_ic(scores[n], fwd1, uni, dates) for n in pool}
    ic_df = pd.DataFrame(ic1).sort_index()
    ic_df.index.name = "date"
    ic_df.to_csv(OUT / "factor_ic_timeseries.csv")
    print(f"  → factor_ic_timeseries.csv（{ic_df.shape[0]} 日 × {ic_df.shape[1]} 因子）")

    # ---------------------------------------------------------------- 3 汇总表
    _step("3/9 单因子汇总（含 FDR / 滚动 IC / 换手）")
    rows, pvals = [], {}
    for name in pool:
        ic = ic1[name]
        oos = ic[ic.index >= pd.Timestamp(cfg.OOS_START)]
        roll = ic.rolling(252).mean().dropna()
        ra = fr.rank_autocorr(scores[name], uni, dates)
        nwt = fr.newey_west_t(ic)
        p = fr.p_from_t(nwt)
        pvals[name] = p
        rows.append({
            "factor": name,
            "group": "base" if name in fr.DIRECTION else "extension",
            "category": fr.CATEGORY.get(name) or fr.EXT_CATEGORY.get(name, ""),
            "direction": fr.DIRECTION.get(name, 0),
            "align_sign": signs[name],
            "ic_raw": ic_raw[name],
            "ic_mean": ic.mean(),
            "icir": fr.icir(ic),
            "nw_t": nwt,
            "ic_win": fr.win_rate(ic),
            "oos_ic": oos.mean() if len(oos) else np.nan,
            "oos_icir": fr.icir(oos),
            "roll252_last": roll.iloc[-1] if len(roll) else np.nan,
            "roll252_min": roll.min() if len(roll) else np.nan,
            "roll252_neg": float((roll < 0).mean()) if len(roll) else np.nan,
            "rank_autocorr": ra,
            "turnover_proxy": 1.0 - ra if np.isfinite(ra) else np.nan,
            "n_days": len(ic),
        })
    q = fr.bh_qvalues(pvals)
    summary = pd.DataFrame(rows)
    summary["q_value"] = summary["factor"].map(q)
    cols = ["factor", "group", "category", "direction", "align_sign", "ic_raw", "ic_mean",
            "icir", "nw_t", "q_value", "ic_win", "oos_ic", "oos_icir", "roll252_last",
            "roll252_min", "roll252_neg", "rank_autocorr", "turnover_proxy", "n_days"]
    summary[cols].to_csv(OUT / "factor_summary.csv", index=False)
    print(f"  → factor_summary.csv（{len(summary)} 行，显著 q<0.05："
          f"{int((summary.q_value < 0.05).sum())} 个）")

    # ---------------------------------------------------------------- 4 五分组
    _step("4/9 五分组收益（27 因子：基础 21 + 复合 6）")
    comp = fr.composite_scores(scores, close)
    all_scores = dict(scores)
    all_scores.update(comp)
    qrows = []
    for name in list(pool) + list(comp):
        qs, spread = fr.quintile_returns(all_scores[name], fwd1, uni, dates)
        qrows.append({
            "factor": name,
            "q1_bp": qs[0].mean() * 1e4, "q2_bp": qs[1].mean() * 1e4,
            "q3_bp": qs[2].mean() * 1e4, "q4_bp": qs[3].mean() * 1e4,
            "q5_bp": qs[4].mean() * 1e4,
            "spread_bp": spread.mean() * 1e4,
            "spread_t": fr.tstat(spread) if len(spread) else np.nan,
            "spread_sharpe": (spread.mean() / spread.std(ddof=1) * np.sqrt(365)
                              if len(spread) > 1 and spread.std(ddof=1) > 0 else np.nan),
            "spread_mdd": fr.max_drawdown(spread),
        })
    pd.DataFrame(qrows).to_csv(OUT / "factor_quantile_returns.csv", index=False)
    print(f"  → factor_quantile_returns.csv（{len(qrows)} 行）")

    # ---------------------------------------------------------------- 5 衰减
    _step("5/9 IC 衰减（1/3/7/14 日）")
    drows = []
    for name in list(pool) + list(comp):
        row = {"factor": name}
        for k in (1, 3, 7, 14):
            ic = (ic1[name] if (k == 1 and name in ic1)
                  else fr.daily_ic(all_scores[name], fwd[k], uni, dates))
            row[f"ic_{k}d"] = ic.mean()
        drows.append(row)
    pd.DataFrame(drows).to_csv(OUT / "factor_decay.csv", index=False)
    print(f"  → factor_decay.csv（{len(drows)} 行）")

    # ---------------------------------------------------------------- 6 分年 / 牛熊
    _step("6/9 分年份 / 牛熊 IC")
    btc = close[fr.BTC]
    bull = (btc >= btc.rolling(200).mean())
    years = sorted({t.year for ic in ic1.values() for t in ic.index})
    rrows = []
    for name in list(pool) + list(comp):
        ic = ic1[name] if name in ic1 else fr.daily_ic(all_scores[name], fwd1, uni, dates)
        b = bull.reindex(ic.index).fillna(False).to_numpy(dtype=bool)
        row = {
            "factor": name,
            "ic_bull": ic[b].mean(), "ic_bear": ic[~b].mean(),
            "icir_bull": fr.icir(ic[b]), "icir_bear": fr.icir(ic[~b]),
        }
        for y in years:
            sub = ic[ic.index.year == y]
            row[f"ic_{y}"] = sub.mean() if len(sub) else np.nan
        rrows.append(row)
    pd.DataFrame(rrows).to_csv(OUT / "factor_robustness.csv", index=False)
    print(f"  → factor_robustness.csv（年份 {years}）")

    if args.skip_heavys:
        print("\n--skip-heavys：跳过 分 universe / 中性化 / 评级")
        return

    # ---------------------------------------------------------------- 7 分 universe
    _step("7/9 分 universe IC（剔 BTC·ETH / 大 / 中 / 小）")
    log_qv = np.log1p(pool["quote_volume_30d"])
    filters = fr.universe_filters(log_qv)
    urows = []
    for name in pool:
        row = {"factor": name, "ic_all": ic1[name].mean()}
        for label, fn in filters.items():
            ic_sub = fr.daily_ic(scores[name], fwd1, uni, dates, pool_filter=fn)
            row[f"ic_{label}"] = ic_sub.mean()
            if label == "ex_btc_eth":
                row["t_ex_btc_eth"] = fr.tstat(ic_sub)
        urows.append(row)
    pd.DataFrame(urows).to_csv(OUT / "factor_universe_ic.csv", index=False)
    print(f"  → factor_universe_ic.csv（{len(urows)} 行）")

    # ---------------------------------------------------------------- 8 中性化
    _step("8/9 中性化 IC（控 log_qv / log_qv+age）")
    nrows, ic_res_store = [], {}
    for name in pool:
        s = scores[name]
        ic0 = ic1[name]
        resid2 = fr.xs_neutralize(s, {"log_qv": log_qv, "age_days": pool["age_days"]}, uni, dates)
        r1 = fr.daily_ic(fr.xs_neutralize(s, {"log_qv": log_qv}, uni, dates), fwd1, uni, dates)
        r2 = fr.daily_ic(resid2, fwd1, uni, dates)
        ic_res_store[name] = r2
        keep2 = r2.mean() / ic0.mean() if ic0.mean() != 0 else np.nan
        # 共线性闸门：残差被压到噪声水平时，Rank IC 只是浮点噪声的排序，不可读
        resid_ratio = float(resid2.abs().mean().mean() / s.abs().mean().mean()) \
            if s.abs().mean().mean() > 0 else np.nan
        if np.isfinite(resid_ratio) and resid_ratio < 0.02:
            conclusion = "被控制变量完全吸收（残差≈0，IC 不可读）"
        elif keep2 >= 0.6:
            conclusion = "独立 alpha"
        elif keep2 >= 0.3:
            conclusion = "部分独立"
        else:
            conclusion = "主要是暴露"
        nrows.append({
            "factor": name,
            "ic_raw": ic0.mean(),
            "ic_ctrl_qv": r1.mean(),
            "ic_ctrl_qv_age": r2.mean(),
            "keep_ratio": keep2,
            "resid_ratio": resid_ratio,
            "icir_ctrl_qv_age": fr.icir(r2),
            "conclusion": conclusion,
        })
    pd.DataFrame(nrows).to_csv(OUT / "factor_neutralized_ic.csv", index=False)
    print(f"  → factor_neutralized_ic.csv（{len(nrows)} 行）")

    # ---------------------------------------------------------------- 9 复合 + 评级
    _step("9/9 复合因子表 + 因子评级")
    crows = []
    for name, s in comp.items():
        ic = fr.daily_ic(s, fwd1, uni, dates)
        oos = ic[ic.index >= pd.Timestamp(cfg.OOS_START)]
        crows.append({
            "factor": name, "ic_mean": ic.mean(), "icir": fr.icir(ic), "nw_t": fr.newey_west_t(ic),
            "oos_ic": oos.mean() if len(oos) else np.nan, "oos_icir": fr.icir(oos),
            "n_days": len(ic),
        })
    pd.DataFrame(crows).to_csv(OUT / "factor_composite.csv", index=False)
    print(f"  → factor_composite.csv（{len(crows)} 行）")

    rrows2 = []
    rr = {r["factor"]: r["resid_ratio"] for r in nrows}
    for name in pool:
        ic = ic1[name]
        oos = ic[ic.index >= pd.Timestamp(cfg.OOS_START)]
        ic_res = ic_res_store[name]
        ic_ex = fr.daily_ic(scores[name], fwd1, uni, dates, pool_filter=fr.pool_ex_big)
        ra = float(summary.loc[summary.factor == name, "rank_autocorr"].iloc[0])
        neg_years = int((ic.groupby(ic.index.year).mean() < 0).sum())
        indep = bool(np.isfinite(rr[name]) and rr[name] >= 0.02 and ic_res.mean() > 0)
        strong = fr.icir(ic) >= 0.25 and indep and fr.icir(ic_res) >= 0.15
        stable = (oos.mean() > 0 and neg_years == 0 and ic_ex.mean() > 0
                  and fr.tstat(ic_ex) > 2)
        tradable = ra >= 0.85
        if fr.icir(ic) < 0.05 or ic.mean() <= 0:
            grade, reason = "F", "无效 / 方向错"
        elif strong:
            grade, reason = "A", "IC 强 + 中性化后仍独立" + ("+ 样本外稳" if stable else "")
        elif fr.icir(ic) >= 0.15 and stable and indep:
            grade, reason = "B", "IC 有效 + 样本外稳，暴露或换手有保留"
        elif fr.icir(ic) >= 0.15 and stable:
            absorbed = (not np.isfinite(rr[name])) or rr[name] < 0.02
            grade = "C"
            reason = ("中性化后残差≈0，被控制变量吸收 = 纯身份 / 暴露因子" if absorbed
                      else "中性化后转负 = 纯暴露 / 身份因子")
        elif fr.icir(ic) >= 0.05:
            grade, reason = "C", "弱信号，只能辅助"
        else:
            grade, reason = "D", "不稳定或仅样本内有效"
        rrows2.append({
            "factor": name, "group": "base" if name in fr.DIRECTION else "extension",
            "grade": grade, "reason": reason,
            "icir": fr.icir(ic), "ic_mean": ic.mean(), "oos_ic": oos.mean(),
            "ic_neutral": ic_res.mean(), "resid_ratio": rr[name],
            "ic_ex_btc_eth": ic_ex.mean(),
            "neg_years": neg_years, "rank_autocorr": ra,
            "strong": strong, "stable": stable, "tradable": tradable,
            "core": name in CORE,
        })
    rating = pd.DataFrame(rrows2)
    rating.to_csv(OUT / "factor_rating.csv", index=False)
    print(f"  → factor_rating.csv（A/B/C/D/F = "
          f"{ {g: int((rating.grade == g).sum()) for g in 'ABCDF'} }）")

    print(f"\n完成，用时 {time.time() - t0:.1f}s；输出目录 {OUT}")


if __name__ == "__main__":
    main()
